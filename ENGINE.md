# 从全量前向到自适应 KV Cache

先读 [V0.1](V01.md)，然后沿着一次请求阅读下列模块。建议在每个小节末尾运行对应测试，观察块数、精度和输出如何变化。

## 1. 为什么可以只输入一个 token

看 [qwen3.py](miniinfer/qwen3.py) 的 Attention.forward。历史位置不能看到未来，新 token 不会改变旧位置的 K/V。Q 用于计算当前注意力行。保存旋转后的 K 和原始 V，就能用新 Q 查询整段历史。缓存发生在扩展 GQA 头之前，避免将 8 份 KV 存成 16 份。

一条请求已有 3 个 token，新加入 2 个时，两行分别使用位置 3、4 的旋转角度。可见性矩阵为

~~~text
            key  0  1  2  3  4
query at 3       1  1  1  1  0
query at 4       1  1  1  1  1
~~~

直接生成一个左上对齐的 2×5 下三角矩阵会错挡历史。Batch.positions 从追加前的长度算起。PyTorch SDPA 的布尔掩码 True 代表允许访问，注意全量参考实现中 masked_fill 的布尔掩码含义相反。

运行 miniinfer.check_qwen3 时，共享同一套权重，先逐层比较全量模型，再按 2、1、1 的输入宽度追加，对照全量序列对应位置的 logits。Qwen3-0.6B 本机 CPU FP32 实测，全量最大绝对误差为 0，三个增量位置分别约为 1.93e-5、1.50e-5、4.55e-5。矩阵形状和注意力实现改变均可能影响舍入。

## 2. 每个请求的块表

看 [cache.py](miniinfer/cache.py) 的 Pool。一个页包含所有层，浮点布局为 [层数, 2, KV头数, 块长, 头维度]。物理页各自分配张量。分配器回收页号，张量内存由 PyTorch 管理。

块长为 4，假设某条序列的块表为 [3, 0, 7]。逻辑位置 9 对应块索引 9 // 4 = 2，实际读第 7 号页内的偏移 9 % 4 = 1。顺序由块表决定。请求结束时释放所有页，下一条请求从位置 0 开始。

一次 forward 只写一个页内的连续区域。Pool.begin 确保有可写空间并登记位置，逐层写 K/V，最后 Pool.finish 处理写满的页。PyTorch 路径逐层按块表还原浮点数据、右侧补齐并屏蔽未来。测试 test_full_vs_ragged_and_reordered 覆盖 15、16、17、65 个 token 和不同历史长度的批次。

## 3. 连续批处理

[engine.py](miniinfer/engine.py) 中 submit 将请求放入等待队列。step 按 FIFO 顺序接纳能够容纳的请求，每个活动请求推进一个预填充片段或解码一步。相同输入宽度合并为一次模型调用。每轮移除已完成请求，下一轮立即补入新请求。可在两次 step 间继续提交。

~~~python
from miniinfer.runtime import parser, load, build, encode

args = parser("demo").parse_args(["--model", "weights/Qwen3-0.6B"])
model, tok, stops = load(args)
engine = build(model, args)
a = engine.submit(encode(tok, "介绍 GQA"), 48, stops)
engine.step()
b = engine.submit(encode(tok, "2+3 等于几？"), 8, stops)
engine.run()
for req in (a, b):
    print(req.reason, tok.decode(req.output, skip_special_tokens=True))
print(engine.pool.used)  # 0
~~~

最后一个预测 token 不再回填，所以最多缓存 prompt 长度 + 生成上限 − 1 个位置。调度器按这个长度预留各请求在最紧凑状态下推进需要的容量，保证至少留一个可写浮点页。fixed 额外保留最近完整页。容量不足的请求排队，单条超预算会立即报错。这样做可能因队首大请求而暂时降低并发度。

## 4. 量化与混合精度

每层、每种 K/V、每个头、每个位置分别取一个长度为 D 的向量 x。令 L 为 127 或 7。计算 scale = max(max(abs(x)), 1e-12) / L，q = clamp(round(x / scale), -L, L)，恢复值为 q × scale。每个向量有一个 FP32 scale，误差通常不超过半个量化步长加浮点舍入误差。

INT4 将 q 加 8 后存入半字节。偶数维放低四位，奇数维放高四位。例如 [-7, 7] 编码为 [1, 15]，合并为 0xF1。需要同时检查数值误差和真实字节数，见 test_bytes_and_error。

Qwen3-0.6B 在块长 16 下每页有 28 × 2 × 8 × 16 = 7168 个向量。BF16、INT8、INT4 分别需要 7168 × 256、7168 × 132、7168 × 68 字节。后两项已计入 scale。

| --mode | 何时改变精度 |
|---|---|
| float | 始终采用模型 dtype |
| int8 / int4 | 写满就量化，未写满的尾块保持浮点 |
| fixed | 保留最新一个完整浮点页及未满尾页，更旧的页转为 INT8 |
| adaptive | 新页放不下时，按全局分配顺序将最旧的完整浮点页转成 INT8。仍不足才从最旧 INT8 页转到 INT4，够用即停 |

例子见 test_adaptive_budget_and_reuse。先把预算设为 1 个浮点页加 3 个 INT4 页，按顺序写入 4 页，观察 histogram 和 conversions。再把预算增至 4 个浮点页，预期所有页都保持浮点。预算回升无法恢复已经丢失的信息，二次量化也会引入额外误差。没有按语义重要性打分或预测未来访问。

## 5. Triton 分页解码

看 [kernels.py](miniinfer/kernels.py)。每个程序处理一条请求的一个查询头。页表存数据地址、scale 地址、位宽标记和有效长度。Batch 在整个前向期间持有张量引用。核函数用查询头编号整除 GQA 分组大小得到 KV 头编号，直接读取对应页。只有单 token 步走这里，所以只需屏蔽尾页的无效槽。

不能单独对每页 softmax 再相加，因为分母需覆盖全部历史。设 m 是旧最大值，l 是以 m 为基准的指数和，a 是未归一化的加权向量。对本页分数 s 和值矩阵 V 更新

~~~text
m_new = max(m, max(s))
r = exp(m - m_new)
p = exp(s - m_new)
l_new = r * l + sum(p)
a_new = r * a + p @ V
~~~

最后返回 a / l。这个过程避免为整个历史生成反量化副本。性能仍受 Python 调度、块表构建、分块预填充、量化转换及小批量 GPU 利用率影响。test_mixed_page_kernel 直接比较混合页的 FP16/BF16 结果。test_triton_ragged_decode 验证五种模式下的端到端 logits。

## 6. 怎样读实验

先比较 [两个后端的原始记录](benchmarks)。同一个后端内，每一步都输入相同的浮点参考历史。因此哪怕第一个预测不同，后续误差仍可以按位置对照。top1_agreement 只看排名第一的 ID，KL 还反映整个分布的变化。二者都无法代替真实任务质量评估。实际自由生成使用 runtime。

复现实验后可以只改 --budget-mib，分别试 11、14、18、32，记录末步三种页数和 KL。预算小于可推进的下限时会被拒绝。研究长上下文时应增加文本来源、样本量、输出长度和重复次数，区分 KV 数据字节数、PyTorch 峰值分配与设备整体占用。
