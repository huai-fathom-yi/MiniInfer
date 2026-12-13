# MiniInfer

从 Qwen3-0.6B 学习单卡推理。当前版本手写单请求贪心解码循环，模型前向和缓存由 Transformers 提供。V0.1 新增[手写前向教程](V01.md)，保留原 demo 作参考。

## 复现

在仓库根目录打开 PowerShell。先运行不依赖模型的测试。

    python -m unittest discover -s tests -v

用 Python 3.11 创建隔离环境。下方选用 CUDA 12.8 轮子，需匹配的 NVIDIA 驱动。其他环境参考 https://pytorch.org/get-started/locally/ 。

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.ones(1,device='cuda')+1)"
    .\.venv\Scripts\python.exe -m miniinfer.demo "用一句话解释大模型推理"

首次运行从 https://huggingface.co/Qwen/Qwen3-0.6B 下载权重。最多生成 32 个 token，回答可能截断。检查 device 和 Matched token IDs。若两条路径分歧，先找第一个不同的位置，用相同历史比较该步 logits 和前两名分差，必要时改用 float32 排查舍入影响。

## 阅读顺序

1. tests/test_decode.py 用求和模拟模型。输入 [1,2]，预测 3，接着预测 6，最后遇到停止符 12。尝试把停止符改成 6，先预测输出再改断言。
2. miniinfer/decode.py 管理历史、停止条件和缓存状态。全量路径每步重算历史，缓存路径首轮读完整提示，后续只读上一次生成的 token。
3. miniinfer/demo.py 将聊天消息变成 ID，运行模型，取最后位置得分最高的词。每步调用 item() 会同步 GPU，此脚本只检查一致性。

## 开发练习

每一行单独开分支。保留参考路径作为回归测试。

| 版本 | 实现顺序 | 验收 |
|---|---|---|
| 0.1 | 从 config 读维度，依次写 RMSNorm、RoPE、带 Q/K 归一化的 GQA、SwiGLU、残差层，加载参考权重 | 同一输入逐层比较输出，再比较最终 logits，记录 dtype 和误差 |
| 0.2 | 每层保存旋转后的 K 和未经旋转的 V，按历史长度设置新 token 的位置，先做单请求 | 逐步对照全量前向，覆盖单 token、长提示和第二个独立请求 |
| 0.3 | 先做空闲块池和请求块表，再让注意力按块表访问 K/V | 块长 16 时测试长度 15、16、17，乱序物理块输出一致，结束后回收 |
| 0.4 | 每轮移除完成请求，接纳等待请求，更新批次和位置 | 长短请求交错到达，逐条对照独立执行结果 |
| 0.5 | 实现分块 INT8 KV，保留浮点基线 | 统计含 scale 的字节数和 logits 误差 |
| 0.6 | 按显存预算和块龄自适应选择浮点或 INT8 | 对比固定混合精度、全浮点和全 INT8 的质量、显存及延迟 |
| 0.7 | 在 Linux 或 WSL2 中先优化 Triton RMSNorm | 覆盖不同隐藏维度，测试误差和预热后耗时 |
| 0.8 可选 | 多卡环境再拆分线性层并做通信 | 对齐单卡输出 |
| 1.0 | 增加 API、压测脚本和性能分析 | 固定模型、精度、输入输出长度和并发，预热后记录首 token 延迟、后续每 token 耗时、输出 tokens/s、峰值显存，计时边界同步 GPU |
