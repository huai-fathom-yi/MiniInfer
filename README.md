# MiniInfer

用 PyTorch 手写 Qwen3-0.6B 的单设备推理引擎。核心实验是给定 KV 显存预算后，怎样在保留近期上下文、接纳更多请求和控制量化误差之间取舍。支持 CPU、CUDA 和可选的 Triton 分页解码。

- 手写 RMSNorm、RoPE、GQA、SwiGLU 和贪心解码。Transformers 用于读取配置、分词、载入权重和正确性对照。
- 分块预填充、增量解码、独立请求块表、连续批处理和按最大请求长度预留 KV 容量。
- 浮点、INT8、打包 INT4、固定窗口和预算自适应五种策略。Triton 解码在注意力内按页解量化并计算在线 softmax。
- 提供命令行、Python 接口、回环 HTTP 服务、逐层对照、单元测试和可复现实验。

[从零学习模型](V01.md) · [读懂缓存、调度和算子](ENGINE.md) · [PyTorch 数据](benchmarks/torch.json) · [Triton 数据](benchmarks/triton.json)

## 快速开始

在仓库根目录使用 PowerShell，推荐 Python 3.10 或 3.11。已有环境可跳过创建步骤。CUDA 用户先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择适配驱动的构建。下面用 CUDA 13.0 举例，CPU 用户跳过第二行。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

测试默认使用随机小模型，无需下载权重。缺少 CUDA 或 Triton 时自动跳过两个 GPU 测试。Linux 下将命令中的解释器替换为 .venv/bin/python。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m miniinfer.runtime "用一句话解释 KV Cache" "简述 GQA 的作用"
~~~

首次运行会从 [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 下载约 1.5 GB 权重。也可以将完整模型放到 weights/Qwen3-0.6B，然后给所有运行命令传入本地目录。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m miniinfer.check_qwen3 weights/Qwen3-0.6B
& $py -X utf8 -m miniinfer.runtime --model weights/Qwen3-0.6B --budget-mib 6 --max-new-tokens 24 "介绍北京。" "1+2等于几？"
~~~

第一条验证命令用 CPU FP32 和相同权重对照 Transformers 的逐层输出、因果性和跨页 logits。生成默认关闭思考模式，达到停止符或长度限制时结束。CPU 默认 FP32，CUDA 默认 BF16，可传 --dtype float16。

### 可选 Triton 后端

测试机使用 Windows、PyTorch 2.9.1+cu130、Python 3.10、triton-windows 3.5.1.post24 和 RTX 5060 Ti。Windows 下在上述环境中执行以下命令。Linux CUDA 环境使用与 PyTorch 匹配的 triton 包。

~~~powershell
& $py -m pip install triton-windows==3.5.1.post24
& $py -X utf8 -m miniinfer.runtime --backend triton --model weights/Qwen3-0.6B --budget-mib 4 --max-new-tokens 48 "用一句话介绍北京。"
~~~

首次调用需要编译。建议块长 16。Triton 用于单 token 前向，多 token 预填充使用 PyTorch。默认 --backend torch 可独立运行。

## 实测结果

Qwen3-0.6B，RTX 5060 Ti，BF16，Triton 解码，块长 16。两条固定文本各输入 128 token、输出 16 token。预热一次，三次计时取中位数。下表记录单次实验环境下的观察。

| 策略 | 末步 KV MiB | 首 token ms | 后续每步 ms | 总输出 token/s | Top-1 一致率 | 平均 KL |
|---|---:|---:|---:|---:|---:|---:|
| float | 31.50 | 203.60 | 21.49 | 60.86 | 100% | 0 |
| int8 | 17.94 | 295.55 | 26.78 | 46.28 | 100% | 0.0023 |
| int4 | 10.94 | 364.00 | 20.83 | 46.51 | 84.38% | 0.2800 |
| fixed | 19.63 | 234.11 | 20.95 | 58.32 | 100% | 0.0016 |
| adaptive | 14.00 | 363.43 | 25.39 | 43.60 | 100% | 0.0459 |

14 MiB 预算下，最后保留 2 个 BF16、7 个 INT8、9 个 INT4 块。KV 数据比浮点少 55.6%，本次吞吐量下降约 28.4%。PyTorch 分配的总峰值从 1484.74 MiB 降至 1468.25 MiB 左右，模型参数仍占大头。短输入和 32 个预测位置不足以推断长文本质量或普遍加速效果。PyTorch 后端同一设置下的自适应 Top-1 为 31/32。

~~~powershell
& $py -m miniinfer.benchmark --model weights/Qwen3-0.6B --backend torch --out torch-local.json
& $py -m miniinfer.benchmark --model weights/Qwen3-0.6B --backend triton --out triton-local.json
~~~

各策略复用本后端浮点基线的生成历史，固定长度忽略 EOS。KL 方向为 KL(浮点分布 || 候选分布)，单位 nat。计时从 token ID 开始，含分块写入、量化、解码和取出 ID，不含加载、分词、排队和 HTTP。吞吐按整个批次的输出数除以总耗时。KV 统计含已分配页的空位及 FP32 scale，CUDA 峰值另含模型、临时张量和基准保留的 logits。--budget-mib 只约束基准的 adaptive 组，其他组给足浮点容量。可用 --prompt-tokens、--batch-size、--max-new-tokens、--repeats 改变负载。

## 本地 API

~~~powershell
& $py -m miniinfer.server --model weights/Qwen3-0.6B --port 8000 --max-new-tokens 64
~~~

在另一个 PowerShell 窗口发送请求。

~~~powershell
$body = @{ prompt = "Explain RoPE briefly."; max_new_tokens = 32 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/generate -ContentType application/json -Body $body
~~~

返回 text、finish_reason 和 output_tokens。服务仅绑定 127.0.0.1，供本机实验，未提供认证或公网防护。Ctrl+C 结束。支持并发提交，由单独的工作线程集中调度 GPU。

## 范围

当前面向标准 RoPE、全因果注意力的稠密 Qwen3-0.6B。仅单设备、贪心生成。自适应依据用户设置的 KV 字节预算和块分配顺序，显存紧张时优先压缩旧块。预算不包括模型、临时张量、CUDA 分配器预留和其他进程占用。长上下文需要为这些开销留余量。未实现跨请求前缀共享、多卡、训练或生产级故障恢复。权重按原模型许可单独获取。
