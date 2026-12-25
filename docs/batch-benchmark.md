# 批推理：KazeBox 与 vLLM Metal

这是接入 KazeServe 之前的引擎基线。当前版本复现旧的分开投影路径时，使用 `--compare-projections` 并看 `unfused` 行。新版另有[服务端测试](serving.md)。

比较的是 **Apple M5 上两个本地引擎的实际输出速度**，不包含网络层，不用单个投影算子的速度代替模型吞吐。对照是 [vLLM Metal v0.35.0](https://github.com/vllm-project/vllm-metal/tree/v0.35.0)，不是 NVIDIA CUDA 上的 vLLM，不能据此推断多卡性能。

## 主结果

2026-12-24，四轮交替顺序，关闭前缀缓存。每个单元格按 **KazeBox / vLLM Metal** 排列，时间单位 ms。吞吐是整批合计，不是每个用户各自的解码速度。

| 请求数 × 输入长 | 输出 tok/s | 相对吞吐 | TTFT | TPOT | 吞吐范围（四轮） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 512 | 47.13 / 46.42 | 101.5% | 293.1 / 304.0 | 19.08 / 19.28 | 43.2–47.5 / 44.2–48.3 |
| 2 × 512 | 80.33 / 79.01 | 101.7% | 572.3 / 628.9 | 20.59 / 20.59 | 73.9–81.5 / 75.2–81.3 |
| 4 × 512 | 128.18 / 124.05 | 103.3% | 1156.8 / 1230.6 | 22.35 / 22.83 | 115.9–128.4 / 118.9–127.5 |
| 8 × 512 | 178.64 / 176.92 | 101.0% | 1785.2 / 2430.2 | 30.83 / 26.35 | 160.8–182.6 / 168.7–181.7 |
| 1 × 2048 | 32.58 / 32.40 | 100.6% | 1277.7 / 1265.6 | 20.89 / 21.17 | 28.9–33.0 / 30.8–33.3 |
| 2 × 2048 | 45.55 / 45.10 | 101.0% | 1897.9 / 2552.7 | 29.14 / 24.57 | 39.9–45.7 / 43.3–46.2 |
| 4 × 2048 | 56.62 / 56.39 | 100.4% | 4439.4 / 5191.8 | 36.03 / 30.57 | 49.7–57.7 / 54.3–57.8 |
| 12 条混合 | 133.57 / 134.53 | 99.3% | 1711.8 / 1762.5 | 33.65 / 27.85 | 122.2–137.5 / 131.2–138.2 |

**结论：** 八档吞吐中位数都过 95% 线，范围互相重叠，足以说明这组负载基本持平，不足以证明普遍更快。两端合计实测 206,848 个输入、28,912 个输出 token，缓存命中均为 0。8 路 × 512 首 token 较早约 645 ms，但后续间隔多 4.48 ms。KazeBox 在部分请求完成 prefill 后就返回首 token；下一步还要为其他请求做 prefill，这段等待计入已开始解码请求的 TPOT。混合档 TPOT 仍高约 21%，延迟目标与吞吐目标要分开看。

**过程对照：** 较早六轮使用同步解码及各自默认的命令缓冲设置，八档吞吐比为 88.9% 至 96.7%，其中混合档 119.89 / 134.91 tok/s。主表启用一步提前提交，两边显式设置 `MLX_MAX_OPS_PER_BUFFER=2000`。两次实验的运行时段不同，不能将全部变化归因于单一优化。没有改变系统常驻内存上限或为 KazeBox 强制锁页。

**输出检查：** 每个后端四轮输出完全稳定，与早先六轮各自的 token 一致。两边 34 条不同输入的首 token 全部相同，整段 13/34 完全相同。在另外 21 条上，以相同历史重放首次分歧点，分别检查 KazeBox 的 logits 以及 vLLM 的候选 logprobs；每一方给两个候选的分差都不超过 0.25。符合现有[近似并列检查](../benchmarks/validate.py)，不表示模型质量或整段生成逐位等价。相对 TinyLLM 学习版的检查则使用 `metal-base`，四条输入共 127 个 token 和文本逐项一致，完成顺序 `[0,1,3,2]`，所有页归还。

## 学习版对照

固定调度器、输入和输出长度，切换执行路径。`metal-base` 三轮中位数与上面四轮 `metal` 对照，均关闭前缀缓存。不是同一时段的成对测试，倍率仅供定位。

| 负载 | metal-base (tok/s) | metal (tok/s) | 倍率 |
| --- | ---: | ---: | ---: |
| 4 × 512 | 67.42 | 128.18 | 1.90× |
| 8 × 512 | 75.20 | 178.64 | 2.38× |
| 混合 | 66.43 | 133.57 | 2.01× |

`metal-base` 保留 TinyLLM 原生算子并逐条预填充，用的仍然是新的调度器。`metal` 同时启用了 M5 长预填充、异长拼接、MLX 小批投影、分段分页解码和流水线。这里不能把全部提升归给某一个算子或调度策略。

## 热前缀

四轮，先用不同的后缀预热。每条请求共享开头 256 个 token，第 257 个 token 即分叉。每轮实际命中数一致；这是**相同前缀已经算过**时的表现。同一批首次入队的冷请求不会凭空省掉计算。

| 请求数 × 输入长 | 每批命中 | 输出 tok/s | 相对吞吐 | TTFT (ms) | TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 × 512 | 1,024 | 147.82 / 150.59 | 98.2% | 612.9 / 628.4 | 22.45 / 21.82 |
| 8 × 512 | 2,048 | 229.35 / 239.28 | 95.8% | 1229.8 / 1220.0 | 25.47 / 24.11 |

## 口径

- Apple M5、24 GiB 统一内存、macOS 26.5.2、Python 3.12.13。两个隔离环境都使用 MLX 和 mlx-metal 0.32.5。模型均为 `Qwen/Qwen3-4B-MLX-4bit`，W4/G128，快照 `52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495`。主进程先校验模型和分词器文件。
- [生成输入](../benchmarks/common.py)是固定长度的 Python 函数及续写后缀，改变指定位置的一个 token 以区分请求。不是公开问答集，也不测回答质量。等长档每条固定输出 128 个 token。混合档一次排入 12 条，输入长依次为 `512,128,256,1024,64,512,256,128,512,256,128,64`，输出长 `128,64,42,32` 循环三次，共 798 个。两边收到完全相同的 token ID 列表和长度。
- 同时最多 8 个请求，每步最多处理 2048 个输入 token，KV 预算均设为 2.25 GiB。KazeBox 使用 128 个逻辑块，每页 128 token；vLLM Metal 使用它自己的 16-token 块。所有请求均在 vLLM 的 4096 上下文上限内。主表关闭前缀复用；单独的热前缀对照只共享开头 256 token。
- 每轮为每个后端启动一个新进程，在同一 GPU 上串行执行，轮换后端和用例顺序。先按各档输入预热，每条生成 4 个 token，再测热请求。vLLM 使用 `LLM.llm_engine.add_request/step`、`DELTA`，关闭 V1 跨进程通信；KazeBox 使用 `LLMEngine.add_request/step`。两端均为贪心、忽略 EOS、返回 token ID。计时从首个请求入队前到整批完成，包含排队、prefill、decode 和取回结果；不含权重加载、分词、文本解码和终端打印。
- **输出吞吐** = 全部请求的输出 token 数 ÷ 整批墙钟时间。**TTFT** 是入队到首次看到该请求 token 的时间；**TPOT** 是每条请求 `(最后一个 token 到达时间 - 第一个到达时间) / (输出数 - 1)`。后两项先取批内请求中位数，再取跨轮中位数。TPOT 包含同时服务新请求时的等待，不等于纯 decode 内核耗时。
- 以每个档位两边**吞吐中位数之比**判断是否达到 95%，不把首 token 提前、单算子或某一轮最快速度当作整批持平。结果保留逐请求时间戳、token ID、命中数和全系统换页计数；后者不能归因到单个进程。进程 RSS 不等于统一内存上的 GPU 峰值。

## 复现

先按 [README](../README.md) 安装 KazeBox 并准备固定快照。只跑本项目，省略 `--vllm-python` 即可。对照需要在另外的 Python 3.12 环境按 [官方安装逻辑](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/install.sh) 安装匹配版本：

```bash
uv venv --python 3.12 artifacts/vllm-035
V=artifacts/vllm-035/bin/python
uv pip install --python "$V" 'https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl'
uv pip install --python "$V" 'https://github.com/vllm-project/vllm-metal/releases/download/v0.35.0/vllm_metal-0.35.0-cp312-cp312-macosx_15_0_arm64.whl'
uv pip install --python "$V" -r https://raw.githubusercontent.com/vllm-project/vllm-metal/v0.35.0/vllm_metal/requirements-torch.txt
```

macOS 核心 wheel 的版本是 `0.35.0+cpu`，插件为 `0.35.0`。程序会检查实际平台为 `vllm_metal`，不接受 CPU 后端冒充 GPU 对照。该版本插件指定的 [PyTorch 预览包](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/requirements-torch.txt) 有保留期限；实测为 torch `2.16.0.dev20261130`、torchvision `0.30.0.dev20261130`、torchaudio `2.11.0.dev20261130`。若上游删除旧包，升级整套对照并记录新版本，不能把新环境当成这次的原环境。

```bash
MLX_MAX_OPS_PER_BUFFER=2000 uv run --locked python -m benchmarks.batching --vllm-python "$V" --rounds 4 --tokens 128 --output artifacts/batch.json
MLX_MAX_OPS_PER_BUFFER=2000 uv run --locked python -m benchmarks.batching --vllm-python "$V" --prefix --cases 4x512 8x512 --rounds 4 --tokens 128 --output artifacts/prefix.json
MLX_MAX_OPS_PER_BUFFER=2000 uv run --locked python -m benchmarks.batching --backend metal-base --cases 4x512 8x512 mixed --rounds 3 --tokens 128 --output artifacts/base.json
uv run --locked python -m benchmarks.batching --report artifacts/batch.json
```

对照脚本：[benchmarks/batching.py](../benchmarks/batching.py)。原始 JSON、第三方环境和权重不进 Git。
