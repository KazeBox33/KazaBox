<p align="center">
  <img src="docs/assets/kazebox.svg" width="108" height="108" alt="KazeBox 风匣">
</p>
<h1 align="center">KazeBox · 风匣</h1>
<p align="center"><strong>面向消费级硬件的本地大模型推理引擎</strong></p>
<p align="center">
  <a href="#性能对比">性能对比</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/serving.md">本地 API</a> ·
  <a href="#源码导读">源码导读</a>
</p>

KazeBox 的目标是让个人电脑也能运行超出显存容量的大模型，为聊天、代码补全和本地编程助手提供低延迟的推理服务。Apple Silicon 和 NVIDIA 单卡共用一套请求调度器，底层分别使用 MLX + Metal 和 PyTorch + CUDA。

**一张 24 GB 显卡，怎么运行 113.65 GB 的官方 Qwen4？** 开启专家预装后，KazeBox 把文本主干和热门专家留在显存，其余专家放在主机内存。约 40.96 GB 的词组表（PLE）留在磁盘，每个 token 只取 4 KiB 有效数据。[分层推理原理](docs/cuda.md#官方原版如何分层)

## 性能对比

**总吞吐**是所有请求的输出 token 数除以整批耗时，包含排队和预填充；**单路解码**只统计首个 token 之后的生成速度。不同硬件、权重和接口的结果只在组内比较。

### RTX 4090 D · 官方 BF16 对比 vLLM

两边读取同一份 [Qwen4-35B-A3B 原版权重](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)，均将部分专家卸载到主机，关闭前缀复用与投机解码。主机内存上限 60 GiB，直接调用引擎，不计模型加载、分词和 HTTP。

| 负载与指标 | KazeBox | vLLM 0.36.0 |
| --- | ---: | ---: |
| 16 题、4 路轮换 · 整队耗时 | **12.82 s** | 16.67 s |
| 同组首 token 等待中位数 | **5.35 s** | 6.15 s |
| 128 输入 → 128 输出 · 单路解码 | **21.17 tok/s** | 14.75 tok/s |
| 128 输入 → 128 输出 · 4 路总吞吐 | **40.21 tok/s** | 21.87 tok/s |
| 异长源码 → 64 输出 · 4 路总吞吐 | **26.84 tok/s** | 15.56 tok/s |

[16 道本地小题](benchmarks/local_tasks.py)一次入队，每题遇到结束标记或生成 48 个 token 后停止。三次独立运行取中位数，KazeBox **整队用时减少约 23%**。两边各有 13/16 题匹配预期答案，实际输出分别为 188 和 162 个 token。

另测 4 路并发、每路 128 输入和 32 输出，KazeBox 的 PyTorch 峰值已分配显存为 **21.63 GiB**，不含驱动开销。两边运行时与卸载策略不同，结果仅代表这组配置。[完整数据与复现](docs/cuda-benchmark.md#官方原版kazebox-与-vllm)

### RTX 4090 D · 量化部署对比 Strata

同一张卡，每路输入 128、输出 200 个 token。KazeBox 使用社区 W4/G64、BF16 KV 和进程内 API；Strata 使用 Compact v3 QAT、FP16 KV 和本地 GEN/BGEN 协议。**量化权重和接口不同**，这里比较两种部署方案。

<p align="center">
  <img src="docs/assets/qwen4-throughput.svg" width="820" alt="1、2、4、8、16 路总吞吐，单位 tok/s。KazeBox：208.4、348.9、543.9、739.9、849.1；Strata：182.8、272.9、389.6、492.2、577.5。">
</p>

16 路时总吞吐为 **849.1 对 577.5 tok/s**。换成 3072 输入、128 输出的单请求，两边的解码速度接近（195.0 对 193.8 tok/s）。用同一批 16 道问题检查量化版回答，KazeBox W4 匹配 11 题，Strata 匹配 12 题。[全部 17 组吞吐与答案检查](docs/cuda-benchmark.md#量化部署kazebox-与-strata)

### Apple M5 · vLLM Metal 与 MLX-LM

24 GiB 统一内存，每路输入 512、输出 128 个 token。Qwen4 混合量化版通过 HTTP 对比 **vLLM Metal**，Qwen3-4B 4-bit 版在进程内对比 **MLX-LM**。每组使用相同权重。

| 模型与指标 | KazeBox | 对照引擎 |
| --- | ---: | ---: |
| Qwen4 · 双路总吞吐 | 41.92 tok/s | 41.76 tok/s |
| Qwen4 · 双路首 token 延迟 | 1210 ms | 1417 ms |
| Qwen3 · 单路首 token 延迟 | 300.56 ms | 336.79 ms |
| Qwen3 · 单路解码 | 47.46 tok/s | 54.09 tok/s |

Qwen4 使用 [固定分块重放模式](docs/qwen4-pipeline.md#同权重-http-对照)，双路吞吐持平。Qwen3 的 [Metal 单请求测试](docs/validation.md#m5-长预填充实测)中，KazeBox 更早返回首个 token，后续解码则是 MLX-LM 更快。

## 引擎设计

- **连续批处理。** 每一步先为正在生成的请求安排解码，剩余 token 预算用于分块预填充。请求完成就释放槽位，队列中的下一条可以立即补位。
- **共享前缀，隔离会话。** 相同前缀可以复用只读 KV 页；写入未满的共享页前先复制。Qwen4 的递归状态和历史按请求独立维护。
- **按需搬运专家。** CUDA BF16 合批时，多条请求选中同一层的同一专家，最多只需上传一次权重。开启双缓冲后，GPU 计算当前组时就可以上传下一组。Mac 的 Qwen4 4-bit 路径则从原始权重按需读取专家，用统一内存预算控制缓存。
- **从算子到服务。** 手写 Metal 和 CUDA 算子覆盖量化矩阵乘、归一化、RoPE 与分页注意力。KazeServe 提供文本补全、聊天、SSE 流式响应、取消和监控，无需安装 vLLM 或 Strata。

## 快速开始

克隆仓库后，按硬件选择下方一组命令。权重不随代码分发，已有指定快照时可跳过下载。仓库名为 `KazaBox`，Python 包和命令均为 `kazebox`。

```bash
git clone https://github.com/KazeBox33/KazaBox.git
cd KazaBox
```

### Linux · NVIDIA CUDA

默认加载社区 Qwen4-35B-A3B 4-bit，快照约 32 GB。使用已安装 CUDA 版 PyTorch 的 Python 3.11 或 3.12 环境，需支持 BF16 的 SM80 或更新 GPU、匹配的 CUDA Toolkit（含 `nvcc`）及 C++ 编译器。首次运行会编译 CUDA 扩展。

```bash
python -m pip install . huggingface_hub
hf download mlx-community/Qwen4-35B-A3B-4bit \
  --revision 8f55c0174eea7d6ee46ccaefdc1b59b219800209
kazebox verify --model Qwen4-35B-A3B-4bit
kazebox run --backend cuda "用一个例子解释混合专家模型。" --stats
kazebox serve --backend cuda --port 8000
```

要运行官方 BF16，使用 `--model Qwen/Qwen4-35B-A3B`，需要另备完整原版权重。参见 [CUDA 安装、显存预算与专家卸载](docs/cuda.md)。

### macOS · Apple Silicon

默认加载 Qwen3-4B 4-bit。需要 Python 3.12、`uv`、CMake ≥ 3.27，以及支持 macOS 26.2 目标和 Metal Performance Primitives 的 Xcode 与 Metal Toolchain。

```bash
uv sync --locked
uv run --locked hf download Qwen/Qwen3-4B-MLX-4bit \
  --revision 52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495
uv run --locked kazebox verify
uv run --locked kazebox run "用一句话说明 Transformer 生成下一个 token 时，KV Cache 复用了什么。" --stats
uv run --locked kazebox serve --port 8000
```

在 24 GiB Mac 上使用 Qwen4，可选 [混合量化常驻](docs/qwen4.md) 或 [4-bit 专家分层](docs/tiering.md)。切换已下载的模型时可传 `--model PATH`。

两种后端的服务都只监听本机回环地址。启动后，在另一终端运行 `curl http://127.0.0.1:8000/v1/models` 查看模型名。[聊天、流式输出与 OpenAI Python 客户端示例](docs/serving.md)

## 源码导读

从 [LLM.generate](src/kazebox/llm.py) 进入 [LLMEngine.step](src/kazebox/llm_engine.py)，沿一条请求往下读：

| 问题 | 实现 | 说明 |
| --- | --- | --- |
| 同一套引擎如何切换模型和设备？ | [模型选择](src/kazebox/loading.py) · [引擎初始化](src/kazebox/llm_engine.py) | [调用链与后端分工](docs/batching.md#先看引擎主线) |
| 谁决定这一步处理哪些 token？ | [调度器](src/kazebox/scheduler.py) · [CUDA 执行器](src/kazebox/cuda/runtime.py) | [连续批处理](docs/batching.md) |
| 不同请求怎样共用一份权重？ | [模型层](src/kazebox/cuda/blocks.py) · [会话与页表](src/kazebox/cuda/cache.py) · [专家分层](src/kazebox/cuda/tier.py) | [单卡推理](docs/cuda.md) |
| Python 怎么调用 GPU 算子？ | [Metal 绑定](src/kazebox/extensions/bindings.cpp) · [CUDA 注册](src/kazebox/cuda/ops.py) · [CUDA 内核](src/kazebox/cuda/csrc/) | [原生算子](docs/tinyllm.md) |
| 怎样复现性能结果？ | [CUDA](benchmarks/cuda.py) · [vLLM](benchmarks/cuda_vllm.py) · [Strata](benchmarks/cuda_strata.py) | [单卡对照](docs/cuda-benchmark.md) · [Mac 批处理](docs/batch-benchmark.md) |

## 致谢与许可

部分实现源自 [TinyLLM](https://github.com/skyzh/tiny-llm) 学习分支（[Apache-2.0](LICENSES/TinyLLM-Apache-2.0.txt)）和 [MLX](https://github.com/ml-explore/mlx) 扩展示例（[MIT](LICENSES/MLX-MIT.txt)）。Qwen4 的结构与数值对照参考 [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm/tree/bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1)（[MIT](LICENSES/MLX-VLM-MIT.txt)）。

调度与存储设计参考 [vLLM](https://github.com/vllm-project/vllm)、[nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)、[Strata](https://github.com/Niko1221/Strata) 和 [Basalt](https://github.com/jesdga95/basalt)。模型权重由使用者按各自的上游许可单独获取。
