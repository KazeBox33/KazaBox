# KazeBox · 风匣

在消费级硬件上研究本地大模型推理，从单请求、连续批处理到本地 HTTP 服务。
仓库名为 **KazaBox**，Python 包与命令均为 `kazebox`。

**P7 · 单卡 CUDA：** 在 RTX 4090 D 上运行 Qwen4-35B-A3B 官方 BF16、社区 W4/G64 和 TinyLLM 的 Qwen3-4B W4/G128。PyTorch 通过 C++ 注册手写 CUDA 算子，复用已有调度器、前缀复用和本地服务。默认使用社区 W4，`--model Qwen/Qwen4-35B-A3B` 使用官方原版并按需换入专家，显式指定 `--model Qwen3-4B` 切换模型。[Linux 安装、算子导读和实测](docs/cuda.md)

**官方 BF16 分层推理：** 显存与主机内存分放专家，词组表留在磁盘。支持变长合批和双缓冲传输。单卡、4 个槽位，16 道不同的本地小题一次入队、按 EOS 停止，KazeBox / vLLM 整队完成时间为 12.82 / 16.67 秒，两边归一化匹配均为 13/16，输出长度不同。[官方原版与 vLLM、量化部署与 Strata 对照](docs/cuda-benchmark.md)

**P1 已实现：** 在 Apple Silicon 上，用一份 Qwen3-4B W4/G128 权重，对比自研 Metal、同一模型的 MLX 算子和官方 MLX-LM 生成循环。支持单请求流式输出、贪心解码、分块预填充、按页寻址的 KV 缓存和 EOS 停止。

**多请求框架：** 先移植 TinyLLM Week 3 的固定槽位循环，再提供 `LLM.generate` 和 `LLMEngine.step`。支持连续批处理、decode 优先、异长拼接、按 token 和 KV 页调度、完整前缀复用、抢占重算和取消。[学习顺序与示例](docs/batching.md) · [对照 vLLM Metal](docs/batch-benchmark.md)

**P5 · KazeServe：** 本地文本补全、多轮聊天与 SSE 流式输出，共享一个模型和调度器。支持自动估算 KV 块数、链式前缀索引、统一注意力元数据、可切换的合并投影、取消与监控。[使用与代码导读](docs/serving.md)

**P2 · Qwen4-35B-A3B 文本推理：** 在 24 GiB M5 上独立加载混合量化模型，跑通 30 层 Gated DeltaNet、10 层稀疏注意力、MoE、四路残差和按需读取的 PLE 表。可保存、恢复和分支续写，支持批处理、流式 API。单请求默认优先速度，批处理和服务默认优先任意分块的一致性。[运行、验收与学习路线](docs/qwen4.md)

**P4 · KazeTier：** 在同一台 24 GiB Mac 上运行约 32 GB 的 Qwen4 社区 4-bit 快照。主干常驻，PLE 按行查表，路由专家从原始 safetensors 直接读入有预算的缓存。支持纯按需、热度淘汰、双缓冲预取、单请求磁盘前缀与贪心后缀验证。W4 已跑通 131,040 输入加 32 输出，长输入首字以分钟计。[配置、实测和复现](docs/tiering.md)

**Qwen4 性能专项：** 自研 Metal Gather QMM、热专家计算与冷行读取重叠、原生 MTP、稳定预填充与固定分块重放。[算子导读、速度对照与复现](docs/qwen4-pipeline.md)

**Qwen3-4B · M5 引擎实测：** 固定 2.25 GiB KV，关闭前缀复用，六轮中位数。8 路 × 512 输入、各输出 128 个 token，KazeBox / vLLM Metal 合计吞吐为 177.34 / 167.39 tok/s；12 条混合请求为 129.80 / 132.74 tok/s，后续 token 间隔为 34.63 / 28.64 ms。这里不含 HTTP，八档吞吐接近不代表延迟或输出完全一致。

**保留 TinyLLM 的 16 个原生文件。** Python 经 nanobind 调用 C++ MLX Primitive，再由 C++ 调度预编译的 Metal 内核。`metal-base` 保留学习路径；`metal` 在 M5 上另有 W4/G128 长预填充、分页注意力与批量 KV 写入，批处理的小行数投影使用 MLX。无需安装 TinyLLM 或 vLLM，`mlx-lm` 仅用于开发对照。

**P1 历史实测（MLX 0.32.4）：** 输入 512 / 2048 个 token，首 token 中位数为 300.56 / 1312.32 ms，官方 MLX-LM 为 336.79 / 1309.15 ms。解码为 47.46 / 36.25 tok/s，官方为 54.09 / 48.35 tok/s。[六方对照与投影回放](docs/validation.md)

## 在 Mac 上运行

验证环境：Apple M5、macOS 26.5.2、Python 3.12、MLX 0.32.5。源码构建需要 `uv`、CMake ≥ 3.27、支持 macOS 26.2 目标及 Metal Performance Primitives 的 Xcode 和 Metal Toolchain（`xcrun -f metal` 可用）。`uv sync` 会编译两套原生扩展。Linux 用户请看[单卡 CUDA](docs/cuda.md)，不提供纯 CPU 部署。

```bash
git clone https://github.com/KazeBox33/KazaBox.git
cd KazaBox
uv sync --locked
```

已缓存指定版本的模型可直接进入验证。首次准备权重时：

```bash
uv run --locked hf download Qwen/Qwen3-4B-MLX-4bit --revision 52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495
```

默认查找 Hugging Face 本地缓存；也可以把 `KAZEBOX_MODEL` 设为包含 `config.json` 的快照目录，或使用 `--model PATH`。模型加载与测试都不会隐式下载权重。

```bash
uv run --locked kazebox verify
uv run --locked kazebox run "用一个简单的例子解释注意力机制。" --stats
uv run --locked kazebox run "def add(a, b):" --raw --max-tokens 32 --backend mlx
uv run --locked kazebox batch "什么是 KV 缓存？" "为什么要分块预填充？" --stats
uv run --locked kazebox serve --port 8000
```

默认模型 Qwen3 使用 `--backend metal`、单轮非思考聊天模板、最多生成 128 个 token。用 `--raw` 直接续写原文，用 `--chunk-size 512` 限制每次预填充的 token 数（默认 2048）。`--stats` 输出到标准错误，速度不包含首 token。只运行推理时可用 `uv sync --locked --no-dev`，随后使用 `.venv/bin/kazebox`。

Qwen3 的 `run` 可用 `--backend metal-base` 对照原来的算子，或用 `--backend metal-w4` 只开启新量化矩阵乘。`batch` 可选 `metal` 或 `metal-base`，按输入顺序返回回答，`--stats` 统计含预填充在内的整批输出吞吐。BF16 舍入可能影响接近并列的候选。

切换至 [Qwen4 混合量化快照](docs/qwen4.md)：

```bash
uv run --locked kazebox verify --model Qwen4-35B-A3B
uv run --locked kazebox run --model Qwen4-35B-A3B "用一句话解释 MoE。" --stats
uv run --locked kazebox serve --model Qwen4-35B-A3B --port 8000
```

Qwen4 服务需要兼顾首字延迟和调度时，使用 `--backend mlx-replay`，只共享完整固定块。必须允许任意切分时保留默认的 `mlx-hybrid`。单请求可选原生 MTP，4-bit 可选实际命中与缺失重叠：

```bash
uv run --locked --extra mtp kazebox run --model Qwen4-35B-A3B --mtp-dir artifacts/strata-compact "写一个二分查找函数。" --stats
uv run --locked kazebox run --model Qwen4-35B-A3B-4bit --expert-overlap "解释 KV cache。" --stats
```

已有 [4-bit 快照](docs/tiering.md) 时，直接切换权重。下例的 4096 MiB 只限制常驻专家，不是整个进程的内存上限。

```bash
uv run --locked kazebox verify --model Qwen4-35B-A3B-4bit
uv run --locked kazebox run --model Qwen4-35B-A3B-4bit --expert-cache-mib 4096 "用一句话解释 MoE。" --stats
uv run --locked kazebox run --model Qwen4-35B-A3B-4bit --max-context 32768 \
  --prompt-file prompt.txt --prefix-cache artifacts/code.safetensors --stats
```

最后一条从本地 UTF-8 文件读取材料和问题。首次建立私有前缀文件，下次保留材料、只换结尾问题，看 `prefix: hit` 是否出现。保存的是输入派生的推理状态，不要共享或提交它。短聊天优先用混合量化常驻；4-bit 保留更多权重位宽，但对磁盘和可用内存更敏感。

## 从哪里读代码

| 任务 | 入口 | 关注点 |
| --- | --- | --- |
| P1-T1 | [快照](src/kazebox/snapshot.py)、[参考录制](benchmarks/reference.py) | 固定权重、分词器、输入、隐藏状态与逐步 logits |
| P1-T2 | [权重映射](src/kazebox/models/weights.py)、[前向](src/kazebox/models/qwen3.py) | 从词嵌入到共享词表投影，逐层比较 |
| P1-T3 | [生成循环](src/kazebox/engine.py)、[会话](src/kazebox/cache.py)、[分页缓存](src/kazebox/paged_kv_cache.py) | prefill、decode、页表和请求释放 |
| P1-T4 | [算子分派](src/kazebox/backends/metal.py)、[C++ 绑定](src/kazebox/extensions/bindings.cpp)、[原生实现](src/kazebox/extensions/src/) | 量化乘、归一化、RoPE、SwiGLU 与注意力 |
| P1-T4 优化 | [新 C++ 入口](src/kazebox/extensions/prefill/prefill.cpp)、[W4](src/kazebox/extensions/prefill/w4.metal)、[分页注意力](src/kazebox/extensions/prefill/paged.metal) | M5 的整组反量化和分页预填充 |
| P1-T5 | [TinyLLM 对齐](benchmarks/parity.py)、[数值校验](benchmarks/validate.py)、[投影回放](benchmarks/prefill.py)、[整机对照](benchmarks/run.py) | 分开看正确性、首 token、解码速度和内存峰值 |
| Week 3 | [batch_generate](src/kazebox/batch.py)、[BatchingKvCache](src/kazebox/kv_cache.py) | 固定槽位、异长历史、释放与补位 |
| 多请求引擎 | [调度](src/kazebox/scheduler.py)、[执行](src/kazebox/model_runner.py)、[页管理](src/kazebox/block_manager.py)、[引擎](src/kazebox/llm_engine.py) | 每步预算、前缀复用、抢占和事件 |
| P5-T1 至 T3 | [容量](src/kazebox/capacity.py)、[前缀](src/kazebox/block_manager.py)、[元数据](src/kazebox/attention_metadata.py) | 预热预算、整页共享、每次前向的位置和页表 |
| P5-T4 至 T5 | [投影合并](src/kazebox/models/weights.py)、[异步执行](src/kazebox/serving/engine.py)、[HTTP](src/kazebox/serving/app.py) | 区分预填充与解码，多个客户端共享一份推理引擎 |
| P2 | [Qwen4 前向](src/kazebox/models/qwen4/model.py)、[会话](src/kazebox/models/qwen4/state.py)、[调度适配](src/kazebox/models/qwen4/runtime.py) | 混合注意力、专家路由、PLE、分块一致性与恢复 |
| P4 | [预算](src/kazebox/memory/policy.py)、[专家缓存](src/kazebox/memory/tier.py)、[并行读取](src/kazebox/extensions/prefill/rows.cpp)、[验证](src/kazebox/models/qwen4/verify.py) | 从 Top-8 到本地槽号，分清热行、缺失与预取 |

详细说明：[从 Python 追到 TinyLLM 内核](docs/tinyllm.md) · [架构和线程分工](docs/architecture.md) · [实测结果与复现](docs/validation.md)

## 验证

```bash
uv run --locked python -m pytest -q
KAZEBOX_TEST_MODEL=1 uv run --locked python -m pytest -q
KAZEBOX_TEST_QWEN4=1 uv run --locked python -m pytest -q -m qwen4
KAZEBOX_TEST_W4=1 uv run --locked python -m pytest -q tests/test_tier_model.py
uv run --locked python -m benchmarks.reference
uv run --locked python -m benchmarks.reference --check
uv run --locked python -m benchmarks.validate --long --rollout
uv run --locked python -m benchmarks.prefill --output artifacts/projections.json
uv run --locked python -m benchmarks.run --ablate --rounds 5 --output artifacts/benchmark.json
uv run --locked python -m benchmarks.batching --cases 4x512 mixed --output artifacts/batch.json
uv run --locked python -m benchmarks.serving --output artifacts/http.json
```

第一条只需要小型合成权重。后续命令需要已验证的真实快照。参考录制只需做一次，已有录制直接用 `--check`。运行产物写入本地 `artifacts/`，不会随仓库发布。自研 BF16 路径和 MLX-LM 在接近并列的候选上可能选出不同 token；数值验证和速度对照分开执行。

## 后续方向

1. P3 与 P4 优化：继续缩小任意切分稳定模式的首字差距，降低低命中场景的 SSD 等待，研究多请求 MTP。
2. P6：让本地编程助手接入 KazeServe，增加工具调用、审批和任务评测。
3. P7 至 P9：在单卡 CUDA 的基础上研究多卡、预填充与解码分离。

P5 的本地文本服务已提前接入。当前不提供公网部署、完整 OpenAI API、多卡、视觉或工具执行。原生 MTP 仅供 Qwen4 单请求贪心生成使用。

源码来源与许可：[TinyLLM](https://github.com/skyzh/tiny-llm) 学习分支（[Apache-2.0](LICENSES/TinyLLM-Apache-2.0.txt)）、[MLX](https://github.com/ml-explore/mlx) 扩展示例（[MIT](LICENSES/MLX-MIT.txt)）。[MLX-LM](https://github.com/ml-explore/mlx-lm) 用于对照。[模型文件](https://huggingface.co/Qwen/Qwen3-4B-MLX-4bit)由使用者按上游许可单独获取。
Qwen4 的结构与数值对照参考 [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm/tree/bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1)（[MIT](LICENSES/MLX-VLM-MIT.txt)）。[混合量化快照](https://huggingface.co/VisualInference/Qwen4-35B-A3B-MLX-2bit-24GB) 不随安装包分发。
