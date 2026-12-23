# KazeBox · 风匣

在消费级硬件上研究本地大模型推理，从一个请求的 GPU 执行路径开始。
仓库名为 **KazaBox**，Python 包与命令均为 `kazebox`。

**P1 已实现：** 在 Apple Silicon 上，用一份 Qwen3-4B W4/G128 权重，对比自研 Metal、同一模型的 MLX 算子和官方 MLX-LM 生成循环。支持单请求流式输出、贪心解码、分块预填充、按页寻址的 KV 缓存和 EOS 停止。

**保留 TinyLLM 的 16 个原生文件，另加 M5 长预填充优化。** Python 经 nanobind 调用 C++ MLX Primitive，再由 C++ 调度预编译的 Metal 内核。默认路径在符合条件时使用 KazeBox 的 W4/G128 矩阵乘和分页注意力；短输入、KV 写入、逐 token 解码沿用 TinyLLM。无需安装 TinyLLM，`mlx-lm` 仅用于开发对照。

**M5 实测：** 输入 512 / 2048 个 token，首 token 中位数为 300.56 / 1312.32 ms，官方 MLX-LM 为 336.79 / 1309.15 ms。解码仍为 47.46 / 36.25 tok/s，低于官方的 54.09 / 48.35 tok/s。[六方对照与投影回放](docs/validation.md)

## 在 Mac 上运行

验证环境：Apple M5、macOS 26.5.2、Python 3.12、MLX 0.32.4。源码构建需要 `uv`、CMake ≥ 3.27、支持 macOS 26.2 目标及 Metal Performance Primitives 的 Xcode 和 Metal Toolchain（`xcrun -f metal` 可用）。`uv sync` 会编译两套原生扩展。其他设备尚未验证，不支持 CUDA 或 CPU 部署。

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
```

默认使用 `--backend metal`、单轮非思考聊天模板、最多生成 128 个 token。用 `--raw` 直接续写原文，用 `--chunk-size 512` 限制每次预填充的 token 数（默认 2048）。`--stats` 输出到标准错误，速度不包含首 token。只运行推理时可用 `uv sync --locked --no-dev`，随后使用 `.venv/bin/kazebox`。

要对照原来的学习实现，用 `--backend metal-base`；只打开新的量化矩阵乘，用 `--backend metal-w4`。两者均保留原来分页注意力的归约顺序。默认 `metal` 还会使用新的分页注意力，BF16 舍入可能影响接近并列的候选。

## 从哪里读代码

| 任务 | 入口 | 关注点 |
| --- | --- | --- |
| P1-T1 | [快照](src/kazebox/snapshot.py)、[参考录制](benchmarks/reference.py) | 固定权重、分词器、输入、隐藏状态与逐步 logits |
| P1-T2 | [权重映射](src/kazebox/models/weights.py)、[前向](src/kazebox/models/qwen3.py) | 从词嵌入到共享词表投影，逐层比较 |
| P1-T3 | [生成循环](src/kazebox/engine.py)、[会话](src/kazebox/cache.py)、[分页缓存](src/kazebox/paged_kv_cache.py) | prefill、decode、页表和请求释放 |
| P1-T4 | [算子分派](src/kazebox/backends/metal.py)、[C++ 绑定](src/kazebox/extensions/bindings.cpp)、[原生实现](src/kazebox/extensions/src/) | 量化乘、归一化、RoPE、SwiGLU 与注意力 |
| P1-T4 优化 | [新 C++ 入口](src/kazebox/extensions/prefill/prefill.cpp)、[W4](src/kazebox/extensions/prefill/w4.metal)、[分页注意力](src/kazebox/extensions/prefill/paged.metal) | M5 的整组反量化和分页预填充 |
| P1-T5 | [TinyLLM 对齐](benchmarks/parity.py)、[数值校验](benchmarks/validate.py)、[投影回放](benchmarks/prefill.py)、[整机对照](benchmarks/run.py) | 分开看正确性、首 token、解码速度和内存峰值 |

详细说明：[从 Python 追到 TinyLLM 内核](docs/tinyllm.md) · [架构和线程分工](docs/architecture.md) · [实测结果与复现](docs/validation.md)

## 验证

```bash
uv run --locked python -m pytest -q
KAZEBOX_TEST_MODEL=1 uv run --locked python -m pytest -q
uv run --locked python -m benchmarks.reference
uv run --locked python -m benchmarks.reference --check
uv run --locked python -m benchmarks.validate --long --rollout
uv run --locked python -m benchmarks.prefill --output artifacts/projections.json
uv run --locked python -m benchmarks.run --ablate --rounds 5 --output artifacts/benchmark.json
```

第一条只需要小型合成权重。后续命令需要已验证的真实快照。参考录制只需做一次，已有录制直接用 `--check`。运行产物写入本地 `artifacts/`，不会随仓库发布。自研 BF16 路径和 MLX-LM 在接近并列的候选上可能选出不同 token；数值验证和速度对照分开执行。

## 后续方向

1. P2 至 P4：Qwen4 混合架构、自研算子和按预算管理的分层存储。
2. P5 至 P6：多请求调度、推理服务与本地编程助手。
3. P7 至 P9：CUDA 单卡、多卡、预填充与解码分离。

上述阶段尚未实现。P1 不提供跨请求前缀复用、服务端并发调度或工具执行。

源码来源与许可：[TinyLLM](https://github.com/skyzh/tiny-llm) 学习分支（[Apache-2.0](LICENSES/TinyLLM-Apache-2.0.txt)）、[MLX](https://github.com/ml-explore/mlx) 扩展示例（[MIT](LICENSES/MLX-MIT.txt)）。[MLX-LM](https://github.com/ml-explore/mlx-lm) 用于对照。[模型文件](https://huggingface.co/Qwen/Qwen3-4B-MLX-4bit)由使用者按上游许可单独获取。
