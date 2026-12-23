# KazeBox · 风匣

在消费级硬件上研究本地大模型推理，从一个请求的 GPU 执行路径开始。
仓库名为 **KazaBox**，Python 包与命令均为 `kazebox`。

**P1 已实现：** 在 Apple Silicon 上，用一份 Qwen3-4B W4/G128 权重，对比自研 Metal、同一模型的 MLX 算子和官方 MLX-LM 生成循环。支持单请求流式输出、贪心解码、分块预填充、按页寻址的 KV 缓存和 EOS 停止。

运行时自己读取权重、执行 36 层前向、维护请求与采样。MLX 提供张量、内存、调度、残差加法、索引和 argmax 等基础运算；自研算子通过 `mx.fast.metal_kernel` 编译。**mlx-lm 仅用于开发对照**，无需安装 TinyLLM。

## 在 Mac 上运行

验证环境：Apple M5、macOS 26.5.2、Python 3.12、MLX 0.32.4。Metal 矩阵乘使用 Metal 4 的 Metal Performance Primitives（MPP）。其他设备尚未验证，不支持 CUDA 或 CPU 部署。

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

## 从哪里读代码

| 任务 | 入口 | 关注点 |
| --- | --- | --- |
| P1-T1 | [快照](src/kazebox/snapshot.py)、[参考录制](benchmarks/reference.py) | 固定权重、分词器、输入、隐藏状态与逐步 logits |
| P1-T2 | [权重映射](src/kazebox/models/weights.py)、[前向](src/kazebox/models/qwen3.py) | 从词嵌入到共享词表投影，逐层比较 |
| P1-T3 | [生成循环](src/kazebox/engine.py)、[分页缓存](src/kazebox/cache.py) | prefill、decode、页表和请求释放 |
| P1-T4 | [算子分派](src/kazebox/backends/metal.py)、[Metal 源码](src/kazebox/backends/kernels/) | 量化乘、归一化、RoPE、SwiGLU 与注意力 |
| P1-T5 | [数值校验](benchmarks/validate.py)、[整机对照](benchmarks/run.py) | 分开看正确性、首 token、解码速度和内存峰值 |

详细说明：[架构和线程分工](docs/architecture.md) · [测试和复现方法](docs/validation.md)

## 验证

```bash
uv run --locked python -m pytest -q
KAZEBOX_TEST_MODEL=1 uv run --locked python -m pytest -q
uv run --locked python -m benchmarks.reference
uv run --locked python -m benchmarks.reference --check
uv run --locked python -m benchmarks.validate --long --rollout
uv run --locked python -m benchmarks.run --rounds 6 --output artifacts/benchmark.json
```

第一条只需要小型合成权重。后续命令需要已验证的真实快照。参考录制只需做一次，已有录制直接用 `--check`。运行产物写入本地 `artifacts/`，不会随仓库发布。自研 BF16 路径和 MLX-LM 在接近并列的候选上可能选出不同 token；数值验证和速度对照分开执行。

## 后续方向

1. P2 至 P4：Qwen4 混合架构、自研算子和按预算管理的分层存储。
2. P5 至 P6：多请求调度、推理服务与本地编程助手。
3. P7 至 P9：CUDA 单卡、多卡、预填充与解码分离。

上述阶段尚未实现。P1 不提供跨请求前缀复用、服务端并发调度或工具执行。

设计参考：[TinyLLM](https://github.com/skyzh/tiny-llm)、[MLX](https://github.com/ml-explore/mlx)、[MLX-LM](https://github.com/ml-explore/mlx-lm)。[模型文件](https://huggingface.co/Qwen/Qwen3-4B-MLX-4bit)由使用者按上游许可单独获取。
