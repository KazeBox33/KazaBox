# P1 沿用的 TinyLLM 实现

默认 CLI 和 `Qwen3.load(path)` 均运行 TinyLLM 的 Week 3 分页推理路径。原生扩展随 KazeBox 源码一起构建，运行时不访问学习仓库。需要 MLX 对照时显式指定 `--backend mlx` 或传入 `MLXOps()`。

## 从 Python 到 GPU

以 `RMSNorm` 为例，按以下顺序读：

1. [Qwen3._transform](../src/kazebox/models/qwen3.py) 调用 [MetalOps.rms](../src/kazebox/backends/metal.py)，传入激活、权重和 `eps`。
2. [扩展包](../src/kazebox/extensions/tiny_llm_ext/__init__.py) 先导入 `mlx.core` 注册类型，再从本包的 `_ext` 导入函数。`load_library` 从同一目录加载 `tiny_llm_ext.metallib`，不查找其他已安装的 TinyLLM。
3. [bindings.cpp](../src/kazebox/extensions/bindings.cpp) 的 `NB_MODULE(_ext, m)` 用 `m.def("rms_norm", &tiny_llm_ext::rms_norm, ...)` 把名字绑定到 C++ 函数。
4. [week2_kernels.cpp](../src/kazebox/extensions/src/week2_kernels.cpp) 校验参数，返回带 `Week2RMSNorm` Primitive 的惰性 MLX 数组。求值时 `eval_gpu` 选择内核、绑定 buffer、计算线程数并提交执行。
5. [week2_kernels.metal](../src/kazebox/extensions/src/week2_kernels.metal) 做行归约和缩放。这里没有第二份 Python 内联 Metal 实现。

| 学习内容 | C++ 入口 | GPU 源码 |
| --- | --- | --- |
| W4 embedding、x4 GEMV、SIMD MMA 和优化后的 NAX prefill | [quantized_matmul.cpp](../src/kazebox/extensions/src/quantized_matmul.cpp) | [quantized_matmul.metal](../src/kazebox/extensions/src/quantized_matmul.metal)、[cooperative_matrix.h](../src/kazebox/extensions/src/cooperative_matrix.h) |
| RMSNorm、RoPE、SwiGLU | [week2_kernels.cpp](../src/kazebox/extensions/src/week2_kernels.cpp) | [week2_kernels.metal](../src/kazebox/extensions/src/week2_kernels.metal) |
| Week 2 稠密 FlashAttention，对照用 | [flash_attention.cpp](../src/kazebox/extensions/src/flash_attention.cpp) | [flash_attention.metal](../src/kazebox/extensions/src/flash_attention.metal) |
| Week 3 分页写入、短预填充、解码和分页 MMA，默认使用 | [paged_attention.cpp](../src/kazebox/extensions/src/paged_attention.cpp) | [paged_attention.metal](../src/kazebox/extensions/src/paged_attention.metal) |

## 哪些文件相同

基准是 TinyLLM 学习分支 `complete-week1-boundaries` 的工作区，基于 `38f1028f788e455e63044fc5e424ae27b154b321`，包括当时本地的分页注意力中文注释。不是上游最新版，也不是只取该提交后再格式化的副本。

- [原生目录](../src/kazebox/extensions/) 中的 `CMakeLists.txt`、`bindings.cpp` 及 `src/` 下全部 14 个 C++、头文件和 Metal 文件，与学习工作区逐字节一致。保留原有符号、注释、许可和 `axpby` 示例；示例不参与模型推理。
- [量化](../src/kazebox/backends/quantize.py)、[注意力](../src/kazebox/backends/attention.py)、[分页池](../src/kazebox/paged_kv_cache.py) 从学习版抽取并适配包路径。保留 W4 分派、页表和逐层 KV 的逻辑。生成采用原版同步贪心步骤。
- KazeBox 保留独立的快照校验、权重解析、单请求模型组装、流式 CLI 和会话上限。这里的“一致”指原生源码和指定 Qwen3-4B 工作负载的结果，不表示整套 Python 工程逐字相同，也不包含多请求调度、MoE 或 Agent。

来源：[TinyLLM 许可](../LICENSES/TinyLLM-Apache-2.0.txt)、[MLX 扩展示例许可](../LICENSES/MLX-MIT.txt)。

## 构建与复验

[setup.py](../setup.py) 通过 `mlx.extension.CMakeBuild` 调用原版 [CMakeLists.txt](../src/kazebox/extensions/CMakeLists.txt)。安装后在同一个包目录生成 `_ext.*.so`、`libtiny_llm_ext.dylib` 和 `tiny_llm_ext.metallib`。这些构建产物只进入本地安装或平台 wheel，不提交到 Git。

```bash
uv sync --locked
uv run --locked python -c "from kazebox.extensions import tiny_llm_ext as ext; print(ext._ext.__file__)"
uv run --locked python -m pytest -q tests/test_tinyllm.py
```

仅当需要跨仓库复验时，另行准备**可信、版本匹配**的本地 TinyLLM 学习工作区。只比源码无需编译原仓库；完整对照需要原仓库已编译好的同版本 Python/MLX 扩展和[固定模型](../README.md)。哪怕只改动原文件的注释，严格源码检查也会报出文件名。

```bash
TINYLLM=/path/to/tiny-llm
uv run --locked python -m benchmarks.parity --tinyllm "$TINYLLM" --sources-only
uv run --locked python -m benchmarks.parity --tinyllm "$TINYLLM"
```

[对照程序](../benchmarks/parity.py) 为两份同名扩展启动独立进程，验证实际加载路径。对英文、Python、中文、512/2048 token 整段及各自三段预填充共 7 组输入，逐项比较：

- 首次前向的 embedding 和 36 层输出（分块时取第一块），共 259 个张量；
- 每次前向的完整词表 logits，共 300 个向量，含 4 个非末块结果；
- 共 296 个生成 token，以及 KazeBox 实际流式循环的输出。

张量检查形状、有限值和 BF16 原始位模式的 SHA256，不设数值容差。P1 在 M5 实测 16/16 源文件、7/7 组全部相同。与 MLX-LM 的数值容差和性能比较另见[验证说明](validation.md)。
