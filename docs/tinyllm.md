# KazeBox 沿用的 TinyLLM 实现

默认 CLI 和 `Qwen3.load(path)` 沿用 TinyLLM 的 Week 3 分页推理路径，在指定 M5 上为长预填充加入两个独立的原生算子。用 `--backend metal-base` 或 `MetalOps(mode="metal-base")` 可运行未优化的学习版。原生扩展随 KazeBox 源码一起构建，运行时不访问学习仓库。需要 MLX 对照时显式指定 `--backend mlx` 或传入 `MLXOps()`。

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
| Week 3 分页写入、短预填充、解码和原版分页 MMA | [paged_attention.cpp](../src/kazebox/extensions/src/paged_attention.cpp) | [paged_attention.metal](../src/kazebox/extensions/src/paged_attention.metal) |
| KazeBox 新增：M5 长预填充，独立于上述原生文件 | [prefill.cpp](../src/kazebox/extensions/prefill/prefill.cpp) | [w4.metal](../src/kazebox/extensions/prefill/w4.metal)、[paged.metal](../src/kazebox/extensions/prefill/paged.metal) |
| KazeBox 新增：M5 批量解码，仍使用相同的物理页格式 | [batch.cpp](../src/kazebox/extensions/prefill/batch.cpp) | [batch.metal](../src/kazebox/extensions/prefill/batch.metal) |

## 哪些文件相同

基准是 TinyLLM 学习分支 `complete-week1-boundaries` 的工作区，基于 `38f1028f788e455e63044fc5e424ae27b154b321`，包括当时本地的分页注意力中文注释。不是上游最新版，也不是只取该提交后再格式化的副本。

- [原生目录](../src/kazebox/extensions/) 中的 `CMakeLists.txt`、`bindings.cpp` 及 `src/` 下全部 14 个 C++、头文件和 Metal 文件，与学习工作区逐字节一致。保留原有符号、注释、许可和 `axpby` 示例；示例不参与模型推理。
- [prefill/](../src/kazebox/extensions/prefill/) 是独立新增的目录，不在这 16 个文件之内。`metal-w4` 只打开整组 W4 投影；`metal` 再启用 MPP 分页预填充。具体条件见[架构说明](architecture.md)。
- [量化](../src/kazebox/backends/quantize.py)、[注意力](../src/kazebox/backends/attention.py)、[分页池](../src/kazebox/paged_kv_cache.py) 从学习版抽取并适配包路径。保留 W4 分派、页表和逐层 KV 的逻辑。生成采用原版同步贪心步骤。
- [固定槽位循环](../src/kazebox/batch.py) 和 [批处理缓存](../src/kazebox/kv_cache.py) 延续 Week 3 Day 1 至 Day 5 的执行方式。多个请求共用同一套模型参数，每个请求用一份 `SessionState` 管理各层页表。原版的终端进度条和增量文本预览没有移植，改成完成时解码。学习版用 `metal-base`；新增的引擎和加速路径见[批处理说明](batching.md)。
- 快照校验、权重解析、模型组装、CLI 和会话上限由 KazeBox 实现。“一致”指原生源码和指定 Qwen3-4B 工作负载的结果，不表示 Python 工程逐字相同。可选的 MoE、推测解码和 Agent 不在本次批处理范围内。

来源：[TinyLLM 许可](../LICENSES/TinyLLM-Apache-2.0.txt)、[MLX 扩展示例许可](../LICENSES/MLX-MIT.txt)。

## 构建与复验

[setup.py](../setup.py) 通过 `mlx.extension.CMakeBuild` 分别构建[原版](../src/kazebox/extensions/CMakeLists.txt)和[预填充扩展](../src/kazebox/extensions/prefill/CMakeLists.txt)。前者在 `tiny_llm_ext/` 里生成 `_ext.*.so`、`libtiny_llm_ext.dylib` 和 `tiny_llm_ext.metallib`；后者在 `prefill/` 里生成 `_prefill.*.so` 和 `kazebox_prefill.metallib`。这些构建产物只进入本地安装或平台 wheel，不提交到 Git。

```bash
uv sync --locked
uv run --locked python -c "from kazebox.extensions import tiny_llm_ext as ext; print(ext._ext.__file__)"
uv run --locked python -m pytest -q tests/test_tinyllm.py tests/test_prefill.py
```

仅当需要跨仓库复验时，另行准备**可信、版本匹配**的本地 TinyLLM 学习工作区。只比源码无需编译原仓库；完整对照需要原仓库已编译好的同版本 Python/MLX 扩展和[固定模型](../README.md)。哪怕只改动原文件的注释，严格源码检查也会报出文件名。

```bash
TINYLLM=/path/to/tiny-llm
uv run --locked python -m benchmarks.parity --tinyllm "$TINYLLM" --sources-only
uv run --locked python -m benchmarks.parity --tinyllm "$TINYLLM" --batch
uv run --locked python -m benchmarks.parity --tinyllm "$TINYLLM" --backend metal-base
uv run --locked python -m benchmarks.parity --tinyllm "$TINYLLM" --backend metal-w4
```

[对照程序](../benchmarks/parity.py) 为两份同名扩展启动独立进程，验证实际加载路径。`--batch` 用 4 条中英文及代码提示、2 个槽、每次 6 个 prompt token、总长上限 40，核对 token ID、文本、完成顺序以及每层页是否释放。单请求模式对英文、Python、中文、512/2048 token 整段及各自三段预填充共 7 组输入，逐项比较：

- 首次前向的 embedding 和 36 层输出（分块时取第一块），共 259 个张量；
- 每次前向的完整词表 logits，共 300 个向量，含 4 个非末块结果；
- 共 296 个生成 token，以及 KazeBox 实际流式循环的输出。

张量检查形状、有限值和 BF16 原始位模式的 SHA256，不设数值容差。P1 在 M5 实测 16/16 源文件一致，`metal-base` 和 `metal-w4` 各 7/7 组完全相同。默认 `metal` 的分页注意力归约顺序已变，不声称逐位一致；与 MLX-LM 的数值容差和性能比较见[验证说明](validation.md)。
