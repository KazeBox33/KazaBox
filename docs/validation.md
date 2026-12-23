# P1 验证与复现

从[仓库首页](../README.md)准备环境与指定的本地权重，在仓库根目录执行以下命令。
无需下载测试集。所有路径都使用同一份 W4/G128 权重与分词器。测试脚本只写本地目录，不上传结果。

## P1 原生版实测

Apple M5、24 GiB、macOS 26.5.2、MLX 0.32.4、MLX-LM 0.32.2。固定生成 128 个 token，4 轮轮换顺序。首 token 延迟和解码吞吐取中位数，MLX 峰值取最大值。以下结果属于 TinyLLM 原生版，不沿用早期 JIT 版的数据。

| 输入 | 实现 | 首 token (ms) | 解码 (tok/s) | 峰值 (GiB) |
| ---: | --- | ---: | ---: | ---: |
| 512 | KazeBox 原生 | 334.03 | 43.60 | 2.721 |
| 512 | 原 TinyLLM Week 3 | 327.70 | 44.07 | 2.699 |
| 512 | KazeBox MLX 对照 | 321.66 | 48.25 | 2.603 |
| 512 | 官方 MLX-LM | 353.18 | 49.89 | 2.540 |
| 2048 | KazeBox 原生 | 1672.12 | 33.41 | 3.179 |
| 2048 | 原 TinyLLM Week 3 | 1654.73 | 33.79 | 3.122 |
| 2048 | KazeBox MLX 对照 | 1361.13 | 43.16 | 2.862 |
| 2048 | 官方 MLX-LM | 1374.61 | 44.95 | 2.867 |

两种长度下 KazeBox 原生版与原 TinyLLM 的自由生成序列每轮完全相同，解码速度低约 1.1%。[跨仓库校验](tinyllm.md)另核对原生文件、隐藏状态和完整词表 logits。相对官方，原生版解码低约 12.6% 和 25.7%。本轮系统换入 356 页、换出 0 页。端到端比较包含生成调度和缓存管理，不能将差异归因给某一个内核。

对官方固定历史验证，短输入三组均 8/8；512 输入 128/128，2048 输入 127/128，平均 TV 分别为 0.001217 和 0.004715。2048 输入第 75 步出现下文的并列；自由生成与官方整段不同。

## 1. 先验证数据，再比较模型

```bash
uv run --locked kazebox verify
uv run --locked python -m pytest -q
KAZEBOX_TEST_MODEL=1 uv run --locked python -m pytest -q
uv run --locked python -m benchmarks.reference
uv run --locked python -m benchmarks.reference --check
uv run --locked python -m benchmarks.validate --long --rollout
uv run --locked python -m benchmarks.validate --isolate
```

- `verify` 检查[四个文件的 SHA256](../src/kazebox/snapshot.py)及分片布局。普通 `run` 不重复计算整份权重的哈希。
- 默认测试在 Apple GPU 上使用小型合成权重，包含乱序页表、边界 tile、因果掩码、无效页填 NaN、EOS 及异常释放。开启 `KAZEBOX_TEST_MODEL` 后还检查真实聊天模板与逐 token 流式输出。
- 首次运行 [reference](../benchmarks/reference.py) 用 MLX-LM 录制英文补全、Python 补全和中文三个短输入。不加聊天模板。每个样本保存输入 ID、嵌入、36 层隐藏状态及 8 步贪心 logits。已有录制时只执行 `--check`，它重新计算并逐项核对，不覆盖文件。
- [validate](../benchmarks/validate.py) 先检查自建模型的 MLX 算子路径，再检查 Metal。可用 `--backend metal` 单独检查后者。短样本的第一步要求 top-1 一致，隐藏状态、logits、缓存与完整重算对比的余弦相似度不得低于 0.99。MLX 路径还要求逐层结果完全一致，末位单独投影的首步绝对误差不超过 0.0625。单个算子的误差上限在 [Metal 测试](../tests/test_metal.py) 中按类型定义。
- `--long` 额外对照自建 MLX 前向：先整段计算，再保留最后 37 个 token 分块续算，检查最后位置的 top-1 和余弦相似度，并用相同的输入跨页继续解码 4 步。
- `--rollout` 额外加载一份官方模型，仅用于数值诊断，不参与性能测试。对每种长度，从 MLX-LM 的实际生成循环捕获 128 步 logits，逐步把**官方选出的 token** 送入待测模型。这样即便某一步选项不同，下一步仍然比较相同的历史。
- `--isolate` 单独运行，不依赖录制。用同一个 2048 + 128 输入，在 KazeBox 的 MLX 路径中每次只切换一项：Embedding、GEMV、GEMM、RMSNorm、RoPE、SwiGLU、首次稠密注意力或分页路径（包括缓存写入和分页注意力）。打印实际调用数。此负载中 GEMM 用于整段预填充，GEMV 用于词表投影和单行解码。

## 2. 如何判断差异

短样本固定前缀最多允许一次近似并列，不能将它计作命中。若两条路径选出的候选在任一方相差超过 0.25，验证会失败。长序列诊断同时打印固定前缀命中数、原始 logits 的平均与最小余弦、最小余弦对应步数，以及归一化后分布的总变差距离 `TV = 0.5 × sum(abs(p - q))`。TV 越接近零，词表概率分布越接近。原始 logits 对共同偏移敏感，不能用短样本的余弦门限代替整段生成质量。

长样本和隔离实验沿用同一套回归标准：完整 128 步、无非有限值、固定前缀 top-1 至少 127 次命中、未命中时两侧候选差均不超过 0.25、平均 TV 不超过 0.01。这是针对固定输入的工程检查，不是通用质量保证。

例如，某一步官方对两个候选给出 27.5 和 27.375，Metal 的 BF16 输出为 27.5 和 27.5。此时贪心选择可能不同。固定前缀命中数衡量相同条件下的选择，**不代表自由生成只差一个 token**。自由生成是否整段相同要看下一节的哈希对照。

## 3. 运行端到端对照

```bash
uv run --locked python -m benchmarks.run --lengths 512 2048 --tokens 128 \
  --rounds 6 --output artifacts/p1.json

# 有可信且已编译的对应版本 TinyLLM 工作区时，可复现上面的四方对照：
uv run --locked python -m benchmarks.run --lengths 512 2048 --tokens 128 \
  --tinyllm /path/to/tiny-llm --rounds 4 --output artifacts/p1-native-comparison.json
```

[固定工作负载](../benchmarks/run.py) 将编号递增的 Python 检查函数逐段编码，按 token 截断后拼接同一段函数补全提示。它用来测延迟和吞吐，不评判生成代码质量。每次固定生成 128 个 token，忽略 EOS；交互 CLI 则正常停在 EOS。脚本会校验各后端收到相同的 token ID，并拒绝覆盖已有报告。

| 后端 | 比较对象 |
| --- | --- |
| `metal` | KazeBox 模型、生成循环和 TinyLLM 原生算子、逐层物理页池 |
| `tinyllm` | 可选。原仓库的 `Qwen3ModelWeek3`、独立原生扩展和页池，沿用同步贪心步骤，排除文本处理与打印 |
| `mlx` | KazeBox 的同一模型结构和生成循环，改用 MLX 算子和独立缓存 |
| `mlx-lm` | 官方模型、缓存及 `generate_step`，保留其原生预填充策略、流水线和对数概率计算 |

每轮轮换后端顺序，每种输入和后端使用独立进程。先以相同长度预热一次，再计一次热请求。不同时运行其他 GPU 任务。输入已分词，输出到 token ID 为止，不计文本解码、终端打印、网络或工具调用。

| 报告字段 | 统计口径 |
| --- | --- |
| `load_ms`、`first_ttft_ms` | 进程内加载模型时间与首次请求首 token 时间，分别记录；不清空系统文件缓存，不代表冷盘读取 |
| `ttft_ms`、`prompt_tps` | 热请求从提交到首 token；输入长度除以该时间是有效预填充速度，并非单算子速度 |
| `decode_tps`、`tpot_ms` | 127 除以首末 token 时间差，以及这 127 个间隔的平均毫秒数；各项跨轮取中位数 |
| `itl_p95_ms`、`itl_samples` | 汇总所有逐 token 间隔后按最近秩取 P95；6 轮共 762 个相关样本，不是独立请求的 P95 |
| `peak_gib`、`rss_peak_gib` | 预热后重置的 MLX 分配峰值与 macOS 进程全程 RSS 高水位，跨轮取最大值；统一内存下二者不可相加 |
| `system_swap_pages` | 整轮实验前后 `vm_stat` 系统换入、换出页数的差，包含其他进程，不能归因于某一后端 |
| `stable_tokens`、`matches_mlx_lm`、`matches_tinyllm` | 同一路径跨轮是否一致、输出是否与对应参考的完整序列相同。仅在运行相应参考时报告 |
| `kernel_calls` | 原生版 Python 算子请求计数，不是 GPU 耗时或底层 dispatch 总数。上述每次热请求含 36 次 `paged_mma` 和 4572 次 `paged_decode` |

默认 Metal 路径不静默切换到 MLX 的量化乘、归一化或注意力。原生扩展处理分页写入与读取；MLX 提供内存、张量操作、残差加法、采样运算和惰性调度。见[架构说明](architecture.md)与[原生构建流程](tinyllm.md)。
