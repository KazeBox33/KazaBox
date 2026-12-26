# KazeBox 单卡 CUDA

目标是让同一份调度代码跑在 Mac 和 Linux 上。模型用 PyTorch 组织，手写 CUDA C++ 负责量化乘、归一化、位置编码、KV 写入、分页注意力、专家和递归状态更新。不依赖 MLX、vLLM 或 Strata。

## 开始运行

实测环境：Linux，RTX 4090 D 24 GiB（SM 8.9），Python 3.11.5，PyTorch 2.1.1 + CUDA 11.8。需要支持 BF16 的 SM80 及以上 GPU、与 PyTorch 匹配的 CUDA Toolkit（包括 nvcc）、C++ 编译器和 Ninja。项目不会替换已有的 PyTorch 或下载权重。Mac 的 uv 锁文件只针对 Apple Silicon。

在已有 CUDA 版 PyTorch 的 Python 环境下，从项目根目录执行：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
nvcc --version
export TORCH_CUDA_ARCH_LIST=8.9  # 仅限 4090 系列，换卡需调整
export MAX_JOBS=5
python -m pip install . pytest
kazebox verify --model Qwen4-35B-A3B-4bit
kazebox run --backend cuda "用一句话解释 KV 缓存。" --stats
kazebox batch --backend cuda "法国的首都？" "17+25=?" --stats
kazebox serve --backend cuda --port 8000
```

首次调用会用 PyTorch 的扩展机制编译 [csrc](../src/kazebox/cuda/csrc)，之后命中本机编译缓存。服务仅监听回环地址，接口见 [KazeServe](serving.md)。要从源码边改边跑，可以在项目根目录设置 `PYTHONPATH=src`。改动 CUDA 源码后用新进程加载。

| 模型 | 权重与查找路径 | 说明 |
| --- | --- | --- |
| Qwen4-35B-A3B | [mlx-community 4-bit 快照](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209)，`KAZEBOX_QWEN4_W4_MODEL` 或 `weights/Qwen4-35B-A3B-4bit` | 默认，7 个分片，W4/G64，文本模型 |
| Qwen4-35B-A3B BF16 | [Qwen 官方快照](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)，`KAZEBOX_QWEN4_BF16_MODEL` 或 `weights/Qwen4-35B-A3B-BF16` | `--model Qwen/Qwen4-35B-A3B`，33 个分片，文本推理，未二次量化 |
| Qwen3-4B | [Qwen 官方 MLX 4-bit 快照](https://huggingface.co/Qwen/Qwen3-4B-MLX-4bit/tree/52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495)，`KAZEBOX_MODEL` | 增加 `--model Qwen3-4B`，W4/G128，手写课程算子 |

也可用 Hugging Face 的本地缓存或 `--model /path/to/snapshot`。用 `kazebox verify` 校验对应版本的 SHA-256；加载器不自动跑全文件哈希。CUDA 目前不使用 Mac 的混合 2-bit、磁盘前缀文件或 MTP，不支持视觉、多卡、PD 分离。

## 官方原版如何分层

```bash
export KAZEBOX_QWEN4_BF16_MODEL=/path/to/Qwen4-35B-A3B
kazebox verify --model Qwen/Qwen4-35B-A3B
kazebox run --backend cuda --model Qwen/Qwen4-35B-A3B "法国的首都是什么？只回答城市名。" --stats
KAZEBOX_TEST_BF16=1 python -m pytest -q tests/cuda/test_official.py
```

需要完整的本地权重文件（约 113.65 GB）及 `tokenizer-compat/tokenizer.json`。模型加载不执行仓库里的 Python 文件。注意短名称 `Qwen4-35B-A3B` 仍指 Mac 混合量化快照，不能用来选择官方原版。

1. [OfficialReader](../src/kazebox/cuda/official.py) 映射分片，跳过视觉和 MTP。约 5.26 GiB 文本主干常驻显存。按原版布局组装投影，处理居中 RMSNorm，独立保留 DeltaNet 门控归一化。
2. 短语表有 128 块，约 40.96 GB。每个 token 用当前词和前两个词算 16 个行号，按全局行号定位分片和行内地址。每个 token 只传 16 × 128 × 2 = 4096 字节，不含文件系统读放大。
3. [ExpertBank](../src/kazebox/cuda/tier.py) 只处理路由实际选中的专家。比如两条请求都选中第 7 号专家，先把它们排到一起，权重只搬一次，矩阵乘后再按原位置放回。未命中时，gate/up 和 down 共 6 MiB，合并成一次传输。命中时直接用 GPU 缓存。
4. 先给 KV、递归状态和工作区留空间，再均分专家槽位。可用 `--expert-cache-mib 8192` 限制显存缓存，设为 0 只用临时行。宽 prefill 命中数超过容量时，先算完命中行再淘汰，剩余专家仍全部计算。这个动态路径不捕获整步 CUDA Graph。冷读速度依赖存储，尤其是网络盘。
5. 可选 `--expert-host-mib` 为主机锁页内存设上限。默认 0，只轮换 4 个上传缓冲区；正数按需分配，按「层号、专家号」查 LRU，复用前等上一次 DMA 读完。GPU 淘汰后再命中主机，仍需走 PCIe，但不用再从文件取。启动时检查可用内存和 Linux 容器限额，预算过大时拒绝；锁页内存不能由系统回收。

例如在 60 GiB 内存、24 GiB 显存的独占机器上，可尝试 `--expert-host-mib 46080`。这不是最低要求。主机和显存会保留部分重复行，重复输入命中率高不代表换题也快。基准里的 `expert_file_mib` 是逻辑读取量，包含操作系统页缓存命中，不等于物理磁盘流量。

**常驻服务**可以再加 `--warm-experts`。启动时一次读完 60 GiB 的路由专家，GPU 和主机内存各放一部分，不留重复的长期副本。例如 4 槽位、4096 上下文、关前缀时，显存放 16,008 MiB 专家，主机放 45,432 MiB。两层预算合计不足时明确报错，不会自动用掉更多内存。词组表仍在文件里，Linux 下用并发定位读取，减少随机访问引起的预读。首次加载较慢，适合一个进程持续服务多个请求。

```bash
kazebox serve --backend cuda --model Qwen/Qwen4-35B-A3B --expert-host-mib 46080 --warm-experts --max-num-seqs 4 --max-context 4096 --no-prefix-cache
```

交换过程只需要一个额外的 GPU 行：先把选中的主机专家复制到临时行，再把淘汰的显存专家写回刚腾出的主机位置，最后将旧显存位置作为下一个临时行。所有操作在同一条 CUDA 流中按序完成。为避免偶尔命中的专家引起双向搬运，只有当候选专家的衰减热度比旧专家高出 1.25 才会交换，否则算完即释放临时行。不会跳过任何路由，也不改变权重精度。

可在 `--warm-experts` 上加 `--expert-overlap`：把单行临时区换成两组各 8 个专家的缓冲区（共 96 MiB）。路由确定后，传输流上传第 1 组，计算流先算显存命中项；随后一边算第 1 组，一边传第 2 组。两条流在读取新数据和覆盖旧槽位前都要等待对方，不预测路由。并发时收益更明显；单请求只缺一两个专家时，同步开销可能抵消收益。

同权重对照用两个独立的 Python 环境，按顺序运行。第一条用本项目的 PyTorch 环境，第二条在安装 vLLM 的环境中运行，项目源码需在 `PYTHONPATH`。vLLM 使用原生调度器、专家 CPU offload 和 PLE 磁盘映射，按卡上余量调整参数。两边都关闭前缀复用。

```bash
python -m benchmarks.cuda --model Qwen/Qwen4-35B-A3B --expert-host-mib 46080 --unseen --batch 4 --output 16
python -m benchmarks.cuda --model Qwen/Qwen4-35B-A3B --expert-host-mib 46080 --warm-experts --unseen --batch 4 --output 16
python -m benchmarks.cuda --model Qwen/Qwen4-35B-A3B --expert-host-mib 46080 --warm-experts --expert-overlap --unseen --batch 4 --output 16
python -m benchmarks.cuda_vllm --model Qwen/Qwen4-35B-A3B --offload 45 --memory 0.965 --unseen --batch 4 --output 16
```

`--unseen` 用两题预热，再顺序发送 16 道不同的本地小题，每题一次。为固定工作量，计时忽略 EOS，检查答案只取首次 EOS 前的文本。吞吐按所有测量批的总耗时计算。固定合成负载则将 `--unseen --batch 4 --output 16` 换成 `--length 32 128 --batch 1 4 --output 32 --repeat 3`。默认检测重复回放输出一致性；若 vLLM 不一致，`--report-divergence` 仅用于定位差异，不能当作通过。

要测排队和实际停止，将上面的参数换成 `--queued --batch 4 --output 48`。预热两题后一次提交 16 道新题，最多 4 条同时运行，到 EOS 或 48 个 token 后补位。中位首 token 等待时间包含排队。总吞吐只计引擎实际返回的 token（包括 EOS）；两边输出长度可能不同，因此还要比较整队完成时间。两种问答模式都只发一次新题，重复测量请重启进程。

## 先看这条链

```text
LLM.generate / KazeServe
  -> LLMEngine.step -> Scheduler.schedule
  -> CUDA Runner: decode 优先，同长度的 prefill 合批
  -> Decoder.forward_batch: 槽位、位置、页表、可选 PLE 行
  -> Qwen4Cuda._run / Qwen3Cuda._run
  -> torch.ops.kazebox_cuda -> C++ 注册 -> CUDA kernel
  -> 只取每条请求最后一个位置的 logits -> 采样 -> TokenEvent
```

1. [调度](../src/kazebox/scheduler.py) 和 [CUDA 执行器](../src/kazebox/cuda/runtime.py)：默认最多同时运行 4 条请求，每步最多 1024 个 token。支持排队、抢占重算、取消和补位。常驻 W4 按长度分组；官方 BF16 允许不同长度的请求共用一次专家前向。两者都不给较短的输入补假 token，因为这会改变 DeltaNet 的状态。
2. [页池](../src/kazebox/cuda/cache.py)：页长 128。逻辑位置 145 落在第 1 页、偏移 17；若页表是 `[7, 3]`，写入地址就是 `3 * 128 + 17`。前缀分支共享完整页，开始追加时只复制末尾的部分页。每条分支独立恢复卷积窗口和递归矩阵。重复完整提示词可从上次的 logits 重新采样，不复用旧回答。
3. [公共执行流程](../src/kazebox/cuda/decoder.py)：常驻 W4 的单步解码按批大小、是否稀疏选择 CUDA Graph。输入地址固定，每轮只更新 token、页表等数据。新形状首次捕获有开销，`--no-cuda-graph` 可切换为逐算子调用。
4. 先读 [Qwen3](../src/kazebox/cuda/qwen3.py) 的标准 Transformer，再读 [Qwen4](../src/kazebox/cuda/model.py) 和 [混合层](../src/kazebox/cuda/blocks.py)。Qwen4 的 40 层中有 30 层 Gated DeltaNet、10 层 QSA；每层从 256 个专家中选 8 个，并保留一个共享专家。

### 变长请求怎样共用专家

假设当前调度步中 A 解码 1 个 token、B 预填充 48 个、C 预填充前 80 个（尚有 20 个）。[PackedBatch](../src/kazebox/cuda/cache.py) 将 129 个真实 token 排在一起，保留切分长度 `[1, 48, 80]`：

1. 词组表、注意力、卷积和递归状态仍按 3 条序列处理。位置、页表和历史词都取自自己的槽位。
2. 不依赖前后文的投影、路由和专家按 129 行一起算。如果三条都用第 7 号专家，这一层至多上传它一次。
3. 各取末行，只有 A、B 采样。C 只推进缓存，下次继续剩余 20 个。精确前缀命中的请求另走已缓存的 logits，不产生新 token 输入。

合批会改变部分 BF16 矩阵乘的形状，因此不同切块的贪心输出不保证完全相同。基准同时输出全部 token 哈希和 `--unseen` 的首次 EOS 前哈希。

## 从 Metal 到 CUDA

以已有 TinyLLM CUDA 学习实现为起点，对应的 Metal 源码见 [TinyLLM 导读](tinyllm.md)。Metal 的 SIMD group 对应 CUDA 的 warp，threadgroup 对应 block，threadgroup memory 对应 shared memory。保留数据分工和归约思路，不要求两个平台的矩阵指令尺寸相同。

| 入口 | 学习重点 |
| --- | --- |
| [算子注册](../src/kazebox/cuda/ops.py)、[AXPBY](../src/kazebox/cuda/csrc/course_axpby.cu) | Python 查找算子，C++ 用 `TORCH_LIBRARY_FRAGMENT` 声明接口，用 `TORCH_LIBRARY_IMPL` 绑定 CUDA 实现。 |
| [W4](../src/kazebox/cuda/csrc/course_w4.cu) | 一个 uint32 放 8 个码。解码复用输入，按组累加 `scale * dot(x,q) + bias * sum(x)`；预填充把 32×32 输出分给 4 个 warp，各算一个 16×16 的 WMMA 子块。 |
| [逐元素和归一化](../src/kazebox/cuda/csrc/course_pointwise.cu) | RMSNorm 的寄存器缓存和二次读取、RoPE 共享角度、SwiGLU；Qwen4 对 256 维头只旋转前 64 维。 |
| [KV 写入](../src/kazebox/cuda/csrc/course_cache.cu)、[注意力](../src/kazebox/cuda/csrc/course_attention.cu) | 页表寻址，在线 softmax，分段计算与统一最大值后再归并。Qwen4 的 256 维头每个 lane 读取 8 个 BF16 值，一个 warp 处理一个头的一段历史。 |
| [稀疏索引](../src/kazebox/cuda/csrc/index.cu) | 每凑齐 4 个 token 写一次摘要；每页 32 条摘要，最多 3 个尾部 key 随请求保存。超过 512 组后挑出最相关的 512 组，按时间顺序读 KV，再追加未满 4 个的尾部。 |
| [专家](../src/kazebox/cuda/csrc/grouped.cu)、[混合状态](../src/kazebox/cuda/csrc/hybrid.cu)、[残差](../src/kazebox/cuda/csrc/mixer.cu) | GPU 上选择和归组专家，按路由还原原位置。递归矩阵每个 warp 处理一行，每个 lane 持有 4 个 FP32 值。 |

## W4 为什么能装下

- [权重加载器](../src/kazebox/cuda/weights.py) 直接映射原始分片。Qwen4 文本主干及路由专家约 18.39 GiB，专家保持 4-bit，加载时只改内存布局，两个阶段共用同一份 64×64 权重块。
- PLE 词组表约 10.73 GiB，放在主机侧文件映射中。每 token 读取 16 行，每行 16 个权重字加 2 个量化参数字，共 1152 字节，经固定页内存送到显卡。默认预读，`--cold-ple` 关闭预读。文件页可能被操作系统回收；这不是把专家在 SSD 上逐 token 换入换出。
- 先留出 KV、递归状态、前缀快照和临时空间，再用余量缓存部分 BF16 投影。长 prefill 的其他普通投影按矩阵临时展开后走 GEMM，不展开所有专家或整个词表。无历史的 Qwen4 首段可直接走 PyTorch 因果 SDPA；续块、解码和稀疏选择仍读自研页池。
- 单卡上限受空闲显存、请求数和上下文共同约束。Qwen4 默认 4096，配置上限 16384，并非全部并发都能配到上限。预留不足会拒绝启动，先减小 `--max-num-seqs` 或 `--max-context`。

## 4090 D 实测

新实验见 [官方 BF16 同权重对照，以及量化版部署对照](cuda-benchmark.md)。本节保留较早的量化版记录。

2026-12-25，单张 4090 D。下面是**两套实际部署方案**，不是同一份权重的纯框架排名。KazeBox 使用上面的社区 W4/G64 和 BF16 KV；[Strata](https://github.com/Niko1221/Strata/tree/b931c30634583e5db46bb8ef95433b13d588c249) 用 Compact Q4S、PLE Q4 和 FP16 KV。两边都是 Qwen4-35B-A3B，路由专家全驻显存。没有以这两份量化权重测试 vLLM 或 Basalt。

每对数字是 **KazeBox / Strata**。主测每条生成 200 个 token，先预热 1 轮再取 3 轮中位数。最后一列只比较总吞吐。

| 输入 | 并发 | 首 token 延迟 ms | 每请求 decode tok/s | 总吞吐 tok/s | 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 29.5 / 76.0 | 214.0 / 197.3 | 208.5 / 184.4 | +13.1% |
| 128 | 2 | 42.4 / 113.9 | 179.7 / 149.3 | 347.9 / 276.0 | +26.0% |
| 128 | 4 | 66.1 / 186.2 | 141.6 / 110.0 | 543.3 / 400.1 | +35.8% |
| 128 | 8 | 113.5 / 363.4 | 97.3 / 71.0 | 740.8 / 503.2 | +47.2% |
| 128 | 16 | 178.2 / 1030.7 | 56.0 / 39.7 | 854.5 / 524.7 | +62.9% |
| 1024 | 1 | 123.9 / 167.9 | 210.1 / 196.9 | 186.7 / 169.7 | +10.0% |
| 1024 | 2 | 192.6 / 250.2 | 165.5 / 145.0 | 285.0 / 245.6 | +16.0% |
| 1024 | 4 | 390.8 / 414.3 | 123.4 / 106.1 | 397.2 / 348.1 | +14.1% |
| 1024 | 8 | 679.7 / 790.4 | 77.1 / 64.7 | 487.7 / 412.9 | +18.1% |
| 1024 | 16 | 1283.4 / 1565.9 | 43.1 / 37.4 | 537.1 / 461.9 | +16.3% |

长输入补测改为每条生成 128 个 token，预热 1 轮，计时 2 轮，单独列出。两边的单请求 decode 只差约 1%，主要差距来自首 token 等待时间。

| 输入 | 并发 | 首 token 延迟 ms | 每请求 decode tok/s | 总吞吐 tok/s | 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1 | 257.1 / 463.7 | 195.9 / 194.2 | 141.4 / 114.5 | +23.4% |
| 2048 | 4 | 739.7 / 1359.1 | 97.0 / 72.6 | 246.2 / 156.8 | +57.0% |
| 3072 | 1 | 429.3 / 709.0 | 196.9 / 194.1 | 119.1 / 93.9 | +26.9% |
| 3072 | 4 | 1186.4 / 2244.1 | 81.8 / 58.8 | 183.2 / 108.4 | +69.0% |

### 混合长度与不同代码

另取 KazeBox 自身 16 份不同的 Python 和 CUDA 源文件，按顺序截取 128、256、512、1024 个 token，循环分配长度，每条生成 200 个 token。两套 tokenizer 的结果逐行核对，输入一致。同样是 1 轮预热、3 轮测量，均不复用前缀。这里模拟不同的代码续写请求，并非线上用户流量。

| 并发 | 首 token 中位数 ms | 最晚首 token ms | 每请求 decode tok/s | 总吞吐 tok/s | 提升 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 166.1 / 264.6 | 299.1 / 529.7 | 123.6 / 98.1 | 448.7 / 347.9 | +29.0% |
| 8 | 406.3 / 585.5 | 631.6 / 1090.9 | 83.5 / 63.7 | 571.4 / 429.9 | +32.9% |
| 16 | 684.8 / 1122.4 | 1330.9 / 2153.7 | 47.6 / 37.6 | 653.5 / 497.0 | +31.5% |

### 口径与限制

- [输入生成器](../benchmarks/common.py) 重复构造 Python 函数，并拼接固定后缀，不是问答测试集。两边校验同一 tokenizer，复制同一批 token ID 并给每行首 ID 加上行号。贪心生成、忽略 EOS、不复用前缀、不用投机解码。上下文 4096，设定 prefill 上限 1024；实际切块由各自引擎决定。
- 总吞吐 = 全部输出 token 数 / 从提交到整批生成完成的墙钟时间，含排队和 prefill。首 token 延迟取批内中位数；每请求 decode = (输出数 − 1) / 首末 token 时间差，再取批内中位数。其他请求的 prefill 也可能落在这段时间内。16 并发、1024 输入时，最晚一条收到首 token 的时间分别为 2428 和 2956 ms。
- KazeBox 使用进程内调度 API；Strata 经本机标准输入输出执行 GEN/BGEN。都不计加载、编译、分词、HTTP。KazeBox 每组检查多次回放的贪心 token 一致；不要求两个不同量化包生成相同文本。主测 KazeBox 按 16 条请求分配 KV 和状态，长输入补测按 4 条。Strata 1 至 8 并发使用默认构建，16 并发改用官方窗口参数 `STRATA_WINDOW_MAX_T=16`。
- 主测 PyTorch 最大已分配 21.51 GiB、最大保留 21.87 GiB，均非整卡占用。另开前缀缓存，让并发从 1 逐步增至 16 再取消，每种输入重复两轮。普通和稀疏共 32 张图，复用后不再增加；四轮主请求的 37 个 token 均与单独执行一致。整卡已用显存在采样点最高约 22.98 GiB，剩余约 0.54 GiB，建议交互使用从默认 4 并发起步。

### 哪些优化有用

- **CUDA Graph**：相同模型、4 槽位、128 输入、128 输出，单请求 decode 从 eager 的 72.6 提到 216.3 tok/s，首 token 延迟 28.8 和 28.5 ms。主要省的是每步从 Python 重复发起大量小算子的开销。4 并发总吞吐从 272.6 提到 539.4 tok/s。
- **稀疏索引**：缓存已完成的摘要，再让连续 4 个 token 共用一次页表查找。3072 输入、128 输出的单请求 decode 从最初的 176.9 到最终的 196.9 tok/s。同期还调整了路由精度，不能把全部收益归给某一个算子。
- **精确前缀命中**：额外开启前缀缓存，单请求重复 128 和 1024 个完全相同的输入 token 时，首 token 分别约 0.20 和 0.20 ms。这是从已有 logits 重新采样的时间，不能当成新提示词的 prefill 性能。
- **一致性**：小批量路由用同一个 FP32 归约顺序，避免单条、合批切换时 BF16 累加引起的专家选择变化。相同 W4 快照与 Mac `mlx-native` 对照，8 个问题首 token 一致 7 个；每步强制喂相同历史后，40 个位置 top-1 一致 38 个，中心化 logits 余弦均值 0.96087。跨设备、不同 prefill 切块或不同精度不保证逐 token 一致。
- **回答检查**：[18 道本地小题](../benchmarks/local_tasks.py) 使用同一聊天模板，最多 48 个 token，允许 EOS。单请求两边均为归一化匹配 11/18、完全匹配 4/18；KazeBox 4 并发同样为 11/18 和 4/18。样本很小，不说明模型质量等同。
- **课程路径**：Qwen3-4B，128 输入、128 输出，单请求首 token 28.8 ms、decode 189.6 tok/s；4 并发总吞吐 439.5 tok/s。1024 输入的对应数字是 205.6 ms、154.0 tok/s 和 242.5 tok/s。

## 复现实验

在项目根目录运行。默认测试不要求模型；真实模型测试需要先准备对应快照，下面的两个环境变量可以单独开启。

```bash
KAZEBOX_TEST_CUDA=1 KAZEBOX_TEST_CUDA_QWEN3=1 python -m pytest -q tests/cuda
python -m benchmarks.cuda --length 128 1024 --batch 1 2 4 8 16 --output 200 --repeat 3 --chunk 1024
python -m benchmarks.cuda --length 1024 --output 200 --repeat 3 --chunk 1024 --mixed-code --batch 4 8 16
python -m benchmarks.cuda --length 2048 3072 --batch 1 4 --output 128 --repeat 2 --chunk 1024
python -m benchmarks.cuda --batch 1 --tasks
python -m benchmarks.cuda --batch 1 --length 128 1024 --output 32 --repeat 3 --prefix
python -m benchmarks.cuda --length 128 1024 --batch 1 4 --output 128 --repeat 3 --chunk 1024
python -m benchmarks.cuda --length 128 1024 --batch 1 4 --output 128 --repeat 3 --chunk 1024 --eager
python -m benchmarks.cuda --model Qwen3-4B --length 128 1024 --batch 1 4 --output 128 --repeat 3
```

跨平台数值检查：在 Mac 上运行 `python -m benchmarks.cuda_parity mlx-native --save reference.npy`，将结果放在 CUDA 机器的项目目录，再运行 `python -m benchmarks.cuda_parity cuda --compare reference.npy --teacher-force`。两个平台须使用同一 W4 快照、题目和步数。

Strata 是可选的外部对照，不是安装依赖。本次使用 CUDA 12.8、GCC 13.4 和 CMake 参数 `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=89`。按照 [Strata 的模型说明](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/docs/QWEN4_35B.md) 准备 Compact 权重。对照脚本要求 `$PACK` 下有 `pack/`、`Compact.gguf`、`Qwen4-35B-A3B-PLE-Q4.gguf`、`profile.bin` 和 `tokenizer/tokenizer.json`。

```bash
python -m benchmarks.cuda_strata --binary "$STRATA" --pack "$PACK" --batch 1 2 4 8
python -m benchmarks.cuda_strata --binary "$STRATA16" --pack "$PACK" --batch 16
python -m benchmarks.cuda_strata --binary "$STRATA" --pack "$PACK" --length 1024 --output 200 --repeat 3 --chunk 1024 --mixed-code --batch 4 8
python -m benchmarks.cuda_strata --binary "$STRATA16" --pack "$PACK" --length 1024 --output 200 --repeat 3 --chunk 1024 --mixed-code --batch 16
python -m benchmarks.cuda_strata --binary "$STRATA" --pack "$PACK" --length 2048 3072 --batch 1 4 --output 128 --repeat 2 --chunk 1024
python -m benchmarks.cuda_strata --binary "$STRATA" --pack "$PACK" --tasks
```

运行入口：[本机基准](../benchmarks/cuda.py)、[Strata 对照](../benchmarks/cuda_strata.py)、[跨设备数值检查](../benchmarks/cuda_parity.py)。不要同时跑两套引擎；压力较大时先确认空闲显存。
