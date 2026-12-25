# P4：在 24 GiB Mac 上运行 Qwen4-35B-A3B

本页保留 P4 原始实验。后续的 [Gather QMM、SSD 并发读取、原生 MTP 和固定重放](qwen4-pipeline.md) 有独立的消融和端到端数据。下面的 `--lookup-window` 是文本匹配，不是 MTP。

KazeTier 管理的是**哪一行专家权重放在哪儿**，不会改变路由结果。模型、采样和 HTTP 服务仍是 KazeBox 自己的实现。这是文本路径，不启用视觉、额外的预测模型或多卡。

## 先跑起来

在仓库根目录执行 `uv sync --locked`。需要 Apple Silicon、Metal 和至少 24 GiB 统一内存。每次只运行一个大模型进程。

| 目标 | 快照 | 建议起点 |
| --- | --- | --- |
| 短请求和低延迟 | [混合量化](qwen4.md) | `--model Qwen4-35B-A3B`，主干和专家常驻，PLE 表按需读 |
| 保留社区 4-bit 权重 | [W4/G64](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) | `--model Qwen4-35B-A3B-4bit`，专家缓存默认 4 GiB |
| 给其他应用留空间 | 两种均可 | `--expert-cache-mib 2048`；设 0 只保留当层所需的暂存区 |
| 较长的单请求 | 两种均可 | `--max-context 32768` 或更大，输入、模板、预留输出都算在内 |
| 对着同一段代码换问题 | 两种均可 | `run --prompt-file prompt.txt --prefix-cache artifacts/code.safetensors --stats` |

第二个快照是对 [Qwen 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的社区量化，不是官方 BF16 原权重。已下载时跳过第一条。也可以设置 `KAZEBOX_QWEN4_W4_MODEL` 指向已有目录。别名不会自动换用另一份量化。

```bash
uv run --locked hf download mlx-community/Qwen4-35B-A3B-4bit \
  --revision 8f55c0174eea7d6ee46ccaefdc1b59b219800209 \
  --local-dir weights/Qwen4-35B-A3B-4bit
uv run --locked kazebox verify --model Qwen4-35B-A3B-4bit
uv run --locked kazebox run --model Qwen4-35B-A3B-4bit "只给答案：17 加 25 等于几？" --stats
uv run --locked kazebox run --model Qwen4-35B-A3B-4bit --max-context 32768 \
  --prompt-file prompt.txt --max-tokens 256 --stats
uv run --locked kazebox batch --model Qwen4-35B-A3B-4bit --expert-cache-mib 2048 \
  "什么是稀疏注意力？" "简述 MoE。" --stats
uv run --locked kazebox serve --model Qwen4-35B-A3B-4bit --backend mlx-native --no-prefix-cache
```

`--prompt-file` 读取一份 UTF-8 文本，正文与问题都放在文件里，不能再同时传入命令行提示。默认仍使用对话模板；纯续写用 `--raw`。服务端的请求模型名仍是 `Qwen4-35B-A3B`。SDK 持有文件和预取线程，推荐用 `with`。SDK 直接传字符串时不套聊天模板。

```python
from kazebox import LLM, SamplingParams

with LLM(
    "Qwen4-35B-A3B-4bit", backend="mlx-native", enable_prefix_caching=False, expert_cache_mib=4096
) as runner:
    response = runner.generate(["def is_even(n):"], SamplingParams(max_tokens=32))
    print(response[0].text)
    print(runner.engine.model.tier.metrics())
```

### 同一份代码，换问题

把不变的材料放在文件前面，问题放在最后。第一次用一个不存在的路径，第二次只换问题，两个进程都指向这个文件：

```bash
uv run --locked kazebox run --model Qwen4-35B-A3B-4bit --max-context 32768 \
  --prompt-file prompt.txt --prefix-cache artifacts/code.safetensors --stats
```

这是可选的**单请求磁盘前缀**，与专家缓存和服务端的内存前缀分开。第一次取对齐到完整计算块的最长前缀，保留至少一个输入计算 logits，最多存 16,384 个 token。只保存 QSA、DeltaNet、卷积窗口和 PLE 历史，不缓存答案。文件里有输入派生状态，请仅使用自己信任的私有目录，不应共享或入库。

- `saved`：第一次计算并写入，约 62 MiB 加每位置 20.6 KiB；`hit`：恢复原状态，只对尾部做预填充。计时包括文件读写。
- `miss`：前缀 ID、模型版本、后端、分块或计算环境不符，重新计算完整输入，不覆盖原文件。换路径可建立新前缀。两个进程同时建立时先发布的文件保留，另一方显示 `race`。
- `short`：连一个完整块和一个尾部 token 都放不下。命中按模型实际分词判断，改变开头、模板或已缓存的问题内容都可能失配。要复用多个问题，让首次输入的末尾包含足够的未缓存材料。

## 一个 token 会读多少

```text
四路残差 -> 混合 -> 注意力 -> MoE 路由 [B,T,8]，每层 256 选 8
                                  |
                        同一层合并并去重专家 ID
                           /          |          \
                 常驻热行命中    预取命中       缺失行
                       |         备用缓冲区     SSD 上的原始分片
                       |             |          preadv
                       +-------------+-----------+
                                     |
                          原专家 ID -> 局部槽号
                                     |
                 gate / up -> SwiGLU -> down -> 按原分数加权
                                     |
                           加共享专家 -> 下一层
```

- **同一块内存。** Apple Silicon 的 CPU 和 GPU 共享物理内存，没有单独一份显存。先放常驻主干，再预留系统余量、活跃会话、快照、工作区，剩下的空间才给专家。缓存参数是上限，不是进程大小。实际可用容量看 `capacity_bytes`。
- **两类按需读取。** PLE 由相邻 token 哈希决定，每次只查 16 行。混合版用 Q3 行文件，W4 直接映射原分片中的 16 张表。专家由本层隐状态决定。每个专家有 gate、up、down 三个矩阵，各含打包码、scale 和 bias；不把文件全量转成 BF16。
- **算个例子。** W4 每个专家为 `3 × 2048 × 512 × (4/8 + 4/64) = 1,769,472 B`。一层 8 个、40 层共 540 MiB 的逻辑需求。4 GiB 平均每层能留约 60 个。若按字节命中 85%，剩约 81 MiB 要从缓存外找，不等于 SSD 一定读 81 MiB，macOS 文件缓存也可能命中。
- **不会少算。** 缓存满时按近期热度淘汰；一次需要的去重行比槽多时，改用当层暂存区，算完只留下热行。MLX 原矩阵的专家数是 256，压缩槽号不能让它意外切换归约方式。进入下一层前等路由求值，保证不会覆盖 GPU 仍在用的行。
- **留哪些行。** 单步解码把旧热度乘 0.9，再给用到的专家加分。长度超过 8 的预填充，整段使用频率和最近 32 个位置的衰减频率各占一半，按长度衰减旧历史。这样同样是 8 次以上，常用和刚用过的专家仍能区分开。只影响下次是否需要读盘，不改路由分数或 Top-8。
- **可选预取。** `--expert-prefetch` 用独立缓冲区和一个后台任务。长提示参考前一段同层的实际路由；单步解码预估下一层。低命中会减少预测或暂停。猜错不会挤掉热行；后台读取失败则重读真正缺少的行。开关默认关闭，是否加速要测。
- **分块与调度。** 计算块默认 128，离线最多合并 16,384 个位置的同层专家请求。QSA 共用一次 K/V 拼接，但保留每个计算块的索引和归约。服务每步默认 1,027 个 token，最多 4,099 个，先给其他解码请求留位置。稳定模式最多缓存两份不超过 16,384 个 token 的完整前缀状态，超出的部分继续正常计算。
- **上下文和并发。** 默认 4,096；超过该值自动分层。未指定预算时，分层专家缓存默认 4 GiB，超过 32K 降为 2 GiB，超过 64K 降为 1 GiB。上限按 `min(4, max(1, 32768 // context))` 个并发会话估算。10 层 QSA 的 K/V 和索引摘要每个位置约 20.6 KiB，另有每会话约 62 MiB 的固定状态。上下文是总预算，不是一次性分配的张量大小。
- **稀疏注意力。** [M5 的快路径](../src/kazebox/models/qwen4/sparse.py)在非负 FP32 分数上逐字节筛出第 512 大的阈值，同分保留靠后的块，按时间顺序输出。原生模式单步解码从 4,096 开始分开存放长前缀和短尾，每 1,024 步合并，直接访问选中的四词元块和不完整尾部。仍按 [MLX 0.32.5 的 64 路归约](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/scaled_dot_product_attention.cpp)计算。设备、版本或分区配置不匹配时回落。保存、恢复会话的格式不变。
- **候选验证。** 单请求 `mlx-native` 可加 `--lookup-window 8`，从当前请求已经出现的文字或连续编号中提出候选，验证窗口含当前输入，范围 2 到 8。M5 对适用的 G64 权重用双行或四行共享读取。拒绝时一起恢复 QSA、DeltaNet、卷积和 PLE，不能只截短 K/V。每个输出都由目标模型贪心选出。它会带来突发输出，不能用相邻 token 间隔中位数代替整体生成速度。

阅读顺序：[分片与格式](../src/kazebox/models/qwen4/weights.py) → [容量和热度](../src/kazebox/memory/policy.py) → [放置与错误处理](../src/kazebox/memory/tier.py) → [行缓存](../src/kazebox/memory/rows.py) → [并行 I/O](../src/kazebox/extensions/prefill/rows.cpp) → [实际 MoE](../src/kazebox/models/qwen4/blocks.py) → [后缀验证](../src/kazebox/models/qwen4/verify.py)。

## 实验方法

输入由 [fixed_input](../benchmarks/common.py) 生成，拼接带编号的短函数并固定末尾问题。**是高度重复的代码续写，不是公开测试集或常规聊天。** 准确度另用 [18 道本地题](../benchmarks/local_tasks.py) 做冒烟检查，按代码求值、字段提取、JSON 各 6 题。保留原回答和严格匹配结果；宽松匹配只剥成对格式，JSON 比较解析后的值，不执行模型输出。

| 口径 | 含义 |
| --- | --- |
| 首次请求 | 新进程加载后第一次生成，不清操作系统缓存，启动和请求分开计时 |
| TTFT | 发送第一批输入到得到第一个输出的时间；HTTP 从客户端发送算到首段非空内容 |
| Decode tok/s | `(输出数 - 1) / (末 token 时间 - 首 token 时间)`，不包括预填充 |
| 端到端 tok/s | 输出数 / 从请求开始到末 token 的时间；HTTP 按并发整批算到流结束 |
| 内存 | MLX 峰值与进程峰值 footprint 是不同指标，均不等于全系统驻留量。文件映射、OS 缓存、压缩和其他进程另算 |
| I/O | 逻辑行需求、进程归因的文件读取量、整机读盘和换页分别记录。预取命中不重复计为缓存命中。离线路由回放只估算命中率，不估算吞吐 |

`/metrics` 的 `kazebox_expert_*` 指标按服务实例累计。每阶段可验证 `requested_bytes = hit_bytes + demand_bytes + useful_bytes`。总主动读入的专家字节数是 `demand_bytes + prefetch_bytes`。

## 本机实测

2026-12-24 至 25 日，新加坡时间。Apple M5、24 GiB、macOS 26.5.2、MLX 0.32.5。以下均为本机实跑，分阶段测量。机器有其他应用，文件缓存、可用内存和时钟状态不固定。下文问答、容量、长上下文和 2,048 前缀为调整预填充热度前的记录；新策略另列。混合常驻不走专家淘汰。区分同权重引擎对照、不同量化的部署对照和同一会话热回放。

### 先看常用场景

[中英问答](../benchmarks/dialogue.py)每种配置 4 题 × 3 轮，贪心、最多 96 个输出，每档 3 次遇停止符、9 次达到上限。TTFT 是中位数；两列速度都是总 token 数除以对应总时长，含模型发出的停止符。

| 本地部署 | 后缀窗口 | 输出总量 | TTFT (ms) | Decode (tok/s) | 端到端 (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| KazeBox 混合常驻 | 关 | 1077 | 183 | 38.88 | 36.18 |
| KazeBox 混合常驻 | 8 | 1077 | 186 | 37.53 | 34.93 |
| KazeBox W4 | 关 | 1080 | 1033 | 19.61 | 15.96 |
| KazeBox W4 | 8 | 1080 | 1056 | 18.57 | 15.40 |
| Strata Compact | 关 | 1086 | 1170 | 23.29 | 18.49 |
| Strata Compact | 8 | 1086 | 539 | 29.29 | 25.31 |

- 三套的输入 ID 一致，各自切换验证前后 12 条生成 ID 均一致。Strata 两档在不同时间独立运行。不同量化、不同访问协议，不能据此说同一模型提速了多少。日常问答优先关闭候选验证。
- 固定代码输入 512、输出 128 的三轮中位数：混合常驻开验证前后解码 **30.78 → 60.73** tok/s，W4 实际 4 GiB **18.19 → 28.53**，Compact 开启时 38.30。混合常驻 P95 输出间隔也从 35.0 增到 117.8 ms。输入改为 128 时开验证的解码分别是 39.41、19.92、51.59。此处包含连续编号、反复生成同一函数等行为，不宜外推。
- [18 道题](../benchmarks/local_tasks.py)规范化通过数（代码、提取、JSON）：混合 9（1+3+5）、W4 10（1+3+6）、Compact 13（2+5+6）；严格通过数分别是 3、3、6。样本不足以证明某种量化更聪明。
- W4 与独立 MLX-VLM 参考在原生、稳定两种模式各测 5 组；每组 40 层 BF16 激活与合计 12 份全词表分数一致。稳定模式对照固定归约方式。测试还核对了跨分块、分支恢复、异长批处理、候选拒绝、关闭服务后卸载权重。

### 同权重 HTTP：接近 vLLM Metal，但双路仍有差距

混合量化 `d546f85a`，每路输入 512、强制输出 128，关闭前缀复用和候选验证。每步上限 144 个 token，客户端测 SSE，3 轮取中位数。对照 [P2 的 vLLM 0.35.0 与 Metal 开发版环境](qwen4.md#验收与复现)。下表全部按 KazeBox / vLLM Metal 排列。

| 并发 | 整批输出 (tok/s) | 吞吐相对差 | 首段正文 (ms) | 后续间隔 (ms) | 首段 P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.05 / 27.71 | +1.2% | 870 / 1002 | 28.98 / 28.50 | 882 / 1004 |
| 2 | 36.38 / 37.29 | -2.4% | 1315 / 1573 | 44.61 / 41.30 | 2105 / 1905 |

9/9 条拼接后的正文摘要一致。单路 3 条、双路 6 条，请求数很少，P95 只说明这批里出现过慢请求。双路两边确有同时输出，KazeBox 首段中位数更低，但尾延迟和平均后续间隔仍落后。这里没有让 vLLM 在 24 GiB 上全量装入 W4。

### 长上下文与重复提问

W4 在本机验证的单请求上限是 **131,072 个总位置**，不等于上游配置声明的 1,048,576。长输入优先用文件。下面是按使用场景分开的实测，不是同一次测速的长度曲线。

| 场景 | 实际专家缓存 | 首字 (s) | Decode (tok/s) | 进程峰值 (GiB) | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| 4,064 代码 + 32 | 3.44 GiB | 18.36 | 14.23 | 6.58 | 三轮中位数，峰值取最大 |
| 131,040 代码 + 32 | 1.00 GiB | 612.35 | 6.74 | 7.56 | 单轮，预填充 214 tok/s |
| 131,040 日志 + 预留 32 | 1.00 GiB | 284.40 | 6.07 | 7.56 | 单轮，6 位数字加 EOS |

日志检索在第 65,506 个位置附近插入标记，种子 733，回答 `537148` 完全匹配。相同输入另一次首字 516.93 秒，不是多道独立题。代码和日志两次分别有约 94.9 / 102.0 GiB 的进程归因读盘，整机换出增量为 0，但有换入。这是能运行的边界，不是交互推荐值或长文理解能力证明。

**QSA 解码消融。** 32,736 输入、32 输出，从同一份已算好的状态交替回放。每条路径先热身一轮、再取三轮中位数，31 步全词表分数逐步相等。4 GiB 缓存下遮罩 / 稀疏索引是 13.23 / 22.67 tok/s，2 GiB 为 10.67 / 17.40，实际只剩 376 MiB 时反而是 8.02 / 4.82。回放会加热专家缓存，低内存时 I/O 波动很大。不能直接和 Strata 端到端的 32,736 + 32（开后缀，首字 37.68 秒，解码 28.90 tok/s，三轮整机换出合计约 1.69 GiB）比较。

**磁盘前缀对照。** W4 缓存约 4 GiB，2,048 个相同代码 token，随后 17 个问题 token，每轮换参数，强制输出 16 个。首次计算并写入 102.8 MiB，首字 10.30 秒。另做 4 轮完整重算和读取交替对照，四对输出 ID 全部相同。中位数：首字 10.19 → 0.46 秒，整条请求输出 1.34 → 11.10 tok/s，进程归因读取 8.89 → 0.91 GiB。整机换出增量为 0。电池供电，完整首字在 7.85 至 12.77 秒间波动，命中在 0.24 至 0.71 秒间。只代表重复前缀，不是新提示或纯解码加速。

**跨进程复核。** 调整热度后用 `--prompt-file` 分三次启动，合成日志共 330 个输入 token。问 worker 1 时首次保存 256 个位置，正确回答 4；换问 worker 2 时命中，回答 6，首字 2.71 秒；第三次关闭磁盘前缀，仍回答 6，首字 5.53 秒。每次只生成一位数字和 EOS，不用它们估算持续解码速度。

### 预填充热度的影响

[实际路由回放](../benchmarks/placement.py)只跑一次模型，每条从空缓存开始模拟。旧版对每个专家单次增加的热度封顶 8，新版混合整段频率和尾部频率。7 条调试输入是上面的 4 个问题加 128、512、2,048 三条合成代码，每条 64 个解码步。另用未参与策略选择的 18 条短题，每条 24 步，均强制长度。表内是解码期间**缺少的专家行数**，不是物理 I/O 次数。

| 预算 | 7 条：旧 → 新 | 减少 | 18 条：旧 → 新 | 减少 |
| --- | ---: | ---: | ---: | ---: |
| 1 GiB | 66,155 → 65,300 | 1.29% | 64,004 → 63,051 | 1.49% |
| 2 GiB | 41,482 → 39,880 | 3.86% | 45,708 → 44,030 | 3.67% |
| 4 GiB | 21,724 → 20,046 | 7.72% | 28,867 → 28,160 | 2.45% |
| 6 GiB | 12,799 → 12,058 | 5.79% | 20,822 → 20,640 | 0.87% |

4 GiB 下 7 条共请求 143,360 行，逻辑缺失量从 35.80 降到 33.03 GiB。18 条共请求 138,240 行，13 条改善、5 条变差。电池供电下新策略单独跑 4 题 × 3 轮、关闭后缀验证，1,080 个输出和之前逐 token 相同；首字 2.72 秒，解码 9.79、端到端 7.79 tok/s。该轮未和开验证的请求交替，不能拿它与早先的 19.61 tok/s 相减来判断策略效果。

**单独计时的策略对照。** 电池供电，同一进程复用主干和 4 GiB 专家槽位，逐请求清空逻辑驻留和热度，不清系统文件缓存。7 条输入各跑 2 轮，轮换谁先执行，强制输出 33 个 token。每种策略 14 条、462 个输出，14 对 ID 全部相同，整机换出增量为 0。

| 策略 | 解码逻辑读取 (GiB) | 累计等待读取 (s) | 首字中位数 (s) | Decode (tok/s) | 端到端 (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 次数封顶 | 41.60 | 11.62 | 3.48 | 8.43 | 3.95 |
| 整段与尾部混合 | 36.17 | 10.59 | 3.39 | 8.95 | 4.11 |

本轮解码逻辑缺失减少 13.06%，448 个解码步除以总解码时间，速度提高 6.21%；端到端提高 3.99%。14 对里 8 对解码更快，不能保证每条变快。这个对照的解码长度是回放实验的一半，预填充刚结束时的热度影响更大。

### 缓存与首字

P4 容量扫描，128 或 512 输入、32 输出。每档独立加载，首次请求用 128 输入，后续各 3 轮取中位数；每个快照内部切换档位、预取开关均逐 token 一致。峰值是进程 footprint，命中是 512 输入后的解码逻辑字节占比。整机换出分为加载至计时结束 / 仅正式计时阶段。表内数据采于最后一轮预填充优化之前，比较容量时应在同一轮扫描内比较。

| 配置 | 加载 (s) | 首次 / 暖 TTFT 128 (ms) | 暖 TTFT 512 (ms) | 解码 128 / 512 (tok/s) | 命中 | 峰值 GiB | 换出 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 混合常驻 | 2.53 | 1603 / 214 | 822 | 36.94 / 36.76 | 常驻 | 13.41 | 508.1 / 0.0 |
| 混合纯按需 | 0.36 | 1284 / 422 | 1130 | 19.86 / 19.60 | 0.0% | 3.17 | 0.0 / 0.0 |
| 混合 2 GiB | 0.10 | 646 / 476 | 1250 | 24.56 / 23.09 | 80.9% | 5.17 | 3.1 / 0.0 |
| 混合 4 GiB | 0.36 | 1398 / 527 | 1300 | 25.55 / 23.83 | 91.7% | 7.18 | 0.0 / 0.0 |
| 混合 4 GiB 预取 | 0.35 | 1195 / 525 | 1091 | 25.49 / 23.62 | 91.7% | 7.41 | 0.0 / 0.0 |
| W4 2 GiB | 0.33 | 1252 / 932 | 2362 | 16.48 / 14.11 | 71.0% | 4.64 | 0.0 / 0.0 |
| W4 4 GiB | 0.33 | 1688 / 850 | 1695 | 21.32 / 20.20 | 86.6% | 6.66 | 267.8 / 0.0 |
| W4 4 GiB 预取 | 0.46 | 1779 / 786 | 1585 | 21.13 / 20.19 | 86.6% | 6.77 | 0.0 / 0.0 |
| W4 6 GiB | 0.34 | 2259 / 851 | 1823 | 23.84 / 20.34 | 92.0% | 8.64 | 0.0 / 0.0 |
| W4 7.68 GiB | 0.21 | 2426 / 566 | 2463 | 25.25 / 14.78 | 96.0% | 10.30 | 269.4 / 269.4 |

W4 申请 8 GiB 时只获 7.68 GiB，512 输入速度下降，伴随换出。4 GiB 开预取后，512 输入的首字略有改善，解码 P95 间隔从 56.1 增到 72.2 ms，预取字节约 41% 被解码真正使用。低内存另测申请 4 GiB 只获 1,392 MiB，512 输入的 5 轮解码中位数降至 13.67 tok/s；看 `--stats` 的实际容量再比。

## 复现

从仓库根目录运行。原始报告放在被忽略的 `artifacts/`，模型文件不入库。参考环境安装方式见 [P2 验收](qwen4.md#验收与复现)。

```bash
KAZEBOX_TEST_MODEL=1 KAZEBOX_TEST_QWEN4=1 KAZEBOX_TEST_W4=1 uv run --locked python -m pytest -q
uv run --locked python -m benchmarks.qwen4_parity --model Qwen4-35B-A3B-4bit \
  --reference-python artifacts/vllm-p2/bin/python
uv run --locked python -m benchmarks.tiering --model Qwen4-35B-A3B \
  --modes resident 0 2048 4096 4096-ahead --parity --replay 0 1024 2048 4096 6144 8192 \
  --output artifacts/mixed.json
uv run --locked python -m benchmarks.tiering --model Qwen4-35B-A3B-4bit \
  --modes 4096 2048 4096-ahead --parity --replay 0 512 1024 2048 3072 4096 6144 8192 \
  --output artifacts/w4.json
uv run --locked python -m benchmarks.tiering --model Qwen4-35B-A3B-4bit \
  --modes 4096 --rounds 3 --tokens 128 --check-tasks --lookup-window 8 --output artifacts/lookup.json
uv run --locked python -m benchmarks.dialogue --model Qwen4-35B-A3B-4bit \
  --rounds 3 --tokens 96 --window 8 --output artifacts/chat.json
uv run --locked python -m benchmarks.prefix --prefix 2048 --tokens 16 --rounds 4 \
  --cache-mib 4096 --output artifacts/prefix.json
uv run --locked python -m benchmarks.placement --steps 64 --output artifacts/placement.json
uv run --locked python -m benchmarks.placement --tasks --steps 24 --output artifacts/held-out.json
uv run --locked python -m benchmarks.placement --steps 32 --paired 2 --output artifacts/paired.json
uv run --locked python -m benchmarks.context --context 32768 --cache-mib 4096 \
  --compare-decode 3 --tokens 32 --output artifacts/replay.json
uv run --locked python -m benchmarks.context --context 131072 --cache-mib 1024 \
  --tokens 32 --max-swap-mib 256 --output artifacts/long-code.json
uv run --locked python -m benchmarks.context --context 131072 --cache-mib 1024 --depth 50 \
  --seed 733 --tokens 32 --max-swap-mib 256 --output artifacts/retrieval.json
uv run --locked python -m benchmarks.serving --model Qwen4-35B-A3B --native-only \
  --cases 1x512 2x512 --tokens 128 --rounds 3 --vllm artifacts/vllm-p2/bin/vllm \
  --output artifacts/http-128.json
```

- `qwen4_parity` 在独立进程运行 MLX-VLM。W4 按层求值后释放整套 256 专家矩阵，PLE 逐表求值，不使用 KazeBox 的行读取或槽位映射。稳定模式才对齐归约策略。该对照很慢，**仅验数值，不计速度**。
- `tiering` 的每档进程先做首次请求，再预热并轮换提示顺序，默认 128/512 输入、32 输出、3 轮。多档时自动对比 token ID。可加 `--parity` 对比固定 128 分块的逐层输出和完整词表，`--replay` 用同一路由离线估算不同容量。后缀验证与顺序解码交替，若输出不一致立即报错。
- `dialogue` 是中英概念、改错、诊断和交接四题，贪心生成，遇 EOS 提前结束。轮换顺序，对比验证开关下每个 token。速度按实际输出数量除以累计时间，TTFT 按请求取中位数。
- `context` 一次一条请求，默认是固定长度代码，`--depth 50` 改成合成日志中间的随机六位数检索，遇 EOS 提前结束。`--max-swap-mib` 在加载后、预填充段之间和生成后检查整机换出增量，超限中止；不是内存硬上限。报告含全机换页计数、实际回答和提示 ID 摘要。`--compare-decode 3` 从同一状态交替回放，预热后取三轮中位数，逐步对比全词表分数。
- `serving` 用同权重、同输入、同调度上限、关闭前缀复用的 HTTP/SSE 对照，比较响应正文摘要。仅对混合量化使用 vLLM Metal。实测版本的[专家卸载](https://github.com/vllm-project/vllm-metal/blob/086c2ad2229880d53e16133e1b6b7e6f7aa07dba/vllm_metal/v1/model_lifecycle.py#L404-L412)不支持这条 MLX-VLM 路径。不要在 24 GiB Mac 强行全量加载 W4。

## Strata 与 Basalt

参考 [Strata 的 Metal 流式专家读取](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/metal/src/engine/stream.h) 和 [Basalt 的分层放置策略](https://github.com/jesdga95/basalt/blob/1e2c94fd58e6eba8bf88d1b9894cf7ff411a4871/include/basalt/core/tier_policy.hpp)。这里实现的是适合统一内存的按需放置、热度衰减、异步读取、独立预取缓冲区及容量控制，不依赖这两个运行时。[Basalt 的 Qwen4 路径](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md) 面向 NVIDIA，未把多 GPU、P2P 或 CUDA 的成绩当作本机结果。

可选对照使用 [Strata Metal](https://github.com/Niko1221/Strata/blob/main/docs/MAC.md) 的 [Compact 包](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)。这是不同量化和协议：用相同 tokenizer 和输入 token，禁用提示复用，但输出内容和重复率不同。Strata 用本地 GEN 管道，KazeBox 用进程内生成。这里比较用户看到的速度，不是相同权重的算子对照。Compact 在本机走映射常驻，不能用进程 footprint 推断完整映射占用。

下面命令分步执行；已有模型、源码、环境或构建时跳过对应行。转换要另留约 5.1 GiB 临时空间，输出只放 `artifacts/p4-strata-tmp`，后续复测可从原包重建。

```bash
git clone https://github.com/Niko1221/Strata.git artifacts/vendor/strata
git -C artifacts/vendor/strata switch --detach b931c30634583e5db46bb8ef95433b13d588c249
uv run --locked hf download strata-engine/Qwen4-35B-A3B-Strata \
  --revision 7075570aadec5c33168c9295521d032bc2b83c48 --local-dir artifacts/strata-compact \
  --include 'Qwen4-35B-A3B-Compact.strata' 'Qwen4-35B-A3B-PLE-Q4.gguf' 'tokenizer/*'
uv venv --python 3.12 artifacts/strata-py
uv pip install --python artifacts/strata-py/bin/python numpy pyyaml requests tqdm zstandard regex
cmake -S artifacts/vendor/strata/engine/metal -B artifacts/strata-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite \
  -DMETAL_CPP_DIR="$PWD/.venv/lib/python3.12/site-packages/mlx/include/metal_cpp"
cmake --build artifacts/strata-build --target strata -j 5
work=artifacts/p4-strata-tmp
py=artifacts/strata-py/bin/python
upstream=artifacts/vendor/strata/terminal
mkdir -p "$work/hf"
ln -s ../../strata-compact/tokenizer "$work/hf/tokenizer-compat"
ln -s ../../strata-compact/tokenizer/generation_config.json "$work/hf/generation_config.json"
"$py" "$upstream/tools/qwen4_strata_to_gguf.py" \
  --strata artifacts/strata-compact/Qwen4-35B-A3B-Compact.strata --hf-dir "$work/hf" \
  --ple-gguf artifacts/strata-compact/Qwen4-35B-A3B-PLE-Q4.gguf --out "$work/Compact.gguf"
"$py" "$upstream/tools/iq_pack.py" --gguf "$work/Compact.gguf" --out "$work/pack" --compat-bf16
"$py" "$upstream/tools/qwen4_strata_pack_fix.py" "$work/pack"
PYTHONPATH="$upstream" "$py" -c 'from strata_control.qwen4_family import write_uniform_profile; write_uniform_profile("artifacts/p4-strata-tmp/profile.bin", backend="metal")'
uv run --locked python -m benchmarks.strata --binary artifacts/strata-build/strata \
  --weights artifacts/strata-compact --pack "$work" --suffix 3 --window 8 \
  --lengths 128 512 --tokens 128 --rounds 3 --output artifacts/compact.json
uv run --locked python -m benchmarks.dialogue --binary artifacts/strata-build/strata \
  --weights artifacts/strata-compact --pack "$work" --window 8 --output artifacts/chat-compact.json
```

关闭后缀预测用 `--suffix 0 --window 0`，本地问答加 `--check-tasks`。Strata 会预留 8 个额外上下文位置。提前遇到 EOS 会保存原始结果并拒绝给出等长性能比较。
