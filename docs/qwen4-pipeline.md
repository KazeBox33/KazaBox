# Qwen4-35B-A3B：专家计算、分层读取、MTP 与调度

2026-12-25，Apple M5、24 GiB 统一内存、接电、macOS 26.5.2、MLX 0.32.5。这个页面记录的是一次性能专项。P0、P1 是优化优先级，不是项目原有的开发阶段。模型与原始测试结果不进 Git。

## 怎么选

| 需求 | 入口 | 边界 |
| --- | --- | --- |
| 日常单人问答、写代码 | 混合量化默认 `run`，可加 `--mtp-dir artifacts/strata-compact` | 贪心生成，MTP 以突发方式返回 token |
| 必须保留社区 W4 权重 | `--model Qwen4-35B-A3B-4bit --expert-overlap` | 正数专家缓存，可与 MTP 组合，不与预测预取同时用 |
| 低首字延迟，保留前缀共享与抢占 | `batch`、`serve` 或 SDK 的 `mlx-replay` | 只共享固定完整块，重算更多已生成 token 时成本较高 |
| 任意位置切分，跨形状复现 | 默认 `mlx-hybrid` | 保留逐行归约，不保证与原生矩阵乘得到同样的 BF16 尾数 |

主模型按 [Qwen4](qwen4.md) 或 [W4](tiering.md) 的说明准备。两份目标快照均不含预测头。使用 [Qwen4 原生 MTP](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的 [Strata 量化权重](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48)，不是另一个语言模型。已有下列文件就不用再下载。Compact 是约 11.5 GB 的单独文件，KazeBox 只取其中 2 KiB 的 E8P 表，不将整个文件读进内存。推理不会联网，也不导入 Strata。

```bash
uv sync --locked --extra mtp
uv run --locked --extra mtp hf download strata-engine/Qwen4-35B-A3B-Strata \
  Qwen4-35B-A3B-Compact.strata Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata \
  --revision 7075570aadec5c33168c9295521d032bc2b83c48 --local-dir artifacts/strata-compact
.venv/bin/kazebox run --model Qwen4-35B-A3B --mtp-dir artifacts/strata-compact \
  --stats "Find the bug in def add_job(name, jobs=[]): jobs.append(name); return jobs"
.venv/bin/kazebox run --model Qwen4-35B-A3B-4bit --expert-overlap \
  --mtp-dir artifacts/strata-compact --stats "解释连续批处理。"
.venv/bin/kazebox serve --model Qwen4-35B-A3B --backend mlx-replay
```

## 代码导读

**P0：按路由共享权重。** [MoE](../src/kazebox/models/qwen4/blocks.py) 先决定 Top-8，得到 `[B,T,8]` 的 ID 与分数，然后进入 [Metal 内核](../src/kazebox/models/qwen4/projections.py)。一条路由的输入宽度是 2048。

1. 少于 64 条路由时，多行和冷热子集直接查专家，完整单行 Top-8 保留 MLX。一个 SIMD 的 32 个 lane 分摊 K 维，计算两列 Gate、Up。先分别舍入到 BF16，再做 SwiGLU，写出 512 维中间量。第二次投影一次算四列，回到 2048 维。只读选中的专家，不展开整张低比特权重。
2. 严格模式达到 1024 条路由时，在 GPU 排序，把同一专家的相邻输入按两行分包。第一个位置为 `i`、专家为 `e` 的段，从 `floor((i+e*(W-1))/W)` 开始安排；每个更早的专家最多浪费 W−1 个位置。短表直接用段起点。两行复用一次权重解码，独立累加；对齐时一个 SIMD 算 16 列 Gate、Up 或 32 列 Down。Down 直接写回原路由，最后按原 Top-8 顺序求和。
3. 原生长提示保留 MLX 分组矩阵乘。中间形状、未验证机型和格式走已有路径。新代码是 MLX 调度的自写 Metal 源码，不是把 `mx.gather_qmm` 改名；不宣称通用量化乘法或投机解码是新发明。

**P0：只对确定的缺失行发起读盘。** [缓存](../src/kazebox/memory/tier.py) 在本层路由确定后，区分已驻留和缺失。缺失槽和热槽互斥。[C++ 读取器](../src/kazebox/extensions/prefill/rows.cpp) 在系统队列提交读取，前台同时调度热专家和共享专家。大块散读最多四路，连续行仍可用 `preadv`。回调抛错也要等读任务结束；读失败不发布新槽。缺失行就绪后，按原顺序还原每个 token 的专家向量，再乘权求和。直接把冷热两组分别加总会改变 BF16 的舍入。

原有 `--expert-prefetch` 猜下一层，可能多读；`--expert-overlap` 不预测专家。全命中、全缺失、超出槽数或长提示沿用普通路径。计数中的 `overlap_bytes` 是并发路径涉及的逻辑行，不是实际 SSD 字节，也不是已隐藏的等待。文件缓存也能完成读取。`wait_seconds` 仅计同步读取或提交后还在等待的时间；另记 `overlap_submit_seconds`，以最终用户吞吐判断收益。

**P1：原生 MTP。** [预测头读取及 S2_E8P / S3_K 内核](../src/kazebox/models/qwen4/mtp_weights.py) → [草稿与筛选](../src/kazebox/models/qwen4/mtp.py) → [目标验证与回退](../src/kazebox/models/qwen4/verify.py)。权重布局对照 [Strata 格式读取器](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/terminal/tools/qwen4_strata_reader.py)。专家激活先按 128 维做归一化 Walsh-Hadamard 变换，按需解码压缩权重。

- 取主模型最终混合前的四路残差 `h[t]` 和 `embed(token[t+1])`，经独立归一化、线性投影、注意力、MoE 和最终混合提出下一个 token。启动取末尾最多 128 对，草稿独立保留最近 2048 个 K/V；这不会截断主模型的上下文。
- 仅对草稿，启动时把目标输出头构建为 2-bit 索引。248,320 个词每 128 个选一个，再用原权重复算 1,940 个候选。候选集置信度只是启发式指标，并不等于主模型全词表概率。目标验证仍计算完整词表。
- 默认深度 0 是自适应单步：常驻、分层初始门槛分别为 0.55、0.70；直接解码和验证各有四次实测后，用验证多花的时间除以省下一步的估计时间，限制在 0.40 到 0.85。低置信度直接走主模型。`--mtp-depth 1/2/3` 固定一次提出的最大数量，末尾给主模型保留一个输出。
- 例：最后一个已选词是 A，草稿为 B、C，主模型验证 `[A,B,C]` 得到 `[B,D,E]`。只输出 B、D，主模型保留输入 A、B 的状态，回退 QSA、DeltaNet、卷积和 PLE；下一轮用真实残差重新对齐草稿，不继承猜错的 C。不能与 `--lookup-window`、`--prefix-cache` 同用。后者没有保存预测头需要的残差。

**P1：稳定预填充。** 严格模式的稠密投影让 2 或 4 行共享 G64 权重，保持每行独立归约。另提供 [固定块重放](../src/kazebox/models/qwen4/runtime.py)：沿用原生快速数值路径，在[调度器](../src/kazebox/scheduler.py)中遇到预算不足就延后整块。只复用完整提示块，不把短尾当作另一个请求的完整块。若 270 个提示 token 按 128 分块、已生成 3 个 token 后遭抢占，则重算形状是 `128,128,14,1,1,1`，不能直接算 `128,128,17`。命中前缀后可省去前面的整块。已返回的 token 不重复发送。

## 算子和预填充

[算子对照](../benchmarks/gather.py)使用合成 BF16 数据，256 个专家，Top-8，2048 → 512 → 2048，十轮交替计时取中位数。每轮换用 24 组输入和路由（128 行时换两组）。测的是选定专家后的 Gate、Up、SwiGLU、Down 及必要的排序，不含路由器、加权求和、共享专家和 I/O。输出在加权前与旧实现逐元素相等。下表为 MLX 原路径 / 自研路径的微秒数，越低越好。

| Gate、Up / Down | 1 行 | 2 行 | 4 行 | 128 行，严格模式 |
| --- | ---: | ---: | ---: | ---: |
| W4 / W4 | 109.4 / 114.0 | 208.6 / 197.6 | 407.6 / 358.3 | 6877 / 4787 |
| W2 / W3 | 71.6 / 72.6 | 137.7 / 135.0 | 259.4 / 237.3 | 6732 / 5153 |
| W3 / W3 | 85.9 / 91.1 | 161.0 / 160.4 | 314.1 / 291.5 | 7460 / 5846 |

W4 在 128 行下耗时降低 30.4%，等价于吞吐提高 43.7%；普通单行则慢约 4%，因此不强制替换。另测 7 种稠密投影，128 行下相对保持逐行数值的 MLX 实现为 1.46 至 3.97 倍；不是对原生大矩阵乘的倍数。横向扩到每 SIMD 16 列能复用输入；反过来把行数扩大到 8 或 16 实测不划算。

混合权重，严格模式，同一 512 输入、16 输出，三轮交替取中位数。

| 开启的优化 | 首字 ms | 输入 token / 首字秒数 |
| --- | ---: | ---: |
| 原实现 | 4752 | 107.8 |
| 仅路由投影 | 4504 | 113.7 |
| 仅稠密投影 | 2418 | 211.8 |
| 两者一起 | 2160 | 237.0 |

严格模式首字下降 54.5%，主要收益来自稠密投影。它保留任意切块的数值约束，仍比原生快速慢。前缀和抢占场景可改用固定重放：512 输入只换最后一个 token，四轮均复用 384 个，首字中位数从 760 降至 209 ms；另一次强制抢占的双请求和未抢占时输出一致。这是前缀复用的收益，不是冷启动提速。

## 同权重 HTTP 对照

同一混合量化快照，关闭前缀缓存与投机，HTTP/SSE 512 输入、128 输出，最多 2 个请求、每步 144 个 token。各后端独立启动和预热，轮换顺序三轮，报告中位数。吞吐是整批输出除以墙钟时间，含预填充；TPOT 是首字后的每 token 时间。每个 KazeBox 后端与本机 vLLM Metal 比对的 9/9 条响应正文摘要一致，不等于全词表分数逐值一致。

| 后端 | 单路 tok/s | 双路合计 tok/s | 单/双路 TTFT ms | 单/双路 TPOT ms |
| --- | ---: | ---: | ---: | ---: |
| 严格稳定 | 21.47 | 26.87 | 2215 / 3539 | 29.6 / 46.6 |
| 原生快速 | 32.21 | 42.54 | 772 / 1204 | 25.2 / 37.5 |
| 固定重放 | 32.46 | 41.92 | 778 / 1210 | 25.0 / 38.1 |
| vLLM Metal | 31.32 | 41.76 | 918 / 1417 | 25.0 / 36.8 |

相对本机 vLLM 0.35.0 Metal，固定重放单路高 3.6%，双路差距不足 1%，按持平看。固定重放的首字较快，vLLM 的双路后续输出间隔略短。不能把这里的数字和进程内解码直接相比。

## 社区 W4 分层消融

[W4 G64](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) 的六种模式使用同一已加载主模型与约 4 GiB 热槽，逐请求清空专家驻留和热度，不清 macOS 文件缓存。每题最多 96 个 token、四题三轮；每个模式的 1,080 个输出 ID 全部一致。保留所有请求，包括一次 3.32 秒的首字和一次 13.2 tok/s 的解码。下表的「更快」是与同题同轮原实现相比，解码吞吐更高的请求数。

| 配置 | 首字 ms | Decode tok/s | 端到端 tok/s | P95 间隔 ms | 更快 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原实现 | 1409 | 19.91 | 15.15 | 67.6 | 基准 |
| 仅打开四路散读 | 1488 | 19.27 | 14.77 | 70.1 | 7/12 |
| 仅打开读算重叠 | 1552 | 20.39 | 15.37 | 64.5 | 10/12 |
| 重叠和四路散读 | 1501 | 20.58 | 15.06 | 64.4 | 11/12 |
| 自适应 MTP，不开重叠 | 1454 | 22.42 | 16.49 | 95.9 | 12/12 |
| 自适应 MTP，重叠和四路散读 | 1445 | 23.06 | 16.94 | 101.2 | 11/12 |

- 前四种的解码逻辑缺失量相同，都是 84.92 GiB。重叠加四路散读触发 26,364 次冷热并行，主线程累计等待 16.59 → 14.74 秒，另有 1.74 秒在提交前台计算。单独增加读并发不稳定；联合 P0 解码提升 3.4%，本轮端到端未提高。CLI 的 `--expert-overlap` 是两者一起开，默认关闭。
- 组合方案解码相对原实现 **+15.8%**，端到端 **+11.8%**，Python 改错从 18.24 到 23.65 tok/s。验证接受 420/544，跳过 98 次。解码逻辑缺失量增加到 88.92 GiB；进程归因磁盘读（含首字）从 109.68 到 111.00 GiB。整轮 MLX 峰值 6.63 GiB、进程 footprint 峰值 7.42 GiB，系统换出增量为 0，存在换入。
- W4 的 MTP 加速不等于超过不同量化的 Strata Compact。未做同一 W4 权重的 vLLM 速度结论。实测 [vLLM Metal 的模型加载路径](https://github.com/vllm-project/vllm-metal/blob/086c2ad2229880d53e16133e1b6b7e6f7aa07dba/vllm_metal/v1/model_lifecycle.py#L404-L412)与这里的专家分层方式不同。[Basalt](https://github.com/jesdga95/basalt) 未在同机实跑。

## 自然问答

[四道中英文题](../benchmarks/dialogue.py)：概念解释、Python 改错、性能诊断、事件交接。相同输入 ID，每题三轮，最多 96 个输出，EOS 提前结束。TTFT 为逐请求中位数；解码为首 token 以外的总数除以总解码时间，端到端包含首字。各 KazeBox 路径在同一进程轮换并检查逐 token 一致性。Strata 使用不同量化与 GEN 协议，比较的是本地部署体验，不是同权重优劣。

| 方案 | TTFT ms | Decode tok/s | 端到端 tok/s | P95 输出间隔 ms |
| --- | ---: | ---: | ---: | ---: |
| 混合常驻，原实现 | 181 | 40.34 | 37.54 | 25.4 |
| 仅换 GPU 投影 | 183 | 40.06 | 37.22 | 26.2 |
| 后缀查找窗口 8 | 181 | 39.48 | 36.71 | 26.5 |
| 原生 MTP，草稿全词表，自适应 | 182 | 45.32 | 41.61 | 39.1 |
| 原生 MTP，草稿筛选，固定 1 | 181 | 47.25 | 43.37 | 37.0 |
| 原生 MTP，草稿筛选，自适应 | 181 | 48.04 | 44.03 | 36.6 |
| Strata Compact，无投机 | 965 | 28.71 | 22.81 | 37.4 |
| Strata Compact，原生 MTP | 966 | 37.71 | 28.00 | 47.3 |

混合量化每种模式均输出 1,077 个相同 token，Strata 为 1,086 个。自适应 MTP 验证接受 429/531，另跳过 102 次；固定单步接受 441/621，后缀查找接受 18/120。解码较原实现提升 19.1%，端到端提升 17.3%，12 次请求均更快。Python 改错从 40.33 到 51.21，概念题从 40.35 到 42.98。投机增加了输出的突发性。

**单看草稿筛选。** 全词表和筛选各做 633 次草稿，均接受 429 个 token。累计草稿计算从 3.10 秒降到 1.73 秒，完整解码吞吐提升 6.0%，两条路径都用主模型全词表验证。加载预测头 0.19 秒、建索引 0.11 秒，额外常驻约 509 MiB（其中索引约 152 MiB）。同一进程内对照组也保留了这份内存，整轮 MLX 峰值 13.87 GiB，进程 footprint 峰值 14.30 GiB。热请求均不含加载，单次冷启动短回答未必能摊平成本。

**未参与调参的六题。** [排队延迟、SQL、缓存一致性、惰性归并、数据库索引和 Rust 生命周期](../benchmarks/pipeline.py)，各两轮。新投影不开 / 开自适应 MTP 的解码为 40.32 / 48.13，端到端 38.31 / 45.17 tok/s，P95 间隔 26.2 / 38.7 ms。1,152 个输出 ID 一致，12 次请求均提速。以上是小规模本地回归，不能据此评价模型能力。

## 同机引擎复测

2026-12-25 补测，接电 M5 24 GiB，同一份[混合量化权重](https://huggingface.co/VisualInference/Qwen4-35B-A3B-MLX-2bit-24GB/tree/d546f85af8d5aa478636989320d251868f34abf8)。各引擎在独立进程运行，轮换顺序、先预热；不含启动、分词和加载。真实问答遇 EOS 即停，最多 96 个输出。记录真实用时，不删除慢请求。计时期间个别进程对应的整机换出计数增加，小幅差异不要当作稳定领先。

### 单请求：各自的生成循环

[十题](../benchmarks/chat_decode.py)为上面的四道问题加六道额外问题。每个配置三轮、30 个请求、2,805 个输出。对照调用 [MLX-VLM 0.8.5](https://pypi.org/project/mlx-vlm/0.8.5/) 的异步 `generate_step`，不用 KazeBox 的验证循环代跑；双方为贪心、128 分块。只有最后一行加载了额外的预测头，非双方同时开 MTP 的比较。

| 方案 | 首字中位 ms | 解码 tok/s | 端到端 tok/s | P95 间隔 ms | MLX 峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLX-VLM | 232 | 37.84 | 34.56 | 31.0 | 13.02 |
| KazeBox 快速 | 174 | 35.01 | 32.96 | 32.5 | 13.00 |
| KazeBox 快速 + MTP | 162 | 42.99 | 40.14 | 45.9 | 13.50 |

普通模式首字比 MLX-VLM 少等 25.0%，解码慢 7.5%。开 MTP 后解码高 13.6%、端到端高 16.2%，30 次中 26 次更早结束。对自己的普通模式则解码高 22.8%、30 次均更早结束。MTP 接受 1,134/1,395 个候选，跳过 231 次，代价是约 0.5 GiB 和更长的 P95 输出间隔。首字由主模型给出，开关 MTP 的首字差异不算投机加速。

KazeBox 开关 MTP 的 30 条回答 ID 逐个一致。不同引擎只有 3/30 条序列完全一致，所以这里只比较使用效果。另用 [固定代码及同步逐步前向](../benchmarks/qwen4.py)，128、512 各输入三轮，每次 96 输出，快速模式与 MLX-VLM 的 576 个 ID 一致。512 输入的首字分别为 789 / 878 ms，解码 36.73 / 41.18 tok/s。固定样例结果不能推广为真实问答也相同。

### HTTP：真实问答

[本机 SSE](../benchmarks/chat_serving.py)，四题四轮，温度为 0，关闭投机和前缀缓存，沿用上方固定 HTTP 的调度上限与 [vLLM Metal 插件](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0.dev20261223190713)。每档每端 16 个响应。数字均为 **KazeBox 固定重放 / vLLM Metal**。总吞吐按实际输出总数除以整批请求的累计墙钟时间；TTFT 是客户端见到正文的中位时间，TPOT 是每次请求首字后的平均每 token 时间再取中位数。

| 同时提交 | 活跃上限 | 总吞吐 tok/s | 首字 ms | TPOT ms | 最晚见首字 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 33.99 / 32.43 | 194 / 228 | 27.1 / 28.4 | 283 / 386 |
| 2 | 2 | 44.80 / 45.27 | 325 / 425 | 39.4 / 38.6 | 485 / 556 |
| 4 | 2 | 45.02 / 44.38 | 1908 / 2078 | 39.6 / 40.1 | 4784 / 4949 |

KazeBox 首字在 43/48 次请求中更早。双路首字少等 23.5%，吞吐低 1.0%，四请求排队时吞吐高 1.4%，按接近处理。三个档的输出总数分别为 1436 / 1436、1436 / 1448、1436 / 1439。不要把四请求排队理解为同时计算四路。

**跨批次稳定性。** 比较每个引擎在同轮、同问题、不同并发下拼接后的完整正文。四题四轮，双路和排队相对各自单路的完全一致次数：KazeBox 32/32、vLLM Metal 0/32。额外一轮留存正文检查也观察到实际措辞变化，并非只分片不同。跨引擎本轮正文仅 4/48 相同。这里只检查逐字复现，不代表回答准确率，也不证明差异的具体原因。

**交叉检查。** 新增六题各跑两轮，只测单路、双路。各端每档 12 条、1,152 个输出。双路合计 50.60 / 48.44 tok/s，首字 234 / 337 ms，和各自单路正文逐字相同的次数为 12/12 和 0/12。两组共 72 对响应中，KazeBox 有 67 次首字更早。并发对各自单路为 44/44 和 0/44；跨引擎相同的只有 5/72。这里不是 44 道独立问题，也不是对 vLLM CUDA 或其他版本的结论。

合并两组时，先合并原始请求再取延迟中位数，吞吐按总输出除以累计批次耗时；不把两组平均值直接相加除二。四请求只有第一组，数据不变。以下仍按 KazeBox / vLLM Metal 排列。

| 同时提交 | 每端请求数 | 输出 token | 总吞吐 tok/s | 首字 ms | TPOT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 28 | 2588 / 2588 | 34.94 / 33.67 | 168 / 207 | 26.8 / 27.2 |
| 2 | 28 | 2588 / 2600 | 47.21 / 46.62 | 291 / 360 | 38.0 / 38.0 |
| 4 | 16 | 1436 / 1439 | 45.02 / 44.38 | 1908 / 2078 | 39.6 / 40.1 |

### 复测命令

沿用 P2 的 vLLM 隔离环境，先核对其中 MLX-VLM 为 0.8.5、MLX 为 0.32.5。`chat_decode --holdout` 在四题上增加六题；`chat_serving --holdout` 仅跑新增六题的单路和双路。只需已有混合量化和预测头，不重排或复制 W4。

```bash
.venv/bin/python -m benchmarks.qwen4 --reference-python artifacts/vllm-p2/bin/python \
  --lengths 128 512 --rounds 3 --tokens 96 --output artifacts/compare-q4-fixed.json
.venv/bin/python -m benchmarks.chat_decode --reference-python artifacts/vllm-p2/bin/python \
  --mtp-dir artifacts/strata-compact --rounds 3 --tokens 96 --holdout \
  --output artifacts/compare-q4-chat-decode.json
.venv/bin/python -m benchmarks.chat_serving --vllm artifacts/vllm-p2/bin/vllm \
  --rounds 4 --tokens 96 --output artifacts/compare-q4-chat-http.json
.venv/bin/python -m benchmarks.chat_serving --vllm artifacts/vllm-p2/bin/vllm \
  --holdout --rounds 2 --tokens 96 --output artifacts/compare-q4-chat-holdout.json
```

## 和开源方案有什么不同

- [Strata 的路由实现](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/metal/kernels/moe.metal)也会按专家复用权重。这里直接消费 MLX 的 G64 仿射权重或分层缓存中的紧凑槽位，用有空洞的定长包表替代 CPU 读回组数，避免离线重排主模型。
- [Strata 的一个输出头实现](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/metal/kernels/vhead_bitplane.metal)用上界做无损筛选。这里刻意只近似草稿，允许漏选，最终由目标模型完整验证。不能用草稿候选直接替代用户看到的答案。这是代码路径对照，不假定测得的 Compact 用了该输出头。
- 固定重放解决的是本项目的 BF16 分块形状依赖。以牺牲任意切分换取调度、前缀共享与接近快速模式的吞吐，并没有让原生矩阵乘跨所有输入形状逐位相等。

## 复现

在仓库根目录先安装上面的 `mtp` 可选依赖。各命令依次执行，不要并行占用 GPU。`pipeline` 的 `base` 为关闭两类新投影和 I/O 优化的原路径；`both` 开两类投影；`overlap` 只开重叠不加散读并发；`lanes4` 相反；`joint` 同时开。`mtp0` 是不重叠的自适应预测，`joint-mtp0` 对应 CLI 同时传入 `--mtp-dir` 和 `--expert-overlap`。`full-mtp0` 仅关闭草稿筛选。每种配置预热一次，计时轮换顺序，任一输出 ID 不同会中止。

```bash
.venv/bin/python -m benchmarks.gather --rounds 10 --output artifacts/p01-gather-wide.json
.venv/bin/python -m benchmarks.pipeline --stable --length 512 --tokens 16 --rounds 3 \
  --modes base gather dense both --output artifacts/p01-stable-wide.json
.venv/bin/python -m benchmarks.replay --rounds 4 --output artifacts/p01-replay.json
.venv/bin/python -m benchmarks.pipeline --modes base both lookup full-mtp0 mtp1 mtp0 \
  --rounds 3 --tokens 96 --output artifacts/p01-mixed-final.json
.venv/bin/python -m benchmarks.pipeline --holdout --modes both mtp0 --rounds 2 \
  --tokens 96 --output artifacts/p01-holdout.json
.venv/bin/python -m benchmarks.pipeline --model weights/Qwen4-35B-A3B-4bit \
  --modes base lanes4 overlap joint mtp0 joint-mtp0 --rounds 3 --tokens 96 \
  --output artifacts/p01-w4-isolated.json
.venv/bin/python -m benchmarks.serving --model weights/Qwen4-35B-A3B \
  --vllm artifacts/vllm-p2/bin/vllm --replay --rounds 3 --tokens 128 \
  --output artifacts/p01-serve-final.json
KAZEBOX_TEST_MODEL=1 KAZEBOX_TEST_QWEN4=1 KAZEBOX_TEST_W4=1 \
  KAZEBOX_TEST_MTP=artifacts/strata-compact .venv/bin/python -m pytest -q
```

vLLM 使用 [P2 的独立环境](qwen4.md)。Strata Metal 0.1.85 按 [P4 转换步骤](tiering.md)准备 Compact、PLE 与分词器，沿用其中的 `work`、`py`、`upstream`；另做以下转换和两次对照。Strata 只用于独立对照，KazeBox 不需要转换产物。

```bash
mkdir -p "$work/mtp/rt"
"$py" "$upstream/tools/qwen4_mtp_strata_to_gguf.py" \
  --strata artifacts/strata-compact/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata \
  --out "$work/mtp/mtp-q2_0.gguf"
.venv/bin/python -m benchmarks.dialogue --binary artifacts/strata-build/strata \
  --weights artifacts/strata-compact --pack "$work" --tokens 96 --rounds 3 --window 0 \
  --output artifacts/p01-strata-plain.json
.venv/bin/python -m benchmarks.dialogue --binary artifacts/strata-build/strata \
  --weights artifacts/strata-compact --pack "$work" --tokens 96 --rounds 3 --window 0 \
  --strata-mtp --output artifacts/p01-strata-mtp.json
```
