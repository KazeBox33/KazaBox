# P5：从一个 HTTP 请求读懂 KazeServe

一次启动只常驻一个模型。Qwen4 的 HTTP 请求都使用 `"model":"Qwen4-35B-A3B"`，具体权重由启动命令选择。可以先访问 `GET /v1/models` 确认服务返回的模型名。

## Linux 单卡 CUDA

按 [CUDA 导读](cuda.md) 安装和准备权重，下面两条命令任选一条。第一条用社区 W4，第二条用官方 BF16 分层推理，参数来自 24 GB 显卡、60 GiB 主机内存上限的独占环境。主机内存不足时，去掉 `--expert-host-mib 46080 --warm-experts --expert-overlap` 可改为按需读取专家，但需要更多文件 I/O。

```bash
kazebox serve --backend cuda --max-num-seqs 4 --max-context 4096 --no-prefix-cache
kazebox serve --backend cuda --model Qwen/Qwen4-35B-A3B --expert-host-mib 46080 --warm-experts --expert-overlap --max-num-seqs 4 --max-num-batched-tokens 1024 --max-context 4096 --no-prefix-cache
```

## Mac 与请求示例

以下以 Mac 上的 Qwen3 为例。使用 Mac 混合量化 Qwen4 时，在服务命令后加 `--model Qwen4-35B-A3B`。Qwen4 使用混合会话状态，不使用这里的 Qwen3 分页内核；并发上限、缓存和性能差异见 [P2 导读](qwen4.md)。

要用社区 4-bit 权重，启动时将模型改为 `--model Qwen4-35B-A3B-4bit`，请求名仍是 `Qwen4-35B-A3B`。专家缓存默认最多 4 GiB，受系统可用内存和上下文预算限制。看 `/metrics` 中的 `kazebox_expert_capacity_bytes`（实际预算）、`kazebox_expert_cache_bytes`（已存热行）和 `kazebox_expert_wait_seconds`（累计等待读取时长）。[分层策略与实测](tiering.md)。

Qwen4 的常规服务使用 `mlx-hybrid`。以首 token 速度优先时改用 `kazebox serve --model Qwen4-35B-A3B --backend mlx-native --no-prefix-cache`。此时 `kv_blocks_used` 指活跃历史的逻辑块数，不含尚未生成的预留量；`kv_allocated_bytes` 统计活跃状态与只读快照的逻辑张量大小，不是进程实际内存。

准备好 [README](../README.md) 中的本地权重，在项目目录运行：

```bash
uv run --locked kazebox serve --port 8000
```

另开终端。CUDA 和 Mac 共用以下接口；如果服务运行的是 Qwen4，把请求中的 `Qwen3-4B` 换成 `Qwen4-35B-A3B`。去掉 `"stream": true` 和 `stream_options` 可一次拿到完整 JSON。

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-4B","messages":[{"role":"user","content":"用一句话解释 KV 缓存。"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

也可用 OpenAI Python 客户端，`base_url="http://127.0.0.1:8000/v1"`、`api_key="local"`、`model="Qwen3-4B"`。仅监听本机回环地址；没有鉴权、TLS 或多租户隔离，勿向公网转发。无需 OpenAI 账号，文本由本机模型生成。

```python
from openai import OpenAI  # 仅客户端需要安装 openai

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
stream = client.chat.completions.create(
    model="Qwen3-4B",
    messages=[{"role": "user", "content": "请举例解释连续批处理。"}],
    temperature=0,
    max_tokens=128,
    stream=True,
)
for chunk in stream:
    for choice in chunk.choices:
        print(choice.delta.content or "", end="", flush=True)
```

## 一条请求怎样走

```text
HTTP /v1/chat/completions
    → Completion.parse     校验参数、套聊天模板、分词
    → AsyncEngine.request  进入同一个 LLMEngine 的等待队列
    → LLMEngine.step       Scheduler → ModelRunner → Qwen3 / Qwen4
    → TokenEvent           按请求 ID 分发到各自的缓冲区
    → respond              增量解码，返回 SSE 或一次性 JSON
```

按 [HTTP](../src/kazebox/serving/app.py) → [协议](../src/kazebox/serving/protocol.py) → [异步执行](../src/kazebox/serving/engine.py) → [批处理](batching.md) 阅读。网络收发在事件循环，加载和前向在同一个专用线程。调度器由所有客户端共享；只在两步之间接纳或取消请求，不在一次前向中间释放它正在读取的页。

| 接口 | 行为 |
| --- | --- |
| `GET /health`、`GET /v1/models` | 就绪状态、本地模型 ID |
| `POST /v1/completions` | 一个原始字符串或一维 token ID 数组，返回 `choices[0].text` |
| `POST /v1/chat/completions` | 文本消息，首条可为 system，之后 user / assistant，末条必须为 user。按模型选择聊天模板 |
| `POST /v1/requests/{id}/cancel` | KazeServe 扩展。使用流式响应头 `X-Request-Id` 或首个事件中的 ID；已结束返回 404 |
| `GET /metrics` | Prometheus 文本格式。下面列出关键项 |

- 支持 `max_tokens` 或 `max_completion_tokens`（默认 128）、`temperature`（默认 0）、`n=1`、`stream`，以及测试用 `ignore_eos`。不支持工具调用、图片、任意停止字符串或额外采样参数，未知字段返回 400。
- [流式响应](https://developers.openai.com/api/reference/resources/chat)按 `data:` 事件返回，聊天内容在 `choices[0].delta.content`。结束原因是 `stop` 或 `length`。`include_usage=true` 时在 `[DONE]` 前发一个空 choices 的用量事件。一个文本片段不一定对应一个 token。
- 默认最多 64 个在途请求（含排队），超过返回 429。用 `--max-requests`、`--max-num-seqs`、`--max-num-batched-tokens` 分别调整在途上限、并发槽位和单步 token 预算。单请求最坏长度放不下会被拒绝。
- CLI 启用了 [aiohttp 断连取消](https://docs.aiohttp.org/en/stable/web_advanced.html)。也可主动取消；流已建立时通过 SSE 的 error 事件通知。慢客户端堆积 64 个待发事件后会被中断，不阻塞其他请求。取消释放该请求的引用，已发布的只读前缀可留在索引内。敏感场景可传 `--no-prefix-cache`。

## 五个任务

### T1 · 自动预算

看 [capacity.py](../src/kazebox/capacity.py)。一块是所有层各一页，不是一个头。Qwen3-4B 的 BF16 KV 每块占：

```text
2 (K,V) × 36 层 × 8 个 KV 头 × 128 token × 128 维 × 2 字节 = 18 MiB
```

省略 `--max-blocks`：加载后以最多 2048 个 token 预热一次，释放预热页。取系统可用内存与 Metal 推荐工作集剩余量的较小值，扣除预热增量峰值和安全预留（至少 1 GiB，且不低于物理内存的 1/12）。按两份 KV 留出扩容时新旧缓冲并存的空间，再按请求数和模型长度封顶。更大的单步预算对工作区做线性估算。启动后不会跟随系统负载自动缩容，不能保证绝不换页。

`--max-blocks 128` 跳过预热，固定 KV 容量为 2.25 GiB。页池按需增长，并限制向上取整；请求结束后释放逻辑页，物理缓冲留作复用。权重、临时激活和 MLX 分配器缓存不计入这个数字。

### T2 · 链式前缀

看 [BlockManager](../src/kazebox/block_manager.py)。每个满页的索引键是 `(父块, 本页的 128 个 token)`。父块缓存自己的哈希，查找时仍精确比较父对象与当前页内容。即使哈希碰撞，`A → X` 和 `B → X` 的第二页也不会串用。对于 4096 个 token 的单链，32 个键合计保存 4096 个 token 引用，旧的累计切片要 67584 个引用。这是索引大小的变化，不是 KV 张量压缩。

### T3 · 一次前向的元数据

看 [AttentionMetadata](../src/kazebox/attention_metadata.py)。例如两个请求历史长为 127 和 2，本轮分别输入 1 和 2 个 token：

```text
starts      = [127, 2]       写入前长度
query_lens  = [1, 2]         本轮每条有几行
offsets     = [127, 2, 3]    拼接后 RoPE 的绝对位置
context_lens= [128, 4]       写完后的有效长度
last        = [0, 2]         需要做词表投影的行
```

每层分配完物理页才绑定页表。相同布局在本步内复用；不同层的物理页号不一定一样。异长输入共享投影和 MLP，注意力依然按请求分别执行。

### T4 · 合并投影

[加载权重](../src/kazebox/models/weights.py)时将 packed、scales、biases 沿输出通道分别拼接，无需反量化。保留原矩阵视图，避免常驻两份权重。[前向](../src/kazebox/models/qwen3.py)中 QKV 一次输出 6144 个通道，按 4096 / 1024 / 1024 切开；Gate-Up 输出 19456 个通道，等分给 SwiGLU。每层 7 次主干投影变成 4 次，并没有减少乘加次数；切分后整理连续内存也有代价。

`LLM`、`batch`、`serve` 的 Metal 路径默认 `--projections decode`，仅合并单步投影。可选 `off` 或 `all` 比较。异长拼接的 `[T,1]` 不会被误判成纯解码。`metal-base` 和原单请求 `run` 保留分开投影。

### T5 · 指标与复现

```bash
curl http://127.0.0.1:8000/metrics
MLX_MAX_OPS_PER_BUFFER=2000 uv run --locked python -m benchmarks.batching --compare-projections --full-fusion --cases 1x512 8x512 mixed 1x2048 --rounds 3 --output artifacts/projections-compare.json
MLX_MAX_OPS_PER_BUFFER=2000 uv run --locked python -m benchmarks.serving --rounds 4 --output artifacts/http.json
```

指标带 `kazebox_` 前缀。`running` / `waiting` 为运行与排队数，`kv_blocks_used` 含前缀索引保留的页，`kv_prefix_blocks` 是已索引页数，不能与前者相加。`kv_allocated_bytes` 是页池张量大小，`kv_capacity_bytes` 是 KV 预算。`ttft_seconds / ttft_samples` 和 `tpot_seconds / tpot_samples` 分别得到引擎平均首 token 等待和多 token 请求的平均后续间隔，分母为 0 时无样本。`output_tokens` 的时间差分可用于计算窗口吞吐。

对照环境见 [vLLM Metal 安装步骤](batch-benchmark.md)。进程内脚本加 `--vllm-python artifacts/vllm-035/bin/python`，HTTP 脚本加 `--vllm artifacts/vllm-035/bin/vllm`。HTTP 脚本自动在回环地址启停独立服务，计到客户端收到第一段可见文本和流结束。不要把服务端计数器均值与客户端中位数直接相减。

需要对比修改前的代码时，给进程内脚本传 `--baseline-src PATH`，指向已经构建过原生扩展的旧版 `src/` 目录。该参数只适用于具有相同 `LLMEngine` 接口的版本。脚本在独立进程加载并验证旧版的实际导入路径。不要把本地快照、第三方环境和原始 JSON 加入 Git。
