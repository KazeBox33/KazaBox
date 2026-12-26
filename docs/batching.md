# 从 Week 3 到多请求引擎

## 先看引擎主线

第一次读，先打开 [LLMEngine.step](../src/kazebox/llm_engine.py)。它回答的是「本轮谁能拿到新 token」。先不用读模型层或 GPU 算子。

```mermaid
flowchart TD
    A["add_request：请求入队"] --> B["Scheduler.schedule：先排 decode，再分配 prefill 预算"]
    B --> C["StepPlan：每条请求本轮处理几个输入 token"]
    C --> D["runner.run：按设备和模型执行"]
    D --> E["blocks.publish：登记可复用前缀"]
    E --> F{"这条请求有新 token 吗？"}
    F -->|中间块，尚未生成| B
    F -->|有| G["decode_done：追加 token，返回 TokenEvent"]
    G -->|继续生成| B
    G -->|结束| H["finish：释放会话"]
```

例如，一步预算为 4，A 在解码，B 的提示还剩 7 个 token。`plan.jobs()` 是 `[(A, 1), (B, 3)]`。A 返回新 token，B 只更新缓存，还剩 4 个输入。循环箭头表示**调用方再次调用 `step()`**，不是一次调用就跑完整段生成。

再往前看初始化：[ModelSpec](../src/kazebox/loading.py) 选择权重与后端，模型的 `make_runtime()` 返回 **runner**（怎么计算）、**budget**（能容纳多少状态）、**blocks**（如何保留和复用状态）。调度器只排任务，不决定用哪种矩阵乘。

| 路径 | 执行器 | 前缀缓存 |
| --- | --- | --- |
| Mac Qwen3 | [ModelRunner](../src/kazebox/model_runner.py) | [BlockManager](../src/kazebox/block_manager.py) 按整页复用 KV |
| Mac Qwen4 | [HybridRunner](../src/kazebox/models/qwen4/runtime.py) | [SnapshotBlocks](../src/kazebox/block_manager.py) 同时保存 KV、递推矩阵和历史窗口 |
| CUDA Qwen3 / Qwen4 | [Runner](../src/kazebox/cuda/runtime.py) | `CudaBlocks` 复用快照逻辑，完整命中且有 logits 时，处理 0 个新输入也能采样 |

这条主线用于 Python `LLM`、`batch`、`serve` 和 CUDA `run`。Mac 的单请求 `run` 走 [generate](../src/kazebox/engine.py)。下面用 **Mac Qwen3** 对照 TinyLLM Week 3 的旧循环，两条路径共用模型与权重。

| | Week 3 学习版 | 多请求引擎 |
| --- | --- | --- |
| 入口 | [batch_generate](../src/kazebox/batch.py) | [LLM.generate](../src/kazebox/llm.py) / [LLMEngine.step](../src/kazebox/llm_engine.py) |
| 谁能进入本轮 | 一个待预填充请求 + 固定 decode 槽位 | 先安排 decode，剩余预算给队头的 prompt |
| 输入 | 每轮一个 prompt 块，另跑 `[slots,1]` 解码，空槽不写 KV | 只提交活跃行；M5 可把不同长度的块拼在一起 |
| 长度上限 | `max_seq_len` 含输入 | `max_tokens` 只数生成 token |
| 返回 | `(原下标, 文本)`，完成顺序 | `generate` 按输入顺序；`step` 仅返回新 token 事件 |

## 1. 先复习旧循环

```python
from kazebox import snapshot
from kazebox.backends.metal import MetalOps
from kazebox.batch import batch_generate
from kazebox.models.qwen3 import Qwen3

path = snapshot.resolve()
model = Qwen3.load(path, MetalOps(mode="metal-base"))
prompts = ["def add(x, y):", "The capital of France is", "1 + 1 ="]
print(
    batch_generate(
        model, snapshot.tokenizer(path), prompts, batch_size=2, prefill_step=4, max_seq_len=24
    )
)
```

沿着 [Request](../src/kazebox/batch.py) 看 `try_prefill → _step → decode_done`。每个请求拥有一个 `SessionState`，里面是各层的缓存。原版每层单独维护槽位，现在 [BatchingKvCache](../src/kazebox/kv_cache.py) 的一行直接指向整份会话，避免层间槽号错位。

- `offset` 数的是**已写入 KV 的输入**。最后一个 prompt 块预测出第一个 token，但它要等下一轮才写入 KV。
- 槽位是这次前向的行号，**不是物理页号**。若行 0 历史长度 131、行 1 空闲、行 2 长度 5，那么 RoPE 偏移为 `[131,0,5]`，输入一个 token 后有效长度为 `[132,0,6]`。
- Metal 通过每行的页表定位历史。MLX 对照用密集缓冲区，把较短行右对齐并遮掉无效列。**只有密集对照需要补齐历史 KV**。两条路径都用矩形因果边界 `j ≤ S - L + i`。
- 已完成请求归还自己的页；异常也会释放待预填充请求和已入槽请求。学习版在末尾一次解码文本，不需要每步刷新进度条。

## 2. 一步调度到底做什么

```text
add_request → waiting
                 ↓
step → Scheduler.schedule → StepPlan → ModelRunner.run → Qwen3
           ↑                    ↓                          ↓
       BlockManager      decode + prefill         TokenEvent / 完成释放
```

看 [Scheduler.schedule](../src/kazebox/scheduler.py)，先只看三个参数：

1. `max_num_seqs`：同时占用执行位置的请求数。
2. `max_num_batched_tokens`：本轮能处理多少个**输入** token。已有请求解码各用 1 个，剩余的给预填充。
3. `max_blocks`：同时在用的逻辑 KV 块数，包含前缀索引保留的块。一个块在每一层各有一页，默认 128 token。Qwen3-4B BF16 KV 每块 18 MiB，手动设 128 块对应 2.25 GiB。默认在启动时[自动估算](serving.md)，物理池按需扩容，释放后留作复用；这不是进程总内存硬上限。

例如：每步 4 个 token，最多 2 个并发请求。A 输入 2、输出 4，B 输入 7、输出 2，C 输入 2、输出 1。A 第一步之后 B、C 到达。

| 步 | decode 输入 | prefill 输入 | 本轮返回 |
| --- | --- | --- | --- |
| 1 | 无 | A 取 2 | A₁ |
| 2 | A₁ | B 取 3 | A₂ |
| 3 | A₂ | B 再取 3 | A₃ |
| 4 | A₃ | B 取最后 1 | A₄ 结束，B₁ |
| 5 | B₁ | C 取 2 | B₂、C₁ 结束 |

这就是 [test_decode_priority_and_chunked_admission](../tests/test_scheduler.py) 的场景。B 预填充期间，A 每步都能继续解码。长 prefill 仍会增加这一步的耗时；缩小 token 预算会缩短单步工作量，也会增加分块次数。

## 3. 运行新引擎

```bash
uv run --locked kazebox batch "1+1 是多少？" "2+2 是多少？" --max-tokens 16 --stats
```

CLI 默认套用 Qwen3 单轮聊天模板。Python 的 `generate` 接收原文续写或 token ID 列表，不自动套模板。

```python
from kazebox import LLM, SamplingParams

with LLM(max_num_seqs=2, max_num_batched_tokens=512) as llm:
    outputs = llm.generate(["def add(a, b):", "def square(x):"], SamplingParams(max_tokens=32))
    for output in outputs:
        print(output.text, output.finish_reason)
```

下面是同一套引擎的事件接口。每次 `step` 前都能加入或取消请求；只有中间 prefill 块时可能返回空列表，所以不能用 `while engine.step()` 判断结束。

```python
from kazebox import LLM, SamplingParams

with LLM(max_num_seqs=2) as llm:
    engine = llm.engine

    def encode(text):
        return llm.tokenizer.encode(text, add_special_tokens=False).ids

    a = engine.add_request(encode("def add(a, b):"), SamplingParams(max_tokens=12))
    print(engine.step())
    b = engine.add_request(encode("def square(x):"), SamplingParams(max_tokens=8))
    while engine.has_unfinished_requests():
        for e in engine.step():
            print(e.request_id, e.token_id, e.finish_reason)
```

`abort_request(id)` 会释放该请求的缓存引用。`temperature=0` 是贪心，大于零时按温度采样；列表参数可按请求分别指定。引擎是同步、单线程的，模型与页池归该引擎独占。生成事件包含 EOS 的 ID，文本解码会跳过特殊 token。

## 4. 调度与执行分开

- [LLMEngine](../src/kazebox/llm_engine.py) 管请求编号和事件，串起 `schedule → run → publish → decode_done`。`Scheduler` 不做矩阵乘。
- [ModelRunner](../src/kazebox/model_runner.py) 执行计划。纯解码时，把有效请求压紧为 `[B,1]`。只有一个 prompt 块时走原单请求逻辑，中间块只构建 KV。M5 的混合步把各段拼成 `[T,1]`，其中 `T = Σ Lᵢ`。如 `[A₁, B₀, B₁, B₂]` 对应位置 `[2,0,1,2]`。共享投影和 MLP，按段独立做因果注意力，只拿各段末行做词表投影，中间块不采样。不是一个融合的变长 attention kernel。`metal-base` 则先跑一批 decode，再逐条做 prefill。
- [BlockManager](../src/kazebox/block_manager.py) 按完整 token 前缀查找已计算的整页，不能只比较当前页。命中后增加引用计数，未满的尾页始终私有。必须留至少一个 token 算 logits，因此输入恰好整页时会重算最后一页。冷启动同一步的相同页会在计算后合并，只节省存储，不虚报计算命中。
- 页不足时，先按最近使用顺序淘汰无人使用的前缀，保留仍有请求引用的页。仍不够就让队尾请求释放 KV、保留 token、回到等待队列。恢复时重放旧 token，不重复发送事件。若单请求的最坏情况也放不下，入队时直接报错。

## 5. 解码为什么能提前一步

第一次读代码可以传 `LLM(enable_async_decode=False)` 或 CLI 的 `--no-async-decode`，让 `ModelRunner.decode` 每步同步返回。
加速模式下，若所有请求都用贪心、都还有下一步且当前私有尾页未满，CPU 可以在 GPU 算当前 token 时准备下一次前向。用 [DecodeLookahead](../src/kazebox/kv_cache.py) 把下一条 K/V 写进**尚未公开**的位置：

```text
已写 127 个 token → 提前算第 128 个，逻辑长度仍是 127
                    ├─ 下一轮仍是相同会话、相同行序 → 提交，长度变 128
                    └─ 有取消、补位或新 prefill     → 丢弃，旧位置可覆盖
```

不提前分配或发布整页，不提前发送事件。遇到页边界、温度采样或其他模型形状，仍按普通路径执行。这是执行流水线，不是用草稿模型的推测解码。

## 6. 最后看批量解码算子

`metal-base` 保留原课程算子。M5 的 `metal` 批处理对不超过 16 行的 `[B,1,C]` 投影调用 `mx.quantized_matmul`，并在满足 GQA 4:1、BF16、头维和页长均为 128、页池已初始化时启用下面的路径。默认单请求 `kazebox run` 仍走原解码路径。

1. [C++](../src/kazebox/extensions/prefill/batch.cpp) 以一个 MLX Primitive 调度三个 [Metal 内核](../src/kazebox/extensions/prefill/batch.metal)。`batch_write` 让每个 SIMD 为一个请求的一个 KV 头写入新 K/V，每个 lane 写 4 个通道。空行直接跳过。
2. `batch_partial` 的 4 个 SIMD 分别计算共享一个 KV 头的 4 个查询头。小网格把每页分成 4 段或 2 段，长历史时一组直接处理整页，输出 FP32 的局部最大值、分母和加权分子。最后一页在读取前屏蔽尾部。
3. `batch_merge` 用同一个全局最大值重标定各段，合并分子、分母，最后归一化一次。结果为 `[B,1,Hq,128]`，不需要把历史 KV 拼成连续张量。

设计参考：[nano-vLLM 的调度器](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/scheduler.py)、[vLLM 的分块与抢占](https://docs.vllm.ai/en/latest/configuration/optimization/)、[前缀缓存](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)。这里只移植本地推理需要的机制。HTTP 层如何复用这条路径，见 [KazeServe](serving.md)。
