# P1：一个请求怎样生成下一个 token

本篇描述 Qwen3。Qwen4 的四路残差、稀疏索引、递推矩阵与 PLE 状态见 [P2 导读](qwen4.md)。

本文先看 `kazebox run` 的单请求路径。模型内部省略长度为 1 的 batch 维，投影后的注意力张量是 `[L, H, D]`。正式路径和 MLX 对照共享模型结构与生成循环，分别维护 KV 存储。多请求如何共用这份模型，见[批处理与调度](batching.md)。

```text
prompt -> tokenizer -> generate -> SessionState
                           |
                           v
                     Qwen3.forward
                           |
    embedding -> 36 decoder blocks -> RMSNorm(last) -> tied vocabulary
                     |                                    |
             MLXOps or MetalOps                        argmax
                                                          |
                             next decoder input <---------+---> stream
```

## 一层的形状

| 步骤 | 输入与输出 |
| --- | --- |
| W4 词嵌入 | `[L]` → `[L, 2560]` |
| RMSNorm 与 Q、K、V 投影 | Q 为 `[L, 32, 128]`，K/V 为 `[L, 8, 128]` |
| Q/K 单头归一化与 RoPE | 保持形状不变，位置从已缓存的 token 数开始 |
| 因果 GQA | 四个查询头共用一个 KV 头，结果 `[L, 32, 128]` |
| 输出投影与残差 | `[L, 4096]` → `[L, 2560]` |
| RMSNorm、gate 与 up、SwiGLU | 两路 `[L, 9728]` 合成一路 |
| down 与残差 | `[L, 9728]` → `[L, 2560]` |
| 末位词表投影 | 最后一层后只取最后位置，得到 `[151936]` |

预填充时，每层中间仍需要所有 token 的特征。只在最后一层之后省略非末位的词表投影。纯缓存分块不需要预测 token。

## 权重如何计算

每个 uint32 按低位在前的顺序存放 8 个 4-bit 码。每 128 个输入通道共享一对 BF16 的 scale 和 bias。对同一组，解码可以提取公因子：

```text
w[i] = scale * code[i] + bias
sum(x[i] * w[i]) = scale * sum(x[i] * code[i]) + bias * sum(x[i])
```

先看 `metal-base`：[quantized_matmul.cpp](../src/kazebox/extensions/src/quantized_matmul.cpp) 根据矩阵形状选择 [Metal 内核](../src/kazebox/extensions/src/quantized_matmul.metal)。用源码里的记号，输入 `[M,N]`，输出 `[M,K]`。M 是本次投影的行数，不是已缓存的长度。

- 词嵌入：一个线程负责一个 token 的一个特征，用列号定位打包字与其中的 4-bit 码。
- `1 ≤ M ≤ 8`：BF16 走 x4 GEMV。一个线程组有两个 SIMD，每个 SIMD 负责同一行的 4 个输出通道。每个 lane 每轮读取 16 个输入值，把位权的倒数先乘到输入上，复用于四路 `dot_masked_halfword`；`simd_sum` 归约后由 lane 0 写回。
- `M > 8`：在 Apple10 GPU 家族、已编译 NAX 内核、K 能被 64 整除时，128 线程协作，每轮展开 `64 × 64` 权重块，4 个 SIMD 用 Metal 4 MPP 乘加。输出块分别为 `32/64/128 × 64`，按 `M ≤ 32`、`M ≤ 64`、更长选择。其余 BF16 形状走原版 [CooperativeBlockMMA](../src/kazebox/extensions/src/cooperative_matrix.h) 的 `32 × 32` 分块路径。

所以即使提示很长，最后一个位置的词表投影仍然走 GEMV。同一段文本分块后若 M 改变，舍入顺序也可能变化。

## M5 上如何加速预填充

`metal-w4` 和 `metal` 在已验证的 M5 架构（`applegpu_g17g`、Apple10）上，遇到 BF16 激活、W4/G128、`M ≥ 128` 且 `K % 64 = 0` 时，改由 [W4Prefill](../src/kazebox/extensions/prefill/prefill.cpp) 调度 [w4_group128](../src/kazebox/extensions/prefill/w4.metal)。其余形状继续用上述实现。

1. **分工。** 一个线程组负责 128 行 token × 64 列输出。常规为 4 个 SIMD，共 128 个线程；每两个线程解一个输出通道的 128 个权重，每线程读 8 个 uint32。`N ≥ 8192` 且 `M ≥ 512` 的完整块改用 8 个 SIMD，每通道 4 个线程，每线程读 4 个 uint32。Qwen3-4B 的 down 投影属于后者。
2. **一次处理完整量化组。** 每个 16 位半字用四个掩码取码，把除以 1、16、256、4096 合到 scale 中。反量化后只把 `64 × 128` 的 BF16 权重块放入线程组共享内存，复用于 128 个 token。相较原先每 64 个特征同步两次，现在每 128 个特征同步两次。输入直接从设备内存读取，MPP 协作乘加并以 FP32 累积。
3. **调度顺序。** 把网格按最多 8 个完整的 token 块分组，让相邻线程组优先复用同一片权重。最后剩 6 块时分为 4 块和 2 块。剩 7 块时补 1 个空块，宽投影剩 3 块时也补 1 个；空块在读输入前整组退出。这些选择来自 M5 上的投影实测，不是正确性要求。
4. **尾块。** 整块免去逐元素边界判断。不足 128 行的部分单独启动 32、64、96 或 128 行的内核，向前滑动取满输入，只写未覆盖的行。例：`M=145` 时首块写 0 至 127 行，尾块读 113 至 144 行，只写 128 至 144 行。最多重复算 31 行，不会越界。

## 其余算子如何分工

见 [week2_kernels.cpp](../src/kazebox/extensions/src/week2_kernels.cpp) 和 [week2_kernels.metal](../src/kazebox/extensions/src/week2_kernels.metal)。

- RMSNorm：一组线程处理一行，`D ≤ 4096` 时每线程在寄存器中保留最多 4 个值，先在 SIMD 内归约平方和，必要时跨 SIMD 合并。更宽的行用 256 线程分两遍读取。
- RoPE：输入 `[1,L,H,128]`。线程坐标 x 选择通道对 `(i, i+64)`，y 选择连续 4 个头，z 选择 token。每线程只算一次角度，复用到最多 4 个头。位置由历史长度加块内位置得到。
- SwiGLU：gate 和 up 已分别投影完成。每线程对一个特征用 FP32 算 `SiLU(gate) × up`，写回 BF16。

## 为什么有几种注意力内核

默认和对照共用 Week 3 的页池和页表。原版 [Week 3 分派](../src/kazebox/extensions/src/paged_attention.cpp) 和 [分页注意力](../src/kazebox/extensions/src/paged_attention.metal) 将 Q 从 `[B,Hq,L,D]` 变成 `[B × Hq,L,D]`，K/V 保持分页布局。下面按 Qwen3 的 BF16、D=128 说明。L 指**本轮输入长度**，不是整个历史。

| 条件 | 线程组的任务 |
| --- | --- |
| `L = 1` | `paged_decode_128`：8 个 SIMD 分摊同一个头的历史位置。每个 lane 负责 4 个通道，最后合并各 SIMD 的在线 softmax 统计量。 |
| `2 ≤ L ≤ 8` | `paged_prefill_128`：一组只有 1 个 SIMD，计算一个查询头的一行。 |
| `L ≥ 128` 且满足 M5 条件 | 仅 `metal`：[kazebox_paged_mpp](../src/kazebox/extensions/prefill/paged.metal) 的 2 个 SIMD 各算同一个查询头的 16 行，每轮直接读物理页中的 32 行 KV。 |
| 其余 `L > 8` | `paged_attention_mma_bf16_d128`：8 个 SIMD 共算 64 行查询，每个 SIMD 负责 8 行，每轮协作加载 32 行 KV。 |

新路径限定单请求、128-token 页和标准因果掩码。保留 Q 和输出的 `[L,Hq,128]` 布局，按页表定位 K/V。每个 SIMD 先算 `QKᵀ`，按行更新最大值、分母与已累计的分子，再算 `P × V`。末页只暴露有效槽位，避免无效 V 参与 `0 × NaN`。矩阵形状和归约顺序有变化，因此与原版按数值门槛验证，不要求逐位相同。

写入后若可见长度为 S，查询行 i 最多读取逻辑位置 `S-L+i`。各块使用在线 softmax，不需要物化完整的分数矩阵。[Week 2 稠密 FlashAttention](../src/kazebox/extensions/src/flash_attention.metal) 仍可独立对照：BF16、D=128、L ≥ 9 时处理 32 行查询、每轮 16 行 KV；短输入用原版分组 FP32 路径。默认的分页推理无需先拼接出连续 KV。

## 页表与请求生命周期

1. [Qwen3](../src/kazebox/models/qwen3.py) 每层持有一个 [TinyKvPagedPool](../src/kazebox/paged_kv_cache.py)。[SessionState](../src/kazebox/cache.py) 限制请求长度，并为每层绑定独立的 `TinyKvPagedCache`。物理 K/V 各为 `[P,Hkv,128,D]`，首次写入至少分配 4 页，容量不足时翻倍。每个有效 token 跨 36 层的 KV 数据共 `36 × 2 × 8 × 128 × 2 = 144 KiB`，不含空槽和临时空间。
2. `update_and_fetch_paged` 将新 K/V 按页切片，用 `paged_cache_update` 写入，返回页表与有效长度。例：逻辑位置 131 在逻辑页 1、偏移 3；若表为 `[2,0]`，就读物理页 0 的槽位 3。未填充槽位不参与注意力。
3. 各层从同一个绝对位置开始。全部成功后推进请求游标，构图中途失败则回退已追加的层。分块预填充时，中间块只写缓存，不做词表投影。
4. [生成循环](../src/kazebox/engine.py) 与 TinyLLM 一样，先算 `logits - logsumexp(logits)`，再选 argmax 并同步取得 token。遇到 EOS 立即结束，不提前提交下一步。
5. 请求结束或回调异常时归还物理页。页池仍归模型所有；页可复用，但旧请求的内容不作为新请求的上下文。

`MLXOps` 对照使用独立的存储和稠密注意力，不经上述 C++ 扩展。`generate` 不跨请求保留前缀；[LLMEngine](../src/kazebox/llm_engine.py) 则支持只读整页复用、并发调度和抢占。
