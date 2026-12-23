# P1：一个请求怎样生成下一个 token

这一阶段只处理一个请求。模型内部用 token 维代替长度为 1 的 batch 维，注意力张量是 `[L, H, D]`。模型只依赖算子接口；框架对照和正式路径共享模型结构与缓存逻辑。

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

- [embedding.metal](../src/kazebox/backends/kernels/embedding.metal)：一个线程读取选中行的一组 8 个码，只解出本次要用的词向量。
- [gemv.metal](../src/kazebox/backends/kernels/gemv.metal)：一个 SIMD 组负责 4 个输出通道，每个 lane 每次取 16 个输入值，复用于 4 行权重，再用 `simd_sum` 合并。短输入按行并行。
- [gemm.metal](../src/kazebox/backends/kernels/gemm.metal)：128 个线程协作处理 32、64 或 128 个 token 与 64 个输出通道。每次只在共享内存展开 64 × 64 的 BF16 权重块，交给 MPP 做乘加。连续的 8 个 token 块尽可能复用同一组权重，不足一组保持原顺序。

矩阵乘以 BF16 tile 为中间表示，矩阵向量乘在 FP32 中累加仿射校正。两者的舍入顺序不同，因此分块、解码与整段重算不要求逐位相同。

## 其余算子如何分工

- [rms.metal](../src/kazebox/backends/kernels/rms.metal)：一组线程处理一行，每线程保留 4 个值。先在 SIMD 内归约平方和，再用共享内存合并各组。用 `precise::rsqrt` 计算缩放系数，避免快速近似把临界值舍入到相邻的 BF16 值。
- [rope.metal](../src/kazebox/backends/kernels/rope.metal)：一线程旋转同一头的第 i 和 i+64 个通道。分块时位置加上历史长度。
- [swiglu.metal](../src/kazebox/backends/kernels/swiglu.metal)：四通道并行，从较小的 sigmoid 尾部恢复结果，再乘 gate 和 up。保留 BF16 的舍入位置。

## 为什么有几种注意力内核

每条路径都保持因果约束：若本轮查询长度是 L，写入后的可见长度是 S，第 i 个查询最多读取逻辑位置 S−L+i。每个分块维护最大值、指数和与加权 V 的和。合并时先换到同一个最大值，再归一化，避免构造完整的注意力分数矩阵。

| 条件 | 路径 |
| --- | --- |
| M5 已验证架构、首次连续预填充、L ≥ 32 | [flash_mpp](../src/kazebox/backends/kernels/flash_mpp.metal)：一组 SIMD 处理 16 行查询，循环读 32 行 KV，在寄存器中衔接两次矩阵乘。尾块向前滑动，屏蔽重复的键与重复写入。 |
| 其他多行输入且 S > 8 | [flash](../src/kazebox/backends/kernels/flash.metal)：一组 SIMD 负责 8 行查询，每轮 16 个键，支持跨页分块。 |
| 单行解码或 S ≤ 8 | [paged](../src/kazebox/backends/kernels/paged.metal)：每组 8 个 SIMD，组内每个 lane 管 4 个通道，按时间位置交错处理历史。 |
| 单行且 S ≥ 1536 | 同一头切成 8 段，超过 4096 时切成 16 段。[merge](../src/kazebox/backends/kernels/merge.metal) 用 FP32 合并各段的最大值、质量和未归一化输出。 |

MPP 快路径使用特定协作张量布局，只有已验证的 `applegpu_g17g` 启用；通用 Flash 仍是自研 Metal，而不是切换到 MLX SDPA。整个 Metal 后端的 GEMM 仍需要 Metal 4。

## 页表与请求生命周期

`SessionState` 每页 32 个 token。逻辑位置 39 在第 1 页内偏移 7；若页表为 `[2, 0, 1]`，实际读取的是物理页 0 的第 7 个槽位。所有层共享位置映射，各自保留独立 K/V。默认依顺序排页，测试会打乱顺序并用 NaN 填充无效槽位。

1. 按输入长度和生成上限预留页。每个 token 的 KV 字节数为 `36 × 2 × 8 × 128 × 2 = 147456`，即 144 KiB，不含权重、对齐和算子临时空间。
2. 同一轮的 36 层共用同一个起点。全部完成后才推进一次游标。
3. 首轮先完成必要的缓存写入，再返回第一个 token。后续将 GPU 上的 argmax 直接传给下一次前向，最多提前执行一步。若遇到 EOS，未交付的下一步会被丢弃。
4. 正常退出、达到上限或输出回调抛出异常时释放请求持有的 KV；这不同于强制清空 MLX 的全局内存池。

P1 为每个请求单独预留页面，没有实现跨请求的物理页池、写时复制或抢占。未来混合模型还需要把递归状态、卷积窗口和稀疏索引纳入会话，不能只复用这些 KV 页。
