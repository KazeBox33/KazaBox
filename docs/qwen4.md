# P2：Qwen4-35B-A3B 文本推理

KazeBox 负责权重映射、前向、会话、采样和调度。本篇的 P2 数据针对指定混合量化文本快照。另支持 [P4 的 4-bit 快照与 SSD 分层](tiering.md)，两种权重均为纯文本，单请求可另配[原生 MTP 预测头](qwen4-pipeline.md)。模型代码不依赖 Transformers、MLX-LM、MLX-VLM 或 vLLM。

**P2 验收快照（2026-12-24）。** 在 M5 24 GiB 上，快速模式和未改动的 MLX-VLM 参考前向逐层匹配；稳定模式和统一归约规则后的参考前向逐层匹配。两组各 6 个样例，共 480 份 BF16 层输出、28 组完整 logits。单请求 4 档输入 × 3 轮 × 32 个生成 token，快速模式与未改动的参考实现 384 / 384 一致。

| 输入 token | 首 token ms | 解码 token/s | 含预填充的输出 token/s |
| ---: | ---: | ---: | ---: |
| 128 | 203 | 41.09 | 33.41 |
| 512 | 784 | 40.46 | 20.65 |
| 2071 | 3476 | 37.81 | 7.45 |
| 4064 | 7396 | 36.70 | 3.88 |

表中是快速模式、固定输出 32 个 token 的预热后三轮中位数，非 HTTP 结果。加载后 MLX 活跃内存 12.75 GiB，计时窗口内峰值 13.15 GiB，不含全部系统开销。512 输入的稳定模式首 token 为 4,758 ms，解码 33.76 token/s，两种模式不要混用。

## 在 Mac 上运行

先完成 [README 的安装步骤](../README.md)。运行需要 Metal 和至少 24 GiB 统一内存，已验证 Apple M5。不要在 24 GiB 设备上同时启动两份大模型。默认上下文上限为 4,096 个 token，包含输入、聊天模板和预留输出。

已有下方快照时无需重复下载。使用 `--model Qwen4-35B-A3B` 时，依次查找环境变量 `KAZEBOX_QWEN4_MODEL`、当前目录的 `weights/Qwen4-35B-A3B` 和固定版本的 Hugging Face 缓存。也可直接传本地目录。

```bash
uv run --locked hf download VisualInference/Qwen4-35B-A3B-MLX-2bit-24GB \
  --revision d546f85af8d5aa478636989320d251868f34abf8
uv run --locked kazebox verify --model Qwen4-35B-A3B
uv run --locked kazebox run --model Qwen4-35B-A3B "只输出一个数字，17加25等于多少？" --stats
uv run --locked kazebox batch --model Qwen4-35B-A3B "什么是 MoE？" "简述 KV 缓存。" --stats
uv run --locked kazebox serve --model Qwen4-35B-A3B --port 8000
# 另一种启动方式：优先缩短首 token 等待，二选一即可
uv run --locked kazebox serve --model Qwen4-35B-A3B --backend mlx-native --no-prefix-cache
```

`serve` 的请求格式见 [KazeServe](serving.md)，请求中的模型名也要写成 `Qwen4-35B-A3B`。两种聊天入口均关闭思考；`--raw` 与 SDK 的字符串输入不套用聊天模板。生成遇到 248046 或 248044 即停止。

| 路径 | 用途 | 量化投影和注意力 |
| --- | --- | --- |
| `mlx-native` | `run` 默认；`batch` 和 `serve` 需显式指定并加 `--no-prefix-cache` | 使用 MLX 按形状选取的矩阵乘。多 token 直接读取选中的块，单 token 用向量 SDPA，超出预算时使用布尔掩码。 |
| `mlx-replay` | `batch`、`serve` 和 SDK 可选 | 与快速模式使用同一投影；只复用固定块边界，抢占后按原形状重放提示块和已生成 token。 |
| `mlx-hybrid` | `batch`、`serve`、SDK 默认，也可由 `run --backend mlx-hybrid` 选择 | 固定逐行投影与专家归约，预填充和解码使用同一组索引注意力运算。允许任意分块、共享前缀与抢占重算，预填充较慢。 |

`mlx-native` 也是 KazeBox 的模型，不是调用外部参考框架。改变 chunk 大小时，部分低比特矩阵会在矩阵乘和向量乘之间切换，BF16 尾数变化可能改变专家路由。原生投影与严格稳定投影不承诺逐字一致。用同一模型比较任意分块和重算时用稳定模式。

以两条请求各解码一个 token 为例：`Matrix.rows` 把输入看成 `[2, 1, D]`。M5 上适用的 G64 矩阵走 [双行 Metal 投影](../src/kazebox/models/qwen4/projections.py)，两个向量只读一次打包权重，各自归约。其他形状可以广播权重批次维 `[1, O, packed_D]`。稳定模式对整个提示词做独立逐行归约；快速模式只对单步解码和敏感的小门控采用该策略。

## 一层怎样算

先读 [model.py](../src/kazebox/models/qwen4/model.py) 的 `forward_batch` 与 `Layer.__call__`。下图用 B 表示请求数、T 表示当前块长度。特征维 8192 是四路残差拼接后的宽度，不是单个 token 的词嵌入宽度。

```text
[B,T] -> embedding [B,T,2048] -> copy to four streams [B,T,8192]
  |
  +-- 40 layers: (DeltaNet, DeltaNet, DeltaNet, QSA) x 10
  |    layer 2 only: add PLE
  |    mixer -> [B,T,2048] -> attention -> gated residual [B,T,8192]
  |    mixer -> [B,T,2048] -> MoE       -> gated residual [B,T,8192]
  |
  +-- final mixer -> last position -> untied LM head [B,248320]
```

1. **[权重](../src/kazebox/models/qwen4/weights.py)**：按分片索引只加载 `language_model` 的 2,546 个张量，转换成 766 组打包投影和其余参数。按矩阵读取 W2/3/4/6/8，主干均为 G64。转换发生在加载时，不展开所有专家，不复制第二份模型，也不是从 BF16 重新量化。
2. **[四路混合与 MoE](../src/kazebox/models/qwen4/blocks.py)**：分路零中心 RMSNorm 使用 `1 + weight`。低秩门将四路混成一路，子层算完再按四个注入权重写回。路由器从 256 个专家选 8 个，重归一化后加权求和，另加一个带门的共享专家。长输入先按专家号排序以复用权重，之后恢复 token 顺序。
3. **[DeltaNet](../src/kazebox/models/qwen4/delta.py)**：保存前 3 行卷积输入。16 个 K 头对应 32 个 V 头，每个 V 头更新一个 FP32 的 128 × 128 递推矩阵。一个 SIMD 组维护矩阵的一行，每个 lane 维护 4 个元素。先衰减，再用当前 V 与预测值之差修正，最后用 Q 读出结果。
4. **[QSA](../src/kazebox/models/qwen4/qsa.py)**：16 个 Q 头共享 2 个 KV 头，每头 256 维，只旋转前 64 维。每 4 个索引 K 汇成一个摘要。第 2,051 个位置能看 512 个完整块和 3 个尾 token；第 2,052 个位置有 513 个完整块，首次只保留其中 512 个。索引内核中一个线程组对应一个查询位置的一个头，32 个 SIMD 组分摊历史，每个 lane 负责 8 维，最后合并在线 softmax。稀疏选择减少参与计算的历史，不会删除原始 K/V。
5. **[PLE](../src/kazebox/models/qwen4/ple.py)**：只在第 2 层生效。用最近两枚 token 和当前 token 组成二元、三元组，每类取 8 行，每行还原 128 维。磁盘表每行 64 字节，前 48 字节为 Q3 码，后 16 字节为 BF16 scale 和 bias。通过只读内存映射按行访问，不把约 9.54 GiB 表全量上传。这里只对 PLE 按需读取，专家权重仍常驻。

P2 的 DeltaNet 递推、QSA 索引注意力和部分 RoPE 通过 `mx.fast.metal_kernel` 在本机编译。量化矩阵乘、专家 gather、卷积、部分归一化与向量 SDPA 等仍使用 MLX。P1 的 TinyLLM C++/Metal 扩展和 Qwen3 路径保留，不能把 W4/G128 内核直接套到这些混合位宽矩阵上。

## 保存与恢复

[SessionState](../src/kazebox/models/qwen4/state.py) 只在整层网络成功构图后替换状态；历史张量不原地覆盖。一个非空快照含 101 个张量：30 × 2 个 DeltaNet 窗口与矩阵、10 × 4 个 QSA 状态、1 个 PLE 窗口，另有模型和模式标识、位置和最近两枚 token。模型的打包权重不写进快照。

```python
from pathlib import Path
import mlx.core as mx
from kazebox import snapshot
from kazebox.models.qwen4 import Qwen4

path = snapshot.resolve(snapshot.QWEN4)
net = Qwen4.load(path)  # stable=True
ids = snapshot.tokenizer(path).encode("def add(a, b):", add_special_tokens=False).ids
with net.create_kv_cache() as session:
    net.forward(ids[:-1], state=session, cache_only=True)
    prefix = session.snapshot()
    session.save(Path("session.safetensors"))
    answer = net.forward(ids[-1:], state=session)
    session.restore(prefix)  # 也可以从同一位置接另一条分支

with net.create_kv_cache() as restored:
    restored.load(Path("session.safetensors"))
    again = net.forward(ids[-1:], state=restored)
    assert mx.array_equal(answer, again).item()
    assert mx.array_equal(net.forward(ids), again).item()
```

快照是已消费 token 的模型状态，不含尚未送入模型的 token、采样器随机状态、聊天文本或 HTTP 连接。只加载可信、同一快照版本、同一运行模式保存的状态。模型权重和会话文件均不提交到仓库。

## 调度与内存

[适配器](../src/kazebox/models/qwen4/runtime.py) 复用 P5 的调度器。常驻模式默认最多 2 个活跃请求，上限 4 个请求和每步 256 个 token。分层模式会合并同一层的专家读取，步预算另见 [P4](tiering.md)。预填充按请求逐块处理；解码时 DeltaNet、MoE 和 QSA 的投影合批。只有 QSA 的位置、索引和注意力计算需要按不同的历史长度拆开。

- **稳定模式**每步默认 128 个 token。有一路解码时，另一路可以做 127 个 token 的预填充。允许抢占和重算。
- **快速模式**每步默认 144 个 token，完整提示块固定为 128。这样一路解码时，另一路仍能按 128 切块，预填充末块才用实际余数。降低每步预算时，固定块长变为 `min(128, max(1, 步预算 - 最大并发 + 1))`。按每个请求的最大历史提前预留块数，放不下就排队。SDK 使用 `LLM("Qwen4-35B-A3B", backend="mlx-native", enable_prefix_caching=False)`。

这里的 128-token 块是调度额度，不是 Qwen3 物理分页。每个会话的固定状态约 61.55 MiB；10 层 BF16 K/V 每 token 共 20 KiB，另有每 4 个 token 共 2.5 KiB 的索引摘要和未完成尾块。前缀索引最多保存两个完整状态，按最近使用淘汰，命中必须逐 token 一致且保留至少一个输入用于计算 logits。只共享 K/V 会丢失递推、卷积与 PLE 历史。按逻辑状态估计的容量不含模型权重、临时张量、分配器缓存或系统页缓存。

## 验收与复现

两套外部环境都只用于对照，不能装入项目的 `.venv`。跳过参考对照时，省略 `qwen4_parity` 和两条测速命令的 `--reference-python`、`--vllm` 参数。

```bash
uv venv --python 3.12 artifacts/p2-ref
REF_PYTHON=artifacts/p2-ref/bin/python
uv pip install --python "$REF_PYTHON" mlx==0.32.5 transformers==5.27.1 \
  'git+https://github.com/Neywa-Labs/mlx-vlm.git@bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1'

uv venv --python 3.12 artifacts/vllm-p2
V=artifacts/vllm-p2/bin/python
uv pip install --python "$V" 'https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl'
uv pip install --python "$V" 'https://github.com/vllm-project/vllm-metal/releases/download/v0.35.0.dev20261223190713/vllm_metal-0.35.0.dev20261223190713-cp312-cp312-macosx_15_0_arm64.whl' transformers==5.25.1
uv pip install --python "$V" -r https://raw.githubusercontent.com/vllm-project/vllm-metal/086c2ad2229880d53e16133e1b6b7e6f7aa07dba/vllm_metal/requirements-torch.txt
```

本机的 vLLM Metal 0.35.0 发布版无法识别这个模型；使用了[开发版插件](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0.dev20261223190713)和 [Qwen4 支持表](https://github.com/vllm-project/vllm-metal/blob/086c2ad2229880d53e16133e1b6b7e6f7aa07dba/docs/supported_models.md)对应的文本路径。主包名含 `+cpu`，启动日志必须显示 MLX 设备为 GPU。插件指定的 torch 夜版覆盖了主包 2.14.0 的声明，因此 `uv pip check` 会报告该差异。夜版可能下架，换版本时必须重新建立基线。

```bash
uv run --locked python -m pytest -q tests/test_qwen4.py
KAZEBOX_TEST_QWEN4=1 uv run --locked python -m pytest -q -m qwen4
uv run --locked python -m benchmarks.qwen4_parity --long --reference-python "$REF_PYTHON"
uv run --locked python -m benchmarks.qwen4 --reference-python "$REF_PYTHON" \
  --lengths 128 512 2071 4064 --tokens 32 --rounds 3 --output artifacts/p2-e2e.json
uv run --locked python -m benchmarks.serving --model Qwen4-35B-A3B \
  --cases 1x512 2x512 --tokens 32 --rounds 3 --output artifacts/p2-serve.json \
  --vllm artifacts/vllm-p2/bin/vllm
uv run --locked python -m benchmarks.serving --model Qwen4-35B-A3B \
  --cases 1x512 2x512 --tokens 128 --rounds 3 --output artifacts/p2-serve-128.json \
  --vllm artifacts/vllm-p2/bin/vllm
```

每轮轮换实现和输入长度的次序；每个实现启动独立进程并预热。不同时常驻两份模型。单请求参考环境为 [Neywa-Labs/MLX-VLM 指定提交](https://github.com/Neywa-Labs/mlx-vlm/tree/bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1)，不是官方 MLX-LM。

- 快速模式比对未修改的参考前向。稳定模式在独立参考进程中使用该库的 singleton 投影并关闭专家的矩阵归约切换；输出宽度为 1 或 4 的小门控即使在单步也用逐行归约。分别比较每层完整四路残差和最后位置的全部 logits，先验证有限 BF16，再比对形状和逐字节摘要。长输入只记录最后一个块的逐层值，前面各块照常计算并保留历史。
- 单请求性能从已经分词的 ID 开始，不含加载，逐长度预热。首 token 时间包含词表投影和选词，decode 为之后的 token 数除以用时。固定长度忽略 EOS；另用 4 个短问题检查格式和结束行为，不代表知识或编程能力。HTTP 基准包含提交、排队和传输，计到客户端看到首段正文，不与引擎 TTFT 混用。
- HTTP 固定两路、每步 144 个 token，关闭前缀复用。KazeBox 设 16 个逻辑块，vLLM 设 1,024 上下文和 192 MiB 页池。两种内存布局不同，不宣称预算字节相等。查看 `peak_visible_streams` 确认双路正文有重叠，用 `text_sha256` 对照合并后的响应正文；相同长度不保证生成了相同文本。若内存探测失败，应先释放其他工作负载，保留保护机制。
- 参考依据：[Qwen4 模型说明](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[混合量化快照](https://huggingface.co/VisualInference/Qwen4-35B-A3B-MLX-2bit-24GB)、[MLX-VLM 的 Qwen4 结构与索引归约](https://github.com/Neywa-Labs/mlx-vlm/tree/bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1/mlx_vlm/models/qwen4_exp) 和 [MIT 许可](../LICENSES/MLX-VLM-MIT.txt)。模型与数据按各自上游许可单独获取。
