"""KazeBox adapter for the TinyLLM Week 2 and Week 3 native primitives."""

from collections import Counter
from functools import lru_cache
from math import prod

import mlx.core as mx

from kazebox.backends.attention import (
    DENSE_PREFILL_MIN_QUERY,
    dense_prefill_attention_mma,
    paged_attention,
    scaled_dot_product_attention_grouped,
)
from kazebox.backends.quantize import quantized_matmul, quantized_matvec_custom
from kazebox.extensions import prefill, tiny_llm_ext
from kazebox.models.weights import BITS, GROUP, W4
from kazebox.paged_kv_cache import PagedKvMetadata


@lru_cache(maxsize=16)
def _offset(position):
    return mx.array([position], dtype=mx.int32)


def _heads(x):
    """[L, H, D] -> [B=1, H, L, D]. Only flatten B * H at the extension boundary."""
    return x.transpose(1, 0, 2)[None]


class MetalOps:
    uses_paged_cache = True

    def __init__(self, *, mode="metal"):
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            raise RuntimeError("Metal backend requires an active Apple GPU")
        if mode not in ("metal", "metal-base", "metal-w4"):
            raise ValueError(f"Unknown Metal backend: {mode}")
        self.name = mode
        self.use_w4 = prefill.SUPPORTED and mode != "metal-base"
        self.use_mpp = prefill.SUPPORTED and mode == "metal"
        # Count requested operations, not GPU completions. MLX evaluates lazily.
        self.calls = Counter()

    def embed(self, tokens, w: W4):
        self.calls["embedding"] += 1
        return tiny_llm_ext.quantized_embedding(
            mx.contiguous(tokens),
            mx.contiguous(w.scales),
            mx.contiguous(w.biases),
            mx.contiguous(w.packed),
            GROUP,
            BITS,
        )

    def linear(self, x, w: W4):
        args = (w.scales, w.biases, GROUP, BITS, x, w.packed)
        rows = prod(x.shape[:-1])
        if rows <= 8:
            self.calls["gemv"] += 1
            return quantized_matvec_custom(*args, transpose_b=True)
        if self.use_w4 and rows >= 128 and x.dtype == mx.bfloat16 and w.packed.shape[0] % 64 == 0:
            self.calls["gemm_g128"] += 1
            flat = mx.contiguous(x.reshape(rows, x.shape[-1]))
            out = prefill.w4(
                flat, mx.contiguous(w.packed), mx.contiguous(w.scales), mx.contiguous(w.biases)
            )
            return out.reshape(*x.shape[:-1], -1)
        self.calls["gemm"] += 1
        return quantized_matmul(*args, transpose_b=True, use_simdgroup=True)

    def rms(self, x, scale, eps):
        self.calls["rms"] += 1
        return tiny_llm_ext.rms_norm(x, scale.astype(x.dtype), eps)

    def rope(self, x, position, theta):
        if x.ndim != 3 or x.shape[2] != 128 or x.dtype != mx.bfloat16:
            raise ValueError("Qwen3 RoPE requires BF16 [tokens, heads, 128]")
        self.calls["rope"] += 1
        return tiny_llm_ext.rope(x[None], _offset(position), x.shape[2], theta, False)[0]

    def activate(self, gate, up):
        self.calls["swiglu"] += 1
        return tiny_llm_ext.swiglu(gate, up)

    def attention(self, q, k, v):
        """Week 2: dense control when no paged session was requested."""
        if (
            any(x.ndim != 3 for x in (q, k, v))
            or k.shape != v.shape
            or q.shape[2] != k.shape[2]
            or not 0 < q.shape[0] <= k.shape[0]
            or not k.shape[1]
            or q.shape[1] % k.shape[1]
        ):
            raise ValueError("Incompatible GQA inputs")
        mask = "causal" if q.shape[0] > 1 else None
        scale = q.shape[2] ** -0.5
        inputs = [_heads(t) for t in (q, k, v)]
        if (
            q.shape[0] >= DENSE_PREFILL_MIN_QUERY
            and q.shape[2] == 128
            and all(t.dtype == mx.bfloat16 for t in inputs)
        ):
            self.calls["flash"] += 1
            out = dense_prefill_attention_mma(*inputs, scale=scale, mask=mask)
        else:
            self.calls["dense_fp32"] += 1
            out = scaled_dot_product_attention_grouped(
                *(t.astype(mx.float32) for t in inputs), scale=scale, mask=mask
            ).astype(q.dtype)
        return out[0].transpose(1, 0, 2)

    def paged(self, q, metadata: PagedKvMetadata):
        """Week 3: prefill and decode read the same physical page pool."""
        length = q.shape[0]
        fast = (
            self.use_mpp
            and length >= 128
            and q.dtype == mx.bfloat16
            and q.shape[-1] == 128
            and metadata.page_size == 128
            and isinstance(metadata.mask, str)
            and metadata.mask == "causal"
        )
        if length == 1:
            path = "paged_decode"
        elif length <= 8:
            path = "paged_prefill"
        else:
            path = "paged_mpp" if fast else "paged_mma"
        self.calls[path] += 1
        out = paged_attention(
            _heads(q),
            metadata.key_pages,
            metadata.value_pages,
            metadata.block_table,
            metadata.context_lens,
            metadata.page_size,
            scale=q.shape[-1] ** -0.5,
            mask=metadata.mask,
            use_mpp=fast,
        )
        return out[0].transpose(1, 0, 2)
