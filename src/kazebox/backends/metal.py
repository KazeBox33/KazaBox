"""Dispatch our own BF16 Metal programs through MLX's runtime compiler."""

import math
from collections import Counter
from functools import cache, lru_cache
from pathlib import Path

import mlx.core as mx

from kazebox.cache import PAGE_SIZE
from kazebox.models.weights import W4

_KERNELS = Path(__file__).with_name("kernels")
_MPP = (
    "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
)


@cache
def _kernel(name, names, header):
    return mx.fast.metal_kernel(
        name="kazebox_" + name,
        input_names=list(names),
        output_names=["out"],
        header=header,
        source=(_KERNELS / f"{name}.metal").read_text(),
    )


@lru_cache(maxsize=16)
def _scalar(value, dtype):
    return mx.array([value], dtype=dtype)


class MetalOps:
    """Strict dispatch: unsupported inputs raise instead of silently switching to MLX ops."""

    name = "metal"

    def __init__(self):
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            raise RuntimeError("Metal backend requires an active Apple GPU")
        self.calls = Counter()
        # The cooperative tensor lane mapping in flash_mpp is specific to M5.
        self.mpp_attention = mx.device_info()["architecture"] == "applegpu_g17g"

    def _run(
        self,
        name,
        names,
        inputs,
        shape,
        grid,
        threads,
        *,
        template=(),
        header="",
        dtype=mx.bfloat16,
    ):
        program = _kernel(name, names, header)
        (out,) = program(
            inputs=inputs,
            output_shapes=[shape],
            output_dtypes=[dtype],
            grid=grid,
            threadgroup=(threads, 1, 1),
            template=list(template),
        )
        self.calls[name] += 1
        return out

    def embed(self, tokens, w: W4):
        if tokens.ndim != 1 or tokens.dtype not in (mx.int32, mx.uint32):
            raise ValueError("Expected one integer vector of token IDs")
        packs = w.packed.shape[1]
        return self._run(
            "embedding",
            ("ids", "packed", "scales", "biases"),
            [tokens, w.packed, w.scales, w.biases],
            (tokens.size, packs * 8),
            (packs, tokens.size, 1),
            min(128, packs),
        )

    def linear(self, x, w: W4):
        rows, width = x.shape
        channels, packed_width = w.packed.shape
        if (
            x.dtype != mx.bfloat16
            or w.packed.dtype != mx.uint32
            or w.scales.dtype != mx.bfloat16
            or w.biases.dtype != mx.bfloat16
            or width != 8 * packed_width
            or width % 128
            or channels % 4
            or w.scales.shape != (channels, width // 128)
            or w.biases.shape != w.scales.shape
        ):
            raise ValueError("Expected [M, K] BF16 and [N, K/8] W4/G128 with N divisible by 4")
        names = ("x", "packed", "scales", "biases")
        args = [x, w.packed, w.scales, w.biases]
        # Small projections keep affine correction in FP32. Wide MLPs amortize
        # materializing BF16 tiles earlier than attention projections do.
        switch = 16 if max(width, channels) >= 8192 else 32
        if rows < switch or channels % 64:
            return self._run(
                "gemv", names, args, (rows, channels), (((channels + 7) // 8) * 64, rows, 1), 64
            )
        height = 32 if rows < 64 else 64
        if rows >= 128 and channels >= 2048:
            height = 128
        return self._run(
            "gemm",
            names,
            args,
            (rows, channels),
            (128 * (channels // 64), (rows + height - 1) // height, 1),
            128,
            template=(("ROWS", height),),
            header=_MPP,
        )

    def rms(self, x, scale, eps):
        width = x.shape[-1]
        if x.dtype != mx.bfloat16 or scale.dtype != mx.bfloat16 or scale.shape != (width,):
            raise ValueError("Expected BF16 RMSNorm with one scale per channel")
        threads = width // 4
        if width % 128 or not 0 < width <= 4096:
            raise ValueError("Unsupported RMSNorm width")
        return self._run(
            "rms",
            ("x", "scale", "epsilon"),
            [x, scale, _scalar(eps, mx.float32)],
            x.shape,
            (threads, x.size // width, 1),
            threads,
            template=(("WIDTH", width), ("THREADS", threads)),
        )

    def rope(self, x, position, theta):
        if x.dtype != mx.bfloat16 or x.ndim != 3 or x.shape[-1] != 128:
            raise ValueError("RoPE requires BF16 [tokens, heads, 128]")
        return self._run(
            "rope",
            ("x", "start", "step"),
            [x, _scalar(position, mx.uint32), _scalar(math.log2(theta) / 64, mx.float32)],
            x.shape,
            (x.size // 2, 1, 1),
            min(256, x.size // 2),
        )

    def activate(self, gate, up):
        if (
            gate.dtype != mx.bfloat16
            or up.dtype != gate.dtype
            or up.shape != gate.shape
            or gate.size % 4
        ):
            raise ValueError("SwiGLU requires two matching BF16 tensors in groups of four")
        return self._run(
            "swiglu",
            ("gate", "up"),
            [gate, up],
            gate.shape,
            (gate.size // 4, 1, 1),
            min(256, gate.size // 4),
        )

    def attention(self, q, k, v):
        return self._attend(q, k, v, None, k.shape[0])

    def paged(self, q, layer, state, end):
        return self._attend(q, layer.keys, layer.values, state.pages, end)

    def _attend(self, q, k, v, pages, end):
        length, heads, dim = q.shape
        if (
            dim != 128
            or k.shape != v.shape
            or k.ndim != 3
            or k.shape[-1] != dim
            or not 0 < length <= end <= k.shape[0]
            or not k.shape[1]
            or heads % k.shape[1]
            or any(a.dtype != mx.bfloat16 for a in (q, k, v))
        ):
            raise ValueError("Expected compatible BF16 GQA heads, D=128 and valid context")
        if self.mpp_attention and pages is None and length == end and length >= 32:
            return self._run(
                "flash_mpp",
                ("q", "k", "v"),
                [q, k, v],
                q.shape,
                (32 * ((length + 15) // 16), heads, 1),
                32,
                header=_MPP,
            )
        names = ("q", "k", "v", "pages", "end_pos")
        table = pages if pages is not None else _scalar(0, mx.uint32)
        args = [q, k, v, table, _scalar(end, mx.uint32)]
        # A single eight-row tile or less can keep probabilities in FP32 without
        # paying for the full matrix pipeline. Decode uses the same reduction.
        if length == 1 or end <= 8:
            # Split only long histories. Each partial stores 128 unnormalized
            # values and a padded float4 with the local maximum and mass.
            parts = 1 if end < 1536 else (8 if end <= 4096 else 16)
            partial = self._run(
                "paged",
                names,
                args,
                q.shape if parts == 1 else (heads, parts, 132),
                (256 * length, heads, parts),
                256,
                template=(("PAGED", pages is not None), ("PAGE", PAGE_SIZE), ("PARTS", parts)),
                dtype=mx.bfloat16 if parts == 1 else mx.float32,
            )
            if parts == 1:
                return partial
            return self._run(
                "merge",
                ("partial",),
                [partial],
                q.shape,
                (32, heads, 1),
                32,
                template=(("PARTS", parts),),
            )
        return self._run(
            "flash",
            names,
            args,
            q.shape,
            (((length + 7) // 8) * 32, heads, 1),
            32,
            template=(("PAGED", pages is not None), ("PAGE", PAGE_SIZE)),
            header="#include <metal_simdgroup_matrix>\n",
        )
