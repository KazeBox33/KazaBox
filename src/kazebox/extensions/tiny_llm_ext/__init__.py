"""Load the bundled TinyLLM MLX extension. Never fall back to a global installation."""

from pathlib import Path

import mlx.core  # noqa: F401  # Register mx.array with nanobind before loading _ext.

from . import _ext
from ._ext import (
    _dense_attention_prefill_mma,
    axpby,
    load_library,
    paged_attention,
    paged_cache_update,
    quantized_embedding,
    quantized_matmul,
    rms_norm,
    rope,
    swiglu,
)

__all__ = [
    "_ext",
    "_dense_attention_prefill_mma",
    "axpby",
    "load_library",
    "paged_attention",
    "paged_cache_update",
    "quantized_embedding",
    "quantized_matmul",
    "rms_norm",
    "rope",
    "swiglu",
]

load_library(str(Path(__file__).resolve().parent))
