"""Compile the TinyLLM schedules once, then dispatch through torch.ops."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache
def ops():
    from torch.utils.cpp_extension import load

    sources = sorted((Path(__file__).parent / "csrc").glob("*.cu"))
    load(
        name="kazebox_cuda_ops",
        sources=[str(path) for path in sources],
        extra_cuda_cflags=["-O3", "-lineinfo", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"],
        is_python_module=False,
    )
    return torch.ops.kazebox_cuda
