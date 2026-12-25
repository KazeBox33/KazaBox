"""KazeBox prefill extension. The TinyLLM extension remains the control."""

from pathlib import Path

import mlx.core as mx

from . import _prefill
from ._prefill import decode, paged, w4

# The cooperative tensor layout used for row reductions is verified on this M5.
SUPPORTED = mx.device_info()["architecture"] == "applegpu_g17g" and _prefill.load_library(
    str(Path(__file__).resolve().parent)
)

__all__ = ["SUPPORTED", "decode", "paged", "w4"]
