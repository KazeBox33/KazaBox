"""Index packed expert rows without evaluating the full MLX tensors."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from kazebox.extensions.prefill._prefill import read_experts


@dataclass(frozen=True)
class DiskRows:
    path: Path
    offset: int
    stride: int
    shape: tuple[int, ...]
    dtype: mx.Dtype


def index_rows(path, tensors):
    """Cross-check byte spans against MLX's lazy shape/dtype before dropping the arrays."""
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        length = int.from_bytes(f.read(8), "little")
        start = 8 + length
        if not 0 < length <= 100_000_000 or start > size:
            raise ValueError(f"Invalid tensor header in {path.name}")
        header = json.loads(f.read(length))
    rows = {}
    for key, array in tensors.items():
        spec = header[key]
        lo, hi = spec["data_offsets"]
        if (
            array.ndim not in (2, 3)
            or not array.size
            or tuple(spec["shape"]) != array.shape
            or {"U32": mx.uint32, "BF16": mx.bfloat16}.get(spec["dtype"]) != array.dtype
            or not 0 <= lo < hi <= size - start
            or hi - lo != array.nbytes
        ):
            raise ValueError(f"Invalid expert tensor span: {key}")
        rows[key] = DiskRows(
            path, start + lo, array.nbytes // array.shape[0], array.shape, array.dtype
        )
    return rows


class Bank:
    """Packed MLX arrays with exclusive write access until the layer consumes them."""

    def __init__(self, rows, capacity):
        self.arrays = tuple(mx.zeros((capacity, *r.shape[1:]), r.dtype) for r in rows)
        mx.eval(self.arrays)
        self.buffers = [memoryview(a).cast("B") for a in self.arrays]
        self.views = [np.frombuffer(buf, dtype=np.uint8) for buf in self.buffers]

    def copy(self, source, moves, rows):
        for dst, src, row in zip(self.buffers, source.buffers, rows, strict=True):
            stride = row.stride
            for i, j in moves:
                dst[j * stride : (j + 1) * stride] = src[i * stride : (i + 1) * stride]


class RowStore:
    read_lanes = 1

    def __init__(self, rows, files):
        self.rows = rows
        self.parts = [(files[r.path].fileno(), r.offset, r.stride) for r in rows]
        self.width = sum(row.stride for row in rows)

    def fill(self, bank, requests, *, submit=None):
        if not requests:
            return
        try:
            ordered = sorted(requests.items())
            sparse = 1 < len(ordered) <= 8 and ordered[-1][0] - ordered[0][0] >= len(ordered)
            lanes = self.read_lanes if sparse else 1
            if submit is not None or lanes > 1:
                read_experts(self.parts, bank.views, ordered, lanes, submit)
            else:
                read_experts(self.parts, bank.views, ordered)
        except RuntimeError as exc:
            if str(exc) != "Incomplete expert read":
                raise
            raise OSError(f"Short expert read in {self.rows[0].path.name}") from exc
