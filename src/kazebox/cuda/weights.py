"""Read MLX affine W4 directly, with no second copy of the checkpoint."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from kazebox.models.qwen4.ngram import HeadLayout, row_ids
from kazebox.snapshot import is_w4

from .ops import ops


def unpack(w, s, b, group):
    """Reference path: each 32-bit word stores eight nibbles, low one first."""
    shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32)
    q = ((w.view(torch.int32).unsqueeze(-1) >> shifts) & 15).flatten(-2)
    q = q.unflatten(-1, (-1, group)).float()
    return (q * s.float().unsqueeze(-1) + b.float().unsqueeze(-1)).flatten(-2).to(s.dtype)


@dataclass
class Matrix:
    w: torch.Tensor
    s: torch.Tensor
    b: torch.Tensor
    group: int = 64
    dense: torch.Tensor | None = None

    def cache(self):
        self.dense = ops().expand_w4(self.w, self.s, self.b)

    def __call__(self, x):
        if self.group == 128:
            # Keep the original TinyLLM decode/prefill split for Qwen3.
            mode = "matvec4" if len(x) <= 8 else "mma"
            return ops().linear(x.contiguous(), self.w, self.s, self.b, self.group, mode)
        if len(x) > 16 and self.dense is not None:
            return torch.nn.functional.linear(x, self.dense)
        if len(x) >= 32 and len(self.w) <= 16384:
            weight = ops().expand_w4(self.w, self.s, self.b)
            return torch.nn.functional.linear(x, weight)
        mode = "matvec4" if len(x) <= 8 else "mma"
        if len(x) <= 16:
            # A narrow output doesn't launch enough warps to cover a long K.
            if len(self.w) >= 1024:
                mode = "shared_word"
            elif x.shape[1] >= 2048:
                mode = "wide"
            elif x.shape[1] <= 512:
                mode = "matvec2"
        return ops().linear(x.contiguous(), self.w, self.s, self.b, 64, mode)

    def embed(self, ids):
        return ops().embed(ids, self.w, self.s, self.b, self.group)

    def tile_experts(self):
        """Store [expert, output tile, input tile, output row, words] once at load."""
        experts, outputs, groups = self.s.shape

        def pack(t):
            grid = t.view(experts, outputs // 64, 64, groups, -1)
            return grid.transpose(2, 3).contiguous()

        return Matrix(pack(self.w), pack(self.s).squeeze(-1), pack(self.b).squeeze(-1))

    def experts(self, x, ids, tiles=None):
        if tiles is not None:
            return ops().grouped(x, tiles, self.w, self.s, self.b, ids.numel() // len(x))
        return ops().expert(x, ids, self.w, self.s, self.b, 64)

    @staticmethod
    def join(*matrices):
        """Stack output rows, e.g. [gate; up]. Do this once, never per token."""
        parts = [torch.cat([getattr(m, key) for m in matrices], -2) for key in "wsb"]
        return Matrix(*parts, group=matrices[0].group)


def _shard(path, expected=None):
    # Torch 2.1 has no uint32. Reinterpret both formats without numerical casts.
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        size = path.stat().st_size - 8 - length
        if not 0 < length <= 100_000_000 or size <= 0:
            raise ValueError(f"Bad safetensors header: {path.name}")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    if expected is not None and header.keys() != expected:
        raise ValueError(f"Checkpoint index disagrees with {path.name}")
    # One mapping per shard, not one file descriptor per tensor.
    mapping = np.memmap(path, mode="c", dtype=np.uint8)
    arrays = {}
    for key, spec in header.items():
        if key.startswith(("model.vision_tower.", "model.visual.", "mtp.")):
            continue
        dtype = {"U32": "<i4", "BF16": "<i2", "I64": "<i8"}.get(spec["dtype"])
        shape = tuple(spec["shape"])
        lo, hi = spec["data_offsets"]
        if (
            not dtype
            or not shape
            or not all(type(d) is int and d > 0 for d in shape)
            or not 0 <= lo < hi <= size
            or hi - lo != math.prod(shape) * np.dtype(dtype).itemsize
        ):
            raise ValueError(f"Invalid tensor span: {key}")
        arrays[key] = np.ndarray(shape, dtype=dtype, buffer=mapping, offset=8 + length + lo)
    return arrays


class Reader:
    streamed = False
    join = staticmethod(Matrix.join)

    def __init__(self, arrays, prefix="", group=64):
        self.arrays, self.prefix, self.group = arrays, prefix, group

    @classmethod
    def qwen3(cls, path: Path):
        return cls(_shard(path / "model.safetensors"), group=128)

    @classmethod
    def open(cls, path: Path, shape):
        config = json.loads((path / "config.json").read_text())
        shape.validate(config)
        text = config["text_config"]
        if (
            not is_w4(path)
            or text.get("seed", 1234) != 1234
            or text.get("ngram_vocab_size_base") != 10_000_000
        ):
            raise ValueError("CUDA requires the Qwen4 affine W4/G64 checkpoint")
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        shards = [f"model-{i:05d}-of-00007.safetensors" for i in range(1, 8)]
        if set(index.values()) != set(shards):
            raise ValueError("Expected seven Qwen4 W4 shards")
        arrays = {}
        for name in shards:
            arrays.update(_shard(path / name, {k for k, v in index.items() if v == name}))
        return cls(arrays)

    def child(self, name):
        return type(self)(self.arrays, self.prefix + name + ".", self.group)

    def phrases(self, boundary, warm):
        return PhraseTable(self.child("ple_embedding"), boundary, warm)

    @property
    def resident_bytes(self):
        return sum(
            a.nbytes
            for key, a in self.arrays.items()
            if ".ngram_embedding." not in key and not (self.streamed and ".mlp.experts." in key)
        )

    def take(self, name, *shape, packed=False):
        key = self.prefix + name
        a = self.arrays.pop(key, None)
        if a is None or a.shape != shape or a.dtype != (np.int32 if packed else np.int16):
            raise ValueError(f"Missing or incompatible tensor: {key}, expected {shape}")
        return a

    def tensor(self, name, *shape):
        return torch.from_numpy(self.take(name, *shape)).view(torch.bfloat16).cuda()

    def matrix(self, name, rows, cols, *, experts=False):
        base = (256, rows) if experts else (rows,)
        w = self.take(name + ".weight", *base, cols // 8, packed=True)
        return Matrix(
            torch.from_numpy(w).cuda(),
            self.tensor(name + ".scales", *base, cols // self.group),
            self.tensor(name + ".biases", *base, cols // self.group),
            group=self.group,
        )


class PhraseTable(HeadLayout):
    """16 W4 rows per token. Keep the 10.73 GiB table in the OS page cache."""

    def __init__(self, reader, boundary, warm=True):
        self.boundary = boundary
        self.heads = []
        for i, count in enumerate(self.sizes.ravel()):
            head = reader.child(f"ngram_embedding.{i}")
            parts = (
                head.take("weight", int(count), 16, packed=True),
                head.take("scales", int(count), 2).view(np.int32),
                head.take("biases", int(count), 2).view(np.int32),
            )
            if warm:
                # Read one word per page on startup rather than faulting on the first chat.
                for part in parts:
                    part.ravel()[::1024].sum(dtype=np.int64)
            self.heads.append(parts)

    def lookup(self, history):
        ids = row_ids(history, self.boundary, self.multipliers, self.sizes, 0).reshape(-1, 16)
        rows = torch.empty((len(ids), 16, 18), dtype=torch.int32, pin_memory=True)
        view = rows.numpy()
        for i, (weight, scale, bias) in enumerate(self.heads):
            indices = ids[:, i]
            view[:, i, :16] = weight[indices]
            view[:, i, 16:17] = scale[indices]
            view[:, i, 17:] = bias[indices]
        return rows
