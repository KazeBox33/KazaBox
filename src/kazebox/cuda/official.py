"""Official Qwen4 BF16 text weights. Only backbone tensors move to the GPU at load."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from kazebox.models.qwen4.ngram import row_ids
from kazebox.snapshot import BF16_SHA256, is_official

from .weights import Reader, _shard


@dataclass
class Dense:
    w: torch.Tensor

    def __call__(self, x):
        return F.linear(x, self.w)

    def embed(self, ids):
        return F.embedding(ids, self.w)


class OfficialReader(Reader):
    streamed = True

    @classmethod
    def open(cls, path, shape):
        config = json.loads((path / "config.json").read_text())
        generation = json.loads((path / "generation_config.json").read_text())
        config.setdefault("eos_token_id", generation["eos_token_id"])
        shape.validate(config)
        if (
            not is_official(path)
            or config["text_config"].get("ngram_vocab_size_base") != 10_000_000
        ):
            raise ValueError("Expected the official Qwen4-35B-A3B BF16 checkpoint")
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {name for name in BF16_SHA256 if name.endswith(".safetensors")}
        if set(index.values()) != shards:
            raise ValueError("Expected all 33 official Qwen4 shards")
        arrays = {}
        for name in sorted(shards):
            arrays.update(_shard(path / name, {k for k, v in index.items() if v == name}))
        return cls(arrays)

    @staticmethod
    def join(*matrices):
        return Dense(torch.cat([m.w for m in matrices], dim=0))

    def tensor(self, name, *shape):
        # The exported depthwise filters are [channels, 1, kernel], same linear order.
        expected = (shape[0], 1, 4) if name == "conv1d.weight" else shape
        data = self.take(name, *expected)
        t = torch.from_numpy(data).view(torch.bfloat16).view(shape).cuda()
        # Centered RMSNorm, except DeltaNet's gated norm. W4 already folds this offset.
        if name.endswith(".weight") and "norm" in name and name != "norm.weight":
            t = (1 + t.float()).bfloat16()
        return t

    def matrix(self, name, rows, cols):
        if name == "input_mix_weight_down" and rows == 260:
            down = self.tensor(name + ".weight", 256, cols)
            inject = self.tensor("block_inject_weight.weight", 4, cols)
            return Dense(torch.cat((down, inject)))
        return Dense(self.tensor(name + ".weight", rows, cols))

    def phrases(self, boundary, warm):
        return ShardedPhrases(self.child("ple_embedding"), boundary)


class RowReader:
    """Concurrent positional reads avoid mapping many unrelated pages on network storage."""

    workers = 16

    def __init__(self, parts):
        self.files = {}
        self.spans = []
        for part in parts:
            mapping = part.base
            if mapping.filename not in self.files:
                file = Path(mapping.filename).open("rb", buffering=0)
                self.files[mapping.filename] = file
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
            offset = mapping.offset + part.ctypes.data - mapping.ctypes.data
            self.spans.append((self.files[mapping.filename].fileno(), offset))
        self.pool = ThreadPoolExecutor(max_workers=self.workers)

    def read(self, part, row, dst):
        width = dst.strides[0]

        def gather(start):
            for i in range(start, len(row), self.workers):
                fd, base = self.spans[part[i]]
                if os.preadv(fd, [dst[i]], base + int(row[i]) * width) != width:
                    raise OSError("Incomplete Qwen4 phrase row")

        list(self.pool.map(gather, range(min(self.workers, len(row)))))

    def close(self):
        self.pool.shutdown()
        for file in self.files.values():
            file.close()


class ShardedPhrases:
    """Global phrase IDs address 128 equal-sized shards, not 16 files by head."""

    reader = None

    def __init__(self, reader, boundary):
        self.boundary = boundary

        def metadata(name, length):
            key = reader.prefix + name
            data = reader.arrays.pop(key, None)
            if data is None or data.dtype != np.int64 or data.shape != (length,):
                raise ValueError(f"Missing or incompatible tensor: {key}")
            return data.copy()

        self.multipliers = metadata("layer_multipliers", 3)
        self.sizes = metadata("ngram_heads_vocab_sizes", 16).reshape(2, 8)
        self.offsets = metadata("ngram_heads_offsets", 16).reshape(2, 8)
        self.rows_per_part = 1_250_028
        if (
            np.any(self.sizes <= 0)
            or np.any(self.sizes > self.rows_per_part * 128)
            or not np.array_equal(self.offsets.ravel(), np.cumsum(self.sizes) - self.sizes.ravel())
            or self.sizes.sum() > self.rows_per_part * 128
        ):
            raise ValueError("Invalid phrase table layout")
        self.parts = [
            reader.take(f"ngram_embedding.shard_{i}.weight", self.rows_per_part, 128)
            for i in range(128)
        ]
        if hasattr(os, "preadv"):
            self.reader = RowReader(self.parts)

    def close(self):
        if self.reader is not None:
            self.reader.close()

    def lookup(self, history):
        ids = row_ids(history, self.boundary, self.multipliers, self.sizes, self.offsets)
        part, row = np.divmod(ids.ravel(), self.rows_per_part)
        # 16 x 128 BF16 values per token. Never concatenate the 40.96 GB table.
        out = torch.empty((len(row), 128), dtype=torch.int16, pin_memory=torch.cuda.is_available())
        dst = out.numpy()
        if self.reader is not None:
            self.reader.read(part, row, dst)
        else:
            for i in np.unique(part):
                indices = np.flatnonzero(part == i)
                dst[indices] = self.parts[i][row[indices]]
        return out.view(torch.bfloat16).view(-1, 2048)
