"""Look up n-grams from a Q3 row store or the W4 checkpoint's separate head tables."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .blocks import stream_norm
from .ngram import HeadLayout, row_ids
from .verify import verifying


def open_table(directory: Path):
    spec = json.loads((directory / "ple-store.json").read_text())
    expected = {
        "version": 2,
        "layout": "interleaved_q4",
        "data_file": "ple-q3.rows",
        "row_width": 128,
        "row_count": 160003584,
        "row_stride": 64,
        "quantization": {"bits": 3, "group_size": 32, "mode": "affine"},
    }
    for name, value in expected.items():
        if spec.get(name) != value:
            raise ValueError(f"Unsupported PLE {name}, expected {value}")
    path = directory / spec["data_file"]
    if path.stat().st_size != spec["row_count"] * spec["row_stride"]:
        raise ValueError("Invalid PLE row file size")
    return np.memmap(path, mode="r", dtype="<u4", shape=(spec["row_count"], 16))


def read_rows(table, indices):
    ids = indices.ravel()
    if ids.size > 16:
        ids, restore = np.unique(ids, return_inverse=True)
    # A row has 48 bytes of packed codes and 8 BF16 parameters. The layout
    # name is historical; the manifest specifies 3 bits, not 4.
    words = mx.array(table[ids])
    params = words[:, 12:].view(mx.bfloat16)
    data = mx.dequantize(
        mx.contiguous(words[:, :12]),
        mx.contiguous(params[:, :4]),
        mx.contiguous(params[:, 4:]),
        bits=3,
        group_size=32,
    )
    if indices.size > 16:
        data = data[mx.array(restore, mx.int32)]
    return data.reshape(*indices.shape[:2], 2048)


class HeadTables(HeadLayout):
    """The community W4 snapshot splits the table by n-gram and head, not by row."""

    def __init__(self, reader):
        self.heads = []
        for i, count in enumerate(self.sizes.ravel()):
            parts = reader.projection(f"ngram_embedding.{i}", int(count), 128)[:3]
            self.heads.append(
                [
                    np.memmap(
                        p.path,
                        mode="r",
                        dtype="<u4",
                        offset=p.offset,
                        shape=(int(count), p.stride // 4),
                    )
                    for p in parts
                ]
            )

    def lookup(self, indices):
        keys = indices.reshape(-1, 16)
        packed, scales, biases = (
            mx.array(np.stack([head[j][keys[:, i]] for i, head in enumerate(self.heads)], axis=1))
            for j in range(3)
        )
        data = mx.dequantize(
            packed, scales.view(mx.bfloat16), biases.view(mx.bfloat16), bits=4, group_size=64
        )
        return data.reshape(*indices.shape[:2], 2048)


class PLE:
    def __init__(self, reader, table, boundary):
        self.table = table
        self.boundary = boundary
        ngrams = reader.child("ple_embedding")
        if reader.community:
            self.table = HeadTables(ngrams)
            self.multipliers, self.sizes, self.offsets = self.table.multipliers, self.table.sizes, 0
        else:
            self.multipliers = np.asarray(ngrams.take("layer_multipliers", (3,), mx.int64))
            self.sizes = np.asarray(
                ngrams.take("ngram_heads_vocab_sizes", (16,), mx.int64)
            ).reshape(2, 8)
            self.offsets = np.asarray(ngrams.take("ngram_heads_offsets", (16,), mx.int64)).reshape(
                2, 8
            )
            if (
                (self.sizes <= 0).any()
                or (self.offsets < 0).any()
                or (self.offsets > len(table) - self.sizes).any()
            ):
                raise ValueError("PLE head range outside the row store")
        self.key = reader.matrix("key_proj", 8192, 2048)
        self.value = reader.matrix("value_proj", 2048, 2048)
        self.norm_key = reader.take("norm_key.weight", (8192,))
        self.norm_query = reader.take("norm_query.weight", (8192,))
        self.norm_conv = reader.take("norm_conv.weight", (8192,))
        self.conv = reader.take("conv1d.weight", (8192, 4, 1))

    def __call__(self, residual, history, window):
        indices = row_ids(history, self.boundary, self.multipliers, self.sizes, self.offsets)
        embeddings = (
            self.table.lookup(indices)
            if isinstance(self.table, HeadTables)
            else read_rows(self.table, indices)
        )
        keys = stream_norm(self.key(embeddings), self.norm_key)
        queries = stream_norm(residual, self.norm_query)
        scores = (keys * queries).reshape(*residual.shape[:2], 4, 2048).sum(axis=-1) / 2048**0.5
        gates = mx.sigmoid(mx.sign(scores) * mx.sqrt(mx.maximum(mx.abs(scores), 1e-6)))
        values = (gates[..., None] * self.value(embeddings)[..., None, :]).reshape(residual.shape)
        if window is None:
            window = mx.zeros((residual.shape[0], 9, 8192), residual.dtype)
        inputs = mx.concatenate([window, stream_norm(values, self.norm_conv)], axis=1)
        if positions := verifying.get():
            positions.ple = inputs
        correction = nn.silu(mx.conv1d(inputs, self.conv, dilation=3, groups=8192))
        return residual + (values + correction), mx.contiguous(inputs[:, -9:])
