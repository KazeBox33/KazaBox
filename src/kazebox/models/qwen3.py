"""Single-sequence Qwen3. The model computes only the next-token distribution."""

from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx

from kazebox.backends.mlx import MLXOps
from kazebox.models.weights import Weights


class Qwen3:
    def __init__(self, weights: Weights, ops=None):
        self.weights = weights
        self.shape = weights.shape
        self.ops = MLXOps() if ops is None else ops

    @classmethod
    def load(cls, directory: Path, ops=None):
        return cls(Weights.load(directory), ops)

    def forward(self, tokens: Sequence[int], *, trace: list[mx.array] | None = None) -> mx.array:
        s, op = self.shape, self.ops
        length = len(tokens)
        if not 1 <= length <= s.limit:
            raise ValueError("Input must be non-empty and fit the model context")
        if any(type(t) is not int or not 0 <= t < s.vocab for t in tokens):
            raise ValueError("Token outside vocabulary")

        x = op.embed(mx.array(tokens, dtype=mx.int32), self.weights.embedding)
        if trace is not None:
            trace.append(x)
        for block in self.weights.blocks:
            a = op.rms(x, block.pre, s.eps)
            q = op.linear(a, block.q).reshape(length, s.heads, s.dim)
            k = op.linear(a, block.k).reshape(length, s.kv_heads, s.dim)
            v = op.linear(a, block.v).reshape(length, s.kv_heads, s.dim)
            q = op.rope(op.rms(q, block.q_norm, s.eps), 0, s.theta)
            k = op.rope(op.rms(k, block.k_norm, s.eps), 0, s.theta)
            attended = op.attention(q, k, v)
            x = x + op.linear(attended.reshape(length, -1), block.out)

            a = op.rms(x, block.post, s.eps)
            hidden = op.activate(op.linear(a, block.gate), op.linear(a, block.up))
            x = x + op.linear(hidden, block.down)
            if trace is not None:
                trace.append(x)

        last = op.rms(x[-1:], self.weights.norm, s.eps)
        return op.linear(last, self.weights.embedding)[0]
