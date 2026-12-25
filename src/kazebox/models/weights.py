"""Map the on-disk affine quantization layout to the Qwen3 text model."""

from dataclasses import dataclass, replace
from pathlib import Path

import mlx.core as mx

from .qwen3_config import BITS as BITS
from .qwen3_config import GROUP, Shape


@dataclass(frozen=True)
class W4:
    # Each uint32 stores eight input channels, low nibble first.
    packed: mx.array
    scales: mx.array
    biases: mx.array

    def rows(self, start, stop):
        return W4(self.packed[start:stop], self.scales[start:stop], self.biases[start:stop])


def merge_rows(*weights):
    """Concatenate output channels without dequantizing or changing W4 groups."""
    merged = W4(
        mx.concat([w.packed for w in weights]),
        mx.concat([w.scales for w in weights]),
        mx.concat([w.biases for w in weights]),
    )
    # Materialize one group at a time so the old tensors can be released at load.
    mx.eval(merged.packed, merged.scales, merged.biases)
    return merged


@dataclass(frozen=True)
class Block:
    pre: mx.array
    q: W4
    k: W4
    v: W4
    q_norm: mx.array
    k_norm: mx.array
    out: W4
    post: mx.array
    gate: W4
    up: W4
    down: W4
    qkv: W4 | None = None
    gate_up: W4 | None = None

    def fused(self):
        qkv = merge_rows(self.q, self.k, self.v)
        gate_up = merge_rows(self.gate, self.up)
        q = self.q.packed.shape[0]
        k = q + self.k.packed.shape[0]
        gate = self.gate.packed.shape[0]
        # Keep the original projections as views, not a second set of weights.
        return replace(
            self,
            qkv=qkv,
            q=qkv.rows(0, q),
            k=qkv.rows(q, k),
            v=qkv.rows(k, None),
            gate_up=gate_up,
            gate=gate_up.rows(0, gate),
            up=gate_up.rows(gate, None),
        )


@dataclass(frozen=True)
class Weights:
    shape: Shape
    embedding: W4
    blocks: tuple[Block, ...]
    norm: mx.array

    @classmethod
    def load(cls, directory: Path, *, fuse_projections=False) -> "Weights":
        s = Shape.read(directory / "config.json")
        raw = mx.load(str(directory / "model.safetensors"))
        mx.eval(raw)

        def take(name, shape, dtype=mx.bfloat16):
            value = raw.pop("model." + name, None)
            if value is None or value.shape != shape or value.dtype != dtype:
                raise ValueError(f"Missing or incompatible tensor {name}: expected {shape} {dtype}")
            return value

        def matrix(name, rows, columns):
            groups = (rows, columns // GROUP)
            return W4(
                take(name + ".weight", (rows, columns // 8), mx.uint32),
                take(name + ".scales", groups),
                take(name + ".biases", groups),
            )

        embedding = matrix("embed_tokens", s.vocab, s.width)
        blocks = []
        for i in range(s.layers):
            root = f"layers.{i}."
            attn = root + "self_attn."
            mlp = root + "mlp."
            blocks.append(
                Block(
                    pre=take(root + "input_layernorm.weight", (s.width,)),
                    q=matrix(attn + "q_proj", s.heads * s.dim, s.width),
                    k=matrix(attn + "k_proj", s.kv_heads * s.dim, s.width),
                    v=matrix(attn + "v_proj", s.kv_heads * s.dim, s.width),
                    q_norm=take(attn + "q_norm.weight", (s.dim,)),
                    k_norm=take(attn + "k_norm.weight", (s.dim,)),
                    out=matrix(attn + "o_proj", s.width, s.heads * s.dim),
                    post=take(root + "post_attention_layernorm.weight", (s.width,)),
                    gate=matrix(mlp + "gate_proj", s.inner, s.width),
                    up=matrix(mlp + "up_proj", s.inner, s.width),
                    down=matrix(mlp + "down_proj", s.width, s.inner),
                )
            )
            if fuse_projections:
                blocks[-1] = blocks[-1].fused()
        norm = take("norm.weight", (s.width,))
        if raw:
            raise ValueError(f"Unmapped checkpoint tensors: {list(raw)[:4]}")
        return cls(s, embedding, tuple(blocks), norm)
