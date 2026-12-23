"""Map the on-disk affine quantization layout to the Qwen3 text model."""

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

GROUP = 128
BITS = 4


@dataclass(frozen=True)
class Shape:
    layers: int
    width: int
    inner: int
    heads: int
    kv_heads: int
    dim: int
    vocab: int
    limit: int
    eos: int
    eps: float
    theta: float

    @classmethod
    def read(cls, path: Path) -> "Shape":
        cfg = json.loads(path.read_text())
        expected = {
            "model_type": "qwen3",
            "tie_word_embeddings": True,
            "use_qk_norm": True,
            "attention_bias": False,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "rope_scaling": None,
            "sliding_window": None,
        }
        for field, value in expected.items():
            if cfg.get(field) != value:
                raise ValueError(f"Unsupported Qwen3 configuration: {field}")
        q = cfg.get("quantization", {})
        if (q.get("bits"), q.get("group_size"), q.get("mode", "affine")) != (BITS, GROUP, "affine"):
            raise ValueError("Expected affine W4/G128")
        shape = cls(
            cfg["num_hidden_layers"],
            cfg["hidden_size"],
            cfg["intermediate_size"],
            cfg["num_attention_heads"],
            cfg["num_key_value_heads"],
            cfg["head_dim"],
            cfg["vocab_size"],
            cfg["max_position_embeddings"],
            cfg["eos_token_id"],
            cfg["rms_norm_eps"],
            cfg["rope_theta"],
        )
        dims = (
            shape.layers,
            shape.width,
            shape.inner,
            shape.heads,
            shape.kv_heads,
            shape.dim,
            shape.vocab,
            shape.limit,
        )
        if any(type(n) is not int or n <= 0 for n in dims):
            raise ValueError("Model dimensions must be positive integers")
        if not 0 <= shape.eos < shape.vocab or not (shape.eps > 0 and shape.theta > 0):
            raise ValueError("Invalid EOS, normalization epsilon or RoPE base")
        if shape.dim != 128 or shape.heads % shape.kv_heads:
            raise ValueError("Expected 128 channels per head and an integral GQA ratio")
        if shape.width % GROUP or shape.inner % GROUP:
            raise ValueError("Projection inputs must be aligned to W4 groups")
        return shape


@dataclass(frozen=True)
class W4:
    # Each uint32 stores eight input channels, low nibble first.
    packed: mx.array
    scales: mx.array
    biases: mx.array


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


@dataclass(frozen=True)
class Weights:
    shape: Shape
    embedding: W4
    blocks: tuple[Block, ...]
    norm: mx.array

    @classmethod
    def load(cls, directory: Path) -> "Weights":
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
        norm = take("norm.weight", (s.width,))
        if raw:
            raise ValueError(f"Unmapped checkpoint tensors: {list(raw)[:4]}")
        return cls(s, embedding, tuple(blocks), norm)
