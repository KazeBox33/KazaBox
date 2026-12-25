"""Validate the shared TinyLLM Qwen3 affine W4/G128 configuration."""

import json
from dataclasses import dataclass
from pathlib import Path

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
