import json

import pytest


@pytest.fixture(scope="session")
def mini_dir(tmp_path_factory):
    """A real W4/G128 checkpoint with two blocks and two query heads per KV head."""
    import mlx.core as mx

    path = tmp_path_factory.mktemp("checkpoint")
    config = {
        "model_type": "qwen3",
        "tie_word_embeddings": True,
        "use_qk_norm": True,
        "attention_bias": False,
        "hidden_act": "silu",
        "torch_dtype": "bfloat16",
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "intermediate_size": 256,
        "head_dim": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 256,
        "max_position_embeddings": 256,
        "eos_token_id": 255,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "quantization": {"bits": 4, "group_size": 128},
    }
    (path / "config.json").write_text(json.dumps(config))
    mx.random.seed(18)
    weights = {}

    def add(name, rows, cols):
        matrix = (mx.random.normal((rows, cols)) * 0.05).astype(mx.bfloat16)
        packed = mx.quantize(matrix, group_size=128, bits=4)
        for suffix, tensor in zip(("weight", "scales", "biases"), packed, strict=True):
            weights[name + "." + suffix] = tensor

    add("model.embed_tokens", 256, 128)
    weights["model.norm.weight"] = mx.ones(128, dtype=mx.bfloat16)
    for i in range(2):
        prefix = f"model.layers.{i}."
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ):
            weights[prefix + norm + ".weight"] = mx.ones(128, dtype=mx.bfloat16)
        for proj, n, k in (("q", 256, 128), ("k", 128, 128), ("v", 128, 128), ("o", 128, 256)):
            add(prefix + "self_attn." + proj + "_proj", n, k)
        for proj, n, k in (("gate", 256, 128), ("up", 256, 128), ("down", 128, 256)):
            add(prefix + "mlp." + proj + "_proj", n, k)
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    return path


@pytest.fixture(scope="session")
def mini(mini_dir):
    from kazebox.backends.mlx import MLXOps
    from kazebox.models.qwen3 import Qwen3

    return Qwen3.load(mini_dir, MLXOps())
