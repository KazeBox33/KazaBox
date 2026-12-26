"""The pinned Qwen4 text architecture, shared by Metal and CUDA."""

from dataclasses import dataclass


def recurrent_bytes(*, indexed):
    """State for one sequence, independent of context length, on both backends."""
    delta = 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2)  # FP32 matrix + BF16 convolution
    ple = 9 * 8192 * 2
    index_tail = 10 * 3 * 128 * 2 if indexed else 0
    return delta + ple + index_tail


@dataclass(frozen=True)
class Shape:
    # Deployment limit, not the checkpoint's advertised window.
    limit: int = 4096
    layers: int = 40
    width: int = 2048
    vocab: int = 248320
    eos: int = 248046
    boundary: int = 248044
    streams: int = 4
    heads: int = 16
    kv_heads: int = 2
    dim: int = 256
    experts: int = 256
    top_k: int = 8
    inner: int = 512

    @property
    def layer_types(self):
        return (["linear_attention"] * 3 + ["full_attention"]) * (self.layers // 4)

    def validate(self, config):
        text = config.get("text_config", {})
        if config.get("model_type") != "qwen4_moe" or config.get("eos_token_id") != [
            self.eos,
            self.boundary,
        ]:
            raise ValueError("Expected the Qwen4-35B-A3B text checkpoint")
        expected = {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "num_hidden_layers": self.layers,
            "layer_types": self.layer_types,
            "hidden_size": self.width,
            "vocab_size": self.vocab,
            "eos_token_id": self.boundary,
            "num_attention_heads": self.heads,
            "num_key_value_heads": self.kv_heads,
            "head_dim": self.dim,
            "attention_bias": False,
            "partial_rotary_factor": 0.25,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
            "num_experts": self.experts,
            "num_experts_per_tok": self.top_k,
            "moe_intermediate_size": self.inner,
            "shared_expert_intermediate_size": self.inner,
            "hc_count": self.streams,
            "hc_lowrank": 256,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-6,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_embed_dim": self.width,
            "ple_conv_kernel_size": 4,
        }
        for key, value in expected.items():
            if text.get(key) != value:
                raise ValueError(f"Unsupported Qwen4 text_config.{key}, expected {value}")
        rope = text.get("rope_parameters", {})
        if (rope.get("rope_type"), rope.get("rope_theta"), rope.get("partial_rotary_factor")) != (
            "default",
            10_000_000,
            0.25,
        ) or text.get("max_position_embeddings", 0) < self.limit:
            raise ValueError("Unsupported Qwen4 rotary embedding or context")
