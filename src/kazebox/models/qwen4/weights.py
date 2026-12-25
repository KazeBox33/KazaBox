"""Read both pinned text checkpoints without expanding their packed expert weights."""

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from kazebox.memory.rows import index_rows
from kazebox.snapshot import is_w4

from . import pair, projections
from .config import Shape
from .verify import verifying


@dataclass(frozen=True)
class Matrix:
    packed: mx.array
    scales: mx.array
    biases: mx.array
    bits: int
    stable: bool = True

    def __call__(self, x):
        if self.stable or x.shape[1] == 1 or verifying.get():
            return self.rows(x)
        return self.matmul(x)

    def matmul(self, x):
        return mx.quantized_matmul(
            x, self.packed, self.scales, self.biases, transpose=True, group_size=64, bits=self.bits
        )

    def embed(self, ids):
        return mx.dequantize(
            self.packed[ids], self.scales[ids], self.biases[ids], group_size=64, bits=self.bits
        )

    def rows(self, x):
        """Run B*T independent vector products, sharing one packed weight matrix."""
        if x.shape[1] > 1 and verifying.get():
            vectors = x.reshape(-1, 1, x.shape[-1])
            return self.rows(vectors).reshape(*x.shape[:-1], -1)
        # Keep the tiny residual and shared-expert gates on the very same
        # reduction for any chunk size in stable mode (even one token).
        tiny_gate = self.packed.shape[0] in (1, 4)
        if self.stable and projections.DENSE and x.shape[1] > 1 and projections.supports(self, x):
            return projections.dense(self, x)
        if x.shape[1] == 1 and not (self.stable and tiny_gate):
            if x.shape[0] == 1:
                return self.matmul(x)
            if (
                pair.SUPPORTED
                and (x.shape[0] == 2 or (verifying.get() and 3 <= x.shape[0] <= 8))
                and x.dtype == mx.bfloat16
                and self.bits in (4, 6, 8)
                and x.shape[-1] % 512 == 0
                and self.packed.dtype == mx.uint32
                and self.scales.dtype == self.biases.dtype == mx.bfloat16
                and self.scales.shape
                == self.biases.shape
                == (self.packed.shape[0], x.shape[-1] // 64)
                and self.packed.shape[0] % 8 == 0
                and self.packed.shape[1] * 32 == x.shape[-1] * self.bits
            ):
                if projections.DENSE:
                    return projections.dense(self, x)
                return pair.project(self, x)
            # Broadcast the weight batch, not the token dimension: M stays 1.
            return mx.quantized_matmul(
                x,
                self.packed[None],
                self.scales[None],
                self.biases[None],
                transpose=True,
                group_size=64,
                bits=self.bits,
            )
        indices = mx.zeros((*x.shape[:2], 1), mx.int32)
        return mx.gather_qmm(
            mx.contiguous(x)[..., None, None, :],
            self.packed[None],
            self.scales[None],
            self.biases[None],
            rhs_indices=indices,
            transpose=True,
            group_size=64,
            bits=self.bits,
        ).reshape(*x.shape[:2], -1)

    def experts(self, x, ids, *, sorted_ids=False):
        return mx.gather_qmm(
            x,
            self.packed,
            self.scales,
            self.biases,
            rhs_indices=ids,
            group_size=64,
            bits=self.bits,
            sorted_indices=sorted_ids and not self.stable,
        )


@dataclass(frozen=True)
class Router:
    weight: mx.array
    stable: bool = True

    def __call__(self, x):
        if x.shape[0] * x.shape[1] > 1 and (self.stable or x.shape[1] == 1 or verifying.get()):
            # Regular matmul can collapse the token batch into M, changing BF16 rounding.
            vectors = x.reshape(-1, 1, x.shape[-1])
            ids = mx.zeros((vectors.shape[0],), mx.int32)
            out = mx.gather_mm(vectors, self.weight.T[None], rhs_indices=ids)
            return out.reshape(*x.shape[:-1], -1)
        return x @ self.weight.T


def _community_layout(tensors):
    """mlx-community stores folded norm scales and fuses the four injection rows."""
    result = {}
    derived = []
    for key, value in tensors.items():
        if ".layers." in key and ".input_mix_weight_down." in key:
            if value.shape[0] != 260:
                raise ValueError(f"Expected 256 mixer rows plus four injection rows: {key}")
            inject = key.replace(".input_mix_weight_down.", ".block_inject_weight.")
            result["language_model." + inject] = value[256:]
            value = value[:256]
            derived.extend((value, result["language_model." + inject]))
        result["language_model." + key] = value
    # A service may accept the model on a different thread and MLX stream.
    mx.eval(derived)
    return result


class Reader:
    """Consume each text tensor exactly once, including all quantization side tensors."""

    def __init__(self, tensors, quantization, prefix="language_model.", *, stable=True):
        self.tensors = tensors
        self.quantization = quantization
        self.community = quantization == {"group_size": 64, "bits": 4, "mode": "affine"}
        self.prefix = prefix
        self.stable = stable

    @classmethod
    def open(cls, directory: Path, shape: Shape, *, stable=True, stream_experts=False):
        config = json.loads((directory / "config.json").read_text())
        shape.validate(config)
        index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        community = is_w4(directory)
        if community:
            text = config["text_config"]
            if text.get("seed", 1234) != 1234 or text.get("ngram_vocab_size_base") != 10000000:
                raise ValueError("Unsupported Qwen4 n-gram hash configuration")
        elif (
            not isinstance(config.get("quantization"), dict)
            or "language_model.lm_head" not in config["quantization"]
        ):
            raise ValueError("Expected the mixed 24GB or affine W4 Qwen4 checkpoint")
        if community and not stream_experts:
            raise ValueError("The 4-bit checkpoint requires an expert cache budget on this path")

        def is_text(k):
            if community:
                return k.startswith(("model.", "lm_head.")) and not k.startswith(
                    "model.vision_tower."
                )
            return k.startswith("language_model.")

        text = {k: v for k, v in index.items() if is_text(k)}
        shards = sorted(set(text.values()))
        count = 7 if community else 4
        if shards != [f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)]:
            raise ValueError(f"Expected {count} Qwen4 text shards")
        tensors = {}
        for name in shards:
            raw = mx.load(str(directory / name))
            selected = {k: v for k, v in raw.items() if is_text(k)}
            if selected.keys() != {k for k, v in text.items() if v == name}:
                raise ValueError(f"Checkpoint index disagrees with {name}")
            del raw
            if stream_experts:
                keys = [
                    key
                    for key in selected
                    if ".mlp.switch_mlp." in key or ".ngram_embedding." in key
                ]
                tensors.update(index_rows(directory / name, {k: selected.pop(k) for k in keys}))
            mx.eval(selected)
            tensors.update(selected)
        if community:
            tensors = _community_layout(tensors)
        return cls(tensors, config["quantization"], stable=stable)

    def child(self, name):
        return Reader(self.tensors, self.quantization, self.prefix + name + ".", stable=self.stable)

    def take(self, name, shape, dtype=mx.bfloat16):
        key = self.prefix + name
        value = self.tensors.pop(key, None)
        if value is None or value.shape != shape or value.dtype != dtype:
            raise ValueError(f"Missing or incompatible {key}, expected {shape} {dtype}")
        if self.community and name in (
            "hc_norm.weight",
            "q_norm.weight",
            "k_norm.weight",
            "q_layernorm.weight",
            "k_layernorm.weight",
            "norm_conv.weight",
            "norm_key.weight",
            "norm_query.weight",
        ):
            # Centered norms add one in FP32. Undo the checkpoint's folding in FP32 too.
            weight = value.astype(mx.float32) - 1
            mx.eval(weight)
            return weight
        return value

    def projection(self, name, rows, columns, *, experts=None):
        spec = (
            self.quantization if self.community else self.quantization.get(self.prefix + name, {})
        )
        bits = spec.get("bits")
        if (
            bits not in (2, 3, 4, 6, 8)
            or spec.get("mode") != "affine"
            or spec.get("group_size") != 64
        ):
            raise ValueError(f"Unsupported quantization for {self.prefix}{name}")
        base = (rows,) if experts is None else (experts, rows)
        scales = (*base, columns // 64)
        return (
            self.take(name + ".weight", (*base, columns * bits // 32), mx.uint32),
            self.take(name + ".scales", scales),
            self.take(name + ".biases", scales),
            bits,
            self.stable,
        )

    def matrix(self, name, rows, columns, *, experts=None):
        if name == "gate" and self.community:
            return Router(self.take("gate.weight", (rows, columns)), self.stable)
        return Matrix(*self.projection(name, rows, columns, experts=experts))

    def finish(self):
        if self.tensors:
            raise ValueError(f"Unmapped Qwen4 tensors: {list(self.tensors)[:4]}")
