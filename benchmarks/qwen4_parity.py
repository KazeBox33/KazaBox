"""Compare all 40 residual streams and complete logits in isolated reference and KazeBox workers."""

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from benchmarks.common import fixed_input
from benchmarks.qwen4 import QUESTIONS, isolated, load


def digest(value):
    import mlx.core as mx
    import numpy as np

    if value.dtype != mx.bfloat16 or not mx.all(mx.isfinite(value)).item():
        raise AssertionError("Expected a finite BF16 tensor")
    bits = np.asarray(mx.contiguous(value).view(mx.uint16))
    return [list(bits.shape), hashlib.sha256(bits.tobytes()).hexdigest()]


@contextmanager
def bounded_reference(path, model):
    """Use full MLX-VLM matrices, then replace each evaluated weight with a lazy reload.

    This slow oracle is for numerical verification only. It does not use the KazeBox
    loader, expert selection, slot map, packed row reader or PLE hash implementation.
    """
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.language import _QWEN4_BATCH_INVARIANT_FORWARD as decode

    files = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    layers = model.model.layers
    heads = layers[1].ple.ple_embedding.ngram_embedding.shards
    if len(heads) != 16 or len(layers) != 40:
        raise ValueError("Unexpected MLX-VLM W4 structure")
    names = {
        id(head): f"model.layers.1.ple.ple_embedding.ngram_embedding.{i}"
        for i, head in enumerate(heads)
    }
    for i, layer in enumerate(layers):
        names[id(layer.mlp)] = f"model.layers.{i}.mlp.switch_mlp"
    pending = {}

    def reset(projection, prefix):
        for field in ("weight", "scales", "biases"):
            key = prefix + "." + field
            shard = files[key]
            if key not in pending.get(shard, {}):
                pending[shard] = mx.load(str(path / shard))
            setattr(projection, field, pending[shard].pop(key))

    def releasing(original, *, head):
        def call(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            if (prefix := names.get(id(self))) is not None:
                mx.eval(result)
                if head:
                    reset(self, prefix)
                else:
                    for part in ("gate_proj", "up_proj", "down_proj"):
                        reset(getattr(self.switch_mlp, part), prefix + "." + part)
            return result

        return call

    embedding = type(heads[0])
    block = type(layers[0].mlp)
    with (
        patch.object(embedding, "__call__", releasing(embedding.__call__, head=True)),
        patch.object(block, "__call__", releasing(block.__call__, head=False)),
        # MLX-VLM's one-token path bypasses the MoE module's __call__ entirely.
        patch.object(decode, "_feed_forward", releasing(decode._feed_forward, head=False)),
    ):
        yield


@contextmanager
def reference_policy(stable):
    """Only the control process adapts MLX-VLM's quantized reduction policy for the stable run."""
    if not stable:
        yield
        return

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.quantized_verifier import singleton_quantized_linear
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear

    linear = nn.QuantizedLinear.__call__
    dense = nn.Linear.__call__
    expert = QuantizedSwitchLinear.__call__

    def singleton(self, x):
        if x.ndim == 3 and (x.shape[1] > 1 or self.weight.shape[0] in (1, 4)):
            result = singleton_quantized_linear(self, x)
            if result is None:
                raise ValueError("Unsupported verifier projection")
            return result
        return linear(self, x)

    def ungrouped(self, x, indices, **kwargs):
        return expert(self, x, indices, sorted_indices=False)

    def bf16_router(self, x):
        if self.weight.shape == (256, 2048) and x.ndim == 3 and x.shape[1] > 1:
            return mx.concatenate([dense(self, x[:, i : i + 1]) for i in range(x.shape[1])], axis=1)
        return dense(self, x)

    with (
        patch.object(nn.QuantizedLinear, "__call__", singleton),
        patch.object(nn.Linear, "__call__", bf16_router),
        patch.object(QuantizedSwitchLinear, "__call__", ungrouped),
    ):
        yield


def compare_case(model, ref, ids, decode):
    import mlx.core as mx

    trace = []
    if ref:
        cache = model.make_cache()
        layer = type(model.model.layers[0])
        original = layer.__call__

        def collect(self, *args, **kwargs):
            y = original(self, *args, **kwargs)
            trace.append(y)
            return y

        def step(row, skip=False):
            output = model(
                mx.array([row], mx.int32), cache=cache, skip_logits=skip, logits_to_keep=1
            )
            if skip:
                mx.eval([c.state for c in cache])
                return None
            return output.logits[0, -1]

    else:
        cache = model.create_kv_cache()

        def step(row, skip=False, *, capture=False):
            y = model.forward(row, state=cache, trace=trace if capture else None, cache_only=skip)
            if skip:
                cache.evaluate()
            return y

    # Check the last chunk after entering sparse attention, without retaining
    # outputs for the entire context at once.
    last = (len(ids) - 1) // 128 * 128
    for start in range(0, last, 128):
        step(ids[start : start + 128], True)
    if ref:
        with patch.object(layer, "__call__", collect):
            scores = step(ids[last:])
    else:
        scores = step(ids[last:], capture=True)
    mx.eval(trace, scores)
    if len(trace) != 40:
        raise AssertionError(f"Expected all 40 layers, got {len(trace)}")
    result = dict(layers=[digest(x) for x in trace], logits=[digest(scores)])
    trace.clear()
    for _ in range(decode):
        scores = step([mx.argmax(scores).item()])
        result["logits"].append(digest(scores))
    return result


def worker(path, backend, spec):
    ref = backend == "reference"
    stable = spec["stable"]
    oracle = nullcontext()
    if ref and spec.get("w4"):
        import mlx.core as mx
        from mlx_vlm.utils import load_model

        mx.set_memory_limit(min(mx.get_memory_limit(), 12 << 30))
        mx.set_cache_limit(256 << 20)
        net = load_model(path, lazy=True).language_model
        oracle = bounded_reference(path, net)
    else:
        net, _ = load(path, backend)
    if ref:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        for messages, expected in spec["templates"]:
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            if tok.encode(rendered, add_special_tokens=False) != expected:
                raise AssertionError("Chat template mismatch")
    with oracle, reference_policy(ref and stable):
        results = {
            label: compare_case(
                net,
                ref,
                ids,
                spec.get("steps", 8) if not stable and label in ("chat", "sparse") else 0,
            )
            for label, ids in spec["cases"].items()
        }
        if ref and spec.get("w4"):
            print(
                f"Bounded W4 reference MLX peak: {mx.get_peak_memory() / 2**30:.2f} GiB",
                file=sys.stderr,
                flush=True,
            )
        return results


def verify(reference, current):
    if reference.keys() != current.keys():
        raise AssertionError("Different parity cases")
    for name, expected in reference.items():
        for field in ("layers", "logits"):
            for i, (a, b) in enumerate(zip(expected[field], current[name][field], strict=True)):
                if a != b:
                    raise AssertionError(f"{name}: {field}[{i}] differs: {a} vs {b}")
        print(
            f"{name}: 40/40 BF16 activations, {len(expected['logits'])} full logits matched",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", type=Path)
    parser.add_argument("--model", type=Path, default="Qwen4-35B-A3B")
    parser.add_argument(
        "--long", action="store_true", help="Also check sparse attention at 4064 tokens"
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.model, args.worker, json.load(sys.stdin))))
        return
    if not args.reference_python:
        parser.error("An isolated MLX-VLM environment is required")
    from kazebox import snapshot
    from kazebox.prompts import chat_prompt

    path = snapshot.resolve(args.model)
    w4 = snapshot.is_w4(path)
    snapshot.verify(path)
    tok = snapshot.tokenizer(path)
    chats = [
        [{"role": "user", "content": QUESTIONS[0][0]}],
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "One?"},
            {"role": "assistant", "content": " 1 "},
            {"role": "user", "content": "Next?"},
        ],
    ]
    templates = [
        (
            messages,
            tok.encode(
                chat_prompt(messages, model_id=snapshot.QWEN4), add_special_tokens=False
            ).ids,
        )
        for messages in chats
    ]
    ids = templates[0][1]
    cases = {f"prefix-{n}": ids[:n] for n in (2, 7, 22)}
    cases.update(chat=ids, code=fixed_input(tok, 128))
    if args.long:
        cases["sparse"] = fixed_input(tok, 4064)
    for stable in (False, True):
        backend = "mlx-hybrid" if stable else "mlx-native"
        print(f"{backend}: reference singleton projections={stable}", flush=True)
        spec = dict(stable=stable, cases=cases, templates=templates, w4=w4, steps=2 if w4 else 8)
        ref = isolated("benchmarks.qwen4_parity", args.reference_python, path, "reference", spec)
        current = isolated("benchmarks.qwen4_parity", sys.executable, path, backend, spec)
        verify(ref, current)


if __name__ == "__main__":
    main()
