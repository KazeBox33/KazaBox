"""Replay seven Qwen3 projections using the same real activations for all backends."""

import argparse
import json
import statistics
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from benchmarks.run import digest, fixed_input
from kazebox import snapshot
from kazebox.backends.metal import MetalOps
from kazebox.backends.mlx import MLXOps
from kazebox.models.qwen3 import Qwen3
from kazebox.models.weights import Weights

PROJECTIONS = ("q", "k", "v", "out", "gate", "up", "down")


def capture(weights, ids, layers):
    """Tap the inputs to selected blocks without changing their forward pass."""
    names = {
        id(getattr(weights.blocks[index], name)): name for index in layers for name in PROJECTIONS
    }
    inputs = {name: [] for name in PROJECTIONS}

    class Recorder(MLXOps):
        def linear(self, x, w):
            name = names.get(id(w))
            if name is not None:
                inputs[name].append((mx.contiguous(x), w))
            return super().linear(x, w)

    logits = Qwen3(weights, Recorder()).forward(ids)
    mx.eval(logits, [x for group in inputs.values() for x, _ in group])
    if any(len(group) != len(layers) for group in inputs.values()):
        raise AssertionError("Incomplete projection capture")
    return inputs


def measure(inputs, rounds):
    base, fast, mlx = MetalOps(mode="metal-base"), MetalOps(mode="metal-w4"), MLXOps()
    if not fast.use_w4:
        raise RuntimeError("This comparison requires the M5 prefill kernel")
    paths = (base, fast, mlx)
    layer_count = len(inputs["q"])
    bundle = [pair for layer in zip(*inputs.values(), strict=True) for pair in layer]
    timings = {}
    for name, cases in {**inputs, "combined": bundle}.items():
        # Warm up and verify outside the timer. Only the two native paths must
        # agree bit for bit; MLX may use a different accumulation order.
        for x, w in cases:
            a, b, c = [op.linear(x, w) for op in paths]
            if not mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item():
                raise AssertionError(f"W4 output differs for {name}")
            if not all(mx.all(mx.isfinite(y)).item() for y in (a, c)):
                raise AssertionError(f"Non-finite result for {name}")
        base.calls.clear()
        fast.calls.clear()
        samples = {op.name: [] for op in paths}
        for i in range(rounds):
            pivot = i % len(paths)
            for op in paths[pivot:] + paths[:pivot]:
                # A single synchronization across layers, including all seven
                # projections for 'combined'. This is not a sum of medians.
                start = perf_counter()
                mx.eval([op.linear(x, w) for x, w in cases])
                samples[op.name].append((perf_counter() - start) * 1000 / layer_count)
        expected = len(cases) * rounds
        if base.calls != {"gemm": expected} or fast.calls != {"gemm_g128": expected}:
            raise AssertionError(f"Wrong kernel for {name}: {base.calls}, {fast.calls}")
        timings[name] = {
            "samples_ms": samples,
            "median_ms": {key: statistics.median(times) for key, times in samples.items()},
        }
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or min(args.lengths) < 128 or max(args.lengths) > 4096:
        parser.error("Use positive rounds and 128..4096 input tokens")
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    directory = snapshot.resolve(args.model)
    snapshot.verify(directory)
    tokenizer, weights = snapshot.tokenizer(directory), Weights.load(directory)
    layers = (0, weights.shape.layers // 2, weights.shape.layers - 1)
    report = {
        "model": snapshot.REPO,
        "revision": snapshot.REVISION,
        "device": mx.device_info(),
        "mlx": version("mlx"),
        "layers": layers,
        "policy": "warm, rotating backends, milliseconds per sampled layer, shared BF16 inputs",
        "results": [],
    }
    for length in args.lengths:
        ids = fixed_input(tokenizer, length)
        timings = measure(capture(weights, ids, layers), args.rounds)
        report["results"].append(
            {"input_tokens": length, "input_sha256": digest(ids), "timings": timings}
        )
        print(f"{length} tokens, ms per layer (median over {args.rounds} runs)")
        for name, result in timings.items():
            print(f"{name:10}", *(f"{k}: {v:.4f}" for k, v in result["median_ms"].items()))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
