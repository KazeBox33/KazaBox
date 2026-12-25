"""Compare whole routed MLPs and dense G64 reductions on reproducible BF16 inputs."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx

from kazebox.models.qwen4 import projections
from kazebox.models.qwen4.blocks import MoE
from kazebox.models.qwen4.weights import Matrix


def matrix(shape, bits):
    w = mx.random.normal(shape) * shape[-1] ** -0.5
    result = Matrix(*mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=bits), bits)
    mx.eval(result.packed, result.scales, result.biases)
    return result


def timed(fns, rounds, iters):
    durations = {name: [] for name in fns}
    for i in range(iters):
        expected = None
        for name, fn in fns.items():
            result = fn(i)
            mx.eval(result)
            if expected is None:
                expected = result
            elif not mx.array_equal(result, expected).item():
                raise AssertionError(
                    f"{name}: {(expected != result).sum().item()} different values"
                )
    for r in range(rounds):
        for name in list(fns) if r % 2 == 0 else list(fns)[::-1]:
            start = perf_counter()
            mx.eval([fns[name](i) for i in range(iters)])
            durations[name].append((perf_counter() - start) * 1e6 / iters)
    return dict(us={k: median(v) for k, v in durations.items()}, trials=durations)


def routed(bits, rows, rounds, iters):
    e = 256
    down = 3 if bits == 2 else bits
    mats = (
        matrix((e, 512, 2048), bits),
        matrix((e, 512, 2048), bits),
        matrix((e, 2048, 512), down),
    )
    # Reusing the exact same eight experts for every dispatch biases the cache.
    activations = mx.random.normal((iters, rows, 2048)).astype(mx.bfloat16)
    indices = mx.argsort(
        mx.random.normal((iters, rows, e)) + 0.8 * mx.random.normal((1, 1, e)), axis=-1
    )[..., :8]
    x = mx.split(activations, iters, axis=0)
    ids = mx.split(mx.contiguous(indices), iters, axis=0)
    mx.eval(x, ids)
    m = SimpleNamespace(k=8, experts=e, tier=None)
    fns = {
        "mlx": lambda i: MoE.routed(m, x[i], ids[i], mats),
        "fused": lambda i: projections.experts(x[i], ids[i], mats, width=2 if rows >= 128 else 1),
    }
    return timed(fns, rounds, iters)


def dense(bits, k, n, rows, rounds, iters):
    w = matrix((n, k), bits)
    x = mx.random.normal((1, rows, k)).astype(mx.bfloat16)

    def baseline(_):
        return w.rows(x).reshape(-1, n)

    return timed(
        {"mlx": baseline, "tiled": lambda _: projections.dense(w, x).reshape(-1, n)}, rounds, iters
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not projections.ROUTED or args.rounds < 2:
        p.error("Requires M5 and at least two rounds")
    mx.random.seed(86)
    projections.ROUTED = projections.DENSE = False
    mx.set_cache_limit(256 << 20)
    rows = {}

    def keep(name, values):
        rows[name] = values
        print(name, values["us"], flush=True)

    for b in (4, 2, 3):
        for t in (1, 2, 4, 128):
            keep(f"experts-{b}-{t}", routed(b, t, args.rounds, 24 if t < 128 else 2))
    for b, k, n in [
        (4, 2048, 8192),
        (4, 4096, 2048),
        (6, 2048, 8192),
        (8, 8192, 256),
        (8, 256, 8192),
        (4, 256, 8192),
        (8, 2048, 256),
    ]:
        keep(f"dense-{b}-{k}-{n}", dense(b, k, n, 128, args.rounds, 3))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(mlx=mx.__version__, device=mx.device_info()["device_name"], results=rows), indent=2
        )
    )


if __name__ == "__main__":
    main()
