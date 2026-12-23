"""Run the P1 latency/throughput comparison in isolated processes on one GPU."""

import argparse
import hashlib
import json
import platform
import resource
import statistics
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from kazebox import snapshot
from kazebox.backends.mlx import MLXOps
from kazebox.engine import Generation, generate
from kazebox.models.qwen3 import Qwen3

BACKENDS = ("metal", "mlx", "mlx-lm")
PREFILL_CONTROLS = ("metal-base", "metal-w4")


def fixed_input(tokenizer, length: int) -> list[int]:
    """Synthetic code context with a fixed suffix, not a quality benchmark."""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    suffix = encode(
        "\n# Write a Python function to run all the checks above.\ndef run_checks(x):\n"
    )
    if length <= len(suffix):
        raise ValueError(f"Use at least {len(suffix) + 1} input tokens")
    ids = []
    i = 0
    while len(ids) < length - len(suffix):
        ids.extend(encode(f"def check_{i}(x):\n    return (x + {i}) % {i + 2} != 0\n\n"))
        i += 1
    return ids[: length - len(suffix)] + suffix


def native_generate(model, ids, count):
    # Use the official generation loop, including its scheduling and log probabilities.
    from mlx_lm.generate import generate_step

    start = perf_counter()
    tokens, times = [], []
    for token, _ in generate_step(mx.array(ids), model, max_tokens=count):
        times.append(perf_counter())
        tokens.append(token)
    return Generation.from_times(tokens, "length", start, times)


def tinyllm_generate(model, ids, count):
    """Week 3 simple_generate_with_kv_cache, without printing or EOS stopping."""
    tokens, times = [], []
    start = perf_counter()
    y = mx.array(ids, dtype=mx.int32)
    cache = model.create_kv_cache()
    offset = 0
    try:
        for _ in range(count):
            scores = model(y[None], offset, cache, logits_to_keep=1)[:, -1, :]
            offset += y.size
            logprobs = scores - mx.logsumexp(scores, keepdims=True)
            y = mx.argmax(logprobs, axis=-1).astype(mx.int32)
            tokens.append(y.item())
            times.append(perf_counter())
    finally:
        for layer in cache:
            layer.release()
    return Generation.from_times(tokens, "length", start, times)


def digest(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def swap_pages():
    """System-wide page counters, not I/O attributed to this model."""
    stats = subprocess.check_output(["vm_stat"], text=True)
    return {
        field: int(value.strip().rstrip("."))
        for line in stats.splitlines()
        for field, _, value in [line.partition(":")]
        if field in ("Swapins", "Swapouts")
    }


def worker(args):
    directory = snapshot.resolve(args.model)
    tokenizer = snapshot.tokenizer(directory)
    if args.backend == "tinyllm":
        from benchmarks.parity import original_model_class
        from benchmarks.reference import reference_model

        week3 = original_model_class(args.tinyllm)
        load_start = perf_counter()
        model = week3(reference_model(directory))
        run = tinyllm_generate
    elif args.backend == "mlx-lm":
        from benchmarks.reference import reference_model

        load_start = perf_counter()
        model = reference_model(directory)
        run = native_generate
    else:
        if args.backend == "mlx":
            ops = MLXOps()
        else:
            from kazebox.backends.metal import MetalOps

            ops = MetalOps(mode=args.backend)

        load_start = perf_counter()
        model = Qwen3.load(directory, ops)

        def run(model, ids, count):
            return generate(model, ids, count, stop_on_eos=False)

    mx.synchronize()
    load_ms = (perf_counter() - load_start) * 1000
    # ru_maxrss cannot be reset. Run only one shape in each fresh process.
    (length,) = args.lengths
    ids = fixed_input(tokenizer, length)
    first = run(model, ids, min(8, args.tokens))
    mx.synchronize()
    mx.reset_peak_memory()
    metal = args.backend.startswith("metal")
    if metal:
        model.ops.calls.clear()
    result = run(model, ids, args.tokens)
    mx.synchronize()
    if len(result.tokens) != args.tokens:
        raise RuntimeError("Short generation invalidates the benchmark")
    row = {
        "backend": args.backend,
        "input_tokens": length,
        "output_tokens": args.tokens,
        "input_sha256": digest(ids),
        "output_sha256": digest(result.tokens),
        "load_ms": load_ms,
        "first_ttft_ms": first.ttft * 1000,
        "ttft_ms": result.ttft * 1000,
        "prompt_tps": length / result.ttft,
        "decode_tps": result.decode_tps,
        "tpot_ms": statistics.mean(result.intervals) * 1000,
        "itls_ms": [s * 1000 for s in result.intervals],
        "peak_gib": mx.get_peak_memory() / 2**30,
        "rss_peak_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30,
        "kernel_calls": dict(model.ops.calls) if metal else {},
    }
    print(json.dumps(row, allow_nan=False))


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["backend"], row["input_tokens"]), []).append(row)
    output = []
    for (backend, length), group in groups.items():
        summary = {"backend": backend, "input_tokens": length, "runs": len(group)}
        for field in ("load_ms", "first_ttft_ms", "ttft_ms", "prompt_tps", "decode_tps", "tpot_ms"):
            summary[field] = statistics.median(r[field] for r in group)
        # Preserve the correlation between TTFT and decode time within each request.
        summary["total_ms"] = statistics.median(r["ttft_ms"] + sum(r["itls_ms"]) for r in group)
        for field in ("peak_gib", "rss_peak_gib"):
            summary[field] = max(r[field] for r in group)
        values = sorted(t for row in group for t in row["itls_ms"])
        summary["itl_samples"] = len(values)
        summary["itl_p95_ms"] = values[(len(values) * 95 + 99) // 100 - 1]
        outputs = {r["output_sha256"] for r in group}
        summary["stable_tokens"] = len(outputs) == 1
        for reference, key in (
            ("mlx-lm", "matches_mlx_lm"),
            ("tinyllm", "matches_tinyllm"),
            ("metal-base", "matches_metal_base"),
        ):
            if (reference, length) in groups:
                expected = {r["output_sha256"] for r in groups[reference, length]}
                summary[key] = len(outputs) == 1 and outputs == expected
        output.append(summary)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--backend", choices=(*BACKENDS, *PREFILL_CONTROLS, "tinyllm", "all"), default="all"
    )
    parser.add_argument(
        "--ablate", action="store_true", help="Add original and W4-only Metal prefill controls"
    )
    parser.add_argument("--tinyllm", type=Path, help="Also run this trusted TinyLLM checkout")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help="Save raw measurements outside version control")
    args = parser.parse_args()
    if (
        args.rounds < 1
        or args.tokens < 2
        or min(args.lengths) < 32
        or max(args.lengths) + args.tokens > 65536
    ):
        parser.error("Require positive rounds, >=32 input, >=2 output, total <=65536")
    if args.backend == "tinyllm" and not args.tinyllm:
        parser.error("--backend tinyllm requires --tinyllm PATH")
    if args.tinyllm:
        args.tinyllm = args.tinyllm.expanduser().resolve()
        if args.backend not in ("tinyllm", "all"):
            parser.error("--tinyllm requires --backend all or tinyllm")
    if args.worker:
        if len(args.lengths) != 1 or args.backend == "all":
            parser.error("A worker requires one length and one backend")
        worker(args)
        return
    if len(set(args.lengths)) != len(args.lengths):
        parser.error("Pass each input length once; use --rounds for repetitions")
    if args.output and args.output.exists():
        parser.error("Refusing to replace a previous run; choose a different --output")
    directory = snapshot.resolve(args.model)
    snapshot.verify(directory)
    backends = BACKENDS if args.backend == "all" else (args.backend,)
    if args.ablate:
        if args.backend != "all":
            parser.error("--ablate requires --backend all")
        backends = (*PREFILL_CONTROLS, *backends)
    if args.tinyllm:
        from benchmarks.parity import compare_sources

        compare_sources(args.tinyllm)
        if args.backend == "all":
            backends = (*backends, "tinyllm")
    report = {
        "model": snapshot.REPO,
        "revision": snapshot.REVISION,
        "sha256": snapshot.SHA256,
        "system": platform.platform(),
        "python": platform.python_version(),
        "device": mx.device_info(),
        "versions": {k: version(k) for k in ("mlx", "mlx-lm", "tokenizers", "kazebox")},
        "policy": "greedy, no EOS stop, fresh process per shape, one warmup, rotating backends",
        "rows": [],
    }
    before = swap_pages()
    inputs = {}
    for index in range(args.rounds):
        pivot = index % len(backends)
        for length in args.lengths:
            for backend in backends[pivot:] + backends[:pivot]:
                cmd = [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.run",
                    "--worker",
                    "--backend",
                    backend,
                    "--model",
                    str(directory),
                    "--tokens",
                    str(args.tokens),
                    "--lengths",
                    str(length),
                ]
                if backend == "tinyllm":
                    cmd.extend(["--tinyllm", str(args.tinyllm)])
                row = json.loads(subprocess.check_output(cmd, text=True))
                if args.ablate and backend.startswith("metal") and length >= 128:
                    calls = row["kernel_calls"]
                    if bool(calls.get("gemm_g128")) != (backend != "metal-base"):
                        raise RuntimeError(f"Unexpected W4 dispatch for {backend}: {calls}")
                    if bool(calls.get("paged_mpp")) != (backend == "metal"):
                        raise RuntimeError(f"Unexpected attention dispatch for {backend}: {calls}")
                if inputs.setdefault(length, row["input_sha256"]) != row["input_sha256"]:
                    raise RuntimeError("Inputs differ between backends")
                row["round"] = index + 1
                report["rows"].append(row)
                print(
                    f"{index + 1}/{args.rounds} {backend:10} {length}: "
                    f"TTFT {row['ttft_ms']:.1f} ms, decode {row['decode_tps']:.2f} tok/s, "
                    f"peak {row['peak_gib']:.3f} GiB",
                    flush=True,
                )
    after = swap_pages()
    report["system_swap_pages"] = {key: after[key] - before[key] for key in before}
    report["summary"] = summarize(report["rows"])
    for row in report["summary"]:
        if args.ablate and row["backend"] == "metal-w4" and not row["matches_metal_base"]:
            raise RuntimeError(f"W4-only output differs from original at {row['input_tokens']}")
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
