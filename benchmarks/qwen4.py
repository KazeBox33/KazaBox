"""P2 single-request comparison. Run each implementation in a fresh process on the same Mac."""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
from itertools import pairwise
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmarks.common import fixed_input, swap_pages

BACKENDS = ("reference", "mlx-native", "mlx-hybrid")
QUESTIONS = [
    ("只输出一个数字，17加25等于多少？", "42"),
    ("Return just the Python expression's result: len('Metal') * 3", "15"),
    ("Return exactly the text between the brackets, no punctuation: [KazeBox]", "KazeBox"),
    ("Output just the value of this Python expression: sum(range(1, 11))", "55"),
]


def load(path, backend):
    import mlx.core as mx

    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    mx.set_cache_limit(256 << 20)
    if backend == "reference":
        quant = json.loads((path / "config.json").read_text())["quantization"]
        if quant == {"bits": 4, "group_size": 64, "mode": "affine"}:
            raise ValueError("Use benchmarks.qwen4_parity for the bounded W4 reference")
        from mlx_vlm.utils import load_model

        start = perf_counter()
        model = load_model(path, lazy=True).language_model
        mx.eval(model.parameters())
    else:
        from kazebox.models.qwen4 import Qwen4

        start = perf_counter()
        model = Qwen4.load(path, stable=backend == "mlx-hybrid")
    return model, perf_counter() - start


def reference_generate(model, ids, count, chunk, stop):
    import mlx.core as mx

    start = perf_counter()
    cache = model.make_cache()
    for i in range(0, len(ids), chunk):
        row = mx.array([ids[i : i + chunk]], mx.int32)
        if i + chunk < len(ids):
            model(row, cache=cache, skip_logits=True)
            mx.eval([layer.state for layer in cache])
    output, times = [], []
    for _ in range(count):
        scores = model(row, cache=cache, logits_to_keep=1).logits[0, -1]
        token = mx.argmax(scores).item()
        output.append(token)
        times.append(perf_counter())
        if stop and token in (248044, 248046):
            break
        row = mx.array([[token]], mx.int32)
    return output, times[0] - start, [b - a for a, b in pairwise(times)]


def measure(model, backend, ids, count, chunk, stop=False):
    if backend == "reference":
        output, ttft, intervals = reference_generate(model, ids, count, chunk, stop)
    else:
        from kazebox.engine import generate

        result = generate(model, ids, count, chunk_size=chunk, stop_on_eos=stop)
        output, ttft, intervals = result.tokens, result.ttft, result.intervals
    seconds = ttft + sum(intervals)
    return dict(
        prompt_tokens=len(ids),
        output_ids=output,
        ttft_ms=1000 * ttft,
        seconds=seconds,
        prefill_tps=len(ids) / ttft,
        end_to_end_tps=len(output) / seconds,
        decode_tps=len(intervals) / sum(intervals) if intervals else None,
        intervals_ms=[1000 * t for t in intervals],
    )


def summarize(runs):
    summary = []
    for length in dict.fromkeys(r["prompt_tokens"] for r in runs):
        group = [r for r in runs if r["prompt_tokens"] == length]
        times = sorted(t for r in group for t in r["intervals_ms"])
        metrics = {
            name: median(r[name] for r in group)
            for name in ("ttft_ms", "prefill_tps", "decode_tps", "end_to_end_tps", "seconds")
        }
        summary.append(
            dict(
                prompt_tokens=length,
                **metrics,
                p50_ms=median(times),
                p95_ms=times[ceil(0.95 * len(times)) - 1],
            )
        )
    return summary


def worker(path, backend, spec):
    import mlx.core as mx
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    initial = swap_pages()
    model, seconds = load(path, backend)
    weights = mx.get_active_memory()
    chunk = spec["chunk"]
    first = measure(model, backend, spec["questions"][0], 8, chunk, stop=True)
    rows = []
    for row, (_, answer) in zip(spec["questions"], QUESTIONS, strict=True):
        reply = measure(model, backend, row, 32, chunk, stop=True)
        text = tok.decode(list(reply["output_ids"])).strip()
        rows.append(dict(text=text, expected=answer, exact=text == answer))
    cases = spec["inputs"]
    for row in cases:
        measure(model, backend, row, 4, chunk)
    mx.synchronize()
    mx.reset_peak_memory()
    before = swap_pages()
    runs = []
    r = spec["round"]
    for row in cases[r % len(cases) :] + cases[: r % len(cases)]:
        result = measure(model, backend, row, spec["tokens"], chunk)
        runs.append(result)
        print(
            f"{backend} round {r + 1}, {len(row)}: {result['ttft_ms']:.1f} ms, "
            f"{result['decode_tps']:.2f} decode tok/s",
            file=sys.stderr,
            flush=True,
        )
    mx.synchronize()
    after = swap_pages()
    return dict(
        backend=backend,
        round=r,
        device=mx.device_info()["device_name"],
        mlx=mx.__version__,
        load_s=seconds,
        first=first,
        active_after_load=weights,
        peak_mlx=mx.get_peak_memory(),
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        page_size=os.sysconf("SC_PAGE_SIZE"),
        swap_pages={k: after[k] - before[k] for k in after},
        swap_including_load={k: after[k] - initial[k] for k in after},
        checks=rows,
        runs=runs,
    )


def isolated(module, python, path, backend, spec):
    command = [str(python), "-m", module, "--model", str(path), "--worker", backend]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", DO_NOT_TRACK="1")
    data = subprocess.check_output(command, input=json.dumps(spec), env=env, text=True)
    return json.loads(data)


def compare_outputs(results):
    """Only compare native to its unmodified reference, grouping by the actual input."""
    rows = {
        (trial["round"], run["prompt_tokens"], trial["backend"]): run["output_ids"]
        for trial in results
        for run in trial["runs"]
    }
    matched = total = 0
    differences = []
    for (r, length, backend), ids in rows.items():
        key = (r, length, "mlx-native")
        if backend != "reference" or key not in rows:
            continue
        equal = [a == b for a, b in zip(ids, rows[key], strict=True)]
        matched += sum(equal)
        total += len(equal)
        if not all(equal):
            differences.append(
                dict(round=r, prompt_tokens=length, first_mismatch=equal.index(False))
            )
    return dict(matched=matched, total=total, differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default="Qwen4-35B-A3B")
    parser.add_argument(
        "--reference-python", type=Path, help="Optional isolated mlx-vlm interpreter"
    )
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 2071])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.model, args.worker, json.load(sys.stdin))))
        return
    if len(set(args.lengths)) != len(args.lengths) or min(args.lengths) < 1:
        parser.error("Use unique, positive input lengths")
    if (
        not 1 <= args.chunk <= 256
        or args.rounds < 1
        or args.tokens < 2
        or max(args.lengths) + args.tokens > 4096
    ):
        parser.error(
            "Use 1..256 per chunk, positive rounds, at least two outputs and at most 4096 total"
        )
    import psutil

    from kazebox import snapshot
    from kazebox.cli import encode

    path = snapshot.resolve(args.model)
    if not snapshot.is_qwen4(path):
        parser.error("Expected Qwen4")
    if args.reference_python and snapshot.is_w4(path):
        parser.error("Use benchmarks.qwen4_parity for the bounded W4 reference")
    snapshot.verify(path)
    tok = snapshot.tokenizer(path)
    spec = dict(
        inputs=[fixed_input(tok, n) for n in args.lengths],
        questions=[encode(tok, text, model_id=snapshot.QWEN4) for text, _ in QUESTIONS],
        rounds=args.rounds,
        tokens=args.tokens,
        chunk=args.chunk,
    )
    repo, revision, _ = snapshot.checkpoint(path)
    report = dict(
        repo=repo,
        revision=revision,
        spec=spec,
        results=[],
        macos=platform.mac_ver()[0],
        memory=psutil.virtual_memory().total,
        summary={},
    )
    backends = BACKENDS if args.reference_python else BACKENDS[1:]
    for r in range(args.rounds):
        offset = r % len(backends)
        for backend in backends[offset:] + backends[:offset]:
            python = args.reference_python if backend == "reference" else sys.executable
            result = isolated("benchmarks.qwen4", python, path, backend, spec | {"round": r})
            result["system_swap_used_after_exit"] = psutil.swap_memory().used
            trials = report["results"]
            if trials and any(result[k] != trials[0][k] for k in ("device", "mlx")):
                raise ValueError("Workers must use the same MLX version and device")
            trials.append(result)
            runs = [row for trial in trials if trial["backend"] == backend for row in trial["runs"]]
            report["summary"][backend] = summarize(runs)
            report["native_vs_reference"] = compare_outputs(trials)
            if args.output:
                args.output.parent.mkdir(exist_ok=True, parents=True)
                args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        json.dumps(
            dict(summary=report["summary"], native_vs_reference=report["native_vs_reference"]),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
