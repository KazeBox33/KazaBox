"""Hot, token-in/token-out benchmark. The two runtimes never share a process or GPU time."""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmarks.common import fixed_input, swap_pages

LIMITS = dict(max_num_seqs=8, max_num_batched_tokens=2048)
BLOCKS = 128  # 16,384 cached Qwen3-4B tokens, or 2.25 GiB across 36 layers.
CASES = {
    **{f"{b}x512": [512] * b for b in (1, 2, 4, 8)},
    **{f"{b}x2048": [2048] * b for b in (1, 2, 4)},
    "mixed": [512, 128, 256, 1024, 64, 512, 256, 128, 512, 256, 128, 64],
}


def workload(tokenizer, name, count, prefix, tag):
    jobs = []
    for i, length in enumerate(CASES[name]):
        ids = fixed_input(tokenizer, length)
        # Different first tokens prevent accidental prefix hits. With APC enabled
        # use a shared 256-token prefix, then a different continuation each round.
        ids[256 if prefix else 0] = 1000 + 256 * tag + 16 * list(CASES).index(name) + i
        n = max(2, count // (1 + i % 4)) if name == "mixed" else count
        jobs.append((ids, n))
    return jobs


def runtime(backend, model, prefix):
    if backend == "vllm":
        from vllm import LLM, SamplingParams
        from vllm.platforms import current_platform
        from vllm.sampling_params import RequestOutputKind

        if not type(current_platform).__module__.startswith("vllm_metal"):
            raise RuntimeError("Expected the vLLM Metal plugin")
        llm = LLM(
            model=model,
            max_model_len=4096,
            enable_prefix_caching=prefix,
            kv_cache_memory_bytes=BLOCKS * 128 * 144 * 1024,
            **LIMITS,
        )
        engine = llm.llm_engine
        cached = 0
        config = engine.vllm_config.cache_config
        info = dict(
            platform=type(current_platform).__name__,
            block_size=config.block_size,
            prefix_caching=config.enable_prefix_caching,
        )
        if bool(config.enable_prefix_caching) != prefix:
            raise RuntimeError("The Metal plugin changed the prefix caching setting")

        def add(i, ids, n):
            params = SamplingParams(
                max_tokens=n,
                temperature=0,
                ignore_eos=True,
                detokenize=False,
                output_kind=RequestOutputKind.DELTA,
            )
            engine.add_request(str(i), {"prompt_token_ids": ids}, params)
            return str(i)

        def step():
            nonlocal cached
            outputs = engine.step()
            for out in outputs:
                if out.finished:
                    cached += out.num_cached_tokens or 0
            return [
                (out.request_id, token) for out in outputs for token in out.outputs[0].token_ids
            ]

        def hits():
            return cached

    else:
        from kazebox import LLMEngine, SamplingParams
        from kazebox.backends.metal import MetalOps
        from kazebox.models.qwen3 import Qwen3

        mode = "metal-base" if backend == "metal-base" else "metal"
        options = {"projections": "decode"} if backend == "metal" else {}
        if backend == "fused":
            options = {"projections": "all"}
        engine = LLMEngine(
            Qwen3.load(Path(model), MetalOps(mode=mode), **options),
            max_blocks=BLOCKS,
            enable_prefix_caching=prefix,
            **LIMITS,
        )
        info = dict(
            platform="Apple Metal",
            block_size=128,
            prefix_caching=prefix,
            projections=options.get("projections", "off"),
            source=str(Path(sys.modules["kazebox"].__file__).parent),
        )

        def add(i, ids, n):
            return engine.add_request(ids, SamplingParams(max_tokens=n, ignore_eos=True))

        def step():
            return [(out.request_id, out.token_id) for out in engine.step()]

        def hits():
            return engine.blocks.hits

    return add, step, engine.has_unfinished_requests, hits, info


def measure(api, jobs):
    add, step, busy, hits, info = api
    before = hits()
    times = [[] for _ in jobs]
    tokens = [[] for _ in jobs]
    start = perf_counter()
    indices = {add(i, ids, n): i for i, (ids, n) in enumerate(jobs)}
    while busy():
        events = step()
        now = perf_counter() - start
        for request_id, token in events:
            i = indices[request_id]
            times[i].append(now)
            tokens[i].append(token)
    elapsed = perf_counter() - start
    if [len(row) for row in tokens] != [n for _, n in jobs]:
        raise RuntimeError("Missing or extra tokens")
    return {
        "tps": sum(map(len, tokens)) / elapsed,
        "seconds": elapsed,
        "prompt_tokens": sum(len(ids) for ids, _ in jobs),
        "output_tokens": sum(map(len, tokens)),
        "cached_tokens": hits() - before,
        "config": info,
        "ttft_ms": median(t[0] for t in times) * 1000,
        "tpot_ms": median((t[-1] - t[0]) / (len(t) - 1) for t in times) * 1000,
        "rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30,
        "tokens": tokens,
        "arrival_s": times,
    }


def worker(backend):
    payload = json.load(sys.stdin)
    api = runtime(backend, payload["model"], payload["prefix"])
    import mlx.core as mx

    for jobs in payload["warmup"]:
        measure(api, jobs)
    for name, jobs in payload["work"].items():
        before = swap_pages()
        mx.reset_peak_memory()
        result = measure(api, jobs)
        result["mlx_peak_bytes"] = mx.get_peak_memory()
        result["system_swap_pages"] = {k: v - before[k] for k, v in swap_pages().items()}
        result.update(case=name, backend=backend, mlx=version("mlx"))
        if backend == "vllm":
            result.update(vllm=version("vllm"), plugin=version("vllm-metal"))
        print("RESULT " + json.dumps(result), flush=True)


def run_worker(python, backend, payload, baseline_src=None):
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        DO_NOT_TRACK="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        TOKENIZERS_PARALLELISM="false",
    )
    if backend == "baseline":
        env["PYTHONPATH"] = str(baseline_src)
    result = subprocess.run(
        [python, "-m", "benchmarks.batching", "--worker", backend],
        env=env,
        input=json.dumps(payload),
        text=True,
        stdout=subprocess.PIPE,
    )
    rows = [
        json.loads(line[7:]) for line in result.stdout.splitlines() if line.startswith("RESULT ")
    ]
    if result.returncode or [r["case"] for r in rows] != list(payload["work"]):
        raise RuntimeError(f"{backend} worker failed: {result.stdout[-2500:]}")
    if backend == "baseline" and Path(rows[0]["config"]["source"]) != baseline_src / "kazebox":
        raise RuntimeError("Baseline did not load from the requested source tree")
    return rows


def summarize(results):
    summary = []
    for case in dict.fromkeys(row["case"] for row in results):
        rows = [row for row in results if row["case"] == case]
        reference = [row for row in rows if row["backend"] == "vllm"]
        for backend in dict.fromkeys(row["backend"] for row in rows):
            group = [row for row in rows if row["backend"] == backend]
            speeds = [row["tps"] for row in group]
            entry = dict(
                case=case,
                backend=backend,
                runs=len(group),
                tps=median(speeds),
                min_tps=min(speeds),
                max_tps=max(speeds),
                ttft_ms=median(r["ttft_ms"] for r in group),
                tpot_ms=median(r["tpot_ms"] for r in group),
                stable=all(r["tokens"] == group[0]["tokens"] for r in group),
            )
            if reference and backend != "vllm":
                if {r["round"] for r in group} != {r["round"] for r in reference}:
                    raise ValueError(f"Incomplete comparison for {case}")
                entry["ratio"] = entry["tps"] / median(r["tps"] for r in reference)
            summary.append(entry)
    return summary


def show(results):
    print("Case     Backend     Runs   tok/s   TTFT(ms) TPOT(ms) Stable  vs vLLM")
    for r in summarize(results):
        ratio = f"{r['ratio']:.1%}" if "ratio" in r else ""
        print(
            f"{r['case']:8} {r['backend']:11} {r['runs']:>4}  {r['tps']:6.2f}"
            f"   {r['ttft_ms']:8.1f}   {r['tpot_ms']:6.2f} {str(r['stable']):>6}  {ratio}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--model")
    parser.add_argument("--vllm-python", help="Python from a separate vLLM Metal environment")
    parser.add_argument(
        "--baseline-src", type=Path, help="Earlier src/ tree with native extensions"
    )
    parser.add_argument("--compare-projections", action="store_true", help="Also run unfused Metal")
    parser.add_argument("--full-fusion", action="store_true", help="Also fuse prefill projections")
    parser.add_argument("--backend", choices=["metal", "metal-base"], default="metal")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--report", type=Path, help="Summarize a previous JSON run without loading the model"
    )
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.report:
        return show(json.loads(args.report.read_text())["results"])
    if args.rounds < 1 or not 2 <= args.tokens <= 2048:
        parser.error("Use positive rounds and 2..2048 tokens")
    if args.prefix and "mixed" in args.cases:
        parser.error("Select uniform cases for the 256-token shared prefix")
    if len(set(args.cases)) != len(args.cases):
        parser.error("Case names must be unique")
    from kazebox import snapshot

    path = snapshot.resolve(args.model)
    snapshot.verify(path)
    tokenizer = snapshot.tokenizer(path)
    backends = {args.backend: sys.executable}
    if args.baseline_src:
        args.baseline_src = args.baseline_src.resolve()
        if not (args.baseline_src / "kazebox" / "llm_engine.py").is_file():
            parser.error("Baseline must contain kazebox/llm_engine.py")
        backends["baseline"] = sys.executable
    if args.compare_projections:
        backends["unfused"] = sys.executable
    if args.full_fusion:
        backends["fused"] = sys.executable
    if args.vllm_python:
        backends["vllm"] = args.vllm_python
    results = []
    warmup = [workload(tokenizer, case, 4, args.prefix, 0) for case in args.cases]
    for r in range(args.rounds):
        order = args.cases[r % len(args.cases) :] + args.cases[: r % len(args.cases)]
        work = {case: workload(tokenizer, case, args.tokens, args.prefix, 1) for case in order}
        payload = dict(work=work, warmup=warmup, model=str(path), prefix=args.prefix)
        names = list(backends)
        shift = r % len(names)
        for backend in names[shift:] + names[:shift]:
            rows = run_worker(backends[backend], backend, payload, args.baseline_src)
            for row in rows:
                row["round"] = r
                results.append(row)
                print(
                    f"{r + 1} {backend:10} {row['case']:8} {row['tps']:6.2f} tok/s "
                    f"TTFT {row['ttft_ms']:.1f} TPOT {row['tpot_ms']:.2f} ms",
                    flush=True,
                )
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                report = dict(
                    model=snapshot.REPO,
                    revision=snapshot.REVISION,
                    limits=LIMITS,
                    kv_bytes=BLOCKS * 128 * 144 * 1024,
                    macos=platform.mac_ver()[0],
                    chip=subprocess.check_output(
                        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                    ).strip(),
                    prefix=args.prefix,
                    tokens=args.tokens,
                    results=results,
                )
                args.output.write_text(json.dumps(report, indent=2))
    show(results)


if __name__ == "__main__":
    main()
