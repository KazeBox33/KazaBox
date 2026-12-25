"""Wall-clock CUDA inference through the public scheduler; never time a single kernel as tok/s."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from benchmarks.common import cuda_prompts, timing, token_digest
from benchmarks.local_tasks import TASKS, unseen
from kazebox import LLM, SamplingParams
from kazebox.cli import encode


def check_tasks(llm):
    """Submit different lengths together. Let EOS retire rows and admit queued requests."""
    engine = llm.engine
    engine.blocks.clear()
    rows = [encode(llm.tokenizer, task.prompt, model_id=llm.model_id) for task in TASKS]
    outputs = llm.generate(rows, SamplingParams(48))
    results = [task.assess(out.text) for task, out in zip(TASKS, outputs, strict=True)]
    print(
        json.dumps(
            {
                "tasks": len(outputs),
                "match": sum(t["match"] for t in results),
                "exact": sum(t["exact"] for t in results),
                "finished_eos": sum(out.finish_reason == "eos" for out in outputs),
                "active_pages": engine.blocks.used,
                "failures": [r for r in results if not r["match"]],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if engine.has_unfinished_requests() or engine.blocks.used:
        raise RuntimeError("A completed request retained an active slot")


def trial(engine, rows, output, *, queued=False):
    params = SamplingParams(output, ignore_eos=not queued)
    generated, timestamps = {}, {}
    tier = getattr(engine.model, "tier", None)
    before = tier.metrics() if tier else None
    hits = engine.blocks.hits
    shared = engine.scheduler.shared_prefix_steps
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for row in rows:
        key = engine.add_request(row, params)
        generated[key] = []
        timestamps[key] = []
    while engine.has_unfinished_requests():
        for event in engine.step():
            timestamps[event.request_id].append(perf_counter())
            generated[event.request_id].append(event.token_id)
    torch.cuda.synchronize()
    end = perf_counter()
    times = list(timestamps.values())
    stats = {
        "shared_prefix_steps": engine.scheduler.shared_prefix_steps - shared,
        **timing(start, end, times, None if queued else output),
        "prefix_hits": engine.blocks.hits - hits,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    if tier:
        after = tier.metrics()
        demand = after["demand_bytes"] - before["demand_bytes"]
        requested = after["requested_bytes"] - before["requested_bytes"]
        stats.update(
            expert_hit_pct=100 * (requested - demand) / max(1, requested),
            expert_upload_mib=demand / 2**20,
            expert_demote_mib=(after["demotion_bytes"] - before["demotion_bytes"]) / 2**20,
            overlap_layers=after["overlap_layers"] - before["overlap_layers"],
            host_hit_pct=100
            * (after["host_hit_bytes"] - before["host_hit_bytes"])
            / max(1, demand),
            host_cache_mib=after["host_cache_bytes"] / 2**20,
            expert_file_mib=(after["file_bytes"] - before["file_bytes"]) / 2**20,
            expert_wait_s=after["wait_seconds"] - before["wait_seconds"],
        )
    return stats, list(generated.values())


def benchmark(args):
    start = perf_counter()
    with LLM(
        args.model,
        backend="cuda",
        max_num_seqs=max(args.batch),
        max_num_batched_tokens=args.chunk,
        max_context=args.context,
        enable_prefix_caching=args.prefix or args.shared_prefix,
        cuda_graphs=not args.eager,
        warm_ple=not args.cold_ple,
        expert_cache_mib=args.expert_cache_mib,
        expert_host_mib=args.expert_host_mib,
        warm_experts=args.warm_experts,
        expert_overlap=args.expert_overlap,
    ) as llm:
        engine = llm.engine
        model = engine.model
        if args.no_coalesce:
            engine.blocks.coalesce_prefix = False
        tier = getattr(model, "tier", None)
        torch.cuda.synchronize()
        print(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "weights_gib": model.weight_bytes / 2**30,
                    "projections_gib": getattr(model, "cached_bytes", 0) / 2**30,
                    "pool_gib": model.pool.nbytes / 2**30,
                    "load_and_setup_s": perf_counter() - start,
                    "revision": model.revision,
                    "chunk": args.chunk,
                    "context": args.context,
                    "prefix": args.prefix or args.shared_prefix,
                    "shared_prefix": args.shared_prefix,
                    "graphs": model.graphs,
                    "expert_cache_mib": tier.capacity / 2**20 if tier else None,
                    "expert_host_mib": tier.host_limit / 2**20 if tier else None,
                    "warm_experts": args.warm_experts,
                    "expert_overlap": args.expert_overlap,
                    "coalesce": engine.blocks.coalesce_prefix,
                }
            ),
            flush=True,
        )
        if args.unseen or args.queued:

            def run(rows, _):
                return trial(engine, rows, args.output, queued=args.queued)

            stats = unseen(llm.tokenizer, run, args.batch[0], args.output, queued=args.queued)
            print(json.dumps(stats), flush=True)
            return
        if args.tasks:
            check_tasks(llm)
            return
        for length in args.length:
            for n in args.batch:
                rows = cuda_prompts(
                    llm.tokenizer, n, length, args.mixed_code, shared_prefix=args.shared_prefix
                )
                engine.blocks.clear()
                cold, expected = trial(engine, rows, args.output)
                runs = []
                for _ in range(args.repeat):
                    if args.shared_prefix:
                        # Measure sharing within this burst, never across iterations.
                        engine.blocks.clear()
                    stats, tokens = trial(engine, rows, args.output)
                    if tokens != expected:
                        raise AssertionError("Greedy tokens changed on an identical replay")
                    runs.append(stats)
                print(
                    json.dumps(
                        {
                            "input": [len(row) for row in rows] if args.mixed_code else length,
                            "batch": n,
                            "input_hash": token_digest(rows),
                            "output_hash": token_digest(expected),
                            "output": args.output,
                            "first_run_ttft_ms": round(cold["ttft_ms"], 3),
                            "repeats": len(runs),
                            **{k: round(median(r[k] for r in runs), 3) for k in runs[0]},
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    chat = p.add_mutually_exclusive_group()
    chat.add_argument("--unseen", action="store_true", help="16 held-out local chat questions")
    chat.add_argument("--queued", action="store_true", help="Queue 16 questions and stop at EOS")
    p.add_argument("--model", default="Qwen4-35B-A3B-4bit")
    p.add_argument("--length", type=int, nargs="+", default=[128, 1024])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--output", type=int, default=128)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--expert-cache-mib", type=int)
    p.add_argument("--expert-host-mib", type=int, default=0)
    p.add_argument("--warm-experts", action="store_true")
    p.add_argument("--expert-overlap", action="store_true")
    p.add_argument("--no-coalesce", action="store_true", help="Control for --shared-prefix")
    prefixes = p.add_mutually_exclusive_group()
    prefixes.add_argument("--prefix", action="store_true")
    prefixes.add_argument(
        "--shared-prefix", action="store_true", help="Cold burst with distinct suffixes"
    )
    p.add_argument("--cold-ple", action="store_true")
    p.add_argument(
        "--mixed-code", action="store_true", help="Different source files, variable lengths"
    )
    p.add_argument(
        "--tasks", action="store_true", help="Run the 18 local chat checks instead of timing"
    )
    args = p.parse_args()
    if (args.unseen or args.queued) and (
        len(args.batch) != 1 or args.tasks or args.prefix or args.shared_prefix or args.mixed_code
    ):
        p.error("Chat needs one batch size and no other workload or prefix cache")
    if args.shared_prefix and args.mixed_code:
        p.error("Use the fixed inputs to measure shared prefixes")
    if args.output < 2 or args.repeat < 1 or min(args.batch) < 1:
        p.error("Need at least two generated tokens, one request and one timed run")
    benchmark(args)
