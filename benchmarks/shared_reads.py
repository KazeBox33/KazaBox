"""Paired cold-expert trials: same model, prompts, decode batch and memory budget."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from benchmarks.common import swap_pages
from benchmarks.dialogue import PROMPTS
from benchmarks.pipeline import HOLDOUT, clear_residency
from benchmarks.tiering import process_io
from kazebox import LLMEngine, SamplingParams, snapshot
from kazebox.cli import encode
from kazebox.models.qwen4 import Qwen4


def measure(model, prompts, tokens, shared):
    clear_residency(model.tier)
    params = SamplingParams(tokens, ignore_eos=True)
    with LLMEngine(model, max_num_seqs=len(prompts), enable_prefix_caching=False) as engine:
        if not shared:
            engine.runner.shared_prefill = False
        out = {engine.add_request(ids, params): [] for ids in prompts}
        initial = model.tier.counters.demand_bytes
        disk, _ = process_io()
        start = perf_counter()
        events = engine.step()
        first = perf_counter()
        assert len(events) == len(prompts), "The whole prefill must fit in one step"
        prefill_bytes = model.tier.counters.demand_bytes - initial
        for event in events:
            out[event.request_id].append(event.token_id)
        while engine.has_unfinished_requests():
            for event in engine.step():
                out[event.request_id].append(event.token_id)
        end = perf_counter()
        assert all(len(ids) == tokens for ids in out.values())
        return dict(
            output=list(out.values()),
            first_ms=1000 * (first - start),
            prefill_gib=prefill_bytes / 2**30,
            decode_gib=(model.tier.counters.demand_bytes - initial - prefill_bytes) / 2**30,
            disk_gib=(process_io()[0] - disk) / 2**30,
            seconds=end - start,
            tps=len(prompts) * tokens / (end - start),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--cache-mib", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.tokens < 1:
        parser.error("Use positive rounds and tokens")
    root = snapshot.resolve("Qwen4-35B-A3B-4bit")
    tok = snapshot.tokenizer(root)
    ids = [encode(tok, q, model_id=snapshot.QWEN4) for q in (PROMPTS | HOLDOUT).values()]
    cases = {"two": ids[:2], "four": ids[:4], "holdout": ids[4:8]}
    mx.set_cache_limit(256 << 20)
    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    with Qwen4.load(root, stable=False, expert_cache_mib=args.cache_mib) as model:
        rows = []
        data = dict(
            revision=model.revision,
            memory=model.tier.budget.capacity,
            prompts=cases,
            runs=rows,
        )
        print("Expert cache MiB:", data["memory"] / 2**20, flush=True)
        for shared in (False, True):
            measure(model, cases["four"], 2, shared)
        swap = swap_pages()
        reference = {}
        for i in range(args.rounds):
            for j, (case, prompts) in enumerate(cases.items()):
                for shared in ((False, True) if (i + j) % 2 == 0 else (True, False)):
                    row = measure(model, prompts, args.tokens, shared)
                    if row["output"] != reference.setdefault(case, row["output"]):
                        raise AssertionError(f"Changed token IDs in {case}, shared={shared}")
                    rows.append(dict(case=case, shared=shared, round=i, **row))
                    print(case, shared, round(row["first_ms"]), round(row["tps"], 2), flush=True)
        data["swap_pages"] = {k: v - swap[k] for k, v in swap_pages().items()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2))
        for case in cases:
            for shared in (False, True):
                group = [r for r in rows if r["case"] == case and r["shared"] == shared]
                fields = ("first_ms", "prefill_gib", "decode_gib", "disk_gib", "tps")
                print(case, shared, {k: round(median(r[k] for r in group), 2) for k in fields})


if __name__ == "__main__":
    main()
