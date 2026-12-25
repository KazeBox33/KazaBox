"""Scheduled Qwen4 latency with a shared prompt, then forced eviction and replay."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from benchmarks.common import fixed_input
from kazebox import LLM, LLMEngine, SamplingParams, snapshot


def run(engine, rows, count):
    params = SamplingParams(count, ignore_eos=True)
    hits = engine.blocks.hits
    evicted = engine.scheduler.preemptions
    start = perf_counter()
    outputs = {engine.add_request(row, params): [] for row in rows}
    first = {}
    while engine.has_unfinished_requests():
        for event in engine.step():
            first.setdefault(event.request_id, perf_counter() - start)
            outputs[event.request_id].append(event.token_id)
    elapsed = perf_counter() - start
    if any(len(row) != count for row in outputs.values()) or engine.blocks.used:
        raise AssertionError("Incomplete request or unreleased cache")
    return dict(
        ids=list(outputs.values()),
        ttft_ms=median(first.values()) * 1000,
        seconds=elapsed,
        prefix_tokens=engine.blocks.hits - hits,
        preemptions=engine.scheduler.preemptions - evicted,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected positive rounds")
    mx.set_cache_limit(256 << 20)
    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    path = snapshot.resolve(snapshot.QWEN4)
    snapshot.verify(path)
    with LLM(path, backend="mlx-replay", max_num_batched_tokens=144) as llm:
        engine = llm.engine
        prompt = fixed_input(llm.tokenizer, 512)
        run(engine, [prompt], 8)
        samples = []
        for i in range(args.rounds):
            # Change the last ID. Reuse 384, never the old fourth block.
            row = prompt[:-1] + [100 + i]
            with LLMEngine(engine.model, enable_prefix_caching=False) as control:
                order = [("replay", engine), ("cold", control)]
                result = {k: run(e, [row], 16) for k, e in (order if i % 2 else reversed(order))}
                if (
                    result["cold"]["ids"] != result["replay"]["ids"]
                    or result["replay"]["prefix_tokens"] != 384
                ):
                    raise AssertionError("Cache hit changed the answer or skipped the wrong block")
                samples.append(result)
        rows = [prompt[:126], prompt[6:131]]
        with LLMEngine(engine.model, max_num_batched_tokens=256, max_blocks=2) as tight:
            forced = run(tight, rows, 8)
        with LLMEngine(engine.model, max_num_batched_tokens=256) as relaxed:
            base = run(relaxed, rows, 8)
        if forced["ids"] != base["ids"] or not forced["preemptions"] or base["preemptions"]:
            raise AssertionError("Preemption was not exercised cleanly")
        ttft = {name: median(r[name]["ttft_ms"] for r in samples) for name in samples[0]}
        report = dict(
            revision=engine.model.revision, ttft_ms=ttft, forced=forced, base=base, samples=samples
        )
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(ttft, "preemptions", forced["preemptions"])


if __name__ == "__main__":
    main()
