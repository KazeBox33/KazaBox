"""W4 placement: compare logical bytes by replay or time a separate paired trial."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.common import fixed_input, swap_pages
from benchmarks.dialogue import PROMPTS
from benchmarks.dialogue import summary as rates
from benchmarks.local_tasks import TASKS
from benchmarks.tiering import measure, replay_budgets
from kazebox import snapshot
from kazebox.cli import encode
from kazebox.memory.policy import Heat
from kazebox.models.qwen4 import Qwen4


def capture(model, prompt, steps):
    """Tap the actual routed IDs before compaction. No extra model calls for replay."""
    rows = []
    fetch = model.tier.fetch

    def record(layer, ids, guess=None, **kwargs):
        if layer != len(rows) % model.shape.layers:
            raise AssertionError("Unexpected layer order")
        selected = fetch(layer, ids, guess, **kwargs)
        rows.append(np.asarray(ids).astype(np.uint8))
        return selected

    # All inputs fit one storage span. The first generated token comes from prefill.
    with patch.object(model.tier, "fetch", record):
        run = measure(model, prompt, steps + 1)
    layers = model.shape.layers
    if len(rows) != (steps + 1) * layers:
        raise AssertionError("Expected one prefill span and a fixed number of decode steps")
    trace = [("prefill", rows[:layers])]
    trace.extend(("decode", rows[i : i + layers]) for i in range(layers, len(rows), layers))
    return trace, run["output_ids"]


def paired(net, prompts, steps, rounds):
    """Reset logical residency, not the OS page cache. Alternate who goes first."""
    tier = net.tier
    observe = Heat.observe
    measure(net, next(iter(prompts.values())), 4)
    start = swap_pages()
    runs = {"clipped": [], "recent": []}
    for r in range(rounds):
        for i, (name, prompt) in enumerate(prompts.items()):
            expected = None
            order = list(runs) if (r + i) % 2 == 0 else list(reversed(runs))
            for mode in order:
                for cache, policy in zip(tier.cache, tier.policy, strict=True):
                    cache.clear()
                    policy.resident.clear()
                    policy.heat.fill(0)

                def update(layer, ids, counts, routes, active=mode):
                    return observe(layer, ids, counts, routes if active == "recent" else None)

                with patch.object(Heat, "observe", update):
                    row = measure(net, prompt, steps + 1)
                if expected is not None and expected != row["output_ids"]:
                    raise AssertionError(f"Placement changed output for {name}")
                expected = row["output_ids"]
                runs[mode].append(dict(round=r, name=name, first=mode == order[0], **row))
                print(r, name, mode, round(row["decode_tps"], 2), flush=True)
    summaries = {}
    for mode, rows in runs.items():
        summaries[mode] = dict(
            **rates(rows),
            demand_bytes=sum(row["decode"]["demand_bytes"] for row in rows),
            wait_s=sum(row["decode"]["wait_seconds"] for row in rows),
        )
    return dict(
        revision=net.revision,
        steps=steps,
        runs=runs,
        summary=summaries,
        swap_pages={key: v - start[key] for key, v in swap_pages().items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", action="store_true", help="Use the 18 short task prompts")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--cache-mib", type=int, default=4096)
    parser.add_argument(
        "--paired",
        type=int,
        default=0,
        help="Time both policies for N even rounds instead of replay",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1024:
        parser.error("Use 1..1024 decode steps")
    if args.paired < 0 or args.paired % 2:
        parser.error("Use an even number of paired rounds")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    path = snapshot.resolve(snapshot.QWEN4_W4)
    snapshot.verify(path)
    tok = snapshot.tokenizer(path)
    texts = {str(i): t.prompt for i, t in enumerate(TASKS)} if args.tasks else PROMPTS
    prompts = {k: encode(tok, v, model_id=snapshot.QWEN4) for k, v in texts.items()}
    if not args.tasks:
        prompts.update({str(n): fixed_input(tok, n) for n in (128, 512, 2048)})
    mx.set_cache_limit(256 << 20)
    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    budgets = (1024, 2048, 4096, 6144)
    results = {}
    with Qwen4.load(path, stable=False, expert_cache_mib=args.cache_mib) as net:
        if args.paired:
            report = paired(net, prompts, args.steps, args.paired)
            args.output.write_text(json.dumps(report, indent=2))
            print(json.dumps(report["summary"], indent=2))
            return
        widths = [s.width for s in net.tier.stores]
        for name, prompt in prompts.items():
            trace, ids = capture(net, prompt, args.steps)
            # Each policy starts empty on each prompt, irrespective of physical residency.
            rows = replay_budgets(trace, widths, budgets)
            results[name] = dict(prompt=prompt, tokens=ids, replay=rows)
            print(name, len(prompt), "tokens", flush=True)
    summary = {}
    for n in budgets:
        reads = {}
        for key in ("clipped_decode", "decode"):
            metrics = [r["replay"][n][key] for r in results.values()]
            reads[key] = sum(m["requested"] - m["hits"] for m in metrics)
        summary[n] = reads
    report = dict(revision=net.revision, steps=args.steps, results=results, miss_bytes=summary)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
