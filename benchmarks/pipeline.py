"""Paired Qwen4 trials. One loaded target, alternating order, identical prompt IDs."""

import argparse
import json
from copy import copy
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.common import fixed_input, swap_pages
from benchmarks.dialogue import PROMPTS, summary
from benchmarks.tiering import measure
from kazebox import snapshot
from kazebox.cli import encode
from kazebox.models.qwen4 import Qwen4, projections

HOLDOUT = {
    "queue": "用一个具体的例子比较吞吐量与端到端延迟，解释为什么排队也要算进延迟。",
    "sql": "Write SQL to find the two highest paid employees per department, including ties. Explain the window function.",
    "cache": "给读多写少的服务设计缓存更新策略。举一个读取过期数据的时间线，并说明如何验证修复。",
    "merge": "Implement a lazy Python merge of two sorted iterators. Include a test with duplicate values.",
    "explain": "Explain how a database index helps reads but can slow writes, in four sentences.",
    "rust": "用 Rust 写一个函数，返回字符串列表里最长字符串的引用。解释生命周期标注。",
}


def clear_residency(tier):
    if tier is not None:
        for cache, policy in zip(tier.cache, tier.policy, strict=True):
            cache.clear()
            policy.resident.clear()
            policy.heat.fill(0)


def summarize(rows):
    result = summary(rows)
    intervals = [t for r in rows for t in r["intervals_ms"]]
    result["p95_gap_ms"] = float(np.percentile(intervals, 95)) if intervals else None
    result["median_prefill_tps"] = median(r["prompt_tokens"] * 1000 / r["ttft_ms"] for r in rows)
    if rows[0]["decode"]:
        for k in (
            "demand_bytes",
            "wait_seconds",
            "overlap_layers",
            "overlap_hot",
            "overlap_bytes",
            "overlap_submit_seconds",
        ):
            result[k] = sum(r["decode"][k] for r in rows)
    if rows[0]["draft"]:
        for k in rows[0]["draft"]:
            result[k] = sum(r["draft"][k] for r in rows)
    return result


def trial(net, ids, mode, args, head):
    clear_residency(net.tier)
    combined = mode in ("joint", "joint-mtp0")
    mtp = "mtp" in mode
    if mode == "full-mtp0":
        # Share the prediction weights, not the approximate draft-only vocabulary index.
        head = copy(head)
        head.index = None
    if net.tier is not None:
        net.tier.overlap = combined or mode == "overlap"
        for store in net.tier.stores:
            store.read_lanes = int(mode[-1]) if mode.startswith("lanes") else 4 if combined else 1
    with patch.multiple(
        projections, ROUTED=mode not in ("base", "dense"), DENSE=mode not in ("base", "gather")
    ):
        return measure(
            net,
            ids,
            args.tokens,
            stop=not args.length,
            lookup=8 if mode == "lookup" else 0,
            mtp=head if mtp else None,
            mtp_depth=int(mode[-1]) if mtp else 1,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=snapshot.QWEN4)
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument(
        "--length", type=int, help="Use a fixed prompt size instead of natural stops"
    )
    parser.add_argument("--stable", action="store_true")
    parser.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    parser.add_argument(
        "--holdout", action="store_true", help="Use six other questions and coding prompts"
    )
    parser.add_argument("--mtp-dir", type=Path, default=Path("artifacts/strata-compact"))
    parser.add_argument("--full-head", action="store_true", help="Disable MTP vocabulary screening")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "base",
            "gather",
            "dense",
            "both",
            "overlap",
            "lookup",
            "mtp0",
            "mtp1",
            "mtp2",
            "mtp3",
            "lanes2",
            "lanes4",
            "joint",
            "joint-mtp0",
            "full-mtp0",
        ],
        default=["base", "both"],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.full_head and "full-mtp0" in args.modes:
        parser.error("Use either --full-head for all MTP modes or full-mtp0 as a paired control")
    if not projections.ROUTED or not projections.DENSE:
        parser.error("Use the validated M5 and MLX build")
    if args.rounds < 1 or args.tokens < 2 or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive rounds, at least two tokens and distinct modes")
    if args.length is not None and (
        args.holdout or args.length < 37 or args.length + args.tokens > 4096
    ):
        parser.error(
            "Use a fixed prompt of 37+ tokens within the 4096-token limit, without --holdout"
        )
    root = snapshot.resolve(args.model)
    if not snapshot.is_qwen4(root):
        parser.error("Use a Qwen4 model")
    snapshot.verify(root)
    tokenizer = snapshot.tokenizer(root)
    questions = HOLDOUT if args.holdout else {k: PROMPTS[k] for k in args.prompts}
    prompts = (
        {str(args.length): fixed_input(tokenizer, args.length)}
        if args.length
        else {k: encode(tokenizer, q, model_id=snapshot.QWEN4) for k, q in questions.items()}
    )
    mx.set_cache_limit(256 << 20)
    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    runs = {mode: [] for mode in args.modes}
    head = None
    setup = {}
    if any("mtp" in mode for mode in runs):
        if args.stable:
            parser.error("MTP requires native mode")
        from kazebox.models.qwen4.mtp import MTP

        before = mx.get_active_memory()
        start = perf_counter()
        head = MTP(args.mtp_dir)
        setup["head_seconds"] = perf_counter() - start
        setup["head_bytes"] = mx.get_active_memory() - before
    load = perf_counter()
    with Qwen4.load(root, stable=args.stable, expert_cache_mib=args.cache_mib) as net:
        setup["target_seconds"] = perf_counter() - load
        if {"overlap", "joint", "joint-mtp0", "lanes2", "lanes4"}.intersection(
            runs
        ) and not net.tier:
            parser.error("Disk overlap requires a tiered model")
        if "lookup" in runs and net.stable:
            parser.error("lookup needs native mode")
        report = dict(
            device=mx.device_info()["device_name"],
            mlx=mx.__version__,
            revision=net.revision,
            backend=net.backend,
            cache_bytes=net.tier.budget.capacity if net.tier else None,
            prompts=prompts,
            tokens=args.tokens,
            full_head=args.full_head,
            setup=setup,
            runs=runs,
        )
        if head is not None and not args.full_head:
            before = mx.get_active_memory()
            start = perf_counter()
            head.prepare(net)
            setup["index_seconds"] = perf_counter() - start
            setup["index_bytes"] = mx.get_active_memory() - before
        for mode in runs:
            trial(net, next(iter(prompts.values())), mode, args, head)
        before = swap_pages()
        reference = {}
        for r in range(args.rounds):
            for i, (key, ids) in enumerate(prompts.items()):
                order = list(runs)
                shift = (r + i) % len(order)
                order = order[shift:] + order[:shift]
                for mode in order:
                    row = trial(net, ids, mode, args, head)
                    if row["output_ids"] != reference.setdefault(key, row["output_ids"]):
                        raise AssertionError(f"{mode} diverged on {key}")
                    runs[mode].append(dict(round=r, name=key, **row))
                    print(
                        r,
                        key,
                        mode,
                        round(row["ttft_ms"]),
                        round(row["decode_tps"] or 0, 2),
                        flush=True,
                    )
                report.update(
                    summary={k: summarize(v) for k, v in runs.items()},
                    verified_pairs=sum(map(len, runs.values())) - len(reference),
                    swap_pages={k: v - before[k] for k, v in swap_pages().items()},
                )
                args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
