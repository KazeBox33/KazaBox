"""KazeTier: isolated memory, I/O, output and latency comparisons on an Apple Silicon Mac."""

import argparse
import ctypes
import json
import os
import platform
import resource
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
import psutil

from benchmarks.common import fixed_input, swap_pages
from benchmarks.local_tasks import TASKS
from benchmarks.qwen4 import QUESTIONS, isolated, summarize
from benchmarks.qwen4_parity import compare_case
from kazebox import snapshot
from kazebox.cli import encode
from kazebox.engine import generate
from kazebox.memory.policy import Heat, plan_cache
from kazebox.models.qwen4 import Qwen4


def process_io(pid=None):
    # Darwin sys/resource.h rusage_info_v4: UUID (16 bytes) then 35 uint64s.
    # Count process-attributed disk reads separately from expert payload and whole-device I/O.
    sample = (ctypes.c_uint64 * 37)()
    proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if proc.proc_pid_rusage(os.getpid() if pid is None else pid, 4, ctypes.byref(sample)):
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return sample[18], sample[30]


def replay(trace, widths, slots, *, clipped=False):
    """Replay one union of expert IDs per layer per step, not raw top-k multiplicity."""
    policies = [Heat(256, n) for n in slots]
    stats = {kind: dict(requested=0, hits=0) for kind in ("prefill", "decode")}
    for kind, step in trace:
        for width, policy, ids in zip(widths, policies, step, strict=True):
            keys, counts = np.unique(ids, return_counts=True)
            hits = len(policy.resident.intersection(keys.tolist()))
            policy.resident = policy.observe(keys, counts, None if clipped else np.asarray(ids))
            stats[kind]["requested"] += len(keys) * width
            stats[kind]["hits"] += hits * width
    for row in stats.values():
        row["hit_rate"] = row["hits"] / max(1, row["requested"])
    return stats


def record_routes(net, ids, tokens, budgets, chunk):
    trace = []
    with net.create_kv_cache() as state:
        chunks = []
        span = net.span_size(chunk)
        for i in range(0, len(ids), chunk):
            routes = []
            scores = net.forward(ids[i : i + chunk], state=state, routes=routes)
            state.evaluate(scores)
            chunks.append(np.stack([np.asarray(a) for a in routes]))
            if (i + chunk) % span == 0 or i + chunk >= len(ids):
                trace.append(("prefill", np.concatenate(chunks, axis=2)))
                chunks.clear()
        for token in tokens[:-1]:
            routes = []
            scores = net.forward([token], state=state, routes=routes)
            state.evaluate(scores)
            trace.append(("decode", np.stack([np.asarray(a) for a in routes])))
    if net.tier is not None:
        widths = [store.width for store in net.tier.stores]
    else:
        widths = [
            sum(t.nbytes for w in layer.moe.matrices for t in (w.packed, w.scales, w.biases))
            // net.shape.experts
            for layer in net.layers
        ]
    return replay_budgets(trace, widths, budgets)


def replay_budgets(trace, widths, budgets):
    simulations = {}
    for mib in budgets:
        plan = plan_cache(
            widths, 256, mib << 20, total=24 << 30, available=24 << 30, sessions=0, workspace=0
        )
        simulations[mib] = replay(trace, widths, plan.slots)
        simulations[mib]["clipped_decode"] = replay(trace, widths, plan.slots, clipped=True)[
            "decode"
        ]
    return simulations


def measure(
    net, ids, count, *, stop=False, lookup=0, chunk=None, prefix_cache=None, mtp=None, mtp_depth=1
):
    def reading():
        return net.tier.metrics() if net.tier is not None else {}

    before = reading()
    io0, _ = process_io()
    disk0 = psutil.disk_io_counters().read_bytes
    first = None

    def token(_):
        nonlocal first
        if first is None:
            first = reading()

    output = generate(
        net,
        ids,
        count,
        on_token=token,
        stop_on_eos=stop,
        lookup_window=lookup,
        chunk_size=chunk,
        prefix_cache=prefix_cache,
        mtp=mtp,
        mtp_depth=mtp_depth,
    )
    elapsed = output.ttft + sum(output.intervals)
    io1, footprint = process_io()
    finish = reading()
    if first is None:
        first = finish

    def delta(start, end):
        fields = {
            k: end[k] - start[k]
            for k in start
            if k not in ("capacity_bytes", "limit_bytes", "cache_bytes")
        }
        if fields:
            fields["hit_rate"] = fields["hit_bytes"] / max(1, fields["requested_bytes"])
            fields["prefetch_precision"] = fields["useful_bytes"] / max(1, fields["prefetch_bytes"])
            fields["read_bytes"] = fields["demand_bytes"] + fields["prefetch_bytes"]
            assert (
                fields["demand_bytes"] + fields["useful_bytes"] + fields["hit_bytes"]
                == fields["requested_bytes"]
            )
        return fields

    return dict(
        prompt_tokens=len(ids),
        output_ids=output.tokens,
        finish=output.finish_reason,
        seconds=elapsed,
        ttft_ms=output.ttft * 1000,
        prefill_tps=len(ids) / output.ttft,
        draft=output.draft,
        prefix=output.prefix,
        decode_tps=output.decode_tps,
        end_to_end_tps=len(output.tokens) / elapsed,
        intervals_ms=[1000 * t for t in output.intervals],
        prefill=delta(before, first),
        decode=delta(first, finish),
        process_disk_read=io1 - io0,
        system_disk_read=psutil.disk_io_counters().read_bytes - disk0,
        peak_footprint=footprint,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_mlx=mx.get_peak_memory(),
        cache_bytes=finish.get("cache_bytes"),
        capacity_bytes=finish.get("capacity_bytes"),
    )


def worker(path, name, spec):
    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    mx.set_cache_limit(256 << 20)
    tok = snapshot.tokenizer(path)
    starts = swap_pages()
    start_reads, _ = process_io()
    start = perf_counter()
    cache = None if name == "resident" else int(name.split("-")[0])
    with Qwen4.load(
        path,
        stable=spec["stable"],
        expert_cache_mib=cache,
        max_context=spec["context"],
        expert_prefetch=name.endswith("-ahead"),
    ) as net:
        load_s = perf_counter() - start
        data = dict(
            backend=name,
            load_s=load_s,
            load_bytes=process_io()[0] - start_reads,
            active_after_load=mx.get_active_memory(),
            device=mx.device_info()["device_name"],
            mlx=mx.__version__,
            page_size=os.sysconf("SC_PAGE_SIZE"),
            checks=[],
            runs=[],
        )
        ids = spec["inputs"][0]
        chunk = spec["chunk"]
        data["cold"] = measure(net, ids, spec["tokens"], chunk=chunk)
        data["peak_load_and_first"] = mx.get_peak_memory()
        for prompt, (_, expected) in zip(spec["questions"], QUESTIONS, strict=True):
            answer = measure(net, prompt, 32, stop=True, chunk=chunk)
            text = tok.decode(list(answer["output_ids"])).strip()
            data["checks"].append(
                dict(text=text, expected=expected, exact=text == expected, stop=answer["finish"])
            )
        if spec.get("tasks"):
            data["tasks"] = []
            for task in TASKS:
                prompt = encode(tok, task.prompt, model_id=snapshot.QWEN4)
                reply = measure(net, prompt, 48, stop=True, chunk=chunk)
                data["tasks"].append(task.assess(tok.decode(list(reply["output_ids"]))))
        for row in spec["inputs"]:
            measure(net, row, 4, chunk=chunk)
        window = spec.get("lookup", 0)
        if window:
            data["lookup"] = []
            for row in spec["inputs"]:
                measure(net, row, min(32, spec["tokens"]), lookup=window, chunk=chunk)
        mx.synchronize()
        before = swap_pages()
        mx.reset_peak_memory()
        for r in range(spec["rounds"]):
            inputs = spec["inputs"]
            offset = r % len(inputs)
            for row in inputs[offset:] + inputs[:offset]:
                order = [0, window] if window else [0]
                if r % 2:
                    order.reverse()
                runs = {w: measure(net, row, spec["tokens"], lookup=w, chunk=chunk) for w in order}
                result = runs[0]
                if window:
                    trial = runs[window]
                    if trial["output_ids"] != result["output_ids"]:
                        raise AssertionError("Lookup differs from sequential decode")
                    data["lookup"].append(dict(round=r, **trial))
                    print(
                        f"lookup {window} {len(row)}+{spec['tokens']}: {trial['decode_tps']:.2f} tok/s, "
                        f"{trial['draft']}",
                        file=sys.stderr,
                        flush=True,
                    )
                data["runs"].append(dict(round=r, **result))
                print(
                    f"{name} {len(row)}+{spec['tokens']} round {r + 1}: {result['ttft_ms']:.1f} ms, "
                    f"{result['decode_tps']:.2f} decode tok/s, {result['process_disk_read'] / 2**30:.2f} GiB read",
                    file=sys.stderr,
                    flush=True,
                )
        end = swap_pages()
        data["swap_pages"] = {k: end[k] - before[k] for k in end}
        data["swap_including_load"] = {k: end[k] - starts[k] for k in end}
        if spec["parity"]:
            data["parity"] = {
                str(n): compare_case(net, False, ids[:n], 2) for n in (7, 36, len(ids))
            }
        if spec["replay"] and name == spec["modes"][0]:
            data["replay"] = {
                str(len(row)): record_routes(
                    net,
                    row,
                    next(r["output_ids"] for r in data["runs"] if r["prompt_tokens"] == len(row)),
                    spec["replay"],
                    chunk,
                )
                for row in spec["inputs"]
            }
        return data


def report_rows(result):
    rows = summarize(result["runs"])
    for row in rows:
        runs = [r for r in result["runs"] if r["prompt_tokens"] == row["prompt_tokens"]]
        for key in (
            "capacity_bytes",
            "process_disk_read",
            "peak_footprint",
            "peak_mlx",
            "peak_rss",
        ):
            if runs[0][key] is not None:
                reduce = max if key.startswith("peak_") else median
                row[key] = reduce(r[key] for r in runs)
        if runs[0]["decode"]:
            for phase in ("prefill", "decode"):
                for short, field in (
                    ("hit", "hit_rate"),
                    ("wait_s", "wait_seconds"),
                    ("precision", "prefetch_precision"),
                    ("read_bytes", "read_bytes"),
                ):
                    row[f"{phase}_{short}"] = median(r[phase][field] for r in runs)
        if runs[0]["draft"] is not None:
            row["accepted"] = sum(r["draft"]["accepted"] for r in runs)
            row["offered"] = sum(r["draft"]["offered"] for r in runs)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=snapshot.QWEN4)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--modes", nargs="+", help="resident, 0, 4096, 4096-ahead, ...")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument(
        "--chunk", type=int, default=128, help="Computation chunk, independent of the storage span"
    )
    parser.add_argument("--stable", action="store_true")
    parser.add_argument(
        "--lookup-window",
        type=int,
        choices=(0, 2, 3, 4, 5, 6, 7, 8),
        default=0,
        help="Alternate with verified prompt lookup on the same weights",
    )
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--check-tasks", action="store_true")
    parser.add_argument("--replay", type=int, nargs="+", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.model, args.worker, json.load(sys.stdin))))
        return
    path = snapshot.resolve(args.model)
    if not snapshot.is_qwen4(path):
        parser.error("Requires Qwen4")
    if args.stable and args.lookup_window:
        parser.error("Lookup requires native decode")
    if not 1 <= args.chunk <= 256:
        parser.error("Use --chunk 1..256")
    modes = args.modes or (
        ["2048", "4096", "4096-ahead"]
        if snapshot.is_w4(path)
        else ["resident", "4096", "4096-ahead"]
    )
    context = max(4096, max(args.lengths) + args.tokens)
    if (snapshot.is_w4(path) or context > 4096) and "resident" in modes:
        parser.error("The 4-bit preset and long contexts require a bounded expert cache")
    if any(m != "resident" and not m.removesuffix("-ahead").isdecimal() for m in modes):
        parser.error("Use resident or a nonnegative MiB budget with optional -ahead")
    if args.rounds < 1 or args.tokens < 2 or min(args.lengths) < 37 or context > Qwen4.max_context:
        parser.error(
            f"Use positive rounds, at least 37 input and 2 output tokens, at most {Qwen4.max_context} total"
        )
    if len(set(modes)) != len(modes) or len(set(args.lengths)) != len(args.lengths):
        parser.error("Use unique modes and lengths")
    if any(n < 0 for n in args.replay):
        parser.error("Replay sizes must be nonnegative")
    snapshot.verify(path)
    tok = snapshot.tokenizer(path)
    spec = dict(
        inputs=[fixed_input(tok, n) for n in args.lengths],
        rounds=args.rounds,
        questions=[encode(tok, q, model_id=snapshot.QWEN4) for q, _ in QUESTIONS],
        tokens=args.tokens,
        stable=args.stable,
        parity=args.parity,
        replay=args.replay,
        modes=modes,
        context=context,
        lookup=args.lookup_window,
        tasks=args.check_tasks,
        chunk=args.chunk,
    )
    repo, revision, _ = snapshot.checkpoint(path)
    report = dict(
        repo=repo,
        revision=revision,
        macos=platform.mac_ver()[0],
        memory=psutil.virtual_memory().total,
        spec=spec,
        results=[],
        summary={},
    )
    for mode in modes:
        result = isolated("benchmarks.tiering", sys.executable, path, mode, spec)
        report["results"].append(result)
        control = report["results"][0]
        result["same_tokens"] = all(
            r["output_ids"] == ref["output_ids"]
            for r, ref in zip(
                [result["cold"], *result["runs"]], [control["cold"], *control["runs"]], strict=True
            )
        )
        report["summary"][mode] = report_rows(result)
        if args.lookup_window:
            report["summary"][mode + "-lookup"] = report_rows({"runs": result["lookup"]})
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        if not result["same_tokens"] or any(
            result.get(k) != control.get(k) for k in ("checks", "parity", "tasks")
        ):
            raise AssertionError("Output differs from " + modes[0] + " in " + mode)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
