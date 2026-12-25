"""Compare two loopback Qwen4 servers on identical natural-stop chat workloads."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median

from benchmarks.common import swap_pages
from benchmarks.dialogue import PROMPTS
from benchmarks.pipeline import HOLDOUT
from benchmarks.serving import HYBRID_CONTEXT, HYBRID_LIMITS, compare_text, measure, server
from kazebox import snapshot
from kazebox.cli import encode


def consistency(results):
    """Compare each response with the same engine and prompt run alone in that round."""
    solo = {}
    for row in results:
        if row["concurrency"] == 1:
            solo[row["backend"], row["round"], row["case"]] = row["requests"][0]["text_sha256"]
    scores = {}
    for row in results:
        if row["concurrency"] == 1:
            continue
        for name, request in zip(row["case"].split("/"), row["requests"], strict=True):
            expected = solo[row["backend"], row["round"], name]
            score = scores.setdefault(row["backend"], dict(matched=0, total=0))
            score["matched"] += int(request["text_sha256"] == expected)
            score["total"] += 1
    return scores


def summarize(results):
    for group in dict.fromkeys((r["backend"], r["concurrency"]) for r in results):
        runs = [r for r in results if (r["backend"], r["concurrency"]) == group]
        rows = [q for r in runs for q in r["requests"]]
        seconds = sum(r["seconds"] for r in runs)
        tokens = sum(q["output_tokens"] for q in rows)
        gaps = [q["tpot_ms"] for q in rows if q["tpot_ms"] is not None]
        yield dict(
            backend=group[0],
            concurrency=group[1],
            requests=len(rows),
            tokens=tokens,
            tps=tokens / seconds,
            ttft_ms=median(q["ttft_ms"] for q in rows),
            worst_first_ms=max(q["first_ms"] for q in rows),
            tpot_ms=median(gaps) if gaps else None,
            overlap=max(r["peak_visible_streams"] for r in runs),
        )


async def run(args):
    path = snapshot.resolve(args.model)
    if not snapshot.is_qwen4(path) or snapshot.is_w4(path):
        raise ValueError("Use the resident Qwen4 mixed checkpoint")
    snapshot.verify(path)
    tok = snapshot.tokenizer(path)
    questions = HOLDOUT if args.holdout else PROMPTS
    prompts = {k: encode(tok, s, model_id=snapshot.QWEN4) for k, s in questions.items()}
    if args.rounds < 1 or not 2 <= args.tokens <= HYBRID_CONTEXT - max(map(len, prompts.values())):
        raise ValueError("Use positive rounds and 2+ output tokens within the HTTP context")
    names = list(prompts)
    backends = [args.backend, "vllm"]
    results = []
    report = dict(
        revision=snapshot.checkpoint(path)[1],
        limits=HYBRID_LIMITS,
        prompts=prompts,
        max_tokens=args.tokens,
        results=results,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for i in range(args.rounds):
        order = names[i % len(names) :] + names[: i % len(names)]
        # Only use complete batches, so each question is counted once per load.
        degrees = [n for n in (1, 2, 4) if len(order) % n == 0]
        if i % 2:
            degrees.reverse()
        for backend in backends if i % 2 == 0 else backends[::-1]:
            vllm = args.vllm if backend == "vllm" else None
            async with server(vllm, path, snapshot.QWEN4, backend) as client:
                # Both engines warm the same prompt shapes and two live sequences.
                for batch in ([names[0]], names[:2], names[2:4]):
                    await measure(client, [(prompts[k], 4) for k in batch], snapshot.QWEN4)
                start = swap_pages()
                for n in degrees:
                    for j in range(0, len(order), n):
                        keys = order[j : j + n]
                        jobs = [(prompts[k], args.tokens) for k in keys]
                        row = await measure(client, jobs, snapshot.QWEN4, natural_stop=True)
                        row.update(backend=backend, case="/".join(keys), concurrency=n, round=i)
                        results.append(row)
                        print(i, backend, keys, round(row["tps"], 2), flush=True)
                report.setdefault("swap", []).append(
                    dict(
                        backend=backend,
                        round=i,
                        pages={k: v - start[k] for k, v in swap_pages().items()},
                    )
                )
            report.update(
                summary=list(summarize(results)),
                text_vs_vllm=compare_text(results),
                same_as_solo=consistency(results),
            )
            args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=snapshot.QWEN4)
    parser.add_argument(
        "--backend", choices=["mlx-replay", "mlx-native", "mlx-hybrid"], default="mlx-replay"
    )
    parser.add_argument("--vllm", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--holdout", action="store_true", help="Six extra prompts, solo and pairs")
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--output", required=True, type=Path)
    asyncio.run(run(parser.parse_args()))
