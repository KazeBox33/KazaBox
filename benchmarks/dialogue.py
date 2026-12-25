"""Natural-stop, single-request chat. Identical prompts for KazeBox and Strata."""

import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import median

import mlx.core as mx

from benchmarks import strata, tiering
from benchmarks.common import swap_pages
from kazebox import snapshot
from kazebox.cli import encode
from kazebox.models.qwen4 import Qwen4

PROMPTS = {
    "concept": "用一个类比向第一次学大模型的同学解释，为什么生成下一个词时要用 KV cache？请用两三句话。",
    "code": "Find the bug and give a corrected Python implementation with a brief explanation:\n"
    "def add_job(name, jobs=[]):\n    jobs.append(name)\n    return jobs",
    "diagnosis": "我们把推理批次从 1 调到 8，每秒总输出增加了，但单用户首字等待更久。"
    "请给出两种可能原因和各自的验证方法。",
    "rewrite": "Rewrite the incident notes as a concise handover to the next engineer. "
    "Keep the timeline and what is still unknown. Notes: 09:05 queue built up; "
    "09:13 reverted new scheduler; 09:16 latency normal; trigger not confirmed.",
}


@asynccontextmanager
async def runner(args, root):
    if args.binary:
        async with strata.server(args) as child:

            async def run(ids, window):
                return await strata.measure(child, ids, args.tokens)

            yield run
    else:
        mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
        mx.set_cache_limit(256 << 20)
        with Qwen4.load(root, stable=False, expert_cache_mib=args.cache_mib) as model:

            async def run(ids, window):
                return tiering.measure(model, ids, args.tokens, stop=True, lookup=window)

            yield run


def summary(rows):
    # Throughput is weighted by actual duration, including early-stop requests.
    n = sum(len(r["output_ids"]) for r in rows)
    decode_s = sum(sum(row["intervals_ms"]) for row in rows) / 1000
    return dict(
        requests=len(rows),
        tokens=n,
        mean_output=n / len(rows),
        ttft_ms=median(r["ttft_ms"] for r in rows),
        decode_tps=(n - len(rows)) / decode_s if decode_s else None,
        end_to_end_tps=n / sum(r["seconds"] for r in rows),
        stops=sum(r["finish"] in ("stop", "eos") for r in rows),
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=snapshot.QWEN4)
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--binary", type=Path, help="Run Strata instead of KazeBox")
    parser.add_argument(
        "--strata-mtp",
        action="store_true",
        help="Use Strata's native Metal MTP pack (requires --binary and --window 0)",
    )
    parser.add_argument("--weights", type=Path, default=Path("artifacts/strata-compact"))
    parser.add_argument("--pack", type=Path, default=Path("artifacts/p4-strata-tmp"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--window", type=int, choices=[0, 4, 8], default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.strata_mtp and (not args.binary or args.window):
        parser.error("--strata-mtp requires --binary without suffix lookup (--window 0)")
    if args.rounds < 1 or not 2 <= args.tokens <= 2048:
        parser.error("Use positive rounds and 2..2048 output tokens")
    args.context = 4096
    args.suffix = 3 if args.window else 0
    if args.binary:
        root = None
        tok = strata.tokenizer(args.weights)
    else:
        root = snapshot.resolve(args.model)
        if not snapshot.is_qwen4(root):
            parser.error("Expected Qwen4")
        snapshot.verify(root)
        tok = snapshot.tokenizer(root)
    prompts = {name: encode(tok, q, model_id=snapshot.QWEN4) for name, q in PROMPTS.items()}
    modes = [args.window] if args.binary or not args.window else [0, args.window]
    runs = {str(w): [] for w in modes}
    async with runner(args, root) as run:
        for w in modes:
            await run(next(iter(prompts.values())), w)
        before = swap_pages()
        keys = list(prompts)
        for r in range(args.rounds):
            for i, key in enumerate(keys[r % len(keys) :] + keys[: r % len(keys)]):
                expected = None
                for w in modes if (i + r) % 2 == 0 else modes[::-1]:
                    row = await run(prompts[key], w)
                    if expected is not None and expected != row["output_ids"]:
                        raise AssertionError(f"Lookup changed the answer to {key}")
                    expected = row["output_ids"]
                    runs[str(w)].append(
                        dict(**row, question=key, round=r, text=tok.decode(list(expected)))
                    )
                    print(r, key, w, len(expected), round(row["seconds"], 2), flush=True)
        swap = {k: v - before[k] for k, v in swap_pages().items()}
    result = dict(
        model="strata-compact" if args.binary else snapshot.checkpoint(root)[0],
        strata_mtp=args.strata_mtp,
        messages=PROMPTS,
        prompts=prompts,
        token_limit=args.tokens,
        swap_pages=swap,
        runs=runs,
        summary={k: summary(v) for k, v in runs.items()},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    asyncio.run(main())
