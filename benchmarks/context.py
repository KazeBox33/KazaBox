"""One cold-context request at a time: full-length generation or deterministic retrieval."""

import argparse
import hashlib
import json
import os
import random
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.common import fixed_input, swap_pages
from benchmarks.local_tasks import Task
from benchmarks.tiering import measure, process_io
from kazebox import snapshot
from kazebox.engine import greedy_token
from kazebox.models.qwen4 import Qwen4, sparse
from kazebox.prompts import chat_prompt


def needle(tokenizer, length, depth, seed):
    """Insert exactly one random value in a reproducible log, away from the question."""
    rng = random.Random(seed)
    value = f"{rng.randrange(100000, 1000000)}"
    query = (
        "Read the deployment log.\n<records>\n</records>\n"
        "What is the six-digit value of the unique KAZEBOX_MARKER record? "
        "Output only those six digits without any formatting."
    )
    chat = chat_prompt([{"role": "user", "content": query}], model_id=snapshot.QWEN4)
    before, after = chat.split("<records>")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    head, tail = encode(before), encode(after)
    key = encode(f"\nKAZEBOX_MARKER value={value}\n")
    count = length - len(head) - len(key) - len(tail)
    if count < 16 or not 0 <= depth <= 100:
        raise ValueError("Prompt too short or invalid insertion depth")
    records = []
    while len(records) < count:
        record = f"job {rng.randrange(10000)} region={rng.choice(('east', 'west', 'south'))} status=ok latency={rng.randrange(100)}ms\n"
        records.extend(encode(record))
    offset = count * depth // 100
    prompt = head + records[:offset] + key + records[offset:count] + tail
    return prompt, value, len(head) + offset


@contextmanager
def guard_spans(model, initial, limit_mib):
    """Optional, coarse whole-system guard. Not a bound on any single span."""
    if limit_mib is None:
        yield
        return
    page = os.sysconf("SC_PAGE_SIZE")
    span = model._prefill_span

    def check():
        written = (swap_pages()["Swapouts"] - initial["Swapouts"]) * page
        if written > limit_mib << 20:
            raise RuntimeError(f"System swap-outs exceeded {limit_mib} MiB; stopping benchmark")

    def measured(*args):
        start = perf_counter()
        result = span(*args)
        check()
        print(
            f"prefill: {sum(map(len, args[0]))} tokens in {perf_counter() - start:.1f}s", flush=True
        )
        return result

    check()
    with patch.object(model, "_prefill_span", measured):
        yield
    check()


def replay_decode(net, prompt, count, rounds):
    """Warm both paths, then alternate them from one immutable model checkpoint."""
    runs = []
    with net.create_kv_cache() as state:
        start = perf_counter()
        token = greedy_token(net.prefill(prompt, state, net.chunk_size)).item()
        base = state.snapshot()
        ttft = perf_counter() - start
        reference = None
        for r in range(rounds + 1):
            for fast in (True, False) if r % 2 == 0 else (False, True):
                state.restore(base)
                ids, scores = [token], []
                before = net.tier.metrics()
                with patch.object(sparse, "SUPPORTED", fast):
                    start = perf_counter()
                    for _ in range(count - 1):
                        logits = net.forward([ids[-1]], state=state)
                        ids.append(greedy_token(logits).item())
                        scores.append(logits)
                    state.evaluate()
                    elapsed = perf_counter() - start
                after = net.tier.metrics()
                if reference is None:
                    reference = scores
                else:
                    equal = [mx.array_equal(a, b) for a, b in zip(scores, reference, strict=True)]
                    mx.eval(equal)
                    if failed := [i for i, x in enumerate(equal) if not x.item()]:
                        raise AssertionError(f"Decode logits differ at {failed}")
                runs.append(
                    dict(
                        round=r,
                        fast=fast,
                        tps=(count - 1) / elapsed,
                        wait_s=after["wait_seconds"] - before["wait_seconds"],
                    )
                )
    summary = {
        name: median(row["tps"] for row in runs if row["round"] and row["fast"] == fast)
        for name, fast in (("masked", False), ("indexed", True))
    }
    return dict(
        prompt_tokens=len(prompt),
        ttft_ms=1000 * ttft,
        runs=runs,
        warm_tps=summary,
        peak_footprint=process_io()[1],
        peak_mlx=mx.get_peak_memory(),
        capacity_bytes=net.tier.budget.capacity,
        output_ids=ids,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=snapshot.QWEN4_W4)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument(
        "--max-swap-mib", type=int, help="Stop between spans if system swap-outs exceed this delta"
    )
    parser.add_argument(
        "--compare-decode",
        type=int,
        default=0,
        help="Alternate sparse/masked decode for N rounds after one warmup each",
    )
    parser.add_argument(
        "--depth", type=int, help="Test retrieval at this %% of the log instead of fixed code"
    )
    parser.add_argument("--seed", type=int, default=733)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    length = args.context - args.tokens
    if args.max_swap_mib is not None and args.max_swap_mib < 0:
        parser.error("Use nonnegative --max-swap-mib")
    if not 128 <= length or args.tokens < 2 or args.context > Qwen4.max_context:
        parser.error(f"Need >=128 prompt and >=2 output tokens, total <= {Qwen4.max_context}")
    if args.compare_decode and (
        not sparse.SUPPORTED
        or length < 4096
        or args.depth is not None
        or args.tokens > 128
        or args.compare_decode < 1
    ):
        parser.error("Decode replay requires M5, >=4096 input, <=128 output and no --depth")
    root = snapshot.resolve(args.model)
    if not snapshot.is_qwen4(root):
        parser.error("Requires Qwen4")
    snapshot.verify(root)
    tok = snapshot.tokenizer(root)
    key = offset = None
    if args.depth is None:
        prompt = fixed_input(tok, length)
    else:
        prompt, key, offset = needle(tok, length, args.depth, args.seed)
    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    mx.set_cache_limit(256 << 20)
    initial = swap_pages()
    with Qwen4.load(
        root, stable=False, max_context=args.context, expert_cache_mib=args.cache_mib
    ) as model:
        with guard_spans(model, initial, args.max_swap_mib):
            if args.compare_decode:
                row = replay_decode(model, prompt, args.tokens, args.compare_decode)
            else:
                row = measure(model, prompt, args.tokens, stop=key is not None)
        answer = tok.decode(list(row["output_ids"])).strip()
        row.update(
            context=args.context,
            revision=model.revision,
            device=mx.device_info()["device_name"],
            answer=answer,
            seed=args.seed,
            page_size=os.sysconf("SC_PAGE_SIZE"),
            max_swap_mib=args.max_swap_mib,
            depth=args.depth,
            insert_at=offset,
            input_sha256=hashlib.sha256(np.asarray(prompt, dtype="<i4").tobytes()).hexdigest(),
            swap_pages={k: v - initial[k] for k, v in swap_pages().items()},
        )
        if key is not None:
            row["retrieval"] = Task("needle", "", key).assess(answer)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(row, indent=2, ensure_ascii=False))
    print(
        json.dumps(
            {k: v for k, v in row.items() if k not in ("output_ids", "intervals_ms")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
