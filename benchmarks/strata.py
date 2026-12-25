"""Benchmark a local Strata Metal binary over its token protocol, without a prompt cache."""

import argparse
import asyncio
import hashlib
import json
import os
from contextlib import asynccontextmanager
from itertools import pairwise
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from benchmarks.common import fixed_input, swap_pages
from benchmarks.local_tasks import TASKS
from benchmarks.qwen4 import QUESTIONS, summarize
from benchmarks.tiering import process_io
from kazebox import snapshot
from kazebox.cli import encode


@asynccontextmanager
async def server(args):
    folder = args.pack
    gguf = folder / "Compact.gguf"
    env = dict(os.environ, STRATA_METAL_STREAM="0", STRATA_HC_Q8="0", STRATA_PREFILL_CPU_SHARE="0")
    child = await asyncio.create_subprocess_exec(
        args.binary,
        "--serve",
        "--pack",
        folder / "pack",
        "--native",
        gguf,
        "--native-dense-gguf",
        gguf,
        "--ple-gguf",
        args.weights / "Qwen4-35B-A3B-PLE-Q4.gguf",
        "--expert-profile",
        folder / "profile.bin",
        "--expert-cache",
        "64",
        "--mmap-experts",
        "--prefill",
        "auto",
        "--spec",
        "2",
        *(["--mtp", folder / "mtp" / "rt"] if getattr(args, "strata_mtp", False) else []),
        "--max-context",
        str(args.context),
        "--prompt-cache",
        "0",
        "--conversation-cache-mib",
        "0",
        "--suffix-draft",
        str(args.suffix),
        "--lookup-max-t",
        str(args.window),
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(240):
            while not (await line(child)).startswith("READY "):
                pass
        yield child
    finally:
        if child.returncode is None:
            child.stdin.write(b"QUIT\n")
            child.stdin.close()
            try:
                await asyncio.wait_for(child.wait(), 15)
            except TimeoutError:
                child.kill()
                await child.wait()


async def line(child):
    data = await child.stdout.readline()
    if not data:
        raise RuntimeError("Strata exited before completing the response")
    value = data.decode().strip()
    if value.startswith("ERR"):
        raise RuntimeError(value)
    return value


async def measure(child, prompt, count):
    ids, times = [], []
    command = f"GEN {count} {','.join(map(str, prompt))}\n".encode()
    before, _ = process_io(child.pid)
    async with asyncio.timeout(300):
        start = perf_counter()
        child.stdin.write(command)
        await child.stdin.drain()
        while True:
            message = await line(child)
            if message.startswith("T "):
                times.append(perf_counter())
                ids.append(int(message.split()[1]))
            elif message.startswith(("RESUME ", "REUSED ")) and int(message.split()[1]):
                raise RuntimeError(f"Prompt reuse in a cold-context run: {message}")
            elif message.startswith("DONE "):
                fields = message.split()
                break
    if (
        not ids
        or int(fields[1]) != len(ids)
        or int(fields[2]) != len(prompt)
        or fields[5] not in ("length", "stop")
        or int(fields[8]) != 0
        or (fields[5] == "length" and len(ids) != count)
    ):
        raise RuntimeError(f"Inconsistent generation: {message}; received {len(ids)} IDs")
    end, peak = process_io(child.pid)
    elapsed, first = times[-1] - start, times[0] - start
    return dict(
        prompt_tokens=len(prompt),
        output_ids=ids,
        finish=fields[5],
        seconds=elapsed,
        ttft_ms=first * 1000,
        prefill_tps=len(prompt) / first,
        end_to_end_tps=len(ids) / elapsed,
        decode_tps=(len(ids) - 1) / (elapsed - first) if len(ids) > 1 else None,
        intervals_ms=[1000 * (b - a) for a, b in pairwise(times)],
        process_disk_read=end - before,
        peak_footprint=peak,
        accepted=int(fields[6]),
        offered=int(fields[7]),
        report=message,
    )


def tokenizer(weights):
    source = weights / "tokenizer/tokenizer.json"
    with source.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != snapshot.W4_SHA256["tokenizer.json"]
        ):
            raise ValueError("Use the same tokenizer as the MLX W4 checkpoint")
    return Tokenizer.from_file(str(source))


async def run(args):
    tok = tokenizer(args.weights)
    inputs = [fixed_input(tok, n) for n in args.lengths]
    data = dict(
        backend="strata-compact",
        suffix=args.suffix,
        window=args.window,
        tokens=args.tokens,
        context=args.context,
        inputs=inputs,
        checks=[],
        runs=[],
        page_size=os.sysconf("SC_PAGE_SIZE"),
    )
    started = perf_counter()
    async with server(args) as child:
        data["load_s"] = perf_counter() - started
        data["cold"] = await measure(child, inputs[0], args.tokens)
        for q, expected in QUESTIONS:
            result = await measure(child, encode(tok, q, model_id=snapshot.QWEN4), 32)
            text = tok.decode(result["output_ids"]).strip()
            data["checks"].append(
                dict(text=text, expected=expected, exact=text == expected, stop=result["finish"])
            )
        if args.check_tasks:
            data["tasks"] = []
            for task in TASKS:
                result = await measure(child, encode(tok, task.prompt, model_id=snapshot.QWEN4), 48)
                data["tasks"].append(task.assess(tok.decode(result["output_ids"])))
        for prompt in inputs:
            await measure(child, prompt, 4)
        initial = swap_pages()
        for r in range(args.rounds):
            offset = r % len(inputs)
            for prompt in inputs[offset:] + inputs[:offset]:
                result = await measure(child, prompt, args.tokens)
                data["runs"].append(dict(round=r, **result))
                print(
                    f"Strata {len(prompt)}+{len(result['output_ids'])}: {result['ttft_ms']:.1f} ms, "
                    f"{result['decode_tps']} decode tok/s",
                    flush=True,
                )
        data["swap_pages"] = {k: v - initial[k] for k, v in swap_pages().items()}
    complete = all(len(r["output_ids"]) == args.tokens for r in data["runs"])
    if complete:
        data["summary"] = summarize(data["runs"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    if not complete:
        raise ValueError("Early stop: not comparable at the requested output length")
    print(json.dumps(data["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "weights", "pack", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--check-tasks", action="store_true")
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--suffix", type=int, choices=[0, 3], default=0)
    parser.add_argument(
        "--strata-mtp", action="store_true", help="Use Strata's native Metal MTP pack"
    )
    parser.add_argument("--window", type=int, choices=[0, 4, 8], default=0)
    args = parser.parse_args()
    if (
        args.rounds < 1
        or args.tokens < 2
        or min(args.lengths) < 37
        or max(args.lengths) + args.tokens > 32768
    ):
        parser.error(
            "Use positive rounds, at least 37 input and 2 output tokens, at most 32768 total"
        )
    # Strata reserves eight context slots in its GEN protocol.
    args.context = max(4096, max(args.lengths) + args.tokens + 8)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
