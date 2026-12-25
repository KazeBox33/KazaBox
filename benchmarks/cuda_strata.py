"""Strata CUDA control. Requires an already prepared Compact Q4S pack and binary."""

import argparse
import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmarks.common import cuda_prompts
from benchmarks.local_tasks import TASKS
from kazebox import snapshot
from kazebox.cli import encode


@contextmanager
def server(args, n):
    path = args.pack.resolve()
    gguf = path / "Compact.gguf"
    # fmt: off
    argv = [
        args.binary, "--serve", "--pack", path / "pack", "--native", gguf,
        "--native-dense-gguf", gguf, "--ple-gguf", path / "Qwen4-35B-A3B-PLE-Q4.gguf",
        "--expert-profile", path / "profile.bin", "--expert-cache", "auto",
        "--vram-reserve-mib", "512", "--prefill", str(args.chunk),
        "--max-context", str(args.context), "--kv", "fp16", "--spec", "2",
        # Batch slots always check EOS. Use an unreachable ID to match ignore_eos.
        "--eos-ids", "248044,248046" if args.tasks else "248320",
        "--prompt-cache", "0", "--conversation-cache-mib", "0",
        "--suffix-draft", "0", "--lookup-max-t", "0",
    ]
    # fmt: on
    if n > 1:
        argv.extend(["--batch", str(n)])
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            for line in child.stdout:
                if line.startswith("READY "):
                    yield child
                    return
            raise RuntimeError("Strata startup failed")
        finally:
            if child.poll() is None:
                child.stdin.write("QUIT\n")
                child.stdin.flush()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def check_tasks(child, tokenizer):
    results = []
    for task in TASKS:
        prompt = encode(tokenizer, task.prompt, model_id=snapshot.QWEN4)
        child.stdin.write(f"GEN 48 {','.join(map(str, prompt))}\n")
        child.stdin.flush()
        output = []
        for line in child.stdout:
            if line.startswith("T "):
                output.append(int(line.split()[1]))
            elif line.startswith("ERR"):
                raise RuntimeError(line)
            elif line.startswith("DONE "):
                fields = line.split()
                if not output or len(output) != int(fields[1]) or int(fields[7]) or int(fields[8]):
                    raise RuntimeError(line)
                break
        else:
            raise RuntimeError("Strata stopped before DONE")
        results.append(task.assess(tokenizer.decode(output)))
    print(
        json.dumps(
            {
                "engine": "Strata-Compact",
                "tasks": len(results),
                "match": sum(t["match"] for t in results),
                "exact": sum(t["exact"] for t in results),
                "failures": [t for t in results if not t["match"]],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def trial(child, prompts, count):
    n = len(prompts)
    times = [[] for _ in prompts]
    commands = []
    for i, prompt in enumerate(prompts):
        cmd = f"BGEN {i}" if n > 1 else "GEN"
        commands.append(f"{cmd} {count} {','.join(map(str, prompt))}\n")
    start = perf_counter()
    child.stdin.writelines(commands)
    child.stdin.flush()
    # First token of BGEN comes through GEN's T/DONE, then BADM identifies the slot.
    first = []
    done = set()
    for line in child.stdout:
        fields = line.split()
        if not fields:
            continue
        kind = fields[0]
        if kind == "ERR" or (kind in ("RESUME", "REUSED") and int(fields[1])):
            raise RuntimeError(line)
        if kind == "T":
            (first if n > 1 else times[0]).append(perf_counter())
        elif kind == "DONE":
            if int(fields[8]) or int(fields[7]):
                raise RuntimeError(f"Unexpected prefix or draft: {line}")
            if n == 1:
                break
        elif kind == "BADM":
            slot = int(fields[1])
            if len(first) > 1 or times[slot]:
                raise RuntimeError(f"Unexpected batch admission: {line}")
            times[slot], first = first, []
        elif kind == "BT":
            times[int(fields[1])].append(perf_counter())
        elif kind == "BDONE":
            if "nonfinite" in fields or "drafts=" in line:
                raise RuntimeError(line)
            done.add(int(fields[1]))
            if len(done) == n:
                break
    if any(len(t) != count for t in times):
        raise RuntimeError(f"Expected {count} tokens per request, got {[len(t) for t in times]}")
    return {
        "ttft_ms": median(t[0] - start for t in times) * 1000,
        "last_ttft_ms": max(t[0] - start for t in times) * 1000,
        "decode_per_request": median((count - 1) / (t[-1] - t[0]) for t in times),
        "total_tps": n * count / (max(t[-1] for t in times) - start),
    }


def run(args):
    path = args.pack / "tokenizer"
    with (path / "tokenizer.json").open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != snapshot.W4_SHA256["tokenizer.json"]
        ):
            raise ValueError("Expected the same tokenizer as the MLX W4 checkpoint")
    tokenizer = snapshot.tokenizer(path)
    if args.tasks:
        with server(args, 1) as child:
            check_tasks(child, tokenizer)
        return
    for n in args.batch:
        with server(args, n) as child:
            for length in args.length:
                prompts = cuda_prompts(tokenizer, n, length, args.mixed_code)
                trial(child, prompts, args.output)
                runs = [trial(child, prompts, args.output) for _ in range(args.repeat)]
                print(
                    json.dumps(
                        {
                            "engine": "Strata-Compact",
                            "input": [len(row) for row in prompts] if args.mixed_code else length,
                            "batch": n,
                            "output": args.output,
                            "repeats": args.repeat,
                            **{k: round(median(r[k] for r in runs), 3) for k in runs[0]},
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--length", type=int, nargs="+", default=[128, 1024])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--output", type=int, default=200)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tasks", action="store_true", help="Run 18 single-request chat checks")
    parser.add_argument(
        "--mixed-code", action="store_true", help="Different source files, variable lengths"
    )
    args = parser.parse_args()
    if args.output < 2 or args.repeat < 1 or min(args.batch) < 1:
        parser.error("Need at least two generated tokens, one request and one timed run")
    run(args)
