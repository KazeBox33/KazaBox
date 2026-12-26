"""Strata CUDA control. Requires an already prepared Compact Q4S pack and binary."""

import argparse
import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmarks.common import cuda_prompts, timing, token_digest
from benchmarks.local_tasks import TASKS, unseen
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
        "--eos-ids", "248044,248046" if args.tasks or args.queued else "248320",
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


def trial(child, prompts, count, *, slots=None, queued=False):
    # Each occupied slot belongs to one request until DONE, even when a
    # short answer retires before the other prompts have been admitted.
    n = len(prompts)
    width = min(n, slots or n)
    times, outputs = [[] for _ in prompts], [[] for _ in prompts]
    owners = {slot: slot for slot in range(width)}
    waiting = iter(range(width, n))
    rows = [",".join(map(str, prompt)) for prompt in prompts]

    def submit(slot):
        cmd = f"BGEN {slot}" if width > 1 else "GEN"
        child.stdin.write(f"{cmd} {count} {rows[owners[slot]]}\n")

    def retire(slot):
        del owners[slot]
        request = next(waiting, None)
        if request is not None:
            owners[slot] = request
            submit(slot)
            child.stdin.flush()

    start = perf_counter()
    for slot in owners:
        submit(slot)
    child.stdin.flush()
    # BGEN reports its first token as T/DONE before BADM identifies the slot.
    first = []
    for line in child.stdout:
        fields = line.split()
        if not fields:
            continue
        kind = fields[0]
        if kind == "ERR" or (kind in ("RESUME", "REUSED") and int(fields[1])):
            raise RuntimeError(line)
        if kind == "T":
            first.append((int(fields[1]), perf_counter()))
        elif kind == "DONE":
            if int(fields[8]) or int(fields[7]):
                raise RuntimeError(f"Unexpected prefix or draft: {line}")
            if width == 1:
                outputs[owners[0]] = [token for token, _ in first]
                times[owners[0]] = [stamp for _, stamp in first]
                first = []
                retire(0)
        elif kind in ("BADM", "BT", "BDONE"):
            slot = int(fields[1])
            if slot not in owners:
                raise RuntimeError(f"Unexpected batch slot: {line}")
            request = owners[slot]
            if kind == "BADM":
                if len(first) > 1 or times[request]:
                    raise RuntimeError(f"Unexpected batch admission: {line}")
                if first:
                    token, stamp = first.pop()
                    outputs[request].append(token)
                    times[request].append(stamp)
                if fields[2] == "0":
                    retire(slot)
            elif kind == "BT":
                times[request].append(perf_counter())
                outputs[request].append(int(fields[2]))
            else:
                if fields[3] not in ("length", "stop") or "drafts=" in line:
                    raise RuntimeError(line)
                retire(slot)
        if not owners:
            break
    else:
        raise RuntimeError("Strata closed before all requests finished")
    if any(not t for t in times):
        raise RuntimeError("Strata returned an empty answer")
    end = max(t[-1] for t in times)
    return timing(start, end, times, None if queued else count), outputs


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
    if args.unseen or args.queued:
        n = args.batch[0]
        with server(args, n) as child:

            def run_burst(rows, _):
                return trial(child, rows, args.output, slots=n, queued=args.queued)

            stats = unseen(tokenizer, run_burst, n, args.output, queued=args.queued)
            print(json.dumps({"engine": "Strata-Compact", **stats}), flush=True)
        return
    for n in args.batch:
        with server(args, n) as child:
            for length in args.length:
                prompts = cuda_prompts(tokenizer, n, length, args.mixed_code)
                _, expected = trial(child, prompts, args.output)
                runs = []
                divergence = []
                for i in range(args.repeat):
                    stats, outputs = trial(child, prompts, args.output)
                    if outputs != expected:
                        divergence.append(i)
                    runs.append(stats)
                print(
                    json.dumps(
                        {
                            "engine": "Strata-Compact",
                            "input_hash": token_digest(prompts),
                            "output_hash": token_digest(expected),
                            "divergence": divergence,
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
    chat = parser.add_mutually_exclusive_group()
    chat.add_argument("--queued", action="store_true", help="Queue 16 questions and stop at EOS")
    chat.add_argument("--unseen", action="store_true", help="16 held-out local chat questions")
    parser.add_argument(
        "--mixed-code", action="store_true", help="Different source files, variable lengths"
    )
    args = parser.parse_args()
    if (args.unseen or args.queued) and (len(args.batch) != 1 or args.tasks or args.mixed_code):
        parser.error("Chat needs one batch size and no other workload")
    if args.output < 2 or args.repeat < 1 or min(args.batch) < 1:
        parser.error("Need at least two generated tokens, one request and one timed run")
    run(args)
