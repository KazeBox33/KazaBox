"""Compare actual loopback SSE services, including queuing, decoding and transport."""

import argparse
import asyncio
import hashlib
import json
import os
import signal
import socket
import sys
from contextlib import asynccontextmanager
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import aiohttp

from benchmarks.batching import BLOCKS, CASES, LIMITS, workload
from kazebox import snapshot

MODEL = "Qwen3-4B"
HYBRID_LIMITS = dict(max_num_seqs=2, max_num_batched_tokens=144)
HYBRID_CONTEXT = 1024
HYBRID_KV_BYTES = 192 << 20
HOST = "127.0.0.1"


def command(vllm, path, port, model=MODEL, backend=None):
    hybrid = model == snapshot.QWEN4
    limits = HYBRID_LIMITS if hybrid else LIMITS
    common = [
        "--host",
        HOST,
        "--port",
        str(port),
        "--max-num-seqs",
        str(limits["max_num_seqs"]),
        "--max-num-batched-tokens",
        str(limits["max_num_batched_tokens"]),
    ]
    if vllm:
        return [
            str(vllm),
            "serve",
            str(path),
            *common,
            "--served-model-name",
            model,
            "--max-model-len",
            str(HYBRID_CONTEXT if hybrid else 4096),
            "--generation-config",
            "vllm",
            "--kv-cache-memory-bytes",
            str(HYBRID_KV_BYTES if hybrid else BLOCKS * 128 * 144 * 1024),
            "--no-enable-prefix-caching",
        ]
    return [
        str(Path(sys.executable).with_name("kazebox")),
        "serve",
        "--model",
        str(path),
        *(["--backend", backend] if backend else []),
        *common,
        "--max-blocks",
        str(2 * HYBRID_CONTEXT // 128 if hybrid else BLOCKS),
        "--no-prefix-cache",
    ]


@asynccontextmanager
async def server(vllm, path, model=MODEL, backend=None):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        DO_NOT_TRACK="1",
        VLLM_NO_USAGE_STATS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    proc = await asyncio.create_subprocess_exec(
        *command(vllm, path, port, model, backend), env=env, start_new_session=True
    )
    try:
        async with aiohttp.ClientSession(base_url=f"http://{HOST}:{port}") as client:
            async with asyncio.timeout(180):
                while proc.returncode is None:
                    try:
                        async with client.get("/v1/models") as response:
                            if response.status == 200:
                                names = [entry["id"] for entry in (await response.json())["data"]]
                                if model not in names:
                                    raise RuntimeError(f"Unexpected served model: {names}")
                                break
                    except aiohttp.ClientConnectionError:
                        pass
                    await asyncio.sleep(0.2)
                else:
                    raise RuntimeError(f"Server exited: {proc.returncode}")
            yield client
    finally:
        if proc.returncode is None:
            proc.send_signal(signal.SIGINT)
            try:
                await asyncio.wait_for(proc.wait(), 30)
            except TimeoutError:
                os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()


async def request(client, ids, count, model=MODEL, *, batch_start=None, natural_stop=False):
    body = dict(
        model=model,
        prompt=ids,
        temperature=0,
        stream=True,
        max_tokens=count,
        ignore_eos=not natural_stop,
        stream_options={"include_usage": True},
    )
    start = perf_counter()
    if batch_start is None:
        batch_start = start
    first = finish = usage = reason = None
    done = False
    chunks = []
    async with client.post("/v1/completions", json=body) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:400]}")
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            item = json.loads(payload)
            if item.get("error"):
                raise RuntimeError(item["error"])
            if item.get("usage"):
                usage = item["usage"]
            for choice in item["choices"]:
                if choice["text"] and first is None:
                    first = perf_counter()
                if choice["text"]:
                    chunks.append(choice["text"])
                if choice["finish_reason"] == "length" or (
                    natural_stop and choice["finish_reason"] == "stop"
                ):
                    reason = choice["finish_reason"]
                    finish = perf_counter()
    if not done or first is None or finish is None or not usage:
        raise RuntimeError("Incomplete SSE stream or no visible output")
    tokens = usage["completion_tokens"]
    if (
        usage["prompt_tokens"] != len(ids)
        or not 1 <= tokens <= count
        or (reason == "length" and tokens != count)
    ):
        raise RuntimeError(f"Unexpected usage: {usage}")
    return dict(
        ttft_ms=(first - start) * 1000,
        first_ms=(first - batch_start) * 1000,
        finish_ms=(finish - batch_start) * 1000,
        tpot_ms=(finish - first) * 1000 / (tokens - 1) if tokens > 1 else None,
        seconds=perf_counter() - start,
        output_tokens=tokens,
        prompt_tokens=len(ids),
        text_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest(),
        **({"text": "".join(chunks)} if natural_stop else {}),
    )


def peak_streams(rows):
    # Simultaneous submissions can still be serialized by a tight KV budget.
    return max(
        sum(r["first_ms"] <= point["first_ms"] < r["finish_ms"] for r in rows) for point in rows
    )


def compare_text(rows):
    """Compare completed UTF-8 text, not SSE chunk boundaries or hidden token IDs."""
    reference = {(r["case"], r["round"]): r["requests"] for r in rows if r["backend"] == "vllm"}
    result = {}
    for r in rows:
        key = (r["case"], r["round"])
        if r["backend"] == "vllm" or key not in reference:
            continue
        stats = result.setdefault(r["backend"], dict(matched=0, total=0))
        for request, ref in zip(r["requests"], reference[key], strict=True):
            stats["matched"] += int(request["text_sha256"] == ref["text_sha256"])
            stats["total"] += 1
    return result


async def measure(client, jobs, model=MODEL, *, natural_stop=False):
    start = perf_counter()
    rows = await asyncio.gather(
        *(
            request(client, ids, n, model, batch_start=start, natural_stop=natural_stop)
            for ids, n in jobs
        )
    )
    seconds = perf_counter() - start
    gaps = [r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
    return dict(
        requests=rows,
        peak_visible_streams=peak_streams(rows),
        seconds=seconds,
        tps=sum(r["output_tokens"] for r in rows) / seconds,
        ttft_ms=median(r["ttft_ms"] for r in rows),
        tpot_ms=median(gaps) if gaps else None,
    )


def summarize(rows):
    for case, backend in dict.fromkeys((r["case"], r["backend"]) for r in rows):
        group = [r for r in rows if (r["case"], r["backend"]) == (case, backend)]
        ttfts = sorted(q["ttft_ms"] for r in group for q in r["requests"])
        yield dict(
            case=case,
            backend=backend,
            rounds=len(group),
            tps=median(r["tps"] for r in group),
            ttft_ms=median(r["ttft_ms"] for r in group),
            p95_ttft_ms=ttfts[ceil(0.95 * len(ttfts)) - 1],
            tpot_ms=median(r["tpot_ms"] for r in group),
        )


async def run(args):
    path = snapshot.resolve(args.model)
    if args.vllm and snapshot.is_w4(path):
        raise ValueError(
            "vLLM Metal cannot offload this MLX-VLM checkpoint. Use benchmarks.tiering for W4."
        )
    snapshot.verify(path)
    hybrid = snapshot.is_qwen4(path)
    if args.native_only and not hybrid:
        raise ValueError("--native-only requires a Qwen4 checkpoint")
    repo, revision, _ = snapshot.checkpoint(path)
    model = snapshot.QWEN4 if hybrid else MODEL
    cases = args.cases or (["1x512", "2x512"] if hybrid else ["1x512", "4x512", "8x512", "mixed"])
    if hybrid and max(max(CASES[c]) for c in cases) + args.tokens > HYBRID_CONTEXT:
        raise ValueError(
            f"Qwen4 HTTP comparison targets at most {HYBRID_CONTEXT} tokens per request"
        )
    tok = snapshot.tokenizer(path)
    results = []
    backends = ["mlx-hybrid", "mlx-native"] if hybrid else ["kazebox"]
    if args.native_only:
        backends = ["mlx-native"]
    if args.replay:
        if not hybrid:
            raise ValueError("--replay requires a Qwen4 checkpoint")
        backends.append("mlx-replay")
    if args.vllm:
        backends.append("vllm")
    for i in range(args.rounds):
        order = cases[i % len(cases) :] + cases[: i % len(cases)]
        jobs = {case: workload(tok, case, args.tokens, False, 1) for case in order}
        offset = i % len(backends)
        for name in backends[offset:] + backends[:offset]:
            vllm = args.vllm if name == "vllm" else None
            backend = name if hybrid and not vllm else None
            async with server(vllm, path, model, backend) as client:
                for case in cases:
                    await measure(client, workload(tok, case, 4, False, 0), model)
                for case, batch in jobs.items():
                    result = await measure(client, batch, model)
                    result.update(backend=name, case=case, round=i)
                    results.append(result)
                    print(f"{i + 1} {name} {case}: {result['tps']:.2f} tok/s", flush=True)
                if not vllm:
                    async with client.get("/metrics") as response:
                        metrics = dict(
                            line.split() for line in (await response.text()).splitlines()
                        )
                    for key in ("running", "waiting", "kv_blocks_used", "failed", "cancelled"):
                        if int(metrics[f"kazebox_{key}"]):
                            raise RuntimeError(f"Unexpected server metric: {key}")
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                report = dict(
                    model=repo,
                    revision=revision,
                    limits=HYBRID_LIMITS if hybrid else LIMITS,
                    max_blocks=2 * HYBRID_CONTEXT // 128 if hybrid else BLOCKS,
                    vllm_context=HYBRID_CONTEXT if hybrid else 4096,
                    vllm_kv_bytes=HYBRID_KV_BYTES if hybrid else BLOCKS * 128 * 144 * 1024,
                    results=results,
                    text_vs_vllm=compare_text(results),
                    summary=list(summarize(results)),
                )
                args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(list(summarize(results)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm", type=Path, help="Path to vLLM Metal's vllm executable")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--native-only", action="store_true", help="Skip the Qwen4 stable backend")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Include fixed-shape replay (cache disabled for all engines)",
    )
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        args.rounds < 1
        or not 2 <= args.tokens <= 2048
        or (args.cases and len(set(args.cases)) != len(args.cases))
    ):
        parser.error("Use positive rounds, 2..2048 tokens, and unique case names")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
