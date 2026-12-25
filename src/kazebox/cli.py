"""Local Qwen3 / Qwen4 text generation, continuous batching and KazeServe."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from tokenizers.decoders import DecodeStream

from kazebox import snapshot
from kazebox.prompts import chat_prompt


def encode(tokenizer, prompt, *, raw=False, model_id="Qwen3-4B"):
    if not prompt.strip():
        raise ValueError("Prompt must contain text")
    if not raw:
        prompt = chat_prompt([{"role": "user", "content": prompt}], model_id=model_id)
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def load_llm(directory, args):
    from kazebox import LLM

    return LLM(
        directory,
        backend=args.backend,
        projections=getattr(args, "projections", None),
        expert_cache_mib=args.expert_cache_mib,
        expert_host_mib=args.expert_host_mib,
        warm_experts=args.warm_experts,
        expert_prefetch=args.expert_prefetch,
        expert_overlap=args.expert_overlap,
        max_context=args.max_context,
        max_num_seqs=getattr(args, "max_num_seqs", 1),
        max_num_batched_tokens=getattr(
            args, "max_num_batched_tokens", getattr(args, "chunk_size", None)
        ),
        max_blocks=getattr(args, "max_blocks", None),
        enable_prefix_caching=not getattr(args, "no_prefix_cache", True),
        enable_async_decode=not getattr(args, "no_async_decode", False),
        cuda_graphs=not args.no_cuda_graph,
        warm_ple=not args.cold_ple,
    )


def report_tier(model):
    tier = getattr(model, "tier", None)
    if tier is not None:
        stats = tier.metrics()
        hits = stats["hit_bytes"] / max(1, stats["requested_bytes"])
        reads = stats.get("file_bytes", stats["demand_bytes"]) + stats["prefetch_bytes"]
        if "host_hit_bytes" in stats:
            print(
                f"host: cached={stats['host_cache_bytes'] / 2**20:.1f} MiB "
                f"hit={stats['host_hit_bytes'] / max(1, stats['demand_bytes']):.1%}, "
                f"upload={stats['demand_bytes'] / 2**20:.1f} MiB",
                file=sys.stderr,
            )
        print(
            f"experts: capacity={stats['capacity_bytes'] / 2**20:.1f} MiB "
            f"(requested={stats['limit_bytes'] / 2**20:.1f} MiB), "
            f"hit={hits:.1%}, logical_reads={reads / 2**20:.1f} MiB, "
            f"wait={stats['wait_seconds']:.3f} s, overlap_layers={stats['overlap_layers']}",
            file=sys.stderr,
        )


def run_cuda(directory, args, ids):
    import torch

    from kazebox import SamplingParams

    if args.prefix_cache:
        raise ValueError("CUDA supports in-memory prefixes, not MLX prefix files")
    decoder = DecodeStream(skip_special_tokens=True)
    with load_llm(directory, args) as llm:
        start = perf_counter()
        llm.engine.add_request(ids, SamplingParams(max_tokens=args.max_tokens))
        times = []
        while llm.engine.has_unfinished_requests():
            for event in llm.engine.step():
                times.append(perf_counter())
                print(decoder.step(llm.tokenizer, event.token_id) or "", end="", flush=True)
        print(flush=True)
        if args.stats:
            decode = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
            print(
                f"cuda: input={len(ids)}, generated={len(times)}, TTFT={(times[0] - start) * 1000:.1f} ms, "
                f"decode={decode:.2f} tok/s, end_to_end={len(times) / (times[-1] - start):.2f} tok/s, "
                f"peak_allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                file=sys.stderr,
            )
            report_tier(llm.engine.model)


def run_batch(directory, args):
    from kazebox import SamplingParams

    with load_llm(directory, args) as llm:
        prompts = [
            encode(llm.tokenizer, p, raw=args.raw, model_id=llm.model_id) for p in args.prompts
        ]
        start = perf_counter()
        outputs = llm.generate(prompts, SamplingParams(max_tokens=args.max_tokens))
        elapsed = perf_counter() - start
        for i, output in enumerate(outputs):
            print(f"[{i}] {output.text}")
        if args.stats:
            count = sum(len(out.token_ids) for out in outputs)
            print(
                f"{args.backend}: requests={len(outputs)}, generated={count}, "
                f"total={count / elapsed:.2f} tok/s, prefix_hits={llm.engine.blocks.hits}, "
                f"shared_prefix_steps={llm.engine.scheduler.shared_prefix_steps}, "
                f"preemptions={llm.engine.scheduler.preemptions}, "
                f"max_blocks={llm.engine.budget.max_blocks}, "
                f"kv_budget={llm.engine.budget.kv_bytes / 2**30:.2f} GiB",
                file=sys.stderr,
            )
            report_tier(llm.engine.model)


def serve(directory, args):
    from aiohttp import web

    from kazebox.serving.app import create_app

    if not 1 <= args.port <= 65535:
        raise ValueError("Use a port between 1 and 65535")
    app = create_app(
        lambda: load_llm(directory, args), model=args.model_id, max_requests=args.max_requests
    )
    web.run_app(app, host=args.host, port=args.port, handler_cancellation=True, access_log=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    run = actions.add_parser("run", help="Stream a greedy response")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("prompt", nargs="?", help="Text for one user turn")
    source.add_argument("--prompt-file", type=Path, help="Read the prompt from a UTF-8 file")
    run.add_argument(
        "--prefix-cache",
        type=Path,
        help="Create or reuse a private Qwen4 .safetensors prefix (up to 16384 tokens)",
    )
    run.add_argument(
        "--lookup-window",
        type=int,
        choices=(0, 2, 3, 4, 5, 6, 7, 8),
        default=0,
        help="Verify repeated suffixes on Qwen4 mlx-native (0: disabled)",
    )
    run.add_argument(
        "--mtp-dir", type=Path, help="Pinned Qwen4 native MTP head and Compact codebook directory"
    )
    run.add_argument(
        "--mtp-depth",
        type=int,
        choices=(0, 1, 2, 3),
        help="Native draft tokens (0: adaptive, default)",
    )
    run.add_argument(
        "--backend",
        choices=["metal", "metal-base", "metal-w4", "mlx", "mlx-hybrid", "mlx-native", "cuda"],
    )
    run.add_argument(
        "--chunk-size",
        type=int,
        help="Prompt tokens per forward (CUDA: 1024, Mac Qwen3: 2048, Mac Qwen4: 128)",
    )
    batch = actions.add_parser("batch", help="Schedule several prompts and print in input order")
    batch.add_argument("prompts", nargs="+")
    server = actions.add_parser("serve", help="Start a loopback-only text inference service")
    server.add_argument("--host", choices=["127.0.0.1", "::1"], default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--max-requests", type=int, default=64, help="Running plus queued requests")
    for sub in (batch, server):
        sub.add_argument(
            "--backend",
            choices=["metal", "metal-base", "mlx-hybrid", "mlx-native", "mlx-replay", "cuda"],
            help="Qwen4: cuda (W4 or BF16), mlx-hybrid, mlx-replay or mlx-native (requires --no-prefix-cache)",
        )
        sub.add_argument("--max-num-seqs", type=int)
        sub.add_argument("--max-num-batched-tokens", type=int)
        sub.add_argument(
            "--max-blocks", type=int, help="Logical KV blocks of 128 tokens (default: auto)"
        )
        sub.add_argument("--no-prefix-cache", action="store_true")
        sub.add_argument("--projections", choices=["off", "decode", "all"])
        sub.add_argument(
            "--no-async-decode", action="store_true", help="Do not prepare a token ahead"
        )
    for sub in (run, batch):
        sub.add_argument("--max-tokens", type=int, default=128)
        sub.add_argument("--raw", action="store_true", help="Do not apply the chat template")
        sub.add_argument("--stats", action="store_true", help="Print generation metrics to stderr")
    for sub in (run, batch, server):
        sub.add_argument("--no-cuda-graph", action="store_true", help="Use eager CUDA decode")
        sub.add_argument(
            "--cold-ple", action="store_true", help="Skip warming the CUDA host phrase table"
        )
        sub.add_argument(
            "--max-context",
            type=int,
            help="Context including reserved output. CUDA: up to 16384 if VRAM permits. Mac Qwen4: stream above 4096.",
        )
        sub.add_argument(
            "--expert-cache-mib",
            type=int,
            help="CUDA BF16 or Mac Qwen4 hot expert budget, 0 disables retention. Mac W4: 4096 MiB, 2048 above 32K, 1024 above 64K.",
        )
        sub.add_argument(
            "--expert-host-mib",
            type=int,
            default=0,
            help="Official CUDA BF16: optional pinned host LRU in MiB, allocated on demand",
        )
        sub.add_argument(
            "--warm-experts",
            action="store_true",
            help="Preload BF16 experts across GPU and pinned RAM instead of lazy file reads",
        )
        sub.add_argument(
            "--expert-prefetch",
            action="store_true",
            help="Read predicted expert rows during attention or the preceding decode layer",
        )
        sub.add_argument(
            "--expert-overlap",
            action="store_true",
            help="Run hot experts while reading exact misses for decode and short verification windows",
        )
    check = actions.add_parser(
        "verify", help="Verify local weights and tokenizer against pinned hashes"
    )
    for sub in (run, batch, server, check):
        sub.add_argument(
            "--model",
            type=Path,
            help="Qwen3-4B, Qwen4-35B-A3B, Qwen4-35B-A3B-4bit, Qwen/Qwen4-35B-A3B (BF16) or local directory",
        )
    args = parser.parse_args()
    try:
        cuda = getattr(args, "backend", None) == "cuda"
        directory = snapshot.resolve(
            snapshot.QWEN4_W4 if cuda and args.model is None else args.model
        )
        hybrid = snapshot.is_qwen4(directory)
        args.model_id = snapshot.QWEN4 if hybrid else "Qwen3-4B"
        if args.command == "verify":
            snapshot.verify(directory)
            repo, rev, _ = snapshot.checkpoint(directory)
            print(f"Verified {repo}@{rev}")
            return
        default_q4 = "mlx-native" if args.command == "run" else "mlx-hybrid"
        if not (hybrid or cuda) and args.max_context is not None:
            raise ValueError("Configurable max_context requires Qwen4")
        if not hybrid and (
            args.expert_cache_mib is not None or args.expert_prefetch or args.expert_overlap
        ):
            raise ValueError("Expert streaming requires Qwen4")
        args.backend = args.backend or (default_q4 if hybrid else "metal")
        if getattr(args, "lookup_window", 0) and args.backend != "mlx-native":
            raise ValueError("Suffix verification requires Qwen4 with mlx-native")
        if (args.expert_host_mib or args.warm_experts) and not (
            cuda and snapshot.is_official(directory)
        ):
            raise ValueError(
                "--expert-host-mib and --warm-experts are for official Qwen4 BF16 on CUDA"
            )
        if snapshot.is_official(directory) and not cuda:
            raise ValueError("Official Qwen4 BF16 requires --backend cuda")
        if cuda and hybrid and not (snapshot.is_w4(directory) or snapshot.is_official(directory)):
            raise ValueError("CUDA requires Qwen4-35B-A3B-4bit or official BF16")
        if not cuda and (args.no_cuda_graph or args.cold_ple):
            raise ValueError("--no-cuda-graph and --cold-ple require --backend cuda")
        if not cuda and hybrid != (args.backend in ("mlx-hybrid", "mlx-native", "mlx-replay")):
            raise ValueError(
                "Choose a matching backend: Qwen4 uses mlx-hybrid, mlx-replay or mlx-native"
            )
        if args.command == "run" and args.mtp_depth is not None and args.mtp_dir is None:
            raise ValueError("--mtp-depth requires --mtp-dir")
        if getattr(args, "mtp_dir", None) is not None and (
            args.backend != "mlx-native" or args.lookup_window
        ):
            raise ValueError("Native MTP requires mlx-native without suffix lookup")
        if (
            hybrid
            and not cuda
            and (
                args.expert_cache_mib is not None
                or getattr(args, "mtp_dir", None) is not None
                or snapshot.is_w4(directory)
                or (args.max_context or 0) > 4096
            )
        ):
            import mlx.core as mx

            # Keep scratch allocations out of MLX's idle cache on a 24 GiB Mac.
            mx.set_cache_limit(256 << 20)
            mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
        if hybrid and getattr(args, "projections", None) not in (None, "off"):
            raise ValueError("Qwen3 projection fusion is unavailable on Qwen4")
        if args.backend == "mlx-native" and args.command != "run" and not args.no_prefix_cache:
            raise ValueError("Scheduled mlx-native requests require --no-prefix-cache")
        if args.command == "batch":
            return run_batch(directory, args)
        if args.command == "serve":
            return serve(directory, args)
        if args.prefix_cache is not None and (
            not hybrid or args.prefix_cache.suffix != ".safetensors"
        ):
            raise ValueError("Use --prefix-cache FILE.safetensors with Qwen4")
        prompt = args.prompt
        if args.prompt_file is not None:
            try:
                prompt = args.prompt_file.read_text(encoding="utf-8")
            except OSError as error:
                parser.error(str(error))
        tokenizer = snapshot.tokenizer(directory)
        ids = encode(tokenizer, prompt, raw=args.raw, model_id=args.model_id)
        if cuda:
            return run_cuda(directory, args, ids)
        from kazebox.engine import generate

        head = None
        if hybrid:
            from kazebox.models.qwen4 import Qwen4
            from kazebox.models.qwen4.weights import Shape

            if args.chunk_size is not None and not 1 <= args.chunk_size <= 256:
                raise ValueError("Qwen4 chunk size must be in 1..256")
            context = Shape.limit if args.max_context is None else args.max_context
            if not 1 <= context <= Qwen4.max_context:
                raise ValueError(f"Qwen4 max_context must be in 1..{Qwen4.max_context}")
            if not ids or args.max_tokens <= 0 or len(ids) + args.max_tokens > context:
                raise ValueError(
                    f"Need nonempty input and positive output within {context} tokens "
                    f"(input={len(ids)}, reserved={args.max_tokens})"
                )
            if args.mtp_dir is not None:
                from kazebox.models.qwen4.mtp import MTP

                head = MTP(args.mtp_dir)
            model = Qwen4.load(
                directory,
                stable=args.backend == "mlx-hybrid",
                expert_cache_mib=args.expert_cache_mib,
                expert_prefetch=args.expert_prefetch,
                expert_overlap=args.expert_overlap,
                max_context=args.max_context,
            )
        else:
            from kazebox.models.qwen3 import Qwen3

            if args.backend == "mlx":
                from kazebox.backends.mlx import MLXOps

                ops = MLXOps()
            else:
                from kazebox.backends.metal import MetalOps

                ops = MetalOps(mode=args.backend)
            model = Qwen3.load(directory, ops)
        decoder = DecodeStream(skip_special_tokens=True)

        def emit(token):
            text = decoder.step(tokenizer, token)
            if text:
                print(text, end="", flush=True)

        try:
            if head is not None:
                head.prepare(model)
            result = generate(
                model,
                ids,
                args.max_tokens,
                chunk_size=args.chunk_size,
                on_token=emit,
                lookup_window=args.lookup_window,
                prefix_cache=args.prefix_cache,
                mtp=head,
                mtp_depth=args.mtp_depth or 0,
            )
        finally:
            if hybrid:
                model.close()
        print(flush=True)
        if args.stats:
            import mlx.core as mx

            speed = f"{result.decode_tps:.2f} tok/s" if result.decode_tps else "n/a"
            elapsed = result.ttft + sum(result.intervals)
            print(
                f"{model.backend if hybrid else model.ops.name}: input={len(ids)}, generated={len(result.tokens)}, "
                f"stop={result.finish_reason}, TTFT={result.ttft * 1000:.1f} ms, decode={speed}, "
                f"end_to_end={len(result.tokens) / elapsed:.2f} tok/s, "
                f"peak_mlx={mx.get_peak_memory() / 2**30:.2f} GiB",
                file=sys.stderr,
            )
            report_tier(model)
            if result.prefix:
                print(
                    f"prefix: {result.prefix['status']}, tokens={result.prefix['tokens']}",
                    file=sys.stderr,
                )
            if result.draft:
                print(
                    f"{'mtp' if head else 'lookup'}: accepted={result.draft['accepted']}/{result.draft['offered']}, "
                    f"windows={result.draft['windows']}, skipped={result.draft.get('skipped', 0)}",
                    file=sys.stderr,
                )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
