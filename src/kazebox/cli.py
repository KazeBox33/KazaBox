"""Local Qwen3 / Qwen4 text generation, continuous batching and KazeServe."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from tokenizers.decoders import DecodeStream

from kazebox import snapshot
from kazebox.loading import ModelSpec
from kazebox.prompts import chat_prompt


def encode(tokenizer, prompt, *, raw=False, model_id="Qwen3-4B"):
    if not prompt.strip():
        raise ValueError("Prompt must contain text")
    if not raw:
        prompt = chat_prompt([{"role": "user", "content": prompt}], model_id=model_id)
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def model_options(args):
    return dict(
        projections=args.projections,
        expert_cache_mib=args.expert_cache_mib,
        expert_host_mib=args.expert_host_mib,
        warm_experts=args.warm_experts,
        expert_prefetch=args.expert_prefetch,
        expert_overlap=args.expert_overlap,
        max_context=args.max_context,
        cuda_graphs=args.cuda_graphs,
        warm_ple=args.warm_ple,
    )


def load_llm(spec, args):
    from kazebox import LLM

    return LLM(
        spec,
        **model_options(args),
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_blocks=args.max_blocks,
        enable_prefix_caching=args.enable_prefix_caching,
        enable_async_decode=args.enable_async_decode,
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


def run_cuda(spec, args, prompt):
    from kazebox import SamplingParams

    if args.prefix_cache:
        raise ValueError("CUDA supports in-memory prefixes, not MLX prefix files")
    decoder = DecodeStream(skip_special_tokens=True)
    with load_llm(spec, args) as llm:
        ids = encode(llm.tokenizer, prompt, raw=args.raw, model_id=llm.model_id)
        start = perf_counter()
        llm.engine.add_request(ids, SamplingParams(max_tokens=args.max_tokens))
        times = []
        while llm.engine.has_unfinished_requests():
            for event in llm.engine.step():
                times.append(perf_counter())
                print(decoder.step(llm.tokenizer, event.token_id) or "", end="", flush=True)
        print(flush=True)
        if args.stats:
            import torch

            decode = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
            print(
                f"cuda: input={len(ids)}, generated={len(times)}, TTFT={(times[0] - start) * 1000:.1f} ms, "
                f"decode={decode:.2f} tok/s, end_to_end={len(times) / (times[-1] - start):.2f} tok/s, "
                f"peak_allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                file=sys.stderr,
            )
            report_tier(llm.engine.model)


def run_batch(spec, args):
    from kazebox import SamplingParams

    with load_llm(spec, args) as llm:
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
                f"{spec.backend}: requests={len(outputs)}, generated={count}, "
                f"total={count / elapsed:.2f} tok/s, prefix_hits={llm.engine.blocks.hits}, "
                f"shared_prefix_steps={llm.engine.scheduler.shared_prefix_steps}, "
                f"preemptions={llm.engine.scheduler.preemptions}, "
                f"max_blocks={llm.engine.budget.max_blocks}, "
                f"kv_budget={llm.engine.budget.kv_bytes / 2**30:.2f} GiB",
                file=sys.stderr,
            )
            report_tier(llm.engine.model)


def serve(spec, args):
    from aiohttp import web

    from kazebox.serving.app import create_app

    if not 1 <= args.port <= 65535:
        raise ValueError("Use a port between 1 and 65535")
    app = create_app(
        lambda: load_llm(spec, args), model=spec.model_id, max_requests=args.max_requests
    )
    web.run_app(app, host=args.host, port=args.port, handler_cancellation=True, access_log=None)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    run = actions.add_parser("run", help="Stream a greedy response")
    run.set_defaults(
        max_num_seqs=1,
        max_blocks=None,
        enable_prefix_caching=False,
        enable_async_decode=True,
        projections="off",
    )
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
        dest="max_num_batched_tokens",
        metavar="CHUNK_SIZE",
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
        sub.add_argument("--no-prefix-cache", dest="enable_prefix_caching", action="store_false")
        sub.add_argument("--projections", choices=["off", "decode", "all"])
        sub.add_argument(
            "--no-async-decode",
            dest="enable_async_decode",
            action="store_false",
            help="Do not prepare a token ahead",
        )
    for sub in (run, batch):
        sub.add_argument("--max-tokens", type=int, default=128)
        sub.add_argument("--raw", action="store_true", help="Do not apply the chat template")
        sub.add_argument("--stats", action="store_true", help="Print generation metrics to stderr")
    for sub in (run, batch, server):
        sub.add_argument(
            "--no-cuda-graph",
            dest="cuda_graphs",
            action="store_false",
            help="Use eager CUDA decode",
        )
        sub.add_argument(
            "--cold-ple",
            dest="warm_ple",
            action="store_false",
            help="Skip warming the CUDA host phrase table",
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
            help="Run hot experts during uploads (CUDA: use with --warm-experts; Mac: short windows)",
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
    return parser


def configure(spec, args):
    if spec.backend == "cuda":
        return
    if not args.cuda_graphs or not args.warm_ple:
        raise ValueError("--no-cuda-graph and --cold-ple require --backend cuda")
    if spec.backend == "mlx-native" and args.enable_prefix_caching:
        raise ValueError("Scheduled mlx-native requests require --no-prefix-cache")
    if spec.model_id == snapshot.QWEN4 and (
        args.expert_cache_mib is not None
        or (args.command == "run" and args.mtp_dir is not None)
        or spec.variant == snapshot.QWEN4_W4
        or (args.max_context or 0) > 4096
    ):
        import mlx.core as mx

        # Keep scratch allocations out of MLX's idle cache on a 24 GiB Mac.
        mx.set_cache_limit(256 << 20)
        mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))


def validate_qwen4(ids, args):
    from kazebox.models.qwen4 import Qwen4
    from kazebox.models.qwen4.weights import Shape

    chunk_size = args.max_num_batched_tokens
    if chunk_size is not None and not 1 <= chunk_size <= 256:
        raise ValueError("Qwen4 chunk size must be in 1..256")
    context = Shape.limit if args.max_context is None else args.max_context
    if not 1 <= context <= Qwen4.max_context:
        raise ValueError(f"Qwen4 max_context must be in 1..{Qwen4.max_context}")
    if not ids or args.max_tokens <= 0 or len(ids) + args.max_tokens > context:
        raise ValueError(
            f"Need nonempty input and positive output within {context} tokens "
            f"(input={len(ids)}, reserved={args.max_tokens})"
        )


def run_single(spec, args):
    if args.lookup_window and spec.backend != "mlx-native":
        raise ValueError("Suffix verification requires Qwen4 with mlx-native")
    if args.mtp_depth is not None and args.mtp_dir is None:
        raise ValueError("--mtp-depth requires --mtp-dir")
    if args.mtp_dir is not None and (spec.backend != "mlx-native" or args.lookup_window):
        raise ValueError("Native MTP requires mlx-native without suffix lookup")
    if args.prefix_cache is not None and (
        spec.model_id != snapshot.QWEN4 or args.prefix_cache.suffix != ".safetensors"
    ):
        raise ValueError("Use --prefix-cache FILE.safetensors with Qwen4")
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not prompt.strip():
        raise ValueError("Prompt must contain text")
    if spec.backend == "cuda":
        return run_cuda(spec, args, prompt)
    return run_mlx(spec, args, prompt)


def run_mlx(spec, args, prompt):
    from kazebox.engine import generate

    tokenizer = snapshot.tokenizer(spec.directory)
    ids = encode(tokenizer, prompt, raw=args.raw, model_id=spec.model_id)
    if spec.model_id == snapshot.QWEN4:
        validate_qwen4(ids, args)
    head = None
    if args.mtp_dir is not None:
        from kazebox.models.qwen4.mtp import MTP

        head = MTP(args.mtp_dir)
    model = spec.load(**model_options(args))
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
            chunk_size=args.max_num_batched_tokens,
            on_token=emit,
            lookup_window=args.lookup_window,
            prefix_cache=args.prefix_cache,
            mtp=head,
            mtp_depth=args.mtp_depth or 0,
        )
    finally:
        if spec.model_id == snapshot.QWEN4:
            model.close()
    print(flush=True)
    if args.stats:
        report_mlx(spec.backend, result, len(ids), head)
        report_tier(model)


def report_mlx(backend, result, input_length, mtp):
    import mlx.core as mx

    speed = f"{result.decode_tps:.2f} tok/s" if result.decode_tps else "n/a"
    elapsed = result.ttft + sum(result.intervals)
    print(
        f"{backend}: input={input_length}, generated={len(result.tokens)}, "
        f"stop={result.finish_reason}, TTFT={result.ttft * 1000:.1f} ms, decode={speed}, "
        f"end_to_end={len(result.tokens) / elapsed:.2f} tok/s, "
        f"peak_mlx={mx.get_peak_memory() / 2**30:.2f} GiB",
        file=sys.stderr,
    )
    if result.prefix:
        print(
            f"prefix: {result.prefix['status']}, tokens={result.prefix['tokens']}",
            file=sys.stderr,
        )
    if result.draft:
        print(
            f"{'mtp' if mtp else 'lookup'}: accepted={result.draft['accepted']}/{result.draft['offered']}, "
            f"windows={result.draft['windows']}, skipped={result.draft.get('skipped', 0)}",
            file=sys.stderr,
        )


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "verify":
            directory = snapshot.resolve(args.model)
            snapshot.verify(directory)
            repo, rev, _ = snapshot.checkpoint(directory)
            print(f"Verified {repo}@{rev}")
            return
        spec = ModelSpec.resolve(args.model, args.backend, single=args.command == "run")
        configure(spec, args)
        if args.command == "batch":
            return run_batch(spec, args)
        if args.command == "serve":
            return serve(spec, args)
        return run_single(spec, args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
