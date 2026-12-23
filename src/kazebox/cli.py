"""Local, single-turn text generation with a pinned Qwen3 tokenizer."""

import argparse
import sys
from pathlib import Path

from tokenizers.decoders import DecodeStream

from kazebox import snapshot
from kazebox.backends.mlx import MLXOps
from kazebox.engine import generate
from kazebox.models.qwen3 import Qwen3


def encode(tokenizer, prompt, *, raw=False):
    if not prompt.strip():
        raise ValueError("Prompt must contain text")
    if not raw:
        # Qwen3 single-user chat template with enable_thinking=False.
        prompt = (
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    run = actions.add_parser("run", help="Stream a greedy response")
    run.add_argument("prompt", help="Text for one user turn")
    run.add_argument("--max-tokens", type=int, default=128)
    run.add_argument(
        "--backend", choices=["metal", "metal-base", "metal-w4", "mlx"], default="metal"
    )
    run.add_argument(
        "--chunk-size", type=int, help="Maximum prompt tokens per forward (default 2048)"
    )
    run.add_argument("--raw", action="store_true", help="Do not apply the chat template")
    run.add_argument("--stats", action="store_true", help="Print generation metrics to stderr")
    check = actions.add_parser(
        "verify", help="Verify local weights and tokenizer against P1 hashes"
    )
    for sub in (run, check):
        sub.add_argument(
            "--model", type=Path, help="Local directory, defaults to the pinned HF cache"
        )
    args = parser.parse_args()
    try:
        directory = snapshot.resolve(args.model)
        if args.command == "verify":
            snapshot.verify(directory)
            print(f"Verified {snapshot.REPO}@{snapshot.REVISION}")
            return
        tokenizer = snapshot.tokenizer(directory)
        ids = encode(tokenizer, args.prompt, raw=args.raw)
        if args.backend == "mlx":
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

        result = generate(model, ids, args.max_tokens, chunk_size=args.chunk_size, on_token=emit)
        print(flush=True)
        if args.stats:
            speed = f"{result.decode_tps:.2f} tok/s" if result.decode_tps else "n/a"
            print(
                f"{model.ops.name}: input={len(ids)}, generated={len(result.tokens)}, "
                f"stop={result.finish_reason}, TTFT={result.ttft * 1000:.1f} ms, decode={speed}",
                file=sys.stderr,
            )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
