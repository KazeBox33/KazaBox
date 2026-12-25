"""One shared code prefix, different questions. Include file I/O in first-token time."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import mlx.core as mx

from benchmarks.common import fixed_input, swap_pages
from benchmarks.tiering import measure
from kazebox import snapshot
from kazebox.models.qwen4 import Qwen4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=snapshot.QWEN4_W4)
    parser.add_argument("--prefix", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--mtp-dir", type=Path, help="Verify adaptive MTP with a warm prefix")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 128 <= args.prefix <= 16384 or args.prefix % 128:
        parser.error("Use a multiple of 128 prefix tokens up to 16384")
    if not 2 <= args.tokens <= 512 or args.rounds < 1:
        parser.error("Use 2..512 output tokens and positive rounds")
    path = snapshot.resolve(args.model)
    if not snapshot.is_qwen4(path):
        parser.error("Requires Qwen4")
    snapshot.verify(path)
    tok = snapshot.tokenizer(path)
    prefix = fixed_input(tok, args.prefix)

    def prompt(i):
        question = f"\n# What is the result of calling check_{i}({i + 1})? Explain.\n"
        return prefix + tok.encode(question, add_special_tokens=False).ids

    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    mx.set_cache_limit(256 << 20)
    start = swap_pages()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    runs = []
    head = None
    if args.mtp_dir:
        from kazebox.models.qwen4.mtp import MTP

        head = MTP(args.mtp_dir)
    with (
        TemporaryDirectory(dir=args.output.parent) as folder,
        Qwen4.load(
            path,
            stable=False,
            expert_cache_mib=args.cache_mib,
            max_context=max(4096, args.prefix + 128 + args.tokens),
        ) as net,
    ):
        cache = Path(folder) / "prefix.safetensors"
        if head:
            head.prepare(net)
        saved = measure(net, prompt(0), args.tokens, prefix_cache=cache, mtp=head, mtp_depth=0)
        if saved["prefix"] != {"status": "saved", "tokens": args.prefix}:
            raise AssertionError(saved["prefix"])
        size = cache.stat().st_size
        modes = ["full", "hit"] if not head else ["full", "hit", "full-mtp", "hit-mtp"]
        for r in range(args.rounds):
            ids = prompt(r + 1)
            pair = {}
            shift = r % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                reuse = mode.startswith("hit")
                row = measure(
                    net, ids, args.tokens, prefix_cache=cache if reuse else None,
                    mtp=head if mode.endswith("-mtp") else None, mtp_depth=0,
                )
                if reuse and row["prefix"] != {"status": "hit", "tokens": args.prefix}:
                    raise AssertionError(row["prefix"])
                pair[mode] = row
                print(r, mode, round(row["ttft_ms"]), round(row["decode_tps"], 2), flush=True)
            if any(row["output_ids"] != pair["full"]["output_ids"] for row in pair.values()):
                raise AssertionError(f"Different output tokens at round {r}")
            runs.append(pair)
        summary = {
            mode: {
                key: median(row[mode][key] for row in runs)
                for key in ("ttft_ms", "decode_tps", "end_to_end_tps", "process_disk_read")
            }
            for mode in modes
        }
        report = dict(
            revision=net.revision,
            device=mx.device_info()["device_name"],
            mlx=mx.__version__,
            expert_cache_bytes=net.tier.budget.capacity if net.tier else None,
            saved=saved,
            prefix_bytes=size,
            runs=runs,
            summary=summary,
            swap_pages={k: v - start[k] for k, v in swap_pages().items()},
        )
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
