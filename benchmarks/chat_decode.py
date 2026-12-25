"""Same-prompt Qwen4 decoding with each engine's generation loop, one process at a time."""

import argparse
import json
import sys
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from time import perf_counter

from benchmarks.common import swap_pages
from benchmarks.qwen4 import isolated

BACKENDS = ["mlx-vlm", "kazebox", "kazebox-mtp"]


def vlm_generate(model, ids, count):
    import mlx.core as mx
    from mlx_vlm.generate.ar import generate_step

    tokens, times = [], []
    start = perf_counter()
    iterator = generate_step(
        mx.array([ids], mx.int32),
        model,
        None,
        None,
        temperature=0.0,
        max_tokens=count,
        prefill_step_size=128,
    )
    reason = "length"
    for token, _ in iterator:
        times.append(perf_counter())
        tokens.append(token)
        if token in (248044, 248046):
            reason = "eos"
            break
    iterator.close()
    # Do not charge the next request for outstanding lookahead on an EOS.
    mx.synchronize()
    return dict(
        output_ids=tokens,
        finish=reason,
        ttft_ms=(times[0] - start) * 1000,
        intervals_ms=[(v - u) * 1000 for u, v in pairwise(times)],
        seconds=times[-1] - start,
    )


def worker(path, name, spec):
    import mlx.core as mx

    mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    mx.set_cache_limit(256 << 20)
    if name == "mlx-vlm":
        from mlx_vlm.utils import load_model

        model = load_model(path, lazy=True)
        mx.eval(model.language_model.parameters())

        def run(ids):
            return vlm_generate(model, ids, spec["tokens"])
    else:
        from kazebox.engine import generate
        from kazebox.models.qwen4 import Qwen4
        from kazebox.models.qwen4.mtp import MTP

        model = Qwen4.load(path, stable=False)
        head = None
        if name == "kazebox-mtp":
            head = MTP(spec["mtp_dir"])
            head.prepare(model)

        def run(ids):
            out = generate(model, ids, spec["tokens"], mtp=head)
            return dict(
                output_ids=out.tokens,
                finish=out.finish_reason,
                ttft_ms=1000 * out.ttft,
                intervals_ms=[v * 1000 for v in out.intervals],
                seconds=out.ttft + sum(out.intervals),
                draft=out.draft,
            )

    prompts = spec["prompts"]
    run(next(iter(prompts.values())))
    mx.synchronize()
    mx.reset_peak_memory()
    before = swap_pages()
    rows = []
    keys = list(prompts)
    start = spec["round"] % len(keys)
    for key in keys[start:] + keys[:start]:
        row = run(prompts[key])
        rows.append(dict(name=key, round=spec["round"], **row))
    mx.synchronize()
    return dict(
        mlx=mx.__version__,
        device=mx.device_info()["device_name"],
        rows=rows,
        peak_mlx=mx.get_peak_memory(),
        swap={k: v - before[k] for k, v in swap_pages().items()},
        mlx_vlm=version("mlx-vlm") if name == "mlx-vlm" else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen4-35B-A3B"))
    parser.add_argument("--reference-python", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--mtp-dir", type=Path)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.model, args.worker, json.load(sys.stdin))))
        return

    import numpy as np

    from benchmarks.dialogue import PROMPTS, summary
    from benchmarks.pipeline import HOLDOUT
    from kazebox import snapshot
    from kazebox.cli import encode

    path = snapshot.resolve(args.model)
    if not snapshot.is_qwen4(path) or snapshot.is_w4(path):
        parser.error("Use the resident Qwen4 mixed checkpoint")
    if (
        not args.reference_python
        or not args.output
        or args.rounds < 1
        or not 2 <= args.tokens <= 512
    ):
        parser.error("Provide --reference-python, --output, positive rounds and 2..512 tokens")
    snapshot.verify(path)
    tok = snapshot.tokenizer(path)
    questions = (PROMPTS | HOLDOUT) if args.holdout else PROMPTS
    prompts = {k: encode(tok, q, model_id=snapshot.QWEN4) for k, q in questions.items()}
    spec = dict(prompts=prompts, tokens=args.tokens, mtp_dir=str(args.mtp_dir))
    backends = BACKENDS if args.mtp_dir else BACKENDS[:2]
    runs = {key: [] for key in backends}
    report = dict(revision=snapshot.checkpoint(path)[1], prompts=prompts, runs=runs, workers=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for rnd in range(args.rounds):
        order = rnd % len(backends)
        for name in backends[order:] + backends[:order]:
            python = args.reference_python if name == "mlx-vlm" else sys.executable
            result = isolated("benchmarks.chat_decode", python, path, name, spec | {"round": rnd})
            runs[name].extend(result.pop("rows"))
            report["workers"].append(dict(backend=name, round=rnd, **result))
            if any(result[k] != report["workers"][0][k] for k in ("device", "mlx")):
                raise ValueError("Workers must use the same device and MLX version")
            print(rnd, name, summary(runs[name]), flush=True)
            args.output.write_text(json.dumps(report, indent=2))
    report["summary"] = {}
    reference = runs["kazebox"]
    for name, rows in runs.items():
        pairs = zip(rows, reference, strict=True)
        exact = sum(
            (r["name"], r["round"], r["output_ids"]) == (q["name"], q["round"], q["output_ids"])
            for r, q in pairs
        )
        gaps = [v for r in rows for v in r["intervals_ms"]]
        report["summary"][name] = dict(
            **summary(rows),
            exact=exact,
            p95_ms=float(np.percentile(gaps, 95)) if gaps else None,
        )
        if name == "kazebox-mtp" and exact != len(rows):
            raise AssertionError("MTP changed the greedy output")
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
