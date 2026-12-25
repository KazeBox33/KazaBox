"""Native vLLM control for the unmodified official Qwen4 BF16 checkpoint."""

import argparse
import json
from statistics import median
from time import perf_counter

from benchmarks.common import cuda_prompts, timing, token_digest
from benchmarks.local_tasks import unseen
from kazebox import snapshot


def trial(engine, prompts, params, run, *, queued=False):
    # Native engine.step, no HTTP, template work or detokenization in the timer.
    responses = {f"{run}-{i}": ([], []) for i in range(len(prompts))}
    start = perf_counter()
    for key, row in zip(responses, prompts, strict=True):
        engine.add_request(key, {"prompt_token_ids": row}, params)
    while engine.has_unfinished_requests():
        for result in engine.step():
            tokens, times = responses[result.request_id]
            delta = result.outputs[0].token_ids
            if len(delta) > 1:
                raise RuntimeError("Expected single-step DELTA output, disable draft decoding")
            if delta:
                times.append(perf_counter())
                tokens.extend(delta)
    end = perf_counter()
    rows, timestamps = zip(*responses.values(), strict=True)
    return timing(start, end, timestamps, None if queued else params.max_tokens), list(rows)


def benchmark(args):
    import torch
    import vllm
    from vllm.sampling_params import RequestOutputKind

    path = snapshot.resolve(args.model)
    if not snapshot.is_official(path):
        raise ValueError("Use Qwen/Qwen4-35B-A3B BF16 for the native vLLM control")
    tokenizer = snapshot.tokenizer(path)
    start = perf_counter()
    llm = vllm.LLM(
        model=str(path),
        tokenizer=str(path / "tokenizer-compat"),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=args.context,
        max_num_batched_tokens=args.chunk,
        max_num_seqs=max(args.batch),
        gpu_memory_utilization=args.memory,
        enforce_eager=args.eager,
        enable_prefix_caching=False,
        cpu_offload_gb=args.offload,
        cpu_offload_params={"experts"},
        engram_config={"disk_offload": True},
        language_model_only=True,
        load_format="safetensors",
        safetensors_load_strategy="lazy",
    )
    print(
        json.dumps(
            {
                "engine": "vLLM",
                "version": vllm.__version__,
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "revision": snapshot.BF16_REVISION,
                "context": args.context,
                "chunk": args.chunk,
                "eager": args.eager,
                "offload_gib": args.offload,
                "load_and_setup_s": perf_counter() - start,
            }
        ),
        flush=True,
    )
    params = vllm.SamplingParams(
        temperature=0,
        max_tokens=args.output,
        ignore_eos=not args.queued,
        stop_token_ids=[248044, 248046] if args.queued else None,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )
    if args.unseen or args.queued:

        def run(rows, tag):
            return trial(llm.llm_engine, rows, params, tag, queued=args.queued)

        stats = unseen(tokenizer, run, args.batch[0], args.output, queued=args.queued)
        print(json.dumps(stats), flush=True)
        return
    for length in args.length:
        for n in args.batch:
            prompts = cuda_prompts(tokenizer, n, length, args.mixed_code)
            tag = f"{length}-{n}"
            cold, expected = trial(llm.llm_engine, prompts, params, tag)
            runs = []
            divergence = []
            for i in range(args.repeat):
                metrics, outputs = trial(llm.llm_engine, prompts, params, f"{tag}-{i}")
                if outputs != expected:
                    if not args.report_divergence:
                        raise AssertionError("Greedy tokens changed on an identical replay")
                    for j, (reference, actual) in enumerate(zip(expected, outputs, strict=True)):
                        if reference != actual:
                            first = next(
                                k
                                for k, (a, b) in enumerate(zip(reference, actual, strict=True))
                                if a != b
                            )
                            divergence.append([i, j, first])
                runs.append(metrics)
            print(
                json.dumps(
                    {
                        "input": [len(row) for row in prompts] if args.mixed_code else length,
                        "batch": n,
                        "output": args.output,
                        "repeats": len(runs),
                        "input_hash": token_digest(prompts),
                        "divergence": divergence,
                        "output_hash": token_digest(expected),
                        "first_run_ttft_ms": round(cold["ttft_ms"], 3),
                        **{k: round(median(r[k] for r in runs), 3) for k in runs[0]},
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=snapshot.BF16_REPO)
    p.add_argument("--length", type=int, nargs="+", default=[32, 128])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    p.add_argument("--output", type=int, default=32)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--memory", type=float, default=0.95)
    p.add_argument("--offload", type=float, default=49)
    p.add_argument("--eager", action="store_true")
    p.add_argument(
        "--report-divergence",
        action="store_true",
        help="Diagnostic only: report [repeat, request, first changed token] instead of failing",
    )
    p.add_argument("--mixed-code", action="store_true")
    chat = p.add_mutually_exclusive_group()
    chat.add_argument("--unseen", action="store_true", help="16 held-out local chat questions")
    chat.add_argument("--queued", action="store_true", help="Queue 16 questions and stop at EOS")
    args = p.parse_args()
    if (args.unseen or args.queued) and (len(args.batch) != 1 or args.mixed_code):
        p.error("Chat needs one batch size and no other workload")
    if args.output < 2 or args.repeat < 1 or min(args.batch) < 1:
        p.error("Need at least two generated tokens, one request and one timed run")
    benchmark(args)
