"""Check the exact TinyLLM source tree and replay Qwen3 in two isolated processes."""

import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

NATIVE = Path(__file__).resolve().parents[1] / "src/kazebox/extensions"


def native_files(root: Path):
    paths = [root / "bindings.cpp", root / "CMakeLists.txt"]
    paths.extend(p for p in (root / "src").iterdir() if p.suffix in (".cpp", ".metal", ".h"))
    return {str(p.relative_to(root)): p.read_bytes() for p in paths}


def compare_sources(source: Path):
    original = native_files(source / "src/extensions")
    current = native_files(NATIVE)
    changed = [p for p in original.keys() | current.keys() if original.get(p) != current.get(p)]
    if changed:
        raise AssertionError(f"Native sources differ: {sorted(changed)}")
    print(f"Identical native files: {len(current)}", flush=True)


def original_model_class(source: Path):
    """Import the learning checkout only inside its own worker process."""
    sys.path[:0] = [str(source / "src"), str(source)]
    from extensions import tiny_llm_ext
    from tiny_llm.qwen3_week3 import Qwen3ModelWeek3

    check_extension(tiny_llm_ext, source / "src/extensions")
    return Qwen3ModelWeek3


def check_extension(package, root: Path):
    module = Path(package._ext.__file__).resolve()
    if module.parent != root / "tiny_llm_ext":
        raise RuntimeError(f"Unexpected native extension: {module}")
    print(f"Native extension: {module}", file=sys.stderr)


def fingerprint(x):
    import mlx.core as mx
    import numpy as np

    if x.dtype != mx.bfloat16 or not mx.all(mx.isfinite(x)).item():
        raise AssertionError("Expected finite BF16 activations")
    raw = np.asarray(mx.contiguous(x).view(mx.uint16))
    return [list(x.shape), hashlib.sha256(raw.tobytes()).hexdigest()]


def worker(source, directory, engine, backend):
    import mlx.core as mx

    from benchmarks.reference import CASES, reference_model
    from benchmarks.run import fixed_input
    from kazebox import snapshot

    trace = []

    def record(layer):
        def traced(*args, **kwargs):
            out = layer(*args, **kwargs)
            if len(trace) < 37:
                trace.append(out[0])
            return out

        return traced

    if engine == "tinyllm":
        model = original_model_class(source)(reference_model(directory))
        head = model.embedding.as_linear
        model.embedding = record(model.embedding)
        model.embedding.as_linear = head
        model.layers_inner = [record(layer) for layer in model.layers_inner]
    else:
        from kazebox.backends.metal import MetalOps
        from kazebox.engine import generate, greedy_token
        from kazebox.extensions import tiny_llm_ext
        from kazebox.models.qwen3 import Qwen3

        check_extension(tiny_llm_ext, NATIVE)
        model = Qwen3.load(directory, MetalOps(mode=backend))
        if backend == "metal-w4" and not model.ops.use_w4:
            raise RuntimeError("The W4 parity run requires the M5 prefill kernel")

    tokenizer = snapshot.tokenizer(directory)
    workloads = [(name, [ids], 8) for name, (_, ids) in CASES.items()]
    for length in (512, 2048):
        ids = fixed_input(tokenizer, length)
        workloads.append((str(length), [ids], 128))
        stride = length // 2 - 18
        chunks = [ids[i : i + stride] for i in range(0, length, stride)]
        workloads.append((f"{length}-chunked", chunks, 8))

    results = {}
    for name, chunks, count in workloads:
        trace.clear()
        tokens, logits = [], []
        if engine == "kazebox":
            model.ops.calls.clear()
        with ExitStack() as stack:
            if engine == "tinyllm":
                cache = model.create_kv_cache()
                for layer in cache:
                    stack.callback(layer.release)
            else:
                capacity = sum(map(len, chunks)) + count - 1
                cache = stack.enter_context(model.create_kv_cache(capacity))
            offset = 0
            for step in range(len(chunks) + count - 1):
                part = chunks[step] if step < len(chunks) else tokens[-1:]
                if engine == "tinyllm":
                    scores = model(mx.array([part]), offset, cache, logits_to_keep=1)[0, 0]
                else:
                    scores = model.forward(part, state=cache, trace=trace if step == 0 else None)
                logits.append(fingerprint(scores))
                if step >= len(chunks) - 1:
                    if engine == "tinyllm":
                        logprobs = scores - mx.logsumexp(scores, keepdims=True)
                        token = mx.argmax(logprobs, axis=-1).astype(mx.int32)
                    else:
                        token = greedy_token(scores)
                    tokens.append(token.item())
                offset += len(part)
            if len(trace) != 37 or len(tokens) != count:
                raise AssertionError(f"Incomplete trace for {name}")
            results[name] = {
                "prefill": [fingerprint(x) for x in trace],
                "logits": logits,
                "tokens": tokens,
            }
        if engine == "kazebox":
            large = sum(len(chunk) >= 128 for chunk in chunks)
            expected = large * 7 * model.shape.layers if backend == "metal-w4" else 0
            if model.ops.calls["gemm_g128"] != expected or model.ops.calls["paged_mpp"]:
                raise AssertionError(f"Unexpected dispatch on {name}: {model.ops.calls}")
            streamed = []
            result = generate(
                model,
                [token for chunk in chunks for token in chunk],
                count,
                chunk_size=len(chunks[0]),
                stop_on_eos=False,
                on_token=streamed.append,
            )
            if streamed != tokens or result.tokens != tuple(tokens):
                raise AssertionError(f"Streaming diverged from serial replay on {name}")
    print(json.dumps(results))


def batch_worker(source, directory, engine, backend):
    """Replay Week 3's public batch_generate, observing tokens before detokenization."""
    if engine == "tinyllm":
        from mlx_lm import load

        cls = original_model_class(source)
        from tiny_llm import batch

        weights, tokenizer = load(str(directory))
        model = cls(weights)
    else:
        from kazebox import batch, snapshot
        from kazebox.backends.metal import MetalOps
        from kazebox.extensions import tiny_llm_ext
        from kazebox.models.qwen3 import Qwen3

        check_extension(tiny_llm_ext, NATIVE)
        model = Qwen3.load(directory, MetalOps(mode=backend))
        tokenizer = snapshot.tokenizer(directory)
    prompts = [
        "Hello, this is",
        "def fibonacci(n):\n    ",
        "你好，介绍一下你自己。",
        "A = 42\nB = 3\nC = A + B\nprint(",
    ]
    tokens = [[] for _ in prompts]
    original = batch.Request.decode_done

    def record(request, token, *args, **kwargs):
        tokens[request.prompt_idx].append(token)
        return original(request, token, *args, **kwargs)

    with patch.object(batch.Request, "decode_done", record), redirect_stdout(None):
        result = batch.batch_generate(model, tokenizer, prompts, 40, 2, 6)
    if any(p.num_pages != p.num_free_pages for p in model.page_pools):
        raise AssertionError(f"{engine} retained live KV pages")
    print(json.dumps({"batch": {"tokens": tokens, "completion_order_and_text": result}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tinyllm", required=True, type=Path, help="Trusted local learning checkout"
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--batch", action="store_true", help="Replay the Week 3 batching loop")
    parser.add_argument(
        "--backend",
        choices=("metal-base", "metal-w4"),
        default="metal-base",
        help="Compare the original native path or only the W4 optimization bit for bit",
    )
    parser.add_argument("--worker", choices=("tinyllm", "kazebox"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.tinyllm.expanduser().resolve()
    if args.worker:
        run = batch_worker if args.batch else worker
        run(root, args.model, args.worker, args.backend)
        return
    compare_sources(root)
    if args.sources_only:
        return
    from kazebox import snapshot

    directory = snapshot.resolve(args.model)
    snapshot.verify(directory)
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "benchmarks.parity",
        "--tinyllm",
        str(root),
        "--model",
        str(directory),
        "--backend",
        args.backend,
        *(["--batch"] if args.batch else []),
        "--worker",
    ]
    # Both libraries register the same MLX name. Never compare them in one process.
    original, current = (
        json.loads(subprocess.check_output([*cmd, key], text=True))
        for key in ("tinyllm", "kazebox")
    )
    if original.keys() != current.keys():
        raise AssertionError("Different workloads")
    for case, expected in original.items():
        for field, values in expected.items():
            for i, (a, b) in enumerate(zip(values, current[case][field], strict=True)):
                if a != b:
                    raise AssertionError(f"{case} {field}[{i}] differs: {a} vs {b}")
        if case == "batch":
            order = [i for i, _ in expected["completion_order_and_text"]]
            print(
                f"Batch: {sum(map(len, expected['tokens']))} tokens and text match, "
                f"completion order {order}; all pages released"
            )
            continue
        print(
            f"{case}: exact match for 37 prefill tensors, "
            f"{len(expected['logits'])} full logits vectors and {len(expected['tokens'])} tokens"
        )


if __name__ == "__main__":
    main()
