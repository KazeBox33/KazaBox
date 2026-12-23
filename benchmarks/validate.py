"""Replay a local MLX-LM recording and optionally trace longer live comparisons."""

import argparse
import json
from collections import deque
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.reference import CASES, DEFAULT_FILE, STEPS, reference_model
from benchmarks.run import digest, fixed_input
from kazebox import snapshot
from kazebox.backends.metal import MetalOps
from kazebox.backends.mlx import MLXOps
from kazebox.cache import SessionState
from kazebox.engine import generate
from kazebox.models.qwen3 import Qwen3
from kazebox.models.weights import Weights


def cosine(a, b):
    a, b = a.ravel(), b.ravel()
    similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    if not np.isfinite(similarity) or similarity < 0.99:
        raise AssertionError(f"Low cosine similarity: {similarity}")
    return float(similarity)


def check_layers(model, record, name):
    trace = []
    tokens = record[f"{name}_input"].tolist()
    if tokens != CASES[name][1]:
        raise ValueError("Wrong reference inputs")
    logits = model.forward(tokens, trace=trace)
    mx.eval(logits)
    actual = np.array(mx.stack(trace).astype(mx.float32))
    expected = record[f"{name}_layers"][:, 0]
    if actual.shape != expected.shape:
        raise ValueError("Layer count or hidden shape changed")
    similarities = [cosine(a, b) for a, b in zip(actual, expected, strict=True)]
    scores = np.array(logits.astype(mx.float32))
    truth = record[f"{name}_logits"][0]
    agreement = cosine(scores, truth)
    print(
        f"{name}: layers={len(trace) - 1}, min hidden cosine={min(similarities):.6f}, "
        f"logits cosine={agreement:.6f}, max logit error={np.max(np.abs(scores - truth)):.5g}, "
        f"top1={scores.argmax()}"
    )
    if model.ops.name == "mlx":
        np.testing.assert_array_equal(actual, expected)
        # The reference projects every position at once; our final GEMV only needs one.
        np.testing.assert_allclose(scores, truth, atol=0.0625, rtol=0)
    np.testing.assert_equal(scores.argmax(), truth.argmax())


def check_decode(model, record, name):
    ids = record[f"{name}_input"].tolist()
    sequence = record[f"{name}_output"].tolist()
    expected = record[f"{name}_logits"]
    if expected.shape != (STEPS, model.shape.vocab):
        raise ValueError("Wrong number or shape of reference logits")
    np.testing.assert_array_equal(sequence, expected.argmax(axis=1))
    greedy = generate(model, ids, len(sequence), stop_on_eos=False)
    if model.ops.name == "mlx":
        np.testing.assert_array_equal(greedy.tokens, sequence)
    recompute_errors, similarities, hits = [], [], 0
    with SessionState(model.shape, len(ids) + len(sequence)) as cache:
        for i, token in enumerate(sequence):
            logits = model.forward(ids if i == 0 else ids[-1:], state=cache)
            cached = np.array(logits.astype(mx.float32))
            if model.ops.name == "mlx":
                np.testing.assert_allclose(
                    cached, expected[i], rtol=0, atol=0.0625 if i == 0 else 0
                )
            similarities.append(cosine(cached, expected[i]))
            hits += check_choice(i + 1, cached, expected[i])
            full = np.array(model.forward(ids).astype(mx.float32))
            cosine(cached, full)
            if model.ops.name == "mlx":
                np.testing.assert_equal(full.argmax(), token)
            recompute_errors.append(np.abs(cached - full).mean())
            # Feed the same token even if greedy choices diverge. Otherwise later
            # scores would be conditioned on different histories.
            ids.append(token)
    if hits < len(sequence) - 1:
        raise AssertionError("Too many top-1 mismatches on the fixed prefix")
    matches = sum(a == b for a, b in zip(greedy.tokens, sequence, strict=True))
    print(
        f"{name}: fixed-prefix top1={hits}/{len(sequence)}, greedy={matches}/{len(sequence)}, "
        f"min cosine={min(similarities):.6f}, "
        f"worst step mean absolute difference={max(recompute_errors):.4g}"
    )


def check_context(model, tokenizer, length):
    ids = fixed_input(tokenizer, length)
    reference = Qwen3(model.weights, MLXOps())
    steps = 4
    scores = np.array(model.forward(ids).astype(mx.float32))
    with (
        SessionState(model.shape, length + steps) as cache,
        SessionState(model.shape, length + steps) as control,
    ):
        # Force a page crossing and a non-zero RoPE offset for the final chunk.
        model.forward(ids[:-37], state=cache, cache_only=True)
        cache.evaluate()
        tail = np.array(model.forward(ids[-37:], state=cache).astype(mx.float32))
        expected = np.array(reference.forward(ids, state=control).astype(mx.float32))
        print(
            f"{length} tokens: full cosine={cosine(scores, expected):.6f}, "
            f"chunked cosine={cosine(tail, expected):.6f}, "
            f"top1 (MLX/full/chunked)={expected.argmax()}/{scores.argmax()}/{tail.argmax()}"
        )
        np.testing.assert_equal(scores.argmax(), expected.argmax())
        np.testing.assert_equal(tail.argmax(), expected.argmax())
        agreements = []
        for _ in range(steps):
            token = [int(expected.argmax())]
            expected = np.array(reference.forward(token, state=control).astype(mx.float32))
            resumed = np.array(model.forward(token, state=cache).astype(mx.float32))
            agreements.append(cosine(resumed, expected))
        print(f"{length} + {steps} decode steps: min cosine={min(agreements):.6f}")


def check_choice(step, actual, reference):
    chosen, target = actual.argmax(), reference.argmax()
    if chosen == target:
        return 1
    print(
        f"  step {step}: token IDs {target} vs {chosen}; "
        f"reference={reference[target]:.5g}/{reference[chosen]:.5g}, "
        f"candidate={actual[target]:.5g}/{actual[chosen]:.5g}"
    )
    if max(actual[chosen] - actual[target], reference[target] - reference[chosen]) > 0.25:
        raise AssertionError("Top-1 changed outside the near-tie window")
    return 0


def check_rollout(model, official, tokenizer, length):
    """Compare distributions on the exact history generated by MLX-LM."""
    from mlx_lm.generate import generate_step

    ids = fixed_input(tokenizer, length)
    # generate_step computes one token ahead, so keep raw logits in arrival order.
    pending = deque()

    def capture(_, logits):
        pending.append(logits[0])
        return logits

    count = 128
    outputs, similarities, distances = [], [], []
    matches = 0
    with SessionState(model.shape, length + count - 1) as cache:
        stream = generate_step(
            mx.array(ids), official, max_tokens=count, logits_processors=[capture]
        )
        for step, (token, _) in enumerate(stream, 1):
            a = pending.popleft().astype(mx.float32)
            b = model.forward(ids, state=cache).astype(mx.float32)
            # Raw logits include a common offset. A cosine outlier need not mean
            # the output distributions disagree; also report total variation.
            similarity = mx.sum(a * b) / (mx.linalg.norm(a) * mx.linalg.norm(b))
            tv = 0.5 * mx.sum(mx.abs(mx.softmax(a) - mx.softmax(b)))
            similarities.append(similarity.item())
            distances.append(tv.item())
            if token != a.argmax().item():
                raise AssertionError("Official token differs from captured logits")
            matches += check_choice(step, np.array(b), np.array(a))
            outputs.append(token)
            ids = [token]
    if len(outputs) != count or not np.isfinite([similarities, distances]).all():
        raise AssertionError("Incomplete or non-finite rollout")
    worst = int(np.argmin(similarities))
    print(
        f"{length} tokens vs MLX-LM: fixed-prefix top1={matches}/{count}, "
        f"mean cosine={np.mean(similarities):.6f}, min={similarities[worst]:.6f} "
        f"(step {worst + 1}, TV={distances[worst]:.6g}), "
        f"mean TV={np.mean(distances):.6g}, max TV={max(distances):.6g}, "
        f"reference output SHA256={digest(outputs)}"
    )
    if matches < count - 1 or np.mean(distances) > 0.01:
        raise AssertionError("Fixed-prefix rollout exceeded P1 regression tolerance")


def isolated_ops(name, metal):
    ops = MLXOps()
    reference = MLXOps()
    if name in ("gemv", "gemm"):

        def linear(x, w):
            path = "gemv" if x.shape[0] == 1 else "gemm"
            return (metal if name == path else reference).linear(x, w)

        ops.linear = linear
    else:
        # MLXOps.paged calls self.attention; keep dense-only swaps out of decode.
        ops.paged = reference.paged
        setattr(ops, name, getattr(metal, name))
        ops.uses_paged_cache = name == "paged"
    return ops


def isolate(weights, official, tokenizer):
    """Only for the 2048 + 128 workload: one full prefill followed by single rows."""
    for name in ("embed", "gemv", "gemm", "rms", "rope", "activate", "attention", "paged"):
        metal = MetalOps()
        ops = isolated_ops(name, metal)
        print(f"Isolated Metal operator: {name}", flush=True)
        check_rollout(Qwen3(weights, ops), official, tokenizer, 2048)
        if not metal.calls:
            raise AssertionError(f"Operator was never dispatched: {name}")
        print(f"  Metal calls: {dict(metal.calls)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reference", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--backend", choices=("mlx", "metal", "all"), default="all")
    parser.add_argument("--long", action="store_true", help="Check 512 and 2048 token contexts")
    parser.add_argument(
        "--rollout", action="store_true", help="Trace 128 steps per length against live MLX-LM"
    )
    parser.add_argument(
        "--isolate", action="store_true", help="Check one Metal substitution at a time on 2048+128"
    )
    args = parser.parse_args()
    if args.isolate and (args.backend != "all" or args.long or args.rollout):
        parser.error("Run --isolate separately from --backend, --long and --rollout")
    directory = snapshot.resolve(args.model)
    snapshot.verify(directory)
    if args.isolate:
        isolate(Weights.load(directory), reference_model(directory), snapshot.tokenizer(directory))
        return
    with np.load(args.reference, allow_pickle=False) as record:
        if json.loads(record["metadata"].item())["sha256"] != snapshot.SHA256:
            raise ValueError("Reference uses another checkpoint")
        base = Qwen3.load(directory, MLXOps())
        tokenization = snapshot.tokenizer(directory)
        official = reference_model(directory) if args.rollout else None
        for backend in ("mlx", "metal"):
            if args.backend not in ("all", backend):
                continue
            model = base if backend == "mlx" else Qwen3(base.weights, MetalOps())
            print(f"Backend: {backend}")
            for name in CASES:
                check_layers(model, record, name)
                check_decode(model, record, name)
            if args.long:
                for length in (512, 2048):
                    check_context(model, tokenization, length)
            if args.rollout:
                for length in (512, 2048):
                    check_rollout(model, official, tokenization, length)
            if backend == "metal":
                print(f"Metal calls: {dict(model.ops.calls)}")


if __name__ == "__main__":
    main()
