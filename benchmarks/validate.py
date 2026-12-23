"""Compare our forward pass with a local MLX-LM recording, not another KazeBox backend."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.reference import CASES, DEFAULT_FILE
from kazebox import snapshot
from kazebox.cache import SessionState
from kazebox.engine import generate
from kazebox.models.qwen3 import Qwen3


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
    error = np.max(np.abs(actual - expected), axis=(1, 2))
    scores = np.array(logits.astype(mx.float32))
    truth = record[f"{name}_logits"][0]
    print(
        f"{name}: layers={len(trace) - 1}, max hidden error={error.max():.5g}, "
        f"max logit error={np.max(np.abs(scores - truth)):.5g}, top1={scores.argmax()}"
    )
    np.testing.assert_allclose(actual, expected, atol=0.0, rtol=0.0)
    # The reference projects every position at once; our final GEMV only needs one.
    np.testing.assert_allclose(scores, truth, atol=0.0625, rtol=0)
    np.testing.assert_equal(scores.argmax(), truth.argmax())


def check_decode(model, record, name):
    ids = record[f"{name}_input"].tolist()
    sequence = record[f"{name}_output"].tolist()
    expected = record[f"{name}_logits"]
    greedy = generate(model, ids, len(sequence), stop_on_eos=False)
    np.testing.assert_array_equal(greedy.tokens, sequence)
    recompute_errors = []
    with SessionState(model.shape, len(ids) + len(sequence)) as cache:
        for i, token in enumerate(sequence):
            logits = model.forward(ids if i == 0 else ids[-1:], state=cache)
            cached = np.array(logits.astype(mx.float32))
            np.testing.assert_allclose(cached, expected[i], rtol=0, atol=0.0625 if i == 0 else 0)
            full = np.array(model.forward(ids).astype(mx.float32))
            np.testing.assert_equal(full.argmax(), token)
            recompute_errors.append(np.abs(cached - full).mean())
            ids.append(token)
    print(
        f"{name}: cached and recomputed top1 match {len(sequence)} steps; "
        f"worst step mean absolute difference={max(recompute_errors):.4g}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reference", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args()
    directory = snapshot.resolve(args.model)
    snapshot.verify(directory)
    with np.load(args.reference, allow_pickle=False) as record:
        if json.loads(record["metadata"].item())["sha256"] != snapshot.SHA256:
            raise ValueError("Reference uses another checkpoint")
        model = Qwen3.load(directory)
        for name in CASES:
            check_layers(model, record, name)
            check_decode(model, record, name)


if __name__ == "__main__":
    main()
