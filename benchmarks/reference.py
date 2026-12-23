"""Produce, then independently replay, a local ground truth for P1. No network calls."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from kazebox import snapshot

DEFAULT_FILE = Path("artifacts/qwen3-reference.npz")
CASES = {
    "fact": ("The capital of France is", [785, 6722, 315, 9625, 374]),
    "python": ("def add(a, b):\n    return a", [750, 912, 2877, 11, 293, 982, 262, 470, 264]),
    "zh": (
        "用一句话说明 KV cache 的作用。",
        [11622, 105321, 66394, 84648, 6500, 43589, 100154, 1773],
    ),
}
STEPS = 8


def reference_model(directory):
    model, config = load_model(directory)
    if config["quantization"] != {"bits": 4, "group_size": 128}:
        raise ValueError("Expected Qwen3 affine W4/G128")
    return model


def last_logits(model, tokens, cache):
    # Avoid allocating [prompt length, vocabulary] on long benchmark requests.
    hidden = model.model(tokens, cache=cache)
    return model.model.embed_tokens.as_linear(hidden[:, -1:])


def capture(directory: Path) -> dict[str, np.ndarray]:
    snapshot.verify(directory)
    tokenizer = snapshot.tokenizer(directory)
    model = reference_model(directory)
    meta = {
        "repo": snapshot.REPO,
        "revision": snapshot.REVISION,
        "sha256": snapshot.SHA256,
        "versions": {k: version(k) for k in ("mlx", "mlx-lm", "tokenizers")},
        "steps": STEPS,
        "policy": "raw text, no special tokens, fixed-length greedy, EOS included",
    }
    arrays = {"metadata": np.array(json.dumps(meta, sort_keys=True))}
    for name, (prompt, pinned) in CASES.items():
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if ids != pinned:
            raise ValueError(f"Tokenizer drift on {name}: {ids}")
        tokens = mx.array([ids])
        arrays[f"{name}_input"] = np.array(ids, dtype=np.int32)
        h = model.model.embed_tokens(tokens)
        mask = create_attention_mask(h)
        hidden = [h]
        for layer in model.layers:
            h = layer(h, mask=mask)
            hidden.append(h)
        arrays[f"{name}_layers"] = np.array(mx.stack(hidden).astype(mx.float32))

        cache = make_prompt_cache(model)
        steps = []
        for _ in range(STEPS):
            scores = model(tokens, cache=cache)[:, -1, :]
            tokens = scores.argmax(axis=-1, keepdims=True)
            mx.eval(scores, tokens)
            steps.append(scores[0])
        logits = np.array(mx.stack(steps).astype(mx.float32))
        if not np.isfinite(logits).all():
            raise ValueError(f"Non-finite reference logits on {name}")
        arrays[f"{name}_logits"] = logits
        arrays[f"{name}_output"] = logits.argmax(axis=1).astype(np.int32)
        print(f"{name}: {arrays[f'{name}_output'].tolist()}")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_FILE)
    parser.add_argument(
        "--check", action="store_true", help="Compare without replacing the baseline"
    )
    args = parser.parse_args()
    if args.check and not args.output.is_file():
        parser.error("Create a reference before using --check")
    if not args.check and args.output.exists():
        parser.error("Reference already exists. Use --check or choose another --output")
    actual = capture(snapshot.resolve(args.model))
    if args.check:
        with np.load(args.output, allow_pickle=False) as saved:
            if set(saved.files) != set(actual):
                raise ValueError("The reference schema has changed")
            for name, values in actual.items():
                np.testing.assert_array_equal(values, saved[name], err_msg=name, strict=True)
        print("Reference replay: exact match for inputs, layers, logits and greedy tokens")
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as f:
            np.savez_compressed(f, **actual)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
