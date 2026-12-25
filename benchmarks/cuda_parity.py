"""Compare CUDA logits with the same W4 checkpoint on a Mac. No text-only proxy."""

import argparse
from pathlib import Path

import numpy as np

from kazebox import LLM, snapshot
from kazebox.cli import encode

QUESTIONS = (
    "法国的首都是什么？只回答城市名。",
    "What is 17 plus 25? Respond with the number only.",
    "用一句话解释为什么天空是蓝色的。",
    "Write a short Python function to reverse a string.",
    "翻译成英文：我喜欢学习计算机科学。",
    "Continue the sequence: 2, 4, 8, 16,",
    "Name the largest planet in our solar system.",
    "请写出水的化学式。",
)


def run(backend, steps, teacher=None):
    if backend == "mlx-native":
        import mlx.core as mx

        mx.set_cache_limit(256 << 20)
        mx.set_memory_limit(min(mx.get_memory_limit(), 17 << 30))
    with LLM(
        snapshot.QWEN4_W4, backend=backend, max_num_seqs=1, enable_prefix_caching=False
    ) as llm:
        model = llm.engine.model
        scores = []
        for index, question in enumerate(QUESTIONS):
            prompt = encode(llm.tokenizer, question, model_id=snapshot.QWEN4)
            state = model.create_kv_cache(len(prompt) + steps)
            row = prompt
            generated = []
            try:
                for step in range(steps):
                    value = model.forward_batch([row], [state])
                    if backend == "cuda":
                        logit = value[0].float().cpu().numpy()
                    else:
                        logit = np.asarray(value[0].astype(mx.float32))
                    if not np.isfinite(logit).all():
                        raise ArithmeticError("Non-finite logits")
                    scores.append(logit)
                    prediction = int(logit.argmax())
                    row = [prediction if teacher is None else int(teacher[index, step])]
                    generated.append(prediction)
            finally:
                state.close()
            print(question, llm.tokenizer.decode(generated), flush=True)
    return np.stack(scores).reshape(len(QUESTIONS), steps, -1)


def compare(ref, actual, *, forced=False):
    if ref.shape != actual.shape:
        raise ValueError("Use the same number of decode steps")
    # Only compare logits conditioned on identical inputs, including the first disagreement.
    match = ref.argmax(-1) == actual.argmax(-1)
    valid = np.ones_like(match)
    if not forced:
        valid[:, 1:] = np.logical_and.accumulate(match[:, :-1], axis=1)
    a, b = ref[valid], actual[valid]
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    cosine = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    print(
        f"first token {match[:, 0].sum()}/{len(match)}, same-history top1 {match[valid].sum()}/{valid.sum()}, "
        f"centered cosine mean={cosine.mean():.5f} min={cosine.min():.5f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "mlx-native"))
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument(
        "--teacher-force", action="store_true", help="Always feed the reference argmax"
    )
    args = parser.parse_args()
    if args.steps < 1 or (args.teacher_force and not args.compare):
        parser.error("Use positive steps and provide --compare for teacher forcing")
    ref = np.load(args.compare, allow_pickle=False) if args.compare else None
    if ref is not None and (ref.ndim != 3 or ref.shape[:2] != (len(QUESTIONS), args.steps)):
        parser.error("Expected the same questions and number of steps as the reference")
    teacher = ref.argmax(-1) if args.teacher_force else None
    out = run(args.backend, args.steps, teacher)
    if args.save:
        np.save(args.save, out)
    if ref is not None:
        compare(ref, out, forced=args.teacher_force)
