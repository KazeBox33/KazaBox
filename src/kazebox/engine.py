"""Single-request generation. The benchmark deliberately uses the same loop as the CLI."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from time import perf_counter

import mlx.core as mx


@dataclass(frozen=True)
class Generation:
    tokens: tuple[int, ...]
    finish_reason: str
    ttft: float
    intervals: tuple[float, ...]

    @classmethod
    def from_times(cls, tokens, reason, start, arrivals):
        if not arrivals or len(tokens) != len(arrivals):
            raise ValueError("Each generated token must have one arrival time")
        intervals = tuple(second - first for first, second in pairwise(arrivals))
        return cls(tuple(tokens), reason, arrivals[0] - start, intervals)

    @property
    def decode_tps(self):
        return len(self.intervals) / sum(self.intervals) if self.intervals else None


def greedy_token(scores: mx.array) -> mx.array:
    # Match TinyLLM simple_generate_with_kv_cache, including BF16 rounding.
    logprobs = scores - mx.logsumexp(scores, keepdims=True)
    return mx.argmax(logprobs, keepdims=True).astype(mx.int32)


def generate(
    model,
    prompt: Sequence[int],
    max_new_tokens: int,
    *,
    chunk_size: int | None = None,
    stop_on_eos: bool = True,
    on_token: Callable[[int], None] | None = None,
) -> Generation:
    """Generate synchronously, checking EOS before issuing the next decode."""
    if not prompt or type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("Pass a non-empty prompt and a positive generation length")
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
        raise ValueError("chunk_size must be positive")
    if len(prompt) + max_new_tokens > model.shape.limit:
        raise ValueError("Prompt plus reserved generation exceeds model context")

    step = chunk_size or 2048
    tokens, arrivals = [], []
    reason = "length"
    start = perf_counter()
    capacity = len(prompt) + max_new_tokens - 1
    with model.create_kv_cache(capacity) as state:
        for offset in range(0, len(prompt), step):
            part = prompt[offset : offset + step]
            if offset + len(part) < len(prompt):
                model.forward(part, state=state, cache_only=True)
                state.evaluate()
            else:
                scores = model.forward(part, state=state)

        for i in range(max_new_tokens):
            selected = greedy_token(scores)
            if i == 0:
                state.evaluate(selected)
            token = selected.item()
            arrivals.append(perf_counter())
            tokens.append(token)
            if stop_on_eos and token == model.shape.eos:
                reason = "eos"
                break
            if on_token is not None:
                on_token(token)
            if i + 1 < max_new_tokens:
                scores = model._forward_ids(selected, state)
    return Generation.from_times(tokens, reason, start, arrivals)
