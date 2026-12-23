"""Single-request generation. The benchmark deliberately uses the same loop as the CLI."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from time import perf_counter

import mlx.core as mx

from kazebox.cache import SessionState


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


def _sample(model, scores, state, limit):
    selected = scores.argmax(keepdims=True)
    state.evaluate(selected)
    yield selected.item()

    # Keep one decode in flight. The GPU consumes its predecessor's argmax;
    # Python only waits for that predecessor when it needs to emit the token.
    for i in range(1, limit):
        next_scores = model._forward_ids(selected, state)
        pending = next_scores.argmax(keepdims=True)
        mx.async_eval(pending)
        if i > 1:
            yield selected.item()
        selected = pending
    if limit > 1:
        yield selected.item()


def generate(
    model,
    prompt: Sequence[int],
    max_new_tokens: int,
    *,
    chunk_size: int | None = None,
    stop_on_eos: bool = True,
    on_token: Callable[[int], None] | None = None,
) -> Generation:
    """Greedy decode. A speculative step after an early EOS is never emitted."""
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
    with SessionState(model.shape, len(prompt) + max_new_tokens - 1) as state:
        for offset in range(0, len(prompt), step):
            part = prompt[offset : offset + step]
            if offset + len(part) < len(prompt):
                model.forward(part, state=state, cache_only=True)
                state.evaluate()
            else:
                scores = model.forward(part, state=state)

        for token in _sample(model, scores, state, max_new_tokens):
            arrivals.append(perf_counter())
            tokens.append(token)
            if stop_on_eos and token == model.shape.eos:
                reason = "eos"
                break
            if on_token is not None:
                on_token(token)
    return Generation.from_times(tokens, reason, start, arrivals)
