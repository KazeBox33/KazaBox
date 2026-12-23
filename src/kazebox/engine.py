"""Single-request generation. The benchmark deliberately uses the same loop as the CLI."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter

from kazebox.cache import SessionState


@dataclass(frozen=True)
class Generation:
    tokens: tuple[int, ...]
    finish_reason: str
    ttft: float
    intervals: tuple[float, ...]

    @property
    def decode_tps(self):
        return len(self.intervals) / sum(self.intervals) if self.intervals else None


def generate(
    model,
    prompt: Sequence[int],
    max_new_tokens: int,
    *,
    chunk_size: int | None = None,
    stop_on_eos: bool = True,
    on_token: Callable[[int], None] | None = None,
) -> Generation:
    """Greedy decode. Sampling the last token does not write it back to the cache."""
    if not prompt or max_new_tokens <= 0:
        raise ValueError("Pass a non-empty prompt and a positive generation length")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if len(prompt) + max_new_tokens > model.shape.limit:
        raise ValueError("Prompt plus reserved generation exceeds model context")

    step = chunk_size or len(prompt)
    tokens, intervals = [], []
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

        for i in range(max_new_tokens):
            if i:
                scores = model.forward([tokens[-1]], state=state)
            token = scores.argmax().item()
            now = perf_counter()
            if i:
                intervals.append(now - previous)
            else:
                ttft = now - start
            previous = now
            tokens.append(token)
            if stop_on_eos and token == model.shape.eos:
                reason = "eos"
                break
            if on_token is not None:
                on_token(token)
    return Generation(tuple(tokens), reason, ttft, tuple(intervals))
