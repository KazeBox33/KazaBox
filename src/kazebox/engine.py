"""Single-request generation. The benchmark deliberately uses the same loop as the CLI."""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import mlx.core as mx


@dataclass(frozen=True)
class Generation:
    tokens: tuple[int, ...]
    finish_reason: str
    ttft: float
    intervals: tuple[float, ...]
    draft: dict | None = None
    prefix: dict | None = None

    @classmethod
    def from_times(cls, tokens, reason, start, arrivals, *, draft=None, prefix=None):
        if not arrivals or len(tokens) != len(arrivals):
            raise ValueError("Each generated token must have one arrival time")
        intervals = tuple(second - first for first, second in pairwise(arrivals))
        return cls(tuple(tokens), reason, arrivals[0] - start, intervals, draft, prefix)

    @property
    def decode_tps(self):
        return len(self.intervals) / sum(self.intervals) if self.intervals else None


def greedy_token(scores: mx.array) -> mx.array:
    # Match TinyLLM simple_generate_with_kv_cache, including BF16 rounding.
    logprobs = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
    return mx.argmax(logprobs, axis=-1, keepdims=True).astype(mx.int32)


def generate(
    model,
    prompt: Sequence[int],
    max_new_tokens: int,
    *,
    chunk_size: int | None = None,
    stop_on_eos: bool = True,
    on_token: Callable[[int], None] | None = None,
    lookup_window: int = 0,
    prefix_cache: Path | None = None,
    mtp=None,
    mtp_depth: int = 0,
) -> Generation:
    """Generate synchronously, checking EOS before issuing the next decode."""
    if not prompt or type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("Pass a non-empty prompt and a positive generation length")
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
        raise ValueError("chunk_size must be positive")
    if len(prompt) + max_new_tokens > model.shape.limit:
        raise ValueError("Prompt plus reserved generation exceeds model context")
    if type(lookup_window) is not int or lookup_window not in (0, 2, 3, 4, 5, 6, 7, 8):
        raise ValueError("Use 0 or a lookup window of 2..8")
    step = chunk_size or getattr(model, "chunk_size", 2048)
    proposer = prefix = None
    capture = {}
    if mtp is not None:
        from kazebox.models.qwen4 import Qwen4
        from kazebox.models.qwen4.mtp import MTP, Prediction

        if not isinstance(model, Qwen4) or model.stable or not isinstance(mtp, MTP):
            raise ValueError("Native MTP requires Qwen4 with mlx-native")
        if type(mtp_depth) is not int or not 0 <= mtp_depth <= 3 or lookup_window:
            raise ValueError("Use MTP depth 0..3 without suffix lookup")
        # Include the preceding chunk when the last prompt chunk is only a few IDs.
        capture["hidden"] = deque(maxlen=(model.chunk_size + step - 1) // step + 1)
    if prefix_cache is not None:
        from kazebox.models.qwen4 import Qwen4

        if not isinstance(model, Qwen4):
            raise ValueError("Disk prefix reuse requires Qwen4")
    if lookup_window:
        from kazebox.models.qwen4 import Qwen4
        from kazebox.models.qwen4.verify import Suffix

        if not isinstance(model, Qwen4) or model.stable:
            raise ValueError("Suffix verification requires Qwen4 with mlx-native")

    eos = getattr(model, "eos_token_ids", {model.shape.eos})
    tokens, arrivals = [], []
    reason = "length"
    start = perf_counter()
    capacity = len(prompt) + max_new_tokens - 1
    with model.create_kv_cache(capacity) as state:
        tail = prompt
        if prefix_cache is not None:
            status = state.prepare_prefix(model, prompt, step, Path(prefix_cache))
            prefix = dict(status=status, tokens=state.length)
            tail = prompt[state.length :]
        if getattr(model, "tier", None) is not None and len(tail) > step:
            scores = model.prefill(tail, state, step, **capture)
        else:
            for offset in range(0, len(tail), step):
                part = tail[offset : offset + step]
                if offset + len(part) < len(tail):
                    model.forward(part, state=state, cache_only=True, **capture)
                    state.evaluate()
                else:
                    scores = model.forward(part, state=state, **capture)

        selected = greedy_token(scores)
        state.evaluate(selected)
        window = [selected.item()]
        if lookup_window:
            proposer = Suffix(prompt, lookup_window)
            proposer.extend(window)
        elif mtp is not None:
            parts = list(capture.pop("hidden"))
            hidden = parts[-1] if len(parts) == 1 else mx.concatenate(parts, axis=1)
            # A prefix snapshot contains the target's state, not the draft's hidden rows.
            # Seed the draft only with the fresh tail. Positions still use state.length.
            proposer = Prediction(mtp, mtp_depth, hidden[:, -model.chunk_size :], tail, window[0])
            del parts, hidden
        while True:
            for token in window:
                arrivals.append(perf_counter())
                tokens.append(token)
                if stop_on_eos and token in eos:
                    reason = "eos"
                    break
                if on_token is not None:
                    on_token(token)
            remaining = max_new_tokens - len(tokens)
            if not remaining or reason == "eos":
                break
            if proposer is not None:
                window = proposer.step(model, state, remaining)
            else:
                if hasattr(model, "_forward_ids"):
                    scores = model._forward_ids(selected, state)
                else:
                    scores = model.forward([token], state=state)
                selected = greedy_token(scores)
                window = [selected.item()]
    draft = asdict(proposer.stats) if proposer is not None else None
    return Generation.from_times(tokens, reason, start, arrivals, draft=draft, prefix=prefix)
