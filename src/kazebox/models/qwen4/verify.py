"""Exact target verification shared by suffix lookup and native multi-token prediction."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import pairwise

import mlx.core as mx

from kazebox.engine import greedy_token

# Keep a verifier's vector reductions local to this call, including inside the scheduler thread.
verifying = ContextVar("qwen4_verifying", default=None)


class Positions:
    """Short-lived state for one verification window. Keep only the accepted prefix."""

    def __init__(self):
        self.layers = []
        self.ple = None
        self.hidden = None

    def prefix(self, previous, tokens):
        n = len(tokens)
        assert len(self.layers) == len(previous.layers) and self.ple is not None
        return replace(
            previous,
            length=previous.length + n,
            history=(*previous.history, *tokens)[-2:],
            window=mx.contiguous(self.ple[:, n : n + 9]),
            layers=tuple(layer[n - 1] for layer in self.layers),
        )


@dataclass
class DraftStats:
    windows: int = 0
    offered: int = 0
    accepted: int = 0


def numbered_suffix(tokens, limit):
    """Continue a numbered list when the same separator follows consecutive numbers."""
    # Both pinned tokenizers use IDs 15..24 for individual decimal digits.
    fields = []
    for i, token in enumerate(tokens):
        if 15 <= token <= 24:
            if fields and fields[-1][1] == i:
                fields[-1][1] += 1
            else:
                fields.append([i, i + 1])

    def number(start, end):
        return int("".join(str(d - 15) for d in tokens[start:end]))

    # The most recent number may itself be incomplete (e.g. 9 -> 10).
    for (a, b), (c, d) in reversed(list(pairwise(fields[-3:]))):
        if not 2 <= c - b <= 32 or max(b - a, d - c) > 6:
            continue
        value = number(c, d)
        if value != number(a, b) + 1:
            continue
        separator = tokens[b:c]
        tail = tokens[d:]
        proposal = []
        while len(proposal) < len(tail) + limit:
            value += 1
            proposal.extend(separator)
            proposal.extend(15 + int(ch) for ch in str(value))
        if proposal[: len(tail)] == tail:
            return proposal[len(tail) : len(tail) + limit]
    return []


class Suffix:
    def __init__(self, prompt, width):
        self.ids = []
        self.ends = {}
        self.width = width
        self.start = len(prompt)
        self.stats = DraftStats()
        self.extend(prompt)

    def extend(self, tokens):
        for token in tokens:
            if len(self.ids) >= 3:
                key = tuple(self.ids[-3:])
                self.ends.setdefault(key, []).append(len(self.ids))
            self.ids.append(token)

    def propose(self, remaining):
        ids = self.ids
        # Reserve one output for the verifier itself. A repeated passage may have
        # a single changing field, so also try a match just before the last token.
        limit = min(remaining - 1, self.width - 1)
        if limit <= 0 or len(ids) < 4:
            return []
        series = numbered_suffix(ids[max(self.start, len(ids) - 96) :], limit)
        if series:
            return series
        for skip in (0, 1):
            end = len(ids) - skip
            candidates = self.ends.get(tuple(ids[end - 3 : end]), ())
            if skip:
                candidates = candidates[-17:-1]
            if not candidates:
                continue
            matches = []
            for i in candidates[-16:]:
                length = 3
                while length < min(i, 48) and ids[i - length - 1] == ids[end - length - 1]:
                    length += 1
                matches.append((length, i + skip))
            matches.sort(reverse=True)
            length, source = matches[0]
            if skip and (len(matches) < 2 or ids[source - 1] == ids[-1]):
                continue
            proposal = ids[source : source + limit]
            if len(matches) > 1 and (skip or matches[1][0] >= length - 1):
                # Don't guess past the first place two similar continuations disagree.
                peer = matches[1][1]
                for j, token in enumerate(proposal):
                    if peer + j >= len(ids) or ids[peer + j] != token:
                        return proposal[:j]
            elif length < 5:
                continue
            return proposal
        return []

    def step(self, model, state, remaining):
        guesses = self.propose(remaining)
        last = self.ids[-1]
        if not guesses:
            scores = model.forward([last], state=state)
            tokens = [greedy_token(scores).item()]
        else:
            tokens, _ = accept(model, state, last, guesses, self.stats)
        self.extend(tokens)
        return tokens


def accept(model, state, last, guesses, stats):
    previous = state.current
    row = [last, *guesses]
    predicted, positions = verify(model, state, row)
    n = next((i for i, t in enumerate(guesses) if t != predicted[i]), len(guesses))
    if n < len(guesses):
        # A truncated KV cache alone would leave DeltaNet and PLE in the future.
        state.restore(positions.prefix(previous, row[: n + 1]))
    stats.windows += 1
    stats.offered += len(guesses)
    stats.accepted += n
    return predicted[: n + 1], positions


def verify(model, state, row):
    if not 2 <= len(row) <= 8 or model.stable:
        raise ValueError("Verification requires 2..8 native decode positions")
    positions = Positions()
    mode = verifying.set(positions)
    previous = state.current
    try:
        scores = model.forward_batch([row], [state])[0]
        return greedy_token(scores).flatten().tolist(), positions
    except BaseException:
        state.restore(previous)
        raise
    finally:
        verifying.reset(mode)
