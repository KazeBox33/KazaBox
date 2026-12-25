"""Adapt a hybrid text session to the existing decode-first scheduler."""

from collections import OrderedDict
from dataclasses import dataclass
from weakref import WeakSet

from kazebox.scheduler import PAGE_SIZE, blocks


@dataclass(frozen=True)
class HybridBudget:
    max_blocks: int
    sequences: int
    prefix_slots: int
    context: int

    @property
    def prefix_limit(self):
        # Never pin several full long contexts just to reuse the system prompt.
        return min(self.context, 16384)

    @property
    def kv_bytes(self):
        # Each active sequence has 30 recurrent matrices + convolution windows
        # and a PLE window. Only the ten QSA layers grow with the sequence.
        fixed = 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2) + 9 * 8192 * 2
        fixed += 10 * 3 * 128 * 2  # incomplete index tails
        per_token = 10 * (2 * 2 * 256 * 2 + 128 * 2 // 4)
        active = min(self.max_blocks * PAGE_SIZE, self.sequences * self.context)
        return (self.sequences + self.prefix_slots) * fixed + (
            active + self.prefix_slots * self.prefix_limit
        ) * per_token


class HybridBlocks:
    """Logical admission blocks. Sharing only K/V would lose the causal recurrence."""

    def __init__(self, budget, *, fixed_prefill=None, replay=False):
        self.max_blocks = budget.max_blocks
        self.fixed_prefill = fixed_prefill
        self.replay = replay
        self.prefix_slots = budget.prefix_slots
        self.prefix_limit = budget.prefix_limit
        self.prefixes = OrderedDict()
        self.live = WeakSet()
        self.hits = 0

    @property
    def used(self):
        return sum(blocks(state.length) for state in self.live)

    @property
    def allocated_bytes(self):
        snapshots = {id(s.current): s.current for s in self.live if s.current is not None}
        snapshots.update({id(s): s for s in self.prefixes.values()})
        return sum(snapshot.nbytes for snapshot in snapshots.values())

    def reserve(self, count):
        if self.fixed_prefill and not self.replay:
            # reuse() has registered the candidate already. Reserve the full
            # history up front to avoid replaying it with different chunk sizes.
            # The last sampled token does not enter the cache.
            return (
                sum(blocks(s.capacity - 1) for s in self.live if s.current is not None)
                <= self.max_blocks
            )
        return self.used + count <= self.max_blocks

    def reuse(self, request):
        state = request.kv_cache
        self.live.add(state)
        for key in sorted(self.prefixes, key=len, reverse=True):
            if self.replay and len(key) > request.prompt_length:
                continue
            # One token must remain for logits, even for an exact repeated prompt.
            if len(key) < len(request.tokens) and tuple(request.tokens[: len(key)]) == key:
                state.restore(self.prefixes[key])
                self.prefixes.move_to_end(key)
                break

    def publish(self, request, count):
        end = request.offset
        if not self.prefix_slots or not PAGE_SIZE <= end <= min(
            request.prompt_length, self.prefix_limit
        ):
            return
        if (end - count) // PAGE_SIZE == end // PAGE_SIZE and end != request.prompt_length:
            return
        # A partial final prompt is not a canonical chunk of a longer prompt.
        if self.replay and end % self.fixed_prefill:
            return
        key = tuple(request.tokens[:end])
        self.prefixes[key] = request.kv_cache.snapshot()
        self.prefixes.move_to_end(key)
        while len(self.prefixes) > self.prefix_slots:
            self.prefixes.popitem(last=False)

    def clear(self):
        self.prefixes.clear()
        self.live.clear()


class HybridRunner:
    pending = None
    async_decode = False

    def __init__(self, model):
        self.model = model
        self.shared_prefill = getattr(model, "tier", None) is not None
        self.shared_batches = 0

    def run(self, plan):
        import mlx.core as mx

        from kazebox.model_runner import sample

        if plan.decode:
            requests = plan.decode
            states = [r.kv_cache for r in requests]
            scores = self.model.forward_batch([[r.next_token] for r in requests], states)
            tokens = sample(scores, requests)
            mx.eval(tokens, [s.current.tensors(joined=False) for s in states])
            for request, token in zip(requests, tokens.tolist(), strict=True):
                yield request, 1, token
        if self.shared_prefill and len(plan.prefill) > 1:
            rows = [r.tokens[r.offset : r.offset + n] for r, n in plan.prefill]
            states = [r.kv_cache for r, _ in plan.prefill]
            last = [r.offset + n == len(r.tokens) for r, n in plan.prefill]
            scores = self.model.prefill_batch(rows, states, last)
            self.shared_batches += 1
            for (request, count), logits in zip(plan.prefill, scores, strict=True):
                token = None if logits is None else sample(logits[None], [request]).item()
                yield request, count, token
            return
        for request, count in plan.prefill:
            if getattr(self.model, "tier", None) is not None and count > self.model.chunk_size:
                end = request.offset + count
                scores = self.model.prefill(
                    request.tokens[request.offset : end],
                    request.kv_cache,
                    self.model.chunk_size,
                    cache_only=end < len(request.tokens),
                )
            else:
                scores = request.forward_chunk(count)
            if scores is None:
                yield request, count, None
            else:
                token = sample(scores[None], [request])
                request.kv_cache.evaluate(token)
                yield request, count, token.item()


def make_runtime(model, sequences, tokens, max_blocks, enable_prefix_caching):
    replay = getattr(model, "replay", False)
    if not model.stable and not replay and enable_prefix_caching:
        raise ValueError("mlx-native requires enable_prefix_caching=False")
    tiered = getattr(model, "tier", None) is not None
    limit = model.prefill_span + 3 if tiered else 256
    max_seqs = getattr(model, "session_limit", 4)
    if sequences > max_seqs or tokens > limit:
        raise ValueError(
            f"Qwen4 on Mac supports up to {max_seqs} live sequences and {limit} tokens per step"
        )
    budget = HybridBudget(
        max_blocks or sequences * blocks(model.shape.limit),
        sequences,
        2 if enable_prefix_caching else 0,
        model.shape.limit,
    )
    # Leave one token per other decode row even when a user lowers the budget.
    fixed = None
    if not model.stable:
        room = max(1, tokens - sequences + 1)
        fixed = min(room, model.chunk_size)
        if tiered and room >= model.chunk_size:
            fixed = room // model.chunk_size * model.chunk_size
    return HybridRunner(model), budget, HybridBlocks(budget, fixed_prefill=fixed, replay=replay)
