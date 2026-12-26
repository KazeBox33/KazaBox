"""Adapt a hybrid text session to the existing decode-first scheduler."""

from dataclasses import dataclass

from kazebox.block_manager import SnapshotBlocks
from kazebox.capacity import SessionBudget
from kazebox.models.qwen4.config import recurrent_bytes
from kazebox.scheduler import PAGE_SIZE, blocks


@dataclass(frozen=True)
class HybridBudget(SessionBudget):
    @property
    def kv_bytes(self):
        # Each active sequence has 30 recurrent matrices + convolution windows
        # and a PLE window. Only the ten QSA layers grow with the sequence.
        fixed = recurrent_bytes(indexed=True)
        per_token = 10 * (2 * 2 * 256 * 2 + 128 * 2 // 4)
        active = min(self.max_blocks * PAGE_SIZE, self.sequences * self.context)
        return (self.sequences + self.prefix_slots) * fixed + (
            active + self.prefix_slots * self.prefix_limit
        ) * per_token


class HybridRunner:
    pending = None
    async_decode = False

    def __init__(self, model):
        self.model = model
        self.shared_prefill = getattr(model, "tier", None) is not None
        self.shared_batches = 0

    def run(self, plan):
        import mlx.core as mx

        from kazebox.model_runner import sample, sample_prefill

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
            yield request, count, sample_prefill(request, scores)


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
    return HybridRunner(model), budget, SnapshotBlocks(budget, fixed_prefill=fixed, replay=replay)
