"""Use KazeBox's decode-first scheduler; only the execution and storage are CUDA-specific."""

from itertools import groupby

import torch

from kazebox.models.qwen4.runtime import HybridBlocks
from kazebox.scheduler import blocks

from .cache import CudaBudget, Pool


class CudaBlocks(HybridBlocks):
    def __init__(self, budget, pool):
        super().__init__(budget)
        self.pool_bytes = pool.nbytes
        self.coalesce_prefix = bool(budget.prefix_slots)

    def reuse(self, request):
        if self.prefixes and len(request.tokens) == request.prompt_length:
            key = tuple(request.tokens)
            prefix = self.prefixes.get(key)
            if prefix is not None and prefix.logits is not None:
                self.live.add(request.kv_cache)
                request.kv_cache.restore(prefix)
                self.prefixes.move_to_end(key)
                return
        super().reuse(request)

    def publish(self, request, count):
        if count:
            super().publish(request, count)
            request.kv_cache.prompt_logits = None

    @property
    def allocated_bytes(self):
        return self.pool_bytes + sum(s.nbytes for s in self.prefixes.values())


def sample(logits, requests):
    if not any(r.temperature for r in requests):
        return logits.argmax(-1).tolist()
    out = []
    for row, r in zip(logits, requests, strict=True):
        if r.temperature:
            p = (row.float() / r.temperature).softmax(-1)
            out.append(torch.multinomial(p, 1)[0])
        else:
            out.append(row.argmax())
    return torch.stack(out).tolist()


class Runner:
    pending = None
    async_decode = False
    shared_prefill = True

    def __init__(self, model):
        self.model = model
        self.shared_batches = 0

    def run(self, plan):
        if plan.decode:
            yield from self.step(plan.decode, 1, False)

        # Do not pad a recurrent chunk: a fake token would mutate the DeltaNet state.
        def shape(item):
            request, count = item
            return count, request.offset + count < len(request.tokens)

        for (count, cache_only), group in groupby(plan.prefill, shape):
            requests = [request for request, _ in group]
            self.shared_batches += len(requests) > 1
            yield from self.step(requests, count, cache_only)

    def step(self, requests, count, cache_only):
        states = [r.kv_cache for r in requests]
        rows = [r.tokens[r.offset : r.offset + count] for r in requests]
        if count:
            logits = self.model.forward_batch(rows, states, cache_only=cache_only)
        else:
            # Sampling parameters can change, even when the entire prompt matches.
            logits = torch.stack([s.pending.logits for s in states])
        tokens = [None] * len(requests) if cache_only else sample(logits, requests)
        for i, (request, token) in enumerate(zip(requests, tokens, strict=True)):
            if count and token is not None and request.offset == request.prompt_length:
                request.kv_cache.prompt_logits = logits[i]
            yield request, count, token


def make_runtime(model, sequences, tokens, max_blocks, enable_prefix_caching):
    if model.pool is not None:
        raise ValueError("One CUDA model owns one scheduler and page pool")
    if sequences > 16 or tokens > 1024:
        raise ValueError("Use at most 16 live sequences and 1024 tokens per CUDA step")
    limit = model.shape.limit
    budget = CudaBudget(
        max_blocks or sequences * blocks(limit),
        sequences,
        2 if enable_prefix_caching else 0,
        limit,
        model.shape,
    )
    free, _ = torch.cuda.mem_get_info()
    # Keep headroom for graph buffers, workspace and an in-flight prefix replacement.
    available = free - budget.kv_bytes - (1536 << 20)
    if available < 0:
        raise ValueError(
            "Insufficient VRAM for KV and recurrent states; lower max_num_seqs or max_context"
        )
    model.pool = Pool(budget)
    if budget.hybrid:
        model.cache_projections(available)
    model.warmup()
    return Runner(model), budget, CudaBlocks(budget, model.pool)
