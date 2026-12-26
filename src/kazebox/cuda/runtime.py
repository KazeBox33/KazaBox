"""Use KazeBox's decode-first scheduler; only the execution and storage are CUDA-specific."""

from itertools import groupby

import torch

from kazebox.block_manager import SnapshotBlocks
from kazebox.scheduler import blocks

from .cache import CudaBudget, Pool


class CudaBlocks(SnapshotBlocks):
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


def _streamed_group(job):
    # BF16 can pack unequal lengths and pay for each expert upload just once.
    # An exact prefix hit needs no forward and must be sampled separately.
    return job[1] != 0


def _resident_group(job):
    # Resident weights use rectangular batches. Keep cache-only tails separate.
    request, count = job
    return count, request.is_prefill_done, request.offset + count < len(request.tokens)


class Runner:
    pending = None
    async_decode = False
    shared_prefill = True

    def __init__(self, model):
        self.model = model
        self.shared_batches = 0
        self.group_key = _streamed_group if getattr(model, "streamed", False) else _resident_group

    def run(self, plan):
        for _, group in groupby(plan.jobs(), self.group_key):
            requests, counts = zip(*group, strict=True)
            self.shared_batches += len(requests) > 1 and not requests[0].is_prefill_done
            yield from self.step(requests, counts)

    def step(self, requests, counts):
        states = [r.kv_cache for r in requests]
        rows = [r.tokens[r.offset : r.offset + n] for r, n in zip(requests, counts, strict=True)]
        # Only the tail of a scheduler step can be part-way through a prompt.
        last = requests[-1]
        ready = len(requests) - int(last.offset + counts[-1] < len(last.tokens))
        if counts[0]:
            logits = self.model.forward_batch(rows, states, cache_only=not ready)
        else:
            # Sampling parameters can change, even when the entire prompt matches.
            logits = torch.stack([s.pending.logits for s in states])
        tokens = sample(logits[:ready], requests[:ready]) if ready else []
        if ready < len(requests):
            tokens.append(None)
        for i, (request, count, token) in enumerate(zip(requests, counts, tokens, strict=True)):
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
