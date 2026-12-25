"""CUDA sessions: share immutable KV pages, never mutable recurrent state."""

from dataclasses import dataclass
from weakref import finalize

import torch

from kazebox.models.qwen3_config import Shape as Qwen3Shape
from kazebox.models.qwen4.config import Shape as Qwen4Shape
from kazebox.models.qwen4.runtime import HybridBudget
from kazebox.scheduler import PAGE_SIZE, blocks


@dataclass(frozen=True)
class CudaBudget(HybridBudget):
    """Physical pages plus the largest live set of recurrent states and snapshots."""

    shape: Qwen3Shape | Qwen4Shape

    @property
    def hybrid(self):
        return isinstance(self.shape, Qwen4Shape)

    @property
    def indexed(self):
        return self.hybrid and self.context >= 2052

    @property
    def kv_shape(self):
        layers = 10 if self.hybrid else self.shape.layers
        return (layers, 2, self.pages, PAGE_SIZE, self.shape.kv_heads, self.shape.dim)

    @property
    def pages(self):
        active = min(self.max_blocks, self.sequences * blocks(self.context))
        return active + self.prefix_slots * blocks(self.prefix_limit)

    @property
    def kv_bytes(self):
        per_token = self.kv_shape[0] * (2 * self.shape.kv_heads * self.shape.dim) * 2
        recurrent = 0
        if self.hybrid:
            recurrent = 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2) + 9 * 8192 * 2
        if self.indexed:
            per_token += 10 * 128 * 2 // 4  # one summary for four tokens
            recurrent += 10 * 3 * 128 * 2  # incomplete quartets are private
        return (
            self.pages * PAGE_SIZE * per_token
            + (self.sequences + self.prefix_slots) * recurrent
            + self.prefix_slots * self.shape.vocab * 2
        )


class Batch:
    """Tensor metadata stays on device so graph replay can change positions and slots."""

    def __init__(self, meta, steps, sparse, fresh=False):
        self.steps, self.sparse = steps, sparse
        self.fresh = fresh
        self.slots = meta[:, 0].contiguous()
        self.table = meta[:, 2:].contiguous()
        self.req = torch.arange(len(meta), device=meta.device).repeat_interleave(steps)
        self.pos = (meta[:, 1:2] + torch.arange(steps, device=meta.device)).flatten()
        pages = self.table[self.req, self.pos // PAGE_SIZE]
        self.addresses = pages * PAGE_SIZE + self.pos % PAGE_SIZE

    def apply(self, op, pool, *inputs):
        return op(*inputs, pool, self)

    def last(self, x):
        return x.view(len(self.slots), self.steps, -1)[:, -1].contiguous()


class PackedBatch:
    """Only recurrent and attention ops need sequence boundaries. Never pad a prompt."""

    def __init__(self, meta, lengths, indexed):
        self.lengths = lengths
        self.steps = sum(lengths)
        starts = meta[:, 1].tolist()
        device_meta = meta.cuda(non_blocking=True)
        self.parts = [
            Batch(device_meta[i : i + 1], n, indexed and start + n >= 2052, start == 0)
            for i, (n, start) in enumerate(zip(lengths, starts, strict=True))
        ]

    def apply(self, op, pool, *inputs):
        chunks = [t.split(self.lengths) for t in inputs]
        return torch.cat(
            [op(*args, pool, part) for part, *args in zip(self.parts, *chunks, strict=True)]
        )

    def last(self, x):
        return torch.stack([chunk[-1] for chunk in x.split(self.lengths)])


class Page:
    """A page is returned only after the last live session or prefix releases it."""

    def __init__(self, free):
        self.index = free.pop()
        finalize(self, free.append, self.index)


@dataclass
class Prefix:
    length: int
    history: tuple[int, int]
    pages: tuple[Page, ...]
    recurrent: tuple[torch.Tensor, ...]
    logits: torch.Tensor | None

    @property
    def nbytes(self):
        tensors = self.recurrent if self.logits is None else (*self.recurrent, self.logits)
        return sum(t.numel() * t.element_size() for t in tensors)


class Pool:
    def __init__(self, budget):
        slots = budget.sequences
        self.pages_per_seq = blocks(budget.context)
        self.slots = list(reversed(range(slots)))
        n = budget.pages
        self.free = list(reversed(range(n)))
        self.indexed = budget.indexed
        bf = dict(device="cuda", dtype=torch.bfloat16)
        self.kv = torch.empty(budget.kv_shape, **bf)
        self.paged = (self.kv.transpose(0, 2),)
        self.recurrent = ()
        if not budget.hybrid:
            return
        self.delta = torch.empty(30, slots, 32, 128, 128, device="cuda", dtype=torch.float32)
        self.conv = torch.empty(30, slots, 3, 8192, **bf)
        self.ple = torch.empty(1, slots, 9, 8192, **bf)
        self.recurrent = (self.delta, self.conv, self.ple)
        if self.indexed:
            self.index = torch.empty(10, n, PAGE_SIZE // 4, 128, **bf)
            self.tail = torch.empty(10, slots, 3, 128, **bf)
            self.paged += (self.index.transpose(0, 1),)
            self.recurrent += (self.tail,)

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (*self.recurrent, *self.paged))


class Session:
    def __init__(self, pool, capacity, boundary):
        self.pool = pool
        self.capacity = capacity
        self.history = (boundary, boundary)
        self.length = 0
        self.pages = []
        self.slot = None
        self.pending = None
        self.prompt_logits = None

    @property
    def current(self):
        return self if self.pool is not None else None

    def restore(self, snapshot):
        if self.length or snapshot.length > self.capacity:
            raise ValueError("Prefix must fit an empty CUDA session")
        self.pending = snapshot
        self.history, self.length = snapshot.history, snapshot.length

    def prepare(self, count):
        if self.pool is None or self.length + count > self.capacity or count < 1:
            raise ValueError("Closed session or invalid CUDA session length")
        # Waiting requests don't take a slot until the scheduler admits them.
        if self.slot is None:
            self.slot = self.pool.slots.pop()
            for i, tensor in enumerate(self.pool.recurrent):
                dst = tensor[:, self.slot]
                if self.pending is None:
                    dst.zero_()
                else:
                    dst.copy_(self.pending.recurrent[i])
            if self.pending:
                self.pages = list(self.pending.pages)
                if self.length % PAGE_SIZE:
                    # Fork just the last partial page before appending to the prefix.
                    fresh = Page(self.pool.free)
                    for store in self.pool.paged:
                        store[fresh.index].copy_(store[self.pages[-1].index])
                    self.pages[-1] = fresh
                self.pending = None
        while len(self.pages) < blocks(self.length + count):
            self.pages.append(Page(self.pool.free))

    def snapshot(self):
        data = tuple(t[:, self.slot].clone() for t in self.pool.recurrent)
        logits = self.prompt_logits.clone() if self.prompt_logits is not None else None
        return Prefix(self.length, self.history, tuple(self.pages), data, logits)

    def close(self):
        if self.slot is not None:
            self.pool.slots.append(self.slot)
        self.pages.clear()
        self.slot = self.pool = self.pending = self.prompt_logits = None
        self.length = 0
