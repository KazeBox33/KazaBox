"""Admission budgets shared by the scheduler and backend-specific storage."""

from dataclasses import dataclass

import psutil

from kazebox.scheduler import PAGE_SIZE, blocks


@dataclass(frozen=True)
class SessionBudget:
    """A live slot or reusable prefix owns a complete model state, not just KV."""

    max_blocks: int
    sequences: int
    prefix_slots: int
    context: int

    @property
    def prefix_limit(self):
        # Never pin several full long contexts just to reuse the system prompt.
        return min(self.context, 16384)


def block_bytes(shape):
    # K and V, across every layer. GQA stores KV heads, not query heads.
    return 2 * shape.layers * shape.kv_heads * shape.dim * PAGE_SIZE * 2


@dataclass(frozen=True)
class KvBudget:
    max_blocks: int
    block_bytes: int
    available_bytes: int | None = None
    workspace_bytes: int = 0
    reserve_bytes: int = 0

    @property
    def kv_bytes(self):
        return self.max_blocks * self.block_bytes


def estimate_budget(shape, sequences, *, available, workspace, reserve):
    unit = block_bytes(shape)
    # During a resize both old and new buffers may still be referenced by MLX.
    count = (available - workspace - reserve) // (2 * unit)
    if count < 1:
        raise ValueError("Insufficient memory for KV cache after warmup and safety reserve")
    limit = sequences * blocks(shape.limit)
    return KvBudget(min(limit, count), unit, available, workspace, reserve)


def profile_budget(model, sequences, token_budget):
    """One isolated prefill. Never count its tokens as hits or keep its pages."""
    import mlx.core as mx

    if any(p.num_pages != p.num_free_pages for p in model.page_pools):
        raise ValueError("Automatic KV sizing needs a model without live sessions")
    for pool in model.page_pools:
        pool.reset()
    info = mx.device_info()
    reserve = max(1 << 30, info["memory_size"] // 12)

    def headroom():
        return min(
            psutil.virtual_memory().available,
            info["max_recommended_working_set_size"] - mx.get_active_memory(),
        )

    if headroom() < reserve + 2 * block_bytes(model.shape):
        raise ValueError("Insufficient memory for KV cache before warmup")
    length = min(token_budget, model.shape.limit)
    probe = min(length, 2048)
    initial = mx.get_active_memory()
    mx.reset_peak_memory()
    try:
        model.forward([0] * probe)  # One-shot forward evaluates and releases its session.
        peak = max(0, mx.get_peak_memory() - initial)
    finally:
        for pool in model.page_pools:
            pool.reset()
    return estimate_budget(
        model.shape,
        sequences,
        available=headroom(),
        workspace=(peak * length + probe - 1) // probe,
        reserve=reserve,
    )
