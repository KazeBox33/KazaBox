"""Per-layer cache policy. Replay and inference share the same placement decisions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Budget:
    limit: int
    slots: tuple[int, ...]
    capacity: int
    workspace: int


def staging_bytes(layouts, prefetch):
    """One scratch bank per distinct packed format, not one per model layer."""
    banks = {
        tuple((r.shape, r.dtype) for r in parts): (parts[0].shape[0], sum(r.stride for r in parts))
        for parts in layouts
    }
    # Scratch doubles until it fits a full prefill. While growing, at most
    # one old half-size bank is still live. A speculative bank holds 128 rows.
    full = [count * width for count, width in banks.values()]
    spare = 128 * sum(width for _, width in banks.values()) if prefetch else 0
    return sum(full) + max(full) // 2 + spare


def plan_cache(widths, experts, limit, *, total, available, sessions, workspace):
    """One physical pool on Apple Silicon. Reserve live states and scratch before hot rows."""
    if type(limit) is not int or limit < 0:
        raise ValueError("Expert cache size must be a nonnegative integer")
    reserve = max(2 << 30, total // 8)
    room = available - reserve - sessions - workspace
    if room < 0:
        required = reserve + sessions + workspace
        raise ValueError(
            f"Insufficient memory after loading the backbone: {available / 2**30:.2f} GiB available, "
            f"{required / 2**30:.2f} GiB reserved for system, sessions and workspace. "
            "Use a shorter context, disable prefetch or free memory."
        )
    # Give each layer the same number of experts, including the more expensive edge layers.
    count, extra = divmod(min(limit, room), sum(widths))
    slots = []
    for width in widths:
        more = extra >= width
        slots.append(min(experts, count + more))
        if more:
            extra -= width
    capacity = sum(n * w for n, w in zip(slots, widths, strict=True))
    return Budget(limit, tuple(slots), capacity, workspace)


class Heat:
    """Age frequency estimates so a long prefill cannot permanently pin its experts."""

    def __init__(self, experts, slots):
        self.slots = slots
        self.heat = np.zeros(experts, np.float32)
        self.resident = set()

    def observe(self, ids, counts, routes=None, *, swap_cost=0):
        if not self.slots:
            return set()
        if routes is not None and routes.ndim == 3 and routes.shape[1] > 8:
            # A prefill is many steps, not one very popular token. Blend the
            # whole prompt with its recent topic, on the same scale as decode.
            batch, length, k = routes.shape
            tail = routes[:, -32:, :]
            weights = 0.9 ** np.arange(tail.shape[1] - 1, -1, -1)
            recent = np.bincount(
                tail.ravel().astype(np.intp, copy=False),
                weights=np.tile(np.repeat(weights, k), batch),
                minlength=len(self.heat),
            )
            decay = 0.9**length
            # At decay 0.9 the steady-state mass is 10 per always-active expert.
            gain = 5 * (1 - decay) / batch
            self.heat *= decay
            self.heat[ids] += gain * counts / length
            self.heat += (gain / weights.sum()) * recent
        else:
            self.heat *= 0.9
            self.heat[ids] += np.minimum(counts, 8)
        active = set(ids.tolist())
        if active <= self.resident:
            return self.resident
        if swap_cost and len(self.resident) == self.slots:
            # Exclusive tiers must copy evictions back to RAM. One rare hit
            # does not justify two transfers; use a scratch row instead.
            cold = sorted(self.resident, key=self.heat.__getitem__)
            hot = sorted(active - self.resident, key=self.heat.__getitem__, reverse=True)
            keep = self.resident.copy()
            for old, new in zip(cold, hot, strict=False):
                if self.heat[new] <= self.heat[old] + swap_cost:
                    break
                keep.remove(old)
                keep.add(new)
            return keep
        # All active rows must coexist when computing directly out of the cache.
        if len(active) <= self.slots:
            cold = self.resident - active
            count = len(cold) + len(active) - self.slots
            if count > 0:
                cold.difference_update(sorted(cold, key=lambda i: (self.heat[i], i))[:count])
            return active | cold
        candidates = self.resident | active
        ranked = sorted(candidates, key=lambda i: (-self.heat[i], i not in self.resident, i))
        return set(ranked[: self.slots])
