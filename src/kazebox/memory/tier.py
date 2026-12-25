"""Bounded expert placement. Only the foreground thread sees MLX or changes residency."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .policy import Heat
from .rows import Bank, RowStore


@dataclass
class Counters:
    requested_bytes: int = 0
    hit_bytes: int = 0
    demand_bytes: int = 0
    prefetch_bytes: int = 0
    useful_bytes: int = 0
    prediction_skips: int = 0
    evictions: int = 0
    wait_seconds: float = 0.0
    pack_seconds: float = 0.0
    overlap_layers: int = 0
    overlap_bytes: int = 0
    overlap_hot: int = 0
    overlap_submit_seconds: float = 0.0


class ExpertTier:
    """One layer in use, one speculative read ahead. No prediction changes top-k."""

    def __init__(self, layers, budget, *, prefetch):
        self.budget = budget
        self.counters = Counters()
        self.closed = False
        self.pending = None
        self.cache = [{} for _ in layers]
        self.banks = [None] * len(layers)
        self.prefetch = prefetch
        self.overlap = False
        self.spare = {}
        self.scratch = {}
        self.precision = [1.0] * len(layers)
        self.cooldown = [0] * len(layers)
        self.prompt_order = [()] * len(layers)
        with ExitStack() as resources:
            paths = {part.path for layer in layers for part in layer}
            files = {p: resources.enter_context(p.open("rb", buffering=0)) for p in paths}
            self.stores = [RowStore(rows, files) for rows in layers]
            self.policy = [
                Heat(rows[0].shape[0], n) for rows, n in zip(layers, budget.slots, strict=True)
            ]
            self.worker = resources.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="kazetier")
            )
            self.resources = resources.pop_all()

    def metrics(self):
        cached = sum(len(c) * s.width for c, s in zip(self.cache, self.stores, strict=True))
        return dict(
            **asdict(self.counters),
            cache_bytes=cached,
            capacity_bytes=self.budget.capacity,
            limit_bytes=self.budget.limit,
        )

    def close(self):
        if not self.closed:
            self.closed = True
            self.resources.close()  # join the reader before closing its file descriptors
            self.pending = None
            self.spare.clear()
            self.scratch.clear()
            self.banks.clear()
            for cache in self.cache:
                cache.clear()

    def predict_next(self, layer):
        # Don't even run the extra router while a poorly predicted layer is cooling down.
        if self.cooldown[layer]:
            self.cooldown[layer] -= 1
            self.counters.prediction_skips += 1
            return False
        return True

    def begin_prompt(self, layer):
        if not self.prefetch or not self.prompt_order[layer] or self.pending is not None:
            return
        # Previous long span's most-used rows, read while this layer runs attention.
        cold = [i for i in self.prompt_order[layer] if i not in self.cache[layer]]
        self._submit(layer, cold[:128], prompt=True)

    def _look_ahead(self, layer, guess):
        if guess is None or not self.prefetch or layer >= len(self.stores):
            return
        width = 8 if self.precision[layer] > 0.65 else 2
        cold = [int(i) for i in np.asarray(guess).flat[:width] if i not in self.cache[layer]]
        self._submit(layer, cold, prompt=False)

    def _submit(self, layer, cold, *, prompt):
        # The extra buffer is never a cache slot: a bad guess cannot evict a hot row.
        if not cold:
            return
        store = self.stores[layer]
        key = tuple((r.shape, r.dtype) for r in store.rows)
        if key not in self.spare or self.spare[key].arrays[0].shape[0] < len(cold):
            self.spare[key] = Bank(store.rows, 128 if prompt else 8)
        bank = self.spare[key]
        slots = {expert: i for i, expert in enumerate(cold)}
        self.pending = layer, bank, slots, self.worker.submit(store.fill, bank, slots), prompt
        self.counters.prefetch_bytes += len(slots) * store.width

    def _fill(self, layer, bank, missing):
        if not missing and self.pending is None:
            return
        store = self.stores[layer]
        start = perf_counter()
        pending, self.pending = self.pending, None
        reuse = {}
        if pending is not None:
            target, ahead, slots, speculative, prompt = pending
            if target == layer:
                reuse = {i: missing.pop(i) for i in slots.keys() & missing.keys()}
                if not prompt:
                    self.precision[layer] = 0.75 * self.precision[layer] + 0.25 * len(reuse) / len(
                        slots
                    )
                    if self.precision[layer] < 0.5:
                        self.cooldown[layer] = 16
        # Demand reads can already run while a wrong prediction is draining.
        try:
            if missing:
                store.fill(bank, missing)
        finally:
            # Also drain on failed demand, before a spare bank can be reused.
            if pending is not None:
                failure = speculative.exception()
        if reuse:
            if failure is not None:
                # No part of a failed prediction is valid. Retry only real misses.
                store.fill(bank, reuse)
                missing.update(reuse)
            else:
                bank.copy(ahead, [(slots[i], j) for i, j in reuse.items()], store.rows)
                self.counters.useful_bytes += len(reuse) * store.width
        self.counters.demand_bytes += len(missing) * store.width
        self.counters.wait_seconds += perf_counter() - start

    def fetch(self, layer, ids, guess=None, *, during_read=None):
        if self.closed:
            raise ValueError("Closed expert tier")
        store, policy, cache = self.stores[layer], self.policy[layer], self.cache[layer]
        # Evaluating ids synchronizes the previous layer before any slot can be reused.
        raw = np.asarray(ids)
        unique, counts = np.unique(raw, return_counts=True)
        if (
            not np.issubdtype(raw.dtype, np.integer)
            or not unique.size
            or unique[0] < 0
            or unique[-1] >= len(policy.heat)
        ):
            raise ValueError("Invalid expert ID")
        keys = unique.tolist()
        if self.prefetch and raw.size >= 256 * 8:
            self.prompt_order[layer] = unique[np.argsort(-counts, kind="stable")].tolist()
        hits = set(keys) & cache.keys()
        stats = self.counters
        stats.requested_bytes += len(keys) * store.width
        stats.hit_bytes += len(hits) * store.width
        keep = policy.observe(unique, counts, raw)
        if len(hits) == len(keys):
            self._fill(layer, None, {})
            self._look_ahead(layer + 1, guess)
            local = np.fromiter((cache[i] for i in raw.flat), np.int32, count=raw.size)
            return self.banks[layer].arrays, local.reshape(raw.shape)
        if policy.slots and self.banks[layer] is None:
            self.banks[layer] = Bank(store.rows, policy.slots)
        hot = self.banks[layer]
        overflow = len(keys) > policy.slots
        if overflow:
            # Wide prefill: gather the union in scratch, then promote only the winners.
            layout = tuple((r.shape, r.dtype) for r in store.rows)
            bank = self.scratch.get(layout)
            if bank is None or bank.arrays[0].shape[0] < len(keys):
                count = min(len(policy.heat), 1 << (len(keys) - 1).bit_length())
                bank = self.scratch[layout] = Bank(store.rows, count)
            slots = {i: j for j, i in enumerate(keys)}
            if hits:
                bank.copy(hot, [(cache[i], slots[i]) for i in hits], store.rows)
        else:
            bank = hot
        for i in policy.resident - keep:
            del cache[i]
            stats.evictions += 1
        new = {}
        if keep != policy.resident:
            free = iter(sorted(set(range(policy.slots)) - set(cache.values())))
            new = {i: next(free) for i in sorted(keep - policy.resident)}
        if not overflow:
            slots = cache | new if new else cache
        # If any read fails the overwritten victims are already invalidated. No
        # partially filled destination is published, including for the next request.
        policy.resident = set(cache)
        missing = {i: slots[i] for i in keys if i not in hits}
        if (
            self.overlap
            and during_read is not None
            and hits
            and not overflow
            and self.pending is None
            and not self.prefetch
        ):
            # The reader writes only cold slots; the foreground has read-only
            # access to hot slots and the shared expert until the join.
            hot_rows = [(i, cache[v]) for i, v in enumerate(raw.flat) if v in hits]
            start = perf_counter()
            submitted = start

            def launch():
                nonlocal submitted
                during_read(bank.arrays, hot_rows)
                submitted = perf_counter()

            store.fill(bank, missing, submit=launch)
            stats.overlap_layers += 1
            stats.overlap_hot += len(hot_rows)
            stats.overlap_bytes += len(missing) * store.width
            stats.demand_bytes += len(missing) * store.width
            stats.overlap_submit_seconds += submitted - start
            stats.wait_seconds += perf_counter() - submitted
        else:
            self._fill(layer, bank, missing)
        self._look_ahead(layer + 1, guess)
        start = perf_counter()
        if overflow and new:
            hot.copy(bank, [(slots[i], j) for i, j in new.items()], store.rows)
        cache.update(new)
        policy.resident = keep
        lookup = np.empty(len(policy.heat), np.int32)
        lookup[unique] = [slots[i] for i in keys]
        stats.pack_seconds += perf_counter() - start
        return bank.arrays, lookup[raw]
