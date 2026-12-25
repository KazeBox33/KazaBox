"""Stream only distinct routed BF16 experts. A row is [gate; up; flattened down]."""

from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from kazebox.memory.policy import Heat


def host_budget(limit_mib):
    """Leave room for Linux, the mapped backbone and the file cache on rented hosts."""
    if type(limit_mib) is not int or limit_mib < 0:
        raise ValueError("Host expert budget must be a nonnegative integer")
    if not limit_mib:
        return 0
    memory = psutil.virtual_memory()
    room = memory.available
    root = Path("/sys/fs/cgroup")
    for directory, name, rss, shared in [
        (root, "memory.max", "anon", "shmem"),
        (root / "memory", "memory.limit_in_bytes", "total_rss", "total_shmem"),
    ]:
        limit = directory / name
        if limit.is_file() and (value := limit.read_text().strip()).isdigit():
            stats = dict(
                line.split() for line in (directory / "memory.stat").read_text().splitlines()
            )
            # Pinned CUDA allocations may be charged to shmem, not anonymous RSS.
            room = min(room, int(value) - int(stats.get(rss, 0)) - int(stats.get(shared, 0)))
    if (limit_mib << 20) > room - max(4 << 30, room // 8):
        raise ValueError("Not enough host RAM for --expert-host-mib; reduce it or use 0")
    return limit_mib << 20


class HostRows:
    """Bounded, lazy LRU of DMA-ready rows, shared by all layers."""

    def __init__(self, row_bytes, limit, *, pin):
        self.width, self.pin = row_bytes, pin
        self.slots = limit // row_bytes
        self.cache = OrderedDict()
        self.free = []
        self.hits = 0

    def allocate(self):
        if not self.free:
            # 21 BF16 experts fit into a 126 MiB slab, avoiding 8 MiB per 6 MiB row.
            left = self.slots - len(self.cache)
            count = min(left, max(1, (126 << 20) // self.width))
            slab = torch.empty((count, self.width // 2), dtype=torch.int16, pin_memory=self.pin)
            self.free = list(slab.unbind())
        return self.free.pop(), torch.cuda.Event() if self.pin else None

    def fetch(self, key, gate_up, down):
        if key in self.cache:
            self.hits += self.width
            self.cache.move_to_end(key)
            return self.cache[key]
        if len(self.cache) == self.slots:
            _, (host, copied) = self.cache.popitem(last=False)
            if copied is not None:
                copied.synchronize()  # Don't overwrite the source of a pending H2D copy.
        else:
            host, copied = self.allocate()
        raw = host.numpy()
        raw[: gate_up.size] = gate_up.ravel()
        raw[gate_up.size :] = down.ravel()
        self.cache[key] = host, copied
        return host, copied


class ExpertTier:
    """GPU slots plus a lazy host LRU or an exclusive GPU/host partition."""

    def __init__(
        self,
        banks,
        available,
        cache_mib=None,
        *,
        host_mib=0,
        warm=False,
        overlap=False,
        device="cuda",
    ):
        if cache_mib is not None and (type(cache_mib) is not int or cache_mib < 0):
            raise ValueError("Expert cache size must be a nonnegative integer")
        self.device = torch.device(device)
        self.limit = available if cache_mib is None else cache_mib << 20
        self.width = banks[0].row_bytes
        self.requested = self.hits = self.capacity = 0
        self.warm = warm
        if overlap and (not warm or self.device.type != "cuda"):
            raise ValueError("--expert-overlap requires --warm-experts on CUDA")
        self.overlap_layers = 0
        self.transfer = torch.cuda.Stream(device=self.device) if overlap else None
        self.demoted = 0
        self.wait = 0.0
        rows = min(self.limit, available) // self.width
        rows = min(rows, sum(len(b.gate_up) for b in banks))
        slots, extra = divmod(rows, len(banks))
        # Tiny per-expert allocations fragment the CUDA allocator on repeated evictions.
        # In overlap mode two eight-row buffers (96 MiB total) alternate in the workspace.
        buffers, group = (2, 8) if overlap else (1, 1)
        self.storage = torch.empty(
            (rows + buffers * group, self.width // 2), device=device, dtype=torch.bfloat16
        )
        self.staging = [list(g.unbind()) for g in self.storage[rows:].split(group)]
        self.scratch = self.storage[-1]
        if self.transfer:
            self.storage.record_stream(self.transfer)
        offset = 0
        for i, bank in enumerate(banks):
            if bank.row_bytes != self.width:
                raise ValueError("Incompatible expert row sizes")
            size = min(len(bank.gate_up), slots + int(i < extra))
            bank.layer = i
            bank.tier = self
            bank.policy = Heat(len(bank.gate_up), size)
            bank.free = list(self.storage[offset : offset + size].unbind())
            offset += size
            self.capacity += size * self.width
        # With no configured L2, rotate four staging rows but never retain a hit.
        self.host_limit = host_budget(host_mib) // self.width * self.width
        self.host = HostRows(
            self.width, self.host_limit or 4 * self.width, pin=self.device.type == "cuda"
        )
        if warm:
            self.populate(banks)

    def populate(self, banks):
        """Read each expert once; GPU rows do not occupy permanent host slots."""
        needed = sum(len(b.gate_up) for b in banks) * self.width - self.capacity
        if self.host_limit < needed:
            raise ValueError(
                f"--warm-experts needs --expert-host-mib >= {(needed + 2**20 - 1) >> 20}"
            )
        staging = HostRows(self.width, 4 * self.width, pin=self.host.pin)
        for bank in banks:
            for expert in range(len(bank.gate_up)):
                key = (bank.layer, expert)
                if bank.free:
                    host, copied = staging.fetch(key, bank.gate_up[expert], bank.down[expert])
                    dest = bank.free.pop()
                    dest.copy_(host.view(torch.bfloat16), non_blocking=True)
                    if copied is not None:
                        copied.record()
                    bank.cached[expert] = dest
                else:
                    self.host.fetch(key, bank.gate_up[expert], bank.down[expert])
            bank.policy.resident = set(bank.cached)
        if self.host.pin:
            torch.cuda.current_stream(self.device).synchronize()

    def exchange(self, bank, hits, misses, keep, run):
        """Overlap copies with hits and the previous group. Never copy a guessed route."""
        size = len(self.staging[0])
        compute = torch.cuda.current_stream(self.device) if self.transfer else None
        self.host.hits += len(misses) * self.width
        self.overlap_layers += int(bool(self.transfer and misses and (hits or len(misses) > size)))

        def upload(start):
            slots = self.staging[(start // size) % len(self.staging)]
            if self.transfer:
                # The previous user of these slots must finish before we overwrite them.
                self.transfer.wait_stream(compute)
            with torch.cuda.stream(self.transfer) if self.transfer else nullcontext():
                for expert, dest in zip(misses[start : start + size], slots, strict=False):
                    host, _ = self.host.cache[bank.layer, expert]
                    dest.copy_(host.view(torch.bfloat16), non_blocking=True)

        if misses:
            upload(0)
        for expert in hits:
            run(expert, bank.cached[expert])
        victims = bank.cached.keys() - keep
        for start in range(0, len(misses), size):
            if self.transfer:
                compute.wait_stream(self.transfer)
                if start + size < len(misses):
                    upload(start + size)
            elif start:
                upload(start)
            slots = self.staging[(start // size) % len(self.staging)]
            for j, expert in enumerate(misses[start : start + size]):
                weights = slots[j]
                if expert in keep:
                    # The source host slot is now free; give it to the old GPU resident.
                    victim = victims.pop()
                    old = bank.cached.pop(victim)
                    entry = self.host.cache.pop((bank.layer, expert))
                    entry[0].view(torch.bfloat16).copy_(old, non_blocking=True)
                    self.host.cache[bank.layer, victim] = entry
                    slots[j] = old
                    bank.cached[expert] = weights
                    self.demoted += self.width
                run(expert, weights)

    def upload(self, bank, expert, dest):
        start = perf_counter()
        key = (bank.layer, expert) if self.host_limit else object()
        host, copied = self.host.fetch(key, bank.gate_up[expert], bank.down[expert])
        dest.copy_(host.view(torch.bfloat16), non_blocking=True)
        if copied is not None:
            copied.record()
        self.wait += perf_counter() - start

    def metrics(self):
        return {
            "capacity_bytes": self.capacity,
            "limit_bytes": self.limit,
            "requested_bytes": self.requested,
            "hit_bytes": self.hits,
            "demand_bytes": self.requested - self.hits,
            "host_hit_bytes": self.host.hits,
            "host_cache_bytes": len(self.host.cache) * self.width if self.host_limit else 0,
            "file_bytes": self.requested - self.hits - self.host.hits,
            "demotion_bytes": self.demoted,
            "prefetch_bytes": 0,
            "wait_seconds": self.wait,
            "overlap_layers": self.overlap_layers,
        }


class ExpertBank:
    def __init__(self, gate_up, down):
        self.gate_up, self.down = gate_up, down
        self.row_bytes = gate_up[0].nbytes + down[0].nbytes
        self.cached = {}

    def __call__(self, x, ids, steps):
        routes = ids.cpu().numpy().reshape(-1, steps, ids.shape[-1])
        unique, counts = np.unique(routes, return_counts=True)
        keep = self.policy.observe(unique, counts, routes, swap_cost=1.25 if self.tier.warm else 0)
        self.tier.requested += self.row_bytes * len(unique)
        # Sort routing positions, not weights. Each expert sees all its tokens in one GEMM.
        order = np.argsort(routes.ravel(), kind="stable")
        offsets = np.cumsum(counts) - counts
        spans = {
            int(e): (int(o), int(o + n)) for e, o, n in zip(unique, offsets, counts, strict=True)
        }
        indices = torch.from_numpy(order).to(x.device)
        inputs = x.index_select(0, indices // ids.shape[-1])
        out = torch.empty_like(inputs)

        def run(expert, weights):
            lo, hi = spans[expert]
            gate_up, down = weights.split([self.gate_up[0].size, self.down[0].size])
            gate, up = F.linear(inputs[lo:hi], gate_up.view(self.gate_up.shape[1:])).chunk(2, -1)
            out[lo:hi] = F.linear(F.silu(gate) * up, down.view(self.down.shape[1:]))

        # Consume hits before eviction: an active expert can lose its slot on a wide prefill.
        hits = [e for e in spans if e in self.cached]
        misses = [e for e in spans if e not in self.cached]
        self.tier.hits += self.row_bytes * len(hits)
        if self.tier.warm:
            self.tier.exchange(self, hits, misses, keep, run)
        else:
            for expert in hits:
                run(expert, self.cached[expert])
            for victim in self.cached.keys() - keep:
                self.free.append(self.cached.pop(victim))
            for expert in misses:
                weights = self.free.pop() if expert in keep else self.tier.scratch
                self.tier.upload(self, expert, weights)
                run(expert, weights)
                if expert in keep:
                    self.cached[expert] = weights
        self.policy.resident = set(self.cached)
        return torch.empty_like(out).index_copy_(0, indices, out).view(*ids.shape, x.shape[-1])
