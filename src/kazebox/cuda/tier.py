"""Stream only distinct routed BF16 experts. A row is [gate; up; flattened down]."""

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from kazebox.memory.policy import Heat


class ExpertTier:
    """One bounded device cache per layer and a small, shared host upload ring."""

    def __init__(self, banks, available, cache_mib=None, *, device="cuda"):
        if cache_mib is not None and (type(cache_mib) is not int or cache_mib < 0):
            raise ValueError("Expert cache size must be a nonnegative integer")
        self.device = torch.device(device)
        self.limit = available if cache_mib is None else cache_mib << 20
        self.width = banks[0].row_bytes
        self.requested = self.hits = self.capacity = 0
        self.wait = 0.0
        rows = min(self.limit, available) // self.width
        rows = min(rows, sum(len(b.gate_up) for b in banks))
        slots, extra = divmod(rows, len(banks))
        # Tiny per-expert allocations fragment the CUDA allocator on repeated evictions.
        # One transient row in the runtime workspace serves non-admitted experts.
        self.storage = torch.empty((rows + 1, self.width // 2), device=device, dtype=torch.bfloat16)
        self.scratch = self.storage[-1]
        offset = 0
        for i, bank in enumerate(banks):
            if bank.row_bytes != self.width:
                raise ValueError("Incompatible expert row sizes")
            size = min(len(bank.gate_up), slots + int(i < extra))
            bank.tier = self
            bank.policy = Heat(len(bank.gate_up), size)
            bank.free = list(self.storage[offset : offset + size].unbind())
            offset += size
            self.capacity += size * self.width
        self.cursor = 0
        self.buffers = []
        if self.device.type == "cuda":
            for _ in range(4):
                data = torch.empty(self.width // 2, dtype=torch.int16, pin_memory=True)
                self.buffers.append((data, torch.cuda.Event()))

    def upload(self, gate_up, down, dest):
        """Gather two mmap slices into one transfer. Do not overwrite a DMA in flight."""
        start = perf_counter()
        if self.buffers:
            host, copied = self.buffers[self.cursor]
            self.cursor = (self.cursor + 1) % len(self.buffers)
            copied.synchronize()
        else:
            host = torch.empty(self.width // 2, dtype=torch.int16)
        raw = host.numpy()
        raw[: gate_up.size] = gate_up.ravel()
        raw[gate_up.size :] = down.ravel()
        dest.copy_(host.view(torch.bfloat16), non_blocking=True)
        if self.buffers:
            copied.record()
        self.wait += perf_counter() - start

    def metrics(self):
        return {
            "capacity_bytes": self.capacity,
            "limit_bytes": self.limit,
            "requested_bytes": self.requested,
            "hit_bytes": self.hits,
            "demand_bytes": self.requested - self.hits,
            "prefetch_bytes": 0,
            "wait_seconds": self.wait,
            "overlap_layers": 0,
        }


class ExpertBank:
    def __init__(self, gate_up, down):
        self.gate_up, self.down = gate_up, down
        self.row_bytes = gate_up[0].nbytes + down[0].nbytes
        self.cached = {}

    def __call__(self, x, ids, steps):
        routes = ids.cpu().numpy().reshape(-1, steps, ids.shape[-1])
        unique, counts = np.unique(routes, return_counts=True)
        keep = self.policy.observe(unique, counts, routes)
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
        misses = []
        for expert in spans:
            if expert in self.cached:
                self.tier.hits += self.row_bytes
                run(expert, self.cached[expert])
            else:
                misses.append(expert)
        for expert in self.cached.keys() - keep:
            self.free.append(self.cached.pop(expert))
        for expert in misses:
            weights = self.free.pop() if expert in keep else self.tier.scratch
            self.tier.upload(self.gate_up[expert], self.down[expert], weights)
            run(expert, weights)
            if expert in keep:
                self.cached[expert] = weights
        self.policy.resident = set(self.cached)
        return torch.empty_like(out).index_copy_(0, indices, out).view(*ids.shape, x.shape[-1])
