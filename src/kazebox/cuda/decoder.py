"""One scheduler, page table and CUDA Graph lifecycle for both text models."""

import numpy as np
import torch

from .cache import Session
from .ops import ops


class Decoder:
    backend = "cuda"
    max_num_seqs = 4
    step_tokens = 1024
    ple = None

    def __init__(self, shape, reader, graphs):
        if type(shape.limit) is not int or not 1 <= shape.limit <= 16384:
            raise ValueError("CUDA context must be in 1..16384, subject to available VRAM")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            raise ValueError("CUDA needs a BF16-capable NVIDIA GPU (SM80 or newer)")
        self.shape = shape
        self.boundary = getattr(shape, "boundary", shape.eos)
        self.graphs = graphs
        self.captures = {}
        self.pool = None
        ops()
        # A preceding model may have released tensors to PyTorch's allocator.
        # mem_get_info only sees memory already returned to the CUDA driver.
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        self.weight_bytes = reader.resident_bytes
        if free < self.weight_bytes + (1 << 30):
            raise ValueError(
                f"Not enough free VRAM for {self.weight_bytes / 2**30:.2f} GiB of resident weights"
            )

    def make_runtime(self, sequences, tokens, max_blocks, enable_prefix_caching):
        from .runtime import make_runtime

        return make_runtime(self, sequences, tokens, max_blocks, enable_prefix_caching)

    def create_kv_cache(self, capacity):
        if self.pool is None:
            raise RuntimeError("Create an LLMEngine before opening CUDA sessions")
        if type(capacity) is not int or not 1 <= capacity <= self.shape.limit:
            raise ValueError("Invalid CUDA session capacity")
        return Session(self.pool, capacity, self.boundary)

    def _inputs(self, history, meta):
        ids = torch.from_numpy(history[:, 2:].copy())
        if self.ple is None:
            return ids, meta
        return ids, meta, self.ple.table.lookup(history)

    def _capture(self, inputs, sparse):
        # Capture records launches without executing them; the real step runs once on replay.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = self._run(*inputs, sparse=sparse)
        self.captures[len(inputs[0]), sparse] = graph, inputs, logits

    @torch.inference_mode()
    def warmup(self):
        """Use the first page before admission. A real session zeroes its own slot."""
        if not self.graphs:
            return
        meta = torch.zeros(1, 2 + self.pool.pages_per_seq, dtype=torch.long)
        inputs = tuple(t.cuda() for t in self._inputs(np.zeros((1, 3), dtype=np.int64), meta))
        for t in self.pool.recurrent:
            t[:, 0].zero_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._run(*inputs, sparse=False)
        torch.cuda.current_stream().wait_stream(stream)
        self._capture(inputs, False)

    @torch.inference_mode()
    def forward_batch(self, rows, states, *, cache_only=False):
        if not rows or len(rows) != len(states) or len(set(states)) != len(states):
            raise ValueError("Expected one distinct CUDA session per row")
        lengths = list(map(len, rows))
        packed = min(lengths) != max(lengths)
        if not min(lengths) or sum(lengths) > 1024:
            raise ValueError("CUDA batches need nonempty chunks and at most 1024 total tokens")
        if packed and not getattr(self, "streamed", False):
            raise ValueError("Unequal CUDA chunk lengths require streamed BF16 experts")
        if any(s.pool is not self.pool or s.pool is None for s in states):
            raise ValueError("Foreign or closed CUDA session")
        if any(type(t) is not int or not 0 <= t < self.shape.vocab for row in rows for t in row):
            raise ValueError("Invalid CUDA input token")
        if any(s.length + n > s.capacity for s, n in zip(states, lengths, strict=True)):
            raise ValueError("CUDA batch exceeds session capacity")
        if sum(s.slot is None for s in states) > len(self.pool.slots):
            raise ValueError("Not enough free session slots for this CUDA batch")
        history = [[*s.history, *row] for s, row in zip(states, rows, strict=True)]
        meta = torch.zeros(
            (len(rows), 2 + self.pool.pages_per_seq), dtype=torch.long, pin_memory=True
        )
        view = meta.numpy()
        for i, state in enumerate(states):
            state.prepare(lengths[i])
            view[i, :2] = state.slot, state.length
            view[i, 2 : 2 + len(state.pages)] = [p.index for p in state.pages]
        if packed:
            logits = self._packed(history, meta, lengths, cache_only)
        else:
            steps = lengths[0]
            sparse = self.pool.indexed and max(s.length for s in states) + steps >= 2052
            inputs = self._inputs(np.asarray(history, dtype=np.int64), meta)
            logits = self._forward(inputs, sparse, cache_only, all(s.length == 0 for s in states))
        for row, state in zip(rows, states, strict=True):
            state.length += len(row)
            state.history = (*state.history, *row)[-2:]
        return logits

    def _forward(self, inputs, sparse, cache_only, fresh):
        n, steps = inputs[0].shape
        if self.graphs and steps == 1 and not cache_only:
            if (n, sparse) not in self.captures:
                self._capture(tuple(t.cuda() for t in inputs), sparse)
            graph, buffers, logits = self.captures[n, sparse]
            for dst, src in zip(buffers, inputs, strict=True):
                dst.copy_(src, non_blocking=True)
            graph.replay()
        else:
            logits = self._run(
                *(t.cuda(non_blocking=True) for t in inputs),
                sparse=sparse,
                cache_only=cache_only,
                fresh=fresh,
            )
        return logits

    def close(self):
        self.captures.clear()
        if self.ple is not None and hasattr(self.ple.table, "close"):
            self.ple.table.close()
        self.tier = None
        self.pool = self.ple = self.embed = self.final = self.head = None
        self.layers.clear()
