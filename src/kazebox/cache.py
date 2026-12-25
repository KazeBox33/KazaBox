"""Bounded requests over TinyLLM page pools or an independent MLX control."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx

from kazebox.models.weights import Shape
from kazebox.scheduler import PAGE_SIZE

if TYPE_CHECKING:
    from kazebox.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool


@dataclass
class LayerKV:
    keys: mx.array
    values: mx.array


class SessionState:
    """All layers advance together. Pool ownership stays with the model."""

    def __init__(
        self,
        shape: Shape,
        capacity: int,
        *,
        page_order: Sequence[int] | None = None,
        page_size: int = PAGE_SIZE,
    ):
        if type(capacity) is not int or not 0 < capacity <= shape.limit:
            raise ValueError("Cache capacity must fit the model context")
        if type(page_size) is not int or page_size <= 0:
            raise ValueError("page_size must be a positive integer")
        count = (capacity + page_size - 1) // page_size
        identity = tuple(range(count))
        pages = identity if page_order is None else tuple(page_order)
        if any(type(p) is not int for p in pages) or sorted(pages) != list(identity):
            raise ValueError("Page order must be a permutation of the physical page IDs")
        self.shape = shape
        self.capacity = capacity
        self.length = 0
        self.closed = False
        self.page_size = page_size
        self._pages = pages
        self._contiguous = pages == identity
        self.layers: list[LayerKV] = []
        self.paged_layers: list[TinyKvPagedCache] = []
        self._owner = None

    def attach(self, pools: "list[TinyKvPagedPool]"):
        from kazebox.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool

        if self._owner is pools:
            return
        if self.closed or self.layers or self._owner is not None:
            raise ValueError("Cannot switch models or backends during a session")
        self._owner = pools
        if not self._contiguous or self.page_size != PAGE_SIZE:
            # Replay a physical permutation in private pools, never renumber live pages.
            pools = [TinyKvPagedPool(self.page_size) for _ in pools]
            for pool in pools:
                for _ in self._pages:
                    pool.allocate_page()
                for index in reversed(self._pages):
                    pool.free_page(index)
        self.paged_layers = [TinyKvPagedCache(pool) for pool in pools]

    def check(self, shape: Shape, count: int) -> None:
        if self.closed or self.shape != shape:
            raise ValueError("Closed or incompatible session")
        if count < 1 or self.length + count > self.capacity:
            raise ValueError("Request exceeds KV capacity")
        if any(layer.offset != self.length for layer in self.paged_layers):
            raise ValueError("Layer cache offset differs from the request cursor")

    def write(self, index: int, keys: mx.array, values: mx.array) -> LayerKV:
        """MLX control only. The native path uses update_and_fetch_paged instead."""
        self.check(self.shape, keys.shape[0])
        if self.paged_layers:
            raise ValueError("Cannot switch backends during a session")
        if keys.shape != values.shape or keys.shape[1:] != (self.shape.kv_heads, self.shape.dim):
            raise ValueError("K/V must have matching [tokens, kv_heads, dim] shapes")
        if not self.layers:
            layout = (len(self._pages) * self.page_size, self.shape.kv_heads, self.shape.dim)
            self.layers = [
                LayerKV(mx.zeros(layout, mx.bfloat16), mx.zeros(layout, mx.bfloat16))
                for _ in range(self.shape.layers)
            ]
        layer = self.layers[index]
        start, stop = self.length, self.length + keys.shape[0]
        if self._contiguous:
            layer.keys[start:stop] = keys
            layer.values[start:stop] = values
        else:
            # Write each contiguous span once, including a partially filled first page.
            cursor = start
            while cursor < stop:
                page, within = divmod(cursor, self.page_size)
                size = min(self.page_size - within, stop - cursor)
                dst = self._pages[page] * self.page_size + within
                src = cursor - start
                layer.keys[dst : dst + size] = keys[src : src + size]
                layer.values[dst : dst + size] = values[src : src + size]
                cursor += size
        return layer

    def dense(self, layer: LayerKV, end: int):
        """Materialize non-contiguous pages only for reference attention."""
        if self._contiguous:
            return layer.keys[:end], layer.values[:end]
        logical = mx.arange(end, dtype=mx.uint32)
        pages = mx.array(self._pages, dtype=mx.uint32)
        rows = pages[logical // self.page_size] * self.page_size + logical % self.page_size
        return layer.keys[rows], layer.values[rows]

    def evaluate(self, *outputs):
        if self.paged_layers:
            mx.eval(*outputs, [layer.pool.pending_arrays for layer in self.paged_layers])
            return
        # Initial dense attention doesn't consume the scattered writes. Force them
        # before returning a token, rather than charging that work to the next step.
        mx.eval(
            *outputs, [tensor for layer in self.layers for tensor in (layer.keys, layer.values)]
        )

    def close(self):
        for layer in self.paged_layers:
            layer.release()
        self.paged_layers.clear()
        self._owner = None
        self.layers.clear()
        self.closed = True
        self.length = 0

    def __enter__(self):
        if self.closed:
            raise ValueError("Cannot reopen a closed session")
        return self

    def __exit__(self, *_):
        self.close()
