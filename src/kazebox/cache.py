"""Request-local, bounded KV pages. No implicit cross-request reuse."""

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx

from kazebox.models.weights import Shape

PAGE_SIZE = 32


@dataclass
class LayerKV:
    keys: mx.array
    values: mx.array


class SessionState:
    """Logical pages map to physical slots shared by all layers of one request."""

    def __init__(self, shape: Shape, capacity: int, *, page_order: Sequence[int] | None = None):
        if not 0 < capacity <= shape.limit:
            raise ValueError("Cache capacity must fit the model context")
        count = (capacity + PAGE_SIZE - 1) // PAGE_SIZE
        identity = tuple(range(count))
        pages = identity if page_order is None else tuple(page_order)
        if any(type(p) is not int for p in pages) or sorted(pages) != list(identity):
            raise ValueError("Page order must be a permutation of the physical page IDs")
        self.shape = shape
        self.capacity = capacity
        self.length = 0
        self.closed = False
        self.pages = mx.array(pages, dtype=mx.uint32)
        self._pages = pages
        self._contiguous = pages == identity
        layout = (count * PAGE_SIZE, shape.kv_heads, shape.dim)
        self.layers = [
            LayerKV(mx.zeros(layout, mx.bfloat16), mx.zeros(layout, mx.bfloat16))
            for _ in range(shape.layers)
        ]

    def check(self, shape: Shape, count: int) -> None:
        if self.closed or self.shape != shape:
            raise ValueError("Closed or incompatible session")
        if count < 1 or self.length + count > self.capacity:
            raise ValueError("Request exceeds KV capacity")

    def write(self, index: int, keys: mx.array, values: mx.array) -> LayerKV:
        """Write at the current cursor. The model advances the cursor once per forward."""
        self.check(self.shape, keys.shape[0])
        if keys.shape != values.shape or keys.shape[1:] != (self.shape.kv_heads, self.shape.dim):
            raise ValueError("K/V must have matching [tokens, kv_heads, dim] shapes")
        layer = self.layers[index]
        start, stop = self.length, self.length + keys.shape[0]
        if self._contiguous:
            layer.keys[start:stop] = keys
            layer.values[start:stop] = values
        else:
            # Write each contiguous span once, including a partially filled first page.
            cursor = start
            while cursor < stop:
                page, within = divmod(cursor, PAGE_SIZE)
                size = min(PAGE_SIZE - within, stop - cursor)
                dst = self._pages[page] * PAGE_SIZE + within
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
        rows = self.pages[logical // PAGE_SIZE] * PAGE_SIZE + logical % PAGE_SIZE
        return layer.keys[rows], layer.values[rows]

    def evaluate(self, *outputs):
        # Initial dense attention doesn't consume the scattered writes. Force them
        # before returning a token, rather than charging that work to the next step.
        mx.eval(
            *outputs, [tensor for layer in self.layers for tensor in (layer.keys, layer.values)]
        )

    def close(self):
        self.layers.clear()
        self.closed = True
        self.length = 0

    def __enter__(self):
        if self.closed:
            raise ValueError("Cannot reopen a closed session")
        return self

    def __exit__(self, *_):
        self.close()
