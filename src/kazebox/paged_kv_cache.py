# Adapted from TinyLLM (Apache-2.0) for KazeBox; see LICENSES and docs/tinyllm.md.
from contextlib import contextmanager
from dataclasses import dataclass

import mlx.core as mx

from kazebox.extensions import tiny_llm_ext


@dataclass
class PagedKvMetadata:
    key_pages: mx.array
    value_pages: mx.array
    block_table: mx.array
    context_lens: mx.array
    page_size: int
    mask: mx.array | str | None = None
    shared_pages: frozenset[int] = frozenset()


class TinyKvPagedPool:
    """Physical K/V storage shared by requests in one transformer layer."""

    def __init__(self, page_size: int = 128):
        if type(page_size) is not int or page_size <= 0:
            raise ValueError("page_size must be a positive integer")
        self.page_size = page_size
        self.growth_limit = None
        self._clear()

    def _clear(self) -> None:
        self._storage: tuple[mx.array, mx.array] | None = None
        self._num_pages = 0
        # An ordered set gives both LIFO reuse and constant-time double-free checks.
        self._free: dict[int, None] = {}
        # A newly allocated page has one owner. Only shared, full pages need a counter.
        self._shared: dict[int, int] = {}
        self.reused_page_allocations = 0
        self.storage_growths = 0
        self.copied_pages_on_growth = 0
        self.copied_bytes_on_growth = 0

    @property
    def num_pages(self) -> int:
        """Number of page IDs issued, including those returned to the pool."""
        return self._num_pages

    @property
    def num_free_pages(self) -> int:
        return len(self._free)

    @property
    def capacity(self) -> int:
        return 0 if self._storage is None else self._storage[0].shape[0]

    @property
    def storage_nbytes(self) -> int:
        return 0 if self._storage is None else sum(x.nbytes for x in self._storage)

    @property
    def pending_arrays(self):
        """Allow one MLX evaluation across all layers of a chunk."""
        return self._storage or ()

    def allocate_page(self) -> int:
        if self._free:
            page_id, _ = self._free.popitem()
            self.reused_page_allocations += 1
            return page_id
        if self._storage is not None and self.num_pages == self.capacity:
            self._grow(self._storage[0], self.num_pages + 1)
        page_id = self._num_pages
        self._num_pages += 1
        return page_id

    def _check_live(self, page_id: int) -> None:
        if type(page_id) is not int or not 0 <= page_id < self.num_pages or page_id in self._free:
            raise ValueError(f"page {page_id} is not allocated")

    def read_page(self, page_id: int) -> tuple[mx.array, mx.array]:
        self._check_live(page_id)
        if self._storage is None:
            raise ValueError("page storage has not been initialized")
        keys, values = self._storage
        return keys[page_id : page_id + 1], values[page_id : page_id + 1]

    def validate_chunk(self, key: mx.array, value: mx.array) -> None:
        if key.ndim != 4 or key.shape != value.shape or key.shape[0] != 1 or min(key.shape) <= 0:
            raise ValueError("expected matching nonempty [1, heads, tokens, dim] keys and values")
        if key.dtype != value.dtype or key.dtype not in (mx.float32, mx.bfloat16):
            raise ValueError("keys and values must use the same float32 or bfloat16 dtype")
        if self._storage is not None:
            pages = self._storage[0]
            if (
                key.shape[1] != pages.shape[1]
                or key.shape[3] != pages.shape[3]
                or key.dtype != pages.dtype
            ):
                raise ValueError("KV heads, head dimension and dtype must match the pool")

    def _grow(self, key: mx.array, required: int) -> None:
        capacity = max(4, self.capacity * 2)
        while capacity < required:
            capacity *= 2
        if self.growth_limit is not None:
            # The scheduler limits live pages. Do not round its budget up to a power of two.
            capacity = max(required, min(capacity, self.growth_limit))
        shape = (capacity, key.shape[1], self.page_size, key.shape[3])
        keys = mx.zeros(shape, dtype=key.dtype)
        values = mx.zeros(shape, dtype=key.dtype)
        if self._storage is not None:
            keys[: self.num_pages], values[: self.num_pages] = self._storage
            self.copied_pages_on_growth += self.num_pages
            self.copied_bytes_on_growth += self.storage_nbytes
        self._storage = keys, values
        self.storage_growths += 1

    def write_page_slice(
        self,
        page_id: int,
        start: int,
        key: mx.array,
        value: mx.array,
    ) -> None:
        self._check_live(page_id)
        if page_id in self._shared:
            raise ValueError("Shared prefix pages are read-only")
        self.validate_chunk(key, value)
        if type(start) is not int or start < 0 or start + key.shape[2] > self.page_size:
            raise ValueError("write must fit within a single page")
        if self._storage is None:
            # Only the first write tells us the number of KV heads, head dim and dtype.
            self._grow(key, self.num_pages)
        keys, values = self._storage
        # Keep the lazy write dependencies even though the physical buffers are shared.
        self._storage = (
            tiny_llm_ext.paged_cache_update(keys, mx.contiguous(key), page_id, start),
            tiny_llm_ext.paged_cache_update(values, mx.contiguous(value), page_id, start),
        )

    def retain_page(self, page_id: int) -> None:
        self._check_live(page_id)
        self._shared[page_id] = self._shared.get(page_id, 1) + 1

    def is_shared(self, page_id: int) -> bool:
        return page_id in self._shared

    def free_page(self, page_id: int) -> None:
        self._check_live(page_id)
        if page_id in self._shared:
            self._shared[page_id] -= 1
            if self._shared[page_id] == 1:
                del self._shared[page_id]
            return
        self._free[page_id] = None

    def reset(self) -> None:
        if self.num_free_pages != self.num_pages:
            raise ValueError("cannot reset a pool with live pages")
        self._clear()

    def materialize(self) -> None:
        if self._storage is not None:
            mx.eval(*self._storage)

    def decode(self, op, q, k, v, table, lengths):
        """Keep the scatter in the dependency chain for the next MLX evaluation."""
        out, keys, values = op.decode(q, k, v, *self._storage, table, lengths)
        self._storage = keys, values
        return out

    def metadata(
        self, table: mx.array, lengths: mx.array, mask: mx.array | str | None
    ) -> PagedKvMetadata:
        if self._storage is None:
            raise ValueError("cannot return metadata without page storage")
        keys, values = self._storage
        return PagedKvMetadata(
            keys[: self.num_pages],
            values[: self.num_pages],
            table,
            lengths,
            self.page_size,
            mask,
            frozenset(self._shared),
        )

    @contextmanager
    def append_transaction(self, caches: list["TinyKvPagedCache"]):
        """Restore all participating requests if any write or metadata step fails."""
        # Keep the MLX array references, not a deep copy of the KV buffers.
        storage, num_pages, free = self._storage, self._num_pages, self._free.copy()
        reused, growths = self.reused_page_allocations, self.storage_growths
        pages, nbytes = self.copied_pages_on_growth, self.copied_bytes_on_growth
        before = [(c, c.page_ids.copy(), c.page_lens.copy(), c.offset) for c in caches]
        try:
            yield
        except BaseException:
            self._storage, self._num_pages, self._free = storage, num_pages, free
            self.reused_page_allocations, self.storage_growths = reused, growths
            self.copied_pages_on_growth, self.copied_bytes_on_growth = pages, nbytes
            for cache, ids, lens, offset in before:
                cache.page_ids[:], cache.page_lens[:], cache.offset = ids, lens, offset
            raise


class TinyKvPagedCache:
    """One request's logical sequence in one layer's shared pool."""

    def __init__(self, pool: TinyKvPagedPool):
        self.pool = pool
        self.page_size = pool.page_size
        self.page_ids: list[int] = []
        self.page_lens: list[int] = []
        self.offset = 0

    @property
    def num_pages(self) -> int:
        return len(self.page_ids)

    @property
    def key_values(self) -> tuple[mx.array, mx.array] | None:
        return self.gather_dense() if self.offset else None

    def reserve_tail(self, count: int) -> tuple[int, int, int]:
        """Reserve at most the space left on this page. Caller owns the transaction."""
        if not self.page_ids or self.page_lens[-1] == self.page_size:
            self.page_ids.append(self.pool.allocate_page())
            self.page_lens.append(0)
        page = self.page_ids[-1]
        if page in self.pool._shared:
            raise ValueError("Shared prefix pages are read-only")
        start = self.page_lens[-1]
        take = min(self.page_size - start, count)
        self.page_lens[-1] += take
        self.offset += take
        return page, start, take

    def _append(self, key: mx.array, value: mx.array) -> None:
        cursor = 0
        while cursor < key.shape[2]:
            # cursor indexes the incoming chunk; start indexes the current tail page.
            page, start, take = self.reserve_tail(key.shape[2] - cursor)
            self.pool.write_page_slice(
                page,
                start,
                key[:, :, cursor : cursor + take, :],
                value[:, :, cursor : cursor + take, :],
            )
            cursor += take

    def gather_dense(self) -> tuple[mx.array, mx.array]:
        if not self.page_ids:
            raise ValueError("cannot gather an empty cache")
        keys, values = [], []
        for page_id, length in zip(self.page_ids, self.page_lens, strict=True):
            key, value = self.pool.read_page(page_id)
            keys.append(key[:, :, :length, :])
            values.append(value[:, :, :length, :])
        if self.num_pages == 1:
            return keys[0], values[0]
        return mx.concat(keys, axis=2), mx.concat(values, axis=2)

    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, mx.array | str | None]:
        self.pool.validate_chunk(key, value)
        with self.pool.append_transaction([self]):
            self._append(key, value)
            keys, values = self.gather_dense()
            return keys, values, self.offset, mask

    def block_table(self, max_pages: int | None = None) -> mx.array:
        width = self.num_pages if max_pages is None else max_pages
        if type(width) is not int or width < self.num_pages:
            raise ValueError("max_pages must cover all logical pages")
        return mx.array([self.page_ids + [-1] * (width - self.num_pages)], dtype=mx.int32)

    def context_lens(self) -> mx.array:
        return mx.array([self.offset], dtype=mx.int32)

    def paged_metadata(
        self,
        max_pages: int | None = None,
        mask: mx.array | str | None = None,
    ) -> PagedKvMetadata:
        return self.pool.metadata(self.block_table(max_pages), self.context_lens(), mask)

    def update_and_fetch_paged(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
        *,
        step=None,
        slot=0,
    ) -> PagedKvMetadata:
        self.pool.validate_chunk(key, value)
        with self.pool.append_transaction([self]):
            self._append(key, value)
            if step is not None:
                return step.single(self, slot, mask)
            return self.paged_metadata(mask=mask)

    def materialize(self) -> None:
        self.pool.materialize()

    def reuse_page(self, page_id: int):
        if self.offset % self.page_size:
            raise ValueError("A prefix must end at a page boundary")
        self.pool.retain_page(page_id)
        self.page_ids.append(page_id)
        self.page_lens.append(self.page_size)
        self.offset += self.page_size

    def rewind(self, n: int):
        if type(n) is not int or not 0 <= n <= self.offset:
            raise ValueError("rewind length must be between zero and the cache length")
        if n == 0:
            return
        end = self.offset - n
        if end % self.page_size and self.page_ids[end // self.page_size] in self.pool._shared:
            raise ValueError("Cannot rewind into a shared prefix page")
        self.offset = end
        keep = (self.offset + self.page_size - 1) // self.page_size
        while self.num_pages > keep:
            self.pool.free_page(self.page_ids.pop())
            self.page_lens.pop()
        if keep:
            self.page_lens[-1] = self.offset - (keep - 1) * self.page_size

    def release(self):
        self.rewind(self.offset)
