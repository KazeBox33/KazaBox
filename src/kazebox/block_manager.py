"""Prefix reuse: share individual KV pages or restore an entire session snapshot."""

from collections import OrderedDict
from weakref import WeakSet

from kazebox.scheduler import PAGE_SIZE, blocks


class PrefixBlock:
    """A canonical parent and one page of tokens identify a prefix exactly."""

    def __init__(self, key, pages):
        self.key = key
        self.pages = pages
        self.digest = hash(key)

    def __hash__(self):
        # hash((parent, tokens)) uses the parent's cached digest, never its full history.
        # Dict equality still compares parent identity and every token on a collision.
        return self.digest


class BlockManager:
    def __init__(self, model, max_blocks, enable_prefix_caching):
        self.pools = model.page_pools
        self.max_blocks = max_blocks
        self.enabled = enable_prefix_caching
        for pool in self.pools:
            if pool.capacity > max_blocks and pool.num_free_pages == pool.num_pages:
                pool.reset()
            pool.growth_limit = max_blocks
        if self.enabled and not self.pools:
            raise ValueError("Prefix caching requires paged KV")
        self.prefixes: OrderedDict[tuple[PrefixBlock | None, tuple[int, ...]], PrefixBlock] = (
            OrderedDict()
        )
        self.hits = 0

    @property
    def allocated_bytes(self):
        return sum(pool.storage_nbytes for pool in self.pools)

    @property
    def used(self):
        # Every completed forward has the same number of live blocks in every layer.
        pool = self.pools[0]
        return pool.num_pages - pool.num_free_pages

    def _evict(self, key):
        pages = self.prefixes.pop(key).pages
        for pool, page in zip(self.pools, pages, strict=True):
            pool.free_page(page)  # Drop only the index's reference.

    def reserve(self, count):
        """Evict cold prefixes before asking the scheduler to preempt a request."""
        if self.used + count <= self.max_blocks:
            return True
        for key, block in list(self.prefixes.items()):
            if self.pools[0].is_shared(block.pages[0]):
                continue  # Dropping a live request's index entry would free no memory.
            self._evict(key)
            if self.used + count <= self.max_blocks:
                return True
        return self.used + count <= self.max_blocks

    def _touch(self, request):
        # A suffix becomes unreachable if its parent is evicted first.
        block = request.prefix
        while block is not None:
            self.prefixes.move_to_end(block.key)
            block = block.key[0]

    def reuse(self, request):
        if not self.enabled:
            return
        state = request.kv_cache
        # Always leave at least one token for computing next-token logits.
        for end in range(PAGE_SIZE, len(request.tokens), PAGE_SIZE):
            key = request.prefix, tuple(request.tokens[end - PAGE_SIZE : end])
            block = self.prefixes.get(key)
            if block is None:
                break
            for layer, page in zip(state.paged_layers, block.pages, strict=True):
                layer.reuse_page(page)
            request.prefix = block
            state.length = end
        self._touch(request)

    def publish(self, request, count):
        """Only evaluated full blocks may be reused by another request."""
        if not self.enabled:
            return
        start = (request.offset - count) // PAGE_SIZE
        if start == request.offset // PAGE_SIZE:
            return
        for block in range(start, request.offset // PAGE_SIZE):
            key = request.prefix, tuple(request.tokens[block * PAGE_SIZE : (block + 1) * PAGE_SIZE])
            layers = request.kv_cache.paged_layers
            entry = self.prefixes.get(key)
            if entry is None:
                pages = tuple(layer.page_ids[block] for layer in layers)
                for pool, page in zip(self.pools, pages, strict=True):
                    pool.retain_page(page)
                entry = self.prefixes[key] = PrefixBlock(key, pages)
            else:
                # Two cold prompts can finish the same full page in one step.
                for layer, page in zip(layers, entry.pages, strict=True):
                    layer.pool.retain_page(page)
                    layer.pool.free_page(layer.page_ids[block])
                    layer.page_ids[block] = page
            request.prefix = entry
        self._touch(request)

    def clear(self):
        for key in list(self.prefixes):
            self._evict(key)


class SnapshotBlocks:
    """Shared by CUDA and MLX hybrid models. A prefix includes all causal state."""

    def __init__(self, budget, *, fixed_prefill=None, replay=False):
        self.max_blocks = budget.max_blocks
        self.fixed_prefill = fixed_prefill
        self.replay = replay
        self.prefix_slots = budget.prefix_slots
        self.prefix_limit = budget.prefix_limit
        self.prefixes = OrderedDict()
        self.live = WeakSet()
        self.hits = 0

    @property
    def used(self):
        return sum(blocks(state.length) for state in self.live)

    @property
    def allocated_bytes(self):
        snapshots = {id(s.current): s.current for s in self.live if s.current is not None}
        snapshots.update({id(s): s for s in self.prefixes.values()})
        return sum(snapshot.nbytes for snapshot in snapshots.values())

    def reserve(self, count):
        if self.fixed_prefill and not self.replay:
            # reuse() has registered the candidate already. Reserve the full
            # history up front to avoid replaying it with different chunk sizes.
            # The last sampled token does not enter the cache.
            return (
                sum(blocks(s.capacity - 1) for s in self.live if s.current is not None)
                <= self.max_blocks
            )
        return self.used + count <= self.max_blocks

    def reuse(self, request):
        state = request.kv_cache
        self.live.add(state)
        for key in sorted(self.prefixes, key=len, reverse=True):
            if self.replay and len(key) > request.prompt_length:
                continue
            # One token must remain for logits, even for an exact repeated prompt.
            if len(key) < len(request.tokens) and tuple(request.tokens[: len(key)]) == key:
                state.restore(self.prefixes[key])
                self.prefixes.move_to_end(key)
                break

    def publish(self, request, count):
        end = request.offset
        if not self.prefix_slots or not PAGE_SIZE <= end <= min(
            request.prompt_length, self.prefix_limit
        ):
            return
        if (end - count) // PAGE_SIZE == end // PAGE_SIZE and end != request.prompt_length:
            return
        # A partial final prompt is not a canonical chunk of a longer prompt.
        if self.replay and end % self.fixed_prefill:
            return
        key = tuple(request.tokens[:end])
        self.prefixes[key] = request.kv_cache.snapshot()
        self.prefixes.move_to_end(key)
        while len(self.prefixes) > self.prefix_slots:
            self.prefixes.popitem(last=False)

    def clear(self):
        self.prefixes.clear()
        self.live.clear()
