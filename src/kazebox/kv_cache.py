# Adapted from TinyLLM Week 3 (Apache-2.0); see LICENSES and docs/tinyllm.md.
"""One slot per request, shared across all transformer layers."""

import mlx.core as mx

from kazebox.attention_metadata import AttentionMetadata
from kazebox.cache import SessionState


class BatchingKvCache:
    def __init__(self, max_active_requests: int):
        if type(max_active_requests) is not int or max_active_requests < 1:
            raise ValueError("Expected a positive slot count")
        self.slots: list[SessionState | None] = [None] * max_active_requests

    def add_request(self, state: SessionState, slot: int):
        if not 0 <= slot < len(self.slots):
            raise IndexError("Invalid decode slot")
        if state.closed or self.slots[slot] is not None or state in self.slots:
            raise ValueError("Closed session or occupied slot")
        self.slots[slot] = state

    def remove_request(self, slot: int):
        if not 0 <= slot < len(self.slots):
            raise IndexError("Invalid decode slot")
        if (state := self.slots[slot]) is not None:
            state.close()
            self.slots[slot] = None

    def prepare(self, model, rows):
        length = len(rows[0])
        if any(len(row) != length for row in rows):
            raise ValueError("Expected rectangular token rows")
        self.active = [(i, s) for i, s in enumerate(self.slots) if s is not None]
        if not self.active:
            raise ValueError("A batch must have at least one active slot")
        for _, state in self.active:
            state.check(model.shape, length)
            if model.page_pools is not None:
                state.attach(model.page_pools)
            elif state.paged_layers:
                raise ValueError("A paged session cannot use the dense backend")
        self.metadata = AttentionMetadata(self.slots, map(len, rows))
        self.offsets, self.lengths = self.metadata.offsets, self.metadata.context_lens
        self.decode_pages = []
        return mx.array(rows, mx.int32)

    def _layers(self, index):
        layers = [s.paged_layers[index] for _, s in self.active]
        pool = layers[0].pool
        if any(layer.pool is not pool for layer in layers):
            raise ValueError("All slots must use the same layer pool")
        return layers, pool

    def _table(self, layers):
        rows = [()] * len(self.slots)
        for (i, _), layer in zip(self.active, layers, strict=True):
            rows[i] = layer.page_ids
        return self.metadata.block_table(rows)

    def attention(self, index, op, q, k, v):
        """[B,L,H,D]. The fast path scatters all rows with one dispatch."""
        if op.uses_paged_cache:
            if op.use_mpp and q.shape[1:] == (1, 4 * k.shape[2], 128) and q.dtype == mx.bfloat16:
                layers, pool = self._layers(index)
                if pool.page_size == 128 and pool.capacity:
                    with pool.append_transaction(layers):
                        for layer in layers:
                            layer.reserve_tail(1)
                        table = self._table(layers)
                        self.decode_pages.append((pool, table))
                        return pool.decode(op, q, k, v, table, self.lengths)
            return op.paged(
                q, self.update_and_fetch_paged(index, k.swapaxes(1, 2), v.swapaxes(1, 2))
            )
        return op.batch_attention(
            q, *self.update_and_fetch(index, k.swapaxes(1, 2), v.swapaxes(1, 2))
        )

    def update_and_fetch_paged(self, index, keys, values):
        """[B,H,L,D] -> the shared pool and a padded [B, pages] table, never dense K/V."""
        layers, pool = self._layers(index)
        length = keys.shape[2]
        with pool.append_transaction(layers):
            for (i, _), layer in zip(self.active, layers, strict=True):
                layer._append(keys[i : i + 1], values[i : i + 1])

            return pool.metadata(
                self._table(layers), self.lengths, "causal" if length > 1 else None
            )

    def update_and_fetch(self, index, keys, values):
        """Dense MLX control: right-align real history and mask padding and idle slots."""
        batch, heads, length, dim = keys.shape
        width = max(s.length for _, s in self.active) + length
        k = mx.zeros((batch, heads, width, dim), keys.dtype)
        v = mx.zeros_like(k)
        for i, state in self.active:
            layer = state.write(index, keys[i].swapaxes(0, 1), values[i].swapaxes(0, 1))
            end = state.length + length
            ki, vi = state.dense(layer, end)
            k[i, :, -end:] = ki.swapaxes(0, 1)
            v[i, :, -end:] = vi.swapaxes(0, 1)

        cols = mx.arange(width)
        valid = cols >= width - self.lengths[:, None, None, None]
        causal = cols <= width - length + mx.arange(length)[:, None]
        return k, v, valid & causal


class DecodeLookahead:
    """One uncommitted token per private tail. Never allocate, publish or advance here."""

    def __init__(self, cache):
        self.cache = cache
        self.metadata = AttentionMetadata(cache.slots, [1] * len(cache.slots))
        self.offsets, self.lengths = self.metadata.offsets, self.metadata.context_lens

    def attention(self, index, op, q, k, v):
        pool, table = self.cache.decode_pages[index]
        return pool.decode(op, q, k, v, table, self.lengths)

    def commit(self):
        # Called only if the scheduler selected the same sessions in the same order.
        for state in self.cache.slots:
            for layer in state.paged_layers:
                layer.reserve_tail(1)
            state.length += 1


class PackedKvCache:
    """One flat token axis for mixed steps. Attention still sees separate requests."""

    def __init__(self, states):
        self.slots = states
        self.active = list(enumerate(states))

    def prepare(self, model, rows):
        if not model.page_pools or len(set(self.slots)) != len(self.slots):
            raise ValueError("Packing requires distinct paged sessions")
        ids = []
        for state, row in zip(self.slots, rows, strict=True):
            state.check(model.shape, len(row))
            state.attach(model.page_pools)
            ids.extend(row)
        self.metadata = AttentionMetadata(self.slots, map(len, rows), packed=True)
        self.offsets, self.last = self.metadata.offsets, self.metadata.last
        # [T,1] makes the original RoPE accept one absolute offset per token.
        return mx.array(ids, mx.int32)[:, None]

    def attention(self, index, op, q, k, v):
        outputs = []
        for slot, state in self.active:
            part = self.metadata.spans[slot]
            layer = state.paged_layers[index]
            metadata = layer.update_and_fetch_paged(
                k[part].transpose(1, 2, 0, 3),
                v[part].transpose(1, 2, 0, 3),
                mask="causal" if part.stop - part.start > 1 else None,
                step=self.metadata,
                slot=slot,
            )
            outputs.append(op.paged(q[part, 0], metadata))
        return mx.concat(outputs, axis=0)[:, None]
