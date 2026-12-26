"""Qwen3: one next-token distribution per request, with or without a batch axis."""

from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx

from kazebox.attention_metadata import AttentionMetadata
from kazebox.cache import PAGE_SIZE, SessionState
from kazebox.kv_cache import BatchingKvCache, PackedKvCache
from kazebox.models.weights import Weights


class Qwen3:
    model_id = "Qwen3-4B"

    def __init__(self, weights: Weights, ops=None, *, fuse_prefill=False):
        self.weights = weights
        self.fuse_prefill = fuse_prefill
        self.shape = weights.shape
        if ops is None:
            # Keep the native library out of the independent MLX control process.
            from kazebox.backends.metal import MetalOps

            ops = MetalOps()
        self.ops = ops
        self.page_pools = None
        if self.ops.uses_paged_cache:
            from kazebox.paged_kv_cache import TinyKvPagedPool

            self.page_pools = [TinyKvPagedPool(PAGE_SIZE) for _ in self.weights.blocks]

    @classmethod
    def load(cls, directory: Path, ops=None, *, projections="off"):
        if projections not in ("off", "decode", "all"):
            raise ValueError("Expected projections=off, decode or all")
        weights = Weights.load(directory, fuse_projections=projections != "off")
        return cls(weights, ops, fuse_prefill=projections == "all")

    def make_runtime(self, sequences, tokens, max_blocks, enable_prefix_caching):
        from kazebox.block_manager import BlockManager
        from kazebox.capacity import KvBudget, block_bytes, profile_budget
        from kazebox.model_runner import ModelRunner

        if not self.page_pools:
            raise ValueError("LLMEngine requires a paged backend; use batch_generate for dense MLX")
        budget = (
            profile_budget(self, sequences, tokens)
            if max_blocks is None
            else KvBudget(max_blocks, block_bytes(self.shape))
        )
        blocks = BlockManager(self, budget.max_blocks, enable_prefix_caching)
        return ModelRunner(self), budget, blocks

    def create_kv_cache(self, capacity: int | None = None) -> SessionState:
        state = SessionState(self.shape, self.shape.limit if capacity is None else capacity)
        if self.page_pools is not None:
            state.attach(self.page_pools)
        return state

    def forward(
        self,
        tokens: Sequence[int],
        *,
        state: SessionState | None = None,
        trace: list[mx.array] | None = None,
        cache_only: bool = False,
    ) -> mx.array | None:
        s = self.shape
        length = len(tokens)
        if not 1 <= length <= s.limit:
            raise ValueError("Input must be non-empty and fit the model context")
        if any(type(t) is not int or not 0 <= t < s.vocab for t in tokens):
            raise ValueError("Token outside vocabulary")
        ids = mx.array(tokens, dtype=mx.int32)
        if state is None and self.page_pools is not None and not cache_only:
            # Week 3 uses physical pages even for a one-shot forward. Materialize
            # before those same slots can be handed to another request.
            with self.create_kv_cache(length) as temporary:
                scores = self._forward_ids(ids, temporary, trace)
                temporary.evaluate(scores)
                return scores
        return self._forward_ids(ids, state, trace, cache_only)

    def _forward_ids(self, ids, state, trace=None, cache_only=False):
        """Only accepts CPU-validated prompts or the previous on-device argmax."""
        if cache_only and state is None:
            raise ValueError("Cache-only prefill requires a session")
        if state is not None:
            state.check(self.shape, ids.size)
            if self.page_pools is not None:
                state.attach(self.page_pools)
        try:
            scores = self._transform(ids, state, trace, cache_only)
        except BaseException:
            if state is not None:
                # A failure in layer i must not leave earlier layers one chunk ahead.
                for layer in state.paged_layers:
                    layer.rewind(layer.offset - state.length)
            raise
        if state is not None:
            state.length += ids.size
        return scores

    def forward_batch(
        self, tokens: list[list[int]], cache: BatchingKvCache | PackedKvCache
    ) -> mx.array:
        """One logits row per slot. A packed batch can use different input lengths."""
        if not tokens or len(tokens) != len(cache.slots) or not tokens[0]:
            raise ValueError("Expected nonempty token rows matching the slots")
        for row in tokens:
            if not row or any(type(t) is not int or not 0 <= t < self.shape.vocab for t in row):
                raise ValueError("Expected nonempty rows of valid token IDs")
        ids = cache.prepare(self, tokens)
        try:
            scores = self._transform(ids, cache, None, False)
        except BaseException:
            for _, state in cache.active:
                for layer in state.paged_layers:
                    layer.rewind(layer.offset - state.length)
            raise
        for i, state in cache.active:
            state.length += len(tokens[i])
        return scores

    def _transform(self, ids, state, trace, cache_only):
        s, op = self.shape, self.ops
        batched = ids.ndim == 2
        length = ids.shape[-1]
        # Packing many tokens into [T, 1] is a prefill, not a T-way decode.
        fuse = self.fuse_prefill or (length == 1 and not isinstance(state, PackedKvCache))
        position = state.offsets if batched else (0 if state is None else state.length)
        if not batched and state is not None and self.page_pools is not None:
            step = AttentionMetadata([state], [length])
        x = op.embed(ids, self.weights.embedding)
        if trace is not None:
            trace.append(x)
        for index, block in enumerate(self.weights.blocks):
            a = op.rms(x, block.pre, s.eps)
            if fuse and block.qkv is not None:
                cuts = [s.heads * s.dim, (s.heads + s.kv_heads) * s.dim]
                q, k, v = mx.split(op.linear(a, block.qkv), cuts, axis=-1)
                v = mx.contiguous(v)  # Unlike Q/K, V doesn't go through RMSNorm.
            else:
                q, k, v = op.linear(a, block.q), op.linear(a, block.k), op.linear(a, block.v)
            q = q.reshape(*ids.shape, s.heads, s.dim)
            k = k.reshape(*ids.shape, s.kv_heads, s.dim)
            v = v.reshape(*ids.shape, s.kv_heads, s.dim)
            q = op.rope(op.rms(q, block.q_norm, s.eps), position, s.theta)
            k = op.rope(op.rms(k, block.k_norm, s.eps), position, s.theta)
            if batched:
                attended = state.attention(index, op, q, k, v)
            elif state is not None and self.page_pools is not None:
                metadata = state.paged_layers[index].update_and_fetch_paged(
                    k.transpose(1, 0, 2)[None],
                    v.transpose(1, 0, 2)[None],
                    mask_length=length,
                    mask="causal" if length > 1 else None,
                    step=step,
                )
                attended = op.paged(q, metadata)
            else:
                layer = state.write(index, k, v) if state is not None else None
                if position:
                    attended = op.paged(q, layer, state, position + length)
                else:
                    attended = op.attention(q, k, v)
            x = x + op.linear(attended.reshape(*ids.shape, -1), block.out)

            a = op.rms(x, block.post, s.eps)
            if fuse and block.gate_up is not None:
                gate, up = mx.split(op.linear(a, block.gate_up), 2, axis=-1)
            else:
                gate, up = op.linear(a, block.gate), op.linear(a, block.up)
            hidden = op.activate(gate, up)
            x = x + op.linear(hidden, block.down)
            if trace is not None:
                trace.append(x)

        scores = None
        if not cache_only:
            if isinstance(state, PackedKvCache):
                x = x[state.last]
            last = op.rms(x[..., -1:, :], self.weights.norm, s.eps)
            scores = op.linear(last, self.weights.embedding)[..., 0, :]
        return scores
