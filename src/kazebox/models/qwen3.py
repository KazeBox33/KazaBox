"""Single-sequence Qwen3. The model computes only the next-token distribution."""

from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx

from kazebox.cache import PAGE_SIZE, SessionState
from kazebox.models.weights import Weights


class Qwen3:
    def __init__(self, weights: Weights, ops=None):
        self.weights = weights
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
    def load(cls, directory: Path, ops=None):
        return cls(Weights.load(directory), ops)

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

    def _transform(self, ids, state, trace, cache_only):
        s, op = self.shape, self.ops
        length = ids.size
        position = 0 if state is None else state.length
        x = op.embed(ids, self.weights.embedding)
        if trace is not None:
            trace.append(x)
        for index, block in enumerate(self.weights.blocks):
            a = op.rms(x, block.pre, s.eps)
            q = op.linear(a, block.q).reshape(length, s.heads, s.dim)
            k = op.linear(a, block.k).reshape(length, s.kv_heads, s.dim)
            v = op.linear(a, block.v).reshape(length, s.kv_heads, s.dim)
            q = op.rope(op.rms(q, block.q_norm, s.eps), position, s.theta)
            k = op.rope(op.rms(k, block.k_norm, s.eps), position, s.theta)
            if state is not None and self.page_pools is not None:
                metadata = state.paged_layers[index].update_and_fetch_paged(
                    k.transpose(1, 0, 2)[None],
                    v.transpose(1, 0, 2)[None],
                    mask_length=length,
                    mask="causal" if length > 1 else None,
                )
                attended = op.paged(q, metadata)
            else:
                layer = state.write(index, k, v) if state is not None else None
                if position:
                    attended = op.paged(q, layer, state, position + length)
                else:
                    attended = op.attention(q, k, v)
            x = x + op.linear(attended.reshape(length, -1), block.out)

            a = op.rms(x, block.post, s.eps)
            hidden = op.activate(op.linear(a, block.gate), op.linear(a, block.up))
            x = x + op.linear(hidden, block.down)
            if trace is not None:
                trace.append(x)

        scores = None
        if not cache_only:
            last = op.rms(x[-1:], self.weights.norm, s.eps)
            scores = op.linear(last, self.weights.embedding)[0]
        return scores
