"""Qwen4 has four residual streams and a shared expert in addition to the routed ones."""

import mlx.core as mx
import mlx.nn as nn

from kazebox.memory.rows import DiskRows

from . import projections, sparse
from .verify import verifying
from .weights import Matrix


@mx.compile
def centered_norm(x, weight):
    y = x.astype(mx.float32)
    y *= mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + 1e-6)
    return (y * (1 + weight.astype(mx.float32))).astype(x.dtype)


def stream_norm(x, weight):
    return centered_norm(x.reshape(*x.shape[:-1], 4, -1), weight.reshape(4, -1)).reshape(x.shape)


@mx.compile
def _mix(projected, normed):
    streams = (mx.sigmoid(projected) * normed).reshape(*normed.shape[:-1], 4, -1)
    return mx.mean(streams, axis=-2)


@mx.compile
def _inject(residual, branch, projected):
    weights = 2 * mx.sigmoid(projected / 4)
    update = weights[..., None] * branch[..., None, :]
    return residual + update.reshape(residual.shape)


class Mixer:
    def __init__(self, reader, *, final=False):
        self.norm = reader.take("hc_norm.weight", (8192,))
        self.down = reader.matrix("input_mix_weight_down", 256, 8192)
        self.up = reader.matrix("input_mix_weight_up", 8192, 256)
        self.inject = None if final else reader.matrix("block_inject_weight", 4, 8192)

    def __call__(self, residual):
        normed = stream_norm(residual, self.norm)
        hidden = nn.silu(self.down(normed) / 4)
        mixed = _mix(self.up(hidden), normed)
        if self.inject is None:
            return mixed
        return mixed, self.inject.rows(normed)

    @staticmethod
    def combine(residual, branch, gates):
        return _inject(residual, branch, gates)


@mx.compile
def swiglu(gate, up):
    return nn.silu(gate) * up


def route(logits, k):
    probs = mx.softmax(logits, axis=-1, precise=True)
    ids = mx.argpartition(probs, kth=-k, axis=-1)[..., -k:]
    selected = mx.take_along_axis(probs, ids, axis=-1)
    return ids, selected / selected.sum(axis=-1, keepdims=True)


class MoE:
    def __init__(self, reader, shape):
        self.k = shape.top_k
        self.experts = shape.experts
        width, inner = shape.width, shape.inner
        self.router = reader.matrix("gate", shape.experts, width)
        switch = reader.child("switch_mlp")
        specs = [
            switch.projection("gate_proj", inner, width, experts=shape.experts),
            switch.projection("up_proj", inner, width, experts=shape.experts),
            switch.projection("down_proj", width, inner, experts=shape.experts),
        ]
        self.tier = None
        self.next_router = None
        if isinstance(specs[0][0], DiskRows):
            self.parts = [part for spec in specs for part in spec[:3]]
            self.formats = [spec[3:] for spec in specs]
        else:
            self.matrices = tuple(Matrix(*spec) for spec in specs)
        shared = reader.child("shared_expert")
        self.shared_gate = shared.matrix("gate_proj", inner, width)
        self.shared_up = shared.matrix("up_proj", inner, width)
        self.shared_down = shared.matrix("down_proj", width, inner)
        self.shared_scale = reader.matrix("shared_expert_gate", 1, width)

    def select(self, ids, guess=None):
        if self.tier is None:
            return self.matrices, ids
        parts, local_ids = self.tier.fetch(self.layer_id, ids, guess)
        return self._matrices(parts), mx.array(local_ids, ids.dtype)

    def _matrices(self, parts):
        return tuple(Matrix(*parts[3 * i : 3 * i + 3], *fmt) for i, fmt in enumerate(self.formats))

    def routed(self, x, ids, matrices):
        gate_w, up_w, down_w = matrices
        # Regular single-token top-k is bandwidth-bound; MLX already wins
        # there. Keep fusion for split hot/cold subsets and concurrent rows.
        small = ids.size < 64 and ids.shape != (1, 1, self.k)
        if projections.ROUTED and (small or (gate_w.stable and ids.size >= 1024)):
            out = projections.experts(x, ids, matrices, width=2 if ids.size >= 1024 else 1)
            if out is not None:
                return out
        # Group long prompts by expert, then undo that permutation before weighting.
        grouped = ids.size >= 64
        if grouped:
            order = mx.argsort(ids.flatten())
            inputs = x.reshape(-1, 1, x.shape[-1])[order // self.k]
            selected = ids.flatten()[order]
        else:
            inputs, selected = x[..., None, None, :], ids
        # MLX 0.32.5 selects grouped GEMM at B / E >= 4. Compacting E must not
        # switch an otherwise vector reduction to a different BF16 accumulation.
        sorted_ids = grouped and (self.tier is None or ids.size >= 4 * self.experts)
        gate = gate_w.experts(inputs, selected, sorted_ids=sorted_ids)
        up = up_w.experts(inputs, selected, sorted_ids=sorted_ids)
        out = down_w.experts(swiglu(gate, up), selected, sorted_ids=sorted_ids)
        if grouped:
            out = out[mx.argsort(order)]
        return out.reshape(*ids.shape, x.shape[-1])

    def __call__(self, x):
        ids, scores = route(self.router(x), self.k)
        guess = None
        if (
            self.next_router is not None
            and x.shape[:2] == (1, 1)
            and self.tier.predict_next(self.layer_id + 1)
        ):
            # Descending scores let a layer with poor predictions read only its top two.
            guess = mx.argsort(-self.next_router(x), axis=-1)[..., : self.k]
            mx.eval(ids, guess)
        if (
            self.tier is not None
            and self.tier.overlap
            and ids.size <= 32
            and (x.shape[1] == 1 or verifying.get() is not None)
            and not self.tier.prefetch
        ):
            return self._overlap(x, ids, scores), ids
        matrices, local = self.select(ids, guess)
        return self.combine(x, self.routed(x, local, matrices), scores), ids

    def _overlap(self, x, ids, scores):
        ready = None
        width = x.shape[-1]

        def subset(parts, positions, slots):
            local = mx.array(slots, ids.dtype)
            if ids.size == self.k:
                batch, local = x, local.reshape(1, 1, -1)
            else:
                # A verify window or two requests may hit the same expert.
                # Route each selected row back to its own token, not just row 0.
                rows = mx.array([i // self.k for i in positions], mx.uint32)
                batch = x.reshape(-1, width)[rows][None]
                local = local.reshape(1, -1, 1)
            return self.routed(batch, local, parts).reshape(-1, width)

        def launch(parts, hot):
            nonlocal ready
            positions, slots = zip(*hot, strict=True)
            outputs = subset(self._matrices(parts), positions, slots)
            shared = self.shared(x)
            ready = positions, outputs, shared
            mx.async_eval(outputs, shared)

        try:
            parts, local = self.tier.fetch(self.layer_id, ids, during_read=launch)
        except BaseException:
            if ready is not None:
                mx.synchronize()
            raise
        matrices = self._matrices(parts)
        if ready is None:
            return self.combine(x, self.routed(x, mx.array(local, ids.dtype), matrices), scores)
        positions, hot, shared = ready
        missing = [i for i in range(ids.size) if i not in positions]
        cold = subset(matrices, missing, local.ravel()[missing])
        # Summing two partial outputs changes BF16 rounding. Restore top-k order first.
        order = (*positions, *missing)
        restore = mx.array([order.index(i) for i in range(ids.size)], mx.uint32)
        routed = mx.concatenate([hot, cold])[restore].reshape(*ids.shape, width)
        return (routed * scores[..., None]).sum(axis=-2) + shared

    def shared(self, x):
        shared = self.shared_down(swiglu(self.shared_gate(x), self.shared_up(x)))
        return mx.sigmoid(self.shared_scale.rows(x)) * shared

    def combine(self, x, routed, scores):
        active = (routed * scores[..., None]).sum(axis=-2)
        return active + self.shared(x)

    def chunks(self, inputs):
        routes = [route(self.router(x), self.k) for x in inputs]
        ids = mx.concatenate([indices for indices, _ in routes], axis=1)
        matrices, local = self.select(ids)
        result = []
        # Only merge native chunks which already use the grouped GEMM. A short
        # tail needs the original vector reduction, as does the shared gate.
        merge = sparse.SUPPORTED and not matrices[0].stable
        start = i = 0
        while i < len(inputs):
            j = i + 1
            width = inputs[i].shape[1]
            if merge and width == 128:
                while j < min(i + 8, len(inputs)) and inputs[j].shape[1] == width:
                    j += 1
            end = start + (j - i) * width
            batch = inputs[i] if j == i + 1 else mx.concatenate(inputs[i:j], axis=1)
            routed = self.routed(batch, local[:, start:end], matrices)
            for index in range(i, j):
                offset = (index - i) * width
                scores = routes[index][1]
                result.append(
                    self.combine(inputs[index], routed[:, offset : offset + width], scores)
                )
            start = end
            i = j
        return result
