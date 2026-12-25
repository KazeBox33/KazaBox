"""Qwen Sparse Attention. Retain K/V, complete four-token summaries and a short tail."""

from typing import NamedTuple

import mlx.core as mx

from . import sparse
from .blocks import centered_norm
from .verify import verifying


class AttentionState(NamedTuple):
    keys: mx.array
    values: mx.array
    summaries: mx.array
    tail: mx.array

    @property
    def length(self):
        return self.keys.shape[2]


class DecodeState(NamedTuple):
    """Keep the long immutable prompt separate from the short generated suffix."""

    base_k: mx.array
    base_v: mx.array
    new_k: mx.array
    new_v: mx.array
    summaries: mx.array
    tail: mx.array

    @property
    def length(self):
        return self.base_k.shape[2] + self.new_k.shape[2]

    def joined(self):
        return AttentionState(
            mx.concatenate([self.base_k, self.new_k], axis=2),
            mx.concatenate([self.base_v, self.new_v], axis=2),
            self.summaries,
            self.tail,
        )


# Text shares one position across all MRoPE axes. Keep sin, cos and both
# multiply-adds together in FP32: even one rounded Q can change a later route.
_rope = mx.fast.metal_kernel(
    name="kazebox_rope64",
    input_names=["x", "angles"],
    output_names=["out"],
    source="""
        uint row = thread_position_in_grid.x / 32;
        uint j = thread_position_in_grid.x % 32;
        uint base = row * x_shape[3] + j;
        float theta = angles[(row % x_shape[2]) * 32 + j];
        float a = float(x[base]), b = float(x[base + 32]);
        float c = metal::cos(theta), s = metal::sin(theta);
        out[base] = T(a*c - b*s);
        out[base + 32] = T(b*c + a*s);
        for (uint d = 64; d < uint(x_shape[3]); d += 32) out[base + d] = x[base + d];
    """,
)


def _rotate(x, angles):
    return _rope(
        inputs=[x, angles],
        template=[("T", x.dtype)],
        grid=(x.size // x.shape[-1] * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


def select_blocks(query, summaries, end, *, top_k=512):
    """Sorted complete block IDs. A short row needs no index lookup at all."""
    length = query.shape[2]
    count = summaries.shape[2]
    if count <= top_k:
        return None
    dots = query.astype(mx.float32) @ summaries.astype(mx.float32).swapaxes(-1, -2)
    scores = mx.maximum(dots, 0).sum(axis=1) / query.shape[-1] ** 0.5
    if sparse.RADIX and top_k == 512 and count == end // 4:
        return sparse.select_512(scores, end)
    ends = mx.arange(end - length + 1, end + 1)[None, :, None]
    complete = ends // 4
    scores = mx.where(mx.arange(count) < complete, scores, -mx.inf)
    picks = mx.argpartition(scores, kth=-top_k, axis=-1)[..., -top_k:]
    return mx.sort(mx.where(picks < complete, picks.astype(mx.int32), -1), axis=-1)


def decode_mask(selected, end):
    """Vector SDPA consumes a boolean mask rather than a list of complete blocks."""
    if selected is None:
        return None
    complete, tail = divmod(end, 4)
    mask = mx.put_along_axis(
        mx.zeros((*selected.shape[:2], complete), mx.bool_),
        selected,
        mx.ones(selected.shape, mx.bool_),
        axis=-1,
    )
    full = mx.repeat(mask, 4, axis=-1)
    return mx.pad(full, [(0, 0), (0, 0), (0, tail)], constant_values=True)[:, None]


# Keep the reduction tree independent of the chunk shape. The 2048 selected
# positions are right aligned; short rows compute their first valid slot
# directly. The last (incomplete) block is appended after the selected ones.
_indexed = mx.fast.metal_kernel(
    name="kazebox_qsa_256",
    input_names=["q", "k", "v", "ids"],
    output_names=["out"],
    source="""
        const uint tid = threadgroup_position_in_grid.y;
        const uint group = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint length = q_shape[2], context = k_shape[2];
        // Consecutive groups work on the same token and K/V head.
        const uint pack = 8 / G;
        const uint step = (tid / pack) % length;
        const uint head = tid / (length * pack) * 8 + (tid % pack) * G;
        const uint row = head * length + step;
        const uint end = context - length + step + 1;
        const uint full = end / 4;
        const uint available = min(full, 512u) * 4;
        const uint select_base = (head / 16 * length + step) * 512;
        const uint kv_base = (head / 8 * context) * 256 + lane * 8;
        // Each lane owns the same eight columns in G independent heads.
        float query[G][8], accum[G][8] = {};
        float peak[G], total[G] = {};
        for (uint g = 0; g < G; ++g) {
            peak[g] = -FLT_MAX;
            for (uint j = 0; j < 8; ++j)
                query[g][j] = float(q[(row + length * g) * 256 + lane * 8 + j]) * 0.0625f;
        }
        uint rank = (group + available) % 32;
        const uint tail = full * 4 + group;
        const uint rounds = rank < available ? 1 + (available - 1 - rank) / 32 : 0;
        for (uint r = 0; r < rounds + uint(tail < end); ++r, rank += 32) {
            uint pos = tail;
            if (r < rounds) {
                pos = rank;
                if (full > 512) pos = 4 * ids[select_base + rank / 4] + rank % 4;
            }
            if (pos >= end) continue;
            const uint base = kv_base + pos * 256;
            float key[8], value[8];
            for (uint j = 0; j < 8; ++j) {
                key[j] = float(k[base + j]);
                value[j] = float(v[base + j]);
            }
            for (uint g = 0; g < G; ++g) {
                float dot = 0;
                for (uint j = 0; j < 8; ++j) dot += query[g][j] * key[j];
                dot = simd_sum(dot);
                float old = peak[g];
                peak[g] = max(old, dot);
                float correction = fast::exp(old - peak[g]);
                float weight = fast::exp(dot - peak[g]);
                total[g] = total[g] * correction + weight;
                for (uint j = 0; j < 8; ++j)
                    accum[g][j] = accum[g][j] * correction + weight * value[j];
            }
        }

        threadgroup float2 stats[32];
        threadgroup float4 partial[32][32];
        for (uint g = 0; g < G; ++g) {
            if (lane == 0) stats[group] = float2(peak[g], total[g]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float2 local = stats[lane];
            const float adjust = fast::exp(local.x - simd_max(local.x));
            const float denom = simd_sum(local.y * adjust);
            // Transpose in two rounds to stay within the threadgroup memory budget.
            for (uint half_idx = 0; half_idx < 8; half_idx += 4) {
                const uint i = half_idx;
                partial[lane][group] = float4(accum[g][i], accum[g][i+1], accum[g][i+2], accum[g][i+3]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float4 combined = simd_sum(partial[group][lane] * adjust) / denom;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0) {
                    for (uint j = 0; j < 4; ++j)
                        out[(row + length * g) * 256 + group * 8 + i + j] = T(combined[j]);
                }
            }
        }
    """,
)


def indexed_attention(q, k, v, selected):
    if selected is None:
        selected = mx.zeros((1,), mx.int32)
    heads = 2 if sparse.SUPPORTED and q.dtype == mx.bfloat16 else 1
    return _indexed(
        inputs=[q, k, v, selected],
        template=[("T", q.dtype), ("G", heads)],
        grid=(1024, q.size // (256 * heads), 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


class QSA:
    def __init__(self, reader, angles):
        self.angles = angles
        self.q = reader.matrix("q_proj", 8192, 2048)
        self.k = reader.matrix("k_proj", 512, 2048)
        self.v = reader.matrix("v_proj", 512, 2048)
        self.output = reader.matrix("o_proj", 2048, 4096)
        self.q_norm = reader.take("q_norm.weight", (256,))
        self.k_norm = reader.take("k_norm.weight", (256,))
        indexer = reader.child("indexer")
        self.index = indexer.matrix("index_qk_proj", 640, 2048)
        self.iq_norm = indexer.take("q_layernorm.weight", (128,))
        self.ik_norm = indexer.take("k_layernorm.weight", (128,))

    def select(self, projection, previous, start, end):
        batch = projection.shape[0]
        raw = projection[:, :, 4]
        if previous is not None:
            raw = mx.concatenate([previous.tail, raw], axis=1)
            summaries = previous.summaries
        else:
            summaries = mx.zeros((batch, 1, 0, 128), projection.dtype)
        complete = raw.shape[1] // 4
        if complete:
            grouped = raw[:, : complete * 4].reshape(batch, complete, 4, 128)
            pooled = grouped.astype(mx.float32).mean(axis=2).astype(projection.dtype)
            new = centered_norm(pooled, self.ik_norm)[:, None]
            positions = self.angles[(start // 4) * 4 : (end // 4) * 4 : 4]
            summaries = mx.concatenate([summaries, _rotate(new, positions)], axis=2)
        tail = mx.contiguous(raw[:, complete * 4 :])
        if summaries.shape[2] <= 512:
            selected = None
        else:
            query = centered_norm(projection[:, :, :4], self.iq_norm).swapaxes(1, 2)
            selected = select_blocks(_rotate(query, self.angles[start:end]), summaries, end)
        return selected, summaries, tail

    def attend(self, q, k, v, index, previous):
        length = q.shape[2]
        if length > 1 and verifying.get() and not self.q.stable:
            # Match native vector SDPA at every position, including the sparse boundary.
            outputs, states = [], []
            for i in range(length):
                pos = slice(i, i + 1)
                out, previous = self.attend(
                    q[:, :, pos], k[:, :, pos], v[:, :, pos], index[:, pos], previous
                )
                outputs.append(out)
                states.append(previous)
            verifying.get().layers.append(states)
            return mx.concatenate(outputs, axis=2), previous
        start = previous.length if previous is not None else 0
        end = start + length
        selected, summaries, tail = self.select(index, previous, start, end)
        angles = self.angles[start:end]
        q, k = _rotate(q, angles), _rotate(k, angles)
        if sparse.SUPPORTED and not self.q.stable and length == 1 and end >= 4096:
            # At 4096 MLX switches to a two-pass vector reduction on this device.
            if isinstance(previous, DecodeState):
                base_k, base_v = previous.base_k, previous.base_v
                k = mx.concatenate([previous.new_k, k], axis=2)
                v = mx.concatenate([previous.new_v, v], axis=2)
            else:
                base_k, base_v = previous.keys, previous.values
            state = DecodeState(base_k, base_v, k, v, summaries, tail)
            attended = sparse.sparse_decode(q, base_k, base_v, k, v, selected)
            return attended, state.joined() if k.shape[2] >= 1024 else state
        if isinstance(previous, DecodeState):
            previous = previous.joined()
        if previous is not None:
            k = mx.concatenate([previous.keys, k], axis=2)
            v = mx.concatenate([previous.values, v], axis=2)
        if not self.q.stable and length == 1:
            # Native reference dispatch uses vector SDPA even with sparse selection.
            attended = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=1 / 16, mask=decode_mask(selected, end)
            )
        else:
            attended = indexed_attention(q, k, v, selected)
        return attended, AttentionState(k, v, summaries, tail)

    def project(self, x):
        batch, length, _ = x.shape
        index = self.index(x).reshape(batch, length, 5, 128)
        q, gate = mx.split(self.q(x).reshape(batch, length, 16, 512), 2, axis=-1)
        k = self.k(x).reshape(batch, length, 2, 256)
        v = self.v(x).reshape(batch, length, 2, 256).swapaxes(1, 2)
        q = centered_norm(q, self.q_norm).swapaxes(1, 2)
        k = centered_norm(k, self.k_norm).swapaxes(1, 2)
        return q, k, v, index, gate

    def chunks(self, inputs, state):
        """Share one causal K/V concatenation, not one copy of history per chunk."""
        if inputs[0].shape[1] == 1 and not self.q.stable:
            outputs = []
            for x in inputs:
                update, state = self(x, state)
                outputs.append(update)
            return outputs, state
        if isinstance(state, DecodeState):
            state = state.joined()
        # Fast mode uses a different SDPA reduction for a one-token tail.
        if inputs[-1].shape[1] == 1 and not self.q.stable:
            outputs, state = self.chunks(inputs[:-1], state) if len(inputs) > 1 else ([], state)
            final, state = self(inputs[-1], state)
            return [*outputs, final], state

        q, k, v, indices, gates = zip(*(self.project(x) for x in inputs), strict=True)
        start = state.keys.shape[2] if state is not None else 0
        end = start + sum(x.shape[1] for x in inputs)
        angles = self.angles[start:end]
        query = _rotate(mx.concatenate(list(q), axis=2), angles)
        key = _rotate(mx.concatenate(list(k), axis=2), angles)
        value = mx.concatenate(list(v), axis=2)
        if state is not None:
            key = mx.concatenate([state.keys, key], axis=2)
            value = mx.concatenate([state.values, value], axis=2)

        # Keep each indexer's original shape: changing the set of padded columns
        # can change ties at the top-k boundary. Only tail and summaries recur.
        selected = []
        for index in indices:
            length = index.shape[1]
            ids, summary, tail = self.select(index, state, start, start + length)
            state = AttentionState(key, value, summary, tail)
            start += length
            if end // 4 > 512:
                selected.append(ids if ids is not None else mx.zeros((1, length, 512), mx.int32))
                if start > 8192 and len(selected) % 3 == 0:
                    mx.eval(selected[-3:], summary, tail)
        picks = mx.concatenate(selected, axis=1) if selected else None
        attention = indexed_attention(query, key, value, picks).swapaxes(1, 2)
        outputs = []
        offset = 0
        for gate in gates:
            count = gate.shape[1]
            update = attention[:, offset : offset + count] * mx.sigmoid(gate)
            outputs.append(self.output(update.reshape(1, count, -1)))
            offset += count
        return outputs, state

    def __call__(self, x, previous):
        batch, length, _ = x.shape
        q, k, v, index, gate = self.project(x)
        if isinstance(previous, list):
            # Keep projections batched. Only positions and attention depend on
            # each request's history length; no padded keys enter the cache.
            outputs, state = [], []
            for i, old in enumerate(previous):
                row = slice(i, i + 1)
                y, new = self.attend(q[row], k[row], v[row], index[row], old)
                outputs.append(y)
                state.append(new)
            attended = mx.concatenate(outputs)
        else:
            attended, state = self.attend(q, k, v, index, previous)
        gated = attended.swapaxes(1, 2) * mx.sigmoid(gate)
        return self.output(gated.reshape(batch, length, -1)), state
