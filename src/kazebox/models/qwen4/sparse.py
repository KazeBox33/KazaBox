"""Sparse block selection and one-token GQA on M5, matching MLX 0.32.5."""

import os

import mlx.core as mx

SUPPORTED = (
    mx.metal.is_available()
    and mx.device_info()["architecture"] == "applegpu_g17g"
    and mx.__version__ == "0.32.5"
    and not os.environ.get("MLX_SDPA_BLOCKS")
)

# MLX 0.32.5 uses stable ascending merge sort for Metal argpartition.
# For nonnegative QSA scores, unsigned FP32 bits have the same order. Find
# the 512th score by byte, then compact in time order, keeping later ties.
RADIX = SUPPORTED

_ranked = mx.fast.metal_kernel(
    name="kazebox_qsa_radix_select",
    input_names=["scores", "tail_count"],
    output_names=["picked"],
    source="""
        uint thread_id = thread_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint group = simdgroup_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.y;
        uint length = scores_shape[1], columns = scores_shape[2];
        uint end_pos = 4 * columns + tail_count[0] - length + 1 + row % length;
        uint stop = end_pos / 4;
        const device float *src = scores + row * columns;
        device int *dest = picked + row * 512;
        if (stop <= 512) {
            for (uint i = thread_id; i < 512; i += 256) dest[i] = max(-1, int(i + stop)-512);
            return;
        }
        // Descending radix search: need is one-based within the winning bin.
        threadgroup atomic_uint bins[256];
        threadgroup uint2 totals[8];
        threadgroup uint2 choice;
        uint key = 0, mask = 0, need = 512;
        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&bins[thread_id],0u,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = thread_id; i < stop; i += 256) {
                uint f = as_type<uint>(src[i]) & 0x7fffffffu;
                if ((f & mask) == key)
                    atomic_fetch_add_explicit(&bins[(f >> shift) & 255u],1u,memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint count = atomic_load_explicit(&bins[255 - thread_id],memory_order_relaxed);
            uint partial = simd_prefix_exclusive_sum(count);
            if (lane == 31) totals[group] = uint2(partial+count,0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint higher = partial + simd_sum(lane < group ? totals[lane%8].x : 0u);
            if (higher < need && need <= higher + count)
                choice = uint2(255 - thread_id, need - higher);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            key |= choice.x << shift;
            need = choice.y;
            mask |= 255u << shift;
        }
        // A contiguous slice per thread permits a stable scatter with no atomics.
        uint begin = thread_id * stop / 256;
        uint end = (thread_id + 1) * stop / 256;
        uint2 counts = 0;
        for (uint i = begin; i < end; ++i) {
            uint f = as_type<uint>(src[i]) & 0x7fffffffu;
            counts += uint2(f > key, f == key);
        }
        uint2 offset = simd_prefix_exclusive_sum(counts);
        if (lane == 31) totals[group] = offset + counts;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 previous = offset + simd_sum(lane < group ? totals[lane%8] : uint2(0));
        // Greater scores always survive. Skip the earliest excess ties.
        uint skip = simd_sum(lane < 8 ? totals[lane%8].y : 0u) - need;
        uint dst = previous.x + previous.y - min(skip,previous.y);
        for (uint i = begin; i < end; ++i) {
            uint f = as_type<uint>(src[i]) & 0x7fffffffu;
            if (f > key || (f == key && previous.y++ >= skip)) dest[dst++] = int(i);
        }
    """,
)


def select_512(scores, end):
    """Causal top 512 over [batch, tokens, complete blocks] nonnegative FP32 scores."""
    if (
        scores.ndim != 3
        or scores.dtype != mx.float32
        or scores.shape[2] != end // 4
        or scores.shape[1] > end
    ):
        raise ValueError("Incompatible QSA scores and context")
    rows = scores.shape[0] * scores.shape[1]
    return _ranked(
        inputs=[scores, mx.array([end % 4], mx.uint32)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*scores.shape[:2], 512)],
        output_dtypes=[mx.int32],
    )[0]


# Only complete four-token blocks appear in picked. Group them by block_id % 16,
# maintaining chronological order within each group. A thread reads 8 dimensions.
_partials = mx.fast.metal_kernel(
    name="kazebox_sparse_partials",
    input_names=["q", "base_k", "base_v", "new_k", "new_v", "picked"],
    output_names=["partial", "stats"],
    source="""
        const uint lane = thread_index_in_simdgroup;
        const uint slice = thread_position_in_grid.y;
        const uint head = thread_position_in_grid.z;
        const uint key_head = head / 8;
        const uint prefix = base_k_shape[2], added = new_k_shape[2];
        const uint context = prefix + added;
        const uint bucket = slice / 4;
        const uint code = bucket << 24;
        const device int* table = picked + (head / 16) * 512;
        uint lo = 0, hi = 512;
        while (lo < hi) {
            uint mid = (lo + hi) / 2;
            if (uint(table[mid]) < code) lo = mid + 1;
            else hi = mid;
        }

        float query[8], sum[8] = {};
        for (uint i = 0; i < 8; ++i)
            query[i] = float(q[head * 256 + lane * 8 + i]) * 0.0625f;
        float peak = -FLT_MAX, mass = 0.f;
        while (true) {
            bool last = lo == 512 || (uint(table[lo]) >> 24) != bucket;
            uint block = last ? context / 4 : uint(table[lo++]) - code;
            uint pos = block * 4 + (slice & 3u);
            // The unfinished tail is visible, but never participates in top-k.
            if (last && (pos >= context || (block & 15u) != bucket)) break;
            if (pos >= context) break;
            const bool past = pos < prefix;
            uint row = past ? key_head * prefix + pos : key_head * added + pos - prefix;
            uint base = row * 256 + lane * 8;
            device const T* k = past ? base_k : new_k;
            device const T* v = past ? base_v : new_v;
            float dot = 0.f;
            for (uint i = 0; i < 8; ++i) dot += query[i] * float(k[base+i]);
            dot = simd_sum(dot);
            float next = max(peak, dot);
            float a = fast::exp(peak-next), b = fast::exp(dot-next);
            peak = next;
            mass = mass * a + b;
            for (uint i = 0; i < 8; ++i)
                sum[i] = sum[i] * a + float(v[base+i]) * b;
            if (last) break;
        }

        uint block = head * 64 + slice;
        if (!lane) {
            stats[block * 2] = peak;
            stats[block * 2 + 1] = mass;
        }
        for (uint i = 0; i < 8; ++i)
            partial[block * 256 + lane * 8 + i] = T(sum[i]);
    """,
)

# A single SIMD now owns eight columns. Lane i folds partials i and i+32
# before the SIMD reduction. BF16 rounding between passes is intentional.
_merge = mx.fast.metal_kernel(
    name="kazebox_sparse_merge",
    input_names=["partial", "stats"],
    output_names=["out"],
    source="""
        const uint head = thread_position_in_grid.z;
        const uint col = thread_position_in_grid.y * 8;
        const uint first = head * 64 + thread_index_in_simdgroup;
        float p = stats[first * 2], r = stats[(first + 32) * 2];
        float top = simd_max(max(p, r));
        float u = fast::exp(p - top), v = fast::exp(r - top);
        float mass = simd_sum(metal::fma(v, stats[(first + 32)*2 + 1], u * stats[first * 2 + 1]));
        for (uint i = 0; i < 8; ++i) {
            float x = float(partial[first * 256 + col + i]);
            float y = float(partial[(first+32) * 256 + col + i]);
            float value = simd_sum(metal::fma(v, y, u * x)) / mass;
            if (!thread_index_in_simdgroup) out[head*256 + col+i] = T(value);
        }
    """,
)


def sparse_decode(q, base_k, base_v, new_k, new_v, selected):
    # The model fixes 16 query heads, 2 KV heads, D=256, and a single query.
    batch = q.shape[0]
    if (
        q.shape != (batch, 16, 1, 256)
        or selected.shape != (batch, 1, 512)
        or selected.dtype != mx.int32
        or any(
            k.shape != v.shape
            or k.shape[:2] != (batch, 2)
            or k.shape[3:] != (256,)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            for k, v in ((base_k, base_v), (new_k, new_v))
        )
    ):
        raise ValueError("Expected Qwen4 single-position attention and 512 block IDs")
    heads = batch * 16
    picked = mx.sort(((selected & 15) << 24) + selected, axis=-1)
    parts = _partials(
        inputs=[q, base_k, base_v, new_k, new_v, picked],
        template=[("T", q.dtype)],
        grid=(32, 64, heads),
        threadgroup=(32, 4, 1),
        output_shapes=[(heads, 64, 256), (heads, 64, 2)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return _merge(
        inputs=parts,
        template=[("T", q.dtype)],
        grid=(32, 32, heads),
        threadgroup=(32, 4, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
