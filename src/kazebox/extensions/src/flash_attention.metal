#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

namespace flash_attention {
using BF8 = simdgroup_matrix<bfloat, 8, 8>;
constexpr constant uint D = 128, BQ = 32, BK = 16;
constexpr constant uint QV_STRIDE = D + 2, KT_STRIDE = BK + 2;

template <uint Rows, bool Transpose = false>
inline void load_tile(threadgroup bfloat* dst, device const bfloat* src, uint live, uint tid) {
    for (uint row = 0; row < Rows; ++row) {
        uint index = Transpose ? tid * KT_STRIDE + row : row * QV_STRIDE + tid;
        dst[index] = row < live ? src[row * D + tid] : bfloat(0);
    }
}

inline float row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}

inline float row_sum(float x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}
}  // namespace flash_attention

[[kernel]] void week2_dense_prefill_mma_bf16_d128(
    device const bfloat* q [[buffer(0)]], device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]], device const float* mask [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& length [[buffer(5)]], constant uint& context [[buffer(6)]],
    constant float& scale [[buffer(7)]], constant uint& causal [[buffer(8)]],
    constant uint& masked [[buffer(9)]], constant uint& heads [[buffer(10)]],
    constant uint& kv_heads [[buffer(11)]], uint2 block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    using namespace flash_attention;
    const uint q0 = block.x * BQ;
    const uint kv_head = block.y / (heads / kv_heads);
    const size_t q_base = (size_t(block.y) * length + q0) * D;
    const size_t kv_base = size_t(kv_head) * context * D;
    const uint row = group * 8 + ((lane >> 1) & 3) + ((lane >> 2) & 4);
    const uint col = (lane & 1) * 2 + ((lane >> 1) & 4);
    const uint query_pos = q0 + row;

    threadgroup bfloat q_tile[BQ * QV_STRIDE];
    threadgroup bfloat kv_tile[D * KT_STRIDE];
    load_tile<BQ>(q_tile, q + q_base, min(BQ, length - q0), tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY, l = 0.0f;
    simdgroup_float8x8 accum[D / 8];
    for (uint j = 0; j < D / 8; ++j)
        accum[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int past = int(context) - int(length);
    const uint end = causal ? uint(max(0, past + int(min(q0 + BQ, length)))) : context;
    for (uint start = 0; start < end; start += BK) {
        const size_t offset = kv_base + size_t(start) * D;
        const uint live = min(BK, context - start);
        load_tile<BK, true>(kv_tile, k + offset, live, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 scores[2];
        for (uint j = 0; j < 2; ++j)
            scores[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dim = 0; dim < D; dim += 8) {
            BF8 left;
            simdgroup_load(left, q_tile + group * 8 * QV_STRIDE + dim, QV_STRIDE);
            for (uint j = 0; j < 2; ++j) {
                BF8 right;
                simdgroup_load(right, kv_tile + dim * KT_STRIDE + j * 8, KT_STRIDE);
                simdgroup_multiply_accumulate(scores[j], left, right, scores[j]);
            }
        }

        float local_max = -INFINITY;
        for (uint j = 0; j < 2; ++j) {
            for (uint i = 0; i < 2; ++i) {
                const uint key_pos = start + j * 8 + col + i;
                const bool valid = query_pos < length && key_pos < context &&
                    (!causal || int(key_pos) <= past + int(query_pos));
                float score = valid ? scores[j].thread_elements()[i] * scale : -INFINITY;
                if (masked && valid)
                    score += mask[(size_t(block.y) * length + query_pos) * context + key_pos];
                scores[j].thread_elements()[i] = score;
                local_max = max(local_max, score);
            }
        }

        const float next_m = max(m, row_max(local_max));
        const float alpha = m == -INFINITY ? 0.0f : fast::exp(m - next_m);
        BF8 weights[2];
        float local_sum = 0.0f;
        for (uint j = 0; j < 2; ++j) {
            for (uint i = 0; i < 2; ++i) {
                const float score = scores[j].thread_elements()[i];
                const float p = score == -INFINITY ? 0.0f : fast::exp(score - next_m);
                local_sum += p;
                weights[j].thread_elements()[i] = bfloat(p);
            }
        }
        l = l * alpha + row_sum(local_sum);
        m = next_m;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile<BK>(kv_tile, v + offset, live, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < D / 8; ++j) {
            for (uint i = 0; i < 2; ++i) accum[j].thread_elements()[i] *= alpha;
            for (uint t = 0; t < 2; ++t) {
                BF8 values;
                simdgroup_load(values, kv_tile + t * 8 * QV_STRIDE + j * 8, QV_STRIDE);
                simdgroup_multiply_accumulate(accum[j], weights[t], values, accum[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (query_pos >= length) return;
    for (uint j = 0; j < D / 8; ++j)
        for (uint i = 0; i < 2; ++i)
            out[q_base + row * D + j * 8 + col + i] =
                l > 0.0f ? bfloat(accum[j].thread_elements()[i] / l) : bfloat(0);
}
