#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

inline float row_inverse_rms(float sum, uint dim, float eps, threadgroup float* partials,
                             ushort group, ushort lane, uint groups) {
    sum = simd_sum(sum);
    if (groups == 1) return rsqrt(sum / float(dim) + eps);

    if (lane == 0) partials[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        float total = simd_sum(lane < groups ? partials[lane] : 0.0f);
        if (lane == 0) partials[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partials[0];
}

template <typename T>
[[kernel]] void week2_rms_norm_register_cached(
    device const T* x [[buffer(0)]], device const T* weight [[buffer(1)]], device T* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]], constant float& eps [[buffer(4)]],
    threadgroup float* partials [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], uint threads [[threads_per_threadgroup]]) {
    const size_t base = size_t(row) * dim;
    const uint first = 4 * tid;
    float values[4];
    float sum = 0;
    for (uint i = 0; i < 4; ++i) {
        values[i] = first + i < dim ? float(x[base + first + i]) : 0.0f;
        sum += values[i] * values[i];
    }
    const float inv = row_inverse_rms(sum, dim, eps, partials, group, lane, threads / 32);
    for (uint i = 0; i < 4 && first + i < dim; ++i)
        out[base + first + i] = T(values[i] * inv * float(weight[first + i]));
}

template <typename T>
[[kernel]] void week2_rms_norm(
    device const T* x [[buffer(0)]], device const T* weight [[buffer(1)]], device T* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]], constant float& eps [[buffer(4)]],
    threadgroup float* partials [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const size_t base = size_t(row) * dim;
    constexpr uint threads = 256;
    float sum = 0;
    for (uint col = tid; col < dim; col += threads) {
        const float value = float(x[base + col]);
        sum += value * value;
    }
    const float inv = row_inverse_rms(sum, dim, eps, partials, group, lane, threads / 32);
    for (uint col = tid; col < dim; col += threads)
        out[base + col] = T(float(x[base + col]) * inv * float(weight[col]));
}

instantiate_kernel("week2_rms_norm_register_cached_bf16", week2_rms_norm_register_cached, bfloat16_t);
instantiate_kernel("week2_rms_norm_register_cached_f16", week2_rms_norm_register_cached, half);
instantiate_kernel("week2_rms_norm_register_cached_f32", week2_rms_norm_register_cached, float);
instantiate_kernel("week2_rms_norm_bf16", week2_rms_norm, bfloat16_t);
instantiate_kernel("week2_rms_norm_f16", week2_rms_norm, half);
instantiate_kernel("week2_rms_norm_f32", week2_rms_norm, float);

template <typename T>
[[kernel]] void week2_rope(
    device const T* x [[buffer(0)]], device const int* offsets [[buffer(1)]], device T* out [[buffer(2)]],
    constant uint& length [[buffer(3)]], constant uint& heads [[buffer(4)]], constant uint& pairs [[buffer(5)]], // 进来的格式可以看成这个 (1,128,16,128) (B,L,H,D)
    constant float& exponent_step [[buffer(6)]], constant uint& traditional [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]) {
    const uint pair = gid.x, first_head = 4 * gid.y, token = gid.z;
    const uint batch = token / length, pos = token % length;
    const float angle = (float(offsets[batch]) + float(pos)) * fast::exp2(float(pair) * exponent_step);
    const float c = fast::cos(angle), s = fast::sin(angle);

    // Qwen3 pairs the two halves of a head; traditional RoPE pairs neighbors.
    const uint real = traditional ? 2 * pair : pair;
    const uint imag = real + (traditional ? 1 : pairs);
    for (uint h = first_head; h < min(first_head + 4, heads); ++h) {
        const size_t start = (size_t(token) * heads + h) * (2 * pairs); // 2*pair 相当于是dim
        const float a = float(x[start + real]), b = float(x[start + imag]);
        out[start + real] = T(a * c - b * s);
        out[start + imag] = T(b * c + a * s);
    }
}

instantiate_kernel("week2_rope_bf16", week2_rope, bfloat16_t);
instantiate_kernel("week2_rope_f16", week2_rope, half);
instantiate_kernel("week2_rope_f32", week2_rope, float);

template <typename T>
[[kernel]] void week2_swiglu(
    device const T* gate [[buffer(0)]], device const T* up [[buffer(1)]],
    device T* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float g = float(gate[i]);
    const float silu = g / (1.0f + fast::exp(-g));
    out[i] = T(silu * float(up[i]));
}

instantiate_kernel("week2_swiglu_bf16", week2_swiglu, bfloat16_t);
instantiate_kernel("week2_swiglu_f16", week2_swiglu, half);
instantiate_kernel("week2_swiglu_f32", week2_swiglu, float);
