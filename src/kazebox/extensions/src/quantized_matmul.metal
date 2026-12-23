#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"
#include "cooperative_matrix.h"

template <typename T, typename IndexT>
[[kernel]] void quantized_embedding_w4a16_g128(
    device const IndexT* indices [[buffer(0)]],
    device const T* scales [[buffer(1)]],
    device const T* biases [[buffer(2)]],
    device const uint32_t* weights [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant const int& tokens [[buffer(5)]],
    constant const int& dim [[buffer(6)]],
    constant const int& vocab_size [[buffer(7)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= uint(tokens * dim)) return;
    constexpr uint32_t mask = 0xFu;
    const int token = int(index / uint(dim));
    const int column = int(index - uint(token * dim));
    const int row = int(indices[token]);
    if (row < 0 || row >= vocab_size) {
        out[index] = T(0);
        return;
    }
    const int packed_cols = dim / 8;
    const int groups_per_row = dim / 128;
    const uint32_t packed = weights[row * packed_cols + column / 8];
    const int shift = (column % 8) * 4;
    const float code = float((packed >> shift) & mask);
    const float scale = float(scales[row * groups_per_row + column / 128]);
    const float bias = float(biases[row * groups_per_row + column / 128]);
    out[index] = T(code * scale + bias);
}

instantiate_kernel("quantized_embedding_w4a16_g128_f16_i32", quantized_embedding_w4a16_g128, half, int32_t);
instantiate_kernel("quantized_embedding_w4a16_g128_bf16_i32", quantized_embedding_w4a16_g128, bfloat16_t, int32_t);
instantiate_kernel("quantized_embedding_w4a16_g128_f16_u32", quantized_embedding_w4a16_g128, half, uint32_t);
instantiate_kernel("quantized_embedding_w4a16_g128_bf16_u32", quantized_embedding_w4a16_g128, bfloat16_t, uint32_t);

template <typename T>
[[kernel]] void quantized_matmul_w4a16_g128(
    device const T* scales [[buffer(0)]],
    device const T* biases [[buffer(1)]],
    device const T* a [[buffer(2)]],
    device const uint32_t* b [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant const int& M [[buffer(5)]],
    constant const int& N [[buffer(6)]],
    constant const int& K [[buffer(7)]],
    uint3 group_id [[threadgroup_position_in_grid]],
    uint3 thread_id [[thread_position_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]) {
    constexpr int bits = 4;
    constexpr int group_size = 128;
    constexpr int packs_per_item = 32 / bits;
    constexpr uint32_t item_mask = (1 << bits) - 1;

    const int i = group_id.x * threads_per_threadgroup.x + thread_id.x;
    const int k = group_id.y * threads_per_threadgroup.y + thread_id.y;

    if (i >= M || k >= K) {
        return;
    }

    const int groups_per_row = N / group_size;
    int a_loc = i * N;
    int b_loc = k * (N / packs_per_item);
    int scale_bias_loc = k * groups_per_row;

    float sum = 0.0f;
    for (int group_idx = 0; group_idx < groups_per_row; group_idx++) {
        const float scale = static_cast<float>(scales[scale_bias_loc]);
        const float bias = static_cast<float>(biases[scale_bias_loc]);

        for (int item_idx = 0; item_idx < group_size; item_idx += packs_per_item) {
            uint32_t packed = b[b_loc];

            for (int pack_idx = 0; pack_idx < packs_per_item; pack_idx++) {
                uint32_t q = (packed >> (pack_idx * bits)) & item_mask;
                float w = static_cast<float>(q) * scale + bias;
                sum += static_cast<float>(a[a_loc + pack_idx]) * w;
            }

            a_loc += packs_per_item;
            b_loc += 1;
        }

        scale_bias_loc += 1;
    }

    out[i * K + k] = static_cast<T>(sum);
}

instantiate_kernel("quantized_matmul_w4a16_g128_f16", quantized_matmul_w4a16_g128, half);
instantiate_kernel("quantized_matmul_w4a16_g128_bf16", quantized_matmul_w4a16_g128, bfloat16_t);

template <typename T>
[[kernel]] void quantized_matvec_x2_w4a16_g128(
    device const T* scales [[buffer(0)]],
    device const T* biases [[buffer(1)]],
    device const T* a [[buffer(2)]],
    device const uint32_t* b [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant const int& M [[buffer(5)]],
    constant const int& N [[buffer(6)]],
    constant const int& K [[buffer(7)]],
    uint3 group_id [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_id [[simdgroup_index_in_threadgroup]]) {
    const int i = group_id.y;
    const int k0 = group_id.x * 4 + simd_id * 2;
    const int k1 = k0 + 1;
    const int packs_per_row = N / 8;
    const int groups_per_row = N / 128;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    // Lanes stride over packed words; one activation load serves both outputs.
    for (int p = lane; p < packs_per_row; p += 32) {
        const int g = p / 16;
        const uint32_t packed0 = k0 < K ? b[k0 * packs_per_row + p] : 0;
        const uint32_t packed1 = k1 < K ? b[k1 * packs_per_row + p] : 0;
        const float scale0 = k0 < K ? static_cast<float>(scales[k0 * groups_per_row + g]) : 0.0f;
        const float scale1 = k1 < K ? static_cast<float>(scales[k1 * groups_per_row + g]) : 0.0f;
        const float bias0 = k0 < K ? static_cast<float>(biases[k0 * groups_per_row + g]) : 0.0f;
        const float bias1 = k1 < K ? static_cast<float>(biases[k1 * groups_per_row + g]) : 0.0f;
        for (int j = 0; j < 8; j++) {
            const float x = static_cast<float>(a[i * N + p * 8 + j]);
            const float q0 = static_cast<float>((packed0 >> (j * 4)) & 0xF);
            const float q1 = static_cast<float>((packed1 >> (j * 4)) & 0xF);
            sum0 += x * (q0 * scale0 + bias0);
            sum1 += x * (q1 * scale1 + bias1);
        }
    }

    // Even lanes without a packed word must participate in both reductions.
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0 && i < M) {
        if (k0 < K) out[i * K + k0] = static_cast<T>(sum0);
        if (k1 < K) out[i * K + k1] = static_cast<T>(sum1);
    }
}

instantiate_kernel("quantized_matvec_x2_w4a16_g128_f16", quantized_matvec_x2_w4a16_g128, half);
instantiate_kernel("quantized_matvec_x2_w4a16_g128_bf16", quantized_matvec_x2_w4a16_g128, bfloat16_t);

// Each nibble stays in place. The matching activation already includes 16^-j.
inline float dot_masked_halfword(float4 scaled_x, uint halfword) {
    return dot(scaled_x, float4(halfword & 0x000Fu, halfword & 0x00F0u,
                                halfword & 0x0F00u, halfword & 0xF000u));
}

template <typename T>
[[kernel]] void quantized_matvec_x4_fast_w4a16_g128(
    device const T* scales [[buffer(0)]],
    device const T* biases [[buffer(1)]],
    device const T* a [[buffer(2)]],
    device const uint32_t* b [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant const int& M [[buffer(5)]],
    constant const int& N [[buffer(6)]],
    constant const int& K [[buffer(7)]],
    uint3 group_id [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_id [[simdgroup_index_in_threadgroup]]) {
    const uint row = group_id.y;
    const uint first_col = group_id.x * 8 + simd_id * 4;
    if (row >= uint(M) || first_col >= uint(K)) return; // uniform within this SIMD group

    const uint words_per_row = N / 8;
    const uint groups_per_row = N / 128;
    const float4 inv_place(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
    float sums[4] = {};

    // Each pair of words is aligned to 16 inputs, so it cannot cross a G128 boundary.
    // scale * Σ(x * q) + bias * Σx
    for (uint p = 2u * lane; p < words_per_row; p += 2u * 32) {
        device const T* x = a + size_t(row) * N + p * 8;
        float4 scaled_x[4];
        float x_sum = 0.0f;
        for (uint h = 0; h < 4; ++h) {
            const uint j = 4 * h;
            const float4 raw(x[j], x[j+1], x[j+2], x[j+3]);
            x_sum += raw.x + raw.y + raw.z + raw.w;
            scaled_x[h] = raw * inv_place;
        }

        for (uint c = 0; c < 4 && first_col + c < uint(K); ++c) {
            const uint col = first_col + c;
            device const uint32_t* words = b + size_t(col) * words_per_row + p;
            const uint w0 = words[0], w1 = words[1];
            const float qdot = dot_masked_halfword(scaled_x[0], w0)
                             + dot_masked_halfword(scaled_x[1], w0 >> 16)
                             + dot_masked_halfword(scaled_x[2], w1)
                             + dot_masked_halfword(scaled_x[3], w1 >> 16);
            const size_t g = size_t(col) * groups_per_row + p / 16;
            sums[c] += float(scales[g]) * qdot + float(biases[g]) * x_sum;
        }
    }

    // Lanes without a word pair still contribute zero to all valid reductions.
    for (uint c = 0; c < 4 && first_col + c < uint(K); ++c) {
        const float total = simd_sum(sums[c]);
        if (lane == 0) out[size_t(row) * K + first_col + c] = static_cast<T>(total);
    }
}

instantiate_kernel("quantized_matvec_x4_fast_w4a16_g128_bf16", quantized_matvec_x4_fast_w4a16_g128, bfloat16_t);

template <typename T>
[[kernel]] void quantized_matmul_simdgroup_w4a16_g128(
    device const T* scales [[buffer(0)]], device const T* biases [[buffer(1)]],
    device const T* a [[buffer(2)]], device const uint* packed [[buffer(3)]],
    device T* out [[buffer(4)]], constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]], constant int& K [[buffer(7)]],
    uint3 tile [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort group [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup T activation_tile[32 * 32], weight_tile[32 * 32];
    const uint row0 = tile.y * 32, col0 = tile.x * 32;
    tiny_llm::CooperativeBlockMMA<T> mma(group);
    for (uint start = 0; start < uint(N); start += 32) {
        tiny_llm::CooperativeTileLoader<T>::load(activation_tile, a, row0, M, N, start, tid);
        tiny_llm::CooperativeTileLoader<T>::unpack(weight_tile, packed, scales, biases,
                                                  col0, K, N, start, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // 等待每个线程把自己部分的数据写好
        mma.add(activation_tile, weight_tile);
        // All four SIMD groups must finish reading before the next slice overwrites the tiles.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mma.store(out, row0, col0, M, K, lane);
}

instantiate_kernel("quantized_matmul_simdgroup_w4a16_g128_bf16", quantized_matmul_simdgroup_w4a16_g128, bfloat16_t);

#if __METAL_VERSION__ >= 400 && __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Four SIMD groups cooperate on Rows tokens x 64 output channels.
// Only W is staged. The activation fragments load directly from device memory.
template <int Rows>
[[kernel]] void quantized_prefill_nax_w4a16_g128(
    device const bfloat* scales [[buffer(0)]], device const bfloat* biases [[buffer(1)]],
    device bfloat* a [[buffer(2)]], device const uint* packed [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]], constant int& K [[buffer(7)]],
    uint2 tile [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int stride = 64 + 8;  // Pad each weight row by 16 bytes.
    alignas(16) threadgroup bfloat weights[64 * stride];

    // For large projections, visit adjacent token tiles with the same weights.
    // Transpose the local tile indices only within complete 8x8 regions.
    if (K % 512 == 0 && (tile.y / 8 + 1) * (8 * Rows) <= uint(M)) {
        tile = (tile / 8) * 8 + tile.yx % 8;
    }
    const int row = tile.y * Rows;
    const int col = tile.x * 64;

    // Two threads per channel; four packed words give each thread 32 weights.
    const uint channel = col + tid / 2;
    const uint offset = (tid % 2) * 32;
    const size_t scale_row = size_t(channel) * (N / 128);
    const device uint* src = packed + size_t(channel) * (N / 8) + offset / 8;
    threadgroup bfloat* dst = weights + (tid / 2) * stride + offset;

    tensor<device bfloat, dextents<int, 2>, tensor_inline> x(a, dextents<int, 2>(N, M));
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> w(
        weights, extents<int, 64, 64>(), array<int, 2>{1, stride});
    constexpr auto desc = matmul2d_descriptor(Rows, 64, 64, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(x.slice<64, Rows>(0, 0)), decltype(w), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;

    for (int start = 0; start < N; start += 64) {
        const uint4 words = *reinterpret_cast<device const packed_uint4*>(src + start / 8);
        const float4 scale = float4(scales[scale_row + start / 128]);
        const float4 bias = float4(biases[scale_row + start / 128]);
        // Do not overwrite W until every SIMD group has consumed it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const ushort2 halves = as_type<ushort2>(words[i]);
            constexpr ushort4 shifts = ushort4(0, 4, 8, 12);
            const float4 lo = float4((ushort4(halves.x) >> shifts) & 15u);
            const float4 hi = float4((ushort4(halves.y) >> shifts) & 15u);
            auto block = reinterpret_cast<threadgroup bfloat4*>(dst + i * 8);
            block[0] = bfloat4(fma(lo, scale, bias));
            block[1] = bfloat4(fma(hi, scale, bias));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row + Rows <= M) {
            auto input = x.slice<64, Rows>(start, row);
            op.run(input, w, acc);
        } else {
            // Dynamic slices retain bounds checking for the final partial tile.
            auto input = x.slice(start, row);
            op.run(input, w, acc);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        const auto pos = acc.get_multidimensional_index(i);
        if (row + pos[1] < M)
            out[size_t(row + pos[1]) * K + col + pos[0]] = bfloat(acc[i]);
    }
}

instantiate_kernel("quantized_prefill_nax_32_w4a16_g128", quantized_prefill_nax_w4a16_g128, 32);
instantiate_kernel("quantized_prefill_nax_64_w4a16_g128", quantized_prefill_nax_w4a16_g128, 64);
instantiate_kernel("quantized_prefill_nax_128_w4a16_g128", quantized_prefill_nax_w4a16_g128, 128);
#endif
