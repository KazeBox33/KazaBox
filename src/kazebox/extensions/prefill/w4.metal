// Adapted from the TinyLLM W4A16 prefill kernel. See docs/tinyllm.md and LICENSES.
// X [M,N] times dequant(W [K,N/8])^T -> Y [M,K]. One iteration consumes one G128.
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

template <int Rows, int Groups, bool Tail>
[[kernel]] void w4_group128(
    device const bfloat* scales [[buffer(0)]], device const bfloat* biases [[buffer(1)]],
    device bfloat* a [[buffer(2)]], device const uint* packed [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]], constant int& K [[buffer(7)]],
    uint2 tile [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int cols = 64, depth = 128, stride = depth + 8;
    constexpr int lanes_per_channel = Groups * 32 / cols;
    constexpr int words_per_lane = depth / (8 * lanes_per_channel);
    alignas(16) threadgroup bfloat weights[cols * stride];

    // Reuse 64 weight rows across up to eight consecutive token tiles.
    // For a final stripe of six, two smaller stripes (4 + 2) avoid the M5
    // down-projection throughput cliff. The host may pad one whole tile.
    if (!Tail) {
        uint start = tile.y / 8 * 8;
        uint span = min(8u, grid.y - start);
        if (span == 6) {
            start = tile.y / 4 * 4;
            span = min(4u, grid.y - start);
        }
        const uint slot = (tile.y - start) * grid.x + tile.x;
        tile = uint2(slot / span, start + slot % span);
        if (tile.y >= uint(M / Rows)) return;
    }
    // The separate tail dispatch slides back into the last complete input tile.
    // Only it needs a store guard; all X reads have fixed extents.
    const int row = Tail ? M - Rows : int(tile.y) * Rows;
    const int col = tile.x * cols;
    const int channel = col + tid / lanes_per_channel;
    const int word0 = (tid % lanes_per_channel) * words_per_lane;
    const device uint* src = packed + size_t(channel) * (N / 8) + word0;
    const size_t metadata = size_t(channel) * (N / depth);
    auto dst = reinterpret_cast<threadgroup bfloat4*>(
        weights + (tid / lanes_per_channel) * stride + word0 * 8);

    tensor<device bfloat, dextents<int, 2>, tensor_inline> x(a, dextents<int, 2>(N, M));
    tensor<threadgroup bfloat, extents<int, depth, cols>, tensor_inline> w(
        weights, extents<int, depth, cols>(), array<int, 2>{1, stride});
    constexpr auto desc = matmul2d_descriptor(
        Rows, cols, depth, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<Groups>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<
        decltype(x.slice<depth, Rows>(0, 0)), decltype(w), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (int start = 0; start < N; start += depth) {
        uint words[words_per_lane];
        #pragma clang loop unroll(full)
        for (int i = 0; i < words_per_lane; ++i) words[i] = src[start / 8 + i];

        // Keep each nibble in place. Fold powers of 16 into scale once per group.
        constexpr ushort4 masks(0x000f, 0x00f0, 0x0f00, 0xf000);
        const size_t g = metadata + start / depth;
        const float4 scale = float(scales[g]) * float4(1, 1.f/16, 1.f/256, 1.f/4096);
        const float4 bias(biases[g]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < words_per_lane; ++i) {
            const ushort2 halves = as_type<ushort2>(words[i]);
            dst[2*i] = bfloat4(fma(float4(ushort4(halves.x) & masks), scale, bias));
            dst[2*i+1] = bfloat4(fma(float4(ushort4(halves.y) & masks), scale, bias));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto input = x.slice<depth, Rows>(start, row);
        mm.run(input, w, acc);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        const auto pos = acc.get_multidimensional_index(i);
        if (!Tail || (pos[1] < Rows && pos[0] < cols && row + pos[1] >= M - M % 128))
            out[size_t(row + pos[1]) * K + col + pos[0]] = bfloat(acc[i]);
    }
}

instantiate_kernel("kazebox_w4_g4", w4_group128, 128, 4, false);
instantiate_kernel("kazebox_w4_g8", w4_group128, 128, 8, false);
instantiate_kernel("kazebox_w4_tail32", w4_group128, 32, 4, true);
instantiate_kernel("kazebox_w4_tail64", w4_group128, 64, 4, true);
instantiate_kernel("kazebox_w4_tail96", w4_group128, 96, 4, true);
instantiate_kernel("kazebox_w4_tail128", w4_group128, 128, 4, true);
