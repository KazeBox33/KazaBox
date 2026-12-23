// Single-request causal prefill. Keep Q and output token-major, K/V in the
// original TinyLLM page pool. A 32-key tile never straddles a 128-token page.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

[[kernel]] void kazebox_paged_mpp(
    device bfloat* q [[buffer(0)]], device bfloat* k [[buffer(1)]],
    device bfloat* v [[buffer(2)]], device const int* table [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant int& length [[buffer(5)]],
    constant int& kv_heads [[buffer(6)]], constant int& heads [[buffer(7)]],
    constant int& past [[buffer(8)]], constant int& pages [[buffer(9)]],
    uint2 tile [[threadgroup_position_in_grid]], ushort group [[simdgroup_index_in_threadgroup]]) {
    using Query = tensor<device bfloat, extents<int, 128, 16>, tensor_inline>;
    using KV = tensor<device bfloat, extents<int, 128, 32>, tensor_inline>;
    using Tail = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto dot_plan = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto mix_plan = matmul2d_descriptor(
        16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot_plan, execution_simdgroups<1>> score;
    matmul2d<mix_plan, execution_simdgroups<1>> mix;
    using Prob = decltype(mix.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());

    const int head = tile.x;
    const int first = (tile.y * 2 + group) * 16;
    if (first >= length) return;
    const int q0 = min(first, length - 16);
    const int kv_head = head / (heads / kv_heads);
    const size_t base = (size_t(q0) * heads + head) * 128;
    Query queries(q + base, extents<int, 128, 16>(), array<int, 2>{1, heads * 128});
    auto result = mix.template get_destination_cooperative_tensor<Prob, KV, float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;

    constexpr float scale = M_LOG2E_F * 0.08838834764831844f;  // log2(e) / sqrt(128)
    float2 maximum(-INFINITY), mass(0.0f);
    for (int start = 0; start < past + q0 + 16; start += 32) {
        const int page = table[start / 128];
        if (page < 0 || page >= pages) continue;
        const size_t loc = ((size_t(page) * kv_heads + kv_head) * 128 + start % 128) * 128;
        const int remaining = past + length - start;
        auto logits = score.template get_destination_cooperative_tensor<Query, KV, float>();
        if (remaining >= 32) {
            KV keys(k + loc, extents<int, 128, 32>());
            score.run(queries, keys, logits);
        } else {
            Tail keys(k + loc, dextents<int, 2>(128, remaining));
            score.run(queries, keys, logits);
        }

        // On M5 each lane holds two rows in alternating groups of four elements.
        // XOR 1 and 8 visit the other lanes sharing those rows.
        float2 peak = maximum;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < logits.get_capacity(); ++i) {
            const auto ij = logits.get_multidimensional_index(i);
            const bool visible = start + ij[0] <= past + q0 + ij[1];
            logits[i] = visible ? logits[i] * scale : -INFINITY;
            const uint row = (i / 4) % 2;
            peak[row] = max(peak[row], logits[i]);
        }
        peak = max(peak, simd_shuffle_xor(peak, 1));
        peak = max(peak, simd_shuffle_xor(peak, 8));
        const float2 correction = fast::exp2(maximum - peak);
        maximum = peak;
        float2 partial(0.0f);
        auto prob = mix.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        #pragma clang loop unroll(full)
        for (uint i = 0; i < logits.get_capacity(); ++i) {
            const uint row = (i / 4) % 2;
            const float p = fast::exp2(logits[i] - peak[row]);
            partial[row] += p;
            prob[i] = bfloat(p);
        }
        partial += simd_shuffle_xor(partial, 1);
        partial += simd_shuffle_xor(partial, 8);
        mass = mass * correction + partial;
        // Most later tiles don't change either row's maximum. Avoid scaling
        // all 64 accumulators per lane by one in that case.
        if (correction[0] != 1.0f || correction[1] != 1.0f) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < result.get_capacity(); ++i) result[i] *= correction[(i / 4) % 2];
        }
        // Masking scores alone is insufficient: 0 * NaN in an unused V slot is NaN.
        if (remaining >= 32) {
            KV values(v + loc, extents<int, 128, 32>());
            mix.run(prob, values, result);
        } else {
            Tail values(v + loc, dextents<int, 2>(128, remaining));
            mix.run(prob, values, result);
        }
    }

    const float2 inverse = 1.0f / mass;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < result.get_capacity(); ++i) {
        const auto ij = result.get_multidimensional_index(i);
        if (q0 + ij[1] >= first)
            out[base + ij[1] * heads * 128 + ij[0]] = bfloat(result[i] * inverse[(i / 4) % 2]);
    }
}
