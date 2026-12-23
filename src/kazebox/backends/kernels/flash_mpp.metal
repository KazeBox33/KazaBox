// Dense M5 prefill. One SIMD group keeps 16 queries x 128 channels in flight.
// Each 16x32 score tile is consumed by the second matrix multiply in registers.
using namespace mpp::tensor_ops;
using Query = tensor<device bfloat, extents<int, 128, 16>, tensor_inline>;
using KV = tensor<device bfloat, extents<int, 128, 32>, tensor_inline>;
constexpr auto dot_plan = matmul2d_descriptor(
    16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto mix_plan = matmul2d_descriptor(
    16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dot_plan, execution_simdgroups<1>> score;
matmul2d<mix_plan, execution_simdgroups<1>> mix;
using Prob = decltype(mix.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());

const int head = threadgroup_position_in_grid.y;
const int first = threadgroup_position_in_grid.x * 16;
const int length = q_shape[0];
// Slide the last full tile back to the boundary. Ignore overlapping keys on input
// and overlapping queries on output, so no padding or out-of-range access is needed.
const int q0 = min(first, length - 16);
const int heads = q_shape[1], kv_heads = k_shape[1];
const int kv_head = head / (heads / kv_heads);
const int base = (q0 * heads + head) * 128;
Query queries(const_cast<device bfloat*>(q) + base,
              extents<int, 128, 16>(), array<int, 2>{1, heads * 128});
auto result = mix.template get_destination_cooperative_tensor<Prob, KV, float>();
#pragma clang loop unroll(full)
for (uint i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;

// On this layout each lane holds two rows, alternating every four elements.
// XOR 1 and 8 visit the other three lanes that hold the same rows.
constexpr float scale = 1.4426950408889634f * 0.08838834764831844f;
float2 maximum(-INFINITY), mass(0.0f);
for (int start = 0; start < q0 + 16; start += 32) {
    const int k0 = min(start, length - 32);
    const int source = (k0 * kv_heads + kv_head) * 128;
    const array<int, 2> strides{1, kv_heads * 128};
    KV keys(const_cast<device bfloat*>(k) + source, extents<int, 128, 32>(), strides);
    KV values(const_cast<device bfloat*>(v) + source, extents<int, 128, 32>(), strides);
    auto logits = score.template get_destination_cooperative_tensor<Query, KV, float>();
    score.run(queries, keys, logits);

    float2 peak = maximum;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < logits.get_capacity(); ++i) {
        auto ij = logits.get_multidimensional_index(i);
        const int key = k0 + ij[0];
        const bool visible = key >= start && key <= q0 + ij[1];
        logits[i] = visible ? logits[i] * scale : -INFINITY;
        const uint row = (i / 4) % 2;
        peak[row] = max(peak[row], logits[i]);
    }
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    const float2 correction = metal::exp2(maximum - peak);
    maximum = peak;
    float2 partial(0.0f);
    auto prob = mix.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < logits.get_capacity(); ++i) {
        const uint row = (i / 4) % 2;
        const float p = metal::exp2(logits[i] - peak[row]);
        partial[row] += p;
        prob[i] = bfloat(p);
    }
    partial += simd_shuffle_xor(partial, 1);
    partial += simd_shuffle_xor(partial, 8);
    mass = mass * correction + partial;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < result.get_capacity(); ++i) result[i] *= correction[(i / 4) % 2];
    mix.run(prob, values, result);
}
#pragma clang loop unroll(full)
for (uint i = 0; i < result.get_capacity(); ++i) {
    auto ij = result.get_multidimensional_index(i);
    if (q0 + ij[1] >= first) {
        out[base + ij[1] * heads * 128 + ij[0]] = bfloat(result[i] / mass[(i / 4) % 2]);
    }
}
