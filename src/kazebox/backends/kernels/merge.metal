// One SIMD group per head. Rebase each partition before normalizing just once.
const uint lane = thread_index_in_simdgroup;
const uint base = threadgroup_position_in_grid.y * PARTS * 132;
const float peak = lane < PARTS ? partial[base + lane * 132 + 128] : -INFINITY;
const float mass = lane < PARTS ? partial[base + lane * 132 + 129] : 0.0f;
const float factor = metal::exp2(peak - simd_max(peak));
const float denom = simd_sum(mass * factor);
float4 acc = 0.0f;
#pragma clang loop unroll(full)
for (uint i = 0; i < PARTS; ++i) {
    const auto src = reinterpret_cast<const device float4*>(partial + base + i * 132);
    acc += src[lane] * simd_shuffle(factor, ushort(i));
}
const uint index = threadgroup_position_in_grid.y * 32 + lane;
reinterpret_cast<device bfloat4*>(out)[index] = bfloat4(acc / denom);
