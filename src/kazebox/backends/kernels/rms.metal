// One group owns one row. Only the SIMD partial sums enter threadgroup memory.
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint simd = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint base = row * WIDTH + tid * 4;
const float4 values = float4(*reinterpret_cast<const device bfloat4*>(x + base));
float sum = 0;
#pragma clang loop unroll(full)
for (uint j = 0; j < 4; ++j) {
    sum = fma(values[j], values[j], sum);
}
sum = simd_sum(sum);
if constexpr (THREADS > 32) {
    threadgroup float partials[THREADS / 32];
    if (lane == 0) partials[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < THREADS / 32 ? partials[lane] : 0.0f);
}
// The fast reciprocal square root can round a normalized channel to the other BF16 bin.
const float factor = metal::precise::rsqrt(sum / float(WIDTH) + epsilon[0]);
const bfloat4 weight = reinterpret_cast<const device bfloat4*>(scale)[tid];
*reinterpret_cast<device bfloat4*>(out + base) = bfloat4(values * factor) * weight;
