// Four output channels share a lane's sixteen activations. Eight lanes make one G128 group.
const uint tid = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint first = (tid / 32) * 4;
const uint width = x_shape[1];
const uint channels = packed_shape[0];
if (first >= channels) return;
float4 accum = 0.0f;

for (uint k = lane * 16; k < width; k += 512) {
    auto vec = reinterpret_cast<const device bfloat4*>(x + row * width + k);
    const float4 a = float4(vec[0]), b = float4(vec[1]);
    const float4 c = float4(vec[2]), d = float4(vec[3]);
    const float4 even = float4(a.xz, b.xz);
    const float4 odd  = float4(a.yw, b.yw);
    const float4 even2 = float4(c.xz, d.xz);
    const float4 odd2  = float4(c.yw, d.yw);
    const float sum = dot(a + b + c + d, float4(1.0f));

    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
        const uint base = (first + r) * width + k;
        const uchar4 lo = as_type<uchar4>(packed[base / 8]);
        const uchar4 hi = as_type<uchar4>(packed[base / 8 + 1]);
        const float p0 = dot(even, float4(lo & 15)) + dot(odd, float4(lo >> 4));
        const float p1 = dot(even2, float4(hi & 15)) + dot(odd2, float4(hi >> 4));
        accum[r] += fma(p0 + p1, float(scales[base / 128]), sum * float(biases[base / 128]));
    }
}
accum = simd_sum(accum);
if (lane == 0) {
    *reinterpret_cast<device bfloat4*>(out + row * channels + first) = bfloat4(accum);
}
