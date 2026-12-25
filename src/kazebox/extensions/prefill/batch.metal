// Qwen3-4B decode: [B,1,H,128], four query heads share one KV head.
#include <metal_stdlib>
using namespace metal;

// One SIMD writes both K and V for one (request, KV head).
kernel void batch_write(
    device const bfloat4* k [[buffer(0)]], device const bfloat4* v [[buffer(1)]],
    device bfloat4* keys [[buffer(2)]], device bfloat4* values [[buffer(3)]],
    device const int* table [[buffer(4)]], device const int* lengths [[buffer(5)]],
    constant int& width [[buffer(6)]], constant int& capacity [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const int length = lengths[group.y];
    if (length <= 0 || length > width * 128) return;
    const int pos = length - 1;
    const int page = table[group.y * width + pos / 128];
    if (page < 0 || page >= capacity) return;
    const size_t dest = ((size_t(page) * grid.x + group.x) * 128 + pos % 128) * 32 + lane;
    const size_t src = (group.y * grid.x + group.x) * 32 + lane;
    keys[dest] = k[src];
    values[dest] = v[src];
}

struct Partial {
    float4 numerator[32];
    float maximum, mass;
};

// A threadgroup covers 32, 64 or 128 tokens of one page. Its four SIMDs each
// compute one query head and read the same K/V rows, with no dense gather.
kernel void batch_partial(
    device const bfloat4* q [[buffer(0)]], device const bfloat4* keys [[buffer(1)]],
    device const bfloat4* values [[buffer(2)]], device const int* table [[buffer(3)]],
    device const int* lengths [[buffer(4)]], device Partial* parts [[buffer(5)]],
    constant int& capacity [[buffer(6)]], constant int& splits [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]], ushort head [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const int row = (group.z * grid.y + group.y) * 4 + head;
    device Partial& part = parts[row * grid.x + group.x];
    const int size = 128 / splits;
    const int start = group.x * size;
    const int page = table[(group.z * grid.x + group.x) / splits];
    const int count = min(size, lengths[group.z] - start);
    if (count <= 0 || page < 0 || page >= capacity) {
        if (lane == 0) part.mass = 0;
        return;
    }
    const size_t base = ((size_t(page) * grid.y + group.y) * 128 + start % 128) * 32 + lane;
    const float4 query = float4(q[row * 32 + lane]);
    constexpr float scale = M_LOG2E_F * 0.08838834764831844f;
    float peak = -INFINITY, mass = 0;
    float4 acc = 0;
    for (int i = 0; i < count; i += 4) {
        // Mask before loading: the unused end of a recycled page can contain NaNs.
        float4 scores = -INFINITY;
        float4 v[4];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const size_t id = base + (i + j) * 32;
            if (i + j < count) {
                scores[j] = simd_sum(dot(query, float4(keys[id]))) * scale;
                v[j] = float4(values[id]);
            } else {
                v[j] = 0;
            }
        }
        const float next = max(peak, max(max(scores.x, scores.y), max(scores.z, scores.w)));
        const float correction = fast::exp2(peak - next);
        const float4 p = fast::exp2(scores - next);
        mass = mass * correction + dot(p, float4(1));
        acc = acc * correction + p.x * v[0] + p.y * v[1] + p.z * v[2] + p.w * v[3];
        peak = next;
    }
    part.numerator[lane] = acc;
    if (lane == 0) {
        part.maximum = peak;
        part.mass = mass;
    }
}

// Rebase each partition to the same maximum, then normalize only once.
kernel void batch_merge(
    device const Partial* parts [[buffer(0)]], device bfloat4* out [[buffer(1)]],
    constant int& count [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    parts += row * count;
    float peak = -INFINITY;
    for (int i = lane; i < count; i += 32)
        if (parts[i].mass > 0) peak = max(peak, parts[i].maximum);
    peak = simd_max(peak);
    float4 sum = 0;
    float mass = 0;
    for (int i = 0; i < count; ++i) {
        if (parts[i].mass <= 0) continue;
        const float weight = fast::exp2(parts[i].maximum - peak);
        sum += weight * parts[i].numerator[lane];
        mass += weight * parts[i].mass;
    }
    out[row * 32 + lane] = mass > 0 ? bfloat4(sum / mass) : bfloat4(0);
}
