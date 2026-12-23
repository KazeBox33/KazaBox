// A threadgroup computes one head or a partition of it. Each of its eight SIMD groups sees a disjoint
// subsequence of the history. Each lane owns four adjacent channels of D=128.
const uint head = threadgroup_position_in_grid.y;
const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint shard = simdgroup_index_in_threadgroup;
const uint kv_heads = k_shape[1];
const uint kv_head = head / (q_shape[1] / kv_heads);
const uint index = (row * q_shape[1] + head) * 32 + lane;
const uint split = threadgroup_position_in_grid.z;
const uint length = end_pos[0] - q_shape[0] + row + 1;
const uint start = (length * split) / PARTS;
const uint stop = (length * (split + 1)) / PARTS;
const float4 query = float4(reinterpret_cast<const device bfloat4*>(q)[index]);
constexpr float scale = 1.4426950408889634f * 0.08838834764831844f;
float4 acc = 0.0f;
float mass = 0;
float high = -INFINITY;
for (uint pos = start + shard; pos < stop; pos += 8) {
    uint token = pos;
    if constexpr (PAGED) token = pages[pos / PAGE] * PAGE + pos % PAGE;
    const uint addr = (token * kv_heads + kv_head) * 32 + lane;
    float4 key = float4(reinterpret_cast<const device bfloat4*>(k)[addr]);
    float4 value = float4(reinterpret_cast<const device bfloat4*>(v)[addr]);
    float score = simd_sum(dot(query, key)) * scale;
    float next = max(high, score);
    float old = metal::exp2(high - next);
    float weight = metal::exp2(score - next);
    acc = acc * old + value * weight;
    mass = mass * old + weight;
    high = next;
}

threadgroup float4 partial[8][32];
threadgroup float2 stats[8];
partial[shard][lane] = acc;
if (lane == 0) stats[shard] = float2(high, mass);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (shard == 0) {
    // Non-empty sequences have at least one finite maximum, including length < 8.
    float peak = stats[0].x;
    for (uint i = 1; i < 8; ++i) peak = max(peak, stats[i].x);
    float4 numerator = 0.0f;
    float denominator = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        float factor = metal::exp2(stats[i].x - peak);
        numerator += partial[i][lane] * factor;
        denominator += stats[i].y * factor;
    }
    if constexpr (PARTS == 1) {
        reinterpret_cast<device bfloat4*>(out)[index] = bfloat4(numerator / denominator);
    } else {
        const uint base = (head * PARTS + split) * 132;
        auto dst = reinterpret_cast<device float4*>(out + base);
        dst[lane] = numerator;
        if (lane == 0) dst[32] = float4(peak, denominator, 0.0f, 0.0f);
    }
}
