// Token-major causal FlashAttention. One SIMD group owns eight queries for one head.
// K/V tiles are at most 16 rows and never straddle the 32-token page boundary.
using Fragment = simdgroup_matrix<bfloat, 8, 8>;
const uint group = thread_position_in_grid.x / 32;
const uint head = thread_position_in_grid.y;
const uint q0 = 8 * group;
const uint length = q_shape[0];
if (q0 >= length) return;
const uint heads = q_shape[1], kv_heads = k_shape[1];
const uint kv_head = head / (heads / kv_heads);
const uint stride = kv_heads * 128;
const uint lane = thread_index_in_simdgroup;
// A row is shared by lanes differing at bits 0 and 3. Each lane owns two columns.
const uint r = (lane / 2) % 4 + 4 * (lane / 16);
const uint c = (lane % 2) * 2 + 4 * ((lane / 8) % 2);
const uint token = min(q0 + r, length - 1);
const uint past = end_pos[0] - length;
const uint stop = min(end_pos[0], past + q0 + 8);
const uint base = (token * heads + head) * 128;
constexpr float log2_scale = 1.4426950408889634f * 0.08838834764831844f;
float high = -INFINITY;
float mass = 0.0f;

Fragment query[16];
simdgroup_float8x8 result[16];
#pragma clang loop unroll(full)
for (uint d = 0; d < 16; ++d) {
    const uint index = base + 8 * d + c;
    query[d].thread_elements()[0] = q[index];
    query[d].thread_elements()[1] = q[index + 1];
    result[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}

for (uint start = 0; start < stop; start += 16) {
    uint physical = start;
    if constexpr (PAGED) physical = pages[start / PAGE] * PAGE + start % PAGE;
    const uint row_start = physical * stride + kv_head * 128;
    simdgroup_float8x8 dot_products[2];
    float logits[4];
    float tile_max = high;

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 2; ++t) {
        const uint key0 = start + 8 * t;
        const uint address = row_start + 8 * t * stride;
        dot_products[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16; ++d) {
            Fragment transposed;
            if (key0 + 8 <= end_pos[0]) {
                simdgroup_load(transposed, k + address + d * 8, stride, ulong2(0), true);
            } else {
                // Partial tile: do not read a padded or unmapped physical row.
                for (uint j = 0; j < 2; ++j) {
                    transposed.thread_elements()[j] = key0 + c + j < end_pos[0]
                        ? k[address + (c + j) * stride + d * 8 + r] : bfloat(0);
                }
            }
            simdgroup_multiply_accumulate(dot_products[t], query[d], transposed, dot_products[t]);
        }
        for (uint j = 0; j < 2; ++j) {
            float s = key0 + c + j <= past + token
                ? dot_products[t].thread_elements()[j] * log2_scale : -INFINITY;
            logits[2 * t + j] = s;
            tile_max = max(tile_max, s);
        }
    }
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
    const float correction = metal::exp2(high - tile_max);
    high = tile_max;
    Fragment prob[2];
    float part = 0;
    for (uint j = 0; j < 4; ++j) {
        const float p = metal::exp2(logits[j] - high);
        part += p;
        prob[j / 2].thread_elements()[j % 2] = bfloat(p);
    }
    part += simd_shuffle_xor(part, 1);
    part += simd_shuffle_xor(part, 8);
    mass = mass * correction + part;
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 16; ++d) {
        result[d].thread_elements()[0] *= correction;
        result[d].thread_elements()[1] *= correction;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 2; ++t) {
            Fragment values;
            const uint address = row_start + (8 * t + r) * stride + d * 8 + c;
            const bool valid = start + 8 * t + r < end_pos[0];
            values.thread_elements()[0] = valid ? v[address] : bfloat(0);
            values.thread_elements()[1] = valid ? v[address + 1] : bfloat(0);
            simdgroup_multiply_accumulate(result[d], prob[t], values, result[d]);
        }
    }
}
if (q0 + r < length) {
    for (uint d = 0; d < 16; ++d) {
        out[base + d * 8 + c] = bfloat(result[d].thread_elements()[0] / mass);
        out[base + d * 8 + c + 1] = bfloat(result[d].thread_elements()[1] / mass);
    }
}
