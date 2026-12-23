#include <metal_stdlib>
#include "cooperative_matrix.h"
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

template <typename T>
[[kernel]] void paged_cache_update_kernel(
    device const T* values [[buffer(0)]],
    device T* pages [[buffer(1)]],
    constant int& page_id [[buffer(2)]],
    constant int& start [[buffer(3)]],
    constant int& page_size [[buffer(4)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
    // One thread per feature: values[0,h,t,d] -> pages[page_id,h,start+t,d].
    const uint d = pos.x, t = pos.y, h = pos.z;
    const uint dim = grid.x, length = grid.y, heads = grid.z;
    const size_t src = (size_t(h) * length + t) * dim + d;
    const size_t dst = ((size_t(page_id) * heads + h) * page_size + start + t) * dim + d;
    pages[dst] = values[src];
}

instantiate_kernel("paged_cache_update_bf16", paged_cache_update_kernel, bfloat16_t);
instantiate_kernel("paged_cache_update_f32", paged_cache_update_kernel, float);

template <typename T>
[[kernel]] void paged_attention_direct(
    device const T* q [[buffer(0)]],
    device const T* key_pages [[buffer(1)]],
    device const T* value_pages [[buffer(2)]],
    device const int* block_table [[buffer(3)]],
    device const int* context_lens [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant const int& N [[buffer(6)]],
    constant const int& L [[buffer(7)]],
    constant const int& D [[buffer(8)]],
    constant const int& page_size [[buffer(9)]],
    constant const int& max_pages [[buffer(10)]],
    constant const int& is_causal [[buffer(11)]],
    constant const int& num_kv_heads [[buffer(12)]],
    constant const int& num_heads [[buffer(13)]],
    constant const float& scale [[buffer(14)]],
    constant const int& page_count [[buffer(15)]],
    threadgroup float* output_accumulator [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n = group.x;
    const int row = group.y;
    if (n >= N || row >= L) return;

    const int batch = n / num_heads;
    const int query_head = n - batch * num_heads;
    const int kv_head = query_head / (num_heads / num_kv_heads);
    const int context = context_lens[batch];
    const int causal_offset = context - L;
    const int visible_context = is_causal
        ? clamp(causal_offset + row + 1, 0, context) // 计算可以看到的上下文 clamp 是把结果限制在[0,context]
        : context;

    for (int dim = int(lane); dim < D; dim += 32) {
        output_accumulator[dim] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    const int query_offset = (n * L + row) * D;
    const int tile_count = (visible_context + 31) / 32; // 有32个线程，希望线程个线程每轮负责一个历史KV Token
    for (int tile = 0; tile < tile_count; ++tile) {
        const int key_position = tile * 32 + int(lane);
        const int logical_page = key_position / page_size;
        int physical_page = -1;
        bool valid = key_position < visible_context && logical_page < max_pages;
        if (valid) {
            physical_page = block_table[batch * max_pages + logical_page];
            valid = physical_page >= 0 && physical_page < page_count;
        }

        float score = -INFINITY;
        if (valid) {
            const int slot = key_position - logical_page * page_size;
            const int key_offset = ((physical_page * num_kv_heads + kv_head) * page_size + slot) * D;
            float dot_product = 0.0f;
            for (int dim = 0; dim < D; ++dim) {
                dot_product += float(q[query_offset + dim]) * float(key_pages[key_offset + dim]); // 算得乘积
            }
            score = dot_product * scale;
        }

        const float tile_max = simd_max(score);
        const float next_max = max(running_max, tile_max);
        const float previous_scale = running_max == -INFINITY
            ? 0.0f
            : exp(running_max - next_max);
        float probability = 0.0f;
        if (valid && next_max != -INFINITY) {
            probability = exp(score - next_max);
        }
        running_sum = previous_scale * running_sum + simd_sum(probability);
        running_max = next_max;

        for (int dim = 0; dim < D; ++dim) {
            float weighted_value = 0.0f;
            if (valid) {
                const int slot = key_position - logical_page * page_size;
                const int value_offset = ((physical_page * num_kv_heads + kv_head) * page_size + slot) * D;
                weighted_value = probability * float(value_pages[value_offset + dim]);
            }
            const float tile_output = simd_sum(weighted_value);
            if (lane == 0) {
                output_accumulator[dim] = previous_scale * output_accumulator[dim] + tile_output;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        for (int dim = 0; dim < D; ++dim) {
            const float result = running_sum > 0.0f ? output_accumulator[dim] / running_sum : 0.0f;
            out[query_offset + dim] = T(result);
        }
    }
}

instantiate_kernel("paged_attention_bf16", paged_attention_direct, bfloat16_t);
instantiate_kernel("paged_attention_f32", paged_attention_direct, float);

// Qwen D=128: each lane holds four adjacent features. Decode partitions
// the context across SIMD groups; prefill already has many independent rows.
template <int Groups>
[[kernel]] void paged_attention_128(
    device const bfloat4* q [[buffer(0)]],
    device const bfloat4* keys [[buffer(1)]],
    device const bfloat4* values [[buffer(2)]],
    device const int* table [[buffer(3)]],
    device const int* lengths [[buffer(4)]],
    device bfloat4* out [[buffer(5)]],
    constant int& length [[buffer(7)]],
    constant int& page_size [[buffer(9)]],
    constant int& width [[buffer(10)]],
    constant int& causal [[buffer(11)]],
    constant int& kv_heads [[buffer(12)]],
    constant int& heads [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    constant int& page_count [[buffer(15)]],
    uint2 pos [[threadgroup_position_in_grid]],
    ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const int batch = pos.x / heads;
    const int kv_head = (pos.x % heads) / (heads / kv_heads);
    const int context = lengths[batch];
    const int visible = Groups == 1 && causal ? context - length + int(pos.y) + 1 : context;
    const size_t row = (size_t(pos.x) * length + pos.y) * 32 + lane; // 读取Q的地址 128/4=32
    if (visible <= 0) {
        if (group == 0) out[row] = bfloat4(0);
        return;
    }
    const float4 query = float4(q[row]);
    float m = -INFINITY, z = 0.0f;
    float4 acc = 0.0f;
    for (int page = 0; page < width && page * page_size < visible; ++page) {
        const int id = table[batch * width + page];
        if (id < 0 || id >= page_count) continue;
        const size_t base = (size_t(id) * kv_heads + kv_head) * page_size;
        const int count = min(page_size, visible - page * page_size);
        for (int slot = group; slot < count; slot += Groups) { // 表示第几个k
            const size_t index = (base + slot) * 32 + lane;
            const float score = simd_sum(dot(query, float4(keys[index]))) * scale;
            const float next = max(m, score);
            const float alpha = fast::exp(m - next);
            const float beta = fast::exp(score - next);
            acc = alpha * acc + beta * float4(values[index]);
            z = alpha * z + beta;
            m = next;
        }
    }
    if constexpr (Groups == 1) {
        out[row] = bfloat4(acc / z);
    } else {
        threadgroup float2 stats[Groups];
        threadgroup float4 partial[Groups][32];
        if (lane == 0) stats[group] = float2(m, z);
        partial[group][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group != 0) return;

        // The final SIMD group merges the independently normalized page walks.
        float2 state = lane < Groups ? stats[lane] : float2(-INFINITY, 0);
        const float maximum = simd_max(state.x);
        const float factor = state.y > 0 ? fast::exp(state.x - maximum) : 0.0f;
        const float total = simd_sum(state.y * factor);
        float4 sum = 0.0f;
        for (ushort i = 0; i < Groups; ++i) {
            sum += simd_shuffle(factor, i) * partial[i][lane];
        }
        out[row] = bfloat4(sum / total);
    }
}

instantiate_kernel("paged_decode_128", paged_attention_128, 8);
instantiate_kernel("paged_prefill_128", paged_attention_128, 1);

namespace paged_mma {
constexpr constant uint D = 128, BQ = 64, BK = 32, Stride = D + 8;
using Pair = vec<bfloat, 2>;
using Fragment = simdgroup_matrix<bfloat, 8, 8>;
using Chunk = tiny_llm::CooperativeTileLoader<bfloat>::Chunk;

// Sixteen adjacent threads stage one KV row. Each thread handles two rows.
inline void stage_kv(threadgroup bfloat* kt, threadgroup bfloat* vt,
                     device const bfloat* keys, device const bfloat* values,
                     device const int* table, uint start, uint live, uint page_size,
                     uint kv_heads, uint kv_head, uint page_count, uint tid) {
    const uint first_slot = start % page_size;
    const bool single_page = first_slot + live <= page_size;
    const uint first_id = uint(table[start / page_size]);
    const uint col = (tid % 16) * 8; // 每个线程每次搬运8个特征
    for (uint row = tid / 16; row < BK; row += 16) {
        const uint dst = row * Stride + col;
        uint id = first_id, slot = first_slot + row;
        if (!single_page && row < live) {
            id = uint(table[(start + row) / page_size]);
            slot = (start + row) % page_size;
        }
        if (row < live && id < page_count) {
            const size_t src = ((size_t(id) * kv_heads + kv_head) * page_size + slot) * D + col;
            *reinterpret_cast<threadgroup Chunk*>(kt + dst) = *reinterpret_cast<device const Chunk*>(keys + src);
            *reinterpret_cast<threadgroup Chunk*>(vt + dst) = *reinterpret_cast<device const Chunk*>(values + src);
        } else { // 超出范围则填充0
            for (uint i = 0; i < 8; ++i) kt[dst + i] = vt[dst + i] = bfloat(0);
        }
    }
}

// Only the multiply needs matrix objects. Each lane owns two fragment elements.
template <bool Transpose>
inline float2 mma(Pair left, threadgroup const bfloat* right, float2 sum) { // left私有， right来自 threadgroup
    Fragment a, b;
    simdgroup_float8x8 c;
    a.thread_elements()[0] = left.x;
    a.thread_elements()[1] = left.y;
    simdgroup_load(b, right, Stride, ulong2(0), Transpose);
    c.thread_elements()[0] = sum.x;
    c.thread_elements()[1] = sum.y;
    simdgroup_multiply_accumulate(c, a, b, c);
    return float2(c.thread_elements()[0], c.thread_elements()[1]);
}
}  // namespace paged_mma

[[kernel]] void paged_attention_mma_bf16_d128(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* keys [[buffer(1)]],
    device const bfloat* values [[buffer(2)]],
    device const int* table [[buffer(3)]],
    device const int* lengths [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant uint& length [[buffer(7)]],
    constant uint& page_size [[buffer(9)]],
    constant uint& width [[buffer(10)]],
    constant uint& causal [[buffer(11)]],
    constant uint& kv_heads [[buffer(12)]],
    constant uint& heads [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    constant uint& page_count [[buffer(15)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    using namespace paged_mma;
    const uint batch = block.x / heads;
    const uint kv_head = (block.x % heads) / (heads / kv_heads);
    const uint context = lengths[batch];
    const uint q0 = block.y * BQ;
    const uint row = q0 + group * 8 + ((lane >> 1) & 3) + ((lane >> 2) & 4);
    const uint col = (lane & 1) * 2 + ((lane >> 1) & 4);
    const uint past = context > length ? context - length : 0;
    const uint end = causal ? min(context, past + q0 + BQ) : context;
    const uint visible = causal ? min(end, past + row + 1) : end;
    const float scale2 = scale * M_LOG2E_F;
    const size_t offset = (size_t(block.x) * length + row) * D + col;
    threadgroup bfloat kt[BK * Stride], vt[BK * Stride];

    Pair query[D / 8];
    float2 acc[D / 8];
    for (uint d = 0; d < D / 8; ++d) { // 加载 q
        const size_t i = offset + d * 8;
        query[d] = row < length ? Pair(q[i], q[i + 1]) : Pair(0);
        acc[d] = 0.0f;
    }
    float m = -INFINITY, z = 0.0f;
    for (uint start = 0; start < end; start += BK) { // 所有的simd都用相同的kv，每轮共同加载使用
        stage_kv(kt, vt, keys, values, table + size_t(batch) * width, start,
                 min(BK, end - start), page_size, kv_heads, kv_head, page_count, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 scores[BK / 8];
        float local_max = -INFINITY;
        for (uint j = 0; j < BK / 8; ++j) { // 一个tile有32个，8个8个一组加载
            float2 s = 0.0f;
            for (uint d = 0; d < D / 8; ++d)
                s = mma<true>(query[d], kt + j * 8 * Stride + d * 8, s);
            const uint key = start + j * 8 + col; // 这里col又可以表示q相对应的key 的 score 了
            s *= scale2;
            if (key >= visible) s.x = -INFINITY;
            if (key + 1 >= visible) s.y = -INFINITY;
            scores[j] = s;
            local_max = max(local_max, max(s.x, s.y));
        }

        // Four lanes share a row; their lane IDs differ in bits 0 and 3.
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        const float next = max(m, max(local_max, simd_shuffle_xor(local_max, 8)));
        const float alpha = fast::exp2(m - next);
        Pair weights[BK / 8];
        float local_sum = 0.0f;
        for (uint j = 0; j < BK / 8; ++j) {
            const float2 p = fast::exp2(scores[j] - next);
            local_sum += p.x + p.y;
            weights[j] = Pair(p);
        }
        local_sum += simd_shuffle_xor(local_sum, 1);
        z = z * alpha + (local_sum + simd_shuffle_xor(local_sum, 8));
        m = next;
        for (uint d = 0; d < D / 8; ++d) {
            float2 sum = alpha * acc[d];
            for (uint j = 0; j < BK / 8; ++j)
                sum = mma<false>(weights[j], vt + j * 8 * Stride + d * 8, sum);
            acc[d] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Padded query rows must still participate in every barrier above.
    if (row >= length) return;
    const float inv_z = z > 0.0f ? 1.0f / z : 0.0f;
    for (uint d = 0; d < D / 8; ++d) {
        const Pair result = Pair(acc[d] * inv_z);
        out[offset + d * 8] = result.x;
        out[offset + d * 8 + 1] = result.y;
    }
}
