#include "tiny_llm_ext.h"
#include "mlx/utils.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

namespace tiny_llm_ext {

mx::array paged_cache_update(const mx::array& pages, const mx::array& values, int page_id,
                             int start, mx::StreamOrDevice s) {
    if (pages.ndim() != 4 || values.ndim() != 4 || values.shape(0) != 1 ||
        pages.shape(1) != values.shape(1) || pages.shape(3) != values.shape(3) ||
        !pages.size() || !values.size()) {
        throw std::invalid_argument(
            "paged_cache_update: expected nonempty pages [P,H,page_size,D] and values [1,H,length,D]");
    }
    if (pages.dtype() != values.dtype() || (pages.dtype() != mx::float32 && pages.dtype() != mx::bfloat16)) {
        throw std::invalid_argument("paged_cache_update: expected matching float32 or bfloat16 arrays");
    }
    if (page_id < 0 || page_id >= pages.shape(0) || start < 0 || values.shape(2) > pages.shape(2) - start) {
        throw std::invalid_argument("paged_cache_update: write must fit in one existing page");
    }
    return mx::array(pages.shape(), pages.dtype(),
                     std::make_shared<PagedCacheUpdate>(mx::to_stream(s), page_id, start), {pages, values});
}

void PagedCacheUpdate::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("paged_cache_update: this extension is GPU-only");
}

void PagedCacheUpdate::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
#ifdef _METAL_
    const auto& pages = inputs[0];
    const auto& values = inputs[1];
    if (!pages.flags().row_contiguous || !values.flags().row_contiguous) {
        throw std::invalid_argument("paged_cache_update: both arrays must be row-contiguous");
    }
    // The pool owns the buffer. Earlier array handles are not snapshots of its contents.
    auto& out = outputs[0];
    out.copy_shared_buffer(pages);

    auto& device = mx::metal::device(stream().device);
    const char* name = pages.dtype() == mx::bfloat16 ? "paged_cache_update_bf16" : "paged_cache_update_f32";
    auto kernel = device.get_kernel(name, device.get_library("tiny_llm_ext"));
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(values, 0);
    encoder.set_output_array(out, 1);
    encoder.set_bytes(page_id_, 2);
    encoder.set_bytes(start_, 3);
    encoder.set_bytes(pages.shape(2), 4);

    const int dim = values.shape(3);
    encoder.dispatch_threads(MTL::Size(dim, values.shape(2), values.shape(1)),
                             MTL::Size(std::min(dim, 256), 1, 1));
#else
    throw std::runtime_error("paged_cache_update: Metal backend required");
#endif
}

mx::array paged_attention(const mx::array& q, const mx::array& key_pages,
                          const mx::array& value_pages, const mx::array& block_table,
                          const mx::array& context_lens, float scale, bool is_causal,
                          int num_kv_heads, int num_heads, mx::StreamOrDevice s) {
    if ((q.dtype() != mx::float32 && q.dtype() != mx::bfloat16) ||
        key_pages.dtype() != q.dtype() || value_pages.dtype() != q.dtype()) {
        throw std::invalid_argument("paged_attention: Q and K/V pages must share float32 or bfloat16 dtype");
    }
    if (block_table.dtype() != mx::int32 || context_lens.dtype() != mx::int32 ||
        q.ndim() != 3 || key_pages.ndim() != 4 || value_pages.ndim() != 4 ||
        block_table.ndim() != 2 || context_lens.ndim() != 1) {
        throw std::invalid_argument("paged_attention: invalid tensor dtype or rank");
    }
    if (num_kv_heads <= 0 || num_heads <= 0 || num_heads % num_kv_heads != 0 ||
        q.shape(0) % num_heads != 0 || key_pages.shape() != value_pages.shape() ||
        key_pages.shape(0) <= 0 || key_pages.shape(1) != num_kv_heads ||
        key_pages.shape(2) <= 0 || key_pages.shape(3) != q.shape(2) ||
        block_table.shape(0) != context_lens.shape(0) ||
        q.shape(0) != block_table.shape(0) * num_heads || block_table.shape(1) <= 0 ||
        q.shape(1) <= 0 || q.shape(2) <= 0 || q.shape(2) > 128) {
        throw std::invalid_argument("paged_attention: incompatible tensor shapes or head counts");
    }
    if (!std::isfinite(scale) || scale <= 0.0f) {
        throw std::invalid_argument("paged_attention: scale must be finite and positive");
    }
    return mx::array(q.shape(), q.dtype(),
                     std::make_shared<PagedAttention>(mx::to_stream(s), scale, is_causal,
                                                      num_kv_heads, num_heads),
                     {q, key_pages, value_pages, block_table, context_lens});
}

void PagedAttention::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("paged_attention: Metal backend required");
}

void PagedAttention::eval_gpu(const std::vector<mx::array>& inputs,
                              std::vector<mx::array>& outputs) {
#ifdef _METAL_
    const auto& q = inputs[0];
    const auto& key_pages = inputs[1];
    const auto& value_pages = inputs[2];
    const auto& block_table = inputs[3];
    const auto& context_lens = inputs[4];
    auto& out = outputs[0];
    for (const auto& input : inputs) {
        if (!input.flags().row_contiguous) {
            throw std::invalid_argument("paged_attention: all inputs must be contiguous");
        }
    }
    out.set_data(mx::allocator::malloc(out.nbytes()));

    const int n = q.shape(0), length = q.shape(1), dim = q.shape(2);
    const int page_size = key_pages.shape(2), max_pages = block_table.shape(1);
    const int page_count = key_pages.shape(0);
    const int causal = is_causal_;
    auto& device = mx::metal::device(stream().device);
    const bool vectorized = dim == 128 && q.dtype() == mx::bfloat16;
    const bool decode = length == 1;
    const bool tiled = vectorized && length > 8;
    const char* name;
    if (tiled) {
        name = "paged_attention_mma_bf16_d128";
    } else if (vectorized) {
        name = decode ? "paged_decode_128" : "paged_prefill_128";
    } else {
        name = q.dtype() == mx::bfloat16 ? "paged_attention_bf16" : "paged_attention_f32";
    }
    auto kernel = device.get_kernel(name, device.get_library("tiny_llm_ext"));
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q, 0);
    encoder.set_input_array(key_pages, 1);
    encoder.set_input_array(value_pages, 2);
    encoder.set_input_array(block_table, 3);
    encoder.set_input_array(context_lens, 4);
    encoder.set_output_array(out, 5);
    encoder.set_bytes(n, 6);
    encoder.set_bytes(length, 7);
    encoder.set_bytes(dim, 8);
    encoder.set_bytes(page_size, 9);
    encoder.set_bytes(max_pages, 10);
    encoder.set_bytes(causal, 11);
    encoder.set_bytes(num_kv_heads_, 12);
    encoder.set_bytes(num_heads_, 13);
    encoder.set_bytes(scale_, 14);
    encoder.set_bytes(page_count, 15);
    if (tiled) {
        // One 64-row query tile per head, eight query rows per SIMD group.
        encoder.dispatch_threadgroups(MTL::Size(n, (length + 63) / 64, 1), MTL::Size(256, 1, 1));
        return;
    }
    if (!vectorized) {
        encoder.set_threadgroup_memory_length(((dim + 3) / 4) * 4 * sizeof(float), 0);
    }
    const int groups = vectorized && decode ? 8 : 1; // decode 阶段用8个simd_group是为了拉高并行度
    encoder.dispatch_threadgroups(MTL::Size(n, length, 1), MTL::Size(32 * groups, 1, 1));
#else
    throw std::runtime_error("paged_attention: Metal backend required");
#endif
}

}  // namespace tiny_llm_ext
