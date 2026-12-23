#include "tiny_llm_ext.h"
#include "mlx/utils.h"

#include <stdexcept>

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

namespace tiny_llm_ext {

mx::array _dense_attention_prefill_mma(
    const mx::array& q, const mx::array& k, const mx::array& v, const mx::array& mask,
    float scale, bool is_causal, bool has_mask, int num_heads, int num_kv_heads,
    mx::StreamOrDevice s) {
    if (q.ndim() != 3 || k.ndim() != 3 || k.shape() != v.shape() ||
        q.shape(2) != 128 || k.shape(2) != 128 || q.shape(1) < 9 || k.shape(1) < 1 ||
        q.dtype() != mx::bfloat16 || k.dtype() != mx::bfloat16 || v.dtype() != mx::bfloat16) {
        throw std::invalid_argument(
            "tiled prefill: expected BF16 [B*H, L, 128] with L >= 9 and matching K/V");
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || num_heads % num_kv_heads ||
        q.shape(0) % num_heads || k.shape(0) != (q.shape(0) / num_heads) * num_kv_heads) {
        throw std::invalid_argument("tiled prefill: inconsistent batch or grouped-query heads");
    }
    if (mask.dtype() != mx::float32 ||
        (has_mask && (is_causal || mask.ndim() != 3 || mask.shape(0) != q.shape(0) ||
                      mask.shape(1) != q.shape(1) || mask.shape(2) != k.shape(1)))) {
        throw std::invalid_argument("tiled prefill: expected an additive FP32 [B*Hq, L, S] mask");
    }
    auto stream = mx::to_stream(s);
    auto op = std::make_shared<Week2DensePrefillMMA>(
        stream, scale, is_causal, has_mask, num_heads, num_kv_heads);
    return mx::array(q.shape(), q.dtype(), op, {q, k, v, mask});
}

void Week2DensePrefillMMA::eval_cpu(
    const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("tiled prefill: this extension is GPU-only");
}

void Week2DensePrefillMMA::eval_gpu(
    const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
#ifdef _METAL_
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (!out.size()) return;
    for (const auto& input : inputs) {
        if (!input.flags().row_contiguous) {
            throw std::invalid_argument("tiled prefill: native inputs must be row-contiguous");
        }
    }
    const unsigned length = out.shape(1), context = inputs[1].shape(1);
    const unsigned causal = is_causal_, masked = has_mask_;
    auto& device = mx::metal::device(stream().device);
    auto kernel = device.get_kernel(
        "week2_dense_prefill_mma_bf16_d128", device.get_library("tiny_llm_ext"));
    if (kernel->threadExecutionWidth() != 32 || kernel->maxTotalThreadsPerThreadgroup() < 128) {
        throw std::runtime_error("tiled prefill: expected four 32-lane SIMD groups");
    }
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);
    for (unsigned i = 0; i < 4; ++i) encoder.set_input_array(inputs[i], i);
    encoder.set_output_array(out, 4);
    encoder.set_bytes(length, 5);
    encoder.set_bytes(context, 6);
    encoder.set_bytes(scale_, 7);
    encoder.set_bytes(causal, 8);
    encoder.set_bytes(masked, 9);
    encoder.set_bytes(num_heads_, 10);
    encoder.set_bytes(num_kv_heads_, 11);
    encoder.dispatch_threadgroups(
        MTL::Size((length + 31) / 32, out.shape(0), 1), MTL::Size(128, 1, 1));
#else
    throw std::runtime_error("tiled prefill: Metal backend required");
#endif
}

}  // namespace tiny_llm_ext
