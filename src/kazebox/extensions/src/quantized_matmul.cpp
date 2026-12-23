#include "tiny_llm_ext.h"

#include <stdexcept>

#include <cstdint>
#include <algorithm>
#include <string>

#include "mlx/backend/common/utils.h" 
#include "mlx/backend/cpu/encoder.h"
#include "mlx/utils.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

namespace tiny_llm_ext {

mx::array quantized_matmul(
    const mx::array &scales,
    const mx::array &biases,
    int group_size,
    int bits,
    const mx::array &a,
    const mx::array &b,
    bool transpose_b,
    mx::StreamOrDevice s,
    bool use_simd
) {  // a=x , b=w.weights  b 是 packed 4-bit 权重，物理 shape 是 [K, N/8]，逻辑上代表 [K, N]。
    if (!transpose_b) {
        throw std::runtime_error("quantized_matmul currently expects transpose_b=true");
    }

    if (bits != 4) {
        throw std::runtime_error("quantized_matmul currently only supports 4-bit weights");
    }

    if (group_size != 128) {
        throw std::runtime_error("quantized_matmul currently only supports group_size=128");
    }

    // 先验证数组描述，再创建延迟计算图，避免内核按错误形状或类型读取数据。
    if (a.ndim() != 2 || b.ndim() != 2 || scales.ndim() != 2 || biases.ndim() != 2) {
        throw std::runtime_error("quantized_matmul: a, b, scales and biases must be rank-2 arrays");
    }
    if (a.dtype() != mx::float16 && a.dtype() != mx::bfloat16) {
        throw std::runtime_error("quantized_matmul: a must use float16 or bfloat16");
    }
    if (scales.dtype() != a.dtype() || biases.dtype() != a.dtype()) {
        throw std::runtime_error("quantized_matmul: a, scales and biases must use the same dtype");
    }
    if (b.dtype() != mx::uint32) {
        throw std::runtime_error("quantized_matmul: packed b must use uint32");
    }

    const int N = a.shape()[1];
    const int K = b.shape()[0];
    if (N % group_size != 0) {
        throw std::runtime_error("quantized_matmul: N must be divisible by group_size");
    }
    if (b.shape()[1] != N / 8) {
        throw std::runtime_error("quantized_matmul: packed b must have shape [K, N/8]");
    }
    const mx::Shape group_shape = {K, N / group_size};
    if (scales.shape() != group_shape || biases.shape() != group_shape) {
        throw std::runtime_error("quantized_matmul: scales and biases must have shape [K, N/group_size]");
    }

    auto stream = mx::to_stream(s);

    auto out_shape = a.shape();
    out_shape[1] = b.shape()[0];

    return mx::array(
        out_shape,
        a.dtype(),
        std::make_shared<QuantizedMatmul>(stream, group_size, bits, transpose_b, use_simd),
        {scales, biases, a, b}
    );
}

mx::array quantized_embedding(const mx::array& indices, const mx::array& scales,
                              const mx::array& biases, const mx::array& weight,
                              int group_size, int bits, mx::StreamOrDevice s) {
    if ((indices.dtype() != mx::int32 && indices.dtype() != mx::uint32) ||
        weight.dtype() != mx::uint32 ||
        (scales.dtype() != mx::float16 && scales.dtype() != mx::bfloat16) ||
        biases.dtype() != scales.dtype()) {
        throw std::invalid_argument("quantized_embedding: invalid index or weight dtype");
    }
    if (weight.ndim() != 2 || scales.ndim() != 2 || biases.shape() != scales.shape() ||
        group_size != 128 || bits != 4) {
        throw std::invalid_argument("quantized_embedding: expected 4-bit W4/G128 weights");
    }
    const int dim = weight.shape(1) * 8;
    if (dim <= 0 || dim % group_size != 0 || scales.shape(0) != weight.shape(0) ||
        scales.shape(1) != dim / group_size || weight.shape(0) <= 0) {
        throw std::invalid_argument("quantized_embedding: incompatible weight and scale shapes");
    }
    auto out_shape = indices.shape();
    out_shape.push_back(dim);
    return mx::array(out_shape, scales.dtype(),
                     std::make_shared<QuantizedEmbedding>(mx::to_stream(s)),
                     {indices, scales, biases, weight});
}

template <typename T>
void quantized_matmul_impl(
    const mx::array &scales,
    const mx::array &biases,
    const mx::array &a,
    const mx::array &b,
    mx::array &out,
    mx::Stream stream
) {
    out.set_data(mx::allocator::malloc(out.nbytes())); //表示输出需要多少个字节

    auto &encoder = mx::cpu::get_command_encoder(stream);
    encoder.set_input_array(scales); //放进容器里管理 array的生命周期
    encoder.set_input_array(biases);
    encoder.set_input_array(a);
    encoder.set_input_array(b);
    encoder.set_output_array(out);

    encoder.dispatch([
        out_ptr = out.data<T>(),
        out_shape = out.shape(),
        out_strides = out.strides(), //这里是步长
        scales = mx::array::unsafe_weak_copy(scales), //弱引用，不强行延长生命周期
        biases = mx::array::unsafe_weak_copy(biases),
        a = mx::array::unsafe_weak_copy(a),
        b = mx::array::unsafe_weak_copy(b)
    ]() {
        int M = a.shape()[0];
        int N = a.shape()[1];
        int K = b.shape()[0];

        constexpr int group_size = 128;
        constexpr int bits = 4;
        constexpr int packs_per_item = 32 / bits;

        int groups_per_row = N / group_size;  // 表示一行有多少组
        uint32_t item_mask = (1 << bits) - 1; //用来从packed uint32_t 里取出一个4-bit权重值

        const T *a_ptr = a.data<T>();
        const uint32_t *b_ptr = b.data<uint32_t>();
        const T *scales_ptr = scales.data<T>();
        const T *biases_ptr = biases.data<T>();
        //a [M,N] b[K,N/8] scale [K,N/128] bias [K,N/128]   out[M,K]
        for (int i = 0; i < M; i++) {
            for (int k = 0; k < K; k++) {
                float sum = 0.0f;

                for (int group_idx = 0; group_idx < groups_per_row; group_idx++) {
                    int64_t scale_loc = mx::elem_to_loc(
                        k * groups_per_row + group_idx,
                        scales.shape(),
                        scales.strides()
                    );
                    int64_t bias_loc = mx::elem_to_loc(
                        k * groups_per_row + group_idx,
                        biases.shape(),
                        biases.strides()
                    );

                    float scale = static_cast<float>(scales_ptr[scale_loc]); //取出scale 和 bias 并转float32
                    float bias = static_cast<float>(biases_ptr[bias_loc]);

                    int group_start = group_idx * group_size;

                    for (int item_idx = 0; item_idx < group_size; item_idx += packs_per_item) { //item_idx 是 0 8 16...120 每次处理8个权重
                        int n = group_start + item_idx; // n 表示没缩放前的位置

                        int64_t b_loc = mx::elem_to_loc(
                            k * (N / packs_per_item) + n / packs_per_item,
                            b.shape(),
                            b.strides()
                        );

                        uint32_t packed = b_ptr[b_loc];

                        for (int pack_idx = 0; pack_idx < packs_per_item; pack_idx++) { // uint32 里 取 8个 uint_4
                            uint32_t q = (packed >> (pack_idx * bits)) & item_mask;
                            float w = static_cast<float>(q) * scale + bias;

                            int64_t a_loc = mx::elem_to_loc(
                                i * N + n + pack_idx,
                                a.shape(),
                                a.strides()
                            );

                            sum += static_cast<float>(a_ptr[a_loc]) * w;
                        }
                    }
                }

                int64_t out_loc = mx::elem_to_loc(
                    i * K + k,
                    out_shape,
                    out_strides
                );
                out_ptr[out_loc] = static_cast<T>(sum);
            }
        }
    });
}

void QuantizedMatmul::eval_cpu( // 输入 a[M,N]  b:[K,N/8]  scale[K,N/128] biases[K,N/128]
    const std::vector<mx::array> &inputs,  // CPU版本是双重/三重 for loop
    std::vector<mx::array> &outputs
) {
        auto &scales = inputs[0];
        auto &biases = inputs[1];
        auto &a = inputs[2];
        auto &b = inputs[3];
        auto &out = outputs[0];

    if (out.dtype() == mx::float16) {
        return quantized_matmul_impl<mx::float16_t>(scales, biases, a, b, out, stream());
    }

    if (out.dtype() == mx::bfloat16) {
        return quantized_matmul_impl<mx::bfloat16_t>(scales, biases, a, b, out, stream());
    }

    throw std::runtime_error("QuantizedMatmul CPU only supports float16 and bfloat16");
}

void QuantizedMatmul::eval_gpu(
    const std::vector<mx::array> &inputs,
    std::vector<mx::array> &outputs
) {
#ifdef _METAL_
    auto &scales = inputs[0];
    auto &biases = inputs[1];
    auto &a = inputs[2];
    auto &b = inputs[3];
    auto &out = outputs[0];

    if (!a.flags().row_contiguous) {
        throw std::runtime_error("quantized_matmul: a must be contiguous");
    }
    if (!b.flags().row_contiguous) {
        throw std::runtime_error("quantized_matmul: b must be contiguous");
    }
    if (!scales.flags().row_contiguous || !biases.flags().row_contiguous) {
        throw std::runtime_error("quantized_matmul: scales and biases must be contiguous");
    }

    const int M = a.shape()[0];
    const int N = a.shape()[1];
    const int K = b.shape()[0];
    if (N % group_size_ != 0) {
        throw std::runtime_error("quantized_matmul: N must be divisible by group_size");
    }
    auto &s = stream();
    auto &d = mx::metal::device(s.device);
    out.set_data(mx::allocator::malloc(out.nbytes()));

    auto library = d.get_library("tiny_llm_ext");
    const bool use_matvec = use_simd_ && M > 0 && M <= 8;
    const bool use_tile = use_simd_ && M > 8 && out.dtype() == mx::bfloat16;
    // Require both M5-class GPU hardware and a Metal 4 build of the library.
    constexpr auto prefill32 = "quantized_prefill_nax_32_w4a16_g128";
    constexpr auto prefill64 = "quantized_prefill_nax_64_w4a16_g128";
    constexpr auto prefill128 = "quantized_prefill_nax_128_w4a16_g128";
    static const bool has_nax = [&] {
        if (!d.mtl_device()->supportsFamily(MTL::GPUFamilyApple10)) return false;
        auto names = library->functionNames();
        for (NS::UInteger i = 0; i < names->count(); ++i) {
            if (std::string(names->object<NS::String>(i)->utf8String()) == prefill128) {
                return true;
            }
        }
        return false;
    }();
    const bool use_nax = use_tile && has_nax && K % 64 == 0;
    const int tile_rows = !use_nax || M <= 32 ? 32 : (M <= 64 ? 64 : 128);
    const char *kernel_name = nullptr;
    if (out.dtype() == mx::float16) { //根据dtype选择kernel
        kernel_name = use_matvec ? "quantized_matvec_x2_w4a16_g128_f16"
                                : "quantized_matmul_w4a16_g128_f16";
    } else if (use_nax) {
        kernel_name = tile_rows == 128 ? prefill128 : (tile_rows == 64 ? prefill64 : prefill32);
    } else if (out.dtype() == mx::bfloat16) {
        kernel_name = use_matvec ? "quantized_matvec_x4_fast_w4a16_g128_bf16"
                                : use_tile ? "quantized_matmul_simdgroup_w4a16_g128_bf16"
                                : "quantized_matmul_w4a16_g128_bf16";
    } else {
        throw std::runtime_error("QuantizedMatmul GPU only supports float16 and bfloat16");
    }
    auto kernel = d.get_kernel(kernel_name, library);

    auto &compute_encoder = mx::metal::get_command_encoder(s);
    compute_encoder.set_compute_pipeline_state(kernel);

    compute_encoder.set_input_array(scales, 0);
    compute_encoder.set_input_array(biases, 1);
    compute_encoder.set_input_array(a, 2);
    compute_encoder.set_input_array(b, 3);
    compute_encoder.set_output_array(out, 4);

    compute_encoder.set_bytes(M, 5);
    compute_encoder.set_bytes(N, 6);
    compute_encoder.set_bytes(K, 7);

    if (use_tile) {
        if (kernel->threadExecutionWidth() != 32 || kernel->maxTotalThreadsPerThreadgroup() < 128) {
            throw std::runtime_error("quantized prefill requires four 32-lane SIMD groups");
        }
        const int tile_cols = use_nax ? 64 : 32;
        compute_encoder.dispatch_threadgroups(
            MTL::Size((K + tile_cols - 1) / tile_cols, (M + tile_rows - 1) / tile_rows, 1),
            MTL::Size(128, 1, 1)
        );
        return;
    }
    if (use_matvec) {
        // BF16 uses the course x4 schedule; keep the earlier FP16 x2 path.
        constexpr int simd_width = 32;
        constexpr int simd_groups = 2;
        const int outputs_per_group = out.dtype() == mx::bfloat16 ? 4 : 2;
        if (kernel->threadExecutionWidth() != simd_width ||
            kernel->maxTotalThreadsPerThreadgroup() < simd_width * simd_groups) {
            throw std::runtime_error("quantized_matvec requires two 32-lane SIMD groups");
        }
        const int outputs_per_threadgroup = simd_groups * outputs_per_group;
        compute_encoder.dispatch_threadgroups(
            MTL::Size((K + outputs_per_threadgroup - 1) / outputs_per_threadgroup, M, 1),
            MTL::Size(simd_width * simd_groups, 1, 1)
        );
        return;
    }

    size_t tgp_size = kernel->maxTotalThreadsPerThreadgroup();  //获取一个threadgroup最多能放多少线程 
    int x_size = 32;
    if (M <= 1) {
        x_size = 1;
    } else if (M <= 2) {
        x_size = 2;
    } else if (M <= 4) {
        x_size = 4;
    } else if (M <= 8) {
        x_size = 8;
    } else if (M <= 16) {
        x_size = 16;
    }
    int y_size = static_cast<int>(tgp_size) / x_size;

    MTL::Size num_threadgroups = MTL::Size(
        (M + x_size - 1) / x_size,
        (K + y_size - 1) / y_size,
        1
    );
    MTL::Size threads_per_threadgroup = MTL::Size(x_size, y_size, 1);
    compute_encoder.dispatch_threadgroups(num_threadgroups, threads_per_threadgroup);
#else
    throw std::runtime_error("QuantizedMatmul has no GPU implementation.");
#endif
}

void QuantizedEmbedding::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("quantized_embedding: Metal backend required");
}

void QuantizedEmbedding::eval_gpu(const std::vector<mx::array>& inputs,
                                  std::vector<mx::array>& outputs) {
#ifdef _METAL_
    const auto& indices = inputs[0];
    const auto& scales = inputs[1];
    const auto& biases = inputs[2];
    const auto& weight = inputs[3];
    auto& out = outputs[0];
    for (const auto& input : inputs) {
        if (!input.flags().row_contiguous) {
            throw std::invalid_argument("quantized_embedding: all inputs must be contiguous");
        }
    }
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (indices.size() == 0) return;
    auto& device = mx::metal::device(stream().device);
    const bool unsigned_indices = indices.dtype() == mx::uint32;
    const char* dtype = out.dtype() == mx::float16 ? "f16" : "bf16";
    const std::string kernel_name = std::string("quantized_embedding_w4a16_g128_") + dtype +
        (unsigned_indices ? "_u32" : "_i32");
    auto kernel = device.get_kernel(kernel_name, device.get_library("tiny_llm_ext"));
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(indices, 0);
    encoder.set_input_array(scales, 1);
    encoder.set_input_array(biases, 2);
    encoder.set_input_array(weight, 3);
    encoder.set_output_array(out, 4);
    const int tokens = indices.size();
    const int dim = out.shape().back();
    encoder.set_bytes(tokens, 5);
    encoder.set_bytes(dim, 6);
    encoder.set_bytes(weight.shape(0), 7);
    const int threads = std::min<int>(kernel->maxTotalThreadsPerThreadgroup(), 256);
    encoder.dispatch_threads(MTL::Size(out.size(), 1, 1), MTL::Size(threads, 1, 1));
#else
    throw std::runtime_error("quantized_embedding: Metal backend required");
#endif
}

bool QuantizedMatmul::is_equivalent(const mx::Primitive &other) const {
    const auto &primitive = static_cast<const QuantizedMatmul &>(other);
    return group_size_ == primitive.group_size_ &&
           bits_ == primitive.bits_ &&
           transpose_b_ == primitive.transpose_b_ &&
           use_simd_ == primitive.use_simd_;
}

}  // namespace tiny_llm_ext
