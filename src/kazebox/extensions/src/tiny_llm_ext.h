#pragma once

#include <mlx/array.h>
#include <mlx/stream.h>
#include <vector>
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace tiny_llm_ext {

void load_library(const char *path);

mx::array rms_norm(const mx::array& x, const mx::array& weight, float eps, mx::StreamOrDevice s = {});

class Week2RMSNorm : public mx::Primitive {
public:
    Week2RMSNorm(mx::Stream stream, float eps) : mx::Primitive(stream), eps_(eps) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    const char* name() const override { return "Week2RMSNorm"; }

private:
    float eps_;
};

mx::array rope(const mx::array& x, const mx::array& offsets, int dims, float base,
               bool traditional, mx::StreamOrDevice s = {});

class Week2RoPE : public mx::Primitive {
public:
    Week2RoPE(mx::Stream stream, int dims, float base, bool traditional)
        : mx::Primitive(stream), dims_(dims), base_(base), traditional_(traditional) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    const char* name() const override { return "Week2RoPE"; }

private:
    int dims_;
    float base_;
    bool traditional_;
};

mx::array swiglu(const mx::array& gate, const mx::array& up, mx::StreamOrDevice s = {});

class Week2SwiGLU : public mx::Primitive {
public:
    explicit Week2SwiGLU(mx::Stream stream) : mx::Primitive(stream) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    const char* name() const override { return "Week2SwiGLU"; }
};

// The private primitive flattens only batch and head dimensions.
mx::array _dense_attention_prefill_mma(const mx::array &q, const mx::array &k, const mx::array &v,
                                       const mx::array &mask, float scale, bool is_causal, bool has_mask, int num_heads,
                                       int num_kv_heads, mx::StreamOrDevice s = {});

class Week2DensePrefillMMA : public mx::Primitive {
public:
    Week2DensePrefillMMA(mx::Stream stream, float scale, bool is_causal, bool has_mask, int num_heads, int num_kv_heads)
        : mx::Primitive(stream),
          scale_(scale),
          is_causal_(is_causal),
          has_mask_(has_mask),
          num_heads_(num_heads),
          num_kv_heads_(num_kv_heads) {}
    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("Week2DensePrefillMMA has no vmap implementation.");
    }
    const char *name() const override { return "Week2DensePrefillMMA"; }

private:
    float scale_;
    bool is_causal_;
    bool has_mask_;
    int num_heads_;
    int num_kv_heads_;
};

mx::array paged_cache_update(const mx::array& pages, const mx::array& values, int page_id,
                             int start, mx::StreamOrDevice s = {});

class PagedCacheUpdate : public mx::Primitive {
public:
    PagedCacheUpdate(mx::Stream stream, int page_id, int start)
        : mx::Primitive(stream), page_id_(page_id), start_(start) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    const char* name() const override { return "PagedCacheUpdate"; }

private:
    int page_id_;
    int start_;
};

mx::array paged_attention(const mx::array& q, const mx::array& key_pages,
                          const mx::array& value_pages, const mx::array& block_table,
                          const mx::array& context_lens, float scale, bool is_causal,
                          int num_kv_heads, int num_heads, mx::StreamOrDevice s = {});

class PagedAttention : public mx::Primitive {
public:
    PagedAttention(mx::Stream stream, float scale, bool is_causal, int num_kv_heads, int num_heads)
        : mx::Primitive(stream), scale_(scale), is_causal_(is_causal),
          num_kv_heads_(num_kv_heads), num_heads_(num_heads) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(
        const std::vector<mx::array>&, const std::vector<int>&) override {
        throw std::runtime_error("PagedAttention has no vmap implementation.");
    }
    const char* name() const override { return "PagedAttention"; }

private:
    float scale_;
    bool is_causal_;
    int num_kv_heads_;
    int num_heads_;
};

mx::array quantized_matmul(
    const mx::array &scales,
    const mx::array &biases,
    int group_size,
    int bits,
    const mx::array &a,
    const mx::array &b,
    bool transpose_b=false,
    mx::StreamOrDevice s={},
    bool use_simd=true
);

class QuantizedMatmul : public mx::Primitive{ //这是一个MLX自定义的底层算子
public: 
    explicit QuantizedMatmul(mx::Stream stream, int group_size , int bits, bool transpose_b, bool use_simd):mx::Primitive(stream),group_size_(group_size),
    bits_(bits),transpose_b_(transpose_b),use_simd_(use_simd){}

    void eval_cpu(const std::vector<mx::array> & inputs,
        std::vector<mx::array>& outputs) override;
    void eval_gpu(const std::vector<mx::array> & inputs,
        std::vector<mx::array>& outputs) override;

    const char* name() const override{return "QuantizedMatmul";}

    bool is_equivalent(const mx::Primitive &other) const override;

private:
    int group_size_;
    int bits_;
    bool transpose_b_;
    bool use_simd_;
};

mx::array quantized_embedding(const mx::array& indices, const mx::array& scales,
                              const mx::array& biases, const mx::array& weight,
                              int group_size, int bits, mx::StreamOrDevice s = {});

class QuantizedEmbedding : public mx::Primitive {
public:
    explicit QuantizedEmbedding(mx::Stream stream) : mx::Primitive(stream) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(
        const std::vector<mx::array>&, const std::vector<int>&) override {
        throw std::runtime_error("QuantizedEmbedding has no vmap implementation.");
    }
    const char* name() const override { return "QuantizedEmbedding"; }
};

}  // namespace tiny_llm_ext
