#pragma once
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cuda_bf16.h>
#include <climits>
#include <cmath>

namespace course {
using at::Tensor;
using bf = __nv_bfloat16;
inline const bf *read(const Tensor &t) {
    return reinterpret_cast<const bf *>(t.const_data_ptr<at::BFloat16>());
}
inline bf *write(Tensor &t) { return reinterpret_cast<bf *>(t.mutable_data_ptr<at::BFloat16>()); }
inline void check(const Tensor &t, const Tensor &like, at::ScalarType dtype,
                  bool contiguous = true) {
    TORCH_CHECK(t.is_cuda() && t.device() == like.device() && t.scalar_type() == dtype,
                "course CUDA: wrong device or dtype");
    TORCH_CHECK(!contiguous || t.is_contiguous(), "course CUDA: expected contiguous input");
    TORCH_CHECK(t.numel() > 0 && t.numel() <= INT_MAX, "course CUDA: unsupported tensor size");
}
// One 64x64 expert tile holds 64 quantization groups, eight words per group.
inline void check_expert_tiles(const Tensor &w, const Tensor &s, const Tensor &b) {
    check(w, w, at::kInt);
    check(s, w, at::kBFloat16);
    check(b, w, at::kBFloat16);
    TORCH_CHECK(w.dim() == 5 && w.size(0) == 256 && w.size(3) == 64 && w.size(4) == 8 &&
                s.sizes() == w.sizes().slice(0, 4) && s.sizes() == b.sizes());
}
inline int div_up(int64_t n, int d) { return (n + d - 1) / d; }
// 0x4300 is BF16 128, whose mantissa steps are exactly one. Decode two
// nibbles together, then interleave (0,4), (1,5), ... into contiguous BF16.
__device__ inline uint4 unpack8(unsigned word, bf scale, bf bias) {
    unsigned pair[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned bits = 0x43004300u | ((word >> (4 * j)) & 0x000f000fu);
        auto q = __hsub2(*reinterpret_cast<__nv_bfloat162 *>(&bits), __float2bfloat162_rn(128.f));
        auto y = __hfma2(q, __bfloat162bfloat162(scale), __bfloat162bfloat162(bias));
        pair[j] = *reinterpret_cast<unsigned *>(&y);
    }
    return make_uint4(__byte_perm(pair[0], pair[1], 0x5410), __byte_perm(pair[2], pair[3], 0x5410),
                      __byte_perm(pair[0], pair[1], 0x7632), __byte_perm(pair[2], pair[3], 0x7632));
}

__device__ inline float warp_sum(float x) {
    for (int d = 16; d; d /= 2)
        x += __shfl_down_sync(0xffffffff, x, d);
    return __shfl_sync(0xffffffff, x, 0);
}
} // namespace course
