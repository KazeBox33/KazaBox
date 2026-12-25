#include "course.cuh"

namespace course {

// Fused pointwise passes preserve the BF16 rounding of each residual branch.
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void mix4(const bf *x, const bf *gates, bf *out) {
    int row = blockIdx.y, d = blockIdx.x * 128 + threadIdx.x;
    float acc = 0;
    for (int s = 0; s < 4; ++s) {
        int i = row * 8192 + s * 2048 + d;
        acc += float(bf(float(x[i]) * float(bf(sigmoid(float(gates[i]))))));
    }
    out[row * 2048 + d] = bf(acc * 0.25f);
}

__global__ void inject4(const bf *x, const bf *update, const bf *gates, int stride, bf *out) {
    int row = blockIdx.y, j = blockIdx.x * 128 + threadIdx.x;
    float w = 2.f * float(bf(sigmoid(0.25f * float(gates[row * stride + j / 2048]))));
    float u = float(update[row * 2048 + j % 2048]);
    int i = row * 8192 + j;
    out[i] = bf(float(x[i]) + float(bf(u * w)));
}

__global__ void merge8(const bf *routed, const bf *scores, const bf *shared,
                       const bf *scale, int stride, bf *out) {
    int row = blockIdx.y, d = blockIdx.x * 128 + threadIdx.x;
    float active = 0;
    for (int e = 0; e < 8; ++e) {
        int route = row * 8 + e;
        active += float(bf(float(routed[route * 2048 + d]) * float(scores[route])));
    }
    int i = row * 2048 + d;
    float weight = float(bf(sigmoid(float(scale[row * stride]))));
    out[i] = bf(float(bf(active)) + float(bf(weight * float(shared[i]))));
}

Tensor mix(const Tensor &x, const Tensor &gates) {
    check(x, x, at::kBFloat16);
    check(gates, x, at::kBFloat16);
    TORCH_CHECK(x.dim() == 3 && x.size(1) == 4 && x.size(2) == 2048 && x.size(0) <= 65535 &&
                gates.numel() == x.numel());
    c10::cuda::CUDAGuard guard(x.device());
    Tensor out = at::empty({x.size(0), 2048}, x.options());
    mix4<<<dim3(16, x.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(x), read(gates), write(out));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor inject(const Tensor &x, const Tensor &update, const Tensor &gates) {
    check(x, x, at::kBFloat16);
    check(update, x, at::kBFloat16);
    check(gates, x, at::kBFloat16, false);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 8192 && x.size(0) <= 65535 &&
                update.numel() == x.size(0) * 2048 && gates.dim() == 2 && gates.size(1) == 4 &&
                gates.size(0) == x.size(0) && gates.stride(1) == 1 &&
                gates.stride(0) * gates.size(0) <= INT_MAX);
    c10::cuda::CUDAGuard guard(x.device());
    Tensor out = at::empty_like(x);
    inject4<<<dim3(64, x.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(x), read(update), read(gates), gates.stride(0), write(out));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor combine(const Tensor &routed, const Tensor &scores, const Tensor &shared, const Tensor &scale) {
    check(routed, routed, at::kBFloat16);
    check(scores, routed, at::kBFloat16);
    check(shared, routed, at::kBFloat16);
    check(scale, routed, at::kBFloat16, false);
    TORCH_CHECK(shared.dim() == 2 && shared.size(1) == 2048 && shared.size(0) <= 65535 &&
                routed.numel() == shared.numel() * 8 && scores.numel() == shared.size(0) * 8 &&
                scale.dim() == 2 && scale.size(0) == shared.size(0) && scale.size(1) == 1 &&
                scale.size(0) * scale.stride(0) <= INT_MAX);
    c10::cuda::CUDAGuard guard(routed.device());
    Tensor out = at::empty_like(shared);
    merge8<<<dim3(16, shared.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(routed), read(scores), read(shared), read(scale), scale.stride(0), write(out));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("mix(Tensor x, Tensor gates) -> Tensor");
    m.def("inject(Tensor x, Tensor update, Tensor gates) -> Tensor");
    m.def("combine(Tensor routed, Tensor scores, Tensor shared, Tensor scale) -> Tensor");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) {
    m.impl("mix", &course::mix);
    m.impl("inject", &course::inject);
    m.impl("combine", &course::combine);
}
