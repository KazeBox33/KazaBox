#include "course.cuh"

namespace course {
// Physical layout [page, offset, kv_head, channel]. The scheduler owns the
// logical-to-physical mapping and supplies one distinct destination per token.
__global__ void scatter_kv(bf *kp, bf *vp, const int64_t *slots, const bf *k, const bf *v,
                           int width, int capacity, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int64_t slot = slots[i / width];
    CUDA_KERNEL_ASSERT(slot >= 0 && slot < capacity);
    int64_t dest = slot * width + i % width;
    kp[dest] = k[i];
    vp[dest] = v[i];
}
void write_kv(Tensor kp, Tensor vp, const Tensor &slots, const Tensor &k, const Tensor &v) {
    check(kp, kp, at::kBFloat16);
    check(vp, kp, at::kBFloat16);
    check(slots, kp, at::kLong);
    check(k, kp, at::kBFloat16);
    check(v, kp, at::kBFloat16);
    TORCH_CHECK(kp.dim() == 4 && kp.sizes() == vp.sizes() && k.dim() == 3 &&
                k.sizes() == v.sizes() && slots.dim() == 1 && k.size(0) == slots.numel() &&
                k.size(1) == kp.size(2) && k.size(2) == kp.size(3));
    c10::cuda::CUDAGuard guard(k.device());
    scatter_kv<<<div_up(k.numel(), 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        write(kp), write(vp), slots.const_data_ptr<int64_t>(), read(k), read(v),
        k.size(1) * k.size(2), kp.size(0) * kp.size(1), k.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("write_kv(Tensor(a!) kp, Tensor(b!) vp, Tensor slots, Tensor k, Tensor v) -> ()");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) { m.impl("write_kv", &course::write_kv); }
