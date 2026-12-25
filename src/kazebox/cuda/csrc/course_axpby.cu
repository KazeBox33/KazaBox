#include "course.cuh"

namespace course {
// Warm-up extension: z = alpha*x + beta*y. Expanded dimensions have stride 0.
struct Strides {
    int rank;
    int64_t size[16], x[16], y[16];
};

template <typename T, bool Contiguous>
__global__ void axpby_kernel(const T *x, const T *y, T *z, int64_t n, Strides st, float alpha,
                             float beta) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int64_t xi = i, yi = i;
    if constexpr (!Contiguous) {
        xi = yi = 0;
        int64_t rest = i;
        for (int k = st.rank - 1; k >= 0; --k) {
            int64_t at = rest % st.size[k];
            rest /= st.size[k];
            xi += at * st.x[k];
            yi += at * st.y[k];
        }
    }
    if constexpr (std::is_same_v<T, c10::complex<float>>)
        z[i] = alpha * x[xi] + beta * y[yi];
    else
        z[i] = T(alpha * float(x[xi]) + beta * float(y[yi]));
}

template <typename T>
void axpby_launch(const Tensor &x, const Tensor &y, Tensor &z, Strides st, float a, float b) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = div_up(z.numel(), 256);
    if (x.is_contiguous() && y.is_contiguous())
        axpby_kernel<T, true><<<blocks, 256, 0, stream>>>(
            x.const_data_ptr<T>(), y.const_data_ptr<T>(), z.data_ptr<T>(), z.numel(), st, a, b);
    else
        axpby_kernel<T, false><<<blocks, 256, 0, stream>>>(
            x.const_data_ptr<T>(), y.const_data_ptr<T>(), z.data_ptr<T>(), z.numel(), st, a, b);
}

Tensor axpby(const Tensor &x, const Tensor &y, double alpha, double beta) {
    check(y, x, x.scalar_type(), false);
    c10::cuda::CUDAGuard guard(x.device());
    auto views = at::broadcast_tensors({x, y});
    auto &a = views[0];
    auto &b = views[1];
    TORCH_CHECK(a.dim() <= 16 && a.numel() <= INT_MAX);
    Tensor z = at::empty(a.sizes(), x.options());
    if (!z.numel())
        return z;
    Strides st{};
    st.rank = a.dim();
    for (int k = 0; k < st.rank; ++k) {
        st.size[k] = a.size(k);
        st.x[k] = a.stride(k);
        st.y[k] = b.stride(k);
    }
    switch (x.scalar_type()) {
    case at::kFloat:
        axpby_launch<float>(a, b, z, st, alpha, beta);
        break;
    case at::kBFloat16:
        axpby_launch<at::BFloat16>(a, b, z, st, alpha, beta);
        break;
    case at::kHalf:
        axpby_launch<at::Half>(a, b, z, st, alpha, beta);
        break;
    case at::kComplexFloat:
        axpby_launch<c10::complex<float>>(a, b, z, st, alpha, beta);
        break;
    default:
        TORCH_CHECK(false, "unsupported axpby dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return z;
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("axpby(Tensor x, Tensor y, float alpha, float beta) -> Tensor");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) { m.impl("axpby", &course::axpby); }
