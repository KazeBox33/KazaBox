#include "course.cuh"

namespace course {

// One block per row. Cache small rows in registers; large rows get a second read.
template <bool Cached> __global__ void rms_rows(const bf *x, const bf *w, bf *y, int d, float eps,
                                               int streams) {
    __shared__ float sums[4];
    int t = threadIdx.x;
    int64_t base = int64_t(blockIdx.x) * d;
    w += (blockIdx.x % streams) * d;
    float saved[Cached ? 8 : 1], sq = 0;
    for (int j = t; j < d; j += 128) {
        float v = float(x[base + j]);
        if constexpr (Cached)
            saved[j / 128] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if (!(t % 32))
        sums[t / 32] = sq;
    __syncthreads();
    if (t < 32) {
        float all = warp_sum(t < 4 ? sums[t] : 0.f);
        if (!t)
            sums[0] = rsqrtf(all / d + eps);
    }
    __syncthreads();
    for (int j = t; j < d; j += 128) {
        float v;
        if constexpr (Cached)
            v = saved[j / 128];
        else
            v = float(x[base + j]);
        y[base + j] = bf(v * sums[0] * float(w[j]));
    }
}

Tensor rms(const Tensor &x, const Tensor &w, double eps) {
    check(x, x, at::kBFloat16);
    check(w, x, at::kBFloat16);
    TORCH_CHECK(x.dim() >= 1 && (w.dim() == 1 || (w.dim() == 2 && x.dim() >= 2 &&
                x.size(-2) == w.size(0))) && x.size(-1) == w.size(-1) && eps > 0);
    c10::cuda::CUDAGuard guard(x.device());
    Tensor y = at::empty_like(x);
    int d = w.size(-1), rows = x.numel() / d, streams = w.numel() / d;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (d <= 1024)
        rms_rows<true><<<rows, 128, 0, stream>>>(read(x), read(w), write(y), d, eps, streams);
    else
        rms_rows<false><<<rows, 128, 0, stream>>>(read(x), read(w), write(y), d, eps, streams);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// One angle is shared by up to four heads at the same token position.
__global__ void rotate(const bf *x, const int64_t *pos, const float *inv, bf *y, int heads, int dim,
                       int64_t jobs, bool interleaved) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= jobs)
        return;
    int half = dim / 2, pair = i % half, blocks = (heads + 3) / 4;
    int group = (i / half) % blocks, token = i / (half * blocks);
    float sn, cs;
    sincosf(float(pos[token]) * inv[pair], &sn, &cs);
    int l = interleaved ? 2 * pair : pair, r = interleaved ? l + 1 : l + half;
    for (int h = group * 4; h < min(group * 4 + 4, heads); ++h) {
        int64_t base = (int64_t(token) * heads + h) * dim;
        float a = float(x[base + l]), b = float(x[base + r]);
        y[base + l] = bf(a * cs - b * sn);
        y[base + r] = bf(b * cs + a * sn);
    }
}

Tensor rope(const Tensor &x, const Tensor &pos, const Tensor &inv, bool interleaved) {
    check(x, x, at::kBFloat16);
    check(pos, x, at::kLong);
    check(inv, x, at::kFloat);
    TORCH_CHECK(x.dim() == 3 && pos.dim() == 1 && inv.dim() == 1 && pos.numel() == x.size(0) &&
                2 * inv.numel() == x.size(2));
    c10::cuda::CUDAGuard guard(x.device());
    Tensor y = at::empty_like(x);
    int64_t n = pos.numel() * div_up(x.size(1), 4) * inv.numel();
    rotate<<<div_up(n, 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(x), pos.const_data_ptr<int64_t>(), inv.const_data_ptr<float>(), write(y), x.size(1),
        x.size(2), n, interleaved);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

__global__ void gate_up(const bf *gate, const bf *up, bf *y, int n, int d, int64_t gs, int64_t us) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        int r = i / d, c = i % d;
        float g = float(gate[r * gs + c]);
        y[i] = bf(float(bf(g / (1.f + expf(-g)))) * float(up[r * us + c]));
    }
}

// One warp per head, four heads per block. Qwen4 rotates only the first 64 channels.
// Round the normalized value once, as in separate BF16 RMSNorm then RoPE.
template <int D, int Pairs>
__global__ void qk4(const bf *x, const bf *w, const int64_t *pos, const float *inv, bf *y,
                    int heads, int64_t row_stride, int64_t head_stride, float eps) {
    __shared__ float sn[64], cs[64];
    int t = threadIdx.x, lane = t % 32, r = blockIdx.y, h = blockIdx.x * 4 + t / 32;
    if (t < Pairs)
        sincosf(float(pos[r]) * inv[t], &sn[t], &cs[t]);
    __syncthreads();
    if (h >= heads)
        return;
    int64_t base = r * row_stride + h * head_stride;
    float a[D / 32], sq = 0;
    for (int j = 0; j < D / 32; ++j) {
        a[j] = float(x[base + lane + j * 32]);
        sq = fmaf(a[j], a[j], sq);
    }
    float norm = rsqrtf(warp_sum(sq) / D + eps);
    for (int j = 0; j < D / 32; ++j)
        a[j] = float(bf(a[j] * norm * float(w[lane + j * 32])));
    int64_t out = (int64_t(r) * heads + h) * D;
    for (int j = 0; j < Pairs / 32; ++j) {
        int d = lane + j * 32;
        y[out + d] = bf(a[j] * cs[d] - a[j + Pairs / 32] * sn[d]);
        y[out + d + Pairs] = bf(a[j + Pairs / 32] * cs[d] + a[j] * sn[d]);
    }
    for (int j = 2 * Pairs / 32; j < D / 32; ++j)
        y[out + lane + j * 32] = bf(a[j]);
}

Tensor qk_norm_rope(const Tensor &x, const Tensor &w, const Tensor &pos, const Tensor &inv,
                    double eps) {
    check(x, x, at::kBFloat16, false);
    check(w, x, at::kBFloat16);
    check(pos, x, at::kLong);
    check(inv, x, at::kFloat);
    TORCH_CHECK(x.dim() == 3 && x.size(0) <= 65535 && x.stride(2) == 1 &&
                w.numel() == x.size(2) && pos.dim() == 1 && pos.size(0) == x.size(0) &&
                ((x.size(2) == 128 && inv.numel() == 64) ||
                 ((x.size(2) == 128 || x.size(2) == 256) && inv.numel() == 32)) && eps > 0);
    c10::cuda::CUDAGuard guard(x.device());
    Tensor y = at::empty(x.sizes(), x.options());
    auto kernel = x.size(2) == 256 ? qk4<256, 32> :
                  inv.numel() == 32 ? qk4<128, 32> : qk4<128, 64>;
    kernel<<<dim3(div_up(x.size(1), 4), x.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(x), read(w), pos.const_data_ptr<int64_t>(), inv.const_data_ptr<float>(), write(y),
        x.size(1), x.stride(0), x.stride(1), eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor swiglu(const Tensor &g, const Tensor &u) {
    check(g, g, at::kBFloat16, false);
    check(u, g, at::kBFloat16, false);
    TORCH_CHECK(g.dim() == 2 && g.sizes() == u.sizes() && g.stride(1) == 1 && u.stride(1) == 1);
    c10::cuda::CUDAGuard guard(g.device());
    Tensor y = at::empty(g.sizes(), g.options());
    gate_up<<<div_up(y.numel(), 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(g), read(u), write(y), y.numel(), g.size(1), g.stride(0), u.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("rms(Tensor x, Tensor weight, float eps) -> Tensor");
    m.def("rope(Tensor x, Tensor positions, Tensor inv_freq, bool interleaved=False) -> Tensor");
    m.def("swiglu(Tensor gate, Tensor up) -> Tensor");
    m.def("qk_norm_rope(Tensor x, Tensor weight, Tensor positions, Tensor inv_freq, float eps) -> "
          "Tensor");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) {
    m.impl("rms", &course::rms);
    m.impl("rope", &course::rope);
    m.impl("swiglu", &course::swiglu);
    m.impl("qk_norm_rope", &course::qk_norm_rope);
}
