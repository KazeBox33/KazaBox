#include "course.cuh"

namespace course {

// Each head has two groups of 64 four-bit features, then two scales and biases.
__global__ void restore_phrases(const unsigned *rows, bf *out) {
    int head = blockIdx.x, d = threadIdx.x;
    const unsigned *row = rows + head * 18;
    const bf *params = reinterpret_cast<const bf *>(row + 16);
    float q = (row[d / 8] >> (4 * (d % 8))) & 15;
    out[head * 128 + d] = bf(fmaf(q, float(params[d / 64]), float(params[2 + d / 64])));
}

Tensor phrases(const Tensor &rows) {
    check(rows, rows, at::kInt);
    TORCH_CHECK(rows.dim() == 3 && rows.size(1) == 16 && rows.size(2) == 18 &&
                rows.size(0) <= INT_MAX / 2048);
    c10::cuda::CUDAGuard guard(rows.device());
    Tensor y = at::empty({rows.size(0), 2048}, rows.options().dtype(at::kBFloat16));
    restore_phrases<<<rows.size(0) * 16, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned *>(rows.const_data_ptr<int>()), write(y));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// One thread owns a channel across time. Dilation 1 is DeltaNet, 3 is PLE.
template <int D>
__global__ void conv4(const bf *x, const bf *w, bf *cache, const int64_t *slots, bf *y,
                      int steps, int stride, int count) {
    int b = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t slot = slots[b];
    CUDA_KERNEL_ASSERT(slot >= 0 && slot < count);
    bf *history = cache + slot * 3 * D * 8192 + d;
    bf saved[3 * D];
    for (int j = 0; j < 3 * D; ++j)
        saved[j] = history[j * 8192];
    float coeff[4];
    for (int j = 0; j < 4; ++j)
        coeff[j] = float(w[d * 4 + j]);
    for (int t = b * steps; t < (b + 1) * steps; ++t) {
        bf current = x[t * stride + d];
        float sum = 0;
        for (int j = 0; j < 3; ++j)
            sum = fmaf(float(saved[j * D]), coeff[j], sum);
        float a = float(bf(fmaf(float(current), coeff[3], sum)));
        y[t * 8192 + d] = bf(a / (1.f + expf(-a)));
        for (int j = 0; j + 1 < 3 * D; ++j)
            saved[j] = saved[j + 1];
        saved[3 * D - 1] = current;
    }
    for (int j = 0; j < 3 * D; ++j)
        history[j * 8192] = saved[j];
}

Tensor causal_conv(const Tensor &x, const Tensor &w, Tensor cache, const Tensor &slots) {
    check(x, x, at::kBFloat16, false);
    check(w, x, at::kBFloat16);
    check(cache, x, at::kBFloat16);
    check(slots, x, at::kLong);
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.size(1) == 8192 &&
                x.stride(0) * x.size(0) <= INT_MAX && w.numel() == 8192 * 4 &&
                slots.dim() == 1 && slots.numel() <= 65535 && x.size(0) % slots.numel() == 0 &&
                cache.dim() == 3 && cache.size(2) == 8192 && (cache.size(1) == 3 || cache.size(1) == 9));
    c10::cuda::CUDAGuard guard(x.device());
    Tensor y = at::empty(x.sizes(), x.options());
    auto kernel = cache.size(1) == 3 ? conv4<1> : conv4<3>;
    kernel<<<dim3(64, slots.numel()), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(x), read(w), write(cache), slots.const_data_ptr<int64_t>(), write(y),
        x.size(0) / slots.numel(), x.stride(0), cache.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// The first 32 128-wide heads are Q and K. The other 32 are V.
__global__ void unit_heads(const bf *x, bf *qk, const bf *ab, int stride,
                           const bf *a_log, const bf *bias, float2 *gates) {
    int row = blockIdx.x, h = threadIdx.x / 32, lane = threadIdx.x % 32;
    float a[4], sq = 0;
    int i = row * 8192 + h * 128 + lane;
    for (int j = 0; j < 4; ++j) {
        a[j] = float(x[i + j * 32]);
        sq = fmaf(a[j], a[j], sq);
    }
    float scale = rsqrtf(warp_sum(sq) + 1.e-6f);
    if (h < 16)
        scale *= 0.08838834765f; // 1/sqrt(128)
    for (int j = 0; j < 4; ++j)
        qk[row * 4096 + h * 128 + lane + j * 32] = bf(a[j] * scale);
    if (h == 0) {
        float z = float(ab[row * stride + lane]) + float(bias[lane]);
        float softplus = fmaxf(z, 0.f) + log1pf(expf(-fabsf(z)));
        float decay = expf(-expf(float(a_log[lane])) * softplus);
        float beta = 1.f / (1.f + expf(-float(ab[row * stride + 32 + lane])));
        gates[row * 32 + lane] = make_float2(decay, beta);
    }
}

// A warp owns one 128-wide state row. Keep four FP32 columns per lane and
// advance through the whole chunk before writing the state back to its slot.
__global__ void delta_scan(const bf *qk, const bf *x, const float2 *gates, float *state,
                           const int64_t *slots, bf *out, int steps, int count) {
    int h = blockIdx.y, b = blockIdx.z, d = blockIdx.x * 4 + threadIdx.y;
    int col = threadIdx.x * 4;
    int64_t slot = slots[b];
    CUDA_KERNEL_ASSERT(slot >= 0 && slot < count);
    float *base = state + ((slot * 32 + h) * 128 + d) * 128 + col;
    float row[4];
    for (int j = 0; j < 4; ++j)
        row[j] = base[j];
    for (int t = b * steps; t < (b + 1) * steps; ++t) {
        float2 gate = gates[t * 32 + h];
        const bf *query = qk + t * 4096 + (h / 2) * 128 + col;
        float key[4], estimate = 0;
        for (int j = 0; j < 4; ++j) {
            key[j] = float(query[2048 + j]);
            row[j] *= gate.x;
            estimate = fmaf(row[j], key[j], estimate);
        }
        float v = float(x[t * 8192 + 4096 + h * 128 + d]);
        float error = (v - warp_sum(estimate)) * gate.y;
        float value = 0;
        for (int j = 0; j < 4; ++j) {
            row[j] = fmaf(key[j], error, row[j]);
            value = fmaf(row[j], float(query[j]), value);
        }
        value = warp_sum(value);
        if (!col)
            out[t * 4096 + h * 128 + d] = bf(value);
    }
    for (int j = 0; j < 4; ++j)
        base[j] = row[j];
}

Tensor delta(const Tensor &x, const Tensor &ab, const Tensor &a_log, const Tensor &bias,
             Tensor state, const Tensor &slots) {
    for (const auto *t : {&x, &a_log, &bias})
        check(*t, x, at::kBFloat16);
    check(ab, x, at::kBFloat16, false);
    check(state, x, at::kFloat);
    check(slots, x, at::kLong);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 8192 && ab.dim() == 2 && ab.size(0) == x.size(0) &&
                ab.size(1) == 64 && ab.stride(1) == 1 && ab.stride(0) * ab.size(0) <= INT_MAX &&
                a_log.numel() == 32 && bias.numel() == 32 && slots.dim() == 1 &&
                state.dim() == 4 && state.size(1) == 32 && state.size(2) == 128 &&
                state.size(3) == 128 && x.size(0) % slots.numel() == 0 && slots.numel() <= 65535);
    c10::cuda::CUDAGuard guard(x.device());
    Tensor y = at::empty({x.size(0), 32, 128}, x.options());
    Tensor qk = at::empty_like(y);
    Tensor gates = at::empty({x.size(0), 32, 2}, x.options().dtype(at::kFloat));
    auto stream = at::cuda::getCurrentCUDAStream();
    unit_heads<<<x.size(0), 1024, 0, stream>>>(read(x), write(qk), read(ab), ab.stride(0),
        read(a_log), read(bias), reinterpret_cast<float2 *>(gates.data_ptr<float>()));
    delta_scan<<<dim3(32, 32, slots.numel()), dim3(32, 4), 0, stream>>>(
        read(qk), read(x), reinterpret_cast<const float2 *>(gates.data_ptr<float>()),
        state.data_ptr<float>(), slots.const_data_ptr<int64_t>(), write(y),
        x.size(0) / slots.numel(), state.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("phrases(Tensor rows) -> Tensor");
    m.def("causal_conv(Tensor x, Tensor w, Tensor(a!) cache, Tensor slots) -> Tensor");
    m.def("delta(Tensor x, Tensor ab, Tensor a_log, Tensor bias, Tensor(a!) state, Tensor slots) -> Tensor");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) {
    m.impl("phrases", &course::phrases);
    m.impl("causal_conv", &course::causal_conv);
    m.impl("delta", &course::delta);
}
