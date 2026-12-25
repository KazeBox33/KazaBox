#include "course.cuh"
#include <mma.h>

namespace course {
namespace wm = nvcuda::wmma;

// W is row-major [out, in/8]. The lowest nibble is the lowest input channel.
struct W4 {
    const unsigned *w;
    const bf *scales, *biases;
    int in, out, group;
    __device__ float at(int64_t row, int k) const {
        unsigned word = w[row * (in / 8) + k / 8];
        int64_t g = row * (in / group) + k / group;
        return fmaf(float((word >> (4 * (k % 8))) & 15), float(scales[g]), float(biases[g]));
    }
};

__global__ void simple(const bf *x, W4 w, bf *y, int rows) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= w.out)
        return;
    float sum = 0;
    for (int k = 0; k < w.in; ++k)
        sum = fmaf(float(x[row * w.in + k]), w.at(col, k), sum);
    y[row * w.out + col] = bf(sum);
}

__global__ void embedding(W4 w, const int64_t *ids, bf *y, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int64_t row = ids[i / w.in];
    CUDA_KERNEL_ASSERT(row >= 0 && row < w.out);
    y[i] = bf(w.at(row, i % w.in));
}

// Day 3 comparison: read one packed word per lane; amortize activations
// across two or eight output channels before the warp reduction.
template <int Cols> __global__ void warp_words(const bf *x, W4 w, bf *y) {
    int lane = threadIdx.x % 32, row = blockIdx.y,
        first = (blockIdx.x * 8 + threadIdx.x / 32) * Cols;
    float acc[Cols] = {};
    for (int k = lane * 8; k < w.in; k += 256) {
        float a[8], asum = 0;
        for (int j = 0; j < 8; ++j) {
            a[j] = float(x[int64_t(row) * w.in + k + j]);
            asum += a[j];
        }
        for (int c = 0; c < Cols && first + c < w.out; ++c) {
            int64_t r = first + c, g = r * (w.in / w.group) + k / w.group;
            unsigned word = w.w[r * (w.in / 8) + k / 8];
            float scale = float(w.scales[g]), bias = float(w.biases[g]), dot = 0;
            for (int j = 0; j < 8; ++j) {
                float q = float((word >> (4 * j)) & 15);
                if constexpr (Cols == 8)
                    dot = fmaf(a[j], q, dot);
                else
                    acc[c] = fmaf(a[j], fmaf(q, scale, bias), acc[c]);
            }
            if constexpr (Cols == 8)
                acc[c] += scale * dot + bias * asum;
        }
    }
    for (int c = 0; c < Cols; ++c) {
        float v = warp_sum(acc[c]);
        if (!lane && first + c < w.out)
            y[int64_t(row) * w.out + first + c] = bf(v);
    }
}

// Two warps per block, four output rows per warp. Each lane owns 16 inputs
// from the same quantization group. Reuse x and its sum for four dot products.
template <bool Experts>
__global__ void matvec4(const bf *x, W4 w, bf *y, const int64_t *ids, int experts, int repeat) {
    int lane = threadIdx.x % 32, first = blockIdx.x * 8 + threadIdx.x / 32 * 4;
    int row = blockIdx.y;
    int64_t base = 0;
    if constexpr (Experts) {
        int64_t e = ids[row];
        CUDA_KERNEL_ASSERT(e >= 0 && e < experts);
        base = e * w.out;
    }
    float sum[4] = {};
    for (int k = lane * 16; k < w.in; k += 512) {
        float a[16], asum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = float(x[(row / repeat) * w.in + k + j]);
            asum += v;
            a[j] = v / float(1u << (4 * (j % 4)));
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (first + c >= w.out)
                continue;
            int64_t r = base + first + c, wi = r * (w.in / 8) + k / 8,
                    g = r * (w.in / w.group) + k / w.group;
            float aq = 0;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                unsigned word = w.w[wi + p];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    unsigned halfword = word >> (16 * (j / 4));
                    aq = fmaf(a[p * 8 + j], float(halfword & (15u << (4 * (j % 4)))), aq);
                }
            }
            sum[c] += fmaf(float(w.scales[g]), aq, float(w.biases[g]) * asum);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = warp_sum(sum[c]);
        if (!lane && first + c < w.out)
            y[row * w.out + first + c] = bf(v);
    }
}

// The tile is contiguous across output rows. A group of Lanes threads
// computes one channel; four neighboring lanes cover one quantization group.
template <int Lanes>
__global__ void expert_rows(const bf *x, W4 w, bf *y, const int64_t *ids, int experts, int repeat) {
    int route = blockIdx.y, lane = threadIdx.x % Lanes;
    int col = blockIdx.x * (128 / Lanes) + threadIdx.x / Lanes;
    int64_t expert = ids[route];
    CUDA_KERNEL_ASSERT(expert >= 0 && expert < experts);
    int first = (expert * (w.out / 64) + col / 64) * w.in + col % 64;
    float partial[32 / Lanes] = {};
#pragma unroll 4
    for (int k = lane * 16; k < w.in; k += Lanes * 16) {
        int g = first + (k / 64) * 64;
        uint2 words = reinterpret_cast<const uint2 *>(w.w)[g * 4 + lane % 4];
        float scale = float(w.scales[g]), bias = float(w.biases[g]);
        __align__(16) bf a[16];
        auto src = reinterpret_cast<const uint4 *>(x + route / repeat * w.in + k);
        reinterpret_cast<uint4 *>(a)[0] = src[0];
        reinterpret_cast<uint4 *>(a)[1] = src[1];
        float dot = 0, asum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float q = float(((j < 8 ? words.x : words.y) >> (4 * (j % 8))) & 15);
            dot = fmaf(float(a[j]), q, dot);
            asum += float(a[j]);
        }
        if constexpr (Lanes == 32)
            partial[0] += fmaf(scale, dot, bias * asum);
        else
            partial[k / 128] = fmaf(scale, dot, bias * asum);
    }
    // Reproduce the 32-lane reduction tree even for 512-wide down projections.
    float sum = partial[0];
    if constexpr (Lanes == 8)
        sum = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    for (int d = Lanes / 2; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d, Lanes);
    if (!lane)
        y[route * w.out + col] = bf(sum);
}

// Decode several requests together: a warp owns one output channel. Load a
// W4 word once and reuse its eight decoded values across all active rows.
template <int Rows> __global__ void shared_word(const bf *x, W4 w, bf *y, int m) {
    int col = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (col >= w.out)
        return;
    int first = blockIdx.y * Rows;
    float sums[Rows] = {};
    for (int k = lane * 8; k < w.in; k += 256) {
        unsigned word = w.w[col * (w.in / 8) + k / 8];
        int g = col * (w.in / 64) + k / 64;
        float scale = float(w.scales[g]), bias = float(w.biases[g]);
        __align__(16) bf input[Rows][8];
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            *reinterpret_cast<uint4 *>(input[r]) =
                *reinterpret_cast<const uint4 *>(x + min(first + r, m - 1) * w.in + k);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float weight = fmaf(float((word >> (4 * j)) & 15), scale, bias);
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                sums[r] = fmaf(float(input[r][j]), weight, sums[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float s = warp_sum(sums[r]);
        if (!lane && first + r < m)
            y[(first + r) * w.out + col] = bf(s);
    }
}

// For 8192 -> 260 mixers one block per output row exposes 8x as many
// independent blocks as matvec4. Eight warps split K, then reduce once.
__global__ void wide_row(const bf *x, W4 w, bf *y) {
    __shared__ float partial[8];
    int col = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    float sum = 0;
    for (int k = tid * 8; k < w.in; k += 256 * 8) {
        int g = col * (w.in / w.group) + k / w.group;
        unsigned word = w.w[col * (w.in / 8) + k / 8];
        float aq = 0, asum = 0;
        __align__(16) bf a[8];
        *reinterpret_cast<uint4 *>(a) = *reinterpret_cast<const uint4 *>(x + row * w.in + k);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = float(a[j]);
            asum += v;
            aq = fmaf(v, float((word >> (j * 4)) & 15), aq);
        }
        sum += fmaf(float(w.scales[g]), aq, float(w.biases[g]) * asum);
    }
    sum = warp_sum(sum);
    if (tid % 32 == 0)
        partial[tid / 32] = sum;
    __syncthreads();
    if (tid < 32) {
        float result = warp_sum(tid < 8 ? partial[tid] : 0.f);
        if (!tid)
            y[row * w.out + col] = bf(result);
    }
}

// WMMA reads [out,k] as column-major [k,out]. No transposed dense weights.
// Each warp owns a 16x16 quadrant. split-K uses FP32 partials, not BF16.
template <int BM, bool Split>
__global__ void tiled(const bf *x, W4 w, bf *y, float *partial, int m, int parts) {
    __shared__ __align__(32) bf a[BM][32], wt[32][32];
    __shared__ __align__(32) float tile[BM][32];
    int tid = threadIdx.x, warp = tid / 32, mr = blockIdx.y * BM, nc = blockIdx.x * 32;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    int tiles = w.in / 32, lo = tiles * blockIdx.z / parts, hi = tiles * (blockIdx.z + 1) / parts;
    for (int t = lo; t < hi; ++t) {
        // TinyLLM's tile loader: four threads per row, one 8-element chunk each.
        int row = tid / 4, offset = tid % 4 * 8, k = t * 32 + offset;
        uint4 zero = make_uint4(0, 0, 0, 0);
        if (mr + row >= m)
            *reinterpret_cast<uint4 *>(&a[row][offset]) = zero;
        else {
            const bf *src = x + (mr + row) * w.in + k;
            if (reinterpret_cast<uintptr_t>(src) % 16 == 0)
                *reinterpret_cast<uint4 *>(&a[row][offset]) = *reinterpret_cast<const uint4 *>(src);
            else
                for (int j = 0; j < 8; ++j)
                    a[row][offset + j] = src[j];
        }
        if (row < 32) {
            int n = nc + row, g = n * (w.in / w.group) + k / w.group;
            *reinterpret_cast<uint4 *>(&wt[row][offset]) = n < w.out
                ? unpack8(w.w[n * (w.in / 8) + k / 8], w.scales[g], w.biases[g]) : zero;
        }
        __syncthreads();
        for (int k = 0; k < 32; k += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, bf, wm::row_major> af;
            wm::fragment<wm::matrix_b, 16, 16, 16, bf, wm::col_major> wf;
            wm::load_matrix_sync(af, &a[(warp / 2) * 16][k], 32);
            wm::load_matrix_sync(wf, &wt[(warp % 2) * 16][k], 32);
            wm::mma_sync(acc, af, wf, acc);
        }
        __syncthreads();
    }
    wm::store_matrix_sync(&tile[(warp / 2) * 16][(warp % 2) * 16], acc, 32, wm::mem_row_major);
    __syncthreads();
    for (int i = tid; i < BM * 32; i += blockDim.x) {
        int r = mr + i / 32, n = nc + i % 32;
        if (r < m && n < w.out) {
            int64_t index = int64_t(r) * w.out + n;
            if constexpr (Split)
                partial[int64_t(blockIdx.z) * m * w.out + index] = tile[i / 32][i % 32];
            else
                y[index] = bf(tile[i / 32][i % 32]);
        }
    }
}

__global__ void reduce_parts(const float *partial, bf *out, int64_t n, int parts) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = 0;
        for (int p = 0; p < parts; ++p)
            s += partial[p * n + i];
        out[i] = bf(s);
    }
}

W4 packed(const Tensor &w, const Tensor &s, const Tensor &b, int rank, int64_t g) {
    check(w, w, at::kInt);
    check(s, w, at::kBFloat16);
    check(b, w, at::kBFloat16);
    TORCH_CHECK(w.dim() == rank && s.dim() == rank && s.sizes() == b.sizes());
    TORCH_CHECK(w.size(-1) <= INT_MAX / 8 && (g == 64 || g == 128) && w.size(-1) * 8 == s.size(-1) * g);
    for (int d = 0; d < rank - 1; ++d)
        TORCH_CHECK(s.size(d) == w.size(d));
    return {reinterpret_cast<const unsigned *>(w.const_data_ptr<int>()),
            read(s),
            read(b),
            int(w.size(-1) * 8),
            int(w.size(-2)),
            int(g)};
}

Tensor linear(const Tensor &x, const Tensor &w, const Tensor &s, const Tensor &b, int64_t g,
              const std::string &mode, int64_t parts) {
    W4 mat = packed(w, s, b, 2, g);
    check(x, w, at::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == mat.in && x.size(0) <= 65535 &&
                x.size(0) * mat.out <= INT_MAX);
    int m = x.size(0);
    c10::cuda::CUDAGuard guard(x.device());
    Tensor y = at::empty({m, mat.out}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (mode == "simple")
        simple<<<dim3(div_up(mat.out, 128), m), 128, 0, stream>>>(read(x), mat, write(y), m);
    else if (mode == "matvec2")
        warp_words<2><<<dim3(div_up(mat.out, 16), m), 256, 0, stream>>>(read(x), mat, write(y));
    else if (mode == "matvec8")
        warp_words<8><<<dim3(div_up(mat.out, 64), m), 256, 0, stream>>>(read(x), mat, write(y));
    else if (mode == "shared_word") {
        TORCH_CHECK(m <= 16 && g == 64 && reinterpret_cast<uintptr_t>(read(x)) % 16 == 0);
        auto kernel = m == 1 ? shared_word<1> : m == 2 ? shared_word<2> :
                      m == 3 ? shared_word<3> : m == 4 ? shared_word<4> : shared_word<8>;
        kernel<<<dim3(div_up(mat.out, 4), div_up(m, 8)), 128, 0, stream>>>(read(x), mat, write(y), m);
    } else if (mode == "wide") {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(read(x)) % 16 == 0);
        wide_row<<<dim3(mat.out, m), 256, 0, stream>>>(read(x), mat, write(y));
    } else if (mode == "matvec4") {
        TORCH_CHECK(m <= 8);
        matvec4<false>
            <<<dim3(div_up(mat.out, 8), m), 64, 0, stream>>>(read(x), mat, write(y), nullptr, 0, 1);
    } else if (mode == "mma") {
        tiled<32, false><<<dim3(div_up(mat.out, 32), div_up(m, 32)), 128, 0, stream>>>(
            read(x), mat, write(y), nullptr, m, 1);
    } else if (mode == "m64") {
        tiled<64, false><<<dim3(div_up(mat.out, 32), div_up(m, 64)), 256, 0, stream>>>(
            read(x), mat, write(y), nullptr, m, 1);
    } else if (mode == "split_k") {
        TORCH_CHECK(parts >= 1 && parts <= mat.in / 32 && parts <= 65535);
        auto tmp = at::empty({parts, m, mat.out}, x.options().dtype(at::kFloat));
        tiled<32, true><<<dim3(div_up(mat.out, 32), div_up(m, 32), parts), 128, 0, stream>>>(
            read(x), mat, write(y), tmp.data_ptr<float>(), m, parts);
        reduce_parts<<<div_up(y.numel(), 256), 256, 0, stream>>>(tmp.data_ptr<float>(), write(y),
                                                                 y.numel(), parts);
    } else
        TORCH_CHECK(false, "unknown W4 schedule: ", mode);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor embed(const Tensor &ids, const Tensor &w, const Tensor &s, const Tensor &b, int64_t g) {
    W4 mat = packed(w, s, b, 2, g);
    check(ids, w, at::kLong);
    TORCH_CHECK(ids.dim() == 1 && ids.numel() * mat.in <= INT_MAX);
    c10::cuda::CUDAGuard guard(w.device());
    Tensor y = at::empty({ids.numel(), mat.in}, s.options());
    embedding<<<div_up(y.numel(), 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        mat, ids.const_data_ptr<int64_t>(), write(y), y.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor expert(const Tensor &x, const Tensor &ids, const Tensor &w, const Tensor &s, const Tensor &b,
              int64_t g) {
    W4 mat;
    bool tiled = w.dim() == 5;
    if (tiled) {
        check_expert_tiles(w, s, b);
        TORCH_CHECK(g == 64);
        mat = {reinterpret_cast<const unsigned *>(w.const_data_ptr<int>()), read(s), read(b),
               int(w.size(2) * 64), int(w.size(1) * 64), 64};
    } else
        mat = packed(w, s, b, 3, g);
    check(x, w, at::kBFloat16);
    check(ids, w, at::kLong);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == mat.in && ids.numel() % x.size(0) == 0 &&
                ids.numel() <= 65535 && ids.numel() * mat.out <= INT_MAX);
    c10::cuda::CUDAGuard guard(x.device());
    Tensor y = at::empty({ids.numel(), mat.out}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (tiled) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(read(x)) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(mat.w) % 8 == 0);
        int width = mat.in == 512 ? 8 : 32;
        auto kernel = width == 8 ? expert_rows<8> : expert_rows<32>;
        kernel<<<dim3(mat.out / (128 / width), ids.numel()), 128, 0, stream>>>(
            read(x), mat, write(y), ids.const_data_ptr<int64_t>(), w.size(0), ids.numel() / x.size(0));
    } else {
        matvec4<true><<<dim3(div_up(mat.out, 8), ids.numel()), 64, 0, stream>>>(
            read(x), mat, write(y), ids.const_data_ptr<int64_t>(), w.size(0), ids.numel() / x.size(0));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("linear(Tensor x, Tensor w, Tensor s, Tensor b, int group, str mode, int parts=1) -> "
          "Tensor");
    m.def("embed(Tensor ids, Tensor w, Tensor s, Tensor b, int group) -> Tensor");
    m.def("expert(Tensor x, Tensor ids, Tensor w, Tensor s, Tensor b, int group) -> Tensor");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) {
    m.impl("linear", &course::linear);
    m.impl("embed", &course::embed);
    m.impl("expert", &course::expert);
}
