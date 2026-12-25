#include "course.cuh"
#include <mma.h>

namespace course {
namespace wm = nvcuda::wmma;

// The BF16 library GEMM can change its reduction precision when another
// request joins. One block per (token, expert) keeps decode routing in FP32.
__global__ void router_rows(const bf *x, const bf *w, bf *out) {
    __shared__ float partial[8];
    int t = threadIdx.x, expert = blockIdx.x, row = blockIdx.y;
    __align__(16) bf a[8], b[8];
    *reinterpret_cast<uint4 *>(a) = reinterpret_cast<const uint4 *>(x)[row * 256 + t];
    *reinterpret_cast<uint4 *>(b) = reinterpret_cast<const uint4 *>(w)[expert * 256 + t];
    float dot = 0;
    for (int j = 0; j < 8; ++j)
        dot = fmaf(float(a[j]), float(b[j]), dot);
    dot = warp_sum(dot);
    if (!(t % 32))
        partial[t / 32] = dot;
    __syncthreads();
    if (t < 32) {
        float sum = warp_sum(t < 8 ? partial[t] : 0.f);
        if (!t)
            out[row * 256 + expert] = bf(sum);
    }
}

Tensor router(const Tensor &x, const Tensor &w) {
    check(x, x, at::kBFloat16);
    check(w, x, at::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 2048 && x.size(0) <= 65535 &&
                w.dim() == 2 && w.size(0) == 256 && w.size(1) == 2048 &&
                reinterpret_cast<uintptr_t>(read(x)) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(read(w)) % 16 == 0);
    c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty({x.size(0), 256}, x.options());
    router_rows<<<dim3(256, x.size(0)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(x), read(w), write(out));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// One warp chooses eight experts for one token. Round the probabilities before
// selection, like the BF16 reference. Ties go to the smaller expert ID.
__global__ void select8(const bf *logits, bf *scores, int64_t *ids) {
    int row = blockIdx.x, lane = threadIdx.x;
    float p[8], maximum = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] = float(logits[row * 256 + j * 32 + lane]);
        maximum = fmaxf(maximum, p[j]);
    }
    for (int d = 16; d; d /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));

    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] = expf(p[j] - maximum);
        sum += p[j];
    }
    sum = warp_sum(sum);
    unsigned keys[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned bits = __bfloat16_as_ushort(bf(p[j] / sum));
        keys[j] = (bits << 8) | (255 - (j * 32 + lane));
    }
    // Positive BF16 bit patterns preserve numerical order. The low byte breaks ties.
    unsigned choice = 0;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        unsigned best = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            best = max(best, keys[j]);
        best = __reduce_max_sync(0xffffffff, best);
        if (lane == rank)
            choice = best;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (keys[j] == best)
                keys[j] = 0;
    }
    float prob = float(__ushort_as_bfloat16(choice >> 8));
    float total = float(bf(warp_sum(prob)));
    if (lane < 8) {
        ids[row * 8 + lane] = 255 - (choice & 255);
        scores[row * 8 + lane] = bf(prob / total);
    }
}

std::tuple<Tensor, Tensor> route_top8(const Tensor &logits) {
    check(logits, logits, at::kBFloat16);
    TORCH_CHECK(logits.dim() == 2 && logits.size(1) == 256);
    c10::cuda::CUDAGuard guard(logits.device());
    auto scores = at::empty({logits.size(0), 8}, logits.options());
    auto ids = at::empty({logits.size(0), 8}, logits.options().dtype(at::kLong));
    select8<<<logits.size(0), 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(logits), write(scores), ids.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {scores, ids};
}

// One small GPU histogram. Each tile is [expert, route0, ..., route15].
// A route is the original token * top_k + rank; -1 denotes padding.
__global__ void group_routes(const int64_t *ids, int *tiles, int routes) {
    __shared__ int count[256], offset[256];
    int t = threadIdx.x;
    count[t] = 0;
    __syncthreads();
    for (int i = t; i < routes; i += 256) {
        CUDA_KERNEL_ASSERT(ids[i] >= 0 && ids[i] < 256);
        atomicAdd(count + ids[i], 1);
    }
    __syncthreads();
    int base = 0;
    for (int i = 0; i < t; ++i)
        base += (count[i] + 15) / 16;
    offset[t] = base * 16;
    for (int j = 0; j < count[t]; j += 16)
        tiles[(base + j / 16) * 17] = t;
    __syncthreads();
    for (int i = t; i < routes; i += 256) {
        int r = atomicAdd(offset + ids[i], 1);
        tiles[(r / 16) * 17 + 1 + r % 16] = i;
    }
}

Tensor routes(const Tensor &ids) {
    check(ids, ids, at::kLong);
    TORCH_CHECK(ids.dim() == 2 && ids.size(1) == 8 && ids.numel() <= 65535);
    c10::cuda::CUDAGuard guard(ids.device());
    auto tiles = at::full({div_up(ids.numel(), 16) + 255, 17}, -1, ids.options().dtype(at::kInt));
    group_routes<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.const_data_ptr<int64_t>(), tiles.data_ptr<int>(), ids.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return tiles;
}

// Stream one uncached dense projection through a temporary BF16 matrix.
// One thread unpacks a full word. The expert bank never takes this path.
__global__ void expand_words(const unsigned *w, const bf *s, const bf *b, uint4 *out, int words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words)
        out[i] = unpack8(w[i], s[i / 8], b[i / 8]);
}

Tensor expand_w4(const Tensor &w, const Tensor &s, const Tensor &b) {
    check(w, w, at::kInt);
    check(s, w, at::kBFloat16);
    check(b, w, at::kBFloat16);
    TORCH_CHECK(w.dim() == 2 && s.dim() == 2 && s.sizes() == b.sizes() &&
                w.size(0) == s.size(0) && w.size(1) == 8 * s.size(1));
    c10::cuda::CUDAGuard guard(w.device());
    auto out = at::empty({w.size(0), w.size(1) * 8}, s.options());
    expand_words<<<div_up(w.numel(), 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned *>(w.const_data_ptr<int>()), read(s), read(b),
        reinterpret_cast<uint4 *>(write(out)), w.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// The same load -> unpack -> MMA -> store loop as the TinyLLM prefill tile.
// Now a block owns up to 16 routes of ONE expert and 64 output channels.
__global__ void grouped_w4(const bf *x, const unsigned *w, const bf *s, const bf *b,
                           const int *tiles, bf *out, int rows, int in, int n, int repeat) {
    const int *tile = tiles + blockIdx.y * 17;
    int expert = tile[0];
    if (expert < 0)
        return;
    CUDA_KERNEL_ASSERT(expert < 256);
    constexpr int ld = 72;
    __shared__ __align__(32) bf a[16][ld], wt[64][ld];
    __shared__ __align__(32) float result[16][64];
    int tid = threadIdx.x, warp = tid / 32;
    int col = blockIdx.x * 64, r = tile[1 + tid / 8];
    CUDA_KERNEL_ASSERT(r < rows);
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    for (int start = 0; start < in; start += 64) {
        int k = start + (tid % 8) * 8;
        uint4 av = make_uint4(0, 0, 0, 0);
        if (r >= 0)
            av = *reinterpret_cast<const uint4 *>(x + (r / repeat) * in + k);
        *reinterpret_cast<uint4 *>(&a[tid / 8][k - start]) = av;
#pragma unroll
        for (int i = tid / 8; i < 64; i += 16) {
            int g = (expert * n + col) * (in / 64) + start + i;
            unsigned word = w[g * 8 + tid % 8];
            *reinterpret_cast<uint4 *>(&wt[i][k - start]) = unpack8(word, s[g], b[g]);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 64; j += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, bf, wm::row_major> af;
            wm::fragment<wm::matrix_b, 16, 16, 16, bf, wm::col_major> wf;
            wm::load_matrix_sync(af, &a[0][j], ld);
            wm::load_matrix_sync(wf, &wt[warp * 16][j], ld);
            wm::mma_sync(acc, af, wf, acc);
        }
        __syncthreads();
    }
    wm::store_matrix_sync(&result[0][warp * 16], acc, 64, wm::mem_row_major);
    __syncthreads();
    for (int i = tid; i < 16 * 64; i += 128) {
        int dst = tile[1 + i / 64];
        if (dst >= 0)
            out[dst * n + col + i % 64] = bf(result[i / 64][i % 64]);
    }
}

Tensor grouped(const Tensor &x, const Tensor &tiles, const Tensor &w, const Tensor &s,
               const Tensor &b, int64_t repeat) {
    check(x, x, at::kBFloat16);
    check(tiles, x, at::kInt);
    check_expert_tiles(w, s, b);
    int n = w.size(1) * 64;
    TORCH_CHECK(x.dim() == 2 && tiles.dim() == 2 && tiles.size(1) == 17 && tiles.size(0) <= 65535 &&
                w.device() == x.device() && w.size(2) * 64 == x.size(1) &&
                (repeat == 8 || repeat == 1) && x.size(0) * repeat * n <= INT_MAX &&
                reinterpret_cast<uintptr_t>(read(x)) % 16 == 0);
    c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty({x.size(0) * repeat, n}, x.options());
    grouped_w4<<<dim3(n / 64, tiles.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(x), reinterpret_cast<const unsigned *>(w.const_data_ptr<int>()), read(s), read(b),
        tiles.const_data_ptr<int>(), write(out), out.size(0), x.size(1), n, repeat);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("router(Tensor x, Tensor w) -> Tensor");
    m.def("expand_w4(Tensor w, Tensor s, Tensor b) -> Tensor");
    m.def("route_top8(Tensor logits) -> (Tensor, Tensor)");
    m.def("routes(Tensor ids) -> Tensor");
    m.def("grouped(Tensor x, Tensor tiles, Tensor w, Tensor s, Tensor b, int repeat) -> Tensor");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) {
    m.impl("router", &course::router);
    m.impl("expand_w4", &course::expand_w4);
    m.impl("route_top8", &course::route_top8);
    m.impl("routes", &course::routes);
    m.impl("grouped", &course::grouped);
}
