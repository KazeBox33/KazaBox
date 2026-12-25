#include "course.cuh"
#include <mma.h>

namespace course {
namespace wm = nvcuda::wmma;

// Dense views are [B,H,L,D]; paged Q is [T,H,D], pools are [page,offset,Hkv,D].
// Row and head strides are independent for Q, K and V (including cache slices).
struct View {
    const bf *q, *k, *v;
    bf *out;
    const float *mask;
    const int64_t *table, *req, *pos, *selected;
    int64_t qs[3], ks[3], vs[3], os[3], ms[4];
    int h, hkv, d, rows, keys, page, width, requests, pages;
    bool causal;

    template <bool P> __device__ int request(int b, int r) const {
        if constexpr (!P)
            return b;
        int64_t id = req[r];
        CUDA_KERNEL_ASSERT(id >= 0 && id < requests);
        return id;
    }
    template <bool P> __device__ int limit(int r) const {
        if constexpr (!P)
            return causal ? keys - rows + r + 1 : keys;
        int64_t p = pos[r];
        CUDA_KERNEL_ASSERT(p >= 0 && p < int64_t(page) * width);
        return int(p) + 1;
    }
    template <bool P> __device__ int slot(int request, int t) const {
        if constexpr (!P)
            return t;
        int64_t p = table[int64_t(request) * width + t / page];
        CUDA_KERNEL_ASSERT(p >= 0 && p < pages);
        return p * page + t % page;
    }
    __device__ int64_t offset(const int64_t *st, int b, int h, int r) const {
        return b * st[0] + h * st[1] + r * st[2];
    }
    __device__ float bias(int b, int head, int r, int t) const {
        return mask ? mask[b * ms[0] + head * ms[1] + r * ms[2] + t * ms[3]] : 0.f;
    }
};

// Teaching baseline: one thread owns one output channel. This deliberately
// recomputes the same dot product for every channel; direct() removes that work.
__global__ void scalar_paged(View a) {
    int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (d >= a.d)
        return;
    int req = a.request<true>(0, r), end = a.limit<true>(r), hk = h / (a.h / a.hkv);
    auto qi = a.offset(a.qs, 0, h, r);
    float m = -INFINITY, den = 0, num = 0;
    for (int t = 0; t < end; ++t) {
        int s = a.slot<true>(req, t);
        auto ki = a.offset(a.ks, 0, hk, s);
        float dot = 0;
        for (int j = 0; j < a.d; ++j)
            dot = fmaf(float(a.q[qi + j]), float(a.k[ki + j]), dot);
        float score = dot * rsqrtf(float(a.d)), next = fmaxf(score, m);
        float alpha = expf(m - next), weight = expf(score - next);
        den = den * alpha + weight;
        num = fmaf(num, alpha, weight * float(a.v[a.offset(a.vs, 0, hk, s) + d]));
        m = next;
    }
    a.out[a.offset(a.os, 0, h, r) + d] = bf(num / den);
}

// For 256-wide paged heads a lane can fetch its eight channels in a single 16-byte load.
template <bool Packed, int V>
__device__ inline void load_head(const bf *p, int lane, int width, float (&v)[V]) {
    if constexpr (Packed) {
        __align__(16) bf buf[8];
        *reinterpret_cast<uint4 *>(buf) = reinterpret_cast<const uint4 *>(p)[lane];
#pragma unroll
        for (int j = 0; j < V; ++j)
            v[j] = float(buf[j]);
    } else {
#pragma unroll
        for (int j = 0; j < V; ++j)
            v[j] = lane + 32 * j < width ? float(p[lane + 32 * j]) : 0.f;
    }
}

// A warp owns one query/head. Keep m, sum(exp(score-m)) and the weighted
// numerator in registers. No [L,S] score tensor is allocated.
template <bool P, bool Split = false, bool Group4 = false, int Values = 4, bool Packed = false>
__global__ void direct(View a, float *partial = nullptr, int parts = 1) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, b = blockIdx.z;
    int tile = blockIdx.x / parts, part = blockIdx.x % parts;
    int h = Group4 ? blockIdx.y * 4 + warp : blockIdx.y, r = Group4 ? tile : tile * 4 + warp;
    if (r >= a.rows)
        return;
    int req = a.request<P>(b, r), end = a.limit<P>(r), hk = h / (a.h / a.hkv);
    float q[Values] = {}, acc[Values] = {}, m = -INFINITY, l = 0, scale = rsqrtf(float(a.d));
    auto qi = a.offset(a.qs, b, h, r);
    load_head<Packed>(a.q + qi, lane, a.d, q);
    // QSA keeps 512 complete groups of four tokens, plus the unfinished tail.
    int full = end / 4;
    bool sparse = a.selected && full > 512;
    int count = sparse ? 2048 + end % 4 : end;
    // Aligned QSA quartets share a page lookup and never straddle pages.
    constexpr int span = Packed ? 4 : 1;
    for (int i = part * span; i < count; i += parts * span) {
        int t = i;
        if (sparse) {
            int64_t block = i < 2048 ? a.selected[r * 512 + i / 4] : full;
            CUDA_KERNEL_ASSERT(block >= 0 && block <= full && (i >= 2048 || block < full));
            t = int(block) * 4 + i % 4;
        }
        int slot;
        if constexpr (Packed) {
            int64_t page = a.table[req * a.width + t / 128];
            CUDA_KERNEL_ASSERT(page >= 0 && page < a.pages);
            slot = page * 128 + t % 128;
        } else
            slot = a.slot<P>(req, t);
#pragma unroll
        for (int offset = 0; offset < span; ++offset) {
            if (i + offset >= count)
                break;
            auto ki = a.offset(a.ks, b, hk, slot + offset);
            auto vi = a.offset(a.vs, b, hk, slot + offset);
            float k[Values], v[Values], dot = 0;
            load_head<Packed>(a.k + ki, lane, a.d, k);
            load_head<Packed>(a.v + vi, lane, a.d, v);
#pragma unroll
            for (int j = 0; j < Values; ++j)
                dot = fmaf(q[j], k[j], dot);
            float score = warp_sum(dot) * scale + (Packed ? 0.f : a.bias(b, h, r, t));
            if (score == -INFINITY)
                continue;
            float next = fmaxf(m, score), alpha = expf(m - next), p = expf(score - next);
            l = l * alpha + p;
            m = next;
#pragma unroll
            for (int j = 0; j < Values; ++j)
                acc[j] = fmaf(acc[j], alpha, p * v[j]);
        }
    }
    if constexpr (Split) {
        int64_t i = (((int64_t(b) * a.h + h) * a.rows + r) * parts + part) * (a.d + 2);
        if (!lane) {
            partial[i] = m;
            partial[i + 1] = l;
        }
        if constexpr (Packed) {
            auto dst = reinterpret_cast<float2 *>(partial + i + 2) + lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                dst[j] = make_float2(acc[2 * j], acc[2 * j + 1]);
        } else {
            for (int d = lane; d < a.d; d += 32)
                partial[i + 2 + d] = acc[d / 32];
        }
    } else {
        auto oi = a.offset(a.os, b, h, r);
        for (int j = 0; j < Values; ++j) {
            int d = Packed ? lane * Values + j : lane + 32 * j;
            if (d < a.d)
                a.out[oi + d] = bf(l ? acc[j] / l : 0.f);
        }
    }
}

// Partial numerators use different maxima. Rescale before adding, and ignore
// empty partitions (their max is -inf and their denominator is zero).
__global__ void merge_kv(View a, const float *partial, int parts) {
    int r = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (d >= a.d)
        return;
    const float *base = partial + ((int64_t(b) * a.h + h) * a.rows + r) * parts * (a.d + 2);
    float m = -INFINITY, den = 0, num = 0;
    for (int j = 0; j < parts; ++j)
        m = fmaxf(m, base[j * (a.d + 2)]);
    for (int j = 0; j < parts; ++j) {
        const float *p = base + j * (a.d + 2);
        if (p[1] == 0)
            continue;
        float factor = expf(p[0] - m);
        den += p[1] * factor;
        num = fmaf(p[2 + d], factor, num);
    }
    a.out[a.offset(a.os, b, h, r) + d] = bf(den ? num / den : 0.f);
}

// For a full warp of partitions, compute all rescale factors in parallel once.
// Broadcast them within each warp instead of exponentiating per output channel.
__global__ void merge32(View a, const float *partial) {
    int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x, lane = d % 32;
    auto base = partial + (h * a.rows + r) * 32 * 258;
    float m = base[lane * 258], den = base[lane * 258 + 1], top = m;
    for (int i = 16; i; i /= 2)
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, i));
    float factor = den == 0 ? 0.f : expf(m - top);
    float total = warp_sum(den * factor);
    float value = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j)
        value = fmaf(base[j * 258 + 2 + d], __shfl_sync(0xffffffff, factor, j), value);
    a.out[a.offset(a.os, 0, h, r) + d] = bf(total ? value / total : 0.f);
}

// Tensor Cores compute Q*K^T and P*V for each 16x16 score tile.
// Requests in a ragged tile must never see one another's pages. Process
// consecutive same-request runs separately; zero-fill both row and column tails.
template <bool P, int LD = 128> __global__ void tiled_attention(View a) {
    constexpr int threads = 128;
    __shared__ __align__(32) bf q[16][LD], k[16][LD], v[16][LD], p[16][16];
    __shared__ __align__(32) float scores[16][16], pv[16][LD];
    __shared__ float maxima[16], sums[16], alpha[16];
    __shared__ int limits[16], slots[16];
    int tid = threadIdx.x, warp = tid / 32, b = blockIdx.z, h = blockIdx.y, hk = h / (a.h / a.hkv);
    int stop = min(int(blockIdx.x + 1) * 16, a.rows);
    bool vector_kv = P && a.d == LD && reinterpret_cast<uintptr_t>(a.k) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(a.v) % 16 == 0;
    for (int begin = blockIdx.x * 16; begin < stop;) {
        int req = a.request<P>(b, begin), end = begin + 1;
        if constexpr (P) {
            while (end < stop && a.request<P>(b, end) == req)
                ++end;
        } else
            end = stop;
        int count = end - begin;
        if (tid < 16) {
            limits[tid] = tid < count ? a.limit<P>(begin + tid) : 0;
            maxima[tid] = -INFINITY;
            sums[tid] = 0;
        }
        float acc[LD / 8] = {};
        for (int i = tid; i < 16 * a.d; i += threads) {
            int r = i / a.d, d = i % a.d;
            q[r][d] = r < count ? a.q[a.offset(a.qs, b, h, begin + r) + d] : bf(0.f);
        }
        __syncthreads();
        int visible = 0;
        for (int r = 0; r < count; ++r)
            visible = max(visible, limits[r]);
        for (int start = 0; start < visible; start += 16) {
            if (tid < 16)
                slots[tid] = start + tid < visible ? a.slot<P>(req, start + tid) : -1;
            __syncthreads();
            if (vector_kv) {
#pragma unroll
                for (int i = tid * 8; i < 16 * LD; i += threads * 8) {
                    int r = i / LD, d = i % LD, s = slots[r];
                    uint4 zero = make_uint4(0, 0, 0, 0);
                    int64_t at = (int64_t(s) * a.hkv + hk) * LD + d;
                    *reinterpret_cast<uint4 *>(&k[r][d]) = s < 0 ? zero :
                        *reinterpret_cast<const uint4 *>(a.k + at);
                    *reinterpret_cast<uint4 *>(&v[r][d]) = s < 0 ? zero :
                        *reinterpret_cast<const uint4 *>(a.v + at);
                }
            } else {
                for (int i = tid; i < 16 * a.d; i += threads) {
                    int r = i / a.d, d = i % a.d, s = slots[r];
                    k[r][d] = s < 0 ? bf(0.f) : a.k[a.offset(a.ks, b, hk, s) + d];
                    v[r][d] = s < 0 ? bf(0.f) : a.v[a.offset(a.vs, b, hk, s) + d];
                }
            }
            __syncthreads();
            if (!warp) {
                wm::fragment<wm::accumulator, 16, 16, 16, float> score;
                wm::fill_fragment(score, 0.f);
                for (int d = 0; d < a.d; d += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, bf, wm::row_major> af;
                    wm::fragment<wm::matrix_b, 16, 16, 16, bf, wm::col_major> kf;
                    wm::load_matrix_sync(af, &q[0][d], LD);
                    wm::load_matrix_sync(kf, &k[0][d], LD);
                    wm::mma_sync(score, af, kf, score);
                }
                wm::store_matrix_sync(&scores[0][0], score, 16, wm::mem_row_major);
            }
            __syncthreads();
            // Eight lanes cooperate on a row of 16 scores. This includes the
            // all-masked tail, where both the old and new scale are zero.
            int qr = tid / 8, col = (tid % 8) * 2;
            float pair[2], old = maxima[qr], top = old;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int t = start + col + j;
                pair[j] = t < limits[qr] ? scores[qr][col + j] * rsqrtf(float(a.d)) +
                                              a.bias(b, h, begin + qr, t)
                                         : -INFINITY;
                top = fmaxf(top, pair[j]);
            }
            for (int d = 4; d; d /= 2)
                top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, d, 8));
            float add = 0.f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float value = pair[j] == -INFINITY ? 0.f : expf(pair[j] - top);
                p[qr][col + j] = bf(value);
                add += value;
            }
            for (int d = 4; d; d /= 2)
                add += __shfl_down_sync(0xffffffff, add, d, 8);
            if (!(tid % 8)) {
                float factor = old == -INFINITY ? 0.f : expf(old - top);
                maxima[qr] = top;
                sums[qr] = sums[qr] * factor + add;
                alpha[qr] = factor;
            }
            __syncthreads();
            for (int d = warp * 16; d < a.d; d += 4 * 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, bf, wm::row_major> pf;
                wm::fragment<wm::matrix_b, 16, 16, 16, bf, wm::row_major> vf;
                wm::fragment<wm::accumulator, 16, 16, 16, float> result;
                wm::load_matrix_sync(pf, &p[0][0], 16);
                wm::load_matrix_sync(vf, &v[0][d], LD);
                wm::fill_fragment(result, 0.f);
                wm::mma_sync(result, pf, vf, result);
                wm::store_matrix_sync(&pv[0][d], result, LD, wm::mem_row_major);
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < LD / 8; ++j) {
                int i = j * threads + tid, r = i / LD, col = i % LD;
                if (col < a.d)
                    acc[j] = fmaf(acc[j], alpha[r], pv[r][col]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < LD / 8; ++j) {
            int i = j * threads + tid, r = i / LD;
            if (r < count && i % LD < a.d)
                a.out[a.offset(a.os, b, h, begin + r) + i % LD] =
                    bf(sums[r] ? acc[j] / sums[r] : 0.f);
        }
        __syncthreads();
        begin = end;
    }
}

template <bool P> void launch(View a, int batch, bool tiled, const Tensor &q) {
    TORCH_CHECK(a.h % a.hkv == 0 && (a.d <= 128 || a.d == 256) && a.d % 16 == 0 &&
                batch <= 65535 && a.h <= 65535);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto aligned = [](const bf *p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    bool packed = P && a.page == 128 && aligned(a.q) && aligned(a.k) && aligned(a.v);
    if (tiled && a.d == 256)
        tiled_attention<P, 256><<<dim3(div_up(a.rows, 16), a.h, batch), 128, 0, stream>>>(a);
    else if (tiled)
        tiled_attention<P><<<dim3(div_up(a.rows, 16), a.h, batch), 128, 0, stream>>>(a);
    else if (a.d == 256 && a.h % 4 == 0 && a.rows <= 16) {
        // Interleave keys over partitions so a captured graph also fills the GPU at short lengths.
        int parts = std::min(32, div_up(P ? a.width * a.page : a.keys, 32));
        Tensor tmp = at::empty({batch, a.h, a.rows, parts, a.d + 2}, q.options().dtype(at::kFloat));
        dim3 grid(a.rows * parts, a.h / 4, batch);
        if (packed)
            direct<true, true, true, 8, true><<<grid, 128, 0, stream>>>(a, tmp.data_ptr<float>(), parts);
        else
            direct<P, true, true, 8><<<grid, 128, 0, stream>>>(a, tmp.data_ptr<float>(), parts);
        if (P && parts == 32)
            merge32<<<dim3(a.rows, a.h), 256, 0, stream>>>(a, tmp.data_ptr<float>());
        else
            merge_kv<<<dim3(a.rows, a.h, batch), 256, 0, stream>>>(a, tmp.data_ptr<float>(), parts);
    } else if (a.d == 256 && packed)
        direct<true, false, false, 8, true><<<dim3(div_up(a.rows, 4), a.h), 128, 0, stream>>>(a);
    else if (a.d == 256)
        direct<P, false, false, 8><<<dim3(div_up(a.rows, 4), a.h, batch), 128, 0, stream>>>(a);
    else if ((P ? a.width * a.page : a.keys) >= 1024 && a.rows <= 8) {
        int parts = div_up(P ? a.width * a.page : a.keys, 256);
        Tensor tmp = at::empty({batch, a.h, a.rows, parts, a.d + 2}, q.options().dtype(at::kFloat));
        if (a.h / a.hkv == 4)
            direct<P, true, true><<<dim3(a.rows * parts, a.hkv, batch), 128, 0, stream>>>(
                a, tmp.data_ptr<float>(), parts);
        else
            direct<P, true><<<dim3(div_up(a.rows, 4) * parts, a.h, batch), 128, 0, stream>>>(
                a, tmp.data_ptr<float>(), parts);
        merge_kv<<<dim3(a.rows, a.h, batch), 128, 0, stream>>>(a, tmp.data_ptr<float>(), parts);
    } else
        direct<P><<<dim3(div_up(a.rows, 4), a.h, batch), 128, 0, stream>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Tensor dense(const Tensor &q, const Tensor &k, const Tensor &v, bool causal, bool tiled,
             const c10::optional<Tensor> &mask) {
    for (const auto *t : {&q, &k, &v}) {
        check(*t, q, at::kBFloat16, false);
        TORCH_CHECK(t->dim() == 4 && t->stride(3) == 1);
    }
    TORCH_CHECK(k.sizes() == v.sizes() && k.size(0) == q.size(0) && k.size(3) == q.size(3) &&
                (!causal || k.size(2) >= q.size(2)));
    c10::cuda::CUDAGuard guard(q.device());
    Tensor y = at::empty(q.sizes(), q.options());
    View a{};
    a.q = read(q);
    a.k = read(k);
    a.v = read(v);
    a.out = write(y);
    a.causal = causal;
    a.h = q.size(1);
    a.hkv = k.size(1);
    a.d = q.size(3);
    a.rows = q.size(2);
    a.keys = k.size(2);
    for (int i = 0; i < 3; ++i) {
        a.qs[i] = q.stride(i);
        a.ks[i] = k.stride(i);
        a.vs[i] = v.stride(i);
        a.os[i] = y.stride(i);
    }
    if (mask) {
        check(*mask, q, at::kFloat, false);
        auto expanded = mask->expand({q.size(0), a.h, a.rows, a.keys});
        a.mask = expanded.const_data_ptr<float>();
        for (int i = 0; i < 4; ++i)
            a.ms[i] = expanded.stride(i);
    }
    launch<false>(a, q.size(0), tiled, q);
    return y;
}

Tensor paged(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &table,
             const Tensor &req, const Tensor &pos, bool tiled, bool scalar,
             const c10::optional<Tensor> &selected) {
    for (const auto *t : {&q, &k, &v})
        check(*t, q, at::kBFloat16);
    for (const auto *t : {&table, &req, &pos})
        check(*t, q, at::kLong);
    TORCH_CHECK(q.dim() == 3 && k.dim() == 4 && k.sizes() == v.sizes() && q.size(2) == k.size(3) &&
                table.dim() == 2 && req.dim() == 1 && pos.sizes() == req.sizes() &&
                req.numel() == q.size(0) && table.size(1) * k.size(1) <= INT_MAX);
    c10::cuda::CUDAGuard guard(q.device());
    Tensor y = at::empty_like(q);
    View a{};
    a.q = read(q);
    a.k = read(k);
    a.v = read(v);
    a.out = write(y);
    a.table = table.const_data_ptr<int64_t>();
    a.req = req.const_data_ptr<int64_t>();
    if (selected) {
        check(*selected, q, at::kLong);
        TORCH_CHECK(!tiled && !scalar && q.size(2) == 256 && selected->dim() == 2 &&
                    selected->size(0) == q.size(0) && selected->size(1) == 512);
        a.selected = selected->const_data_ptr<int64_t>();
    }
    a.pos = pos.const_data_ptr<int64_t>();
    a.page = k.size(1);
    a.width = table.size(1);
    a.requests = table.size(0);
    a.pages = k.size(0);
    a.h = q.size(1);
    a.hkv = k.size(2);
    a.d = q.size(2);
    a.rows = q.size(0);
    a.qs[1] = a.os[1] = q.stride(1);
    a.qs[2] = a.os[2] = q.stride(0);
    a.ks[1] = a.vs[1] = k.stride(2);
    a.ks[2] = a.vs[2] = k.stride(1);
    if (scalar) {
        TORCH_CHECK(!tiled && a.h % a.hkv == 0 && a.h <= 65535 && a.d <= 128);
        scalar_paged<<<dim3(a.rows, a.h), 128, 0, at::cuda::getCurrentCUDAStream()>>>(a);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else
        launch<true>(a, 1, tiled, q);
    return y;
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("dense(Tensor q, Tensor k, Tensor v, bool causal, bool tiled, Tensor? mask=None) -> "
          "Tensor");
    m.def("paged(Tensor q, Tensor kp, Tensor vp, Tensor table, Tensor req, Tensor pos, bool tiled, "
          "bool scalar=False, Tensor? selected=None) -> Tensor");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) {
    m.impl("dense", &course::dense);
    m.impl("paged", &course::paged);
}
