#include "course.cuh"
#include <cub/block/block_radix_sort.cuh>

namespace course {

// A QSA index page stores 32 summaries, not 128 raw keys. A quartet never
// straddles pages but can straddle calls. Only the unfinished tail is mutable.
__global__ void summarize(const bf *keys, const int64_t *slots, const int64_t *positions,
                          const int64_t *addresses, const bf *weight, const float *inv,
                          bf *pages, bf *tails, int steps, int64_t stride, int capacity, int count) {
    int begin = blockIdx.x * steps, lane = threadIdx.x % 32;
    int64_t slot = slots[blockIdx.x];
    CUDA_KERNEL_ASSERT(slot >= 0 && slot < count);
    bf *tail = tails + slot * 3 * 128;
    int carried = positions[begin] % 4;
    // One warp per newly completed quartet, including any carried keys.
    constexpr int warps = 4;
    for (int end = 3 - carried + 4 * (threadIdx.x / 32); end < steps; end += warps * 4) {
        int64_t dest = addresses[begin + end];
        CUDA_KERNEL_ASSERT(dest >= 0 && dest < capacity && dest % 4 == 3);
        float a[4], sq = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + 32 * j;
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int t = end - 3 + k;
                sum += float(t < 0 ? tail[k * 128 + d] : keys[(begin + t) * stride + d]);
            }
            a[j] = float(bf(sum * 0.25f));
            sq = fmaf(a[j], a[j], sq);
        }
        float norm = rsqrtf(warp_sum(sq) / 128 + 1e-6f);
        for (int j = 0; j < 4; ++j)
            a[j] = float(bf(a[j] * norm * float(weight[lane + 32 * j])));
        float sn, cs;
        sincosf(float(positions[begin + end] - 3) * inv[lane], &sn, &cs);
        bf *out = pages + (dest / 4) * 128 + lane;
        out[0] = bf(a[0] * cs - a[1] * sn);
        out[32] = bf(a[1] * cs + a[0] * sn);
        out[64] = bf(a[2]);
        out[96] = bf(a[3]);
    }
    __syncthreads(); // The first warp must finish reading the previous tail.
    int left = (carried + steps) % 4;
    for (int j = max(0, left - steps); j < left; ++j)
        tail[j * 128 + threadIdx.x] = keys[(begin + steps - left + j) * stride + threadIdx.x];
}

void index_update(const Tensor &keys, const Tensor &slots, const Tensor &positions,
                  const Tensor &addresses, const Tensor &weight, const Tensor &inv,
                  Tensor pages, Tensor tails) {
    check(keys, keys, at::kBFloat16, false);
    for (const auto *t : {&slots, &positions, &addresses})
        check(*t, keys, at::kLong);
    for (const auto *t : {&pages, &tails})
        check(*t, keys, at::kBFloat16);
    check(weight, keys, at::kBFloat16);
    check(inv, keys, at::kFloat);
    TORCH_CHECK(keys.dim() == 2 && keys.size(1) == 128 && keys.stride(1) == 1 &&
                keys.size(0) % slots.numel() == 0 && slots.dim() == 1 &&
                positions.numel() == keys.size(0) && addresses.numel() == keys.size(0) &&
                pages.dim() == 3 && pages.size(1) == 32 && pages.size(2) == 128 &&
                tails.dim() == 3 && tails.size(1) == 3 && tails.size(2) == 128 &&
                weight.numel() == 128 && inv.numel() == 32);
    c10::cuda::CUDAGuard guard(keys.device());
    summarize<<<slots.numel(), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        read(keys), slots.const_data_ptr<int64_t>(), positions.const_data_ptr<int64_t>(),
        addresses.const_data_ptr<int64_t>(), read(weight), inv.const_data_ptr<float>(),
        write(pages), write(tails), keys.size(0) / slots.numel(), keys.stride(0),
        pages.size(0) * 128, tails.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// At most 4096 tokens: one block can sort the entire row. Keep the best
// 512 summaries, then visit them in chronological order for paged attention.
__global__ void shortlist_rows(const float *scores, const int64_t *pos, int64_t *out, int n) {
    using Rank = cub::BlockRadixSort<float, 256, 4, int>;
    using Order = cub::BlockRadixSort<int, 256, 2>;
    __shared__ union {
        Rank::TempStorage rank;
        Order::TempStorage order;
        int kept[512];
    } tmp;
    int row = blockIdx.x, t = threadIdx.x, full = (pos[row] + 1) / 4;
    if (full <= 512) {
        // The attention kernel ignores the shortlist on these rows.
        out[row * 512 + t] = t;
        out[row * 512 + t + 256] = t + 256;
        return;
    }
    CUDA_KERNEL_ASSERT(full <= n);
    float values[4];
    int ids[4];
    for (int j = 0; j < 4; ++j) {
        ids[j] = 4 * t + j;
        values[j] = ids[j] < full ? scores[row * n + ids[j]] : -INFINITY;
    }
    Rank(tmp.rank).SortDescending(values, ids);
    __syncthreads();
    if (t < 128)
        for (int j = 0; j < 4; ++j)
            tmp.kept[t * 4 + j] = ids[j];
    __syncthreads();
    int kept[2] = {tmp.kept[2 * t], tmp.kept[2 * t + 1]};
    __syncthreads();
    Order(tmp.order).Sort(kept, 0, 10);
    out[row * 512 + t * 2] = kept[0];
    out[row * 512 + t * 2 + 1] = kept[1];
}

Tensor shortlist(const Tensor &scores, const Tensor &pos) {
    check(scores, scores, at::kFloat);
    check(pos, scores, at::kLong);
    TORCH_CHECK(scores.dim() == 2 && scores.size(1) > 512 && scores.size(1) <= 1024 &&
                pos.dim() == 1 && pos.size(0) == scores.size(0));
    c10::cuda::CUDAGuard guard(scores.device());
    auto out = at::empty({scores.size(0), 512}, pos.options());
    shortlist_rows<<<scores.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        scores.const_data_ptr<float>(), pos.const_data_ptr<int64_t>(), out.data_ptr<int64_t>(),
        scores.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace course

TORCH_LIBRARY_FRAGMENT(kazebox_cuda, m) {
    m.def("index_update(Tensor keys, Tensor slots, Tensor positions, Tensor addresses, Tensor weight, "
          "Tensor inv, Tensor(a!) pages, Tensor(b!) tails) -> ()");
    m.def("shortlist(Tensor scores, Tensor positions) -> Tensor");
}
TORCH_LIBRARY_IMPL(kazebox_cuda, CUDA, m) {
    m.impl("index_update", &course::index_update);
    m.impl("shortlist", &course::shortlist);
}
