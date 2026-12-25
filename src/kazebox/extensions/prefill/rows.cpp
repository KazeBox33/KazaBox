// Read independent expert projections in parallel, directly into a reusable MLX bank.
#include <dispatch/dispatch.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <sys/uio.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <limits>
#include <stdexcept>

namespace nb = nanobind;
namespace {
using Bytes = nb::ndarray<nb::numpy, uint8_t, nb::c_contig, nb::device::cpu, nb::ndim<1>>;
using Part = std::tuple<int, int64_t, int64_t>;
using Rows = std::vector<std::pair<int, int>>;

struct Job {
    const std::vector<Part>& parts;
    const std::vector<Bytes>& buffers;
    const Rows& rows;
    size_t lanes;
    std::atomic<bool> failed{false};
};

void read_part(void* context, size_t task) {
    auto& job = *static_cast<Job*>(context);
    const size_t i = task % job.parts.size(), lane = task / job.parts.size();
    const auto [fd, offset, stride] = job.parts[i];
    // Decode misses often live far apart. Issue independent reads of large
    // packed weights; keep adjacent scale and bias rows on one preadv path.
    const size_t parallel = stride >= 128 * 1024 ? job.lanes : 1;
    if (lane >= parallel) return;
    const size_t end = job.rows.size() * (lane + 1) / parallel;
    auto* dst = job.buffers[i].data();
    // Adjacent rows on disk need not be adjacent in the cache.
    std::array<iovec, 256> vec;
    for (size_t k = job.rows.size() * lane / parallel; k < end;) {
        int first = job.rows[k].first;
        int n = 0;
        while (k < end && job.rows[k].first == first + n) {
            vec[n++] = {dst + job.rows[k++].second * stride, size_t(stride)};
        }
        ssize_t got;
        do {
            got = preadv(fd, vec.data(), n, offset + first * stride);
        } while (got < 0 && errno == EINTR);
        if (got != n * stride) {
            job.failed = true;
            break;
        }
    }
}

void read_all(void* context) {
    auto& job = *static_cast<Job*>(context);
    auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(job.parts.size() * job.lanes, queue, &job, read_part);
}

// The native workers borrow the stack job and its pinned buffers. Even an
// exception from the Python dispatcher must join them before leaving scope.
struct ReadFence {
    dispatch_group_t group = dispatch_group_create();
    ~ReadFence() {
        nb::gil_scoped_release release;
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        dispatch_release(group);
    }
};

void read_experts(const std::vector<Part>& parts, const std::vector<Bytes>& buffers,
                  const Rows& rows, size_t lanes, nb::object submit) {
    if (!lanes || lanes > 8) throw std::invalid_argument("Expected 1..8 read lanes");
    if (rows.size() > 256 || parts.empty() || parts.size() != buffers.size())
        throw std::invalid_argument("Expected Qwen4 expert rows and matching buffers");
    int last = -1, capacity = 0;
    bool taken[256] = {};
    for (const auto& [id, slot] : rows) {
        if (id <= last || id >= 256 || slot < 0 || slot >= 256 || taken[slot])
            throw std::invalid_argument("Invalid expert rows or repeated destination");
        last = id;
        taken[slot] = true;
        capacity = std::max(capacity, slot + 1);
    }
    for (size_t i = 0; i < parts.size(); ++i) {
        auto [fd, offset, stride] = parts[i];
        if (fd < 0 || offset < 0 || stride < 1 ||
            stride > (std::numeric_limits<int64_t>::max() - offset) / 256 ||
            buffers[i].size() / size_t(stride) < size_t(capacity))
            throw std::invalid_argument("Invalid expert file range or buffer size");
        auto addr = reinterpret_cast<uintptr_t>(buffers[i].data());
        for (size_t j = 0; j < i; ++j) {
            auto prev = reinterpret_cast<uintptr_t>(buffers[j].data());
            if (addr < prev + buffers[j].size() && prev < addr + buffers[i].size())
                throw std::invalid_argument("Overlapping expert buffers");
        }
    }
    Job job{parts, buffers, rows, std::min(lanes, std::max(size_t(1), rows.size()))};
    if (submit.is_none()) {
        nb::gil_scoped_release release;
        read_all(&job);
    } else {
        ReadFence fence;
        auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_group_async_f(fence.group, queue, &job, read_all);
        submit();
    }
    if (job.failed) throw std::runtime_error("Incomplete expert read");
}
}  // namespace

void bind_rows(nb::module_& m) {
    m.def("read_experts", &read_experts, nb::arg("parts"), nb::arg("buffers").noconvert(),
          nb::arg("rows"), nb::arg("lanes") = 1, nb::arg("submit") = nb::none());
}
