#include <nanobind/nanobind.h>
#include <stdexcept>

#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace mx = mlx::core;
namespace {

constexpr auto library_name = "kazebox_prefill";
using Arrays = std::vector<mx::array>;

class Prefill : public mx::Primitive {
public:
    Prefill() : mx::Primitive(mx::to_stream({})) {}

    void eval_cpu(const Arrays&, Arrays&) override {
        throw std::runtime_error("KazeBox prefill requires Metal");
    }

protected:
    void launch(const char* name, const Arrays& inputs, mx::array& out, int width, int height,
                int threads, std::initializer_list<int> params) {
        auto& device = mx::metal::device(stream().device);
        auto kernel = device.get_kernel(name, device.get_library(library_name));
        if (kernel->threadExecutionWidth() != 32 ||
            kernel->maxTotalThreadsPerThreadgroup() < size_t(threads)) {
            throw std::runtime_error("Unsupported prefill threadgroup");
        }
        auto& encoder = mx::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state(kernel);
        int slot = 0;
        for (const auto& input : inputs) {
            if (!input.flags().row_contiguous) {
                throw std::invalid_argument("Prefill inputs must be row-contiguous");
            }
            encoder.set_input_array(input, slot++);
        }
        encoder.set_output_array(out, slot++);
        for (int value : params) encoder.set_bytes(value, slot++);
        encoder.dispatch_threadgroups(MTL::Size(width, height, 1), MTL::Size(threads, 1, 1));
    }
};

class W4Prefill final : public Prefill {
public:
    const char* name() const override { return "KazeBoxW4Prefill"; }

    void eval_gpu(const Arrays& inputs, Arrays& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
        const int m = out.shape(0), n = inputs[2].shape(1), k = out.shape(1);
        // Large reductions (Qwen3 down_proj) benefit from more lanes per weight row.
        const bool wide = n >= 8192 && m >= 512;
        const int blocks = m / 128;
        // Regular projections favor stripes of eight, wide ones also favor four.
        const int stripe = wide ? 4 : 8;
        const int grid_rows = blocks + (blocks % stripe == stripe - 1);
        launch(wide ? "kazebox_w4_g8" : "kazebox_w4_g4", inputs, out,
               k / 64, grid_rows, wide ? 256 : 128, {m, n, k});
        const int tail = m % 128;
        if (tail) {
            constexpr const char* tails[] = {
                "kazebox_w4_tail32", "kazebox_w4_tail64", "kazebox_w4_tail96", "kazebox_w4_tail128"
            };
            launch(tails[(tail - 1) / 32], inputs, out, k / 64, 1, 128, {m, n, k});
        }
    }
};

mx::array w4(const mx::array& x, const mx::array& packed,
             const mx::array& scales, const mx::array& biases) {
    if (x.ndim() != 2 || packed.ndim() != 2 || scales.ndim() != 2 ||
        x.dtype() != mx::bfloat16 || packed.dtype() != mx::uint32 ||
        scales.dtype() != x.dtype() || biases.dtype() != x.dtype() ||
        x.shape(0) < 128 || x.shape(1) <= 0 || x.shape(1) % 128 ||
        packed.shape(0) <= 0 || packed.shape(0) % 64 || packed.shape(1) != x.shape(1) / 8 ||
        scales.shape(0) != packed.shape(0) || scales.shape(1) != x.shape(1) / 128 ||
        biases.shape() != scales.shape()) {
        throw std::invalid_argument("Expected BF16 W4/G128 prefill with M >= 128 and K % 64 == 0");
    }
    return mx::array({x.shape(0), packed.shape(0)}, x.dtype(), std::make_shared<W4Prefill>(),
                     {scales, biases, x, packed});
}

class PagedPrefill final : public Prefill {
public:
    explicit PagedPrefill(int past) : past_(past) {}
    const char* name() const override { return "KazeBoxPagedPrefill"; }

    void eval_gpu(const Arrays& inputs, Arrays& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
        const int length = out.shape(0), heads = out.shape(1);
        launch("kazebox_paged_mpp", inputs, out, heads, (length + 31) / 32, 64,
               {length, inputs[1].shape(1), heads, past_, inputs[1].shape(0)});
    }

private:
    int past_;
};

mx::array paged(const mx::array& q, const mx::array& keys, const mx::array& values,
                const mx::array& table, int context) {
    if (q.ndim() != 3 || q.dtype() != mx::bfloat16 || q.shape(2) != 128 ||
        q.shape(0) < 16 || q.shape(1) <= 0 || context < q.shape(0) ||
        keys.ndim() != 4 || keys.dtype() != q.dtype() || values.dtype() != q.dtype() ||
        keys.shape() != values.shape() || keys.shape(0) <= 0 || keys.shape(1) <= 0 ||
        keys.shape(2) != 128 || keys.shape(3) != 128 || q.shape(1) % keys.shape(1) ||
        table.ndim() != 2 || table.shape(0) != 1 || table.dtype() != mx::int32 ||
        (context - 1) / 128 >= table.shape(1)) {
        throw std::invalid_argument("Expected one causal BF16 request with D=128 and 128-token pages");
    }
    return mx::array(q.shape(), q.dtype(), std::make_shared<PagedPrefill>(context - q.shape(0)),
                     {q, keys, values, table});
}

}  // namespace

void bind_batch(nanobind::module_& m);
void bind_rows(nanobind::module_& m);

NB_MODULE(_prefill, m) {
    bind_batch(m);
    bind_rows(m);
    m.def("load_library", [](const char* path) {
        auto& device = mx::metal::device(mx::Device(mx::Device::gpu));
        if (!device.mtl_device()->supportsFamily(MTL::GPUFamilyApple10)) return false;
        device.get_library(library_name, path);
        return true;
    });
    m.def("w4", &w4);
    m.def("paged", &paged);
}
