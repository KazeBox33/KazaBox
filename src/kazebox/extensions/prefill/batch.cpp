// One batch step: scatter the new K/V, compute independent parts, then merge.
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <stdexcept>

#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace mx = mlx::core;
namespace {
using Arrays = std::vector<mx::array>;

class BatchDecode final : public mx::Primitive {
public:
    BatchDecode() : Primitive(mx::to_stream({})) {}
    const char* name() const override { return "KazeBoxBatchDecode"; }
    void eval_cpu(const Arrays&, Arrays&) override {
        throw std::runtime_error("Batch decode requires Metal");
    }

    void eval_gpu(const Arrays& in, Arrays& out) override {
        for (const auto& a : in) {
            if (!a.flags().row_contiguous)
                throw std::invalid_argument("Batch decode expects contiguous rows");
        }
        auto& d = mx::metal::device(stream().device);
        auto& enc = mx::metal::get_command_encoder(stream());
        auto lib = d.get_library("kazebox_prefill");
        const int batch = in[0].shape(0), heads = in[0].shape(2);
        const int width = in[5].shape(1), capacity = in[3].shape(0);
        // Input order: Q, K, V, K pool, V pool, block table, context lengths.
        out[0].set_data(mx::allocator::malloc(out[0].nbytes()));
        out[1].copy_shared_buffer(in[3]);
        out[2].copy_shared_buffer(in[4]);
        enc.set_compute_pipeline_state(d.get_kernel("batch_write", lib));
        enc.set_input_array(in[1], 0);
        enc.set_input_array(in[2], 1);
        enc.set_output_array(out[1], 2);
        enc.set_output_array(out[2], 3);
        enc.set_input_array(in[5], 4);
        enc.set_input_array(in[6], 5);
        enc.set_bytes(width, 6);
        enc.set_bytes(capacity, 7);
        enc.dispatch_threadgroups(MTL::Size(heads / 4, batch, 1), MTL::Size(32, 1, 1));

        // Split small grids to expose more parallel work. Once enough pages
        // are live, use a whole page per group to reduce traffic to scratch.
        const int groups = batch * (heads / 4) * width;
        const int splits = groups < 64 ? 4 : (groups < 128 ? 2 : 1);
        const int parts = width * splits;
        // 128 FP32 features + max and mass, padded to a float4 boundary.
        mx::array tmp({batch, heads, parts, 132}, mx::float32, nullptr, {});
        tmp.set_data(mx::allocator::malloc(tmp.nbytes()));
        enc.add_temporary(tmp);
        enc.set_compute_pipeline_state(d.get_kernel("batch_partial", lib));
        enc.set_input_array(in[0], 0);
        enc.set_input_array(out[1], 1);
        enc.set_input_array(out[2], 2);
        enc.set_input_array(in[5], 3);
        enc.set_input_array(in[6], 4);
        enc.set_output_array(tmp, 5);
        enc.set_bytes(capacity, 6);
        enc.set_bytes(splits, 7);
        enc.dispatch_threadgroups(MTL::Size(parts, heads / 4, batch), MTL::Size(128, 1, 1));

        enc.set_compute_pipeline_state(d.get_kernel("batch_merge", lib));
        enc.set_input_array(tmp, 0);
        enc.set_output_array(out[0], 1);
        enc.set_bytes(parts, 2);
        enc.dispatch_threadgroups(MTL::Size(batch * heads, 1, 1), MTL::Size(32, 1, 1));
    }
};

Arrays decode(const mx::array& q, const mx::array& k, const mx::array& v,
              const mx::array& keys, const mx::array& values,
              const mx::array& table, const mx::array& lengths) {
    if (q.ndim() != 4 || k.ndim() != 4 || keys.ndim() != 4 || table.ndim() != 2 ||
        lengths.ndim() != 1 || q.dtype() != mx::bfloat16 || k.dtype() != q.dtype() ||
        v.dtype() != q.dtype() || keys.dtype() != q.dtype() || values.dtype() != q.dtype() ||
        table.dtype() != mx::int32 || lengths.dtype() != mx::int32 ||
        q.shape(0) <= 0 || q.shape(1) != 1 || q.shape(2) <= 0 || q.shape(3) != 128 ||
        k.shape(0) != q.shape(0) || k.shape(1) != 1 || k.shape(2) * 4 != q.shape(2) ||
        k.shape(3) != 128 || v.shape() != k.shape() || keys.shape() != values.shape() ||
        keys.shape(0) <= 0 || keys.shape(1) != k.shape(2) ||
        keys.shape(2) != 128 || keys.shape(3) != 128 ||
        table.shape(0) != q.shape(0) || table.shape(1) <= 0 || table.shape(1) > keys.shape(0) ||
        lengths.shape(0) != q.shape(0)) {
        throw std::invalid_argument("Expected BF16 GQA4 decode, D=128, 128-token pages");
    }
    return mx::array::make_arrays(
        {q.shape(), keys.shape(), values.shape()}, {q.dtype(), keys.dtype(), values.dtype()},
        std::make_shared<BatchDecode>(), {q, k, v, keys, values, table, lengths});
}
}  // namespace

void bind_batch(nanobind::module_& m) { m.def("decode", &decode); }
