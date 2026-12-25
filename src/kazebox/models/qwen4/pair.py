"""Groups of two or four G64 decode rows share one read of each dense weight."""

import mlx.core as mx

SUPPORTED = mx.metal.is_available() and mx.device_info()["architecture"] == "applegpu_g17g"

_kernel = mx.fast.metal_kernel(
    name="kazebox_vector_g64",
    input_names=["x", "w", "s", "b"],
    output_names=["y"],
    source="""
        constexpr uint V = BITS == 4 ? 16 : 8;
        constexpr uint R = 2;
        const uint out0 = (thread_position_in_grid.x / 32) * R;
        const uint lane = thread_index_in_simdgroup;
        const uint K = x_shape[2], N = w_shape[0];
        using Vec = metal::vec<float, WIDTH>;
        const uint first = thread_position_in_grid.z * WIDTH;
        const uint rows = x_shape[0] - first;
        // Each lane owns the same K slice for all rows. Keep separate
        // accumulators so the single-vector reduction order stays intact.
        Vec acc[R] = {};
        for (uint base = V * lane; base < K; base += V * 32) {
            Vec a[V], total(0);
            for (uint j = 0; j < V; ++j)
                for (uint i = 0; i < WIDTH; ++i)
                    a[j][i] = i < rows ? float(x[(first+i)*K + base + j]) : 0;
            for (uint j = 0; j < V; j += 4)
                total += a[j] + a[j+1] + a[j+2] + a[j+3];
            for (uint r = 0; r < R; ++r) {
                uint offset = (out0 + r) * K + base;
                uint g = offset / 64;
                device const uchar* p = reinterpret_cast<device const uchar*>(w) + offset / 8 * BITS;
                Vec q(0);
                if constexpr (BITS == 4) {
                    for (uint j = 0; j < V; j += 4) {
                        uint word = reinterpret_cast<device const ushort*>(p)[j/4];
                        q += a[j] * float(word & 15u) + a[j+1] * float((word >> 4) & 15u)
                            + a[j+2] * float((word >> 8) & 15u) + a[j+3] * float(word >> 12);
                    }
                } else if constexpr (BITS == 6) {
                    for (uint j = 0; j < V; j += 4) {
                        uint u = p[3*j/4], v = p[3*j/4+1], z = p[3*j/4+2];
                        q += a[j] * float(u & 63u);
                        q += a[j+1] * float(u >> 6);
                        q += a[j+1] * float((v & 15u) << 2);
                        q += a[j+2] * float(v >> 4);
                        q += a[j+2] * float((z & 3u) << 4);
                        q += a[j+3] * float(z >> 2);
                    }
                } else {
                    for (uint j = 0; j < V; ++j) q += float(p[j]) * a[j];
                }
                acc[r] += float(s[g]) * q + float(b[g]) * total;
            }
        }
        for (uint r = 0; r < R; ++r) {
            Vec z = simd_sum(acc[r]);
            if (!lane) {
                for (uint i = 0; i < WIDTH; ++i)
                    if (i < rows) y[(first+i)*N + out0 + r] = T(z[i]);
            }
        }
    """,
)


def project(w, x):
    n = w.packed.shape[0]
    rows = x.shape[0]
    width = 2 if rows == 2 else 4
    return _kernel(
        inputs=[x, w.packed, w.scales, w.biases],
        template=[("T", x.dtype), ("BITS", w.bits), ("WIDTH", width)],
        grid=(n * 16, 1, (rows + width - 1) // width),
        threadgroup=(64, 1, 1),
        output_dtypes=[x.dtype],
        output_shapes=[(rows, 1, n)],
    )[0]
