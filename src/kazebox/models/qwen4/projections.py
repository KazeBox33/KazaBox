"""Affine G64 vector reductions: route to a compact bank, or share dense rows."""

import mlx.core as mx

from . import sparse

# Keep the pinned MLX reference available for other devices and for paired trials.
ROUTED = sparse.SUPPORTED
DENSE = sparse.SUPPORTED

_pack = mx.fast.metal_kernel(
    name="kazebox_route_packets",
    input_names=["sorted_ids"],
    output_names=["packets"],
    source="""
        const uint i = thread_position_in_grid.x;
        const uint expert = sorted_ids[i];
        if (expert >= EXPERTS || (i && expert == sorted_ids[i-1])) return;
        // Each earlier run can waste at most WIDTH-1 positions. This maps
        // starts to disjoint ranges without an atomic counter or a CPU wait.
        uint p = SMALL ? i : (i + expert * (WIDTH - 1)) / WIDTH;
        uint end = i+1;
        while (end < uint(sorted_ids_shape[0]) && sorted_ids[end] == expert) ++end;
        for (uint j = i; j < end; j += WIDTH, ++p) {
            packets[2*p] = j;
            packets[2*p+1] = min(end-j, uint(WIDTH));
        }
    """,
)


def _packets(ids, count, width):
    order = mx.argsort(ids.flatten())
    selected = ids.flatten()[order]
    cap = min(ids.size, (ids.size + count * (width - 1)) // width)
    spans = _pack(
        inputs=[selected],
        template=[("WIDTH", width), ("EXPERTS", count), ("SMALL", cap == ids.size)],
        grid=(ids.size, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(cap, 2)],
        output_dtypes=[mx.uint32],
        init_value=0,
    )[0]
    return selected, order, spans


_vectors = mx.fast.metal_kernel(
    name="kazebox_routed_g64",
    input_names=["x", "ids", "order", "spans", "w", "s", "b", "wu", "su", "bu"],
    output_names=["y"],
    source="""
        constexpr uint V = BITS <= 4 && !SHORT_K ? 16 : 8;
        constexpr uint P = FUSE ? 2 : 1;
        using Vec = metal::vec<float, WIDTH>;
        const uint col = (thread_position_in_grid.x / 32) * R;
        const uint lane = thread_index_in_simdgroup;
        const uint packet = thread_position_in_grid.y;
        const uint first = SORTED ? uint(spans[2*packet]) : packet * WIDTH;
        const uint K = x_shape[1], N = w_shape[1], rows = x_shape[0] * FAN;
        const uint valid = SORTED ? uint(spans[2*packet+1]) : min(rows-first,uint(WIDTH));
        if (!valid) return;
        const uint expert = DENSE ? 0 : uint(ids[first]);
        if (expert >= uint(w_shape[0])) return;
        const uint output = expert * N + col;
        uint input[WIDTH];
        for (uint i = 0; i < WIDTH; ++i) {
            uint row = first + min(i, valid-1);
            input[i] = (SORTED && FUSE ? uint(order[row]) : row) / FAN * K;
        }
        Vec acc[P][R] = {};
        for (uint offset = V * lane; offset < K; offset += V * 32) {
            Vec a[V], total(0);
            for (uint j = 0; j < V; ++j) {
                for (uint i = 0; i < WIDTH; ++i)
                    a[j][i] = float(x[input[i]+offset+j]);
            }
            if constexpr (BITS == 3) {
                for (uint j = 0; j < V; j += 8)
                    total += a[j]+a[j+1]+a[j+2]+a[j+3]+a[j+4]+a[j+5]+a[j+6]+a[j+7];
            } else if constexpr (BITS == 8) {
                for (uint j = 0; j < V; ++j) total += a[j];
            } else {
                for (uint j = 0; j < V; j += 4)
                    total += a[j] + a[j+1] + a[j+2] + a[j+3];
            }
            if constexpr (BITS == 2 || BITS == 4) {
                for (uint j = 0; j < V; ++j)
                    a[j] *= 1.f / float(1u << (BITS*(j%4)));
            }
            for (uint p = 0; p < P; ++p) {
                device const uchar* data = reinterpret_cast<device const uchar*>(p ? wu : w);
                device const T* scale = p ? su : s;
                device const T* bias = p ? bu : b;
                for (uint r = 0; r < R; ++r) {
                    uint base = (output+r)*K + offset;
                    device const uchar* codes = data + (base/8)*BITS;
                    Vec q(0);
                    if constexpr (BITS == 2 || BITS == 4) {
                        constexpr uint mask = (1u<<BITS)-1;
                        for (uint j = 0; j < V; j += 4) {
                            uint z = BITS == 2 ? uint(codes[j/4])
                                : uint(reinterpret_cast<device const ushort*>(codes)[j/4]);
                            q += a[j]*float(z & mask) + a[j+1]*float(z&(mask<<BITS))
                               + a[j+2]*float(z&(mask<<(2*BITS))) + a[j+3]*float(z&(mask<<(3*BITS)));
                        }
                    } else if constexpr (BITS == 3) {
                        for (uint j = 0; j < V; j += 8) {
                            // Keep split codes split: combining them changes FP32 rounding.
                            uint u = codes[3*j/8], v = codes[3*j/8+1], z = codes[3*j/8+2];
                            q += a[j] * float(u & 7u);
                            q += a[j+1] * float((u>>3)&7u);
                            q += a[j+2] * float(u>>6);
                            q += a[j+2] * float((v&1u)<<2);
                            q += a[j+3] * float((v>>1)&7u);
                            q += a[j+4] * float((v>>4)&7u);
                            q += a[j+5] * float(v>>7);
                            q += a[j+5] * float((z&3u)<<1);
                            q += a[j+6] * float((z>>2)&7u);
                            q += a[j+7] * float(z>>5);
                        }
                    } else if constexpr (BITS == 6) {
                        for (uint j = 0; j < V; j += 4) {
                            uint u = codes[3*j/4], v = codes[3*j/4+1], z = codes[3*j/4+2];
                            q += a[j] * float(u & 63u);
                            q += a[j+1] * float(u >> 6);
                            q += a[j+1] * float((v & 15u) << 2);
                            q += a[j+2] * float(v >> 4);
                            q += a[j+2] * float((z & 3u) << 4);
                            q += a[j+3] * float(z >> 2);
                        }
                    } else {
                        for (uint j = 0; j < V; ++j) q += a[j] * float(codes[j]);
                    }
                    acc[p][r] += float(scale[base/64])*q + float(bias[base/64])*total;
                }
            }
        }
        for (uint r = 0; r < R; ++r) {
            for (uint i = 0; i < WIDTH; ++i) {
                T gate = T(simd_sum(acc[0][r][i]));
                T value = gate;
                if constexpr (FUSE) {
                    T up = T(simd_sum(acc[1][r][i]));
                    T t = T(1) / (T(1) + T(metal::precise::exp(abs(gate))));
                    T g = gate < T(0) ? t : T(1)-t;
                    value = T(gate*g) * up;
                }
                if (!lane && i < valid) {
                    uint row = SORTED && !FUSE ? uint(order[first+i]) : first+i;
                    y[row*N+col+r] = value;
                }
            }
        }
    """,
)


def supports(w, x, *, routed=False, width=None):
    if w.packed.ndim != (3 if routed else 2):
        return False
    k = x.shape[-1] if width is None else width
    n = w.packed.shape[-2]
    return (
        x.dtype == w.scales.dtype == w.biases.dtype == mx.bfloat16
        and w.packed.dtype == mx.uint32
        and w.bits in ((2, 3, 4) if routed else (4, 6, 8))
        and (k % 512 == 0 or (not routed and k == 256 and w.bits in (4, 8)))
        and k > 0
        and n % 8 == 0
        and n > 0
        and w.packed.shape[-1] * 32 == k * w.bits
        and w.scales.shape == w.biases.shape == (*w.packed.shape[:-1], k // 64)
    )


def _supported_bank(x, ids, gate, up, down):
    return (
        ids.dtype in (mx.uint32, mx.int32)
        and ids.shape[:-1] == x.shape[:-1]
        and ids.size > 0
        and supports(gate, x, routed=True)
        and supports(up, x, routed=True)
        and supports(down, x, routed=True, width=gate.packed.shape[1])
        and gate.bits == up.bits
        and gate.packed.shape == up.packed.shape
        and gate.packed.shape[0] == down.packed.shape[0]
        and down.packed.shape[1] == x.shape[-1]
    )


def _project(w, x, ids=None, up=None, *, width, fan=1, plan=None):
    """One SIMD owns cols outputs and WIDTH input rows sharing one weight."""
    k = x.shape[-1]
    n = w.packed.shape[-2]
    flat = x.reshape(-1, k)
    dense = ids is None
    num = flat.shape[0] * fan
    cols = 2 if up is not None and width == 1 else 4
    # Wide tiles reuse each loaded activation across more columns. Keep
    # four SIMDs per threadgroup and enough parallelism on short inputs.
    if dense and width == 4 and num >= 16 and n % 64 == 0:
        cols = 16
    elif plan and width == 2 and num >= 1024 and n % 128 == 0:
        cols = 16 if up is not None else 32
    # Metal drops unused pointers at specialization. Reuse an existing array
    # instead of allocating dummy index and weight buffers for the dense path.
    unused = flat if dense else ids
    args = [flat, *(plan or (unused,) * 3)]
    for mat in (w, up or w):
        for a in (mat.packed, mat.scales, mat.biases):
            args.append(a[None] if dense else a)
    return _vectors(
        inputs=args,
        template=[
            ("T", x.dtype),
            ("BITS", w.bits),
            ("R", cols),
            ("WIDTH", width),
            ("FUSE", up is not None),
            ("FAN", fan),
            ("DENSE", dense),
            ("SHORT_K", k == 256),
            ("SORTED", plan is not None),
        ],
        grid=(n // cols * 32, plan[-1].shape[0] if plan else (num + width - 1) // width, 1),
        threadgroup=(128, 1, 1),
        output_dtypes=[x.dtype],
        output_shapes=[(num, n)],
    )[0]


def dense(w, x):
    if not supports(w, x) or not x.size:
        raise ValueError("Expected aligned G64 vectors")
    rows = x.size // x.shape[-1]
    width = 2 if rows == 2 or (x.shape[-1] == 256 and rows < 16) else 4
    return _project(w, x, width=width).reshape(*x.shape[:-1], -1)


def experts(x, ids, matrices, *, width=1):
    """Read only selected rows. Gate, up and SwiGLU stay inside the same SIMD."""
    gate, up, down = matrices
    if width not in (1, 2, 4) or not _supported_bank(x, ids, gate, up, down):
        return None
    plan = _packets(ids, gate.packed.shape[0], width) if width > 1 else None
    hidden = _project(gate, x, ids, up, fan=ids.shape[-1], width=width, plan=plan)
    out = _project(down, hidden, ids, width=width, plan=plan)
    return out.reshape(*ids.shape, x.shape[-1])
