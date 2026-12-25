"""Gated DeltaNet: a causal depthwise convolution followed by a recurrent matrix."""

from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn

from .verify import verifying


class DeltaState(NamedTuple):
    window: mx.array  # [B, 3, 8192] before the convolution
    matrix: mx.array  # [B, 32, 128, 128] in FP32


@mx.compile
def gates(a_log, bias, a, b):
    decay = mx.exp(-mx.exp(a_log.astype(mx.float32)) * nn.softplus(a + bias))
    return decay, mx.sigmoid(b)


def normalize(x):
    return x * mx.rsqrt(mx.sum(mx.square(x), axis=-1, keepdims=True) + 1e-6)


@mx.compile
def _last_conv(inputs, weights):
    output = mx.sum(inputs.astype(mx.float32) * weights[:, :, 0].T.astype(mx.float32), axis=1)
    return output[:, None].astype(inputs.dtype)


# One SIMD group owns one value channel. Each lane keeps four columns of
# the row in registers and advances them through the tokens in causal order.
_scan = mx.fast.metal_kernel(
    name="kazebox_delta_128",
    input_names=["q", "k", "v", "decay", "beta", "initial"],
    output_names=["result", "updated"],
    source="""
        const uint d = thread_position_in_grid.y;
        const uint h = thread_position_in_grid.z;
        const uint lane4 = thread_position_in_grid.x * 4;
        const uint base = (h * 128 + d) * 128 + lane4;
        const uint steps = q_shape[1];
        float4 row = *reinterpret_cast<device const float4*>(initial + base);
        for (uint t = 0; t < steps; ++t) {
            const uint vh = (h / 32 * steps + t) * 32 + h % 32;
            const uint offset = (vh / 2) * 128 + lane4;
            const float4 key = float4(*reinterpret_cast<device const metal::vec<T, 4>*>(k + offset));
            const float4 query = float4(*reinterpret_cast<device const metal::vec<T, 4>*>(q + offset));
            row *= decay[vh];
            float estimate = 0;
            for (uint j = 0; j < 4; ++j) estimate += row[j] * key[j];
            const float error = (float(v[vh * 128 + d]) - simd_sum(estimate)) * float(beta[vh]);
            row += key * error;
            float readout = 0;
            for (uint j = 0; j < 4; ++j) readout += row[j] * query[j];
            const float value = simd_sum(readout);
            if (lane4 == 0) result[vh * 128 + d] = T(value);
            if constexpr (KEEP)
                *reinterpret_cast<device float4*>(updated + t * 32 * 128 * 128 + base) = row;
        }
        if constexpr (!KEEP) *reinterpret_cast<device float4*>(updated + base) = row;
    """,
)


def scan(q, k, v, decay, beta, matrix, *, keep=False):
    batch = v.shape[0]
    if keep and batch != 1:
        raise ValueError("DeltaNet verification requires a single session")
    if matrix is None:
        matrix = mx.zeros((batch, 32, 128, 128), mx.float32)
    return _scan(
        inputs=[q, k, v, decay, beta, matrix],
        template=[("T", q.dtype), ("KEEP", keep)],
        grid=(32, 128, batch * 32),
        threadgroup=(32, 4, 1),
        output_shapes=[v.shape, (v.shape[1], *matrix.shape) if keep else matrix.shape],
        output_dtypes=[v.dtype, mx.float32],
    )


class DeltaNet:
    def __init__(self, reader):
        self.qkv = reader.matrix("in_proj_qkv", 8192, 2048)
        self.z = reader.matrix("in_proj_z", 4096, 2048)
        self.a = reader.matrix("in_proj_a", 32, 2048)
        self.b = reader.matrix("in_proj_b", 32, 2048)
        self.a_log = reader.take("A_log", (32,))
        self.bias = reader.take("dt_bias", (32,))
        self.conv = reader.take("conv1d.weight", (8192, 4, 1))
        self.norm = reader.take("norm.weight", (128,))
        self.output = reader.matrix("out_proj", 2048, 4096)

    def __call__(self, x, previous):
        batch, length, _ = x.shape
        window, memory = previous or (mx.zeros((batch, 3, 8192), x.dtype), None)
        inputs = mx.concatenate([window, self.qkv(x)], axis=1)
        mixed = (
            _last_conv(inputs, self.conv)
            if length == 1
            else mx.conv1d(inputs, self.conv, groups=8192)
        )
        heads = nn.silu(mixed).reshape(batch, length, 64, 128)
        q, k, v = mx.split(heads, [16, 32], axis=2)
        decay, beta = gates(self.a_log, self.bias, self.a.rows(x), self.b.rows(x))
        positions = verifying.get()
        y, memory = scan(
            normalize(q) * 128**-0.5,
            normalize(k),
            v,
            decay,
            beta,
            memory,
            keep=positions is not None,
        )
        if positions is not None:
            positions.layers.append(
                [
                    DeltaState(mx.contiguous(inputs[:, j + 1 : j + 4]), memory[j])
                    for j in range(length)
                ]
            )
            memory = memory[-1]
        normed = mx.fast.rms_norm(y, self.norm, 1e-6).astype(mx.float32)
        gate = mx.sigmoid(self.z(x).reshape(y.shape).astype(mx.float32))
        out = self.output((normed * gate).astype(x.dtype).reshape(batch, length, -1))
        return out, DeltaState(mx.contiguous(inputs[:, -3:]), memory)
