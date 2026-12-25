"""Read ONLY the pinned Qwen4 native prediction head and its 2 KiB E8P codebook."""

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .blocks import swiglu

HEAD = "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"
COMPACT = "Qwen4-35B-A3B-Compact.strata"
HEAD_SHA = "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"
BOOK_SHA = "1f2e5c30879809a6e99f54cd71da19459bafd6785b4ccf15c6e1cce0c0e65fbe"


@dataclass(frozen=True)
class Linear:
    weight: mx.array

    def __call__(self, x):
        return x @ self.weight.T

    rows = __call__


@dataclass(frozen=True)
class HeadReader:
    tensors: dict
    prefix: str = "mtp."

    def child(self, name):
        return HeadReader(self.tensors, self.prefix + name + ".")

    def take(self, name, shape):
        key = self.prefix + name
        value = self.tensors.pop(key)
        if value.shape != shape:
            raise ValueError(f"Expected MTP {key} {shape}")
        return value

    def matrix(self, name, rows, columns):
        return Linear(self.take(name + ".weight", (rows, columns)))


def load_weights(directory):
    """No checkpoint discovery, runtime conversion, imports from Strata, or network access."""
    import zstandard

    path = Path(directory) / HEAD
    if path.stat().st_size != 375226368:
        raise ValueError("Expected the pinned Qwen4 MTP head")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != HEAD_SHA:
        raise ValueError("Unexpected Qwen4 MTP head digest")
    with (path.parent / COMPACT).open("rb") as f:
        f.seek(16384)
        book = f.read(2048)
    if hashlib.sha256(book).hexdigest() != BOOK_SHA:
        raise ValueError("Unexpected Qwen4 E8P codebook")

    def section(index):
        start, length = struct.unpack_from("<QQ", blob, 32 + index * 64)
        return memoryview(blob)[start : start + length]

    manifest = json.loads(zstandard.ZstdDecompressor().decompressobj().decompress(section(0)))
    trunk = section(1)
    tensors = {}
    for spec in manifest["trunk_tensors"]:
        dtype = {"F32": np.float32, "BF16": np.uint16}[spec["format"]]
        shape = tuple(spec["shape"])
        data = np.frombuffer(trunk, dtype, count=int(np.prod(shape)), offset=spec["offset"])
        value = mx.array(data.reshape(shape))
        tensors[spec["name"]] = value.view(mx.bfloat16) if dtype == np.uint16 else value
    directory = section(3)
    payload = section(4)
    offsets = []
    for i in range(256):
        expert, gu, dn, base, down = struct.unpack_from("<HBB4xQ4xI", directory, 32 * i)
        block = {7: 70, 3: 102}[gu]
        if (
            expert != i
            or dn != 3
            or down != 8192 * block
            or base + down + 4096 * 102 > len(payload)
        ):
            raise ValueError("Unexpected MTP expert encoding")
        offsets.append((base, base + down, block))
    experts = PackedExperts(
        mx.array(np.frombuffer(payload, np.uint8)),
        mx.array(offsets, mx.uint32),
        mx.array(np.frombuffer(book, np.uint8)),
    )
    mx.eval(tensors, experts.weights, experts.offsets, experts.book)
    return HeadReader(tensors), experts


_dot = mx.fast.metal_kernel(
    name="kazebox_mtp_experts",
    input_names=["x", "ids", "w", "offsets", "book"],
    output_names=["y"],
    source="""
        // One lane decodes eight neighbours, one SIMD reduces 256 weights.
        const uint lane = thread_index_in_simdgroup;
        const uint row = thread_position_in_grid.x / 32;
        const uint route = thread_position_in_grid.y;
        const uint e = ids[route];
        constexpr uint blocks = DOWN ? 2 : 8;
        constexpr uint channels = DOWN ? 2048 : 1024;
        if (e >= uint(offsets_shape[0])) {
            if (!lane) y[route*channels+row] = 0;
            return;
        }
        const uint stride = DOWN ? 102u : offsets[e*3+2];
        const uint base = offsets[e*3+uint(DOWN)] + row*blocks*stride;
        const uint input = (DOWN ? route : 0u)*512 + lane*8;
        float acc = 0;
        for (uint block = 0; block < blocks; ++block) {
            device const uchar* p = w+base+block*stride;
            const float scale = float(*reinterpret_cast<device const half*>(p))
                              * (float(p[2+lane/8]) / 255.f);
            device const float* a = x+input+block*256;
            const uint pair = uint(p[6+lane*2]) | (uint(p[7+lane*2])<<8);
            float partial = 0;
            if (stride == 70) {
                // S2_E8P: one magnitude vector and one sign mask per lane.
                const uint start = (pair&255u)*8;
                for (uint j=0; j<8; ++j) {
                    float m = float(book[start+j]);
                    partial += a[j] * (((pair>>(8+j))&1u) ? -m : m);
                }
            } else {
                // S3_K: separate planes for the low two bits and the high bit.
                const uint high = p[70+lane];
                for (uint j=0; j<8; ++j) {
                    uint q = ((pair>>(2*j))&3u) | (((high>>j)&1u)<<2);
                    partial += a[j] * (float(q)-3.5f);
                }
            }
            acc += scale * partial;
        }
        acc = simd_sum(acc);
        if (!lane) y[route*channels+row] = acc;
    """,
)


@dataclass(frozen=True)
class PackedExperts:
    weights: mx.array
    offsets: mx.array
    book: mx.array

    def project(self, x, ids, *, down=False):
        channels = 2048 if down else 1024
        if ids.shape != (1, 1, 8) or ids.dtype != mx.uint32 or x.size != (4096 if down else 2048):
            raise ValueError("MTP projects one token with eight routed experts")
        # Only routed projections use the rotated domain, in 128-feature blocks.
        rotated = mx.hadamard_transform(x.astype(mx.float32).reshape(-1, 128))
        return _dot(
            inputs=[rotated, ids, self.weights, self.offsets, self.book],
            template=[("DOWN", down)],
            grid=(32 * channels, 8, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 1, 8, channels)],
            output_dtypes=[mx.float32],
        )[0]

    def __call__(self, x, ids):
        gate, up = mx.split(self.project(x, ids), 2, axis=-1)
        return self.project(swiglu(gate, up), ids, down=True)
