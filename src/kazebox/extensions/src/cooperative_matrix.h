#pragma once
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

namespace tiny_llm {
using namespace metal;

// A 128-thread group covers a 32x32 tile: each thread loads eight neighbors.
template <typename T>
struct CooperativeTileLoader {
    struct alignas(sizeof(T)) Chunk { uchar bytes[8 * sizeof(T)]; };

    static void load(threadgroup T* tile, device const T* a, uint row0,
                     uint rows, uint width, uint start, ushort tid) {
        uint row = row0 + tid / 4; // 一行 32 个 ， 每个线程搬8个 ， 4个 线程合作搬一行
        uint col = (tid % 4) * 8;
        threadgroup T* dst = tile + tid * 8;
        if (rows - row0 >= 32) {
            device const T* src = a + size_t(row) * width + start + col;
            *reinterpret_cast<threadgroup Chunk*>(dst) = *reinterpret_cast<device const Chunk*>(src);
        } else if (row < rows) {
            device const T* src = a + size_t(row) * width + start + col;
            for (ushort j = 0; j < 8; ++j) dst[j] = src[j];
        } else {
            for (ushort j = 0; j < 8; ++j) dst[j] = T(0);
        }
    }

    static void unpack(threadgroup T* tile, device const uint* packed,
                       device const T* scales, device const T* biases,
                       uint col0, uint cols, uint width, uint start, ushort tid) {
        uint col = col0 + tid / 4; // 一样，每个线程搬8个，4个线程合作搬一行
        threadgroup T* dst = tile + tid * 8;
        if (col >= cols) {
            for (ushort j = 0; j < 8; ++j) dst[j] = T(0);
            return;
        }
        size_t g = size_t(col) * (width / 128) + start / 128; // g 对应scale的下标
        uint word = packed[size_t(col) * (width / 8) + start / 8 + tid % 4]; // 8个压成一个 word
        float scale = float(scales[g]), bias = float(biases[g]);
        for (ushort j = 0; j < 8; ++j) {
            dst[j] = T(float(word & 15u) * scale + bias);
            word >>= 4;
        }
    }
};

template <typename T>
struct CooperativeBlockMMA {
    simdgroup_float8x8 sums[2][2];
    ushort row0, col0;

    CooperativeBlockMMA(ushort group) thread
        : row0((group / 2) * 16), col0((group % 2) * 16) {
        for (ushort r = 0; r < 2; ++r)
            for (ushort c = 0; c < 2; ++c)
                sums[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    void add(threadgroup const T* a, threadgroup const T* w) thread {
        for (ushort k = 0; k < 32; k += 8) {
            simdgroup_matrix<T, 8, 8> left[2], right[2];
            for (ushort i = 0; i < 2; ++i) { // 两个左片段和两个右片段，共同更新 16×16 输出块
                simdgroup_load(left[i], a + (row0 + 8 * i) * 32 + k, 32); // 32 是步长，也就算a的col数量
                // W lives in [output, feature] order; load the fragment as W^T.
                simdgroup_load(right[i], w + (col0 + 8 * i) * 32 + k, 32, ulong2(0), true); // 转置后是（输入特征，输出通道）
            }
            for (ushort r = 0; r < 2; ++r)
                for (ushort c = 0; c < 2; ++c)
                    simdgroup_multiply_accumulate(sums[r][c], left[r], right[c], sums[r][c]); // sums[r][c] = left[r] @ right[c] + sums[r][c]
        }
    }

    void store(device T* out, uint row_base, uint col_base,
               uint rows, uint cols, ushort lane) thread { // 每个线程最多写 8 个有效值，从 FP32 转成 BF16
        // Apple 8x8 fragments give each lane two adjacent output elements.
        // dy = 4 × b4 + 块内行号(b2 b1)  dx = 4 × b3 + 2 × b0
        uint y = row_base + row0 + ((lane >> 1) & 3) + ((lane >> 2) & 4); // 块内行号 + 块x4
        uint x = col_base + col0 + (lane & 1) * 2 + ((lane >> 1) & 4);
        for (ushort r = 0; r < 2; ++r) {
            uint row = y + r * 8;
            if (row >= rows) continue;
            for (ushort c = 0; c < 2; ++c) {
                uint col = x + c * 8;
                for (ushort j = 0; j < 2; ++j)
                    if (col + j < cols)
                        out[size_t(row) * cols + col + j] = T(sums[r][c].thread_elements()[j]);
            }
        }
    }
};
} // namespace tiny_llm
