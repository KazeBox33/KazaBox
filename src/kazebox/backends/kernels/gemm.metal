// One threadgroup expands just one tile of the RHS at a time. The LHS stays in device memory.
using namespace mpp::tensor_ops;
constexpr int tile_n = 64, tile_k = 64, pitch = tile_k + 8;
alignas(16) threadgroup bfloat stage[tile_n * pitch];
const int tid = thread_index_in_threadgroup;
const int m = x_shape[0], k = x_shape[1], n = packed_shape[0];
int tile_y = threadgroup_position_in_grid.y;
int tile_x = threadgroup_position_in_grid.x;
// Schedule consecutive token tiles against the same RHS. The incomplete last
// stripe keeps its original coordinates, so each output tile has one writer.
if ((tile_y / 8 + 1) * 8 * ROWS <= m) {
    const int local = (tile_y % 8) * (n / tile_n) + tile_x;
    tile_x = local / 8;
    tile_y = (tile_y / 8) * 8 + local % 8;
}
const int row = tile_y * ROWS;
const int column = tile_x * tile_n;

// MPP's operand traits require an unqualified scalar. The device input stays read-only.
tensor<device bfloat, dextents<int, 2>, tensor_inline> input(
    const_cast<device bfloat*>(x), dextents<int, 2>(k, m));
tensor<threadgroup bfloat, extents<int, tile_k, tile_n>, tensor_inline> rhs(
    stage, extents<int, tile_k, tile_n>(), array<int, 2>{1, pitch});
constexpr auto plan = matmul2d_descriptor(
    ROWS, tile_n, tile_k, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<plan, execution_simdgroups<4>> mma;
using Left = decltype(input.slice<tile_k, ROWS>(0, 0));
auto sum = mma.template get_destination_cooperative_tensor<Left, decltype(rhs), float>();
for (uint i = 0; i < sum.get_capacity(); ++i) sum[i] = 0;

const int local_channel = tid / 2;
const int offset = (tid & 1) * 32;
const int origin = (column + local_channel) * k + offset;
auto dst = reinterpret_cast<threadgroup bfloat4*>(stage + local_channel * pitch + offset);
constexpr uint4 shift = uint4(0, 4, 8, 12);
for (int begin = 0; begin < k; begin += tile_k) {
    const int base = origin + begin;
    const uint4 packed_row = *reinterpret_cast<const device uint4*>(packed + base / 8);
    const float4 scale = float4(float(scales[base / 128]));
    const float4 bias = float4(float(biases[base / 128]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint p = 0; p < 4; ++p) {
        const uint4 word = uint4(packed_row[p]);
        dst[2*p] = bfloat4(fma(float4((word >> shift) & 15u), scale, bias));
        dst[2*p + 1] = bfloat4(fma(float4((word >> (shift + 16u)) & 15u), scale, bias));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row + ROWS > m) {
        auto tail = input.slice(begin, row);
        mma.run(tail, rhs, sum);
    } else {
        auto tile = input.slice<tile_k, ROWS>(begin, row);
        mma.run(tile, rhs, sum);
    }
}
for (uint i = 0; i < sum.get_capacity(); ++i) {
    auto coord = sum.get_multidimensional_index(i);
    const int y = row + coord[1];
    if (y < m) out[y * n + column + coord[0]] = bfloat(sum[i]);
}
