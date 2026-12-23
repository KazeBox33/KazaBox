// One lane decodes the eight embedding channels stored in one word.
const uint pack = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint src = ids[row] * uint(packed_shape[1]) + pack;
const float scale = float(scales[src / 16]);
const float bias = float(biases[src / 16]);
const uint bits = packed[src];
const uint dst = (row * uint(packed_shape[1]) + pack) * 8;
for (uint i = 0; i < 8; ++i) {
    out[dst + i] = bfloat(fma(float((bits >> (4 * i)) & 15u), scale, bias));
}
