// One thread rotates the matching channels in the two halves of a head.
const uint item = thread_position_in_grid.x;
const uint pair = item % 64;
const uint row = item / 64;
const uint offset = row * 128 + pair;
const uint position = start[0] + row / x_shape[1];
const float angle = float(position) * metal::exp2(-float(pair) * step[0]);
const float c = metal::cos(angle);
const float s = metal::sin(angle);
const float a = float(x[offset]), b = float(x[offset + 64]);
out[offset] = bfloat(a * c - b * s);
out[offset + 64] = bfloat(a * s + b * c);
