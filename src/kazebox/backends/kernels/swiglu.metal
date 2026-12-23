const uint i = thread_position_in_grid.x;
const bfloat4 g = reinterpret_cast<const device bfloat4*>(gate)[i];
const bfloat4 u = reinterpret_cast<const device bfloat4*>(up)[i];
// Evaluate the smaller tail once. Keep the BF16 boundaries of the model's sigmoid.
const bfloat4 one = bfloat4(bfloat(1.0f));
const bfloat4 tail = one / (one + bfloat4(metal::exp(metal::abs(float4(g)))));
const bfloat4 sigma = select(tail, one - tail, float4(g) >= 0.0f);
reinterpret_cast<device bfloat4*>(out)[i] = g * sigma * u;
