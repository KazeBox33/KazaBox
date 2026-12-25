"""Reference operators for our own forward pass. No mlx_lm import in the runtime."""

from functools import partial

import mlx.core as mx

from kazebox.models.weights import BITS, GROUP, W4


@partial(mx.compile, shapeless=True)
def swiglu(gate, up):
    return (gate * mx.sigmoid(gate)) * up


class MLXOps:
    name = "mlx"
    uses_paged_cache = False

    def embed(self, tokens, w: W4):
        return mx.dequantize(
            w.packed[tokens], w.scales[tokens], w.biases[tokens], group_size=GROUP, bits=BITS
        )

    def linear(self, x, w: W4):
        return mx.quantized_matmul(
            x, w.packed, w.scales, w.biases, transpose=True, group_size=GROUP, bits=BITS
        )

    def rms(self, x, scale, eps):
        return mx.fast.rms_norm(x, scale, eps)

    def rope(self, x, position, theta):
        # Qwen rotates the two halves of each head, not adjacent channels.
        rotated = mx.fast.rope(
            x.swapaxes(-3, -2),
            x.shape[-1],
            traditional=False,
            base=theta,
            scale=1.0,
            offset=position,
        )
        return rotated.swapaxes(-3, -2)

    def batch_attention(self, q, k, v, mask):
        out = mx.fast.scaled_dot_product_attention(
            q.swapaxes(1, 2), k, v, scale=q.shape[-1] ** -0.5, mask=mask
        )
        # Idle rows do not have a softmax denominator.
        return mx.where(mx.any(mask, axis=-1, keepdims=True), out, 0).swapaxes(1, 2)

    def activate(self, gate, up):
        return swiglu(gate, up)

    def attention(self, q, k, v):
        # The public layout is [tokens, heads, dim]; only SDPA needs [batch, heads, tokens, dim].
        args = [t.transpose(1, 0, 2)[None] for t in (q, k, v)]
        out = mx.fast.scaled_dot_product_attention(
            *args, scale=q.shape[-1] ** -0.5, mask="causal" if q.shape[0] > 1 else None
        )
        return out[0].transpose(1, 0, 2)

    def paged(self, q, layer, state, end):
        k, v = state.dense(layer, end)
        return self.attention(q, k, v)
