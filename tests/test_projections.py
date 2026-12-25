import mlx.core as mx
import pytest

from kazebox.backends.metal import MetalOps
from kazebox.kv_cache import PackedKvCache
from kazebox.models.qwen3 import Qwen3


@pytest.mark.parametrize("mode", ["decode", "all"])
def test_projection_views_match_original_w4(mini, mini_dir, mode):
    model = Qwen3.load(mini_dir, MetalOps(), projections=mode)
    for fused, separate in zip(model.weights.blocks, mini.weights.blocks, strict=True):
        for field in ("q", "k", "v", "gate", "up"):
            for tensor in ("packed", "scales", "biases"):
                lhs = getattr(getattr(fused, field), tensor)
                rhs = getattr(getattr(separate, field), tensor)
                assert mx.array_equal(lhs, rhs).item()


@pytest.mark.parametrize("mode", ["decode", "all"])
@pytest.mark.parametrize("n", [1, 8, 9, 128, 129])
def test_fused_logits_and_layer_dispatch_counts(mini, mini_dir, n, mode):
    model = Qwen3.load(mini_dir, MetalOps(), projections=mode)
    separate = Qwen3(mini.weights, MetalOps())
    ids = list(range(n))
    expected = separate.forward(ids)
    actual = model.forward(ids)
    assert mx.array_equal(actual, expected).item()
    count = sum(model.ops.calls[k] for k in ("gemv", "gemm", "gemm_g128"))
    per_layer = 4 if mode == "all" or n == 1 else 7
    assert count == per_layer * model.shape.layers + 1


def test_packed_prefill_is_not_a_decode(mini_dir):
    model = Qwen3.load(mini_dir, MetalOps(), projections="decode")
    with model.create_kv_cache() as a, model.create_kv_cache() as b:
        out = model.forward_batch([[4], [6] * 128], PackedKvCache([a, b]))
        mx.eval(out)
        calls = model.ops.calls
        assert calls["gemm_g128"] + calls["gemm"] == 7 * model.shape.layers
