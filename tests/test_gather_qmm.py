"""Numerical tests use no model weights. Compare against MLX before any reduction."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from kazebox.models.qwen4 import projections
from kazebox.models.qwen4.blocks import MoE
from kazebox.models.qwen4.weights import Matrix

pytestmark = pytest.mark.skipif(not projections.ROUTED, reason="M5/MLX G64")


def matrix(shape, bits):
    values = (mx.random.normal(shape) * shape[-1] ** -0.5).astype(mx.bfloat16)
    return Matrix(*mx.quantize(values, group_size=64, bits=bits), bits)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize(("tokens", "width"), [(1, 1), (3, 1), (17, 2), (129, 2), (129, 4)])
def test_routed_duplicates_tails_and_topk_order(bits, tokens, width, monkeypatch):
    mx.random.seed(bits * 100 + tokens)
    mats = tuple(matrix((7, 512, 512), b) for b in (bits, bits, 3 if bits == 2 else bits))
    x = mx.random.normal((1, tokens, 512)).astype(mx.bfloat16)
    # A non-contiguous view with repeats, missing expert numbers and a final singleton.
    ids = mx.random.randint(1, 5, (1, tokens, 10)).astype(mx.uint32)
    ids[0, -1, 0] = 6
    ids = ids[..., :8]
    m = SimpleNamespace(k=8, experts=7, tier=None)
    monkeypatch.setattr(projections, "ROUTED", False)
    expected = MoE.routed(m, x, ids, mats)
    actual = projections.experts(x, ids, mats, width=width)
    assert actual.shape == (1, tokens, 8, 512)
    assert mx.array_equal(expected, actual).item()


@pytest.mark.parametrize(("bits", "k"), [(4, 256), (8, 256), (4, 2048), (6, 2048), (8, 8192)])
def test_dense_g64_matches_independent_rows(bits, k, monkeypatch):
    mx.random.seed(k + bits)
    w = matrix((256, k), bits)
    x = mx.random.normal((2, 17, k)).astype(mx.bfloat16)
    monkeypatch.setattr(projections, "DENSE", False)
    assert mx.array_equal(projections.dense(w, x), w.rows(x)).item()


@pytest.mark.parametrize(("n", "tokens"), [(72, 17), (256, 15), (256, 16), (256, 19)])
def test_dense_tile_cutover_and_partial_outputs(n, tokens, monkeypatch):
    w = matrix((n, 256), 4)
    x = mx.random.normal((1, tokens, 256)).astype(mx.bfloat16)
    monkeypatch.setattr(projections, "DENSE", False)
    assert mx.array_equal(projections.dense(w, x), w.rows(x)).item()
