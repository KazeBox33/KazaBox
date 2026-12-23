"""Check the custom paths on Apple GPUs, including tile tails and non-identity pages."""

import mlx.core as mx
import pytest

from kazebox.backends.metal import MetalOps
from kazebox.backends.mlx import MLXOps
from kazebox.engine import generate
from kazebox.extensions import tiny_llm_ext
from kazebox.models.qwen3 import Qwen3
from kazebox.models.weights import W4
from kazebox.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")


@pytest.fixture
def ops():
    mx.random.seed(123)
    return MetalOps()


def random_bf(*dims):
    return mx.random.normal(dims).astype(mx.bfloat16)


def assert_close(actual, reference, max_abs, mean_abs):
    assert actual.dtype == mx.bfloat16
    assert actual.shape == reference.shape
    error = mx.abs(actual.astype(mx.float32) - reference.astype(mx.float32))
    assert mx.all(mx.isfinite(error)).item()
    assert mx.max(error).item() <= max_abs
    assert mx.mean(error).item() <= mean_abs


@pytest.mark.parametrize(
    "rows,channels,width,expected",
    [
        (1, 12, 128, "gemv"),
        (3, 64, 384, "gemv"),
        (7, 68, 256, "gemv"),
        (8, 67, 128, "gemv"),
        (9, 67, 128, "gemm"),
        (9, 64, 128, "gemm"),
        (33, 128, 256, "gemm"),
        (65, 128, 256, "gemm"),
        (32, 64, 128, "gemm"),
        (39, 128, 256, "gemm"),
        (64, 64, 512, "gemm"),
        (79, 128, 256, "gemm"),
        (16, 64, 9728, "gemm"),
        (1, 256, 2560, "gemv"),
        (1033, 2048, 128, "gemm"),
        (521, 192, 256, "gemm"),
    ],
)
def test_quantized_linear(ops, rows, channels, width, expected):
    x = random_bf(rows, width)
    weight = (random_bf(channels, width) * (width**-0.5)).astype(mx.bfloat16)
    w = W4(*mx.quantize(weight, group_size=128, bits=4))
    y = ops.linear(x, w)
    if rows >= 128 and channels % 64 == 0 and ops.use_w4:
        expected = "gemm_g128"
    assert ops.calls == {expected: 1}
    assert_close(y, MLXOps().linear(x, w), 0.04, 0.003)

    # Also compare against unpacking in FP32, independently of MLX's quantized GEMM.
    shifts = mx.arange(8, dtype=mx.uint32) * 4
    codes = ((w.packed[..., None] >> shifts) & 15).reshape(channels, -1, 128)
    decoded = codes.astype(mx.float32) * w.scales[..., None] + w.biases[..., None]
    reference = x.astype(mx.float32) @ decoded.reshape(channels, width).T
    assert_close(y, reference, 0.04, 0.005)


def test_embedding_order_and_affine_bias(ops):
    codes = mx.full((2, 32), 0x76543210, dtype=mx.uint32)
    scales = mx.array([[1, 2], [3, 4]], dtype=mx.bfloat16)
    w = W4(codes, scales, -scales)
    ids = mx.array([1, 0, 1])
    result = ops.embed(ids, w)
    assert result[0, :8].tolist() == [-3, 0, 3, 6, 9, 12, 15, 18]
    assert_close(result, MLXOps().embed(ids, w), 0, 0)


@pytest.mark.parametrize("width", [1, 16, 128, 129, 2560, 4096, 4097, 8193])
def test_rms(ops, width):
    x = random_bf(17, width)
    x[0, :] = 0
    scale = random_bf(width)
    # TinyLLM multiplies the FP32 normalized value by the weight before casting.
    xf = x.astype(mx.float32)
    expected = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-6) * scale
    result = ops.rms(x, scale, 1e-6)
    assert result.dtype == mx.bfloat16 and result.shape == x.shape
    assert mx.allclose(result.astype(mx.float32), expected, atol=1e-5, rtol=5e-3).item()


def test_rms_rounding_matches_native_extension(ops):
    mx.random.seed(2026)
    x = random_bf(8192, 128)
    scale = mx.ones(128, dtype=mx.bfloat16)
    assert_close(ops.rms(x, scale, 1e-6), tiny_llm_ext.rms_norm(x, scale, 1e-6), 0, 0)


@pytest.mark.parametrize("offset,heads", [(0, 32), (31, 8), (2048, 8), (65000, 8)])
def test_rope(ops, offset, heads):
    x = random_bf(17, heads, 128)
    assert_close(ops.rope(x, offset, 1e6), MLXOps().rope(x, offset, 1e6), 0.04, 2e-4)


def test_swiglu(ops):
    gate = random_bf(7, 9728)
    gate[0, :4] = mx.array([-120, -2, 2, 120], dtype=mx.bfloat16)
    up = random_bf(7, 9728)
    g = gate.astype(mx.float32)
    expected = g * mx.sigmoid(g) * up.astype(mx.float32)
    out = ops.activate(gate, up)
    assert out.dtype == mx.bfloat16 and out.shape == gate.shape
    assert mx.allclose(out.astype(mx.float32), expected, atol=1e-6, rtol=5e-3).item()


def remapped(k, v, order, mask, page_size=32):
    pool = TinyKvPagedPool(page_size)
    for _ in order:
        pool.allocate_page()
    for page in reversed(order):
        pool.free_page(page)
    # Poison every unwritten slot: multiplying a masked NaN by zero is still NaN.
    shape = (len(order), k.shape[1], page_size, k.shape[-1])
    pool._storage = tuple(mx.full(shape, mx.nan, dtype=k.dtype) for _ in range(2))
    cache = TinyKvPagedCache(pool)
    result = cache.update_and_fetch_paged(
        k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None], mask=mask
    )
    assert cache.page_ids == list(order[: cache.num_pages])
    return result


@pytest.mark.parametrize(
    "total,query",
    [
        (1, 1),
        (3, 1),
        (7, 6),
        (8, 8),
        (9, 9),
        (15, 1),
        (17, 17),
        (31, 9),
        (32, 32),
        (33, 1),
        (35, 10),
        (64, 32),
        (65, 65),
        (99, 37),
        (129, 1),
        (255, 19),
    ],
)
def test_attention_causal_tail_and_remapped_pages(ops, total, query):
    # Query positions are the last query rows of a context of length total.
    q = random_bf(query, 4, 128)
    k = random_bf(total, 1, 128)
    v = random_bf(total, 1, 128)
    reference = MLXOps().attention(q, k, v)
    assert_close(ops.attention(q, k, v), reference, 0.032, 0.001)
    metadata = remapped(k, v, [4, 7, 1, 3, 0, 2, 6, 5], "causal" if query > 1 else None)
    assert_close(ops.paged(q, metadata), reference, 0.032, 0.001)
    path = "paged_decode" if query == 1 else "paged_prefill" if query <= 8 else "paged_mma"
    assert ops.calls == {path: 1, "flash" if query > 8 else "dense_fp32": 1}


def test_future_keys_cannot_change_earlier_queries(ops):
    q, k, v = (random_bf(43, h, 128) for h in [8, 2, 2])
    before = ops.attention(q, k, v)
    mx.eval(before)
    k[31:] = 500
    v[31:] = -200
    after = ops.attention(q, k, v)
    assert mx.array_equal(before[:31], after[:31]).item()
    assert mx.all(mx.isfinite(after)).item()


def test_complete_metal_generation(ops, mini):
    model = Qwen3(mini.weights, ops)
    generate(model, list(range(80)), 3, chunk_size=41, stop_on_eos=False)
    required = {"embedding", "gemv", "gemm", "rms", "rope", "swiglu", "paged_mma", "paged_decode"}
    assert set(ops.calls) == required
    assert ops.calls["paged_mma"] == ops.calls["paged_decode"] == 2 * mini.shape.layers
    assert all(pool.num_pages == pool.num_free_pages for pool in model.page_pools)


@pytest.mark.parametrize("length", [32, 33, 47, 48, 63, 64, 66, 97, 128, 151, 257, 512])
def test_dense_prefill_tail_tiles(ops, length):
    q, k, v = (random_bf(length, h, 128) for h in (8, 2, 2))
    target = MLXOps().attention(q, k, v)
    assert_close(ops.attention(q, k, v), target, 0.032, 0.001)
    assert ops.calls == {"flash": 1}


def test_incompatible_metal_layout_raises(ops):
    with pytest.raises(ValueError, match="RoPE"):
        ops.rope(random_bf(1, 1, 64), 1, 10000)
    with pytest.raises(ValueError, match="dtype"):
        ops.activate(mx.ones(8), mx.ones(8, dtype=mx.bfloat16))
    with pytest.raises(ValueError, match="GQA"):
        ops.attention(random_bf(2, 3, 128), random_bf(2, 2, 128), random_bf(2, 2, 128))
    assert "rope" not in ops.calls and "flash" not in ops.calls


@pytest.mark.parametrize("length", [1535, 1536, 2049, 4096, 4133])
def test_long_decode_uses_absolute_page_positions(ops, length):
    order = list(reversed(range((length + 31) // 32)))
    q = random_bf(1, 8, 128)
    k, v = random_bf(length, 2, 128), random_bf(length, 2, 128)
    out = ops.paged(q, remapped(k, v, order, None))
    # SDPA may switch strategies at long lengths. Check a direct FP32 sum
    # over grouped queries independently of either fused implementation.
    queries = q.reshape(2, 4, 1, 128).astype(mx.float32)
    keys = k.transpose(1, 0, 2)[:, None].astype(mx.float32)
    values = v.transpose(1, 0, 2)[:, None].astype(mx.float32)
    scores = mx.sum(queries * keys, axis=-1) * (128**-0.5)
    probs = mx.softmax(scores, axis=-1, precise=True)
    exact = mx.sum(probs[..., None] * values, axis=2).reshape(q.shape)
    assert_close(out, exact.astype(mx.bfloat16), 0.0005, 1e-6)
    assert_close(out, MLXOps().attention(q, k, v), 0.002, 1e-4)
    assert ops.calls == {"paged_decode": 1}
