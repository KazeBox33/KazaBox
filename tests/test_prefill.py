"""Regression checks for the M5 prefill extension, always against the original paths."""

import mlx.core as mx
import pytest

from kazebox.backends.attention import paged_attention
from kazebox.backends.metal import MetalOps
from kazebox.backends.mlx import MLXOps
from kazebox.engine import generate
from kazebox.extensions import prefill, tiny_llm_ext
from kazebox.models.qwen3 import Qwen3
from kazebox.models.weights import W4
from kazebox.paged_kv_cache import PagedKvMetadata, TinyKvPagedCache

requires_m5 = pytest.mark.skipif(not prefill.SUPPORTED, reason="M5 prefill layout required")


def random_bf(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


@requires_m5
@pytest.mark.parametrize(
    "length,width",
    [
        (128, 128),
        (129, 256),
        (160, 256),
        (161, 128),
        (192, 384),
        (193, 256),
        (224, 256),
        (225, 256),
        (255, 128),
        (256, 2560),
        (511, 128),
        (512, 9728),
        (543, 9728),
        (768, 8192),
        (896, 2560),
        (897, 9728),
        (1024, 128),
        (1408, 8192),
        (1536, 9728),
        (1792, 8192),
        (1920, 9728),
        (1987, 128),
        (2048, 256),
        (2051, 128),
    ],
)
def test_w4_groups_and_tail_match_original_bitwise(length, width):
    mx.random.seed(length)
    # A non-contiguous activation and a tile count not divisible by 8.
    x = random_bf(width, length).T
    w = W4(*mx.quantize(random_bf(192, width), group_size=128, bits=4))
    ops = MetalOps()
    actual = ops.linear(x, w)
    expected = MetalOps(mode="metal-base").linear(x, w)
    assert actual.shape == (length, 192) and actual.dtype == mx.bfloat16
    assert ops.calls == {"gemm_g128": 1}
    assert mx.array_equal(actual, expected).item()


@requires_m5
def test_w4_all_nibbles_and_batch_shape():
    x = mx.eye(256, dtype=mx.bfloat16).reshape(2, 128, 256)
    words = mx.array([0x76543210, 0xFEDCBA98], dtype=mx.uint32)
    packed = mx.tile(words, (64, 16))
    scales = mx.broadcast_to(mx.array([1, -0.5], dtype=mx.bfloat16), (64, 2))
    w = W4(packed, scales, -scales)
    out = MetalOps().linear(x, w)
    assert out.shape == (2, 128, 64)
    expected = (mx.arange(128) % 16 - 1)[None, :, None] * scales[0, :, None, None]
    assert mx.all(out == expected).item()


@pytest.mark.parametrize(
    "rows,channels,dtype",
    [(127, 128, mx.bfloat16), (128, 65, mx.bfloat16), (129, 128, mx.float16)],
)
def test_unsupported_projections_use_the_original(rows, channels, dtype):
    x = random_bf(rows, 128).astype(dtype)
    w = W4(*mx.quantize(random_bf(channels, 128).astype(dtype), group_size=128, bits=4))
    ops = MetalOps()
    actual = ops.linear(x, w)
    expected = MetalOps(mode="metal-base").linear(x, w)
    assert ops.calls == {"gemm": 1}
    assert mx.array_equal(actual, expected).item()


def test_unavailable_hardware_stays_on_original_metal(monkeypatch, mini):
    monkeypatch.setattr(prefill, "SUPPORTED", False)
    model = Qwen3(mini.weights)
    generate(model, list(range(129)), 2, stop_on_eos=False)
    assert model.ops.calls["gemm"] == 7 * mini.shape.layers
    assert model.ops.calls["paged_mma"] == mini.shape.layers
    assert not {"gemm_g128", "paged_mpp"} & model.ops.calls.keys()


@requires_m5
def test_chunk_switches_back_to_original_and_reuses_pages(mini):
    model = Qwen3(mini.weights)
    ids = list(range(165))
    result = generate(model, ids, 3, chunk_size=128, stop_on_eos=False)
    n = model.shape.layers
    assert model.ops.calls["gemm_g128"] == model.ops.calls["gemm"] == 7 * n
    assert model.ops.calls["paged_mpp"] == model.ops.calls["paged_mma"] == n
    assert model.ops.calls["paged_decode"] == 2 * n
    assert all(pool.num_pages == pool.num_free_pages == 2 for pool in model.page_pools)
    assert generate(model, ids, 3, chunk_size=128, stop_on_eos=False).tokens == result.tokens


@requires_m5
@pytest.mark.parametrize("mode", ["metal-base", "metal-w4", "metal"])
def test_prefill_only_dispatch(monkeypatch, mini, mode):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected MLX or JIT replacement")

    monkeypatch.setattr(mx.fast, "metal_kernel", forbidden)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", forbidden)
    monkeypatch.setattr(mx, "quantized_matmul", forbidden)
    monkeypatch.setattr(TinyKvPagedCache, "gather_dense", forbidden)
    observed = []

    def watch(module, name):
        fn = getattr(module, name)

        def invoke(*args, **kwargs):
            observed.append(name)
            return fn(*args, **kwargs)

        monkeypatch.setattr(module, name, invoke)

    watch(prefill, "w4")
    watch(prefill, "paged")
    watch(tiny_llm_ext, "quantized_matmul")
    watch(tiny_llm_ext, "paged_attention")
    model = Qwen3(mini.weights, MetalOps(mode=mode))
    generate(model, list(range(129)), 2, stop_on_eos=False)
    n = mini.shape.layers
    assert observed.count("w4") == (0 if mode == "metal-base" else 7 * n)
    assert observed.count("paged") == (n if mode == "metal" else 0)
    assert observed.count("quantized_matmul") == 14 * n + 2 - observed.count("w4")
    assert observed.count("paged_attention") == 2 * n - observed.count("paged")
    assert model.ops.calls["gemv"] == 7 * n + 2
    assert model.ops.calls["paged_decode"] == n


@requires_m5
@pytest.mark.parametrize(
    "history,length",
    [(0, 128), (0, 129), (0, 255), (17, 128), (113, 144), (127, 129), (131, 257), (513, 512)],
)
def test_paged_mpp_causal_with_history_and_nan_padding(history, length):
    mx.random.seed(9876)
    total = history + length
    pages = (total + 127) // 128
    q = random_bf(length, 8, 128)
    k, v = random_bf(total, 2, 128), random_bf(total, 2, 128)
    ids = list(reversed(range(pages)))

    def scatter(x):
        buf = mx.full((pages + 1, 2, 128, 128), mx.nan, dtype=x.dtype)
        for i, page in enumerate(ids):
            part = x[i * 128 : (i + 1) * 128]
            buf[page, :, : len(part), :] = part.transpose(1, 0, 2)
        return buf

    data = PagedKvMetadata(
        scatter(k), scatter(v), mx.array([ids + [-1]]), mx.array([total]), 128, "causal"
    )
    ops = MetalOps()
    out = ops.paged(q, data)
    assert ops.calls == {"paged_mpp": 1}
    assert out.shape == q.shape and mx.all(mx.isfinite(out)).item()
    for ref in (MetalOps(mode="metal-base").paged(q, data), MLXOps().attention(q, k, v)):
        delta = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))
        assert mx.max(delta).item() <= 0.032
        assert mx.mean(delta).item() <= 0.001


@requires_m5
def test_paged_mpp_lane_layout_and_causal_diagonal():
    # With zero scores and V = I, every output row is the normalized causal mask.
    q = mx.zeros((128, 4, 128), dtype=mx.bfloat16)
    keys = mx.zeros((1, 1, 128, 128), dtype=q.dtype)
    values = mx.eye(128, dtype=q.dtype)[None, None]
    y = prefill.paged(q, keys, values, mx.array([[0]]), 128)
    expected = mx.tri(128) / mx.arange(1, 129)[:, None]
    assert mx.all(y == expected[:, None].astype(q.dtype)).item()


@requires_m5
def test_paged_mpp_rebases_only_rows_with_new_maxima():
    # Alternating signs make only half the rows adopt each new key maximum.
    q = mx.zeros((128, 1, 128), dtype=mx.bfloat16)
    q[:, 0, 0] = mx.where(mx.arange(128) % 2, 16, -16)
    keys = mx.zeros((1, 1, 128, 128), dtype=q.dtype)
    keys[0, 0, :, 0] = mx.repeat(mx.array([1, 8, -8, 4]), 32)
    values = mx.eye(128, dtype=q.dtype)[None, None]
    out = prefill.paged(q, keys, values, mx.array([[0]]), 128)
    scores = q[:, 0, :1].astype(mx.float32) * keys[0, 0, :, 0] * (128**-0.5)
    expected = mx.softmax(mx.where(mx.tri(128), scores, -mx.inf), axis=-1)
    assert mx.allclose(out[:, 0].astype(mx.float32), expected, atol=0.002, rtol=0).item()


@requires_m5
def test_mpp_validates_ownership_and_inactive_request_before_dispatch():
    q = random_bf(1, 4, 128, 128)
    kv = mx.full((2, 1, 128, 128), mx.nan, dtype=q.dtype)
    args = {"page_size": 128, "mask": "causal", "use_mpp": True}
    out = paged_attention(q, kv, kv, mx.array([[-1, -1]]), mx.array([0]), **args)
    assert mx.all(out == 0).item()
    with pytest.raises(ValueError, match="aliased"):
        paged_attention(q, kv, kv, mx.array([[0, 0]]), mx.array([129]), **args)
    with pytest.raises(ValueError, match="outside"):
        paged_attention(q, kv, kv, mx.array([[2]]), mx.array([128]), **args)


@requires_m5
def test_prefill_rejects_incompatible_shapes():
    x = random_bf(128, 128)
    w = W4(*mx.quantize(x, group_size=128, bits=4))
    for activation in (x[:-1], x[:, :-1], x.astype(mx.float16)):
        with pytest.raises(ValueError, match="W4"):
            prefill.w4(activation, w.packed, w.scales, w.biases)
    pages = x[None, None]
    for context in (127, 129):
        with pytest.raises(ValueError, match="causal"):
            prefill.paged(x[:, None], pages, pages, mx.array([[0]]), context)
