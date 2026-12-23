"""Check native bindings and the TinyLLM Week 3 cache lifecycle."""

from collections import Counter
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import mlx.core as mx
import pytest

from kazebox.backends.attention import dense_prefill_attention_mma, paged_attention
from kazebox.backends.metal import MetalOps
from kazebox.backends.quantize import quantized_matmul_vanilla
from kazebox.cache import SessionState
from kazebox.engine import generate
from kazebox.extensions import tiny_llm_ext
from kazebox.models.qwen3 import Qwen3
from kazebox.models.weights import W4
from kazebox.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool


def test_bundle_has_native_bindings_and_library():
    root = Path(tiny_llm_ext.__file__).parent
    native = Path(tiny_llm_ext._ext.__file__)
    assert native.parent == root and any(native.name.endswith(s) for s in EXTENSION_SUFFIXES)
    assert (root / "tiny_llm_ext.metallib").is_file()
    assert (root / "libtiny_llm_ext.dylib").is_file()
    for name in tiny_llm_ext.__all__:
        if name != "_ext":
            assert getattr(tiny_llm_ext, name) is getattr(tiny_llm_ext._ext, name)
    x = mx.array([1.0, 2.0, 3.0])
    assert tiny_llm_ext.axpby(x, x, 2.0, -1.0).tolist() == x.tolist()


def test_default_load_uses_week3_pages(mini_dir):
    model = Qwen3.load(mini_dir)
    assert isinstance(model.ops, MetalOps)
    with model.create_kv_cache() as session:
        assert len(session.paged_layers) == model.shape.layers
        assert all(isinstance(cache, TinyKvPagedCache) for cache in session.paged_layers)
        assert session.page_size == 128


def test_generation_enters_native_bindings(monkeypatch, mini):
    calls = Counter()

    def capture(name):
        original = getattr(tiny_llm_ext, name)

        def call(*args, **kwargs):
            calls[name] += 1
            if name == "quantized_matmul":
                assert args[2:4] == (128, 4) and args[6] and kwargs["use_simd"]
                assert args[4].ndim == args[5].ndim == 2
            if name == "rope":
                assert args[0].ndim == 4 and args[1].dtype == mx.int32
            if name == "paged_attention":
                q, k, v, table, lengths = args[:5]
                assert q.shape[0] == mini.shape.heads and q.ndim == 3
                assert k.shape == v.shape and k.shape[1:] == (1, 128, 128)
                assert table.shape[0] == 1 and lengths.shape == (1,)
                assert lengths.dtype == table.dtype == mx.int32
            return original(*args, **kwargs)

        monkeypatch.setattr(tiny_llm_ext, name, call)

    for name in (
        "quantized_embedding",
        "quantized_matmul",
        "rms_norm",
        "rope",
        "swiglu",
        "paged_cache_update",
        "paged_attention",
    ):
        capture(name)

    def forbidden(*args, **kwargs):
        pytest.fail("TinyLLM generation should not use JIT kernels, SDPA or dense KV")

    monkeypatch.setattr(mx.fast, "metal_kernel", forbidden)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", forbidden)
    monkeypatch.setattr(mx, "quantized_matmul", forbidden)
    monkeypatch.setattr(TinyKvPagedCache, "gather_dense", forbidden)
    model = Qwen3(mini.weights, MetalOps(mode="metal-base"))
    generate(model, list(range(129)), 2, stop_on_eos=False)
    # Prefill crosses a page. Both K and V are written twice, then once for decode.
    n = mini.shape.layers
    assert calls == {
        "quantized_embedding": 2,
        "quantized_matmul": 2 * (7 * n + 1),
        "rms_norm": 2 * (4 * n + 1),
        "rope": 4 * n,
        "swiglu": 2 * n,
        "paged_cache_update": 6 * n,
        "paged_attention": 2 * n,
    }


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("length", [4, 5])
def test_fold_batch_into_quantized_rows(dtype, length):
    # The two batches straddle the 8-row boundary even though each has <=5 tokens.
    x = mx.arange(2 * length * 128).reshape(2, length, 128)
    x = ((x % 7 - 3) / 8).astype(dtype)
    packed = mx.full((67, 16), 0x76543210, dtype=mx.uint32)
    scales = ((mx.arange(67) % 3 + 1) / 16).astype(dtype)[:, None]
    biases = mx.full((67, 1), -0.5, dtype=dtype)
    ops = MetalOps()
    out = ops.linear(x, W4(packed, scales, biases))
    assert ops.calls == {"gemv" if length == 4 else "gemm": 1}
    baseline = quantized_matmul_vanilla(scales, biases, 128, 4, x, packed, transpose_b=True)
    assert out.shape == (2, length, 67) and out.dtype == dtype
    assert mx.array_equal(out, baseline).item()


@pytest.mark.parametrize(
    "dtype,dim,length",
    [(mx.float32, 48, 3), (mx.bfloat16, 128, 1), (mx.bfloat16, 128, 8), (mx.bfloat16, 128, 9)],
)
def test_paged_heads_are_folded_per_request(dtype, dim, length):
    # Two histories of different lengths and one inactive row. The query tensor
    # folds B * Hq, but page tables and context lengths must stay indexed by B.
    table = mx.array([[3, 0, 2], [4, 1, -1], [-1, -1, -1]])
    lengths = mx.array([34, 19, 0])
    q = mx.zeros((3, 4, length, dim), dtype=dtype)
    keys = mx.zeros((5, 2, 16, dim), dtype=dtype)
    values = mx.broadcast_to(mx.arange(10).reshape(5, 2, 1, 1), keys.shape).astype(dtype)
    out = paged_attention(q, keys, values, table, lengths, 16, mask="causal")
    assert out.shape == q.shape and out.dtype == dtype
    assert mx.all(out[2] == 0).item()
    # QK is zero, so each expected feature equals the visible prefix mean.
    for batch, (pages, context) in enumerate([([3, 0, 2], 34), ([4, 1], 19)]):
        for head in range(4):
            signal = [2 * pages[i // 16] + head // 2 for i in range(context)]
            counts = range(context - length + 1, context + 1)
            expected = mx.array([sum(signal[:n]) / n for n in counts]).astype(dtype)
            assert mx.allclose(out[batch, head], expected[:, None], atol=1e-6).item()


def test_interleaved_sessions_reuse_only_released_pages(mini):
    model = Qwen3(mini.weights, MetalOps())
    prefix = list(range(127))
    with model.create_kv_cache() as a:
        model.forward(prefix, state=a, cache_only=True)
        a.evaluate()
        with model.create_kv_cache() as b:
            expected = model.forward([7], state=b)
            mx.eval(expected)
            out = model.forward([8, 9], state=a)
            mx.eval(out)
            for first, second in zip(a.paged_layers, b.paged_layers, strict=True):
                assert first.page_ids == [0, 2] and first.page_lens == [128, 1]
                assert second.page_ids == [1] and second.page_lens == [1]
        with model.create_kv_cache() as c:
            repeated = model.forward([7], state=c)
            assert mx.array_equal(repeated, expected).item()
            assert all(layer.page_ids == [1] for layer in c.paged_layers)
        after = model.forward([11], state=a)
        mx.eval(after)
    assert all(pool.num_free_pages == pool.num_pages == 3 for pool in model.page_pools)
    with model.create_kv_cache() as replay:
        model.forward(prefix, state=replay, cache_only=True)
        replay.evaluate()
        assert mx.array_equal(out, model.forward([8, 9], state=replay)).item()
        assert mx.array_equal(after, model.forward([11], state=replay)).item()


def test_layer_failure_rolls_back_whole_chunk(mini, monkeypatch):
    model = Qwen3(mini.weights, MetalOps())
    original = model.ops.paged
    with model.create_kv_cache() as state:
        model.forward([1] * 127, state=state, cache_only=True)
        state.evaluate()

        def fail_second_layer(q, metadata):
            if state.paged_layers[1].offset == 129:
                raise RuntimeError("interrupted")
            return original(q, metadata)

        with monkeypatch.context() as patch:
            patch.setattr(model.ops, "paged", fail_second_layer)
            with pytest.raises(RuntimeError, match="interrupted"):
                model.forward([3, 4], state=state)
        assert state.length == 127
        assert all(c.offset == 127 and c.page_lens == [127] for c in state.paged_layers)
        assert all(p.num_free_pages == 1 for p in model.page_pools)
        retried = model.forward([5, 6], state=state)
        mx.eval(retried)
    with model.create_kv_cache() as replay:
        model.forward([1] * 127, state=replay, cache_only=True)
        replay.evaluate()
        assert mx.array_equal(retried, model.forward([5, 6], state=replay)).item()


def test_abort_releases_native_pages_and_rejects_foreign_cache(mini):
    model = Qwen3(mini.weights, MetalOps())

    def disconnect(_):
        raise RuntimeError("client disconnected")

    with pytest.raises(RuntimeError, match="disconnected"):
        generate(model, [17] * 129, 3, stop_on_eos=False, on_token=disconnect)
    assert all(p.num_pages == p.num_free_pages == 2 for p in model.page_pools)
    with model.create_kv_cache() as state:
        model.forward([8, 9], state=state, cache_only=True)
        state.evaluate()
        with pytest.raises(ValueError, match="switch"):
            Qwen3(mini.weights, MetalOps()).forward([2], state=state)
        with pytest.raises(ValueError, match="switch"):
            mini.forward([2], state=state)
        assert state.length == 2


def test_permuted_physical_pages_match_contiguous_prefill(mini):
    model = Qwen3(mini.weights, MetalOps())
    ids = list(range(95))
    with SessionState(model.shape, 96, page_order=[2, 0, 1], page_size=32) as state:
        observed = model.forward(ids, state=state)
        mx.eval(observed)
        assert all(layer.page_ids == [2, 0, 1] for layer in state.paged_layers)
    assert mx.array_equal(observed, model.forward(ids)).item()


def test_dense_mask_and_page_validation():
    q = mx.ones((1, 2, 9, 128), dtype=mx.bfloat16)
    kv = mx.ones((1, 1, 9, 128), dtype=mx.bfloat16)
    mask = mx.zeros((9, 9))
    mask[0, :] = -mx.inf
    result = dense_prefill_attention_mma(q, kv, kv, 128**-0.5, mask=mask)
    assert mx.all(result[:, :, :1] == 0).item()
    assert mx.all(result[:, :, 1:] == 1).item()
    with pytest.raises(ValueError, match="aliased"):
        paged_attention(q, kv, kv, mx.array([[0, 0]]), mx.array([10]), 9)
    with pytest.raises(ValueError, match="unused"):
        paged_attention(q, kv, kv, mx.array([[0, 0]]), mx.array([9]), 9)


def test_native_page_growth_and_rewind():
    pool = TinyKvPagedPool(4)
    cache = TinyKvPagedCache(pool)
    keys = mx.arange(27, dtype=mx.float32).reshape(1, 1, 27, 1)
    cache.update_and_fetch_paged(keys, -keys)
    cache.materialize()
    assert pool.storage_growths == 2 and pool.copied_pages_on_growth == 4
    cache.rewind(12)
    assert cache.offset == 15 and cache.page_lens == [4, 4, 4, 3]
    cache.update_and_fetch_paged(-keys[:, :, :3], keys[:, :, :3])
    k, v = cache.gather_dense()
    assert mx.array_equal(k, mx.concat([keys[:, :, :15], -keys[:, :, :3]], axis=2)).item()
    assert mx.array_equal(k, -v).item()
    cache.release()
    assert pool.num_free_pages == pool.num_pages
