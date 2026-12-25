"""Cross-check actual BF16 outputs on the device, including unbalanced partitions."""

import mlx.core as mx
import numpy as np
import pytest

from kazebox.models.qwen4 import sparse
from kazebox.models.qwen4.qsa import decode_mask, indexed_attention


@pytest.mark.skipif(not sparse.SUPPORTED, reason="Requires the M5 64-way SDPA dispatcher")
@pytest.mark.parametrize(
    ("length", "added", "batch"),
    [(4096, 1, 1), (4097, 512, 2), (8194, 1, 1), (16387, 9, 1), (32768, 127, 1), (32771, 1, 1)],
)
def test_split_kv_matches_native(length, added, batch):
    mx.random.seed(length)
    rng = np.random.default_rng(length)

    def bf(*dims):
        return mx.random.normal(dims).astype(mx.bfloat16)

    query = bf(batch, 16, 1, 256)
    k, v = [bf(batch, 2, length - added, 256) for _ in range(2)]
    new_k, new_v = [bf(batch, 2, added, 256) for _ in range(2)]
    if length >= 32768:
        # All 512 selected blocks in one residue class; 15 empty buckets.
        ids = np.tile(16 * np.arange(512), (batch, 1))
    else:
        ids = np.stack([np.sort(rng.choice(length // 4, 512, replace=False)) for _ in range(batch)])
    picked = mx.array(ids[:, None, :], mx.int32)
    ref = mx.fast.scaled_dot_product_attention(
        query,
        mx.concatenate([k, new_k], axis=2),
        mx.concatenate([v, new_v], axis=2),
        scale=1 / 16,
        mask=decode_mask(picked, length),
    )
    out = sparse.sparse_decode(query, k, v, new_k, new_v, picked)
    assert mx.array_equal(ref, out).item()


@pytest.mark.skipif(not sparse.RADIX, reason="M5 radix selector")
@pytest.mark.parametrize(
    ("blocks", "length"), [(513, 128), (2049, 3), (8192, 1), (32768, 32), (65536, 7)]
)
def test_causal_radix_stable_ties(blocks, length):
    mx.random.seed(blocks)
    x = mx.maximum(mx.random.normal((2, length, blocks)), 0)
    for tail, scores in enumerate((x, mx.floor(x * 7), mx.ones_like(x), x * 1e-20)):
        end = blocks * 4 + tail
        valid = mx.arange(end - length + 1, end + 1)[None, :, None] // 4
        masked = mx.where(mx.arange(blocks) < valid, scores, -mx.inf)
        ref = mx.argpartition(masked, kth=-512, axis=-1)[..., -512:].astype(mx.int32)
        ref = mx.sort(mx.where(ref < valid, ref, -1))
        assert mx.array_equal(ref, sparse.select_512(scores, end)).item()
    with pytest.raises(ValueError):
        sparse.select_512(x, end + 4)


@pytest.mark.skipif(not sparse.SUPPORTED, reason="Paired M5 query heads")
@pytest.mark.parametrize(("length", "context"), [(1, 1), (17, 128), (128, 2057), (33, 32771)])
def test_paired_query_heads_match_individual_ones(monkeypatch, length, context):
    mx.random.seed(context)
    q = mx.random.normal((2, 16, length, 256)).astype(mx.bfloat16)
    k, v = (mx.random.normal((2, 2, context, 256)).astype(q.dtype) for _ in range(2))
    ids = None
    if context // 4 > 512:
        ids = sparse.select_512(mx.abs(mx.random.normal((2, length, context // 4))), context)
    paired = indexed_attention(q, k, v, ids)
    monkeypatch.setattr(sparse, "SUPPORTED", False)
    assert mx.array_equal(paired, indexed_attention(q, k, v, ids)).item()
