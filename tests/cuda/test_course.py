"""Independent numerical oracles for the textbook CUDA schedules."""

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from kazebox.cuda.ops import ops  # noqa: E402
from kazebox.cuda.weights import unpack  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def sample(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.complex64])
def test_axpby(dtype):
    x = torch.randn(5, 3, device="cuda", dtype=dtype)
    for a, b in ((x, x), (x.T, x[0:1, :].T)):
        torch.testing.assert_close(ops().axpby(a, b, 2.0, -0.5), 2 * a - 0.5 * b)


def bank(n, k, group=128):
    w = torch.randint(-(2**31), 2**31 - 1, (n, k // 8), device="cuda", dtype=torch.int32)
    return w, sample(n, k // group), sample(n, k // group)


@pytest.mark.parametrize(
    "mode,m",
    [
        ("simple", 3),
        ("wide", 2),
        ("matvec2", 1),
        ("matvec4", 8),
        ("matvec8", 3),
        ("mma", 9),
        ("mma", 37),
        ("m64", 67),
        ("split_k", 39),
    ],
)
@pytest.mark.parametrize("group", [64, 128])
def test_w4(mode, m, group):
    torch.manual_seed(36)
    n, k = 69, 640
    w, s, b = bank(n, k, group)
    x = sample(m, k)
    got = ops().linear(x, w, s, b, group, mode, 3)
    # The scalar/warp schedules restore in float; WMMA rounds its BF16 inputs.
    ref = unpack(w, s.float(), b.float(), group)
    if mode in {"mma", "m64", "split_k"}:
        ref = ref.bfloat16().float()
    gold = F.linear(x.float(), ref).bfloat16()
    torch.testing.assert_close(got.float(), gold.float(), atol=0.035, rtol=0.008)
    ids = torch.tensor([n - 1, 0, 2, n - 1], device="cuda")
    torch.testing.assert_close(
        ops().embed(ids, w, s, b, group), unpack(w[ids], s[ids], b[ids], group)
    )


def test_streamed_projection_matches_dense_cache():
    from kazebox.cuda.weights import Matrix

    torch.manual_seed(92)
    w, s, b = bank(1025, 256, 64)
    matrix = Matrix(w, s, b)
    x = sample(32, 256)
    streamed = matrix(x)
    assert matrix.dense is None
    matrix.cache()
    torch.testing.assert_close(matrix.dense, unpack(w, s, b, 64), rtol=0, atol=0)
    torch.testing.assert_close(matrix(x), streamed, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 5, 7, 8, 9, 13, 16])
def test_shared_word(batch):
    torch.manual_seed(71)
    w, s, b = bank(1033, 640, 64)
    x = sample(batch, 640)
    gold = F.linear(x.float(), unpack(w, s.float(), b.float(), 64)).bfloat16()
    got = ops().linear(x, w, s, b, 64, "shared_word")
    torch.testing.assert_close(got, gold, atol=0.035, rtol=0.008)


@pytest.mark.parametrize("expanded", [False, True])
def test_experts(expanded):
    w, s, b = (torch.stack(t) for t in zip(*(bank(17, 128) for _ in range(3)), strict=True))
    x = sample(4 if expanded else 2, 128)
    ids = torch.tensor([[2, 1], [2, 0]], device="cuda")
    out = ops().expert(x, ids, w, s, b, 128)
    expected = torch.stack(
        [
            F.linear(
                x[i if expanded else i // 2].float(),
                unpack(w[e], s[e].float(), b[e].float(), 128),
            )
            for i, e in enumerate(ids.flatten().tolist())
        ]
    )
    torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.007)


@pytest.mark.parametrize("dim", [128, 1536])
def test_pointwise(dim):
    x, w = sample(3, 5, dim), sample(dim)
    norm = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    gold = (x.float() * norm * w.float()).bfloat16()
    y = ops().rms(x, w, 1e-6)
    torch.testing.assert_close(y.float(), gold.float(), atol=0.018, rtol=0.006)
    inv = torch.rand(dim // 2, device="cuda")
    pos = torch.tensor([0, 97, 3011], device="cuda")
    angle = pos[:, None, None] * inv
    for interleaved in (False, True):
        a, b = (y[..., ::2], y[..., 1::2]) if interleaved else y.chunk(2, -1)
        vals = [a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()]
        ref = torch.stack(vals, -1).flatten(-2) if interleaved else torch.cat(vals, -1)
        torch.testing.assert_close(
            ops().rope(y, pos, inv, interleaved).float(), ref, atol=0.035, rtol=0.006
        )
    gate, up = x.flatten(0, 1).chunk(2, -1)
    torch.testing.assert_close(ops().swiglu(gate, up), F.silu(gate) * up)
    if dim == 128:
        # A QKV head slice need not be contiguous in the token dimension.
        view = x[:, :3]
        fused = ops().qk_norm_rope(view, w, pos, inv, 1e-6)
        ref = ops().rope(y[:, :3].contiguous(), pos, inv)
        torch.testing.assert_close(fused.float(), ref.float(), atol=0.035, rtol=0.008)


@pytest.mark.parametrize(
    "tiled,causal,length,keys,d",
    [
        (False, False, 3, 19, 32),
        (False, True, 4, 1061, 64),
        (False, True, 3, 101, 256),
        (True, True, 17, 35, 256),
        (True, False, 17, 35, 48),
        (True, True, 33, 47, 128),
    ],
)
def test_dense(tiled, causal, length, keys, d):
    torch.manual_seed(37)
    q = sample(2, length, 4, d).transpose(1, 2)
    k, v = (sample(2, 2, keys + 7, d)[:, :, :keys] for _ in range(2))
    mask = torch.randn(length, keys, device="cuda") * 0.1
    mask[0, :] = -torch.inf
    got = ops().dense(q, k, v, causal, tiled, mask)
    if causal:
        mask = mask.masked_fill(
            torch.ones_like(mask, dtype=torch.bool).triu(keys - length + 1), -torch.inf
        )
    gold = F.scaled_dot_product_attention(
        q.float(),
        k.float().repeat_interleave(2, 1),
        v.float().repeat_interleave(2, 1),
        attn_mask=mask,
    )
    # PyTorch 2.1's SDPA returns NaNs for a fully masked row.
    gold[:, :, 0] = 0
    torch.testing.assert_close(got.float(), gold, rtol=0.012, atol=0.009)


@pytest.mark.parametrize("tiled", [False, True])
def test_ragged(tiled):
    torch.manual_seed(38)
    page, width, hk, d = 5, 9, 2, 64
    table = torch.randperm(2 * width, device="cuda").view(2, width)
    req = torch.tensor([1] * 12 + [0] * 7 + [1, 0, 1], device="cuda")
    pos = torch.tensor([*range(23, 35), *range(6, 13), 40, 23, 42], device="cuda")
    kp, vp = sample(2, 2 * width, page, hk, d).unbind()
    k, v = sample(2, len(req), hk, d).unbind()
    q = sample(len(req), 4, d)
    slots = table[req, pos // page] * page + pos % page
    want_k, want_v = kp.clone(), vp.clone()
    want_k.flatten(0, 1)[slots] = k
    want_v.flatten(0, 1)[slots] = v
    ops().write_kv(kp, vp, slots, k, v)
    assert torch.equal(kp, want_k) and torch.equal(vp, want_v)
    got = ops().paged(q, kp, vp, table, req, pos, tiled)
    scalar = ops().paged(q, kp, vp, table, req, pos, False, True)
    for i, (r, p) in enumerate(zip(req.tolist(), pos.tolist(), strict=True)):
        keys, values = (
            t[table[r]].flatten(0, 1)[: p + 1].float().repeat_interleave(2, 1)
            for t in (want_k, want_v)
        )
        logits = torch.einsum("hd,shd->hs", q[i].float(), keys) / d**0.5
        ref = torch.einsum("hs,shd->hd", logits.softmax(-1), values)
        torch.testing.assert_close(got[i].float(), ref, atol=0.009, rtol=0.012)
        torch.testing.assert_close(scalar[i].float(), ref, atol=0.009, rtol=0.012)


@pytest.mark.parametrize("ratio,d", [(2, 128), (4, 128), (4, 256)])
def test_partitioned_paged_decode(ratio, d):
    torch.manual_seed(39)
    width, page = 70, 16
    table = torch.randperm(width, device="cuda")[None]
    k, v = sample(2, width, page, 1, d).unbind()
    q = sample(2, ratio, d)
    pos = torch.tensor([0, 1058], device="cuda")
    got = ops().paged(q, k, v, table, torch.zeros_like(pos), pos, False)
    for i, length in enumerate((1, 1059)):
        keys, values = (a[table[0]].flatten(0, 1)[:length, 0].float() for a in (k, v))
        ref = (q[i].float() @ keys.T / d**0.5).softmax(-1) @ values
        torch.testing.assert_close(got[i].float(), ref, atol=0.01, rtol=0.01)
