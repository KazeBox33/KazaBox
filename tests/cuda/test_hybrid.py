"""Numerical checks for the Qwen4-specific schedules on top of TinyLLM."""

import pytest

torch = pytest.importorskip("torch")

from kazebox.cuda.ops import ops  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def sample(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def rms(x, w):
    return (x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w).bfloat16()


@pytest.mark.parametrize("d", [128, 256])
def test_partial_rope(d):
    torch.manual_seed(10)
    x = sample(2, 4, 2 * d)[..., :d]
    w = sample(d)
    p = torch.tensor([17, 4095], device="cuda")
    inv = torch.rand(32, device="cuda")
    y = ops().qk_norm_rope(x, w, p, inv, 1e-6)
    z = rms(x, w)
    a, b = z[..., :32].float(), z[..., 32:64].float()
    angle = p[:, None, None] * inv
    c, s = angle.cos(), angle.sin()
    ref = torch.cat((a * c - b * s, a * s + b * c, z[..., 64:]), -1)
    torch.testing.assert_close(y.float(), ref, atol=0.035, rtol=0.008)
    streams, weights = sample(7, 4, 2048), sample(4, 2048)
    torch.testing.assert_close(ops().rms(streams, weights, 1e-6), rms(streams, weights))


@pytest.mark.parametrize(
    "length,tiled,sparse",
    [(17, True, False), (3, False, True), (9, False, True), (21, False, True)],
)
def test_qsa(length, tiled, sparse):
    torch.manual_seed(42)
    page = 128
    table = torch.randperm(17, device="cuda")[None]
    k, v = sample(2, 17, page, 2, 256).unbind()
    q = sample(length, 16, 256)
    pos = (
        torch.arange(2055 - length, 2055, device="cuda")
        if sparse
        else torch.arange(115, 115 + length, device="cuda")
    )
    # Include non-contiguous blocks and leave the final partial block unfiltered.
    selected = torch.arange(1, 513, device="cuda").repeat(length, 1) if sparse else None
    got = ops().paged(q, k, v, table, torch.zeros_like(pos), pos, tiled, False, selected)
    for i, end in enumerate((pos + 1).tolist()):
        cols = torch.arange(4 if end // 4 > 512 else 0, end, device="cuda")
        slot = table[0, cols // page] * page + cols % page
        keys, values = (a.flatten(0, 1)[slot].float().repeat_interleave(8, 1) for a in (k, v))
        score = torch.einsum("hd,shd->hs", q[i].float(), keys) / 16
        ref = torch.einsum("hs,shd->hd", score.softmax(-1), values)
        torch.testing.assert_close(got[i].float(), ref, atol=0.01, rtol=0.012)


def test_first_chunk_matches_paged_gqa():
    from kazebox.cuda.blocks import first_chunk

    torch.manual_seed(35)
    steps = 61
    table = torch.tensor([[1], [0]], device="cuda")
    pos = torch.arange(steps, device="cuda").repeat(2)
    req = torch.arange(2, device="cuda").repeat_interleave(steps)
    q = sample(steps * 2, 16, 256)
    k, v = sample(2, steps * 2, 2, 256).unbind()
    kp, vp = sample(2, 2, 128, 2, 256).unbind()
    ops().write_kv(kp, vp, table[req, 0] * 128 + pos, k, v)
    ref = ops().paged(q, kp, vp, table, req, pos, True)
    torch.testing.assert_close(first_chunk(q, k, v, steps), ref, atol=0.012, rtol=0.012)


def test_phrase_rows():
    from kazebox.cuda.weights import unpack

    torch.manual_seed(42)
    w = torch.randint(-(2**31), 2**31, (7, 16, 16), dtype=torch.int32, device="cuda")
    scale, bias = sample(2, 7, 16, 2).unbind()
    packed = torch.cat([w, scale.view(torch.int32), bias.view(torch.int32)], -1)
    ref = unpack(w, scale, bias, 64).flatten(1)
    torch.testing.assert_close(ops().phrases(packed), ref)


@pytest.mark.parametrize("dilation", [1, 3])
def test_causal_conv(dilation):
    torch.manual_seed(43)
    length = 11
    slots = torch.tensor([2, 0], device="cuda")
    w = sample(8192, 4)
    cache = sample(3, dilation * 3, 8192)
    old = cache.clone()
    x = sample(2 * length, 8256)[:, :8192]
    y = ops().causal_conv(x, w, cache, slots)
    seq = torch.cat([old[slots], x.view(2, length, 8192)], 1)
    windows = seq.unfold(1, 3 * dilation + 1, 1)[..., ::dilation]
    ref = torch.nn.functional.silu((windows.float() * w).sum(-1).bfloat16())
    torch.testing.assert_close(y.view_as(ref), ref, atol=0.015, rtol=0.01)
    assert torch.equal(cache[1], old[1])
    assert torch.equal(cache[slots], seq[:, -3 * dilation :])


def test_delta_scan():
    torch.manual_seed(44)
    steps = 9
    slots = torch.tensor([2, 0], device="cuda")
    initial = torch.randn(3, 32, 128, 128, device="cuda")
    memory = initial.clone()
    x = sample(2 * steps, 8192)
    ab = sample(2 * steps, 8256)[:, -64:]
    a_log, bias = sample(2, 32).unbind()
    y = ops().delta(x, ab, a_log, bias, memory, slots)

    state = initial[slots]
    a, b = ab.float().view(2, steps, 64).chunk(2, -1)
    decay = torch.exp(-a_log.float().exp() * torch.nn.functional.softplus(a + bias))
    q, k, v = x.view(2, steps, 64, 128).float().split((16, 16, 32), dim=2)

    def unit(t):
        return (t * (t.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).repeat_interleave(2, 2)

    q = (unit(q) / 128**0.5).bfloat16().float()
    k = unit(k).bfloat16().float()
    ref = []
    for t in range(steps):
        state = state * decay[:, t, :, None, None]
        estimate = (state * k[:, t, :, None]).sum(-1)
        error = (v[:, t] - estimate) * b[:, t].sigmoid().unsqueeze(-1)
        state += error.unsqueeze(-1) * k[:, t, :, None]
        ref.append((state * q[:, t, :, None]).sum(-1))
    ref = torch.stack(ref, dim=1)
    torch.testing.assert_close(y.view_as(ref).float(), ref, atol=0.001, rtol=0.006)
    torch.testing.assert_close(memory[slots], state, atol=0.002, rtol=0.006)
    assert torch.equal(memory[1], initial[1])


def test_decode_router_invariant_to_batch_size():
    torch.manual_seed(76)
    x, w = sample(16, 2048), sample(256, 2048)
    got = ops().router(x, w)
    expected = torch.nn.functional.linear(x.float(), w.float()).bfloat16()
    torch.testing.assert_close(got, expected, rtol=0.008, atol=0.001)
    for n in (1, 2, 3, 4, 8, 15):
        assert torch.equal(ops().router(x[:n], w), got[:n])


def test_top8_including_ties_and_large_logits():
    torch.manual_seed(67)
    x = sample(1024, 256)
    x[0].zero_()
    x[1, 255] = 1000
    x[2, 10:20] = 50
    scores, ids = ops().route_top8(x)
    p = x.float().softmax(-1).bfloat16()
    ref, order = p.sort(dim=-1, descending=True, stable=True)
    ref = ref[:, :8]
    assert torch.equal(ids, order[:, :8])
    torch.testing.assert_close(scores, ref / ref.sum(-1, keepdim=True), rtol=0.01, atol=0.001)


@pytest.mark.parametrize("repeat", [8, 1])
@pytest.mark.parametrize("hot", [True, False])
def test_grouped_experts(repeat, hot):
    from kazebox.cuda.weights import Matrix, unpack

    torch.manual_seed(88)
    count, n, width = 67, 128, 512 if repeat == 1 else 192
    ids = torch.randint(0, 256, (count, 8), device="cuda")
    if hot:
        ids[:, :6] = 255
    tiles = ops().routes(ids)
    valid = tiles[:, 1:] >= 0
    indices = tiles[:, 1:][valid].long()
    assert torch.equal(indices.sort().values, torch.arange(ids.numel(), device="cuda"))
    assert torch.equal(tiles[:, :1].expand_as(valid)[valid], ids.flatten()[indices])
    w = torch.randint(-(2**31), 2**31, (256, n, width // 8), dtype=torch.int32, device="cuda")
    s, b = sample(2, 256, n, width // 64).unbind()
    x = sample(ids.numel() // repeat, width)
    bank = Matrix(w, s, b).tile_experts()
    got = bank.experts(x, ids, tiles)
    direct = bank.experts(x, ids)
    torch.testing.assert_close(direct, ops().expert(x, ids, w, s, b, 64), rtol=0, atol=0)
    dense = unpack(w, s, b, 64)
    gold = torch.einsum(
        "rnk,rk->rn", dense[ids.flatten()].float(), x.repeat_interleave(repeat, 0).float()
    )
    torch.testing.assert_close(got.float(), gold, atol=0.02, rtol=0.006)


def test_mixer_handles_fused_projection_slice():
    from kazebox.cuda.blocks import stream_norm

    x = sample(3, 10240)[:, :8192]
    w = sample(8192)
    torch.testing.assert_close(stream_norm(x, w), rms(x.view(-1, 4, 2048), w.view(4, 2048)))


@pytest.mark.parametrize("length", [1, 37])
def test_residual_streams_and_shared_moe(length):
    torch.manual_seed(66)
    x, w = sample(2, length, 4, 2048).unbind()
    expected = (x * w.sigmoid()).mean(1)
    torch.testing.assert_close(ops().mix(x, w), expected, atol=0.008, rtol=0.008)
    gates = sample(length, 260)[:, 256:]
    update = sample(length, 2048)
    injected = x + (2 * (gates * 0.25).sigmoid()).unsqueeze(-1) * update[:, None]
    got = ops().inject(x.flatten(1), update, gates)
    torch.testing.assert_close(got, injected.flatten(1), atol=0.015, rtol=0.008)
    routed = sample(length, 8, 2048)
    scores = sample(length, 8).softmax(-1)
    scale = sample(length, 1025)[:, -1:]
    gold = (scores.unsqueeze(-1) * routed).sum(1) + scale.sigmoid() * update
    merged = ops().combine(routed, scores, update, scale)
    torch.testing.assert_close(merged, gold, atol=0.015, rtol=0.008)


def test_incremental_summaries_across_chunks_and_pages():
    from kazebox.cuda.cache import Batch

    torch.manual_seed(72)
    pages = sample(6, 32, 128)
    tails = sample(3, 3, 128)
    untouched = tails[1].clone()
    table = torch.tensor([[4, 1, 2], [0, 5, 3]], device="cuda")
    slots = torch.tensor([2, 0], device="cuda")
    w, inv = sample(128), torch.rand(32, device="cuda")
    chunks = [1, 1, 1, 1, 3, 126, 1, 2, 48, 88]
    keys = sample(2, sum(chunks), 5, 128)
    offset = 0
    for length in chunks:
        meta = torch.cat([slots[:, None], torch.full_like(slots[:, None], offset), table], dim=1)
        batch = Batch(meta, length, sparse=False)
        x = keys[:, offset : offset + length].reshape(-1, 5, 128)
        ops().index_update(x[:, 4], slots, batch.pos, batch.addresses, w, inv, pages, tails)
        offset += length
        n, left = divmod(offset, 4)
        if left:
            assert torch.equal(tails[slots, :left], keys[:, 4 * n : offset, 4])
        if n:
            raw = keys[:, : n * 4, 4].reshape(2, n, 4, 128)
            means = raw.float().mean(2).bfloat16().reshape(-1, 1, 128)
            pos = torch.arange(0, 4 * n, 4, device="cuda").repeat(2)
            expected = ops().qk_norm_rope(means, w, pos, inv, 1e-6)
            actual = pages[table].view(2, -1, 128)[:, :n]
            torch.testing.assert_close(actual, expected.view(2, n, 128), rtol=0, atol=0)
    assert torch.equal(tails[1], untouched)


@pytest.mark.parametrize("groups", [544, 1024, 1056])
def test_sparse_shortlist_excludes_future_groups(groups):
    from kazebox.cuda.blocks import select_blocks

    torch.manual_seed(73)
    q = sample(2, 8, 128).float().abs()
    k = sample(2, groups, 128).float().abs()
    pos = torch.tensor([2051, 2052, groups * 4 - 2, groups * 4 - 1], device="cuda")
    dots = (q @ k.transpose(1, 2)).view(4, 4, -1).sum(1)
    actual = select_blocks(q, k, pos)
    for i, length in enumerate(((pos + 1) // 4).tolist()):
        expected = dots[i, :length].topk(512).indices.sort().values
        assert torch.equal(actual[i], expected)
    if groups <= 1024:
        tied = ops().shortlist(torch.zeros_like(dots), pos)
        assert torch.equal(tied, torch.arange(512, device="cuda").expand_as(tied))
