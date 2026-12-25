"""Draft K/V may be approximate. Target state, output and EOS may not."""

import os
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from kazebox.engine import generate
from kazebox.models.qwen4 import Qwen4, verify
from kazebox.models.qwen4.mtp import MTP, sketch
from kazebox.models.qwen4.mtp_weights import PackedExperts
from kazebox.models.qwen4.weights import Matrix, Shape


def harness(monkeypatch, guesses, confidence=1.0):
    model = Qwen4.__new__(Qwen4)
    model.shape = Shape(layers=0, vocab=32)
    model._owner = object()
    model.stable = False
    model.tier = None
    model.eos_token_ids = {10}
    model.revision, model.backend = "stub", "mlx-native"
    head = MTP.__new__(MTP)
    proposals = iter(guesses)
    calls = []

    def predict(model, hidden, ids, start, cache):
        calls.append((start, ids[0].tolist(), cache, hidden.flatten().tolist()))
        return (
            hidden[:, -1:] * 0,
            mx.array([[next(proposals)]]),
            start + ids.size,
            mx.array(confidence),
        )

    def forward(tokens, *, state, hidden=None):
        state.current = replace(
            state.current, length=state.length + len(tokens), window=mx.zeros(1)
        )
        if hidden is not None:
            hidden.append(mx.array(tokens).reshape(1, -1, 1))
        return (mx.arange(32) == tokens[-1] + 1).astype(mx.float32)

    def score(model, state, row):
        before = state.current
        state.current = replace(before, length=before.length + len(row))

        def prefix(previous, accepted):
            assert previous is before
            return replace(previous, length=before.length + len(accepted))

        return [x + 1 for x in row], SimpleNamespace(
            hidden=mx.array(row).reshape(1, -1, 1), prefix=prefix
        )

    model.forward = forward
    head.predict = predict
    monkeypatch.setattr(verify, "verify", score)
    return model, head, calls


def test_reject_then_realign_real_residual_and_kv(monkeypatch):
    model, head, calls = harness(monkeypatch, [6, 17, 8, 9])
    tokens = []
    result = generate(model, [2, 3, 4], 9, mtp=head, mtp_depth=2, on_token=tokens.append)
    assert result.finish_reason == "eos" and result.tokens == (5, 6, 7, 8, 9, 10)
    assert tokens == [5, 6, 7, 8, 9] and result.draft["accepted"] == 3
    assert calls[0] == (0, [3, 4, 5], None, [2, 3, 4])
    assert calls[1] == (3, [6], 3, [0])
    assert calls[2] == (3, [6, 7], 3, [5, 6])


@pytest.mark.parametrize("limit", [1, 2, 3, 7])
def test_low_confidence_takes_only_direct_steps(monkeypatch, limit):
    model, head, calls = harness(monkeypatch, [29] * 6, confidence=0.01)
    result = generate(model, [2, 3, 4], limit, mtp=head, stop_on_eos=False)
    assert result.tokens == tuple(range(5, 5 + limit))
    assert result.draft["skipped"] == len(calls) == max(0, limit - 2)
    assert not result.draft["offered"]
    for start, ids, cache, h in calls[1:]:
        assert start == cache and ids == [h[0] + 1]


def test_mtp_rejects_mixed_contracts(monkeypatch):
    model, head, _ = harness(monkeypatch, [])
    for kwargs in ({"lookup_window": 4}, {"mtp_depth": 4}):
        with pytest.raises(ValueError, match="MTP"):
            generate(model, [2], 2, mtp=head, **kwargs)
    model.stable = True
    with pytest.raises(ValueError, match="native"):
        generate(model, [2], 2, mtp=head)


@pytest.mark.parametrize("tail", [[4], [2, 3, 4]])
def test_prefix_hit_seeds_only_fresh_pairs_at_absolute_position(monkeypatch, tmp_path, tail):
    from kazebox.models.qwen4.state import SessionState

    model, head, calls = harness(monkeypatch, [6, 17])

    def restore(state, model, prompt, chunk, path):
        state.current = replace(state.current, length=128)
        return "hit"

    monkeypatch.setattr(SessionState, "prepare_prefix", restore)
    got = generate(
        model, [1] * 128 + tail, 4, mtp=head, prefix_cache=tmp_path / "prefix.safetensors"
    )
    assert got.tokens == (5, 6, 7, 8)
    assert got.prefix == {"status": "hit", "tokens": 128}
    assert calls[0] == (128, [*tail[1:], 5], None, tail)


def test_sketch_does_not_mutate_target_and_rechecks_shortlist():
    mx.random.seed(91)
    x = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
    weights = mx.random.normal((512, 512)).astype(mx.bfloat16)
    weights[237] = x[0, 0]
    head = Matrix(*mx.quantize(weights, group_size=64, bits=4), bits=4, stable=False)
    baseline = head(x)
    mtp = MTP.__new__(MTP)
    mtp.index = sketch(head)
    token, confidence = mtp.pick(head, x)
    assert token.item() == 237 and confidence.item() > 0.99
    assert mx.array_equal(head(x), baseline).item()
    assert mtp.index.packed.nbytes == head.packed.nbytes // 2


def test_packed_mtp_walsh_rotation_and_both_codecs():
    # A scaled impulse in each 128-wide subvector transforms to a vector of ones.
    x = mx.tile(mx.arange(128) == 0, (1, 16)).astype(mx.float32) * 128**0.5
    s2 = np.zeros((1024 * 8, 70), np.uint8)
    s3 = np.zeros((1024 * 8, 102), np.uint8)
    for data in [s2, s3]:
        data[:, :2] = np.array([0.5], dtype=np.float16).view(np.uint8)
        data[:, 2:6] = 255
    s2[:, 7::2] = 1
    s3[:, 6:70] = 0b11100100
    s3[:, 70:] = 0b00001111
    book = mx.ones(2048, mx.uint8)
    banks = mx.array(np.concatenate([s2.ravel(), s3.ravel()]))
    offsets = mx.array([[0, 0, 70], [s2.nbytes, s2.nbytes, 102]], mx.uint32)
    experts = PackedExperts(banks, offsets, book)
    ids = mx.array([[[0, 1] * 4]], mx.uint32)
    scores = experts.project(x, ids)
    np.testing.assert_allclose(np.array(scores[0, 0, ::2]), 768, atol=1e-3)
    np.testing.assert_allclose(np.array(scores[0, 0, 1::2]), 0, atol=1e-3)
    down = experts.project(mx.tile(x[:, :512], (8, 1)), mx.ones_like(ids), down=True)
    np.testing.assert_allclose(np.array(down), 0, atol=1e-3)


@pytest.mark.qwen4
@pytest.mark.skipif(
    not os.environ.get("KAZEBOX_TEST_MTP"), reason="Set KAZEBOX_TEST_MTP to the head directory"
)
def test_real_sidecar_matches_target_at_every_depth():
    from benchmarks.common import fixed_input
    from kazebox import snapshot
    from kazebox.cli import encode

    path = snapshot.resolve(snapshot.QWEN4)
    tok = snapshot.tokenizer(path)
    head = MTP(os.environ["KAZEBOX_TEST_MTP"])
    old = mx.set_cache_limit(256 << 20)
    try:
        with Qwen4.load(path, stable=False) as net:
            head.prepare(net)
            for ids in (
                encode(tok, "Implement Python binary search.", model_id=snapshot.QWEN4),
                fixed_input(tok, 131),
            ):
                reference = generate(net, ids, 22)
                for depth in (0, 1, 2, 3):
                    got = generate(net, ids, 22, mtp=head, mtp_depth=depth)
                    assert (
                        got.tokens == reference.tokens
                        and got.finish_reason == reference.finish_reason
                    )
                    assert got.draft["windows"] + got.draft["skipped"] > 0
    finally:
        mx.set_cache_limit(old)
