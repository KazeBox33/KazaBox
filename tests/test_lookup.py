"""Small deterministic tests for greedy windows, rejection and session rollback."""

from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import pytest

from kazebox.engine import generate, greedy_token
from kazebox.models.qwen4 import Qwen4
from kazebox.models.qwen4 import verify as verifier
from kazebox.models.qwen4.verify import Suffix, numbered_suffix, verify, verifying
from kazebox.models.qwen4.weights import Router, Shape


def test_numbered_proposals_check_separator_and_handle_carry():
    # 8, 9, 10, 11 ... with two separator tokens.
    ids = [23, 81, 82, 24, 81, 82]
    assert numbered_suffix(ids, 6) == [16, 15, 81, 82, 16, 16]
    assert numbered_suffix(ids + [16], 4) == [15, 81, 82, 16]
    assert not numbered_suffix([23, 81, 82, 21, 81, 82], 4)
    assert not numbered_suffix([23, 81, 82, 24, 80, 82], 4)


def test_suffix_only_offers_tokens_seen_in_this_request():
    suffix = Suffix([1, 2, 3, 4, 5, 6, 7, 8], 6)
    assert suffix.propose(100) == []
    suffix.extend([1, 2, 3, 4, 5])
    assert suffix.propose(4) == [6, 7, 8]
    assert suffix.propose(2) == [6]
    assert not suffix.propose(1)
    repeated = Suffix([1, 2, 3, 4] * 4, 4)
    assert repeated.propose(4) == [1, 2, 3]
    # Skip one changing field, but stop as soon as the two sources disagree.
    field = Suffix([1, 2, 3, 41, 7, 8, 5, 1, 2, 3, 29, 7, 8, 9, 1, 2, 3, 18], 6)
    assert field.propose(6) == [7, 8]


@pytest.mark.parametrize("width", [2, 4, 6, 8])
def test_bf16_router_and_greedy_verification(width):
    mx.random.seed(71)
    x = mx.random.normal((1, width, 2048)).astype(mx.bfloat16)
    router = Router(mx.random.normal((256, 2048)).astype(mx.bfloat16), False)
    rows = [router(x[:, i : i + 1]) for i in range(width)]
    flag = verifying.set(True)
    try:
        batch = router(x)
    finally:
        verifying.reset(flag)
    assert mx.array_equal(batch, mx.concatenate(rows, axis=1)).item()
    assert greedy_token(batch).flatten().tolist() == [greedy_token(row).item() for row in rows]


def dummy():
    net = Qwen4.__new__(Qwen4)
    net.shape, net._owner, net.revision, net.backend, net.stable = (
        Shape(),
        object(),
        "stub",
        "test",
        False,
    )
    return net


def test_failed_verification_restores_state_and_mode():
    net = dummy()

    def fail(rows, states):
        assert verifying.get() is not None
        states[0].current = replace(states[0].current, length=len(rows[0]))
        raise OSError("read failed")

    with net.create_kv_cache() as state:
        initial = state.current
        net.forward_batch = fail
        with pytest.raises(OSError):
            verify(net, state, [1, 2, 3])
        assert state.current is initial and verifying.get() is None


def test_eos_inside_accepted_window_and_remaining_one(monkeypatch):
    net = dummy()
    net.eos_token_ids = {7}
    net.forward = lambda row, *, state: mx.arange(6)

    def accept(model, state, tokens):
        assert tokens == [5, 6, 7, 8]
        return [6, 7, 8, 9], None

    monkeypatch.setattr(verifier, "verify", accept)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4]
    stream = []
    result = generate(net, prompt, 5, lookup_window=4, on_token=stream.append)
    assert result.tokens == (5, 6, 7) and result.finish_reason == "eos"
    assert stream == [5, 6] and len(result.intervals) == 2
    for length in [1, 2]:
        result = generate(net, prompt, length, lookup_window=4)
        assert result.tokens == (5,) * length and result.draft["offered"] == 0
    net.stable = True
    with pytest.raises(ValueError, match="mlx-native"):
        generate(net, prompt, 5, lookup_window=4)


def test_rollback_includes_input_but_not_first_rejected_guess(monkeypatch):
    expected = object()
    prefix = object()
    state = SimpleNamespace(current=expected)
    state.restore = lambda x: setattr(state, "current", x)

    def take(start, tokens):
        assert start is expected and tokens == [5, 6]
        return prefix

    def reject(net, state, row):
        state.current = None
        return [6, 31, 8, 9], SimpleNamespace(prefix=take)

    monkeypatch.setattr(verifier, "verify", reject)
    suffix = Suffix([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5], 4)
    assert suffix.step(None, state, 5) == [6, 31]
    assert state.current is prefix
    assert (suffix.stats.offered, suffix.stats.accepted) == (3, 1)
