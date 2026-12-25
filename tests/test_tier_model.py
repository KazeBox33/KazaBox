"""Real checkpoint tests, opt in separately for the two local Qwen4 variants."""

import asyncio
import os

import mlx.core as mx
import pytest
from aiohttp.test_utils import TestClient, TestServer

from benchmarks.common import fixed_input
from kazebox import LLM, SamplingParams, snapshot
from kazebox.engine import generate, greedy_token
from kazebox.models.qwen4 import sparse
from kazebox.models.qwen4.qsa import DecodeState
from kazebox.models.qwen4.verify import Positions, verify, verifying
from kazebox.serving.app import create_app

pytestmark = pytest.mark.qwen4


@pytest.fixture(params=[snapshot.QWEN4, snapshot.QWEN4_W4])
def streamed(request):
    flag = "KAZEBOX_TEST_W4" if request.param == snapshot.QWEN4_W4 else "KAZEBOX_TEST_QWEN4"
    if os.getenv(flag) != "1":
        pytest.skip(f"Set {flag}=1")
    previous = mx.set_cache_limit(256 << 20)
    try:
        with LLM(
            request.param,
            backend="mlx-native",
            enable_prefix_caching=False,
            max_context=8192,
            expert_cache_mib=2048,
            expert_prefetch=True,
            max_num_batched_tokens=257,
        ) as llm:
            yield llm
    finally:
        mx.set_cache_limit(previous)


def test_spans_snapshots_and_logical_reads(streamed, tmp_path):
    model = streamed.engine.model
    ids = fixed_input(streamed.tokenizer, 273)
    ids[128] = model.shape.boundary
    path = tmp_path / "session.safetensors"
    start = model.tier.metrics()["requested_bytes"]
    with model.create_kv_cache() as a, model.create_kv_cache() as b:
        whole = model.prefill(ids, a, 128)
        mid = model.tier.metrics()["requested_bytes"]
        for i in range(0, len(ids), 128):
            split = model.forward(ids[i : i + 128], state=b, cache_only=i + 128 < len(ids))
        assert model.tier.metrics()["requested_bytes"] - mid > mid - start
        assert mx.array_equal(whole, split).item()
        left, right = a.snapshot().tensors(), b.snapshot().tensors()
        assert len(left) == len(right) == 101
        assert all(mx.array_equal(left[k], right[k]).item() for k in left if left[k].size)
        a.save(path)
        b.load(path)
        expect = model.forward([33], state=a)
        actual = model.forward([33], state=b)
        assert mx.array_equal(expect, actual).item()


def test_streamed_batch_isolates_ragged_sessions(streamed):
    prompts = [fixed_input(streamed.tokenizer, n) for n in (273, 37)]
    prompts[1][0] = 47
    output = streamed.generate(prompts, SamplingParams(4, ignore_eos=True))
    for prompt, answer in zip(prompts, output, strict=True):
        expected = generate(streamed.engine.model, prompt, 4, stop_on_eos=False)
        assert answer.token_ids == expected.tokens
    assert streamed.engine.blocks.used == 0
    assert streamed.engine.scheduler.fixed_prefill == 256
    assert streamed.engine.runner.shared_batches == 1


def test_shared_reads_keep_every_session_tensor_and_logit(streamed):
    model = streamed.engine.model
    ids = fixed_input(streamed.tokenizer, 256)
    rows = [ids, [33, 44, 55], [77]]
    with (
        model.create_kv_cache() as a,
        model.create_kv_cache() as b,
        model.create_kv_cache() as c,
    ):
        model.forward([22, 44], state=b, cache_only=True)
        past = b.snapshot()
        start = model.tier.counters.requested_bytes
        logits = model.prefill_batch(rows, [a, b, c], [True, False, True])
        combined = model.tier.counters.requested_bytes - start
        assert logits[1] is None
        start = model.tier.counters.requested_bytes
        for i, state in enumerate([a, b, c]):
            with model.create_kv_cache() as ref:
                if i == 1:
                    ref.restore(past)
                expected = model.prefill(rows[i], ref, 128, cache_only=i == 1)
                if i != 1:
                    assert mx.array_equal(logits[i], expected).item()
                assert state.current.history == ref.current.history
                left, right = state.snapshot().tensors(), ref.snapshot().tensors()
                assert len(left) == len(right) == 101
                checks = [mx.array_equal(x, right[k]) for k, x in left.items() if x.size]
                assert mx.all(mx.stack(checks)).item()
        assert model.tier.counters.requested_bytes - start > combined


def test_cross_question_prefix_includes_recurrent_state(streamed, tmp_path):
    net = streamed.engine.model
    path = tmp_path / "code.safetensors"
    prompt = fixed_input(streamed.tokenizer, 259)
    saved = generate(net, prompt, 2, prefix_cache=path)
    assert saved.prefix == {"status": "saved", "tokens": 256}
    changed = prompt[:256] + [13, 24, 33, 47, 43]
    hit = generate(net, changed, 5, prefix_cache=path, stop_on_eos=False)
    assert hit.prefix == {"status": "hit", "tokens": 256}
    assert hit.tokens == generate(net, changed, 5, stop_on_eos=False).tokens


def test_http_metrics_and_release(streamed):
    async def run():
        app = create_app(lambda: streamed, model=streamed.model_id)
        async with TestClient(TestServer(app)) as client:
            messages = [{"role": "user", "content": "只输出一个数字，17加25等于多少？"}]
            response = await client.post(
                "/v1/chat/completions",
                json={"model": streamed.model_id, "messages": messages, "max_tokens": 12},
            )
            data = await response.json()
            assert data["choices"][0]["message"]["content"].strip() == "42"
            text = await (await client.get("/metrics")).text()
            stats = {k: float(v) for k, v in (line.split() for line in text.splitlines())}
            assert stats["kazebox_expert_requested_bytes"] > 0
            assert 0 < stats["kazebox_expert_cache_bytes"] <= stats["kazebox_expert_capacity_bytes"]
            assert stats["kazebox_kv_blocks_used"] == 0

    asyncio.run(run())
    net = streamed.engine.model
    assert net.tier.closed
    assert not net.layers and net.ple is None and net.head is None
    with pytest.raises(ValueError, match="Closed Qwen4"):
        net.create_kv_cache()
    net.close()  # The fixture and service both own a close path.


def test_verified_prefix_matches_each_sequential_state(streamed):
    # Two real regressions: after QSA becomes sparse, tiny gates and the BF16
    # router must not take a different reduction in multi-position verification.
    model = streamed.engine.model
    with model.create_kv_cache() as seq, model.create_kv_cache() as batch:
        model.prefill(fixed_input(streamed.tokenizer, 2057), seq, 128, cache_only=True)
        start = seq.snapshot()
        for row in (
            [118916, 154658, 248044, 141696],
            [39475, 61148, 126733, 248044, 208157, 193101],
        ):
            seq.restore(start)
            batch.restore(start)
            predicted, positions = verify(model, batch, row)
            for i, token in enumerate(row):
                assert greedy_token(model.forward([token], state=seq)).item() == predicted[i]
                current = seq.snapshot()
                prefix = positions.prefix(start, row[: i + 1])
                assert (prefix.length, prefix.history) == (current.length, current.history)
                left, right = current.tensors(), prefix.tensors()
                assert left.keys() == right.keys()
                matches = {k: mx.array_equal(x, right[k]) for k, x in left.items() if x.size}
                mx.eval(matches)
                assert not [k for k, value in matches.items() if not value.item()]


def test_exact_misses_overlap_preserves_all_scores_and_rollback(streamed):
    model = streamed.engine.model
    tier = model.tier
    tier.prefetch = False
    row = [118916, 154658, 248044, 141696]
    with model.create_kv_cache() as seq, model.create_kv_cache() as batch:
        model.prefill(fixed_input(streamed.tokenizer, 27), seq, 128, cache_only=True)
        start = seq.snapshot()
        batch.restore(start)
        tier.overlap = True
        for store in tier.stores:
            store.read_lanes = 4
        positions = Positions()
        mode = verifying.set(positions)
        try:
            scores = model.forward(row, state=batch)
            mx.eval(scores)
        finally:
            verifying.reset(mode)
        assert tier.counters.overlap_layers > 0
        # Reject the last two inputs and resume from a different token.
        batch.restore(positions.prefix(start, row[:2]))
        resumed = model.forward([47], state=batch)
        mx.eval(resumed)
        tier.overlap = False
        for store in tier.stores:
            store.read_lanes = 1
        for i, token in enumerate(row):
            expected = model.forward([token], state=seq)
            assert mx.array_equal(expected, scores[i]).item()
            if i == 1:
                keep = seq.snapshot()
        seq.restore(keep)
        assert mx.array_equal(resumed, model.forward([47], state=seq)).item()
        left, right = batch.snapshot().tensors(), seq.snapshot().tensors()
        assert len(left) == len(right) == 101
        checks = {k: mx.array_equal(x, right[k]) for k, x in left.items() if x.size}
        mx.eval(checks)
        assert not [k for k, x in checks.items() if not x.item()]


def test_lookup_matches_greedy_and_callback(streamed):
    model = streamed.engine.model
    prompt = fixed_input(streamed.tokenizer, 128)
    sequential = generate(model, prompt, 40, stop_on_eos=False)
    received = []
    output = generate(
        model, prompt, 40, lookup_window=6, stop_on_eos=False, on_token=received.append
    )
    assert sequential.tokens == output.tokens == tuple(received)
    assert output.draft["windows"] > 0
    assert output.draft["offered"] > output.draft["accepted"] > 0
    assert len(output.intervals) == 39


@pytest.mark.skipif(not sparse.SUPPORTED, reason="M5 vector reduction")
def test_sparse_decode_and_saved_state_match_masked_sdpa(streamed, monkeypatch, tmp_path):
    model = streamed.engine.model
    prompt = fixed_input(streamed.tokenizer, 4094)
    with model.create_kv_cache() as baseline, model.create_kv_cache() as fast:
        model.prefill(prompt, baseline, 128, cache_only=True)
        fast.restore(baseline.snapshot())
        for token in (13, 24, 173, 133, 248044, 43):
            with monkeypatch.context() as patch:
                patch.setattr(sparse, "SUPPORTED", False)
                expected = model.forward([token], state=baseline)
            actual = model.forward([token], state=fast)
            assert mx.array_equal(expected, actual).item()
            assert isinstance(fast.current.layers[3], DecodeState) == (fast.length >= 4096)
            left, right = fast.snapshot().tensors(), baseline.snapshot().tensors()
            assert len(left) == len(right) == 101 and fast.current.nbytes == baseline.current.nbytes
            checks = {k: mx.array_equal(x, right[k]) for k, x in left.items() if x.size}
            mx.eval(checks)
            assert not [k for k, x in checks.items() if not x.item()]
        path = tmp_path / "split.safetensors"
        fast.save(path)
        baseline.load(path)
        # Equal lengths do not imply equal storage boundaries after a restore.
        y = model.forward_batch([[20], [20]], [fast, baseline])
        assert mx.array_equal(y[0], y[1]).item()
        a = model.prefill([31, 32, 33], fast, 2)
        b = model.forward([31, 32], state=baseline)
        b = model.forward([33], state=baseline)
        assert mx.array_equal(a, b).item()
