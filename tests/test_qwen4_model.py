"""Opt-in real-weight P2 acceptance tests, including mixed QSA and recurrent state."""

import asyncio
import json
import os

import mlx.core as mx
import pytest
from aiohttp.test_utils import TestClient, TestServer

from benchmarks.common import fixed_input
from kazebox import LLM, LLMEngine, SamplingParams, snapshot
from kazebox.cli import encode
from kazebox.engine import generate
from kazebox.serving.app import create_app

pytestmark = [
    pytest.mark.qwen4,
    pytest.mark.skipif(os.getenv("KAZEBOX_TEST_QWEN4") != "1", reason="Set KAZEBOX_TEST_QWEN4=1"),
]


@pytest.fixture(scope="module")
def llm():
    previous = mx.set_cache_limit(256 << 20)
    try:
        with LLM(snapshot.QWEN4) as instance:
            yield instance
    finally:
        mx.set_cache_limit(previous)


def prompt(llm, text):
    return encode(llm.tokenizer, text, model_id=llm.model_id)


def equal_state(a, b):
    assert a.history == b.history and a.length == b.length
    left, right = a.tensors(), b.tensors()
    assert len(left) == len(right) == 101
    same = {k: mx.array_equal(value, right[k]) for k, value in left.items() if value.size}
    mx.eval(same)
    assert not [k for k, v in same.items() if not v.item()]


def test_actual_chat_and_eos(llm):
    ids = prompt(llm, "只输出一个数字，17加25等于多少？")
    (answer,) = llm.generate([ids], SamplingParams(12))
    assert answer.text.strip() == "42" and answer.finish_reason == "eos"
    assert answer.token_ids[-1] in (248044, 248046)
    assert llm.engine.model.eos_token_ids == {248044, 248046}


def test_split_non_aligned_snapshots_and_branch_isolation(llm, tmp_path):
    model = llm.engine.model
    tokens = fixed_input(llm.tokenizer, 137)
    tokens[4] = model.shape.boundary
    with model.create_kv_cache() as session:
        expected = model.forward(tokens, state=session)
        whole = session.snapshot()
    for cut in (1, 5, 31, 128, 136):
        with model.create_kv_cache() as s:
            model.forward(tokens[:cut], state=s, cache_only=True)
            past = s.snapshot()
            scores = model.forward(tokens[cut:], state=s)
            assert mx.array_equal(scores, expected).item()
            equal_state(s.snapshot(), whole)
            s.restore(past)
            model.forward([321, 987], state=s)
            s.restore(past)
            assert s.length == cut
            if cut in (31, 128):
                path = tmp_path / f"state-{cut}.safetensors"
                s.save(path)
                with model.create_kv_cache() as other:
                    other.load(path)
                    equal_state(past, other.snapshot())
                    logits = model.forward(tokens[cut:], state=other)
                    assert mx.array_equal(logits, expected).item()
            assert mx.array_equal(model.forward(tokens[cut:], state=s), expected).item()


def test_sparse_transition_split(llm):
    model = llm.engine.model
    tokens = fixed_input(llm.tokenizer, 2071)
    with model.create_kv_cache() as state:
        for i in range(0, 2048, 128):
            model.forward(tokens[i : i + 128], state=state, cache_only=True)
            state.evaluate()
        saved = state.snapshot()
        expected = model.forward(tokens[2048:], state=state)
        after = state.snapshot()
        state.restore(saved)
        for end in (2051, 2052, 2053, 2071):
            logits = model.forward(tokens[state.length : end], state=state)
            state.evaluate(logits)
            qsa = state.current.layers[3]
            assert qsa.summaries.shape[2] == end // 4 and qsa.tail.shape[1] == end % 4
        equal_state(state.snapshot(), after)
        assert mx.array_equal(expected, logits).item()


def test_ragged_and_equal_decode_match_singletons(llm):
    model = llm.engine.model
    prompts = [fixed_input(llm.tokenizer, n) for n in (33, 33, 42)]
    prompts[1][3] = 44
    for count in (2, 3):
        states = [model.create_kv_cache() for _ in range(count)]
        try:
            for state, ids in zip(states, prompts[:count], strict=True):
                model.forward(ids, state=state, cache_only=True)
                state.evaluate()
            inputs = [[31 + i] for i in range(count)]
            scores = model.forward_batch(inputs, states)
            for i, state in enumerate(states):
                row = prompts[i] + inputs[i]
                with model.create_kv_cache() as s:
                    expected = model.forward(row, state=s)
                    assert mx.array_equal(scores[i], expected).item()
                    equal_state(state.snapshot(), s.snapshot())
        finally:
            for state in states:
                state.close()


def test_busy_prefix_preemption_and_abort(llm):
    model = llm.engine.model
    prefix = fixed_input(llm.tokenizer, 128)
    prompts = [prefix + [29], prefix + [71, 72]]
    with LLMEngine(model) as engine:
        engine.add_request(prefix, SamplingParams(1))
        engine.step()
        cancelled = engine.add_request(prefix + [30], SamplingParams(16))
        engine.step()
        assert engine.abort_request(cancelled)
        assert engine.blocks.used == 0
        answers = {
            engine.add_request(row, SamplingParams(3, ignore_eos=True)): [] for row in prompts
        }
        while engine.has_unfinished_requests():
            for event in engine.step():
                answers[event.request_id].append(event.token_id)
        assert engine.blocks.hits == 3 * 128
        assert 0 < engine.blocks.allocated_bytes <= engine.budget.kv_bytes
        for row, answer in zip(prompts, answers.values(), strict=True):
            assert tuple(answer) == generate(model, row, 3, stop_on_eos=False).tokens
    assert engine.blocks.allocated_bytes == 0

    # Both requests fit, but the older one needs its second block at token 129.
    with LLMEngine(
        model, max_blocks=2, max_num_batched_tokens=256, enable_prefix_caching=False
    ) as engine:
        jobs = [prefix, [77, 78, 79]]
        output = {engine.add_request(row, SamplingParams(4, ignore_eos=True)): [] for row in jobs}
        while engine.has_unfinished_requests():
            for event in engine.step():
                output[event.request_id].append(event.token_id)
        assert engine.scheduler.preemptions == 1 and engine.blocks.used == 0
        for row, answer in zip(jobs, output.values(), strict=True):
            assert tuple(answer) == generate(model, row, 4, stop_on_eos=False).tokens


def test_unaligned_prefix_can_resume_without_replaying_the_first_block(llm):
    model = llm.engine.model
    ids = fixed_input(llm.tokenizer, 257)
    with LLMEngine(model, max_num_batched_tokens=127) as engine:
        original = engine.add_request(ids, SamplingParams(1))
        assert engine.step() == [] and engine.step() == []
        assert list(engine.blocks.prefixes) == [tuple(ids[:254])]
        assert engine.abort_request(original)
        engine.add_request(ids, SamplingParams(1))
        (event,) = engine.step()
        assert engine.blocks.hits == 254
        assert event.token_id == generate(model, ids, 1).tokens[0]


def test_streaming_http(llm):
    async def run():
        async with TestClient(TestServer(create_app(lambda: llm, model=llm.model_id))) as client:
            info = await (await client.get("/v1/models")).json()
            assert info["data"][0]["id"] == snapshot.QWEN4
            msg = [{"role": "user", "content": "只输出一个数字，17加25等于多少？"}]
            spec = dict(model=snapshot.QWEN4, messages=msg, max_tokens=10, stream=True)
            response = await client.post("/v1/chat/completions", json=spec)
            assert response.status == 200
            body = await response.text()
            assert body.endswith("data: [DONE]\n\n")
            samples = [
                json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")
            ]
            answer = "".join(msg["choices"][0]["delta"].get("content", "") for msg in samples)
            assert answer.strip() == "42"
            assert samples[-1]["choices"][0]["finish_reason"] == "stop"

    asyncio.run(run())
