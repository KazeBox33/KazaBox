from collections import defaultdict
from dataclasses import replace

import mlx.core as mx
import pytest

from kazebox import LLMEngine, SamplingParams
from kazebox.backends.metal import MetalOps
from kazebox.engine import generate
from kazebox.models.qwen3 import Qwen3


@pytest.fixture
def model(mini):
    model = Qwen3(mini.weights, MetalOps())
    yield model
    for pool in model.page_pools:
        assert pool.num_free_pages == pool.num_pages


def fixed(n):
    return SamplingParams(max_tokens=n, ignore_eos=True)


def drain(engine):
    outputs = defaultdict(list)
    for _ in range(100):
        if not engine.has_unfinished_requests():
            return dict(outputs)
        for event in engine.step():
            outputs[event.request_id].append(event.token_id)
    pytest.fail("scheduler stalled")


def test_decode_priority_and_chunked_admission(model, monkeypatch):
    with LLMEngine(model, max_num_seqs=2, max_num_batched_tokens=4) as engine:
        plans = []
        run = engine.runner.run

        def trace(plan):
            plans.append((len(plan.decode), [n for _, n in plan.prefill]))
            assert plan.num_tokens <= 4
            yield from run(plan)

        monkeypatch.setattr(engine.runner, "run", trace)
        a = engine.add_request([1, 2], fixed(4))
        assert engine.step()[0].request_id == a
        b = engine.add_request([4] * 7, fixed(2))
        c = engine.add_request([5, 6], fixed(1))
        result = drain(engine)
        assert plans == [(0, [2]), (1, [3]), (1, [3]), (1, [1]), (1, [2])]
        assert {i: len(tokens) for i, tokens in result.items()} == {a: 3, b: 2, c: 1}
        assert engine.step() == []


def test_prefix_is_shared_but_tail_is_private(model):
    prefix = [12] * 128
    with LLMEngine(model, max_blocks=3) as engine:
        engine.add_request(prefix + [8], fixed(1))
        drain(engine)
        a = engine.add_request(prefix + [9], fixed(5))
        b = engine.add_request(prefix + [10], fixed(5))
        first = engine.step()
        assert engine.blocks.hits == 256 and engine.blocks.used == 3
        ra, rb = engine.scheduler.running
        for ka, kb in zip(ra.kv_cache.paged_layers, rb.kv_cache.paged_layers, strict=True):
            assert ka.page_ids[0] == kb.page_ids[0]
            assert ka.page_ids[1] != kb.page_ids[1]
            with pytest.raises(ValueError, match="shared"):
                ka.rewind(2)
        second = engine.step()
        assert engine.abort_request(a) and not engine.abort_request(a)
        assert engine.blocks.used == 2
        actual = [first[1].token_id, second[1].token_id, *drain(engine)[b]]
        assert engine.blocks.used == 1
    expected = generate(model, prefix + [10], 5, stop_on_eos=False)
    assert tuple(actual) == expected.tokens


def test_full_hit_replays_last_page_and_cold_blocks_are_evictable(model):
    with LLMEngine(model, max_blocks=1) as engine:
        for k in [1, 1, 2, 1]:
            engine.add_request([k] * 128, fixed(1))
            drain(engine)
            assert engine.blocks.used == len(engine.blocks.prefixes) == 1
        assert engine.blocks.hits == 0


def test_duplicate_cold_pages_coalesce_after_the_step(model):
    with LLMEngine(model, max_blocks=4) as engine:
        for suffix in [1, 2]:
            engine.add_request([4] * 128 + [suffix], fixed(2))
        engine.step()
        assert engine.blocks.used == 3
        assert engine.blocks.hits == 0  # Saved memory, not computation.
        assert not engine.blocks.reserve(2)
        assert len(engine.blocks.prefixes) == 1
        drain(engine)
        assert engine.blocks.used == 1


def test_evict_suffix_before_its_reusable_parent(model):
    model.shape = replace(model.shape, limit=512)
    with LLMEngine(model, max_blocks=2) as engine:
        engine.add_request([1] * 256, fixed(1))
        drain(engine)
        assert engine.blocks.reserve(1)
        engine.add_request([1] * 128 + [2], fixed(1))
        drain(engine)
        assert engine.blocks.hits == 128


def test_chained_hash_checks_parent_even_on_collision(model, monkeypatch):
    model.shape = replace(model.shape, limit=512)
    monkeypatch.setattr("kazebox.block_manager.hash", lambda key: 1, raising=False)
    with LLMEngine(model, max_blocks=5, max_num_batched_tokens=96) as engine:
        for first in [1, 2, 1, 2]:
            engine.add_request([first] * 128 + [3] * 128 + [4], fixed(1))
            drain(engine)
        assert engine.blocks.hits == 2 * 256
        assert len(engine.blocks.prefixes) == 4
        assert all(len(tokens) == 128 for parent, tokens in engine.blocks.prefixes)
        assert engine.blocks.reserve(5)
        assert not engine.blocks.used


@pytest.mark.parametrize("budget", [1, 7, 128])
def test_tight_budget_keeps_request_ids_and_output_order(model, budget):
    prompts = [[7, 8], [7], [11, 12, 13], [7] * 19, [5] * 11]
    with LLMEngine(model, max_num_seqs=4, max_num_batched_tokens=budget) as engine:
        for i, ids in enumerate(prompts):
            engine.add_request(ids, fixed(i + 1))
        output = drain(engine)
    for i, ids in enumerate(prompts):
        assert tuple(output[i]) == generate(model, ids, i + 1, stop_on_eos=False).tokens


@pytest.mark.parametrize("cache", [True, False])
def test_preempt_replay_never_reemits_tokens(model, cache):
    prompts = [[i] * 127 for i in [1, 2]]
    with LLMEngine(model, max_blocks=3, enable_prefix_caching=cache) as engine:
        for prompt in prompts:
            engine.add_request(prompt, fixed(6))
        output = drain(engine)
        assert engine.scheduler.preemptions == 1
    for i, prompt in enumerate(prompts):
        expected = generate(model, prompt, 6, stop_on_eos=False)
        assert tuple(output[i]) == expected.tokens


def test_mixed_sampling_and_cancellation(model):
    with LLMEngine(model, max_num_seqs=2) as engine:
        greedy = engine.add_request([4], fixed(4))
        sampled = engine.add_request([15, 8], SamplingParams(4, 0.7, True))
        waiting = engine.add_request([7], fixed(1))
        events = engine.step()
        assert engine.abort_request(waiting)
        ids = [events[0].token_id]
        out = drain(engine)
        ids.extend(out[greedy])
        assert len(out[sampled]) == 3 and waiting not in out
    assert tuple(ids) == generate(model, [4], 4, stop_on_eos=False).tokens


def test_failure_releases_cached_and_running_pages(model, monkeypatch):
    with LLMEngine(model) as engine:
        engine.add_request([1] * 130, fixed(3))
        engine.step()
        assert engine.blocks.used == 2

        def fail(*args):
            raise RuntimeError("injected")

        monkeypatch.setattr(engine.runner, "decode", fail)
        with pytest.raises(RuntimeError, match="injected"):
            engine.step()
        assert not engine.has_unfinished_requests() and not engine.blocks.used


def test_reject_impossible_request_before_enqueue(model):
    with LLMEngine(model, max_blocks=1) as engine:
        with pytest.raises(ValueError, match="max_blocks"):
            engine.add_request([2] * 128, fixed(2))
        assert not engine.has_unfinished_requests()
        with pytest.raises(ValueError):
            engine.add_request([model.shape.vocab])
        with pytest.raises(ValueError):
            SamplingParams(temperature=float("nan"))


def test_eos_releases_immediately(model, monkeypatch):
    with LLMEngine(model) as engine:
        engine.add_request([1, 2])
        monkeypatch.setattr("kazebox.model_runner.sample", lambda *a: mx.array([model.shape.eos]))
        (event,) = engine.step()
        assert event.finish_reason == "eos"
        assert not engine.has_unfinished_requests() and not engine.blocks.used


@pytest.mark.parametrize("budget", [64, 128, 256])
def test_cold_shared_prefill_stops_at_publish_boundary(model, budget):
    # Exercise CUDA's opt-in policy with a real Metal cache and forward pass.
    with LLMEngine(model, max_blocks=5, max_num_batched_tokens=budget) as engine:
        engine.blocks.coalesce_prefix = True
        common = [8] * 128
        a, b, c = [engine.add_request(common + [n], fixed(3)) for n in (9, 10, 11)]
        out = drain(engine)
        assert engine.scheduler.shared_prefix_steps == 1
        assert engine.blocks.hits == 2 * 128
        for key, n in zip((a, b, c), (9, 10, 11), strict=True):
            ref = generate(model, common + [n], 3, stop_on_eos=False)
            assert tuple(out[key]) == ref.tokens


def test_cancel_prefix_owner_after_publish(model):
    with LLMEngine(model, max_blocks=4, max_num_batched_tokens=256) as engine:
        engine.blocks.coalesce_prefix = True
        common = [10] * 128
        first = engine.add_request(common + [11], fixed(2))
        second = engine.add_request(common + [12], fixed(2))
        assert not engine.step()
        assert engine.abort_request(first)
        assert list(drain(engine)) == [second]
        assert engine.blocks.hits == 128
