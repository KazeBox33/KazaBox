"""Use a separate module so the stable 35B fixture is released before loading this one."""

import os

import mlx.core as mx
import pytest

from benchmarks.common import fixed_input
from kazebox import LLM, SamplingParams, snapshot
from kazebox.engine import generate

pytestmark = [
    pytest.mark.qwen4,
    pytest.mark.skipif(os.getenv("KAZEBOX_TEST_QWEN4") != "1", reason="Set KAZEBOX_TEST_QWEN4=1"),
]


@pytest.fixture(scope="module")
def llm():
    with LLM(
        snapshot.QWEN4, backend="mlx-native", enable_prefix_caching=False, max_num_seqs=3
    ) as instance:
        yield instance


def test_native_equal_and_ragged_decode_in_one_step(llm):
    prompts = [fixed_input(llm.tokenizer, n) for n in (33, 33, 45)]
    prompts[1][0] = 47
    params = SamplingParams(8, ignore_eos=True)
    model = llm.engine.model
    long = [fixed_input(llm.tokenizer, n) for n in (257, 512)]
    for jobs in (prompts[:2], prompts, long):
        results = llm.generate(jobs, params)
        for row, answer in zip(jobs, results, strict=True):
            assert answer.token_ids == generate(model, row, 8, stop_on_eos=False).tokens
    assert llm.engine.scheduler.fixed_prefill == model.chunk_size == 128
    assert llm.engine.scheduler.preemptions == 0
    assert llm.engine.blocks.hits == llm.engine.blocks.used == 0


def test_sparse_batch_tracks_both_singletons_over_all_tail_lengths(llm):
    net = llm.engine.model
    ids = fixed_input(llm.tokenizer, 2051)
    with net.create_kv_cache() as first, net.create_kv_cache() as second:
        for i in range(0, len(ids), net.chunk_size):
            net.forward(ids[i : i + net.chunk_size], state=first, cache_only=True)
            first.evaluate()
        prefix = first.snapshot()
        second.restore(prefix)
        with net.create_kv_cache() as left, net.create_kv_cache() as right:
            left.restore(prefix)
            right.restore(prefix)
            for step in range(4):
                a, b = [31 + step], [91 + step]
                actual = net.forward_batch([a, b], [first, second])
                expected = mx.stack([net.forward(a, state=left), net.forward(b, state=right)])
                assert mx.array_equal(actual, expected).item()
                for state in (first, second, left, right):
                    state.evaluate()
