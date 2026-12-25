"""Numerical contract: a fixed prompt shape, followed by single-token replay."""

import os
from types import SimpleNamespace

import mlx.core as mx
import pytest

from benchmarks.common import fixed_input
from kazebox import LLM, LLMEngine, SamplingParams, snapshot
from kazebox.engine import generate
from kazebox.models.qwen4.runtime import make_runtime


def test_only_aligned_prompt_slices_are_reusable():
    model = SimpleNamespace(
        stable=False, replay=True, chunk_size=128, shape=SimpleNamespace(limit=4096)
    )
    _, _, blocks = make_runtime(model, 2, 144, 5, True)
    assert blocks.fixed_prefill == 128
    req = SimpleNamespace(
        prompt_length=540,
        tokens=list(range(540)),
        kv_cache=SimpleNamespace(snapshot=lambda: "state"),
    )
    for req.offset, count in [(128, 128), (256, 128), (333, 77), (540, 28)]:
        blocks.publish(req, count)
    assert list(map(len, blocks.prefixes)) == [128, 256]
    assert blocks.reserve(5) and not blocks.reserve(6)


@pytest.mark.qwen4
@pytest.mark.skipif(os.getenv("KAZEBOX_TEST_QWEN4") != "1", reason="Requires Qwen4")
def test_fast_prefix_and_preempted_decode():
    previous = mx.set_cache_limit(256 << 20)
    try:
        with LLM(snapshot.QWEN4, backend="mlx-replay") as llm:
            model = llm.engine.model
            ids = fixed_input(llm.tokenizer, 267)
            params = SamplingParams(6, ignore_eos=True)
            llm.generate([ids], params)
            changed = [*ids[:256], 33, 55, 90]
            result = llm.generate([changed], params)[0]
            assert llm.engine.blocks.hits == 256
            assert result.token_ids == generate(model, changed, 6, stop_on_eos=False).tokens
            # The second row emits tokens, loses its prefix, then recomputes.
            rows = [ids[:126], ids[6:131]]
            with LLMEngine(model, max_blocks=2, max_num_batched_tokens=256) as engine:
                out = {engine.add_request(row, params): [] for row in rows}
                while engine.has_unfinished_requests():
                    for event in engine.step():
                        out[event.request_id].append(event.token_id)
                assert engine.scheduler.preemptions > 0 and not engine.blocks.used
                for row, tokens in zip(rows, out.values(), strict=True):
                    assert tuple(tokens) == generate(model, row, 6, stop_on_eos=False).tokens
    finally:
        mx.set_cache_limit(previous)
