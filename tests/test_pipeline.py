from collections import defaultdict
from dataclasses import replace

import mlx.core as mx
import pytest

from kazebox import LLMEngine, SamplingParams
from kazebox.backends.metal import MetalOps
from kazebox.extensions import prefill
from kazebox.models.qwen3 import Qwen3
from kazebox.models.weights import W4

pytestmark = pytest.mark.skipif(not prefill.SUPPORTED, reason="Requires M5 Metal extension")


@pytest.fixture
def model(mini):
    # Expand only the attention projections from 2:1 to Qwen3-4B's 4:1 GQA.
    def twice(w, axis):
        return W4(*(mx.concat([x, x], axis=axis) for x in (w.packed, w.scales, w.biases)))

    blocks = tuple(replace(b, q=twice(b.q, 0), out=twice(b.out, 1)) for b in mini.weights.blocks)
    weights = replace(mini.weights, shape=replace(mini.shape, heads=4), blocks=blocks)
    m = Qwen3(weights, MetalOps())
    yield m
    assert all(p.num_pages == p.num_free_pages for p in m.page_pools)


@pytest.mark.parametrize("replace_row", [False, True])
def test_lookahead_matches_sync_on_page_boundary_and_cancellation(model, replace_row):
    def run(enabled):
        outputs = defaultdict(list)
        with LLMEngine(model, enable_async_decode=enabled, max_num_seqs=2) as engine:
            params = SamplingParams(8, ignore_eos=True)
            engine.add_request([11] * 126, params)
            second = engine.add_request([11] * 126, params)
            step = 0
            while engine.has_unfinished_requests():
                step += 1
                for event in engine.step():
                    outputs[event.request_id].append(event.token_id)
                if step == 2:
                    assert (engine.runner.pending is not None) == enabled
                    assert not engine.blocks.prefixes  # The future full page is not visible.
                    for request in engine.scheduler.running:
                        assert request.offset == 127
                        assert all(c.offset == 127 for c in request.kv_cache.paged_layers)
                    if replace_row:
                        assert engine.abort_request(second)
                        engine.add_request([15, 9], params)
                if step == 3:
                    assert engine.runner.pending is None
                    assert len(engine.blocks.prefixes) == 1
            assert engine.runner.pending is None
        return dict(outputs)

    assert run(True) == run(False)


def test_close_with_lookahead_does_not_leak_or_advance(model):
    for _ in range(2):
        with LLMEngine(model) as engine:
            engine.add_request([7], SamplingParams(6, ignore_eos=True))
            engine.step()
            engine.step()
            assert engine.runner.pending is not None
        assert not engine.blocks.used and engine.runner.pending is None
