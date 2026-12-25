"""Portable checks for the scheduler/vLLM timing contract (no model required)."""

from types import SimpleNamespace

import pytest

from benchmarks.common import cuda_prompts, timing, token_digest
from benchmarks.cuda_vllm import trial


def test_burst_metrics_use_first_and_last_token_per_request():
    rows = [[1, 2, 3], [2, 3, 6]]
    assert timing(0, 6, rows, 3) == {
        "ttft_ms": 1500,
        "last_ttft_ms": 2000,
        "decode_per_request": 0.75,
        "total_tps": 1,
    }
    with pytest.raises(ValueError, match="requested"):
        timing(0, 6, rows, 4)


def test_shared_prefix_control_changes_only_suffix():
    tokenizer = SimpleNamespace(encode=lambda s, **_: SimpleNamespace(ids=list(s.encode())))
    rows = cuda_prompts(tokenizer, 3, 256, shared_prefix=True)
    control = cuda_prompts(tokenizer, 3, 256)
    assert rows[0] == control[0]
    assert len({tuple(r[:-1]) for r in rows}) == 1
    assert len({r[-1] for r in rows}) == 3
    assert len({r[0] for r in control}) == 3
    assert token_digest(rows) != token_digest(control)
    with pytest.raises(ValueError, match="fixed"):
        cuda_prompts(tokenizer, 3, 256, True, shared_prefix=True)


def test_native_vllm_delta_order_and_empty_prefill():
    class Engine:
        ids = []
        steps = iter([[], [6], [9]])
        count = 3

        def add_request(self, key, prompt, params):
            self.ids.append((key, prompt["prompt_token_ids"][0]))

        def has_unfinished_requests(self):
            return self.count > 0

        def step(self):
            self.count -= 1
            tokens = next(self.steps)
            return [
                SimpleNamespace(
                    request_id=key, outputs=[SimpleNamespace(token_ids=[t + i for t in tokens])]
                )
                for key, i in reversed(self.ids)
            ]

    stats, result = trial(Engine(), [[1], [2]], SimpleNamespace(max_tokens=2), "run")
    assert result == [[7, 10], [8, 11]]
    assert stats["total_tps"] > 0
