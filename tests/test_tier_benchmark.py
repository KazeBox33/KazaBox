from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import context
from benchmarks.context import guard_spans, needle
from benchmarks.dialogue import summary
from benchmarks.local_tasks import Task
from benchmarks.tiering import replay


def test_replay_respects_union_and_keeps_phases():
    trace = [("prefill", [[0, 0, 1], [1, 1]]), ("decode", [[0, 1, 1, 2], [0, 1]])]
    data = replay(trace, [100, 10], [1, 0])
    assert data["prefill"] == {"requested": 210, "hits": 0, "hit_rate": 0.0}
    assert data["decode"] == {"requested": 320, "hits": 100, "hit_rate": 100 / 320}


def test_prompt_heat_uses_order_without_altering_routing():
    # Both rows are used 16 times. A clipped histogram breaks the tie by ID.
    ids = np.array([0] * 16 + [1] * 16, np.int32).reshape(1, 32, 1)
    trace = [("prefill", [ids]), ("decode", [[1]])]
    assert replay(trace, [10], [1], clipped=True)["decode"]["hits"] == 0
    assert replay(trace, [10], [1])["decode"]["hits"] == 10
    ids[:] = ids[:, ::-1].copy()
    assert replay(trace, [10], [1])["decode"]["hits"] == 0


def test_offline_grading():
    n = Task("code", "", "15")
    assert not n.assess("15 might be wrong, maybe 18")["match"]
    assert not n.assess("**15")["match"]
    assert n.assess("**15**")["match"]
    structured = Task("json", "", '{"ok":true,"list":[1,2]}', True)
    assert structured.assess('```json\n{"list": [1,2], "ok": true}\n```')["match"]
    assert not structured.assess('{"ok":1, "list":[1,2]}')["match"]
    assert not structured.assess('{"ok":true, "list":[2,1]}')["match"]


class ByteTokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        self.ids = np.frombuffer(text.encode(), np.uint8).tolist()
        return self


def test_hidden_value_only_occurs_in_the_log():
    tok = ByteTokenizer()
    p, v, i = needle(tok, 1024, 10, 44)
    q, w, j = needle(tok, 1024, 80, 44)
    assert len(p) == len(q) == 1024 and v == w and i < j
    assert bytes(p).count(v.encode()) == 1
    assert bytes(p[i:]).startswith(f"\nKAZEBOX_MARKER value={v}".encode())
    assert needle(tok, 1024, 10, 44) == (p, v, i)
    with pytest.raises(ValueError):
        needle(tok, 1024, 101, 44)


def test_span_guard_restores_model_after_swap(monkeypatch):
    model = SimpleNamespace(_prefill_span=lambda rows: rows)
    original = model._prefill_span
    stats = {"Swapouts": 9999}
    monkeypatch.setattr(context, "swap_pages", lambda: stats)
    with pytest.raises(RuntimeError, match="swap-outs"):
        with guard_spans(model, stats.copy(), 0):
            assert model._prefill_span([[1]]) == [[1]]
            stats["Swapouts"] += 1
            model._prefill_span([[2]])
    assert model._prefill_span is original


def test_chat_rate_uses_elapsed_time_and_real_output_lengths():
    short = dict(output_ids=[0], intervals_ms=[], seconds=0.1, ttft_ms=100, finish="eos")
    long = dict(
        output_ids=[1, 2, 3], intervals_ms=[300, 400], seconds=0.9, ttft_ms=200, finish="length"
    )
    result = summary([short, long])
    assert result["decode_tps"] == pytest.approx(2 / 0.7)
    assert result["end_to_end_tps"] == 4 and result["stops"] == 1
    assert summary([short])["decode_tps"] is None
