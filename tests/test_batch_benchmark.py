from types import SimpleNamespace

import pytest

from benchmarks import batching


class Bytes:
    def encode(self, text, *, add_special_tokens):
        # Keep the fixed suffix shorter than the smallest (64-token) job.
        return SimpleNamespace(ids=list(text.encode()[::2]))


def test_jobs_are_identical_by_round_and_distinct_by_case():
    jobs = batching.workload(Bytes(), "mixed", 128, False, 1)
    assert [len(ids) for ids, _ in jobs] == batching.CASES["mixed"]
    assert [n for _, n in jobs] == [128, 64, 42, 32] * 3
    assert len({ids[0] for ids, _ in jobs}) == 12
    assert jobs == batching.workload(Bytes(), "mixed", 128, False, 1)
    warm = batching.workload(Bytes(), "4x512", 4, True, 0)
    measured = batching.workload(Bytes(), "4x512", 128, True, 1)
    larger = batching.workload(Bytes(), "8x512", 128, True, 1)
    inputs = [ids for ids, _ in warm + measured + larger]
    assert len({tuple(row[:256]) for row in inputs}) == 1
    assert len({row[256] for row in inputs}) == len(inputs)


def test_batch_metrics_include_prefill_and_match_request_ids(monkeypatch):
    clock = iter([0, 0.5, 1.0, 1.5, 2.0])
    monkeypatch.setattr(batching, "perf_counter", lambda: next(clock))
    events = [[("1", 11)], [("0", 1), ("1", 12)], [("0", 2)]]
    ids = iter([0, 128])
    api = (lambda i, *_: str(i), lambda: events.pop(0), lambda: bool(events), lambda: next(ids), {})
    result = batching.measure(api, [([2], 2), ([3] * 129, 2)])
    assert result["tokens"] == [[1, 2], [11, 12]]
    assert result["tps"] == 2
    assert result["ttft_ms"] == 750 and result["tpot_ms"] == 500
    assert result["cached_tokens"] == 128 and result["prompt_tokens"] == 130


@pytest.mark.parametrize("tokens", [[1], [1, 2, 3]])
def test_wrong_output_lengths_are_not_benchmarked(tokens):
    pending = list(tokens)
    api = (lambda i, *_: i, lambda: [(0, pending.pop())], lambda: bool(pending), lambda: 0, {})
    with pytest.raises(RuntimeError, match="Missing or extra"):
        batching.measure(api, [([2], 2)])


def test_report_requires_matching_rounds_and_uses_medians():
    rows = [
        dict(case="mixed", backend=backend, round=i, tps=tps, tokens=[[1]], ttft_ms=20, tpot_ms=2)
        for backend, speeds in (("metal", [5, 10, 40]), ("vllm", [20, 20, 20]))
        for i, tps in enumerate(speeds)
    ]
    rows[1]["tokens"] = [[9]]
    result, reference = batching.summarize(rows)
    assert result["ratio"] == 0.5 and result["tps"] == 10
    assert not result["stable"] and reference["stable"]
    with pytest.raises(ValueError, match="Incomplete comparison"):
        batching.summarize(rows[:-1])
