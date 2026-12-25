import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from benchmarks import chat_serving, serving


class Client:
    status = 200

    def __init__(self, messages):
        self.messages = messages

    def post(self, url, *, json):
        assert url == "/v1/completions"
        assert json["stream_options"]["include_usage"] and json["temperature"] == 0
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    @property
    async def content(self):
        for msg in self.messages:
            payload = json.dumps(msg) if isinstance(msg, dict) else msg
            yield f"data: {payload}\n\n".encode()
            yield b"\n"


def events():
    return [
        {"choices": [{"text": "", "finish_reason": None}]},
        {"choices": [{"text": "a", "finish_reason": None}]},
        {"choices": [{"text": "bc", "finish_reason": "length"}]},
        {"choices": [], "usage": {"completion_tokens": 3, "prompt_tokens": 1}},
        "[DONE]",
    ]


def test_http_counts_tokens_not_chunks_and_times_visible_content(monkeypatch):
    times = iter([0, 0.75, 1.25, 1.4])
    monkeypatch.setattr(serving, "perf_counter", lambda: next(times))
    row = asyncio.run(serving.request(Client(events()), [5], 3))
    assert row == dict(
        ttft_ms=750,
        first_ms=750,
        finish_ms=1250,
        tpot_ms=250,
        seconds=1.4,
        output_tokens=3,
        prompt_tokens=1,
        text_sha256=hashlib.sha256(b"abc").hexdigest(),
    )


def test_natural_stop_uses_actual_usage_and_preserves_visible_response(monkeypatch):
    stream = events()
    stream[2]["choices"][0]["finish_reason"] = "stop"
    times = iter([0, 0.1, 0.3, 0.4])
    monkeypatch.setattr(serving, "perf_counter", lambda: next(times))
    row = asyncio.run(serving.request(Client(stream), [5], 96, natural_stop=True))
    assert row["text"] == "abc" and row["output_tokens"] == 3
    assert row["tpot_ms"] == pytest.approx(100)


def test_natural_stop_cannot_truncate_a_length_stop():
    with pytest.raises(RuntimeError, match="Unexpected usage"):
        asyncio.run(serving.request(Client(events()), [5], 96, natural_stop=True))


def test_compare_solo_matches_question_not_position_or_engine():
    def batch(engine, names, hashes, seconds=2):
        rows = [
            dict(text_sha256=h, output_tokens=6, ttft_ms=20, first_ms=21, tpot_ms=10)
            for h in hashes
        ]
        return dict(
            backend=engine,
            round=0,
            case=names,
            concurrency=len(rows),
            requests=rows,
            seconds=seconds,
            peak_visible_streams=len(rows),
        )

    records = [
        batch("a", "sql/cache", "XY"),
        batch("a", "cache", "Y"),
        batch("a", "sql", "Z", seconds=1),
        batch("b", "cache", "A"),
        batch("b", "sql", "B"),
        batch("b", "sql/cache", "BA"),
    ]
    assert chat_serving.consistency(records) == {
        "a": {"matched": 1, "total": 2},
        "b": {"matched": 2, "total": 2},
    }
    totals = {(s["backend"], s["concurrency"]): s for s in chat_serving.summarize(records)}
    assert totals["a", 1]["tps"] == 4
    assert totals["a", 2]["tps"] == 6


def test_qwen4_servers_use_the_same_request_budget():
    q4 = serving.snapshot.QWEN4
    for mode in ("mlx-native", "mlx-hybrid", "vllm"):
        cmd = serving.command("vllm" if mode == "vllm" else None, "/weights", 8123, q4, mode)
        assert cmd[cmd.index("--max-num-seqs") + 1] == "2"
        assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "144"
        if mode == "vllm":
            assert "--backend" not in cmd and "--no-enable-prefix-caching" in cmd
            assert cmd[cmd.index("--max-model-len") + 1] == "1024"
        else:
            assert cmd[cmd.index("--backend") + 1] == mode and "--no-prefix-cache" in cmd
            assert cmd[cmd.index("--max-blocks") + 1] == "16"


def test_w4_not_passed_to_resident_vllm(monkeypatch):
    monkeypatch.setattr(serving.snapshot, "resolve", lambda p: p)
    monkeypatch.setattr(serving.snapshot, "is_w4", lambda p: True)
    with pytest.raises(ValueError, match="offload"):
        asyncio.run(serving.run(SimpleNamespace(model="W4", vllm="vllm")))


@pytest.mark.parametrize(("second", "peak"), [(1.5, 2), (2.0, 1), (2.5, 1)])
def test_stream_overlap_is_measured_from_batch_start(second, peak):
    rows = [dict(first_ms=1, finish_ms=2), dict(first_ms=second, finish_ms=3)]
    assert serving.peak_streams(rows) == peak


@pytest.mark.parametrize("remove", [2, 3, 4])
def test_refuses_incomplete_stream(remove):
    stream = events()
    stream.pop(remove)
    with pytest.raises(RuntimeError, match="Incomplete"):
        asyncio.run(serving.request(Client(stream), [5], 3))


def test_wrong_usage_or_no_content():
    with pytest.raises(RuntimeError, match="Unexpected usage"):
        asyncio.run(serving.request(Client(events()), [5], 4))
    stream = events()
    for message in stream[:3]:
        message["choices"][0]["text"] = ""
    with pytest.raises(RuntimeError, match="no visible"):
        asyncio.run(serving.request(Client(stream), [5], 3))


def test_text_identity_uses_matching_case_and_round():
    def trial(name, r, values):
        return dict(
            backend=name, case="2x512", round=r, requests=[dict(text_sha256=v) for v in values]
        )

    rows = [trial("vllm", 1, "bc"), trial("mlx-native", 1, "ac"), trial("mlx-native", 0, "bc")]
    assert serving.compare_text(rows) == {"mlx-native": dict(matched=1, total=2)}
    rows.append(trial("vllm", 0, "bc"))
    assert serving.compare_text(rows) == {"mlx-native": dict(matched=3, total=4)}


def test_http_report_p95_uses_requests_not_round_medians():
    rows = [
        dict(
            case="4x512",
            backend="kazebox",
            tps=10 + i,
            ttft_ms=i * 4 + 1.5,
            tpot_ms=4,
            requests=[dict(ttft_ms=i * 4 + j) for j in range(4)],
        )
        for i in range(5)
    ]
    (summary,) = serving.summarize(rows)
    assert summary["ttft_ms"] == 9.5 and summary["p95_ttft_ms"] == 18
    assert summary["tps"] == 12
