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


def test_held_out_prompts_are_unique_and_score_only_before_eos():
    from benchmarks.local_tasks import TASKS, unseen

    seen = []

    def run(rows, offset):
        seen.extend(tuple(row) for row in rows)
        out = [[offset + i, 248046, 998] for i in range(len(rows))]
        return {"total_tps": 4, "decode_per_request": 3, "ttft_ms": 2, "last_ttft_ms": 5}, out

    tokenizer = SimpleNamespace(
        encode=lambda s, **_: SimpleNamespace(ids=list(s.encode())),
        decode=lambda ids: TASKS[ids[0]].expected if len(ids) == 1 else "wrong",
    )
    result = unseen(tokenizer, run, 4, 3)
    assert len(seen) == len(set(seen)) == 18
    assert result["questions"] == result["match"] == result["eos"] == 16
    assert result["total_tps"] == 4
    assert result["before_eos_hash"] == token_digest([[i] for i in range(2, 18)])
    with pytest.raises(ValueError, match="divides"):
        unseen(tokenizer, run, 3, 3)


def test_queued_chat_counts_only_returned_tokens_and_accounts_for_waiting():
    from benchmarks.local_tasks import TASKS, unseen

    calls = []
    tokenizer = SimpleNamespace(
        encode=lambda s, **_: SimpleNamespace(ids=list(s.encode())),
        decode=lambda ids: TASKS[ids[0]].expected if ids else "",
    )

    def run(rows, offset):
        calls.append((offset, len(rows)))
        outputs = [[i, 248046] if i % 2 else [i, 1, 2] for i in range(offset, offset + len(rows))]
        timestamps = [[offset + i + t for t in range(len(seq))] for i, seq in enumerate(outputs)]
        return timing(0, 20, timestamps, None), outputs

    result = unseen(tokenizer, run, 4, 3, queued=True)
    assert calls == [(0, 1), (1, 1), (2, 16)]
    assert result["match"] == 16 and result["eos"] == 8
    assert result["total_tps"] == 2 and result["generated_tokens"] == 40
    assert result["elapsed_s"] == 20 and result["median_finish_ms"] == 11000
    assert result["median_burst_ttft_ms"] == 9500
    assert timing(0, 4, [[1], [3]], None)["decode_per_request"] is None
    with pytest.raises(ValueError, match="Every chat"):
        timing(0, 4, [[], [1]], None)


@pytest.mark.parametrize("ids", [[248046, 1], [1, 2], [1, 248044, 2]])
def test_queued_chat_rejects_early_stop_or_tokens_after_eos(ids):
    from benchmarks.local_tasks import unseen

    tokenizer = SimpleNamespace(encode=lambda s, **_: SimpleNamespace(ids=list(s.encode())))
    with pytest.raises(ValueError, match="first EOS"):
        unseen(tokenizer, lambda rows, _: ({}, [ids] * len(rows)), 4, 3, queued=True)


def test_strata_batch_pairs_first_tokens_with_interleaved_slots():
    from io import StringIO

    from benchmarks.cuda_strata import trial as strata_trial

    lines = [
        "T 71",
        "DONE 1 0 0 0 0 0 0 0",
        "BADM 1 1",
        "T 51",
        "DONE 1 0 0 0 0 0 0 0",
        "BADM 0 1",
        "BT 1 72",
        "BT 0 52",
        "BT 0 53",
        "BDONE 0 3 length 5",
        "BT 1 73",
        "BDONE 1 3 length 8",
    ]
    child = SimpleNamespace(stdin=StringIO(), stdout=StringIO("\n".join(lines)))
    stats, outputs = strata_trial(child, [[2, 3], [4]], 3)
    assert outputs == [[51, 52, 53], [71, 72, 73]]
    assert child.stdin.getvalue() == "BGEN 0 3 2,3\nBGEN 1 3 4\n"
    assert stats["total_tps"] > 0
    child.stdout = StringIO("\n".join(lines[:-1]))
    with pytest.raises(RuntimeError, match="closed"):
        strata_trial(child, [[2, 3], [4]], 3)


def test_strata_single_and_draft_rejection():
    from io import StringIO

    from benchmarks.cuda_strata import trial as strata_trial

    child = SimpleNamespace(stdin=StringIO(), stdout=StringIO("T 2\nT 3\nDONE 2 0 0 0 0 0 0 0\n"))
    assert strata_trial(child, [[1]], 2)[1] == [[2, 3]]
    child.stdout = StringIO("T 2\nT 3\nDONE 2 0 0 0 0 0 0 1\n")
    with pytest.raises(RuntimeError, match="Unexpected prefix or draft"):
        strata_trial(child, [[1]], 2)


def test_strata_continuous_slot_reuse_preserves_original_order():
    from io import StringIO

    from benchmarks.cuda_strata import trial as strata_trial

    lines = [
        "T 10",
        "DONE 1 0 0 0 0 0 0 0",
        "BADM 0 1",
        "T 20",
        "DONE 1 0 0 0 0 0 0 0",
        "BADM 1 1",
        "BT 1 248046",
        "BDONE 1 2 stop 4",
        "T 248044",
        "DONE 1 0 0 0 0 0 0 0",
        "BADM 1 0",
        "BT 0 11",
        "BT 0 248044",
        "BDONE 0 3 stop 8",
    ]
    child = SimpleNamespace(stdin=StringIO(), stdout=StringIO("\n".join(lines)))
    stats, outputs = strata_trial(child, [[8], [9], [7]], 8, slots=2, queued=True)
    assert outputs == [[10, 11, 248044], [20, 248046], [248044]]
    assert child.stdin.getvalue().splitlines() == ["BGEN 0 8 8", "BGEN 1 8 9", "BGEN 1 8 7"]
    assert stats["total_tps"] > 0 and stats["median_finish_ms"] >= stats["ttft_ms"]
