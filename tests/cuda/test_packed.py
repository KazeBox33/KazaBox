"""Ragged prefill shares expert weights, not positions or recurrent states."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kazebox.cuda.cache import CudaBudget, PackedBatch, Pool  # noqa: E402
from kazebox.cuda.runtime import Runner  # noqa: E402
from kazebox.models.qwen4.config import Shape  # noqa: E402
from kazebox.scheduler import StepPlan  # noqa: E402


@pytest.mark.parametrize("context", [2051, 2052, 16384])
def test_budget_matches_pool_and_two_prefix_snapshots(context, monkeypatch):
    # Meta tensors retain the real allocation shapes without requiring a CUDA device.
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, device, **kw: empty(*a, device="meta", **kw))
    shape = Shape(limit=context)
    budget = CudaBudget(48, 4, 2, context, shape)
    pool = Pool(budget)
    assert pool.indexed == (context >= 2052)
    recurrent = sum(t[:, 0].numel() * t.element_size() for t in pool.recurrent)
    assert budget.kv_bytes == pool.nbytes + 2 * (recurrent + shape.vocab * 2)


def test_packed_positions_and_histories(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda t, **kw: t)
    meta = torch.zeros(3, 19, dtype=torch.long)
    meta[:, 0] = torch.tensor([2, 0, 1])
    meta[:, 1] = torch.tensor([127, 0, 2050])
    meta[0, 2:4] = torch.tensor([8, 7])
    meta[1, 2] = 13
    meta[2, 18] = 22
    batch = PackedBatch(meta, [2, 1, 3], True)
    assert batch.steps == 6
    assert [p.fresh for p in batch.parts] == [False, True, False]
    assert [p.sparse for p in batch.parts] == [False, False, True]
    assert [p.slots.item() for p in batch.parts] == [2, 0, 1]
    assert [p.pos.tolist() for p in batch.parts] == [[127, 128], [0], [2050, 2051, 2052]]
    assert batch.parts[0].addresses.tolist() == [8 * 128 + 127, 7 * 128]
    assert batch.parts[2].addresses.tolist() == [22 * 128 + i for i in [2, 3, 4]]

    def recurrence(x, bias, states, part):
        return (x + bias).cumsum(0) + states[part.slots]

    x = torch.arange(6)
    y = batch.apply(recurrence, torch.tensor([10, 20, 30]), x, torch.ones_like(x))
    assert y.tolist() == [31, 33, 13, 24, 29, 35]
    assert batch.last(y).tolist() == [33, 13, 35]


@pytest.mark.parametrize("streamed", [True, False])
def test_runner_never_samples_an_unfinished_tail(streamed):
    calls = []

    def forward(rows, states, *, cache_only):
        calls.append((list(map(len, rows)), cache_only))
        return None if cache_only else torch.eye(4)[[row[-1] for row in rows]]

    def request(tokens, offset=0):
        state = SimpleNamespace(pending=SimpleNamespace(logits=torch.tensor([0, 1, 0, 0])))
        return SimpleNamespace(
            tokens=tokens,
            prompt_length=len(tokens),
            offset=offset,
            kv_cache=state,
            temperature=0,
            is_prefill_done=offset == len(tokens),
        )

    runner = Runner(SimpleNamespace(streamed=streamed, forward_batch=forward))
    plan = StepPlan(
        prefill=[
            (request([2, 3], 2), 0),
            (request([2, 1, 3]), 3),
            (request([1, 2]), 2),
            (request([3, 3, 1, 1]), 3),
        ]
    )
    assert [(n, tok) for _, n, tok in runner.run(plan)] == [(0, 1), (3, 3), (2, 2), (3, None)]
    regular = [([3], False), ([2], False), ([3], True)]
    assert calls == ([([3, 2, 3], False)] if streamed else regular)
    calls.clear()
    active = request([1, 3], 1)
    active.prompt_length = 1
    active.is_prefill_done = True
    plan = StepPlan(decode=[active], prefill=[(request([3, 2, 1, 1]), 2)])
    assert [(n, tok) for _, n, tok in runner.run(plan)] == [(1, 3), (2, None)]
    assert calls == ([([1, 2], False)] if streamed else [([1], False), ([2], True)])
