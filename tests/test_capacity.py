from dataclasses import replace

import pytest

from kazebox import LLMEngine, SamplingParams
from kazebox.backends.metal import MetalOps
from kazebox.capacity import block_bytes, estimate_budget
from kazebox.models.qwen3 import Qwen3


def test_gqa_budget_accounts_for_workspace_growth_and_context(mini):
    shape = replace(mini.shape, layers=36, kv_heads=8, heads=32)
    size = block_bytes(shape)
    assert size == 18 * 2**20
    limits = dict(workspace=size, reserve=2 * size)
    budget = estimate_budget(shape, 3, available=14 * size, **limits)
    assert budget.max_blocks == 5 and budget.kv_bytes == 5 * size
    assert estimate_budget(shape, 3, available=99 * size, **limits).max_blocks == 6
    with pytest.raises(ValueError, match="Insufficient"):
        estimate_budget(shape, 3, available=4 * size, **limits)


def test_auto_budget_releases_probe_and_rejects_live_session(mini):
    model = Qwen3(mini.weights, MetalOps())
    with model.create_kv_cache() as state:
        model.forward([1, 2], state=state)
        state.evaluate()
        with pytest.raises(ValueError, match="live sessions"):
            LLMEngine(model)
        assert state.length == 2
    with LLMEngine(model, max_num_seqs=2) as engine:
        assert engine.budget.max_blocks == 4
        assert engine.budget.workspace_bytes > 0
        assert engine.blocks.used == engine.blocks.hits == 0
        assert all(not p.storage_nbytes for p in model.page_pools)


def test_manual_non_power_of_two_bounds_real_storage(mini, monkeypatch):
    model = Qwen3(mini.weights, MetalOps())
    monkeypatch.setattr("kazebox.llm_engine.profile_budget", lambda *_: pytest.fail("warmup"))
    with LLMEngine(model, max_blocks=3) as engine:
        for i in range(3):
            engine.add_request([i], SamplingParams(1))
        assert len(engine.step()) == 3
        assert sum(p.storage_nbytes for p in model.page_pools) == engine.budget.kv_bytes
        assert all(p.capacity == 3 for p in model.page_pools)
    for bad in (0, -1, 3.5, False):
        with pytest.raises(ValueError):
            LLMEngine(model, max_blocks=bad)


def test_low_memory_fails_before_allocating_probe(mini, monkeypatch):
    from types import SimpleNamespace

    model = Qwen3(mini.weights, MetalOps())
    monkeypatch.setattr(
        "kazebox.capacity.psutil.virtual_memory", lambda: SimpleNamespace(available=1024)
    )
    with pytest.raises(ValueError, match="before warmup"):
        LLMEngine(model)
    assert all(not pool.storage_nbytes for pool in model.page_pools)


def test_warmup_failure_does_not_leave_layers_or_prefixes(mini, monkeypatch):
    model = Qwen3(mini.weights, MetalOps())

    def fail(*args):
        raise RuntimeError("injected attention failure")

    monkeypatch.setattr(model.ops, "paged", fail)
    with pytest.raises(RuntimeError, match="injected"):
        LLMEngine(model)
    assert all(pool.num_pages == pool.capacity == 0 for pool in model.page_pools)
