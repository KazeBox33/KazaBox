"""Small CPU fixtures cover the streamed CUDA path even without a 113 GB snapshot."""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F  # noqa: E402

from kazebox import LLM, SamplingParams, snapshot  # noqa: E402
from kazebox.cli import encode  # noqa: E402
from kazebox.cuda.official import Dense, OfficialReader, RowReader, ShardedPhrases  # noqa: E402
from kazebox.cuda.tier import ExpertBank, ExpertTier, HostRows, host_budget  # noqa: E402
from kazebox.cuda.weights import _shard  # noqa: E402


def test_official_layout_and_centered_norm(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda t: t)
    weights = {
        "hc_norm.weight": torch.zeros(8),
        "norm.weight": torch.zeros(8),
        "input_mix_weight_down.weight": torch.ones(256, 8),
        "block_inject_weight.weight": torch.full((4, 8), 2.0),
        "conv1d.weight": torch.arange(32).reshape(8, 1, 4),
    }
    reader = OfficialReader(
        {"layer." + k: v.bfloat16().view(torch.int16).numpy() for k, v in weights.items()}
    ).child("layer")
    assert reader.tensor("hc_norm.weight", 8).tolist() == [1] * 8
    assert reader.tensor("norm.weight", 8).tolist() == [0] * 8
    assert reader.tensor("conv1d.weight", 8, 4, 1).flatten().tolist() == list(range(32))
    m = reader.matrix("input_mix_weight_down", 260, 8)
    assert m(torch.ones((1, 8), dtype=torch.bfloat16))[0].tolist() == [8] * 256 + [16] * 4
    joined = reader.join(m, Dense(m.w[:1]))
    assert joined.embed(torch.tensor([0, 259, 260]))[:, 0].tolist() == [1, 2, 1]
    assert not reader.arrays


def test_mmap_span_and_metadata(tmp_path):
    path = tmp_path / "tensor.safetensors"
    header = json.dumps({"a": {"shape": [3], "dtype": "I64", "data_offsets": [0, 24]}}).encode()
    raw = len(header).to_bytes(8, "little") + header + np.arange(3, dtype=np.int64).tobytes()
    path.write_bytes(raw)
    arrays = _shard(path, {"a"})
    assert arrays["a"].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="index"):
        _shard(path, {"b"})
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="Invalid tensor span"):
        _shard(path)


def test_ple_shards_across_batches_and_boundaries():
    table = ShardedPhrases.__new__(ShardedPhrases)
    table.boundary, table.multipliers = 7, (1, 3, 5)
    table.offsets = np.arange(16, dtype=np.int64).reshape(2, 8) * 4
    table.sizes = np.full((2, 8), 4, np.int64)
    table.rows_per_part = 8
    rows = np.arange(64 * 128, dtype=np.int16).reshape(64, 128)
    table.parts = np.split(rows, 8)
    history = np.array([[2, 7, 8, 9], [5, 6, 7, 8]])
    result = table.lookup(history).view(torch.int16).numpy().reshape(-1, 16, 128)
    expected = []
    for tokens in history:
        for i in range(2, 4):
            a, b, c = tokens[i - 2 : i + 1]
            pair = c ^ (b * 3)
            triple = pair ^ ((7 if b == 7 else a) * 5)
            ids = [h * 4 + (pair if h < 8 else triple) % 4 for h in range(16)]
            expected.append(rows[ids])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("slots", [0, 1, 3, 6])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_misses_duplicates_and_eviction(slots, device):
    torch.manual_seed(42)
    gate_up = torch.randn(6, 16, 32).bfloat16()
    down = torch.randn(6, 32, 8).bfloat16()
    bank = ExpertBank(gate_up.view(torch.int16).numpy(), down.view(torch.int16).numpy())
    tier = ExpertTier([bank], bank.row_bytes * slots + 7, device=device)
    steps = [
        [[3, 0], [0, 5], [3, 5]],
        [[0, 3], [3, 5], [5, 0]],
        [[1, 4], [4, 2], [0, 3]] * 7,
        [[2, 3]],
    ]
    requested = hits = 0
    for rows in steps:
        ids = torch.tensor(rows, device=device)
        x = torch.randn(len(rows), 32, dtype=torch.bfloat16, device=device)
        unique = set(torch.unique(ids).tolist())
        requested += len(unique)
        hits += len(unique.intersection(bank.cached))
        result = bank(x, ids, len(x))
        expected = []
        for token, route in zip(x, rows, strict=True):
            for expert in route:
                gate, up = F.linear(token, gate_up[expert].to(device)).chunk(2)
                expected.append(F.linear(F.silu(gate) * up, down[expert].to(device)))
        torch.testing.assert_close(result, torch.stack(expected).view_as(result))
        assert len(bank.cached) <= slots
        assert len(bank.free) + len(bank.cached) == slots
        assert tier.storage.numel() * 2 == (slots + 1) * bank.row_bytes
        assert bank.policy.resident == set(bank.cached)
        stats = tier.metrics()
        assert stats["requested_bytes"] == requested * bank.row_bytes
        assert stats["hit_bytes"] == hits * bank.row_bytes
        assert stats["demand_bytes"] == (requested - hits) * bank.row_bytes
        assert stats["capacity_bytes"] == slots * bank.row_bytes


@pytest.mark.qwen4
@pytest.mark.skipif(
    os.getenv("KAZEBOX_TEST_BF16") != "1" or not torch.cuda.is_available(),
    reason="Set KAZEBOX_TEST_BF16=1 and KAZEBOX_QWEN4_BF16_MODEL on a CUDA host",
)
def test_official_chat_and_cache():
    with LLM(snapshot.BF16_REPO, backend="cuda", max_num_seqs=1, max_context=128) as llm:
        model = llm.engine.model
        assert not model.graphs and model.revision == snapshot.BF16_REVISION
        tokens = encode(
            llm.tokenizer, "What is 17 plus 25? Reply with the number only.", model_id=llm.model_id
        )
        result = llm.generate([tokens], SamplingParams(6))
        assert "42" in result[0].text
        before = model.tier.metrics()
        assert 0 < before["demand_bytes"] <= before["requested_bytes"]
        assert llm.generate([tokens], SamplingParams(6)) == result
        assert model.tier.metrics()["hit_bytes"] > before["hit_bytes"]
        assert llm.engine.blocks.used == 0


@pytest.mark.parametrize("limit", [-1, 1.5, True, 1 << 40])
def test_host_budget_rejects_invalid_and_unavailable(limit):
    with pytest.raises(ValueError):
        host_budget(limit)


def test_host_lru_is_bounded_and_keys_include_layer():
    host = HostRows(12, 24, pin=False)
    a, b = np.arange(4, dtype=np.int16), np.arange(2, dtype=np.int16)
    first, _ = host.fetch((0, 2), a, b)
    second, _ = host.fetch((1, 2), a + 1, b)
    assert first.data_ptr() != second.data_ptr()
    assert host.fetch((0, 2), a, b)[0] is first
    reused, _ = host.fetch((2, 2), a + 2, b)
    assert reused.data_ptr() == second.data_ptr()
    assert list(host.cache) == [(0, 2), (2, 2)]
    assert host.hits == 12
    assert reused.tolist() == [2, 3, 4, 5, 0, 1]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_host_hit_after_gpu_eviction(device):
    gate_up = torch.randn(3, 16, 32).bfloat16()
    down = torch.randn(3, 32, 8).bfloat16()
    bank = ExpertBank(gate_up.view(torch.int16).numpy(), down.view(torch.int16).numpy())
    tier = ExpertTier([bank], bank.row_bytes, host_mib=1, device=device)
    x = torch.randn(1, 32, dtype=torch.bfloat16, device=device)
    results = [bank(x, torch.tensor([[i]], device=device), 1) for i in [0, 1, 0, 0]]
    torch.testing.assert_close(results[0], results[-1], rtol=0, atol=0)
    stats = tier.metrics()
    assert stats["hit_bytes"] == stats["host_hit_bytes"] == bank.row_bytes
    assert stats["file_bytes"] == stats["host_cache_bytes"] == bank.row_bytes * 2
    assert (
        stats["requested_bytes"]
        == stats["file_bytes"] + stats["host_hit_bytes"] + stats["hit_bytes"]
    )


@pytest.mark.parametrize("slots", [0, 1, 3, 8, 12])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_warm_experts_are_exclusive_and_need_no_file_reads(slots, device):
    torch.manual_seed(37)
    gate_up = torch.randn(2, 6, 16, 32).bfloat16()
    down = torch.randn(2, 6, 32, 8).bfloat16()
    banks = [
        ExpertBank(g.view(torch.int16).numpy().copy(), d.view(torch.int16).numpy().copy())
        for g, d in zip(gate_up, down, strict=True)
    ]
    width = banks[0].row_bytes
    tier = ExpertTier(banks, width * slots, host_mib=1, warm=True, device=device)
    assert tier.metrics()["file_bytes"] == 0
    for bank in banks:
        bank.gate_up.fill(0)
        bank.down.fill(0)
    # Include wide prefill, duplicate routes and repeated cross-layer evictions.
    results = []
    for step in range(12):
        for bank in banks:
            layer = bank.layer
            count = 13 if step % 3 == 0 else 1
            ids = (torch.arange(2 * count).reshape(count, 2) + step + layer) % 6
            x = torch.randn(count, 32, device=device, dtype=torch.bfloat16)
            results.append((x, ids, layer, bank(x, ids.to(device), count)))
            host = {i for index, i in tier.host.cache if index == layer}
            assert not host.intersection(bank.cached)
            assert host.union(bank.cached) == set(range(6))
            assert bank.policy.resident == set(bank.cached)
            assert not bank.free
    for x, ids, layer, actual in results:
        expected = []
        for token, route in zip(x, ids.tolist(), strict=True):
            for expert in route:
                gate, up = F.linear(token, gate_up[layer, expert].to(device)).chunk(2)
                expected.append(F.linear(F.silu(gate) * up, down[layer, expert].to(device)))
        torch.testing.assert_close(actual, torch.stack(expected).view_as(actual))
    stats = tier.metrics()
    assert stats["file_bytes"] == 0
    assert stats["host_hit_bytes"] == stats["demand_bytes"]
    assert stats["host_cache_bytes"] == (12 - slots) * width
    assert 0 <= stats["demotion_bytes"] <= stats["demand_bytes"]
    if 0 < slots < 12:
        assert stats["demotion_bytes"] > 0


def test_warm_experts_reject_incomplete_budget():
    bank = ExpertBank(np.zeros((2, 4, 4), np.int16), np.zeros((2, 4, 2), np.int16))
    with pytest.raises(ValueError, match="--expert-host-mib >= 1"):
        ExpertTier([bank], bank.row_bytes, warm=True, device="cpu")


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="Linux positional I/O")
def test_phrase_reads_across_files_and_nonzero_offsets(tmp_path):
    parts = []
    for i in range(2):
        path = tmp_path / f"part{i}"
        rows = (np.arange(9 * 128, dtype=np.int16) + i * 2000).reshape(9, 128)
        path.write_bytes(b"head" + rows.tobytes())
        mapping = np.memmap(path, mode="c", offset=4, dtype=np.uint8)
        for offset in [0, 5]:
            parts.append(np.ndarray((4, 128), np.int16, buffer=mapping, offset=offset * 256))
    reader = RowReader(parts)
    try:
        assert len(reader.files) == 2
        shard = np.arange(97) % 4
        row = np.arange(97) // 4 % 4
        dst = np.empty((97, 128), np.int16)
        reader.read(shard, row, dst)
        np.testing.assert_array_equal(dst, np.stack(parts)[shard, row])
        with pytest.raises(OSError, match="Incomplete"):
            reader.read([0], [10], dst[:1])
    finally:
        reader.close()
    assert all(f.closed for f in reader.files.values())


def test_cgroup_guard_counts_shared_pinned_memory(tmp_path, monkeypatch):
    from kazebox.cuda import tier

    monkeypatch.setattr(tier, "Path", lambda _: tmp_path)
    (tmp_path / "memory.max").write_text(str(60 << 30))
    (tmp_path / "memory.stat").write_text(f"anon {1 << 30}\nshmem {43 << 30}\n")
    with pytest.raises(ValueError, match="Not enough host RAM"):
        host_budget(16000)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Two CUDA streams")
def test_double_buffered_experts_match_serial_across_reuse():
    torch.manual_seed(137)
    gate_up = torch.randn(41, 64, 128).bfloat16().view(torch.int16).numpy()
    down = torch.randn(41, 128, 32).bfloat16().view(torch.int16).numpy()
    serial, parallel = [ExpertBank(gate_up, down) for _ in range(2)]
    budget = serial.row_bytes * 12
    for bank in [serial, parallel]:
        ExpertTier([bank], budget, host_mib=2, warm=True, overlap=bank is parallel)
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in [2, 103, 27, 12, 91, 1] * 3:
            x = torch.randn(n, 128, device="cuda", dtype=torch.bfloat16)
            routes = torch.randint(41, (n, 8), device="cuda")
            a, b = [bank(x, routes, n) for bank in (serial, parallel)]
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            assert serial.cached.keys() == parallel.cached.keys()
            assert serial.tier.host.cache.keys() == parallel.tier.host.cache.keys()
            slots = [
                *parallel.cached.values(),
                *parallel.tier.staging[0],
                *parallel.tier.staging[1],
            ]
            assert len({t.data_ptr() for t in slots}) == 12 + 16
    assert parallel.tier.metrics()["overlap_layers"] > 0
    assert parallel.tier.metrics()["file_bytes"] == 0
    assert parallel.tier.metrics()["demotion_bytes"] == serial.tier.metrics()["demotion_bytes"] > 0


def test_overlap_rejects_missing_exclusive_residency():
    bank = ExpertBank(np.zeros((2, 4, 4), np.int16), np.zeros((2, 4, 2), np.int16))
    with pytest.raises(ValueError, match="--warm-experts"):
        ExpertTier([bank], bank.row_bytes, device="cpu", overlap=True)
