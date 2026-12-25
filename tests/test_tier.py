"""A few KB of real safetensors exercise cache I/O without downloading a model."""

import sys
from contextlib import closing
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from kazebox import cli
from kazebox.memory.policy import Budget, plan_cache, staging_bytes
from kazebox.memory.rows import index_rows
from kazebox.memory.tier import ExpertTier
from kazebox.models.qwen4 import Qwen4, pair
from kazebox.models.qwen4.blocks import MoE
from kazebox.models.qwen4.runtime import make_runtime
from kazebox.models.qwen4.weights import Matrix, Reader, Shape, _community_layout


def test_reservation_precedes_cache():
    widths = [17, 13, 13]
    plan = plan_cache(
        widths, 8, 1000, total=24 << 30, available=(3 << 30) + 114, sessions=5, workspace=6
    )
    assert plan.slots == (3, 2, 2)
    assert plan.capacity == 103
    with pytest.raises(ValueError, match="Insufficient"):
        plan_cache(widths, 8, 0, total=24 << 30, available=2 << 30, sessions=5, workspace=6)


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "file.safetensors"
    tensors = {
        "a": mx.arange(64, dtype=mx.uint32).reshape(8, 2, 4),
        "b": mx.arange(32).astype(mx.bfloat16).reshape(8, 2, 2),
    }
    mx.save_safetensors(str(path), tensors)
    parts = list(index_rows(path, tensors).values())
    return path, parts, tensors


def test_staging_is_shared_by_layout_not_layer(sample):
    _, parts, _ = sample
    row = sum(r.stride for r in parts)
    assert staging_bytes([parts] * 40, False) == 12 * row
    assert staging_bytes([parts] * 40, True) == (12 + 128) * row
    other = parts[:1]
    assert staging_bytes([parts, other], False) == 12 * row + 8 * parts[0].stride


@pytest.mark.parametrize("failure", [None, "read", "dispatch"])
def test_concurrent_hot_slots_and_atomic_cold_publish(sample, monkeypatch, failure):
    _, parts, tensors = sample
    with closing(ExpertTier([parts], Budget(120, (3,), 120, 0), prefetch=False)) as tier:
        tier.overlap = True
        take(tier, tensors, 0, [1, 2, 3])
        store = tier.stores[0]
        fill = store.fill
        calls = []

        def paused(bank, requests, *, submit):
            assert set(requests) == {4}
            try:
                fill(bank, requests, submit=submit)
            finally:
                calls.append("joined")
            if failure == "read":
                raise OSError("bad row")

        def launch(arrays, hot):
            assert [i for i, _ in hot] == [0, 2]
            assert 4 not in tier.cache[0]
            for i, slot in hot:
                assert mx.array_equal(arrays[0][slot], tensors["a"][1 if i == 0 else 3]).item()
            calls.append("hot")
            if failure == "dispatch":
                raise OSError("dispatch failed")

        ids = np.array([[[1, 4, 3]]])
        with monkeypatch.context() as p:
            p.setattr(store, "fill", paused)
            if failure:
                with pytest.raises(OSError):
                    tier.fetch(0, ids, during_read=launch)
                assert set(tier.cache[0]) == tier.policy[0].resident == {1, 3}
            else:
                tier.fetch(0, ids, during_read=launch)
                assert tier.counters.overlap_layers == 1 and tier.counters.overlap_hot == 2
                assert tier.counters.overlap_bytes == store.width
            assert calls == ["hot", "joined"]
        take(tier, tensors, 0, [1, 4, 3])

        def forbidden(*_):
            pytest.fail("A hit or overflow must not split")

        tier.fetch(0, ids, during_read=forbidden)
        tier.fetch(0, np.array([1, 4, 3, 5]), during_read=forbidden)


def test_sparse_parallel_reads_and_bounds(tmp_path):
    from kazebox.memory.rows import read_experts

    stride = 1 << 17
    data = np.arange(12, dtype=np.uint8)[:, None].repeat(stride, axis=1)
    path = tmp_path / "rows"
    data.tofile(path)
    requests = [(0, 2), (2, 1), (4, 3), (7, 4), (9, 0)]
    with path.open("rb") as file:
        spec = [(file.fileno(), 0, stride)]
        for lanes in (1, 2, 4, 8):
            out = np.zeros((5, stride), np.uint8)
            read_experts(spec, [out.ravel()], requests, lanes)
            np.testing.assert_array_equal(out, data[[9, 2, 0, 4, 7]])
        for lanes in (0, 9):
            with pytest.raises(ValueError):
                read_experts(spec, [out.ravel()], requests, lanes)

        def fail():
            raise RuntimeError("dispatch error")

        out.fill(99)
        with pytest.raises(RuntimeError, match="dispatch error"):
            read_experts(spec, [out.ravel()], requests, 4, fail)
        np.testing.assert_array_equal(out, data[[9, 2, 0, 4, 7]])


def test_recent_prompt_promotes_tail_and_keeps_decode_scale(sample):
    _, parts, tensors = sample
    width = sum(r.stride for r in parts)
    with closing(ExpertTier([parts], Budget(width, (1,), width, 0), prefetch=False)) as tier:
        ids = np.array([0] * 32 + [7] * 32, np.uint32).reshape(1, 64, 1)
        bank, local = tier.fetch(0, np.repeat(ids, 2, axis=0))
        assert tier.policy[0].heat.sum() == pytest.approx(10 * (1 - 0.9**64))
        assert set(tier.cache[0]) == {7}
        assert local.shape == (2, 64, 1)
        assert mx.array_equal(bank[0][mx.array(local[:1])], tensors["a"][mx.array(ids)]).item()
        take(tier, tensors, 0, [7])
        assert tier.counters.hit_bytes == width


def take(tier, tensors, layer, ids, guess=None):
    ids = np.asarray(ids, dtype=np.int32).reshape(1, 1, -1)
    parts, remap = tier.fetch(layer, ids, guess)
    assert remap.shape == ids.shape
    for values, expected in zip(parts, tensors.values(), strict=True):
        assert mx.array_equal(values[mx.array(remap)], expected[mx.array(ids)]).item()


@pytest.mark.parametrize("slots", [0, 1, 3, 8])
def test_rows_collisions_and_oversized_prefill(sample, slots):
    _, parts, tensors = sample
    width = sum(x.stride for x in parts)
    budget = Budget(width * slots, (slots,), width * slots, 0)
    with closing(ExpertTier([parts], budget, prefetch=False)) as tier:
        for ids in [[5, 1, 5], [2, 0, 7], list(range(8)), [2, 4, 7], [1, 2, 3], [2, 1, 3], [0]]:
            take(tier, tensors, 0, ids)
            assert tier.metrics()["cache_bytes"] <= width * slots
        stats = tier.metrics()
        assert stats["requested_bytes"] == width * (2 + 3 + 8 + 3 + 3 + 3 + 1)
        assert stats["demand_bytes"] + stats["hit_bytes"] == stats["requested_bytes"]
        assert bool(stats["evictions"]) == (0 < slots < 8)
        with pytest.raises(ValueError, match="expert ID"):
            tier.fetch(0, np.array([8]))
    assert tier.metrics()["cache_bytes"] == 0
    tier.close()
    with pytest.raises(ValueError, match="Closed"):
        take(tier, tensors, 0, [3])


def test_prediction_never_selects_an_expert(sample):
    _, parts, tensors = sample
    width = sum(x.stride for x in parts)
    with closing(
        ExpertTier([parts, parts], Budget(4 * width, (2, 2), 4 * width, 0), prefetch=True)
    ) as tier:
        take(tier, tensors, 0, [1], guess=[7, 6])
        take(tier, tensors, 1, [5, 6])
        assert set(tier.cache[1]) == {5, 6}
        assert tier.metrics()["useful_bytes"] == width
        take(tier, tensors, 0, [0, 2], guess=[4, 3])
        # Restart a failed step with a stale prediction still in flight.
        take(tier, tensors, 0, [0, 1], guess=[5, 6])
        take(tier, tensors, 1, [7, 0])
        counters = tier.metrics()
        assert counters["prefetch_bytes"] == 4 * width
        assert (
            counters["useful_bytes"] + counters["demand_bytes"] + counters["hit_bytes"]
            == counters["requested_bytes"]
        )
        take(tier, tensors, 0, [4], guess=[2])
    assert tier.pending is None


def test_bad_speculation_is_retried_as_demand(sample, monkeypatch):
    from kazebox.memory import rows

    _, parts, tensors = sample
    read = rows.read_experts

    def fail_ahead(parts, buffers, requests):
        if requests == [(3, 0), (5, 1)]:
            raise OSError("short prediction")
        return read(parts, buffers, requests)

    monkeypatch.setattr(rows, "read_experts", fail_ahead)
    with closing(ExpertTier([parts, parts], Budget(80, (1, 1), 80, 0), prefetch=True)) as tier:
        take(tier, tensors, 0, [0], guess=[3, 5])
        take(tier, tensors, 1, [3, 4])
        assert tier.metrics()["useful_bytes"] == 0
        assert tier.metrics()["demand_bytes"] == 3 * tier.stores[0].width


def test_decode_backoff_and_prompt_read_ahead(sample):
    _, parts, tensors = sample
    with closing(ExpertTier([parts, parts], Budget(160, (2, 2), 160, 0), prefetch=True)) as tier:
        for _ in range(3):
            assert tier.predict_next(1)
            take(tier, tensors, 0, [0], guess=[4, 5, 6])
            take(tier, tensors, 1, [1])
        assert not any(tier.predict_next(1) for _ in range(16))
        assert tier.predict_next(1)
        assert tier.metrics()["prediction_skips"] == 16
        take(tier, tensors, 1, [3, 1, 5, 1, 6, 7, 1, 2] * 256)
        before = tier.cache[1].copy()
        tier.begin_prompt(1)
        assert tier.pending and tier.cache[1] == before
        assert not (set(tier.pending[2]) & set(before))
        take(tier, tensors, 1, [0, 3, 5, 6, 7])
        assert tier.pending is None
        assert tier.metrics()["useful_bytes"] > 0


def test_partial_read_is_never_published(sample, monkeypatch):
    from kazebox.memory import rows

    path, parts, tensors = sample
    with closing(ExpertTier([parts], Budget(40, (1,), 40, 0), prefetch=False)) as tier:
        take(tier, tensors, 0, [1])
        with monkeypatch.context() as patch:

            def fail(*_):
                raise RuntimeError("Incomplete expert read")

            patch.setattr(rows, "read_experts", fail)
            with pytest.raises(OSError, match="Short"):
                take(tier, tensors, 0, [3])
        assert not tier.cache[0]
        take(tier, tensors, 0, [1])
    with path.open("r+b") as f:
        f.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match="span"):
        index_rows(path, tensors)


def test_community_rows_and_normalization():
    values = mx.arange(260).reshape(260, 1)
    key = "model.layers.0.attn_hyper_connection."
    remapped = _community_layout(
        {
            key + "input_mix_weight_down.weight": values,
            key + "hc_norm.weight": mx.array([0.75], mx.bfloat16),
        }
    )
    reader = Reader(remapped, {"bits": 4, "group_size": 64, "mode": "affine"}).child(key[:-1])
    assert reader.take("hc_norm.weight", (1,)).item() == -0.25
    assert reader.take("input_mix_weight_down.weight", (256, 1), mx.int32)[-1].item() == 255
    assert reader.take("block_inject_weight.weight", (4, 1), mx.int32).flatten().tolist() == [
        256,
        257,
        258,
        259,
    ]
    reader.finish()


def test_parallel_reader_limits_and_short_file(sample):
    from kazebox.memory.rows import read_experts

    path, rows, _ = sample
    slab = np.zeros(128, np.uint8)
    with path.open("rb") as f:
        specs = [(f.fileno(), rows[0].offset, rows[0].stride)]
        for order in ([(0, -1)], [(0, 0), (1, 0)], [(0, 4)], [(1, 0), (0, 1)], [(256, 0)]):
            with pytest.raises(ValueError):
                read_experts(specs, [slab], order)
        with pytest.raises(ValueError, match="Overlapping"):
            read_experts(specs * 2, [slab, slab[32:]], [(0, 0)])
        for buf in (np.frombuffer(bytes(128), np.uint8), slab[::2], slab.view(np.float32)):
            with pytest.raises(TypeError):
                read_experts(specs, [buf], [(0, 0)])
        with pytest.raises(RuntimeError, match="Incomplete"):
            read_experts([(f.fileno(), path.stat().st_size, 8)], [slab], [(0, 0)])


def test_streaming_budget_preserves_prompt_chunk_geometry():
    net = SimpleNamespace(
        stable=False,
        shape=Shape(limit=32768),
        chunk_size=128,
        prefill_span=4096,
        tier=True,
        session_limit=1,
    )
    with pytest.raises(ValueError, match="1 live"):
        make_runtime(net, 2, 1027, None, False)
    _, budget, blocks = make_runtime(net, 1, 1027, None, False)
    assert budget.context == 32768 and blocks.fixed_prefill == 1024
    net.session_limit = 4
    assert make_runtime(net, 4, 144, None, False)[2].fixed_prefill == 128
    assert make_runtime(net, 4, 511, None, False)[2].fixed_prefill == 384


def test_long_prompt_prefix_budget_applies_to_publication():
    net = SimpleNamespace(
        stable=True, shape=Shape(limit=131072), prefill_span=4096, tier=True, session_limit=1
    )
    _, budget, blocks = make_runtime(net, 1, 1024, None, True)
    assert budget.prefix_limit == 16384
    assert budget.kv_bytes < 4 << 30
    request = SimpleNamespace(
        tokens=[42] * 32768,
        offset=16384,
        prompt_length=32768,
        kv_cache=SimpleNamespace(snapshot=lambda: 1),
    )
    blocks.publish(request, 1024)
    request.offset += 1024
    blocks.publish(request, 1024)
    assert list(map(len, blocks.prefixes)) == [16384]


def test_failed_span_never_publishes_partial_state(monkeypatch):
    net = Qwen4.__new__(Qwen4)
    net.shape, net._owner, net.revision, net.backend = Shape(), object(), "stub", "test"
    net.read_span = 4
    state = net.create_kv_cache()
    prior = state.current

    def advance(rows, layers, history, window, last, hidden=None):
        if last:
            assert layers[0].size == 1 and state.current is prior
            raise OSError("read failed")
        assert rows == [[1, 2], [3, 4]]
        layers[:] = [mx.ones((1,))] * net.shape.layers
        return None, (3, 4), mx.zeros((1,))

    monkeypatch.setattr(net, "_prefill_span", advance)
    with pytest.raises(OSError, match="read failed"):
        net.prefill([1, 2, 3, 4, 5], state, 2)
    assert state.current is prior


def test_shared_prefill_aborts_all_sessions_on_failure(monkeypatch):
    net = Qwen4.__new__(Qwen4)
    net.shape, net._owner, net.revision, net.backend = Shape(), object(), "stub", "test"
    states = [net.create_kv_cache() for _ in range(2)]
    before = [s.current for s in states]

    def fail(prompts):
        assert [list(map(len, p.rows)) for p in prompts] == [[128, 1], [3]]
        assert [p.last for p in prompts] == [True, False]
        prompts[0].layers[0] = mx.ones(1)
        raise OSError("incomplete read")

    monkeypatch.setattr(net, "_run_prompts", fail)
    with pytest.raises(OSError, match="incomplete"):
        net.prefill_batch([[1] * 129, [2, 3, 4]], states, [True, False])
    assert all(s.current is old for s, old in zip(states, before, strict=True))
    with pytest.raises(ValueError, match="distinct"):
        net.prefill_batch([[1], [2]], [states[0]] * 2, [True, True])
    with pytest.raises(ValueError, match="valid token"):
        net.prefill_batch([[1], [-1]], states, [True, True])


def test_private_prefix_is_exact_and_never_replaces_existing_data(tmp_path, monkeypatch):
    from kazebox.models.qwen4.state import Checkpoint

    net = Qwen4.__new__(Qwen4)
    net.shape, net._owner = Shape(layers=0, limit=32768), object()
    net.revision, net.backend = "stub", "test"
    seen = []

    def advance(tokens, state, chunk, *, cache_only):
        assert cache_only
        seen.append(len(tokens))
        state.current = Checkpoint(
            state.owner, len(tokens), tuple(tokens[-2:]), mx.ones((1, 9, 8192), mx.bfloat16), ()
        )

    monkeypatch.setattr(net, "prefill", advance)
    path = tmp_path / "folder" / "prefix.safetensors"
    tokens = list(range(268))

    def prepare(prompt, chunk=128):
        with net.create_kv_cache() as state:
            status = state.prepare_prefix(net, prompt, chunk, path)
            return status, state.length

    assert prepare(tokens[:128]) == ("short", 0)
    assert not path.exists()
    assert prepare(tokens) == ("saved", 256)
    assert not path.stat().st_mode & 0o077
    original = path.read_bytes()
    assert prepare(tokens[:256] + [7]) == ("hit", 256)
    assert prepare(tokens[:256]) == ("miss", 0)
    assert prepare(tokens, 64) == ("miss", 0)
    assert prepare([1] + tokens[1:]) == ("miss", 0)
    net.backend = "other"
    assert prepare(tokens) == ("miss", 0)
    assert path.read_bytes() == original and seen == [256]
    path = tmp_path / "long.safetensors"
    assert prepare([7] * 24000) == ("saved", 16384)
    path = tmp_path / "truncated.safetensors"
    path.write_bytes(original[:64])
    with pytest.raises(ValueError, match="Invalid local prefix"):
        prepare(tokens)
    assert path.read_bytes() == original[:64]


@pytest.mark.parametrize("limit", [0, True, -1, 1.5, 1 << 30])
def test_context_rejected_before_loading(tmp_path, limit):
    with pytest.raises(ValueError, match="max_context"):
        Qwen4.load(tmp_path, max_context=limit)


def test_prompt_file_uses_exact_budget_before_model_load(tmp_path, monkeypatch, capsys):
    path = tmp_path / "sample.txt"
    path.write_text("中文 123\n", encoding="utf-8")
    monkeypatch.setattr(cli.snapshot, "resolve", lambda *_: tmp_path)
    monkeypatch.setattr(cli.snapshot, "is_qwen4", lambda _: True)
    monkeypatch.setattr(cli.snapshot, "is_w4", lambda _: False)
    tokenizer = SimpleNamespace(encode=lambda s, **_: SimpleNamespace(ids=list(s.encode())))
    monkeypatch.setattr(cli.snapshot, "tokenizer", lambda _: tokenizer)
    monkeypatch.setattr(Qwen4, "load", lambda *_args, **_kwargs: pytest.fail("loaded the model"))
    args = [
        "kazebox",
        "run",
        "--raw",
        "--prompt-file",
        str(path),
        "--max-context",
        "16",
        "--max-tokens",
        "6",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exit_status:
        cli.main()
    assert exit_status.value.code == 2
    assert "input=11, reserved=6" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", args + ["second prompt"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("bits", "n", "k"), [(4, 128, 2048), (6, 256, 512), (8, 32, 2048), (8, 256, 8192)]
)
@pytest.mark.parametrize("width", [2, 3, 4, 5, 6, 7, 8])
def test_independent_decode_rows(bits, n, k, width):
    mx.random.seed(71)
    x = mx.random.normal((width, 1, k)).astype(mx.bfloat16)
    w = mx.random.normal((n, k)).astype(mx.bfloat16)
    matrix = Matrix(*mx.quantize(w, group_size=64, bits=bits), bits, False)
    independent = mx.concatenate([matrix(x[i : i + 1]) for i in range(width)])
    assert mx.array_equal(matrix(x), independent).item()
    if pair.SUPPORTED:
        assert mx.array_equal(pair.project(matrix, x), independent).item()


@pytest.mark.parametrize("stable", [True, False])
def test_grouped_qmm_matches_full_bank_with_repeated_ids(tmp_path, stable):
    # At B/E < 4 a compact bank must not switch MLX from vector to matrix reduction.
    shape = SimpleNamespace(width=512, inner=128, experts=32, top_k=4)
    values, formats = {}, {}

    def add(name, dims, bits=4):
        w = mx.random.normal(dims).astype(mx.bfloat16)
        formats[name] = {"bits": bits, "group_size": 64, "mode": "affine"}
        for key, part in zip(
            ("weight", "scales", "biases"), mx.quantize(w, bits=bits, group_size=64), strict=True
        ):
            values[name + "." + key] = part

    add("gate", (32, 512))
    add("shared_expert_gate", (1, 512))
    for name in ("gate_proj", "up_proj", "down_proj"):
        dims = (512, 128) if name == "down_proj" else (128, 512)
        add("shared_expert." + name, dims)
        add("switch_mlp." + name, (32, *dims), bits=3 if name == "down_proj" else 2)
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), values)
    resident = MoE(Reader(values.copy(), formats, "", stable=stable), shape)
    rows = index_rows(path, {k: v for k, v in values.items() if k.startswith("switch_mlp.")})
    stream = MoE(Reader(values | rows, formats, "", stable=stable), shape)
    stream.layer_id = 0
    width = sum(r.stride for r in rows.values())
    with closing(
        ExpertTier([stream.parts], Budget(8 * width, (8,), 8 * width, 0), prefetch=False)
    ) as tier:
        stream.tier = tier
        for n in (1, 16, 32, 33):
            x = mx.random.normal((1, n, 512)).astype(mx.bfloat16)
            ids = mx.tile(mx.array([28, 3, 19, 11], mx.uint32), (1, n, 1))
            mats, local = stream.select(ids)
            expected = resident.routed(x, ids, resident.matrices)
            actual = stream.routed(x, local, mats)
            assert mx.array_equal(actual, expected).item()
