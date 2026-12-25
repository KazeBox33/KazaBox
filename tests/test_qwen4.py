"""Small operator and lifecycle checks; no model download or 35B weights required."""

import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from kazebox import snapshot
from kazebox.batch import Request
from kazebox.models.qwen4.blocks import centered_norm, route
from kazebox.models.qwen4.delta import scan
from kazebox.models.qwen4.ple import open_table, read_rows, row_ids
from kazebox.models.qwen4.qsa import _rotate, decode_mask, indexed_attention, select_blocks
from kazebox.models.qwen4.runtime import make_runtime
from kazebox.models.qwen4.state import SessionState
from kazebox.models.qwen4.weights import Matrix, Reader, Shape
from kazebox.prompts import chat_prompt
from kazebox.scheduler import Scheduler
from kazebox.serving.protocol import Completion


def test_model_selection_is_based_on_config(tmp_path, monkeypatch):
    monkeypatch.setenv("KAZEBOX_QWEN4_MODEL", str(tmp_path))
    for name in snapshot.Q4_SHA256:
        (tmp_path / name).touch()
    config = tmp_path / "config.json"
    config.write_text('{"model_type":"qwen4_moe"}')
    assert snapshot.resolve(snapshot.QWEN4) == tmp_path.resolve()
    assert snapshot.is_qwen4(tmp_path)
    config.write_text('{"model_type":"qwen3"}')
    assert not snapshot.is_qwen4(tmp_path)
    with pytest.raises(ValueError, match="Qwen4 checkpoint"):
        snapshot.resolve(snapshot.QWEN4)
    (tmp_path / "ple-q3.rows").unlink()
    with pytest.raises(FileNotFoundError, match="ple-q3.rows"):
        snapshot.resolve(snapshot.Q4_REPO)


def test_qwen4_template_and_api():
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "One?"},
        {"role": "assistant", "content": " 1 "},
        {"role": "user", "content": "Next?"},
    ]
    expected = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>system\nBe concise.<|im_end|>\n"
        "<|im_start|>user\nOne?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>1<|im_end|>\n"
        "<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    assert chat_prompt(messages, model_id=snapshot.QWEN4) == expected

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens and text == expected
            self.ids = [3, 4]
            return self

    spec = Completion.parse(
        dict(model=snapshot.QWEN4, messages=messages), Tokenizer(), snapshot.QWEN4, True
    )
    assert spec.prompt == [3, 4]


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_mixed_projection_and_decode_equivalence(bits):
    w = mx.random.normal((64, 256)).astype(mx.bfloat16)
    params = mx.quantize(w, bits=bits, group_size=64)
    weight = Matrix(*params, bits)
    x = mx.random.normal((1, 13, 256)).astype(mx.bfloat16)
    expected = mx.concatenate([weight(x[:, i : i + 1]) for i in range(13)], axis=1)
    assert mx.array_equal(weight(x), expected).item()
    assert mx.array_equal(
        Matrix(*params, bits, stable=False)(x.swapaxes(0, 1)), expected.swapaxes(0, 1)
    ).item()
    embeddings = mx.dequantize(*params, bits=bits, group_size=64)
    assert mx.array_equal(embeddings[:3], weight.embed(mx.arange(3))).item()


@pytest.mark.parametrize(("width", "outputs"), [(8192, 4), (2048, 1)])
def test_small_gate_reductions_match_across_input_shapes(width, outputs):
    w = mx.random.normal((outputs, width)).astype(mx.bfloat16)
    weight = Matrix(*mx.quantize(w, bits=8, group_size=64), 8)
    x = mx.random.normal((1, 128, width)).astype(mx.bfloat16)
    expected = weight.rows(x)
    rows = mx.concatenate([weight.rows(x[:, i : i + 1]) for i in range(128)], axis=1)
    assert mx.array_equal(expected, rows).item()
    assert mx.array_equal(expected, weight.rows(x.swapaxes(0, 1)).swapaxes(0, 1)).item()


def test_invalid_checkpoint_data_fails_early(tmp_path):
    with pytest.raises(ValueError, match="text checkpoint"):
        Shape().validate({})
    with pytest.raises(ValueError, match="quantization"):
        Reader({}, {}).matrix("x", 3, 64)
    reader = Reader({"unexpected": mx.zeros((1,))}, {})
    with pytest.raises(ValueError, match="Unmapped"):
        reader.finish()
    with pytest.raises(ValueError, match="Missing"):
        reader.take("x", (4,))
    (tmp_path / "ple-store.json").write_text(json.dumps({"version": 1}))
    with pytest.raises(ValueError, match="version"):
        open_table(tmp_path)


def test_ple_offsets_eos_and_chunk_boundary():
    ids = np.array([[10, 11, 12, 13, 99, 3, 4, 5]], np.int64)
    mult = [3, 5, 7]
    sizes = np.full((2, 8), 97)
    offsets = (np.arange(16) * 97).reshape(2, 8)
    full = row_ids(ids, 99, mult, sizes, offsets)
    left = row_ids(ids[:, :5], 99, mult, sizes, offsets)
    right = row_ids(ids[:, 3:], 99, mult, sizes, offsets)
    assert np.array_equal(full, np.concatenate([left, right], axis=1))
    assert full[0, 0, 0, 0] == ((12 * 3) ^ (11 * 5)) % 97
    assert full[0, 3, 1, 0] == ((3 * 3) ^ (99 * 5) ^ (99 * 7)) % 97 + 8 * 97


def test_ple_q3_read_duplicate_rows():
    weights = mx.random.normal((19, 128)).astype(mx.bfloat16)
    packed, scales, biases = mx.quantize(weights, bits=3, group_size=32)
    table = np.asarray(
        mx.concatenate([packed, scales.view(mx.uint32), biases.view(mx.uint32)], axis=1)
    )
    ids = (np.arange(64) % 19).reshape(2, 2, 2, 8)
    expected = mx.dequantize(packed, scales, biases, bits=3, group_size=32)
    for selected in (ids, ids[:1, :1]):
        result = read_rows(table, selected)
        assert mx.array_equal(
            result.reshape(-1, 128), expected[mx.array(selected.ravel(), mx.int32)]
        ).item()


def test_router_and_group_norm():
    logits = mx.array([[[0.0, 5.0, 2.0, 1.0, 4.0]]])
    chosen, probs = route(logits, 2)
    assert set(chosen.flatten().tolist()) == {1, 4}
    assert mx.allclose(probs.sum(axis=-1), mx.ones((1, 1))).item()
    x = mx.array([[3.0, 4.0], [0.0, 0.0]])
    y = centered_norm(x, mx.array([0.0, 1.0]))
    assert mx.allclose(y[0], mx.array([3.0, 8.0]) / (12.5 + 1e-6) ** 0.5).item()
    assert y[1].tolist() == [0, 0]


def test_metal_delta_matches_explicit_recurrence():
    shape = (2, 3, 16, 128)
    q, k = (mx.random.normal(shape) / 128**0.5 for _ in range(2))
    v = mx.random.normal((2, 3, 32, 128))
    decay, beta = (mx.random.uniform(shape=v.shape[:-1]) for _ in range(2))
    initial = mx.random.normal((2, 32, 128, 128)) * 0.1
    actual, state = scan(q, k, v, decay, beta, initial)
    ref = initial
    outputs = []
    for i in range(3):
        keys, queries = (mx.repeat(a[:, i], 2, axis=1) for a in (k, q))
        ref = ref * decay[:, i, :, None, None]
        error = v[:, i] - (ref @ keys[..., None]).squeeze(-1)
        ref = ref + (error * beta[:, i, :, None])[..., None] * keys[:, :, None]
        outputs.append((ref @ queries[..., None]).squeeze(-1))
    assert mx.allclose(state, ref, atol=2e-6).item()
    assert mx.allclose(actual, mx.stack(outputs, axis=1), atol=2e-6).item()


def test_partial_rope_rotates_first_64_only():
    x = mx.random.normal((2, 1, 4, 128))
    angles = mx.random.normal((4, 32))
    result = _rotate(x, angles)
    assert mx.array_equal(result[..., 64:], x[..., 64:]).item()
    assert mx.allclose(
        result[..., :32], x[..., :32] * mx.cos(angles) - x[..., 32:64] * mx.sin(angles), atol=1e-6
    ).item()


@pytest.mark.parametrize("tail", range(4))
def test_decode_mask_excludes_one_block_and_keeps_tail(tail):
    selected = mx.arange(1, 513)[None, None, :]
    mask = decode_mask(selected, 2052 + tail)
    assert mask.shape == (1, 1, 1, 2052 + tail)
    assert mx.array_equal(mask.flatten(), mx.arange(2052 + tail) >= 4).item()
    assert decode_mask(None, 1024) is None


@pytest.mark.parametrize(("context", "length"), [(1, 1), (31, 7), (128, 16), (2055, 6), (4096, 2)])
def test_qsa_compares_to_explicit_dense_mask(context, length):
    q = mx.random.normal((1, 16, length, 256))
    k, v = (mx.random.normal((1, 2, context, 256)) for _ in range(2))
    index_q = mx.ones((1, 4, length, 128))
    # Larger block ID always wins. No future or incomplete block may compete.
    index_k = mx.broadcast_to(
        mx.arange(context // 4, dtype=mx.float32)[:, None], (1, 1, context // 4, 128)
    )
    selected = select_blocks(index_q, index_k, context)
    actual = indexed_attention(q, k, v, selected)
    end = mx.arange(context - length + 1, context + 1)[:, None]
    tokens = mx.arange(context)
    valid = (tokens < end) & (tokens >= (end // 4 - 512) * 4)
    # An explicit FP64 oracle is independent of MLX's fused SDPA dispatch.
    queries, keys, values = (np.asarray(a, dtype=np.float64) for a in (q, k, v))
    dots = queries @ np.repeat(keys, 8, axis=1).swapaxes(-2, -1) / 16
    dots = np.where(np.asarray(valid), dots, -np.inf)
    weights = np.exp(dots - dots.max(axis=-1, keepdims=True))
    expected = (weights / weights.sum(axis=-1, keepdims=True)) @ np.repeat(values, 8, axis=1)
    np.testing.assert_allclose(np.asarray(actual), expected, atol=2e-5)


def test_state_owner_lifecycle(tmp_path):
    owner = object()
    state = SessionState(owner, 16, "rev", Shape())
    state.check(owner, 16)
    with pytest.raises(ValueError, match="capacity"):
        state.check(owner, 17)
    with pytest.raises(ValueError, match="empty"):
        state.save(tmp_path / "session.safetensors")
    with pytest.raises(ValueError, match="different"):
        SessionState(object(), 16, "rev", Shape()).restore(state.snapshot())
    state.close()
    with pytest.raises(ValueError, match="Closed"):
        state.snapshot()


def test_bad_disk_states_leave_session_unmodified(tmp_path):
    state = SessionState(object(), 4, "test:stable", Shape())
    empty = state.snapshot()
    path = str(tmp_path / "bad.safetensors")
    meta = {"version": "1", "length": "4", "revision": "test:stable", "history": "[1,2]"}
    for change, error in [
        ({"version": "2"}, "revision"),
        ({"revision": "test:native"}, "revision"),
        ({"history": "[0,-1]"}, "metadata"),
        ({"length": "5"}, "metadata"),
        ({}, "tensor: ple"),
    ]:
        mx.save_safetensors(path, {"ple": mx.ones((1, 9, 8192))}, metadata=meta | change)
        with pytest.raises(ValueError, match=error):
            state.load(path)
        assert state.current is empty


def test_native_admission_waits_instead_of_replaying():
    model = SimpleNamespace(stable=False, shape=Shape(), chunk_size=128)
    model.create_kv_cache = lambda n: SessionState(model, n, "native", model.shape)
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        make_runtime(model, 2, 128, 2, True)
    _, _, blocks = make_runtime(model, 2, 256, 2, False)
    queue = Scheduler(blocks, 2, 256)
    a = Request(model, [42] * 128, 3, 0)
    b = Request(model, [123], 1, 1)
    queue.add(a)
    queue.add(b)
    assert queue.schedule().prefill == [(a, 128)]
    assert list(queue.waiting) == [b] and queue.preemptions == 0
    assert queue.abort(0)
    assert queue.schedule().prefill == [(b, 1)]
    queue.close()
    assert not blocks.used and not blocks.prefixes


@pytest.mark.parametrize(("sequences", "tokens"), [(5, 128), (2, 257)])
def test_hybrid_limits(sequences, tokens):
    with pytest.raises(ValueError, match="up to 4"):
        make_runtime(SimpleNamespace(stable=True), sequences, tokens, None, False)


@pytest.mark.parametrize(
    ("sequences", "tokens", "chunk"), [(2, 144, 128), (2, 128, 127), (4, 64, 61), (4, 1, 1)]
)
def test_native_chunk_bound_does_not_depend_on_current_decoders(sequences, tokens, chunk):
    model = SimpleNamespace(stable=False, shape=Shape(), chunk_size=128)
    model.create_kv_cache = lambda n: SessionState(model, n, "native", model.shape)
    _, _, blocks = make_runtime(model, sequences, tokens, None, False)
    queue = Scheduler(blocks, sequences, tokens)
    try:
        a = Request(model, [2] * 40, 2, 0)
        b = Request(model, [3] * 256, 2, 1)
        queue.add(a)
        queue.add(b)
        plan = queue.schedule()
        assert plan.num_tokens <= tokens and plan.prefill[0] == (a, min(40, chunk))
        if chunk >= 40 and tokens - 40 < chunk:
            assert list(queue.waiting) == [b]
        queue.abort(0)
        assert queue.schedule().prefill == [(b, chunk)]
    finally:
        queue.close()
