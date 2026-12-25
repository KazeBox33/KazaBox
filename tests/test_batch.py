import mlx.core as mx
import pytest

from kazebox.backends.metal import MetalOps
from kazebox.batch import batch_generate
from kazebox.kv_cache import BatchingKvCache, PackedKvCache
from kazebox.models.qwen3 import Qwen3


class IdTokenizer:
    def encode(self, text, *, add_special_tokens):
        return list(text.encode())

    def decode(self, ids):
        return "".join(chr(i + 256) for i in ids)


@pytest.fixture(params=["metal", "mlx"])
def model(mini, request):
    return Qwen3(mini.weights, MetalOps()) if request.param == "metal" else mini


def assert_released(model):
    for pool in model.page_pools or []:
        assert pool.num_free_pages == pool.num_pages


def test_offsets_mask_and_cross_page(model):
    batch = BatchingKvCache(3)
    prompts = {0: [6] * 127, 2: [3, 4]}
    for slot, prompt in prompts.items():
        state = model.create_kv_cache(150)
        batch.add_request(state, slot)
        model.forward(prompt, state=state, cache_only=True)
        state.evaluate()

    for rows in ([[5, 7], [0, 0], [11, 13]], [[23], [0], [16]]):
        out = model.forward_batch(rows, batch)
        assert out.shape == (3, 256)
        assert mx.isfinite(out).all().item()
        for slot, prompt in prompts.items():
            prompt.extend(rows[slot])
            with model.create_kv_cache(150) as state:
                expected = model.forward(prompt, state=state)
                assert mx.allclose(out[slot], expected, atol=0.05, rtol=0.02).item()
            assert batch.slots[slot].length == len(prompt)
        assert batch.lengths.tolist() == [len(prompts[0]), 0, len(prompts[2])]
    for slot in range(3):
        batch.remove_request(slot)
    assert_released(model)


def test_short_request_finishes_and_later_prompt_fills_slot(model, monkeypatch):
    tokenizer = IdTokenizer()
    prompts = ["a", "123456789", "abcdefghi"]
    calls = []
    forward = model.forward_batch

    def record(rows, cache):
        calls.append(tuple(cache.slots))
        return forward(rows, cache)

    monkeypatch.setattr(model, "forward_batch", record)
    output = batch_generate(model, tokenizer, prompts, max_seq_len=11, batch_size=2)
    assert [i for i, _ in output] == [1, 2, 0]
    assert calls[1][0] is calls[2][0] and calls[1][1] is not calls[2][1]
    assert dict(output) == dict(batch_generate(model, tokenizer, prompts, 11, 1))
    assert_released(model)


def test_chunked_pending_request_and_full_prompt(model):
    prompts = ["a", "bc", "def", "0123456789"]
    result = batch_generate(model, IdTokenizer(), prompts, 10, 1, 2)
    assert sorted((i, len(ids)) for i, ids in result) == [(0, 9), (1, 8), (2, 7), (3, 0)]
    assert_released(model)


def test_invalid_prompt_closes_active_sessions(model):
    with pytest.raises(ValueError, match="max_seq_len"):
        batch_generate(model, IdTokenizer(), ["a", "too long"], 6, 2)
    assert_released(model)


def test_alternate_tokenizer_stop_token_is_not_emitted(model):
    tokenizer = IdTokenizer()
    tokenizer.eos_token_ids = set(range(model.shape.vocab))
    assert batch_generate(model, tokenizer, ["abcd", "ef"], 6, 2, 1) == [(0, ""), (1, "")]
    assert_released(model)


def test_layer_failure_rewinds_all_rows(mini, monkeypatch):
    m = Qwen3(mini.weights, MetalOps())
    batch = BatchingKvCache(2)
    for slot in range(2):
        batch.add_request(m.create_kv_cache(10), slot)
    mx.eval(m.forward_batch([[1], [2]], batch))
    paged = m.ops.paged
    calls = 0

    def fail(q, metadata):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("test")
        return paged(q, metadata)

    monkeypatch.setattr(m.ops, "paged", fail)
    with pytest.raises(RuntimeError, match="test"):
        m.forward_batch([[3], [4]], batch)
    for state in batch.slots:
        assert all(c.offset == state.length == 1 for c in state.paged_layers)
    mx.eval(m.forward_batch([[3], [4]], batch))
    for slot in range(2):
        batch.remove_request(slot)
    assert_released(m)


def test_packed_attention_keeps_positions_and_history_separate(mini):
    m = Qwen3(mini.weights, MetalOps())
    prompts = [[4] * 127, [1, 2], []]
    chunks = [[3], [8, 6], [5] * 129]
    states = [m.create_kv_cache(160) for _ in prompts]
    for prompt, state in zip(prompts, states, strict=True):
        if prompt:
            m.forward(prompt, state=state, cache_only=True)
            state.evaluate()
    cache = PackedKvCache(states)
    out = m.forward_batch(chunks, cache)
    assert cache.metadata.starts == (127, 2, 0)
    assert cache.metadata.query_lens == (1, 2, 129)
    assert cache.metadata.context_lens.tolist() == [128, 4, 129]
    assert cache.metadata.spans == [slice(0, 1), slice(1, 3), slice(3, 132)]
    assert cache.offsets.tolist() == [127, 2, 3, *range(129)]
    assert cache.last.tolist() == [0, 2, 131]
    assert out.shape == (3, 256)
    mx.eval(out)
    for i, state in enumerate(states):
        ids = prompts[i] + chunks[i]
        assert state.length == len(ids)
        assert mx.allclose(out[i], m.forward(ids), atol=0.05, rtol=0.02).item()
        state.close()
    assert_released(m)


def test_page_tables_are_bound_per_layout_not_per_batch_size(mini):
    from kazebox.attention_metadata import AttentionMetadata

    state = mini.create_kv_cache()
    meta = AttentionMetadata([state, None], [1, 1])
    assert meta.query_lens == (1, 0)
    assert meta.context_lens.tolist() == [1, 0]
    first = meta.block_table([[7, 2], []])
    assert meta.block_table([[7, 2], []]) is first
    assert first.tolist() == [[7, 2], [-1, -1]]
    assert meta.block_table([[4, 9], []]).tolist() == [[4, 9], [-1, -1]]
    state.close()
