import mlx.core as mx
import pytest

from kazebox.cache import SessionState
from kazebox.engine import generate


def test_paging_crosses_boundaries(mini):
    ids = list(range(79))
    ref = mini.forward(ids).astype(mx.float32)
    with SessionState(mini.shape, 79, page_size=32, page_order=[2, 0, 1]) as state:
        for start, end in [(0, 31), (31, 66), (66, 78), (78, 79)]:
            last = mini.forward(ids[start:end], state=state)
            mx.eval(last)
            assert state.length == end
        assert mx.allclose(last, ref, atol=0.06, rtol=0.03).item()
        with pytest.raises(ValueError, match="capacity"):
            mini.forward([44], state=state)
        assert state.length == 79
    assert state.closed and not state.layers
    with pytest.raises(ValueError, match="Closed"):
        mini.forward([1], state=state)


def test_only_valid_pages_visible(mini):
    with SessionState(mini.shape, 64, page_size=32, page_order=[1, 0]) as state:
        steps = mx.arange(47).astype(mx.bfloat16)
        k = mx.broadcast_to(steps[:, None, None], (47, 1, 128))
        buf = state.write(0, k, -k)
        assert buf.keys[32, 0, 0].item() == 0
        assert buf.keys[0, 0, 0].item() == 32
        actual, values = state.dense(buf, 47)
        assert mx.array_equal(actual, k).item()
        assert mx.array_equal(values, -k).item()


@pytest.mark.parametrize("order", [[1], [0, 0], [2, 0], [-1, 0], [False, 1]])
def test_bad_page_map(mini, order):
    with pytest.raises(ValueError, match="permutation"):
        SessionState(mini.shape, 64, page_size=32, page_order=order)


def test_no_cache_leakage_and_chunked_prefill(mini):
    ids = [1, 13, 25, 111, 87, 90]
    expected = generate(mini, ids, 6, stop_on_eos=False)
    seen = []
    generate(mini, [6, 0, 3], 2)
    chunked = generate(mini, ids, 6, chunk_size=3, stop_on_eos=False, on_token=seen.append)
    assert chunked.tokens == expected.tokens == tuple(seen)
    assert len(chunked.intervals) == 5
    assert chunked.finish_reason == "length"
    assert chunked.ttft > 0


def test_early_stop_and_exception_close_the_cache(mini):
    class Stopper:
        shape = mini.shape
        create_kv_cache = mini.create_kv_cache

        def forward(self, part, *, state, cache_only=False):
            self.received = state
            return mx.array([0.0] * self.shape.eos + [1.0])

    model = Stopper()
    emitted = []
    result = generate(model, [1], 5, on_token=emitted.append)
    assert result.finish_reason == "eos" and result.tokens == (255,)
    assert emitted == [] and result.decode_tps is None and model.received.closed

    def fail(_):
        raise RuntimeError("client disconnected")

    with pytest.raises(RuntimeError, match="disconnected"):
        generate(model, [1], 3, stop_on_eos=False, on_token=fail)
    assert model.received.closed and not model.received.layers


@pytest.mark.parametrize(
    "prompt,limit,chunk", [([], 1, None), ([1], 0, None), ([1], 2, 0), ([1], 256, 1)]
)
def test_invalid_request(mini, prompt, limit, chunk):
    with pytest.raises(ValueError):
        generate(mini, prompt, limit, chunk_size=chunk)


@pytest.mark.parametrize("limit", [1, 2, 3, 11])
@pytest.mark.parametrize("eos_index", [None, 0, 1, 2, 5])
def test_serial_generation_stops_before_issuing_another_decode(mini, limit, eos_index):
    class Scripted:
        shape = mini.shape
        create_kv_cache = mini.create_kv_cache

        def select(self, state):
            i = state.length
            self.steps = i + 1
            state.length += 1
            assert state.length <= state.capacity
            self.session = state
            index = self.shape.eos if i == eos_index else i
            return (mx.arange(self.shape.vocab) == index).astype(mx.float32)

        def forward(self, part, *, state):
            return self.select(state)

        def _forward_ids(self, ids, state):
            assert ids.shape == (1,)
            return self.select(state)

    model = Scripted()
    emitted = []
    result = generate(model, [7], limit, on_token=emitted.append)
    stopped = eos_index is not None and eos_index < limit
    assert emitted == list(range(eos_index if stopped else limit))
    assert result.tokens == tuple(emitted + ([255] if stopped else []))
    assert result.finish_reason == ("eos" if stopped else "length")
    assert model.steps == len(result.tokens)
    assert len(result.intervals) == len(result.tokens) - 1
    assert model.session.closed
