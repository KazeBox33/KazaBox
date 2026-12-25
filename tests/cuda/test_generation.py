"""Real W4 tests, opt in with KAZEBOX_TEST_CUDA=1 on a single 24 GiB GPU."""

import os

import pytest

torch = pytest.importorskip("torch")
from benchmarks.common import fixed_input  # noqa: E402
from kazebox import LLM, SamplingParams  # noqa: E402
from kazebox.cli import encode  # noqa: E402

pytestmark = [
    pytest.mark.qwen4,
    pytest.mark.skipif(
        os.getenv("KAZEBOX_TEST_CUDA") != "1" or not torch.cuda.is_available(),
        reason="Set KAZEBOX_TEST_CUDA=1 with the local W4 checkpoint",
    ),
]


@pytest.fixture(scope="module")
def llm():
    with LLM(backend="cuda", max_num_seqs=4, max_num_batched_tokens=512) as instance:
        yield instance


@pytest.fixture(autouse=True)
def clear(llm):
    engine = llm.engine
    pool = engine.model.pool
    vacant = len(pool.free)
    yield
    engine.close()
    assert len(pool.free) == vacant
    assert sorted(pool.slots) == list(range(4))


def test_chat_and_graph_eager_equivalence(llm):
    prompts = [
        encode(llm.tokenizer, q, model_id=llm.model_id)
        for q in (
            "法国的首都是什么？只回答城市名。",
            "What is 17 plus 25? Respond with the number only.",
        )
    ]
    params = SamplingParams(8, ignore_eos=True)
    result = llm.generate(prompts, params)
    assert "巴黎" in result[0].text and "42" in result[1].text
    model = llm.engine.model
    model.graphs = False
    try:
        assert llm.generate(prompts, params) == result
    finally:
        model.graphs = True


def test_invalid_batch_never_claims_a_slot(llm):
    model = llm.engine.model
    sessions = [model.create_kv_cache(2), model.create_kv_cache(1)]
    for rows in ([[1], [-1]], [[1], [model.shape.vocab]], [[1, 2], [1, 2]], [[], []]):
        with pytest.raises(ValueError):
            model.forward_batch(rows, sessions)
        assert all(s.slot is None and not s.pages for s in sessions)
    for session in sessions:
        session.close()


def test_cuda_capacity_matches_allocations(llm):
    e = llm.engine
    prompts = [fixed_input(llm.tokenizer, n) for n in (141, 150)]
    llm.generate(prompts, SamplingParams(1))
    assert len(e.blocks.prefixes) == e.budget.prefix_slots
    assert e.blocks.allocated_bytes == e.budget.kv_bytes


def test_exact_hit_and_partial_page_fork(llm):
    engine = llm.engine
    prompt = fixed_input(llm.tokenizer, 147)
    params = SamplingParams(12, ignore_eos=True)
    expected = llm.generate([prompt], params)
    hits = engine.blocks.hits
    assert llm.generate([prompt], params) == expected
    assert engine.blocks.hits - hits == len(prompt)
    prefix = engine.blocks.prefixes[tuple(prompt)]
    changed = [prompt + [31], prompt + [82]]
    forks = []
    for row in changed:
        state = engine.model.create_kv_cache(len(row) + params.max_tokens)
        state.restore(prefix)
        state.prepare(1)
        assert state.pages[0] is prefix.pages[0]
        assert state.pages[1] is not prefix.pages[1]
        forks.append(state)
    assert forks[0].pages[1].index != forks[1].pages[1].index
    for state in forks:
        state.close()
    del forks, prefix
    out = llm.generate(changed, params)
    engine.blocks.prefixes.clear()
    # Rebuild two independent sessions with the same chunk boundaries, no prefix hit.
    model = engine.model
    for row, result in zip(changed, out, strict=True):
        state = model.create_kv_cache(len(row) + params.max_tokens)
        try:
            model.forward_batch([prompt], [state], cache_only=True)
            token = row[-1]
            for expected in result.token_ids:
                token = model.forward_batch([[token]], [state]).argmax(-1).item()
                assert token == expected
        finally:
            state.close()


def test_arrival_during_sparse_decode_and_slot_reuse(llm):
    engine = llm.engine
    params = SamplingParams(9, ignore_eos=True)
    long = fixed_input(llm.tokenizer, 2051)
    short = fixed_input(llm.tokenizer, 27)
    first = engine.add_request(long, params)
    tokens = {first: []}

    def step():
        for event in engine.step():
            tokens[event.request_id].append(event.token_id)

    while not tokens[first]:
        step()
    cancelled = engine.add_request(short, params)
    tokens[cancelled] = []
    step()
    step()
    assert len(tokens[cancelled]) == 2
    assert engine.abort_request(cancelled)
    late = engine.add_request(short, params)
    tokens[late] = []
    while engine.has_unfinished_requests():
        step()
    assert (2, True) in engine.model.captures
    assert tokens[cancelled] == tokens[late][:2]
    assert engine.blocks.used == 0
    engine.blocks.prefixes.clear()
    for key, prompt in ((first, long), (late, short)):
        assert tuple(tokens[key]) == llm.generate([prompt], params)[0].token_ids


def test_simultaneous_cold_siblings(llm):
    engine = llm.engine
    base = fixed_input(llm.tokenizer, 256)
    rows = [base + [i] for i in (16, 18, 20)]
    params = SamplingParams(4, ignore_eos=True)
    before = engine.blocks.hits
    steps = engine.scheduler.shared_prefix_steps
    results = llm.generate(rows, params)
    assert engine.blocks.hits - before == 512
    assert engine.scheduler.shared_prefix_steps - steps == 1
    assert engine.blocks.used == 0
    for row, out in zip(rows, results, strict=True):
        engine.blocks.prefixes.clear()
        llm.generate([base], params)
        assert llm.generate([row], params)[0] == out


def test_duplicate_prompts_sample_independently(llm):
    engine = llm.engine
    row = fixed_input(llm.tokenizer, 173)
    before = engine.blocks.hits
    result = llm.generate([row, row, row], [SamplingParams(i, ignore_eos=True) for i in (1, 2, 3)])
    assert engine.blocks.hits - before == 346
    assert [len(x.token_ids) for x in result] == [1, 2, 3]
    assert len({x.token_ids[0] for x in result}) == 1


def test_abort_during_prefill_and_decode(llm):
    e = llm.engine
    params = SamplingParams(6, ignore_eos=True)
    prompts = [fixed_input(llm.tokenizer, length) for length in (50, 700, 27)]
    a, b, c = [e.add_request(row, params) for row in prompts]
    assert [event.request_id for event in e.step()] == [a]
    assert e.abort_request(b) and e.abort_request(a) and not e.abort_request(a)
    output = []
    while e.has_unfinished_requests():
        for event in e.step():
            assert event.request_id == c
            output.append(event.token_id)
    assert tuple(output) == llm.generate([prompts[2]], params)[0].token_ids


def test_preemption_and_resume(llm, monkeypatch):
    e = llm.engine
    monkeypatch.setattr(e.blocks, "max_blocks", 2)
    monkeypatch.setattr(e.blocks, "prefix_slots", 0)
    before = e.scheduler.preemptions
    prompts = [fixed_input(llm.tokenizer, n) for n in (127, 124)]
    params = SamplingParams(6, ignore_eos=True)
    result = llm.generate(prompts, params)
    assert e.scheduler.preemptions > before
    assert [len(x.token_ids) for x in result] == [6, 6]
    assert not e.blocks.used


def test_sparse_boundary_and_replay(llm):
    e = llm.engine
    prompt = fixed_input(llm.tokenizer, 2051)
    params = SamplingParams(7, ignore_eos=True)
    result = llm.generate([prompt], params)
    assert llm.generate([prompt], params) == result
    assert (1, True) in e.model.captures
    assert e.blocks.used == 0
