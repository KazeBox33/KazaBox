from types import SimpleNamespace

import pytest

from kazebox import LLM, SamplingParams, snapshot


class Bytes:
    def encode(self, text, *, add_special_tokens):
        return SimpleNamespace(ids=list(text.encode()))

    def decode(self, ids):
        return bytes(ids).hex()


@pytest.fixture
def llm(mini_dir, monkeypatch):
    monkeypatch.setattr(snapshot, "resolve", lambda _: mini_dir)
    monkeypatch.setattr(snapshot, "tokenizer", lambda _: Bytes())
    with LLM(max_num_seqs=2, max_num_batched_tokens=8) as llm:
        yield llm
    assert llm.engine.blocks.used == 0


def test_generation_returns_input_order_and_per_request_limits(llm):
    prompts = ["abcd", [2, 3], "ef"]
    params = [SamplingParams(n, ignore_eos=True) for n in [6, 1, 4]]
    out = llm.generate(prompts, params)
    assert [len(r.token_ids) for r in out] == [6, 1, 4]
    assert all(r.finish_reason == "length" and r.text == bytes(r.token_ids).hex() for r in out)
    assert llm.generate([]) == []
    assert not llm.engine.has_unfinished_requests()


def test_submission_error_and_busy_engine(llm):
    with pytest.raises(ValueError):
        llm.generate(["abcd", ""], SamplingParams(3))
    with pytest.raises(ValueError):
        llm.generate(["a", "b"], [SamplingParams(3)])
    with pytest.raises(TypeError):
        llm.generate("one string")
    assert not llm.engine.has_unfinished_requests()
    active = llm.engine.add_request([7], SamplingParams(2))
    with pytest.raises(RuntimeError, match="pending"):
        llm.generate(["next"])
    assert llm.engine.abort_request(active)
    assert len(llm.generate([[1]], SamplingParams(1))) == 1
