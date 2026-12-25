"""Run the original TinyLLM model on the CUDA backend with no MLX dependency."""

import os
import weakref

import pytest

torch = pytest.importorskip("torch")
from benchmarks.common import fixed_input  # noqa: E402
from kazebox import LLM, SamplingParams  # noqa: E402
from kazebox.cli import encode  # noqa: E402


@pytest.mark.model
@pytest.mark.skipif(
    os.getenv("KAZEBOX_TEST_CUDA_QWEN3") != "1" or not torch.cuda.is_available(),
    reason="Set KAZEBOX_TEST_CUDA_QWEN3=1 with the local Qwen3-4B checkpoint",
)
def test_qwen3_w4_chat_and_page_reuse():
    with LLM("Qwen3-4B", backend="cuda", max_num_seqs=2, max_context=512) as llm:
        prompts = [
            encode(llm.tokenizer, p)
            for p in (
                "法国的首都是哪里？只回答城市名。",
                "What is 17 + 25? Answer with a number only.",
            )
        ]
        a, b = llm.generate(prompts, SamplingParams(16))
        assert "巴黎" in a.text and "42" in b.text
        assert not llm.engine.model.pool.recurrent
        prompt = fixed_input(llm.tokenizer, 147)
        params = SamplingParams(8, ignore_eos=True)
        expected = llm.generate([prompt], params)
        hits = llm.engine.blocks.hits
        assert llm.generate([prompt], params) == expected
        assert llm.engine.blocks.hits == hits + len(prompt)
        assert llm.engine.blocks.allocated_bytes <= llm.engine.budget.kv_bytes
        llm.engine.close()
        assert len(llm.engine.model.pool.free) == llm.engine.budget.pages
        pool = weakref.ref(llm.engine.model.pool)
    assert pool() is None
