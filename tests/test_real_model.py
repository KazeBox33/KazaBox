"""Opt-in integration tests using the pinned local checkpoint, never a download."""

import os

import mlx.core as mx
import pytest

from kazebox import LLM, LLMEngine, SamplingParams, snapshot
from kazebox.backends.metal import MetalOps
from kazebox.cli import encode
from kazebox.engine import generate, greedy_token
from kazebox.models.qwen3 import Qwen3
from kazebox.prompts import chat_prompt

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(os.getenv("KAZEBOX_TEST_MODEL") != "1", reason="Set KAZEBOX_TEST_MODEL=1"),
]


def test_chat_template_matches_pinned_tokenizer():
    from transformers import AutoTokenizer

    path = snapshot.resolve()
    actual = snapshot.tokenizer(path)
    expected = AutoTokenizer.from_pretrained(path, local_files_only=True)
    for prompt in ["Where is Paris?", "请用 Python 输出数字 42。"]:
        chat = expected.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert encode(actual, prompt) == expected.encode(chat, add_special_tokens=False)
        assert encode(actual, prompt, raw=True) == expected.encode(prompt, add_special_tokens=False)
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "1 + 2?"},
        {"role": "assistant", "content": "<think>sum</think>\n\n3"},
        {"role": "user", "content": "加一呢？"},
    ]
    assert chat_prompt(messages) == expected.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def test_metal_stream_matches_serial_decode():
    path = snapshot.resolve()
    snapshot.verify(path)
    model = Qwen3.load(path, MetalOps())
    ids = encode(snapshot.tokenizer(path), "Show a simple for loop in Python.")
    observed = []
    out = generate(model, ids, 12, stop_on_eos=False, on_token=observed.append)
    assert list(out.tokens) == observed
    from kazebox.cache import SessionState

    with SessionState(model.shape, len(ids) + 11) as state:
        for i, token in enumerate(out.tokens):
            scores = model.forward(ids if not i else [out.tokens[i - 1]], state=state)
            assert mx.all(mx.isfinite(scores)).item()
            assert greedy_token(scores).item() == token
        assert state.length == len(ids) + 11


def test_real_shared_prefix_decode_and_reuse():
    from kazebox.extensions import prefill

    model = Qwen3.load(snapshot.resolve(), MetalOps())
    prefix = [37] * 128
    prompts = [prefix + [1], prefix + [2, 3, 4], prefix + [5]]
    with LLMEngine(model, max_blocks=4) as engine:
        engine.add_request(prefix, SamplingParams(1))
        engine.step()
        output = {engine.add_request(p, SamplingParams(3, ignore_eos=True)): [] for p in prompts}
        while engine.has_unfinished_requests():
            for event in engine.step():
                output[event.request_id].append(event.token_id)
        assert engine.blocks.hits == 3 * 128
        assert engine.blocks.used == 1
        if prefill.SUPPORTED:
            assert model.ops.calls["batch_decode"] == 2 * model.shape.layers
    assert engine.blocks.used == 0
    for ids, generated in zip(prompts, output.values(), strict=True):
        assert len(generated) == 3
        with model.create_kv_cache() as state:
            # Check the chosen logits under the same history, allowing BF16 near-ties.
            for i, token in enumerate(generated):
                logits = model.forward(ids if i == 0 else [generated[i - 1]], state=state)
                assert (mx.max(logits) - logits[token]).item() <= 0.25


def test_real_projection_modes_across_mixed_and_shared_steps():
    prompts = [[17] * 128 + [3], [8, 13, 21], [17] * 128 + [4, 5]]
    params = SamplingParams(8, ignore_eos=True)

    def run(mode):
        with LLM(projections=mode, max_blocks=8, max_num_batched_tokens=192) as llm:
            cold = llm.generate(prompts, params)
            hot = llm.generate(prompts, params)
            assert llm.engine.blocks.hits >= 256
            return cold, hot

    expected = run("off")
    assert run("decode") == expected
    assert run("all") == expected
