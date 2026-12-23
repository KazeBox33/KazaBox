"""Opt-in integration tests using the pinned local checkpoint, never a download."""

import os

import mlx.core as mx
import pytest

from kazebox import snapshot
from kazebox.backends.metal import MetalOps
from kazebox.cli import encode
from kazebox.engine import generate, greedy_token
from kazebox.models.qwen3 import Qwen3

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
