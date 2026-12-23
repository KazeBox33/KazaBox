import json

import mlx.core as mx
import pytest

from kazebox.models.weights import Shape, Weights


def test_causal_forward_and_tied_embedding(mini):
    before, after = [], []
    logits = mini.forward([1, 2, 3], trace=before)
    mini.forward([1, 2, 3, 4, 5], trace=after)
    assert logits.shape == (256,)
    assert len(before) == 3
    for a, b in zip(before, after, strict=True):
        assert a.shape == (3, 128)
        assert mx.allclose(a, b[:3], rtol=0.02, atol=0.04).item()
    last = mini.ops.rms(before[-1][-1:], mini.weights.norm, mini.shape.eps)
    table = mini.ops.embed(mx.arange(256), mini.weights.embedding)
    independent = last.astype(mx.float32) @ table.astype(mx.float32).T
    assert mx.allclose(logits, independent[0], atol=0.025, rtol=0.01).item()


@pytest.mark.parametrize("ids", [[], [-1], [256], [True], [1.1], [0] * 257])
def test_invalid_inputs_fail_before_inference(mini, ids):
    with pytest.raises(ValueError):
        mini.forward(ids)


@pytest.mark.parametrize(
    "change",
    [
        {"num_key_value_heads": 0},
        {"num_key_value_heads": 3},
        {"use_qk_norm": False},
        {"quantization": {"bits": 4, "group_size": 64}},
        {"rope_scaling": {"type": "linear"}},
    ],
)
def test_invalid_config(mini_dir, tmp_path, change):
    config = json.loads((mini_dir / "config.json").read_text())
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config | change))
    with pytest.raises(ValueError):
        Shape.read(path)


def test_corrupt_tensor_fails_on_load(mini_dir, tmp_path):
    (tmp_path / "config.json").write_bytes((mini_dir / "config.json").read_bytes())
    weights = mx.load(str(mini_dir / "model.safetensors"))
    weights.pop("model.layers.1.self_attn.k_norm.weight")
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    with pytest.raises(ValueError, match="k_norm"):
        Weights.load(tmp_path)
