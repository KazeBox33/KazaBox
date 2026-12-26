"""Check model routing and CLI defaults without loading weights or GPU libraries."""

import json

import pytest

import kazebox
from kazebox import cli, snapshot
from kazebox.loading import ModelSpec


def checkpoint(directory, config, files):
    for name in files:
        path = directory / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    (directory / "config.json").write_text(json.dumps(config))


def test_mac_defaults_depend_on_model_and_request_path(tmp_path):
    checkpoint(tmp_path, {"model_type": "qwen3"}, snapshot.SHA256)
    assert ModelSpec.resolve(tmp_path).backend == "metal"
    assert ModelSpec.resolve(tmp_path, "cuda").model_id == snapshot.QWEN3
    with pytest.raises(ValueError, match="Qwen3"):
        ModelSpec.resolve(tmp_path, "mlx-native")

    checkpoint(tmp_path, {"model_type": "qwen4_moe"}, snapshot.Q4_SHA256)
    assert ModelSpec.resolve(tmp_path, single=True).backend == "mlx-native"
    assert ModelSpec.resolve(tmp_path).backend == "mlx-hybrid"
    with pytest.raises(ValueError, match="CUDA requires"):
        ModelSpec.resolve(tmp_path, "cuda")


def test_cuda_default_and_official_alias(tmp_path, monkeypatch):
    config = {
        "model_type": "qwen4_moe",
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    }
    checkpoint(tmp_path, config, snapshot.W4_SHA256)
    monkeypatch.setenv("KAZEBOX_QWEN4_W4_MODEL", str(tmp_path))
    spec = ModelSpec.resolve(backend="cuda")
    assert spec.variant == snapshot.QWEN4_W4 and spec.model_id == snapshot.QWEN4
    assert spec == ModelSpec.resolve(snapshot.W4_REPO, "cuda")
    with pytest.raises(ValueError, match="official"):
        spec.load(warm_experts=True)

    config = {"model_type": "qwen4_moe", "text_config": {"split_ngram_parts": 128}}
    checkpoint(tmp_path, config, snapshot.BF16_SHA256)
    with pytest.raises(ValueError, match="alias"):
        ModelSpec.resolve(snapshot.QWEN4_W4, "cuda")
    with pytest.raises(ValueError, match="requires --backend cuda"):
        ModelSpec.resolve(tmp_path)
    official = ModelSpec.resolve(tmp_path, "cuda")
    assert official.variant == snapshot.QWEN4_BF16
    with pytest.raises(ValueError, match="warm-experts"):
        official.load(expert_overlap=True)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["run", "hello", "--chunk-size", "64"], (1, 64, False, True, "off")),
        (["batch", "a", "b"], (None, None, True, True, None)),
        (["serve", "--no-prefix-cache", "--no-async-decode"], (None, None, False, False, None)),
    ],
)
def test_cli_passes_the_same_limits_to_llm(argv, expected, tmp_path, monkeypatch):
    args = cli.build_parser().parse_args(
        [*argv, "--backend", "cuda", "--cold-ple", "--no-cuda-graph"]
    )
    spec = ModelSpec(tmp_path, snapshot.QWEN4_W4, "cuda")
    monkeypatch.setattr(kazebox, "LLM", lambda model, **options: options)
    options = cli.load_llm(spec, args)
    assert (
        options["max_num_seqs"],
        options["max_num_batched_tokens"],
        options["enable_prefix_caching"],
        options["enable_async_decode"],
        options["projections"],
    ) == expected
    assert not options["warm_ple"] and not options["cuda_graphs"]
