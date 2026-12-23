import numpy as np
import pytest

from benchmarks.run import digest, fixed_input, summarize
from benchmarks.validate import check_choice, cosine
from kazebox.engine import Generation


def test_arrival_metrics_exclude_first_token():
    stats = Generation.from_times([1, 2, 3], "length", 1, [3, 3.125, 3.5])
    assert stats.ttft == 2
    assert stats.intervals == (0.125, 0.375)
    assert stats.decode_tps == 4
    assert Generation.from_times([1], "eos", 1, [3]).decode_tps is None
    with pytest.raises(ValueError):
        Generation.from_times([1], "eos", 1, [])


def test_summary_uses_medians_and_pooled_percentiles():
    rows = [
        {
            "backend": "metal",
            "input_tokens": 512,
            "output_sha256": "fixed",
            "load_ms": 40,
            "first_ttft_ms": 65,
            "ttft_ms": t,
            "prompt_tps": 1.0,
            "decode_tps": 2.0,
            "tpot_ms": 500,
            "peak_gib": t,
            "rss_peak_gib": t + 1,
            "itls_ms": list(range(1, 101)),
        }
        for t in [3, 1, 90]
    ]
    (result,) = summarize(rows)
    assert result["runs"] == 3
    assert result["ttft_ms"] == 3 and result["peak_gib"] == 90
    assert result["itl_p95_ms"] == 95 and result["itl_samples"] == 300
    assert result["total_ms"] == 5053
    assert result["rss_peak_gib"] == 91
    assert "matches_mlx_lm" not in result
    assert result["stable_tokens"]
    official = rows[0] | {"backend": "mlx-lm", "output_sha256": "other"}
    custom, native = summarize([*rows, official])
    assert not custom["matches_mlx_lm"] and native["matches_mlx_lm"]
    original = rows[0] | {"backend": "tinyllm"}
    custom, native, tiny = summarize([*rows, official, original])
    assert custom["matches_tinyllm"] and not custom["matches_mlx_lm"]
    assert not native["matches_tinyllm"] and tiny["matches_tinyllm"]
    baseline = rows[0] | {"backend": "metal-base"}
    custom, native, _ = summarize([*rows, official, baseline])
    assert custom["matches_metal_base"] and not native["matches_metal_base"]
    rows[1]["output_sha256"] = "different"
    assert not summarize(rows)[0]["stable_tokens"]


def test_projection_replay_uses_each_layers_real_input(mini):
    from benchmarks.prefill import PROJECTIONS, capture, measure
    from kazebox.extensions.prefill import SUPPORTED

    inputs = capture(mini.weights, list(range(129)), (0, 1))
    assert tuple(inputs) == PROJECTIONS
    for name, pairs in inputs.items():
        for (x, w), block in zip(pairs, mini.weights.blocks, strict=True):
            assert w is getattr(block, name)
            assert x.shape == (129, w.packed.shape[1] * 8)
    if SUPPORTED:
        results = measure(inputs, 3)
        assert tuple(results) == (*PROJECTIONS, "combined")
        for result in results.values():
            assert set(result["median_ms"]) == {"metal-base", "metal-w4", "mlx"}
            assert all(len(times) == 3 for times in result["samples_ms"].values())


def test_workloads_have_repeatable_lengths():
    class Bytes:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            self.ids = list(text.encode())
            return self

    short = fixed_input(Bytes(), 512)
    long = fixed_input(Bytes(), 2048)
    assert len(short) == 512 and len(long) == 2048
    assert digest(short) == digest(fixed_input(Bytes(), 512))
    assert digest(short) != digest(long)
    assert short[-20:] == long[-20:]


def test_logit_tie_is_reported_not_counted_as_a_match(capsys):
    ref = np.array([27.375, 27.5])
    assert check_choice(1, ref, ref) == 1
    assert check_choice(2, np.array([27.5, 27.5]), ref) == 0
    assert "step 2" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="near-tie"):
        check_choice(3, np.array([30, 22]), ref)
    with pytest.raises(AssertionError, match="near-tie"):
        check_choice(4, np.array([27.5, 27.5]), np.array([26, 28]))


def test_short_reference_rejects_bad_logits():
    with pytest.raises(AssertionError, match="similarity"):
        cosine(np.array([1, 2]), np.array([-2, 1]))
    with pytest.raises(AssertionError, match="similarity"):
        cosine(np.array([1, 2]), np.array([np.nan, 1]))
