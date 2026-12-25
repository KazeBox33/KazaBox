from benchmarks.qwen4 import compare_outputs, summarize


def test_reference_comparison_tracks_round_length_and_first_difference():
    def trial(name, r, rows):
        runs = [dict(prompt_tokens=n, output_ids=ids) for n, ids in rows]
        return dict(round=r, backend=name, runs=runs)

    results = [
        trial("reference", 0, [(512, [1, 2]), (128, [3, 4])]),
        trial("mlx-native", 1, [(128, [7, 8])]),
        trial("mlx-hybrid", 0, [(128, [8, 9])]),
        trial("mlx-native", 0, [(128, [3, 5]), (512, [1, 2])]),
        trial("reference", 1, [(128, [7, 8])]),
    ]
    assert compare_outputs(results) == dict(
        matched=5, total=6, differences=[dict(round=0, prompt_tokens=128, first_mismatch=1)]
    )


def test_tpot_counts_all_intervals_not_per_round_medians():
    runs = [
        dict(
            prompt_tokens=512,
            ttft_ms=100 + r,
            prefill_tps=12.0,
            decode_tps=9.0,
            end_to_end_tps=4.0,
            seconds=3.0,
            intervals_ms=list(range(r * 10, (r + 1) * 10)),
        )
        for r in range(3)
    ]
    (row,) = summarize(runs)
    assert row["ttft_ms"] == 101
    assert row["p50_ms"] == 14.5 and row["p95_ms"] == 28
