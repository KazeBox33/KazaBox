# Adapted from TinyLLM (Apache-2.0) for KazeBox; see LICENSES and docs/tinyllm.md.
"""Flatten leading dimensions before entering the native W4/G128 primitive."""

from math import prod

import mlx.core as mx

from kazebox.extensions import tiny_llm_ext


def quantized_matmul(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
    *,
    use_simd: bool | None = None,
    use_simdgroup: bool | None = None,
) -> mx.array:
    # The current textbook calls the learner fork's use_simd switch use_simdgroup.
    if use_simd is not None and use_simdgroup is not None and use_simd != use_simdgroup:
        raise ValueError("use_simd and use_simdgroup disagree")
    if use_simd is None:
        use_simd = use_simdgroup if use_simdgroup is not None else True
    *batch_dims, hidden_dim = a.shape
    a = a.reshape(-1, hidden_dim)
    scales = mx.contiguous(scales)
    biases = mx.contiguous(biases)
    a = mx.contiguous(a)
    b = mx.contiguous(b)
    return tiny_llm_ext.quantized_matmul(
        scales,
        biases,
        group_size,
        bits,
        a,
        b,
        transpose_b,
        use_simd=use_simd,
    ).reshape(*batch_dims, -1)  # reshape 为-1表示自己推断


def quantized_matmul_vanilla(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    """Keep the one-thread-per-output Metal schedule callable as a control."""
    return quantized_matmul(scales, biases, group_size, bits, a, b, transpose_b, use_simd=False)


def quantized_matvec_custom(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    """Run the decode schedule on at most eight flattened activation rows."""
    if prod(a.shape[:-1]) > 8:
        raise ValueError("quantized_matvec_custom supports at most 8 input rows")
    return quantized_matmul(scales, biases, group_size, bits, a, b, transpose_b, use_simdgroup=True)
