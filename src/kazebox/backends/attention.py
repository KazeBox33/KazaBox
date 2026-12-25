# Adapted from TinyLLM (Apache-2.0) for KazeBox; see LICENSES and docs/tinyllm.md.
"""TinyLLM grouped attention, Week 2 dense prefill and Week 3 page walks."""

import math

import mlx.core as mx

from kazebox.extensions import prefill, tiny_llm_ext

_NO_ATTENTION_MASK = mx.zeros((1,), dtype=mx.float32)
DENSE_PREFILL_MIN_QUERY = 9


def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    """为当前块的 L 个 Query 和包含历史前缀的 S 个 Key 构造加性掩码。"""
    if L > S:
        raise ValueError("causal attention requires S >= L")

    # 块内第 i 行对应绝对位置 prefix_len + i，可看到此前的所有 Key 和自身。
    prefix_len = S - L
    visible = mx.tri(L, S, k=prefix_len, dtype=mx.bool_)
    return mx.where(visible, mx.array(0, dtype=dtype), mx.array(-mx.inf, dtype=dtype))


def scaled_dot_product_attention_grouped(  # k v 复用头
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])

    expected_shape = query.shape

    *batch_dims, H_q, L, D = query.shape
    H, S, _ = key.shape[-3:]
    n_repeats = H_q // H

    query = query.reshape(*batch_dims, H, n_repeats, L, D)
    key = key.reshape(*batch_dims, H, 1, S, D)
    value = value.reshape(*batch_dims, H, 1, S, D)

    scores = query @ key.swapaxes(-1, -2) * scale

    fully_masked = None
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"unsupported attention mask: {mask}")
        scores = scores + causal_mask(L, S, scores.dtype)
    elif mask is not None:
        mask = mx.broadcast_to(mask, (*batch_dims, H_q, L, S))
        mask = mask.reshape(*batch_dims, H, n_repeats, L, S)
        # Avoid softmax(-inf, ..., -inf); empty rows contribute no value.
        fully_masked = mx.all(mask == -mx.inf, axis=-1, keepdims=True)
        scores = mx.where(fully_masked, 0, scores + mask)

    attention_weights = mx.softmax(scores, axis=-1)
    if fully_masked is not None:
        attention_weights = mx.where(fully_masked, 0, attention_weights)
    output = attention_weights @ value
    return output.reshape(expected_shape)


def paged_attention(
    query: mx.array,  # (B,H,L,D)
    key_pages: mx.array,  # (P,H_kv,page_size,D)
    value_pages: mx.array,
    block_table: mx.array,
    context_lens: mx.array,
    page_size: int,
    scale: float | None = None,
    mask: mx.array | str | None = None,
    *,
    use_mpp: bool = False,
    shared_pages: frozenset[int] = frozenset(),
    pool_views: bool = False,
) -> mx.array:
    """Read paged K/V directly through the request-local block table."""
    if query.ndim != 4:
        raise ValueError("query must be 4D [B, H_q, L, D]")
    if key_pages.ndim != 4 or value_pages.ndim != 4 or key_pages.shape != value_pages.shape:
        raise ValueError("K/V pages must share shape [P, H_kv, page_size, D]")
    if block_table.ndim != 2 or context_lens.ndim != 1:
        raise ValueError("block_table and context_lens must have ranks 2 and 1")
    if block_table.dtype != mx.int32 or context_lens.dtype != mx.int32:
        raise ValueError("block_table and context_lens must be int32")
    if type(page_size) is not int or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if mask is not None and not (isinstance(mask, str) and mask == "causal"):
        raise ValueError("paged attention supports only mask=None or mask='causal'")

    batch, query_heads, length, dim = query.shape
    page_count, kv_heads, stored_page_size, page_dim = key_pages.shape
    if (
        min(
            batch,
            query_heads,
            length,
            dim,
            page_count,
            kv_heads,
            stored_page_size,
            page_dim,
        )
        <= 0
    ):
        raise ValueError("paged attention dimensions must be positive")
    if query_heads % kv_heads != 0:
        raise ValueError("query heads must be divisible by K/V heads")
    if stored_page_size != page_size or page_dim != dim:
        raise ValueError("page size or head dimension does not match query")
    if block_table.shape[0] != batch or context_lens.shape[0] != batch:
        raise ValueError("query and paged metadata batch sizes must match")
    if block_table.shape[1] <= 0:
        raise ValueError("block_table must contain at least one page slot")
    if query.dtype != key_pages.dtype or query.dtype != value_pages.dtype:
        raise ValueError("query and K/V pages must have the same dtype")
    if query.dtype not in (mx.float32, mx.bfloat16):
        raise ValueError("paged attention supports float32 or bfloat16 inputs")
    if dim > 128:
        raise ValueError("paged attention supports head dimensions up to 128")

    # Validate page ownership and live lengths before passing metadata to Metal.
    context_values = context_lens.tolist()
    block_rows = block_table.tolist()
    live_page_ids = {}
    for batch_idx, (context_len, row) in enumerate(zip(context_values, block_rows, strict=True)):
        if context_len < 0:
            raise ValueError(f"context_lens[{batch_idx}] must be nonnegative")
        live_pages = (context_len + page_size - 1) // page_size
        if live_pages > block_table.shape[1]:
            raise ValueError(f"context_lens[{batch_idx}] is not covered by block_table")
        for logical_page, page_id in enumerate(row):
            if logical_page < live_pages:
                if page_id < 0 or page_id >= page_count:
                    raise ValueError(f"live page id {page_id} is outside page storage")
                # Across rows only the same complete, read-only prefix can be shared.
                full = (logical_page + 1) * page_size <= context_len
                if page_id in live_page_ids and not (
                    page_id in shared_pages and full and live_page_ids[page_id] == logical_page
                ):
                    raise ValueError(f"live page id {page_id} is aliased")
                live_page_ids[page_id] = logical_page if full else -1
            elif page_id != -1:
                raise ValueError("unused block_table entries must be -1")
        if 0 < context_len < length:
            raise ValueError("an active context must be at least as long as the query")
    # A pool slice is already row-contiguous. Asking MLX to compact a short
    # view of a larger allocation can copy the entire live cache on every step.
    if not pool_views:
        key_pages, value_pages = mx.contiguous(key_pages), mx.contiguous(value_pages)
    factor = dim**-0.5 if scale is None else float(scale)
    if use_mpp:
        if not prefill.SUPPORTED or batch != 1 or mask != "causal" or factor != dim**-0.5:
            raise ValueError("MPP prefill requires one causal request and standard scaling on M5")
        if context_values[0] == 0:
            return mx.zeros_like(query)
        # The native fast path can read Q in its original [L,H,D] layout and
        # write the same layout for out_proj. No dense KV gather or Q copy.
        out = prefill.paged(
            mx.contiguous(query[0].transpose(1, 0, 2)),
            key_pages,
            value_pages,
            mx.contiguous(block_table),
            context_values[0],
        )
        return out.transpose(1, 0, 2)[None]
    q = mx.contiguous(query.reshape(batch * query_heads, length, dim))  # 调整 shape
    result = tiny_llm_ext.paged_attention(
        q,
        key_pages,
        value_pages,
        mx.contiguous(block_table),
        mx.contiguous(context_lens),
        factor,
        mask == "causal",
        kv_heads,
        query_heads,
    )
    return mx.contiguous(result.reshape(batch, query_heads, length, dim))


def _prepare_dense_attention_inputs(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    mask: mx.array | str | None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, bool, bool]:
    """Validate and flatten grouped-query inputs for the tiled prefill kernel."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("dense attention expects [B,H,L,D] query, key, and value")
    batch_size, num_heads, query_length, head_dim = query.shape
    key_batch_size, num_kv_heads, context_length, key_head_dim = key.shape
    if batch_size != key_batch_size or key.shape != value.shape:
        raise ValueError("query, key, and value batch dimensions must match")
    if (
        min(num_heads, num_kv_heads, context_length) < 1
        or head_dim != key_head_dim
        or num_heads % num_kv_heads != 0
    ):
        raise ValueError("incompatible grouped-query attention shapes")
    if mask is not None and not isinstance(mask, (str, mx.array)):
        raise ValueError("expected a causal or additive attention mask")
    if isinstance(mask, str) and mask != "causal":
        raise ValueError(f"unsupported attention mask: {mask}")

    query = mx.contiguous(query.reshape(batch_size * num_heads, query_length, head_dim))
    key = mx.contiguous(key.reshape(batch_size * num_kv_heads, context_length, head_dim))
    value = mx.contiguous(value.reshape(batch_size * num_kv_heads, context_length, head_dim))
    is_causal = isinstance(mask, str) and mask == "causal"
    has_mask = isinstance(mask, mx.array)
    if has_mask:
        mask = mx.broadcast_to(mask, (batch_size, num_heads, query_length, context_length))
        mask = mx.contiguous(
            mask.astype(mx.float32).reshape(batch_size * num_heads, query_length, context_length)
        )
    else:
        mask = _NO_ATTENTION_MASK
    return query, key, value, mask, is_causal, has_mask


def dense_prefill_attention_mma(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Run the learner-owned BQ32/BK16 online-softmax prefill kernel."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("dense attention expects [B,H,L,D] query, key, and value")
    expected_shape = query.shape
    _, num_heads, query_length, head_dim = query.shape
    num_kv_heads = key.shape[1]
    if any(x.dtype != mx.bfloat16 for x in (query, key, value)) or head_dim != 128:
        raise ValueError("tiled dense prefill requires BF16 query/key/value with D=128")
    if query_length < DENSE_PREFILL_MIN_QUERY:
        raise ValueError(f"tiled dense prefill requires L >= {DENSE_PREFILL_MIN_QUERY}")
    query, key, value, mask, is_causal, has_mask = _prepare_dense_attention_inputs(
        query, key, value, mask
    )
    result = tiny_llm_ext._ext._dense_attention_prefill_mma(
        query,
        key,
        value,
        mask,
        scale,
        is_causal,
        has_mask,
        num_heads,
        num_kv_heads,
    )
    return result.reshape(expected_shape)
