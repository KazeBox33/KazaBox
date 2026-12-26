"""Metal Qwen3 execution and MLX sampling shared with Qwen4."""

import mlx.core as mx

from kazebox.kv_cache import BatchingKvCache, DecodeLookahead, PackedKvCache


def sample(scores, requests):
    """[B, vocab] -> [B]. Greedy decoding doesn't need a softmax."""
    if all(r.temperature == 0 for r in requests):
        return mx.argmax(scores, axis=-1)
    return mx.stack(
        [
            mx.random.categorical(row.astype(mx.float32) / r.temperature)
            if r.temperature
            else mx.argmax(row)
            for row, r in zip(scores, requests, strict=True)
        ]
    )


def sample_prefill(request, scores):
    """Intermediate chunks update the cache but must not consume a sample."""
    if scores is None:
        return None
    token = sample(scores[None], [request])
    request.kv_cache.evaluate(token)
    return token.item()


class ModelRunner:
    def __init__(self, model, enable_async_decode=True):
        self.model = model
        self.async_decode = enable_async_decode and model.ops.use_mpp
        self.pending = None

    def decode(self, requests):
        # The engine compacts live rows. A slot is not a physical page number.
        states = [r.kv_cache for r in requests]
        pending, self.pending = self.pending, None
        reuse = pending is not None and pending[0].cache.slots == states
        if reuse:
            view, tokens = pending
            view.commit()
            cache = view.cache
        else:
            cache = BatchingKvCache(len(requests))
            for i, state in enumerate(states):
                cache.add_request(state, i)
            inputs = [[r.next_token] for r in requests]
            scores = self.model.forward_batch(inputs, cache)
            tokens = sample(scores, requests).astype(mx.int32)

        # Only speculate on existing private pages. A changed batch discards the
        # prediction; its unused tail position will be overwritten on the next write.
        if (
            self.async_decode
            and len(cache.decode_pages) == self.model.shape.layers
            and all(
                r.temperature == 0
                and r.offset % r.kv_cache.page_size != 0
                and r.offset + 1 < r.kv_cache.capacity
                for r in requests
            )
        ):
            if not reuse:
                mx.async_eval(tokens)
            view = DecodeLookahead(cache)
            scores = self.model._transform(tokens[:, None], view, None, False)
            ahead = mx.argmax(scores, axis=-1).astype(mx.int32)
            mx.async_eval(ahead)
            self.pending = view, ahead
        return tokens.tolist()

    def packed(self, plan):
        jobs = plan.jobs()
        cache = PackedKvCache([r.kv_cache for r, _ in jobs])
        rows = [r.tokens[r.offset : r.offset + n] for r, n in jobs]
        scores = self.model.forward_batch(rows, cache)
        # Only the last chunk can be incomplete. Never sample it or advance its RNG.
        ready = [r for r, _ in jobs if r.offset == len(r.tokens)]
        tokens = iter(sample(scores[: len(ready)], ready).tolist())
        for request, count in jobs:
            yield request, count, next(tokens, None)

    def run(self, plan):
        if plan.prefill:
            self.pending = None
            if self.model.ops.use_mpp and (plan.decode or len(plan.prefill) > 1):
                yield from self.packed(plan)
                return
        if plan.decode:
            predictions = self.decode(plan.decode)
            for request, token in zip(plan.decode, predictions, strict=True):
                yield request, 1, token
        for request, count in plan.prefill:
            scores = request.forward_chunk(count)
            yield request, count, sample_prefill(request, scores)
