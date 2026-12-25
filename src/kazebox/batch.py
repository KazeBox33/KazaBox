# Adapted from TinyLLM Week 3 (Apache-2.0); see LICENSES and docs/tinyllm.md.
"""The Week 3 loop: one pending prefill and a fixed row for each active decode."""


class Request:
    def __init__(
        self, model, prompt_ids, max_tokens, prompt_idx, *, ignore_eos=False, temperature=0.0
    ):
        if not prompt_ids or any(
            type(t) is not int or not 0 <= t < model.shape.vocab for t in prompt_ids
        ):
            raise ValueError("Expected nonempty, valid prompt IDs")
        if (
            type(max_tokens) is not int
            or max_tokens < 0
            or len(prompt_ids) + max_tokens > model.shape.limit
        ):
            raise ValueError("Request exceeds model context")
        self.model = model
        self.prompt_idx = prompt_idx
        self.prompt_length = len(prompt_ids)
        self.tokens = list(prompt_ids)
        self.max_tokens = max_tokens
        self.ignore_eos = ignore_eos
        self.eos_token_ids = getattr(model, "eos_token_ids", {model.shape.eos})
        self.temperature = temperature
        self.finish_reason = None if max_tokens else "length"
        self.kv_cache = model.create_kv_cache(self.prompt_length + max_tokens)
        self.prefix = None  # Last full, indexed block of this request.

    def reset_cache(self):
        # Preemption drops K/V, never the prompt or already emitted tokens.
        self.kv_cache.close()
        self.kv_cache = self.model.create_kv_cache(self.prompt_length + self.max_tokens)
        self.prefix = None

    @property
    def offset(self):
        return self.kv_cache.length

    @property
    def is_done(self):
        return self.finish_reason is not None

    @property
    def is_prefill_done(self):
        return self.offset >= self.prompt_length

    @property
    def next_token(self):
        # The predicted token enters the cache on the *next* forward.
        return self.tokens[-1]

    def forward_chunk(self, count):
        # When resuming a preempted request, replay already emitted tokens too.
        chunk = self.tokens[self.offset : self.offset + count]
        last = self.offset + len(chunk) == len(self.tokens)
        scores = self.model.forward(chunk, state=self.kv_cache, cache_only=not last)
        if not last:
            self.kv_cache.evaluate()
        return scores

    def try_prefill(self, prefill_step):
        import mlx.core as mx

        if self.is_done or self.is_prefill_done:
            raise ValueError("Prefill called after completion")
        if (scores := self.forward_chunk(prefill_step)) is not None:
            token = mx.argmax(scores)
            self.kv_cache.evaluate(token)
            self.decode_done(token.item())

    def decode_done(self, token):
        if self.is_done:
            raise ValueError("Cannot advance a finished request")
        self.tokens.append(token)
        if not self.ignore_eos and token in self.eos_token_ids:
            self.finish_reason = "eos"
        elif len(self.tokens) - self.prompt_length == self.max_tokens:
            self.finish_reason = "length"


def _step(model, requests, kv_cache):
    import mlx.core as mx

    inputs = [[r.next_token if r else 0] for r in requests]
    scores = model.forward_batch(inputs, kv_cache)
    return mx.argmax(scores, axis=-1).tolist()


def batch_generate(model, tokenizer, prompts, max_seq_len=512, batch_size=5, prefill_step=128):
    """Like Week 3, take raw text and return (input index, text) in completion order."""
    from kazebox.kv_cache import BatchingKvCache

    if any(type(n) is not int or n <= 0 for n in (max_seq_len, batch_size, prefill_step)):
        raise ValueError("Sequence length, batch size and prefill step must be positive")
    if max_seq_len > model.shape.limit:
        raise ValueError("max_seq_len exceeds the model context")
    decode_requests = [None] * batch_size
    kv_cache = BatchingKvCache(batch_size)
    pending = None
    next_idx = 0
    result = []

    def finish(request):
        end = -1 if request.finish_reason == "eos" else None
        ids = request.tokens[request.prompt_length : end]
        # Match Week 3's BPE detokenizer; do not strip newlines or indentation.
        result.append((request.prompt_idx, tokenizer.decode(ids).removeprefix(" ")))

    try:
        while next_idx < len(prompts) or pending is not None or any(decode_requests):
            if pending is None and next_idx < len(prompts):
                encoded = tokenizer.encode(prompts[next_idx], add_special_tokens=False)
                ids = getattr(encoded, "ids", encoded)
                if len(ids) > max_seq_len:
                    raise ValueError("Prompt exceeds max_seq_len")
                pending = Request(model, ids, max_seq_len - len(ids), next_idx)
                pending.eos_token_ids = getattr(tokenizer, "eos_token_ids", pending.eos_token_ids)
                next_idx += 1

            if pending is not None:
                if not pending.is_done and not pending.is_prefill_done:
                    pending.try_prefill(prefill_step)
                if pending.is_done:
                    finish(pending)
                    pending.kv_cache.close()
                    pending = None
                elif pending.is_prefill_done and None in decode_requests:
                    slot = decode_requests.index(None)
                    kv_cache.add_request(pending.kv_cache, slot)
                    decode_requests[slot] = pending
                    pending = None

            if any(decode_requests):
                predictions = _step(model, decode_requests, kv_cache)
                for slot, request in enumerate(decode_requests):
                    if request is None:
                        continue
                    request.decode_done(predictions[slot])
                    if request.is_done:
                        finish(request)
                        kv_cache.remove_request(slot)
                        decode_requests[slot] = None
    finally:
        if pending is not None:
            pending.kv_cache.close()
        for slot in range(batch_size):
            kv_cache.remove_request(slot)
    return result
