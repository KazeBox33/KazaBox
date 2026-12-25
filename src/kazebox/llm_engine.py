"""One step-driven scheduler for paged and hybrid sessions."""

import math
from dataclasses import dataclass
from itertools import count

from kazebox.batch import Request
from kazebox.capacity import KvBudget, block_bytes, profile_budget
from kazebox.scheduler import Scheduler


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0
    ignore_eos: bool = False

    def __post_init__(self):
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if (
            type(self.temperature) not in (float, int)
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be finite and nonnegative")
        if type(self.ignore_eos) is not bool:
            raise ValueError("ignore_eos must be a boolean")


DEFAULT_PARAMS = SamplingParams()


@dataclass(frozen=True)
class TokenEvent:
    request_id: int
    token_id: int
    finish_reason: str | None


class LLMEngine:
    """Add and cancel requests between steps. Each step returns only new tokens."""

    def __init__(
        self,
        model,
        *,
        max_num_seqs=None,
        max_num_batched_tokens=None,
        max_blocks=None,
        enable_prefix_caching=True,
        enable_async_decode=True,
    ):
        if max_num_seqs is None:
            max_num_seqs = getattr(model, "max_num_seqs", 8)
        if max_num_batched_tokens is None:
            max_num_batched_tokens = getattr(model, "step_tokens", 2048)
        limits = [max_num_seqs, max_num_batched_tokens]
        if max_blocks is not None:
            limits.append(max_blocks)
        if any(type(n) is not int or n < 1 for n in limits):
            raise ValueError("Request, token and block limits must be positive integers")
        self.model = model
        if hasattr(model, "make_runtime"):
            self.runner, self.budget, self.blocks = model.make_runtime(
                max_num_seqs, max_num_batched_tokens, max_blocks, enable_prefix_caching
            )
        else:
            from kazebox.block_manager import BlockManager
            from kazebox.model_runner import ModelRunner

            if not model.page_pools:
                raise ValueError(
                    "LLMEngine requires a paged backend; use batch_generate for dense MLX"
                )
            self.runner = ModelRunner(model, enable_async_decode)
            self.budget = (
                profile_budget(model, max_num_seqs, max_num_batched_tokens)
                if max_blocks is None
                else KvBudget(max_blocks, block_bytes(model.shape))
            )
            self.blocks = BlockManager(model, self.budget.max_blocks, enable_prefix_caching)
        self.scheduler = Scheduler(self.blocks, max_num_seqs, max_num_batched_tokens)
        self._ids = count()

    def add_request(self, prompt_ids, params=DEFAULT_PARAMS) -> int:
        if not isinstance(params, SamplingParams):
            raise TypeError("Expected SamplingParams")
        request = Request(
            self.model,
            prompt_ids,
            params.max_tokens,
            next(self._ids),
            ignore_eos=params.ignore_eos,
            temperature=params.temperature,
        )
        self.scheduler.add(request)
        return request.prompt_idx

    def abort_request(self, request_id):
        self.runner.pending = None
        return self.scheduler.abort(request_id)

    def has_unfinished_requests(self):
        return bool(self.scheduler.running or self.scheduler.waiting)

    def step(self) -> list[TokenEvent]:
        events = []
        try:
            plan = self.scheduler.schedule()
            # An exact prefix hit can produce logits without a new forward.
            if not (plan.decode or plan.prefill) and self.has_unfinished_requests():
                raise RuntimeError("No progress: check the KV budget and other live sessions")
            for request, num_tokens, token in self.runner.run(plan):
                self.blocks.publish(request, num_tokens)
                if token is None:
                    continue
                request.decode_done(token)
                events.append(TokenEvent(request.prompt_idx, token, request.finish_reason))
                if request.is_done:
                    self.runner.pending = None
                    self.scheduler.finish(request)
        except BaseException:
            self.close()
            raise
        return events

    def close(self):
        self.runner.pending = None
        self.scheduler.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
