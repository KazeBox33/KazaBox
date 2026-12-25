"""Decode first; use the remaining token budget for chunked prefill."""

from collections import deque
from dataclasses import dataclass, field

from kazebox.batch import Request

PAGE_SIZE = 128


@dataclass
class StepPlan:
    decode: list[Request] = field(default_factory=list)
    prefill: list[tuple[Request, int]] = field(default_factory=list)

    @property
    def num_tokens(self):
        return len(self.decode) + sum(count for _, count in self.prefill)


def blocks(tokens):
    return (tokens + PAGE_SIZE - 1) // PAGE_SIZE


class Scheduler:
    def __init__(self, block_manager, max_num_seqs, max_num_batched_tokens):
        self.blocks = block_manager
        self.max_num_seqs = max_num_seqs
        self.budget = max_num_batched_tokens
        self.fixed_prefill = getattr(block_manager, "fixed_prefill", None)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.preemptions = 0

    def add(self, request):
        # One request must fit alone, even after losing all prefix hits.
        if blocks(request.prompt_length + request.max_tokens - 1) > self.blocks.max_blocks:
            request.kv_cache.close()
            raise ValueError("A single request exceeds max_blocks")
        self.waiting.append(request)

    def preempt(self):
        victim = self.running.pop()
        victim.reset_cache()
        self.waiting.appendleft(victim)
        self.preemptions += 1

    def schedule(self) -> StepPlan:
        plan = StepPlan()
        budget = self.budget
        reserved = 0  # Blocks are physically allocated later, during forward().
        i = 0
        # Only the tail can be part-way through a prompt. Earlier rows are decoding.
        while budget and i < self.max_num_seqs:
            new = i == len(self.running)
            if new:
                if not self.waiting:
                    break
                request = self.waiting[0]
                self.blocks.reuse(request)
            else:
                request = self.running[i]

            remaining = len(request.tokens) - request.offset
            # Shape-sensitive projections must see the same prompt chunks even
            # when other rows decode. Defer a chunk that doesn't fit this step.
            count = min(remaining, self.fixed_prefill or budget)
            if getattr(self.blocks, "replay", False):
                # A preempted request must replay the exact prompt tail, then
                # already-emitted tokens one at a time with decode reductions.
                count = min(count, max(1, request.prompt_length - request.offset))
            if count > budget:
                if new:
                    request.reset_cache()
                break
            extra = blocks(request.offset + count) - blocks(request.offset)
            if not self.blocks.reserve(reserved + extra):
                if new:
                    request.reset_cache()
                    break
                self.preempt()
                if i == len(self.running):
                    break
                continue

            if new:
                self.blocks.hits += request.offset
                self.running.append(self.waiting.popleft())
            if remaining == 1 and request.is_prefill_done:
                plan.decode.append(request)
            else:
                plan.prefill.append((request, count))
            reserved += extra
            budget -= count
            i += 1
            if count < remaining:
                break
        return plan

    def finish(self, request):
        self.running.remove(request)
        request.kv_cache.close()

    def abort(self, request_id):
        for queue in (self.running, self.waiting):
            for request in queue:
                if request.prompt_idx == request_id:
                    queue.remove(request)
                    request.kv_cache.close()
                    return True
        return False

    def close(self):
        for request in [*self.running, *self.waiting]:
            request.kv_cache.close()
        self.running.clear()
        self.waiting.clear()
        self.blocks.clear()
