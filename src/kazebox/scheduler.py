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

    def jobs(self):
        """Execution order: one token per decode, then prefill chunks (possibly zero on a hit)."""
        return [(r, 1) for r in self.decode] + self.prefill


def blocks(tokens):
    return (tokens + PAGE_SIZE - 1) // PAGE_SIZE


def shared_boundary(request, follower):
    """Stop once at a reusable boundary before admitting a cold sibling."""
    if len(request.tokens) != request.prompt_length or request.is_prefill_done:
        return 0
    a, b = request.tokens, follower.tokens
    n = min(request.prompt_length, follower.prompt_length)
    if n < PAGE_SIZE or n <= request.offset or a[:PAGE_SIZE] != b[:PAGE_SIZE]:
        return 0
    if n == len(a) and a == b[:n]:
        return n  # The last partial page and logits can be reused too.
    # The state includes all preceding tokens, so don't compare isolated pages.
    lo, hi = 1, n // PAGE_SIZE
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[: mid * PAGE_SIZE] == b[: mid * PAGE_SIZE]:
            lo = mid
        else:
            hi = mid - 1
    return lo * PAGE_SIZE if lo * PAGE_SIZE > request.offset else 0


class Scheduler:
    def __init__(self, block_manager, max_num_seqs, max_num_batched_tokens):
        self.blocks = block_manager
        self.max_num_seqs = max_num_seqs
        self.budget = max_num_batched_tokens
        self.fixed_prefill = getattr(block_manager, "fixed_prefill", None)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.preemptions = 0
        self.shared_prefix_steps = 0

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

    def _prefill_chunk(self, request, slot, remaining, budget):
        # Fixed shapes must not depend on the number of concurrent decodes.
        count = min(remaining, self.fixed_prefill or budget)
        if getattr(self.blocks, "replay", False):
            # After the original prompt, replay emitted tokens one at a time.
            count = min(count, max(1, request.prompt_length - request.offset))

        # Only pause a cold prefill if the next slot can reuse it. A candidate
        # being admitted is still waiting[0] until its reservation succeeds.
        boundary = 0
        if getattr(self.blocks, "coalesce_prefix", False) and slot + 1 < self.max_num_seqs:
            follower = 1 if slot == len(self.running) else 0
            if slot + 1 >= len(self.running) and follower < len(self.waiting):
                boundary = shared_boundary(request, self.waiting[follower])
                if boundary:
                    count = min(count, boundary - request.offset)
        return count, bool(boundary and request.offset + count == boundary)

    def schedule(self) -> StepPlan:
        plan = StepPlan()
        budget = self.budget
        reserved = 0  # Physical allocation happens during forward().
        slot = 0
        while budget and slot < self.max_num_seqs:
            admitting = slot == len(self.running)
            if admitting:
                if not self.waiting:
                    break
                request = self.waiting[0]
                self.blocks.reuse(request)
            else:
                request = self.running[slot]

            offset = request.offset
            remaining = len(request.tokens) - offset
            decode = remaining == 1 and request.is_prefill_done
            if decode:
                count, pause_for_prefix = 1, False
            else:
                count, pause_for_prefix = self._prefill_chunk(request, slot, remaining, budget)
                if count > budget:
                    if admitting:
                        request.reset_cache()
                    break

            extra = blocks(offset + count) - blocks(offset)
            if not self.blocks.reserve(reserved + extra):
                if admitting:
                    request.reset_cache()
                    break
                self.preempt()
                if slot == len(self.running):
                    break  # The current request was the victim.
                continue  # Retry this slot after freeing the tail.

            if admitting:
                self.blocks.hits += offset
                self.running.append(self.waiting.popleft())
            if decode:
                plan.decode.append(request)
            else:
                plan.prefill.append((request, count))
            reserved += extra
            budget -= count
            slot += 1
            if pause_for_prefix:
                self.shared_prefix_steps += 1
                break
            if count < remaining:
                break  # Only the last row may have an unfinished prompt.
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
