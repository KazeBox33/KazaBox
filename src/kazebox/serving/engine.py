"""Only the GPU step runs off the event loop. Admission and cancellation happen between steps."""

import asyncio
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import perf_counter


class Busy(Exception):
    pass


class Interrupted(Exception):
    pass


@dataclass
class Stream:
    name: str
    start: float
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=64))
    first: float | None = None
    count: int = 0

    async def __aiter__(self):
        while True:
            event = await self.events.get()
            if isinstance(event, Interrupted):
                raise event
            yield event
            if event.finish_reason:
                return


class AsyncEngine:
    def __init__(self, factory, max_requests=64):
        if max_requests < 1:
            raise ValueError("max_requests must be positive")
        self.factory = factory
        self.max_requests = max_requests
        self.active: dict[int, Stream] = {}
        self.admitting = 0
        self.metrics = Counter(
            requests=0,
            completed=0,
            cancelled=0,
            rejected=0,
            failed=0,
            prompt_tokens=0,
            output_tokens=0,
            ttft_seconds=0.0,
            ttft_samples=0,
            tpot_seconds=0.0,
            tpot_samples=0,
            steps=0,
            max_running=0,
        )
        self.ready = asyncio.Event()
        self.lock = asyncio.Lock()
        self.stopping = False

    async def __aenter__(self):
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kazebox")
        try:
            self.llm = await asyncio.get_running_loop().run_in_executor(self.worker, self.factory)
        except BaseException:
            self.worker.shutdown()
            raise
        self.engine = self.llm.engine
        self._snapshot()
        self.task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *_):
        try:
            await self.stop()
        finally:
            self.worker.shutdown()
            self.llm.close()

    async def stop(self):
        """Finish the in-flight step and wake HTTP handlers before aiohttp drains them."""
        self.stopping = True
        self.ready.set()
        await asyncio.shield(self.task)
        for key in list(self.active):
            self._interrupt(key, "Server stopped")

    def _snapshot(self):
        scheduler, blocks = self.engine.scheduler, self.engine.blocks
        self.metrics["running"] = len(scheduler.running)
        self.metrics["waiting"] = len(scheduler.waiting)
        self.metrics["max_running"] = max(self.metrics["max_running"], len(scheduler.running))
        self.metrics["preemptions"] = scheduler.preemptions
        self.metrics["prefix_hit_tokens"] = blocks.hits
        self.metrics["shared_prefix_steps"] = getattr(scheduler, "shared_prefix_steps", 0)
        self.metrics["kv_blocks_used"] = blocks.used
        self.metrics["kv_blocks_limit"] = blocks.max_blocks
        self.metrics["kv_capacity_bytes"] = self.engine.budget.kv_bytes
        self.metrics["kv_allocated_bytes"] = blocks.allocated_bytes
        self.metrics["kv_prefix_blocks"] = len(blocks.prefixes)
        tier = getattr(getattr(self.engine, "model", None), "tier", None)
        if hasattr(self.engine.runner, "shared_batches"):
            self.metrics["shared_prefill_batches"] = self.engine.runner.shared_batches
        if tier is not None:
            for key, value in tier.metrics().items():
                self.metrics[f"expert_{key}"] = value

    @asynccontextmanager
    async def request(self, name, prompt, params):
        start = perf_counter()
        if (
            self.stopping
            or self.task.done()
            or len(self.active) + self.admitting >= self.max_requests
        ):
            self.metrics["rejected"] += 1
            raise Busy("Request queue full or shutting down")
        self.admitting += 1
        try:
            async with self.lock:
                if self.stopping:
                    raise Busy("Server shutting down")
                key = self.engine.add_request(prompt, params)
                self.active[key] = stream = Stream(name, start)
                self.metrics["requests"] += 1
                self.metrics["prompt_tokens"] += len(prompt)
                self.metrics["waiting"] = len(self.engine.scheduler.waiting)
                self.ready.set()
        finally:
            self.admitting -= 1
        try:
            yield stream
        finally:
            if key in self.active:
                async with self.lock:
                    self._interrupt(key, "Client disconnected")

    def _interrupt(self, key, reason):
        stream = self.active.pop(key, None)
        if stream is None:
            return
        self.engine.abort_request(key)
        while not stream.events.empty():
            stream.events.get_nowait()
        stream.events.put_nowait(Interrupted(reason))
        self.metrics["cancelled"] += 1
        self._snapshot()

    async def cancel(self, name):
        async with self.lock:
            key = next((k for k, s in self.active.items() if s.name == name), None)
            if key is None:
                return False
            self._interrupt(key, "Request cancelled")
            return True

    def _deliver(self, event, now):
        stream = self.active[event.request_id]
        if stream.events.full():
            self._interrupt(event.request_id, "Client fell behind")
            return
        stream.events.put_nowait(event)
        stream.count += 1
        self.metrics["output_tokens"] += 1
        if stream.first is None:
            stream.first = now
            self.metrics["ttft_seconds"] += now - stream.start
            self.metrics["ttft_samples"] += 1
        if event.finish_reason:
            del self.active[event.request_id]
            self.metrics["completed"] += 1
            if stream.count > 1:
                self.metrics["tpot_seconds"] += (now - stream.first) / (stream.count - 1)
                self.metrics["tpot_samples"] += 1

    async def _run(self):
        loop = asyncio.get_running_loop()
        while not self.stopping:
            await self.ready.wait()
            # A single SSD-backed prefill can take seconds. Give peers from the
            # same burst one bounded window to join, never delay a running decode.
            scheduler = self.engine.scheduler
            if (
                getattr(self.engine.runner, "shared_prefill", False)
                and not scheduler.running
                and 0 < len(scheduler.waiting) < scheduler.max_num_seqs
            ):
                await asyncio.sleep(0.002)
            async with self.lock:
                if not self.active or self.stopping:
                    self.ready.clear()
                    continue
                try:
                    events = await loop.run_in_executor(self.worker, self.engine.step)
                except Exception:
                    # LLMEngine.step closes all sessions on failure. Notify every waiter.
                    logging.exception("Inference step failed")
                    for stream in self.active.values():
                        if stream.events.full():
                            stream.events.get_nowait()
                        stream.events.put_nowait(Interrupted("Inference step failed"))
                    self.metrics["failed"] += len(self.active)
                    self.active.clear()
                else:
                    self.metrics["steps"] += 1
                    now = perf_counter()
                    for event in events:
                        self._deliver(event, now)
                self._snapshot()
