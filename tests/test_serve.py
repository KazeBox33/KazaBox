import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tokenizers import Tokenizer, decoders, models

from kazebox import LLMEngine
from kazebox.models.qwen3 import Qwen3
from kazebox.serving.app import create_app
from kazebox.serving.engine import AsyncEngine, Busy, Interrupted
from kazebox.serving.protocol import Completion

RAW = "/v1/completions"
CHAT = "/v1/chat/completions"
PARAMS = dict(model="Qwen3-4B", max_tokens=6, ignore_eos=True)


def tokenizer():
    tok = Tokenizer(models.WordLevel({f"x{i}": i for i in range(256)}, unk_token="x0"))
    tok.decoder = decoders.Fuse()
    return tok


@asynccontextmanager
async def client(path, *, max_requests=8, hook=None):
    engines = []

    def load():
        model = Qwen3.load(path, projections="decode")
        engine = LLMEngine(model, max_blocks=8, max_num_batched_tokens=8)
        engines.append(engine)
        if hook:
            hook(engine)
        return SimpleNamespace(engine=engine, tokenizer=tokenizer(), close=engine.close)

    app = create_app(load, max_requests=max_requests)
    async with TestClient(TestServer(app, handler_cancellation=True)) as conn:
        yield conn
    assert len(engines) == 1
    assert not engines[0].has_unfinished_requests() and engines[0].blocks.used == 0


async def stats(conn):
    body = await (await conn.get("/metrics")).text()
    return {key.removeprefix("kazebox_"): float(n) for key, n in map(str.split, body.splitlines())}


async def chunks(response):
    assert response.status == 200
    assert response.content_type == "text/event-stream"
    lines = (await response.text()).strip().split("\n\n")
    assert lines[-1] == "data: [DONE]"
    return [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]


@pytest.mark.parametrize("url", [RAW, CHAT])
def test_streaming_matches_nonstream_and_sdk_format(mini_dir, url):
    async def run():
        data = (
            dict(PARAMS, prompt=[0])
            if url == RAW
            else dict(PARAMS, messages=[dict(role="user", content="Hello")])
        )
        async with client(mini_dir) as conn:
            assert (await conn.get("/health")).status == 200
            models = await (await conn.get("/v1/models")).json()
            assert models["data"][0]["id"] == data["model"]
            normal = await conn.post(url, json=data)
            assert normal.status == 200
            result = await normal.json()
            assert result["usage"] == dict(prompt_tokens=1, completion_tokens=6, total_tokens=7)
            data.update(stream=True, stream_options=dict(include_usage=True))
            response = await conn.post(url, json=data)
            events = await chunks(response)
            assert all(e["id"] == response.headers["X-Request-Id"] for e in events)
            assert all(e["usage"] is None for e in events[:-1])
            assert events[-1]["choices"] == [] and events[-1]["usage"] == result["usage"]
            choices = [e["choices"][0] for e in events[:-1]]
            assert choices[-1]["finish_reason"] == "length"
            choice = result["choices"][0]
            if url == CHAT:
                assert choices[0]["delta"]["role"] == "assistant"
                text = "".join(c["delta"].get("content", "") for c in choices)
                assert text == choice["message"]["content"]
            else:
                assert "".join(c["text"] for c in choices) == choice["text"]
            metrics = await stats(conn)
            assert metrics["completed"] == 2 and metrics["output_tokens"] == 12
            assert metrics["ttft_seconds"] > 0
            assert metrics["ttft_samples"] == metrics["tpot_samples"] == 2
            assert 0 < metrics["kv_allocated_bytes"] <= metrics["kv_capacity_bytes"]

    asyncio.run(run())


def test_parallel_http_isolation(mini_dir):
    async def run():
        async with client(mini_dir) as conn:

            async def ask(i):
                res = await conn.post(RAW, json=dict(PARAMS, prompt=[i] * (i + 1)))
                assert res.status == 200
                return (await res.json())["choices"][0]["text"]

            expected = [await ask(i) for i in range(4)]
            assert await asyncio.gather(*(ask(i) for i in range(4))) == expected
            metrics = await stats(conn)
            assert metrics["max_running"] >= 2
            assert metrics["completed"] == 8
            assert metrics["kv_blocks_used"] == 0

    asyncio.run(run())


def test_cancel_disconnect_and_overload(mini_dir):
    async def run():
        async with client(mini_dir, max_requests=1) as conn:
            data = dict(PARAMS, prompt=[9] * 96, max_tokens=140, stream=True)
            first = await conn.post(RAW, json=data)
            assert first.status == 200
            assert (await conn.post(RAW, json=data)).status == 429
            url = "/v1/requests/" + first.headers["X-Request-Id"] + "/cancel"
            assert (await conn.post(url)).status == 200
            assert "cancelled" in (await chunks(first))[-1]["error"]["message"]
            assert (await conn.post(url)).status == 404
            second = await conn.post(RAW, json=data)
            assert second.status == 200
            second.close()
            async with asyncio.timeout(3):
                while (await stats(conn))["cancelled"] != 2:
                    await asyncio.sleep(0.005)
            metrics = await stats(conn)
            assert metrics["kv_blocks_used"] == metrics["waiting"] == metrics["running"] == 0
            assert metrics["rejected"] == 1
            assert (await conn.post(RAW, json=dict(PARAMS, prompt=[1]))).status == 200

    asyncio.run(run())


def test_model_error_releases_and_next_call_survives(mini_dir):
    def hook(engine):
        run = engine.runner.run

        def fail(plan):
            engine.runner.run = run
            raise RuntimeError("injected failure")

        engine.runner.run = fail

    async def run():
        async with client(mini_dir, hook=hook) as conn:
            data = dict(PARAMS, prompt=[1])
            assert (await conn.post(RAW, json=data)).status == 503
            assert (await conn.post(RAW, json=data)).status == 200
            assert (await stats(conn))["failed"] == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "extra",
    [
        dict(prompt=[]),
        dict(prompt=[False]),
        dict(model="unknown"),
        dict(n=2),
        dict(stream=1),
        dict(stream_options={"include_usage": True}),
        dict(max_tokens=0),
        dict(temperature=-1),
        dict(max_completion_tokens=1),
        dict(stop="end"),
        dict(tools=[]),
    ],
)
def test_invalid_options_are_not_silently_ignored(extra):
    body = dict(PARAMS, prompt="hello") | extra
    with pytest.raises(ValueError):
        Completion.parse(body, tokenizer(), PARAMS["model"], False)


def test_http_errors_do_not_enter_queue(mini_dir):
    async def run():
        async with client(mini_dir) as conn:
            for data in (dict(PARAMS, prompt=[999]), dict(PARAMS, prompt=[2] * 256), None):
                assert (await conn.post(RAW, json=data)).status == 400
            assert (await stats(conn))["requests"] == 0

    asyncio.run(run())


def test_slow_reader_does_not_block_another_session(mini_dir):
    from kazebox import SamplingParams

    def load():
        engine = LLMEngine(Qwen3.load(mini_dir), max_blocks=4)
        return SimpleNamespace(engine=engine, close=engine.close)

    async def run():
        async with AsyncEngine(load) as service:
            params = SamplingParams(70, ignore_eos=True)
            async with service.request("slow", [4], params) as slow:
                async with service.request("fast", [5], params) as fast:
                    assert len([t async for t in fast]) == 70
                with pytest.raises(Interrupted, match="fell behind"):
                    await anext(aiter(slow))
            assert service.metrics["cancelled"] == service.metrics["completed"] == 1
            assert service.engine.blocks.used == 0

    asyncio.run(run())


def test_stop_releases_active_and_waiting_before_shutdown(mini_dir):
    from kazebox import SamplingParams

    def load():
        engine = LLMEngine(Qwen3.load(mini_dir), max_blocks=4, max_num_seqs=1)
        return SimpleNamespace(engine=engine, close=engine.close)

    async def run():
        async with AsyncEngine(load) as service:
            params = SamplingParams(60, ignore_eos=True)
            async with (
                service.request("running", [1], params) as a,
                service.request("waiting", [2], params) as b,
            ):
                await anext(aiter(a))
                await service.stop()
                for stream in (a, b):
                    with pytest.raises(Interrupted, match="stopped"):
                        await anext(aiter(stream))
                with pytest.raises(Busy):
                    async with service.request("late", [3], params):
                        pytest.fail("Submitted after shutdown")
                assert not service.engine.has_unfinished_requests()
                assert service.engine.blocks.used == 0

    asyncio.run(run())
