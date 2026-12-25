"""Loopback HTTP endpoints backed by one continuous batch."""

import json
from time import time

from aiohttp import web
from tokenizers.decoders import DecodeStream

from kazebox.serving.engine import AsyncEngine, Busy, Interrupted
from kazebox.serving.protocol import Completion


def error(message, status=400):
    kind = "invalid_request_error" if status < 500 else "server_error"
    return web.json_response({"error": {"message": str(message), "type": kind}}, status=status)


async def send(response, data):
    payload = json.dumps(data, ensure_ascii=False)
    await response.write(f"data: {payload}\n\n".encode())


async def respond(request, spec, stream, tokenizer):
    headers = {"X-Request-Id": spec.name}
    ids = []
    if spec.stream:
        emitted = 0
        headers.update({"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        response = web.StreamResponse(headers=headers)
        await response.prepare(request)
        decoder = DecodeStream(skip_special_tokens=True)
        if spec.chat:
            await send(response, spec.response(role=True))

    try:
        async for event in stream:
            ids.append(event.token_id)
            if spec.stream and event.finish_reason != "eos":
                text = decoder.step(tokenizer, event.token_id)
                if text:
                    emitted += len(text)
                    await send(response, spec.response(text))
            if event.finish_reason:
                stop = event.finish_reason == "eos"
                reason = "stop" if stop else "length"
                if not spec.stream:
                    text = tokenizer.decode(ids[:-1] if stop else ids)
                    data = spec.response(text, finish=reason, count=len(ids))
                    return web.json_response(data, headers=headers)
                # A length stop can cut through the last UTF-8 character. Flush the
                # same replacement text returned by non-streaming batch decoding.
                tail = tokenizer.decode(ids[:-1] if stop else ids)[emitted:]
                if tail:
                    await send(response, spec.response(tail))
                await send(response, spec.response(finish=reason))
                if spec.include_usage:
                    await send(response, spec.response(count=len(ids)))
    except Interrupted as exc:
        if not spec.stream:
            return error(exc, 503)
        await send(response, {"error": {"message": str(exc), "type": "server_error"}})
    await response.write(b"data: [DONE]\n\n")
    await response.write_eof()
    return response


def create_app(factory, *, model="Qwen3-4B", max_requests=64):
    service = AsyncEngine(factory, max_requests)
    app = web.Application(client_max_size=1024 * 1024)
    created = int(time())

    async def lifespan(app):
        async with service:
            yield

    async def stop(app):
        await service.stop()

    async def health(request):
        if service.stopping or service.task.done():
            return error("Engine unavailable", 503)
        return web.json_response({"status": "ok", "model": model})

    async def models(request):
        entry = dict(id=model, object="model", created=created, owned_by="kazebox")
        return web.json_response(dict(object="list", data=[entry]))

    async def metrics(request):
        text = "".join(f"kazebox_{k} {v}\n" for k, v in sorted(service.metrics.items()))
        return web.Response(text=text, content_type="text/plain")

    async def cancel(request):
        name = request.match_info["name"]
        if not await service.cancel(name):
            return error("No active request with that ID", 404)
        return web.json_response({"id": name, "cancelled": True})

    async def complete(request):
        tokenizer = service.llm.tokenizer
        try:
            data = await request.json()
            spec = Completion.parse(data, tokenizer, model, request.path == "/v1/chat/completions")
            async with service.request(spec.name, spec.prompt, spec.params) as stream:
                return await respond(request, spec, stream, tokenizer)
        except Busy as exc:
            return error(exc, 429)
        except (ValueError, OverflowError, RecursionError) as exc:
            return error(exc)

    app.cleanup_ctx.append(lifespan)
    app.on_shutdown.append(stop)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", complete)
    app.router.add_post("/v1/completions", complete)
    app.router.add_post("/v1/requests/{name}/cancel", cancel)
    return app
