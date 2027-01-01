"""Authenticated public API. The inference process stays on a private loopback port."""

import asyncio
import hmac
import json
import time

import aiohttp
from aiohttp import web
from chat import ApiError, fit_context, validate
from config import MODEL, Config, SetupError, gpu_info
from weights import Selection


def error(status, message):
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if status == 429:
        headers["Retry-After"] = "3"
    return web.json_response(
        {"error": {"message": message, "code": status}}, status=status, headers=headers
    )


class Backend:
    def __init__(
        self,
        config: Config,
        selection: Selection,
        engine_key: str,
        verify_template: bool,
    ):
        self.config = config
        self.selection = selection
        self.engine_url = f"http://127.0.0.1:{config.engine_port}"
        self.engine_key = engine_key
        self.verify_template = verify_template
        self.session: aiohttp.ClientSession
        self.lock = asyncio.Lock()
        self.gpu_lock = asyncio.Lock()
        self.gpu = None
        self.gpu_updated = -10.0

    async def lifespan(self, app):
        timeout = aiohttp.ClientTimeout(total=290, sock_connect=5, sock_read=180)
        async with aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {self.engine_key}"},
            timeout=timeout,
            trust_env=False,
            cookie_jar=aiohttp.DummyCookieJar(),
        ) as session:
            self.session = session
            if self.verify_template:
                try:
                    count = await asyncio.wait_for(
                        self.count(
                            [{"role": "user", "content": "Uji"}],
                            {"enable_thinking": False},
                        ),
                        timeout=30,
                    )
                    if count < 1:
                        raise SetupError("Tokenizer menghasilkan nol token.")
                except (
                    ApiError,
                    aiohttp.ClientError,
                    asyncio.TimeoutError,
                    ValueError,
                ) as exc:
                    raise SetupError(
                        "Uji template atau tokenizer gagal. Periksa versi llama-server."
                    ) from exc
            yield

    @web.middleware
    async def protect(self, request, handler):
        if request.path != "/health":
            actual = request.headers.get("Authorization", "").encode()
            expected = f"Bearer {self.config.key}".encode()
            if not hmac.compare_digest(actual, expected):
                return error(401, "Kunci API tidak valid.")
        try:
            response = await handler(request)
            if not response.prepared:
                response.headers["Cache-Control"] = "no-store"
            return response
        except ApiError as exc:
            return error(exc.status, str(exc))
        except web.HTTPRequestEntityTooLarge:
            return error(413, "Body maksimal 512 KiB.")
        except asyncio.TimeoutError:
            return error(504, "Waktu inferensi habis.")
        except (aiohttp.ClientError, ConnectionError, ValueError, UnicodeError):
            return error(502, "Respons server inferensi tidak valid.")

    async def ready(self):
        try:
            async with self.session.get(
                self.engine_url + "/health",
                timeout=aiohttp.ClientTimeout(total=3),
                allow_redirects=False,
            ) as response:
                return response.status == 200
        except (asyncio.TimeoutError, aiohttp.ClientError):
            return False

    async def health(self, request):
        ready = await self.ready()
        return web.json_response(
            {"status": "ok" if ready else "unavailable"}, status=200 if ready else 503
        )

    async def models(self, request):
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": MODEL,
                        "object": "model",
                        "created": 0,
                        "owned_by": "chatrlabs",
                    }
                ],
            }
        )

    async def metrics(self):
        async with self.gpu_lock:
            if time.monotonic() - self.gpu_updated > 5:
                try:
                    self.gpu = await asyncio.to_thread(gpu_info, self.config.gpu_index)
                except SetupError:
                    self.gpu = None
                self.gpu_updated = time.monotonic()
            return self.gpu

    async def status(self, request):
        ready, gpu = await asyncio.gather(self.ready(), self.metrics())
        return web.json_response(
            {
                "ready": ready,
                "model": MODEL,
                "context": self.config.context,
                "quant": self.selection.quant,
                "revision": self.selection.revision,
                "filename": self.selection.first,
                "gpu": gpu.name if gpu else None,
                "total": gpu.total if gpu else None,
                "used": gpu.used if gpu else None,
                "utilization": gpu.utilization if gpu else None,
                "temperature": gpu.temperature if gpu else None,
                "busy": self.lock.locked(),
            }
        )

    async def engine_json(self, path, body):
        async with self.session.post(
            self.engine_url + path, json=body, allow_redirects=False
        ) as response:
            if response.status != 200:
                raise ApiError(
                    502,
                    "Gagal memproses template atau token. Periksa versi llama-server.",
                )
            result = await response.json(content_type=None)
            if not isinstance(result, dict):
                raise ApiError(502, "Respons inferensi tidak valid.")
            return result

    async def count(self, messages, kwargs):
        formatted = await self.engine_json(
            "/apply-template", {"messages": messages, "chat_template_kwargs": kwargs}
        )
        if not isinstance(formatted.get("prompt"), str):
            raise ApiError(502, "Template chat tidak tersedia.")
        tokenized = await self.engine_json(
            "/tokenize",
            {
                "content": formatted["prompt"],
                "add_special": True,
                "parse_special": True,
            },
        )
        if not isinstance(tokenized.get("tokens"), list):
            raise ApiError(502, "Tokenizer tidak tersedia.")
        return len(tokenized["tokens"])

    async def chat(self, request):
        if request.content_type != "application/json":
            raise ApiError(415, "Gunakan Content-Type application/json.")
        try:
            data = json.loads((await request.read()).decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise ApiError(400, "JSON tidak valid.") from exc
        payload = validate(data, self.config.context)
        if self.lock.locked():
            raise ApiError(429, "GPU sedang digunakan. Coba lagi.")
        async with self.lock:
            if not await self.ready():
                raise ApiError(503, "Model belum siap.")
            trimmed = await fit_context(payload, self.config.context, self.count)
            headers = {
                "X-Context-Trimmed": "1" if trimmed else "0",
                "Cache-Control": "no-store, no-transform",
            }
            async with self.session.post(
                self.engine_url + "/v1/chat/completions",
                json=payload,
                allow_redirects=False,
            ) as upstream:
                if upstream.status != 200:
                    if upstream.status in (400, 413, 422):
                        raise ApiError(422, "Model menolak ukuran atau format konteks.")
                    if upstream.status in (429, 503):
                        raise ApiError(
                            upstream.status, "Model sedang sibuk atau belum siap."
                        )
                    raise ApiError(502, "Inferensi gagal.")
                if payload["stream"]:
                    return await self.stream(request, upstream, headers)
                result = await upstream.json(content_type=None)
                if not isinstance(result, dict) or not result.get("choices"):
                    raise ApiError(502, "Respons model tidak lengkap.")
                return web.json_response(result, headers=headers)

    async def stream(self, request, upstream, headers):
        if upstream.content_type != "text/event-stream":
            raise ApiError(502, "Format streaming tidak valid.")
        headers.update(
            {
                "Content-Type": "text/event-stream; charset=utf-8",
                "X-Accel-Buffering": "no",
            }
        )
        response = web.StreamResponse(headers=headers)
        await response.prepare(request)
        completed = False
        try:
            async for line in upstream.content:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    completed = True
                    break
                event = json.loads(data)
                if not isinstance(event, dict) or "error" in event:
                    break
                await response.write(b"data: " + data + b"\n\n")
        except (aiohttp.ClientError, ValueError, asyncio.TimeoutError):
            completed = False
        if not completed:
            await response.write(
                b'data: {"error":{"message":"Inferensi terputus."}}\n\n'
            )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response


def create_app(
    config: Config, selection: Selection, engine_key: str, *, verify_template=False
):
    backend = Backend(config, selection, engine_key, verify_template)
    app = web.Application(client_max_size=512 * 1024, middlewares=[backend.protect])
    app.cleanup_ctx.append(backend.lifespan)
    app.add_routes(
        [
            web.get("/health", backend.health),
            web.get("/v1/models", backend.models),
            web.get("/v1/status", backend.status),
            web.post("/v1/chat/completions", backend.chat),
        ]
    )
    return app
