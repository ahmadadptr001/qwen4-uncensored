"""Authenticated public API. The inference process stays on a private loopback port."""

import asyncio
import hmac
import json
import secrets
import time
from contextlib import asynccontextmanager, suppress

import aiohttp
from aiohttp import web
from chat import ApiError, body_limit, fit_context, message_limit, validate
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
        self.instance = secrets.token_hex(16)
        self.context = config.context
        self.context_train = None
        self.context_source = "config"
        self.selection = selection
        self.engine_url = f"http://127.0.0.1:{config.engine_port}"
        self.engine_key = engine_key
        self.verify_template = verify_template
        self.session: aiohttp.ClientSession
        self.lock = asyncio.Lock()
        self.gpu_lock = asyncio.Lock()
        self.gpu = None
        self.gpu_updated = -10.0

    async def read_context(self):
        """Read only sizes from the private llama.cpp engine. Never proxy its metadata."""
        try:
            async with self.session.get(
                self.engine_url + "/v1/models",
                timeout=aiohttp.ClientTimeout(total=5),
                allow_redirects=False,
            ) as response:
                response.raise_for_status()
                info = (await response.json(content_type=None))["data"][0]
                meta = info.get("meta", {})
                train = meta.get("n_ctx_train")
                if type(train) is int and train > 0:
                    self.context_train = train
                sizes = [info.get("context_length"), meta.get("n_ctx")]
                slots = [n for n in sizes if type(n) is int and n > 0]
                if not slots:
                    raise ValueError("missing slot metadata")
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
        ):
            slots = []
            print("Ukuran slot tidak dilaporkan llama.cpp. Memakai CONTEXT_SIZE.")
        if slots:
            self.context_source = "llama.cpp"
        self.context = min(
            self.config.context, self.context_train or self.config.context, *slots
        )
        print(
            f"Konteks API {self.context} token · diminta {self.config.context} · GGUF {self.context_train or 'tidak dilaporkan'}"
        )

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
                await self.read_context()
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
            return error(
                413, f"Body maksimal {body_limit(self.config.context) // 1024} KiB."
            )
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
            {"status": "ok" if ready else "unavailable"},
            headers={"X-Qwen-Instance": self.instance},
            status=200 if ready else 503,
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
                        "context_length": self.context,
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
                "context": self.context,
                "context_requested": self.config.context,
                "kv_cache_type": self.config.cache_type,
                "context_source": self.context_source,
                "context_train": self.context_train,
                "max_output_tokens": self.context,
                "max_message_chars": message_limit(self.context),
                "max_body_bytes": body_limit(self.config.context),
                "quant": self.selection.quant,
                "revision": self.selection.revision,
                "filename": self.selection.first,
                "gpu": gpu.name if gpu else None,
                "total": gpu.total if gpu else None,
                "used": gpu.used if gpu else None,
                "utilization": gpu.utilization if gpu else None,
                "temperature": gpu.temperature if gpu else None,
                "busy": self.lock.locked(),
                "streaming": ["sse", "websocket"],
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

    @staticmethod
    def decode(raw: bytes | str):
        try:
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            return json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise ApiError(400, "JSON tidak valid.") from exc

    @asynccontextmanager
    async def completion(self, data):
        """Keep exactly one generation running across HTTP and WebSocket clients."""
        payload = validate(data, self.context)
        if self.lock.locked():
            raise ApiError(429, "GPU sedang digunakan. Coba lagi.")
        async with self.lock:
            if not await self.ready():
                raise ApiError(503, "Model belum siap.")
            trimmed = await fit_context(payload, self.context, self.count)
            # Keep long generations alive while chunks keep arriving.
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=3600)
            async with self.session.post(
                self.engine_url + "/v1/chat/completions",
                json=payload,
                allow_redirects=False,
                timeout=timeout,
            ) as upstream:
                if upstream.status != 200:
                    if upstream.status in (400, 413, 422):
                        raise ApiError(422, "Model menolak ukuran atau format konteks.")
                    if upstream.status in (429, 503):
                        raise ApiError(
                            upstream.status, "Model sedang sibuk atau belum siap."
                        )
                    raise ApiError(502, "Inferensi gagal.")
                if payload["stream"] and upstream.content_type != "text/event-stream":
                    raise ApiError(502, "Format streaming tidak valid.")
                yield upstream, trimmed, payload["max_tokens"]

    async def chat(self, request):
        if request.content_type != "application/json":
            raise ApiError(415, "Gunakan Content-Type application/json.")
        data = self.decode(await request.read())
        async with self.completion(data) as (upstream, trimmed, max_tokens):
            headers = {
                "X-Context-Trimmed": "1" if trimmed else "0",
                "X-Max-Tokens-Effective": str(max_tokens),
                "Cache-Control": "no-store, no-transform",
            }
            if data.get("stream"):
                return await self.stream(request, upstream, headers)
            result = await upstream.json(content_type=None)
            if not isinstance(result, dict) or not result.get("choices"):
                raise ApiError(502, "Respons model tidak lengkap.")
            return web.json_response(result, headers=headers)

    @staticmethod
    async def events(upstream):
        # llama.cpp emits one JSON document per SSE data line. Forward the
        # original fields, including reasoning_content, usage and finish_reason.
        try:
            async for line in upstream.content:
                if not line.startswith(b"data:"):
                    continue
                value = line[5:].strip().decode("utf-8")
                if value == "[DONE]":
                    return
                event = json.loads(value)
                if not isinstance(event, dict) or "error" in event:
                    break
                yield value
        except (aiohttp.ClientError, ValueError, RecursionError, asyncio.TimeoutError):
            pass
        raise ApiError(502, "Inferensi terputus.")

    async def stream(self, request, upstream, headers):
        headers.update(
            {
                "Content-Type": "text/event-stream; charset=utf-8",
                "X-Accel-Buffering": "no",
            }
        )
        response = web.StreamResponse(headers=headers)
        await response.prepare(request)
        try:
            async for value in self.events(upstream):
                await response.write(f"data: {value}\n\n".encode())
        except ApiError:
            await response.write(
                b'data: {"error":{"message":"Inferensi terputus."}}\n\n'
            )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    async def send_socket(self, ws, data):
        if not isinstance(data, dict) or data.get("stream", True) is not True:
            raise ApiError(400, "WebSocket membutuhkan satu permintaan streaming.")
        data["stream"] = True
        async with self.completion(data) as (upstream, trimmed, max_tokens):
            await ws.send_json(
                {"type": "start", "trimmed": trimmed, "max_tokens": max_tokens}
            )
            async for value in self.events(upstream):
                await ws.send_str(value)
            await ws.send_str("[DONE]")

    async def socket_chat(self, request):
        # The normal Bearer middleware runs before the HTTP upgrade. Accept
        # exactly one text request, never credentials in the URL.
        ws = web.WebSocketResponse(
            heartbeat=20,
            compress=False,
            max_msg_size=body_limit(self.config.context) + 1,
        )
        if not ws.can_prepare(request).ok:
            raise ApiError(400, "Gunakan WebSocket untuk endpoint ini.")
        await ws.prepare(request)
        tasks = []
        failure = None
        try:
            first = await asyncio.wait_for(ws.receive(), timeout=12)
            if first.type != aiohttp.WSMsgType.TEXT:
                raise ApiError(400, "Kirim satu pesan JSON teks.")
            data = self.decode(first.data)
            writer = asyncio.create_task(self.send_socket(ws, data))
            # A client can stop during prompt processing, before the first
            # token. Waiting for disconnect too releases the GPU immediately.
            reader = asyncio.create_task(ws.receive())
            tasks = [writer, reader]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if writer in done:
                await writer
            elif reader.result().type in (
                aiohttp.WSMsgType.TEXT,
                aiohttp.WSMsgType.BINARY,
            ):
                raise ApiError(400, "Buka koneksi baru untuk pesan berikutnya.")
        except ApiError as exc:
            failure = (exc.status, str(exc))
        except asyncio.TimeoutError:
            failure = (504, "Waktu tunggu habis.")
        except (aiohttp.ClientError, ConnectionError, ValueError):
            failure = (502, "Inferensi terputus.")
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if not ws.closed:
                with suppress(ConnectionError):
                    if failure:
                        code, message = failure
                        await ws.send_json(
                            {"error": {"code": code, "message": message}}
                        )
                    await ws.close()
        return ws


def create_app(
    config: Config, selection: Selection, engine_key: str, *, verify_template=False
):
    backend = Backend(config, selection, engine_key, verify_template)
    app = web.Application(
        client_max_size=body_limit(config.context) + 1, middlewares=[backend.protect]
    )
    app.cleanup_ctx.append(backend.lifespan)
    app.add_routes(
        [
            web.get("/health", backend.health),
            web.get("/v1/models", backend.models),
            web.get("/v1/status", backend.status),
            web.post("/v1/chat/completions", backend.chat),
            web.get("/v1/chat/stream", backend.socket_chat),
        ]
    )
    return app
