"""Authenticated public API. The inference process stays on a private loopback port."""

import asyncio
import json
import secrets
from contextlib import asynccontextmanager, suppress

import aiohttp
from accounts import AUTH_ROUTES, IDENTITY, WEBHOOK, Accounts
from aiohttp import web
from chat import ApiError, body_limit, fit_context, message_limit, validate
from config import MODEL, Config, SetupError
from integrations import mcp, opencode_config
from meter import Meter
from payments import Payments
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


def client_choice(choice):
    """Expose standard message and tool fields, including partial stream deltas."""
    visible = {k: choice[k] for k in ("index", "finish_reason") if k in choice}
    for field in ("message", "delta"):
        message = choice.get(field)
        if not isinstance(message, dict):
            continue
        item = {
            k: message[k]
            for k in ("role", "content", "reasoning_content", "refusal")
            if k in message
        }
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            item["tool_calls"] = []
            for call in calls:
                if not isinstance(call, dict):
                    raise ApiError(502, "Format panggilan tool tidak valid.")
                visible_call = {
                    k: call[k] for k in ("id", "type", "index") if k in call
                }
                fn = call.get("function")
                if isinstance(fn, dict):
                    visible_call["function"] = {
                        k: fn[k] for k in ("name", "arguments") if k in fn
                    }
                item["tool_calls"].append(visible_call)
        visible[field] = item
    return visible


def client_completion(data):
    """Limit the response envelope to fields used by Chat Completions clients."""
    result = {k: data[k] for k in ("id", "object", "created") if k in data}
    if "choices" in data:
        result["choices"] = [client_choice(c) for c in data["choices"]]
    if "model" in data:
        result["model"] = MODEL
    usage = data.get("usage")
    if isinstance(usage, dict):
        result["usage"] = {
            k: usage[k]
            for k in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "input_tokens",
                "output_tokens",
            )
            if type(usage.get(k)) is int
        }
    return result


class Backend:
    def __init__(
        self,
        config: Config,
        selection: Selection,
        engine_key: str,
        verify_template: bool,
        access=None,
    ):
        self.config = config
        self.access = access if access is not None else Accounts(config)
        self.pending = set()
        self.waiting = 0
        self.instance = secrets.token_hex(16)
        self.context = config.context
        self.context_train = None
        self.vision = bool(selection.projector)
        self.body_max = 8 * 1024 * 1024 if self.vision else body_limit(config.context)
        self.engine_url = f"http://127.0.0.1:{config.engine_port}"
        self.engine_key = engine_key
        self.verify_template = verify_template
        self.session: aiohttp.ClientSession
        self.lock = asyncio.Lock()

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
        self.context = min(
            self.config.context, self.context_train or self.config.context, *slots
        )
        print(
            f"Konteks API {self.context} token · diminta {self.config.context} · GGUF {self.context_train or 'tidak dilaporkan'}"
        )

    async def lifespan(self, app):
        timeout = aiohttp.ClientTimeout(total=290, sock_connect=5, sock_read=180)
        async with (
            aiohttp.ClientSession(
                headers={"Authorization": f"Bearer {self.engine_key}"},
                timeout=timeout,
                trust_env=False,
                cookie_jar=aiohttp.DummyCookieJar(),
            ) as session,
            aiohttp.ClientSession(
                trust_env=False, cookie_jar=aiohttp.DummyCookieJar()
            ) as external,
        ):
            self.access.session = external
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
            try:
                yield
            finally:
                if self.pending:
                    await asyncio.gather(*self.pending, return_exceptions=True)

    @web.middleware
    async def protect(self, request, handler):
        try:
            if request.path not in ("/health", WEBHOOK, *AUTH_ROUTES):
                request[IDENTITY] = await self.access.authenticate(request)
            response = await handler(request)
            if not response.prepared:
                response.headers["Cache-Control"] = "no-store"
            return response
        except ApiError as exc:
            reply = error(exc.status, str(exc))
            if exc.status == 429 and request.path in AUTH_ROUTES:
                reply.headers["Retry-After"] = "60"
            return reply
        except web.HTTPRequestEntityTooLarge:
            return error(413, f"Body maksimal {self.body_max // 1024} KiB.")
        except web.HTTPException as exc:
            return error(exc.status, "Rute atau metode tidak tersedia.")
        except asyncio.TimeoutError:
            return error(504, "Waktu inferensi habis.")
        except (aiohttp.ClientError, ConnectionError, ValueError, UnicodeError):
            return error(502, "Respons layanan tidak valid.")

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
        info = {
            "id": MODEL,
            "object": "model",
            "created": 0,
            "owned_by": "venix",
            "context_length": self.context,
            "capabilities": {
                "tools": True,
                "streaming": True,
                "input": ["text", "image"] if self.vision else ["text"],
                "output": ["text"],
            },
        }
        if "model" in request.match_info:
            if request.match_info["model"] != MODEL:
                raise ApiError(404, "Model tidak tersedia.")
            return web.json_response(info)
        return web.json_response({"object": "list", "data": [info]})

    async def client_config(self, request):
        mode = request.query.get("mode", "provider")
        if mode not in ("provider", "all", "mcp"):
            raise ApiError(400, "Gunakan mode provider, mcp atau all.")
        # Share portable examples with no deployment address or user credentials.
        base = "{env:VENIX_BASE_URL}"
        config = opencode_config(
            base, self.context, mcp=mode == "mcp", vision=self.vision
        )
        if mode == "all":
            config.update(opencode_config(base, self.context, mcp=True))
        return web.json_response(config)

    async def mcp(self, request):
        return await mcp(self, request)

    async def status(self, request):
        # This endpoint is accessible before sign-in. Only publish capabilities
        # and limits clients need, never deployment or hardware information.
        return web.json_response(
            {
                "ready": await self.ready(),
                "model": MODEL,
                "context": self.context,
                "max_output_tokens": self.context,
                "max_message_chars": message_limit(self.context),
                "max_body_bytes": self.body_max,
                "vision": self.vision,
                "busy": self.lock.locked(),
                "streaming": ["sse", "websocket"],
                "tools": True,
                "accounts": True,
            }
        )

    async def engine_json(self, path, body):
        async with self.session.post(
            self.engine_url + path, json=body, allow_redirects=False
        ) as response:
            if response.status != 200:
                raise ApiError(
                    502,
                    "Gagal menghitung token masukan.",
                )
            result = await response.json(content_type=None)
            if not isinstance(result, dict):
                raise ApiError(502, "Respons inferensi tidak valid.")
            return result

    async def count(self, messages, kwargs, options=None):
        data = {"messages": messages, "chat_template_kwargs": kwargs, **(options or {})}
        # Use the same chat template and tool definitions during accounting as
        # during generation. The native route avoids transporting a huge token list.
        async with self.session.post(
            self.engine_url + "/v1/chat/completions/input_tokens",
            json=data,
            allow_redirects=False,
        ) as response:
            if response.status == 200:
                info = await response.json(content_type=None)
                if (
                    isinstance(info, dict)
                    and type(info.get("input_tokens")) is int
                    and info["input_tokens"] > 0
                ):
                    return info["input_tokens"]
                raise ApiError(502, "Penghitungan token tidak valid.")
            if response.status not in (404, 405):
                raise ApiError(
                    422 if response.status in (400, 413, 422) else 502,
                    "Template atau ukuran masukan tidak diterima model.",
                )
        if any(isinstance(m.get("content"), list) for m in messages):
            raise ApiError(503, "Penghitungan token gambar belum tersedia.")
        formatted = await self.engine_json("/apply-template", data)
        if not isinstance(formatted.get("prompt"), str):
            raise ApiError(502, "Template chat tidak tersedia.")
        return await self.tokenize(formatted["prompt"], special=True)

    async def tokenize(self, text, *, special=False):
        tokenized = await self.engine_json(
            "/tokenize",
            {"content": text, "add_special": special, "parse_special": special},
        )
        if not isinstance(tokenized.get("tokens"), list):
            raise ApiError(502, "Tokenizer tidak tersedia.")
        return len(tokenized["tokens"])

    async def count_tokens(self, request):
        data = await self.body(request)
        payload = validate(data, self.context, vision=self.vision)
        self.access.throttle(request[IDENTITY].ip, "count", 60)
        options = {
            k: payload[k]
            for k in ("tools", "tool_choice", "parallel_tool_calls")
            if k in payload
        }
        used = await self.count(
            payload["messages"], payload["chat_template_kwargs"], options
        )
        return web.json_response(
            {"object": "response.input_tokens", "input_tokens": used}
        )

    @staticmethod
    def decode(raw: bytes | str):
        try:
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            obj = json.loads(text)
            json.dumps(obj, allow_nan=False, ensure_ascii=False).encode("utf-8")
            return obj
        except (ValueError, RecursionError) as exc:
            raise ApiError(400, "JSON tidak valid.") from exc

    async def body(self, request):
        if request.content_type != "application/json":
            raise ApiError(415, "Gunakan Content-Type application/json.")
        return self.decode(await request.read())

    def protect_task(self, coro):
        task = asyncio.create_task(coro)
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)
        return task

    @asynccontextmanager
    async def slot(self, wait):
        # OpenCode can request a title and a chat turn simultaneously.
        # Wait briefly for the single slot. Ordinary web requests keep the
        # original fail-fast 429 behavior.
        if (self.lock.locked() and not wait) or self.waiting >= 4:
            raise ApiError(429, "Layanan sedang sibuk. Coba lagi.")
        self.waiting += 1
        try:
            if wait and self.lock.locked():
                try:
                    await asyncio.wait_for(self.lock.acquire(), timeout=50)
                except asyncio.TimeoutError as exc:
                    raise ApiError(429, "Antrean penuh. Coba lagi.") from exc
            else:
                await self.lock.acquire()
        finally:
            self.waiting -= 1
        try:
            yield
        finally:
            self.lock.release()

    @asynccontextmanager
    async def completion(self, data, person, *, source=None):
        payload = validate(data, self.context, vision=self.vision)
        wait = bool(payload.get("tools") or data.get("stream_options"))
        async with self.slot(wait):
            if not await self.ready():
                raise ApiError(503, "Model belum siap.")
            trimmed, prompt = await fit_context(
                payload, self.context, self.count, with_usage=True
            )
            meter = Meter(
                self.access,
                person,
                prompt,
                source or ("api" if person.kind == "key" else "web"),
            )
            reservation = self.protect_task(meter.reserve(payload["max_tokens"]))
            try:
                payload["max_tokens"] = await asyncio.shield(reservation)
                timeout = aiohttp.ClientTimeout(
                    total=None, sock_connect=5, sock_read=3600
                )
                async with self.session.post(
                    self.engine_url + "/v1/chat/completions",
                    json=payload,
                    allow_redirects=False,
                    timeout=timeout,
                ) as upstream:
                    if upstream.status != 200:
                        if upstream.status in (400, 413, 422):
                            raise ApiError(
                                422, "Model menolak ukuran atau format konteks."
                            )
                        if upstream.status in (429, 503):
                            raise ApiError(
                                upstream.status, "Model sedang sibuk atau belum siap."
                            )
                        raise ApiError(502, "Inferensi gagal.")
                    if (
                        payload["stream"]
                        and upstream.content_type != "text/event-stream"
                    ):
                        raise ApiError(502, "Format streaming tidak valid.")
                    yield upstream, trimmed, payload["max_tokens"], meter
            finally:
                # If a transport disconnects during the reservation, let that
                # transaction finish before releasing the hold.
                if not reservation.done():
                    with suppress(ApiError):
                        await asyncio.shield(reservation)
                if meter.reserved and not meter.settled and meter.settlement is None:
                    await self.settle(meter)

    async def settle(self, meter):
        if meter.settlement is None:
            meter.settlement = self.protect_task(meter.finish(self.tokenize))
        await asyncio.shield(meter.settlement)

    async def result(self, upstream, meter):
        result = await upstream.json(content_type=None)
        if (
            not isinstance(result, dict)
            or not result.get("choices")
            or "error" in result
        ):
            raise ApiError(502, "Respons model tidak lengkap.")
        meter.record(result)
        return client_completion(result)

    async def chat(self, request):
        data = await self.body(request)
        async with self.completion(data, request[IDENTITY]) as (
            upstream,
            trimmed,
            max_tokens,
            meter,
        ):
            headers = {
                "X-Context-Trimmed": "1" if trimmed else "0",
                "X-Max-Tokens-Effective": str(max_tokens),
                "Cache-Control": "no-store, no-transform",
            }
            if data.get("stream"):
                include = data.get("stream_options", {}).get("include_usage", True)
                return await self.stream(request, upstream, headers, meter, include)
            return web.json_response(
                await self.result(upstream, meter), headers=headers
            )

    @staticmethod
    async def events(upstream, meter, include=True):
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
                meter.record(event)
                if not include and "usage" in event:
                    event.pop("usage")
                    if not event.get("choices"):
                        continue
                if "choices" in event or "usage" in event:
                    yield json.dumps(client_completion(event), ensure_ascii=False)
        except (aiohttp.ClientError, ValueError, RecursionError, asyncio.TimeoutError):
            pass
        raise ApiError(502, "Inferensi terputus.")

    async def stream(self, request, upstream, headers, meter, include):
        headers.update(
            {
                "Content-Type": "text/event-stream; charset=utf-8",
                "X-Accel-Buffering": "no",
            }
        )
        response = web.StreamResponse(headers=headers)
        await response.prepare(request)
        try:
            async for value in self.events(upstream, meter, include):
                await response.write(f"data: {value}\n\n".encode())
            await self.settle(meter)
        except ApiError:
            if meter.settlement is None:
                with suppress(ApiError):
                    await self.settle(meter)
            await response.write(
                b'data: {"error":{"message":"Inferensi terputus."}}\n\n'
            )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    async def send_socket(self, ws, data, person):
        if not isinstance(data, dict) or data.get("stream", True) is not True:
            raise ApiError(400, "WebSocket membutuhkan satu permintaan streaming.")
        data["stream"] = True
        async with self.completion(data, person) as (
            upstream,
            trimmed,
            max_tokens,
            meter,
        ):
            await ws.send_json(
                {"type": "start", "trimmed": trimmed, "max_tokens": max_tokens}
            )
            async for value in self.events(upstream, meter):
                await ws.send_str(value)
            await self.settle(meter)
            await ws.send_str("[DONE]")

    async def socket_chat(self, request):
        # The normal Bearer middleware runs before the HTTP upgrade. Accept
        # exactly one text request, never credentials in the URL.
        ws = web.WebSocketResponse(
            heartbeat=20,
            compress=False,
            max_msg_size=self.body_max + 1,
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
            writer = asyncio.create_task(self.send_socket(ws, data, request[IDENTITY]))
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


async def public_headers(request, response):
    # Includes streaming responses and WebSocket upgrades.
    response.headers.pop("Server", None)
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers["X-Content-Type-Options"] = "nosniff"


def create_app(
    config: Config,
    selection: Selection,
    engine_key: str,
    *,
    verify_template=False,
    access=None,
):
    backend = Backend(config, selection, engine_key, verify_template, access)
    app = web.Application(
        client_max_size=backend.body_max + 1, middlewares=[backend.protect]
    )
    app.on_response_prepare.append(public_headers)
    app.cleanup_ctx.append(backend.lifespan)
    app.add_routes(
        [
            web.get("/health", backend.health),
            *backend.access.routes(),
            *Payments(backend.access).routes(),
            web.get("/v1/opencode.json", backend.client_config),
            web.route("*", "/mcp", backend.mcp),
            web.get("/v1/models", backend.models),
            web.get("/v1/models/{model}", backend.models),
            web.post("/v1/chat/completions/input_tokens", backend.count_tokens),
            web.get("/v1/status", backend.status),
            web.post("/v1/chat/completions", backend.chat),
            web.get("/v1/chat/stream", backend.socket_chat),
        ]
    )
    return app
