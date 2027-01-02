"""Local-only test double for llama-server. This file is never imported on launch."""

import asyncio
import json
import sys
from types import SimpleNamespace

from accounts import Accounts, Identity
from aiohttp import web
from aiohttp.test_utils import TestServer
from api import create_app
from chat import ApiError
from config import GPU, MODEL, Config
from weights import PROJECTOR, Part, Selection

TEST_KEY = "local-test-" + "t" * 36
ENGINE_KEY = "isolated-fake-engine"
GROUP = Selection("e" * 40, "Q4_K_M", (Part("mock-Q4_K_M.gguf", 12, "0" * 64),))
DEVICE = GPU("NVIDIA A10", 23028, 3028, 20000, 14, 51, "GPU-mock")


class FakeAccounts(Accounts):
    """Private test double. Production has no unmetered master key."""

    async def authenticate(self, request):
        if request.headers.get("Authorization") == "Bearer " + TEST_KEY:
            return Identity("aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa", "1" * 64, "key")
        if request.headers.get("X-Qwen-Guest") == "1":
            return await super().authenticate(request)
        raise ApiError(401, "Kunci API tidak valid.")

    async def rpc(self, name, **data):
        if name == "reserve":
            return {"output": data["output"]}
        if name == "finish":
            return {"settled": True}
        if name == "account":
            return {
                "role": "guest",
                "user_id": None,
                "email": None,
                "environment": "sandbox",
                "free": 6000,
                "paid": 0,
            }
        raise ApiError(503, "Simulasi tidak tersedia.")


class InvalidSession(FakeAccounts):
    async def authenticate(self, request):
        raise ApiError(401, "Sesi kedaluwarsa.")


class FakeEngine:
    def __init__(self):
        self.ready = True
        self.metadata = {"meta": {"n_ctx": 2048, "n_ctx_train": 1_048_576}}
        self.history = []
        self.counts = []
        self.respond = None
        self.auth = []
        self.processing = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.failure = False

    async def serve(self, request):
        self.auth.append(request.headers.get("Authorization"))
        if request.path == "/health":
            return web.json_response(
                {"status": "ok"}, status=200 if self.ready else 503
            )
        if request.path == "/v1/models":
            return web.json_response({"data": [self.metadata]})
        payload = await request.json()
        if request.path in ("/apply-template", "/v1/chat/completions/input_tokens"):
            self.counts.append(payload)
            prompt = " ".join(
                str(m.get("content") or "")
                if not isinstance(m.get("content"), list)
                else "image " + " ".join(p.get("text", "") for p in m["content"])
                for m in payload["messages"]
            )
            if payload.get("tools"):
                prompt += json.dumps(payload["tools"])
            if request.path == "/apply-template":
                return web.json_response({"prompt": prompt})
            return web.json_response({"input_tokens": len(prompt)})
        if request.path == "/tokenize":
            return web.json_response({"tokens": [1] * len(payload["content"])})
        if request.path != "/v1/chat/completions":
            raise web.HTTPNotFound()
        self.history.append(payload)
        if self.respond:
            return await self.respond(request, payload)
        text = payload["messages"][-1]["content"]
        if text == "busy":
            self.processing.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        if text == "upstream-error":
            return web.json_response({"error": "private path and secret"}, status=500)
        if text == "wrong-type":
            return web.Response(text="Invalid")
        answer = "Balasan uji 🌱"
        tokens = 5
        if text == "many-tokens":
            tokens = min(4500, payload["max_tokens"])
            answer = "x " * tokens
        if text == "parameter":
            answer = f"temperature={payload['temperature']} | top_p={payload['top_p']} | max_tokens={payload['max_tokens']} | thinking={payload['chat_template_kwargs']['enable_thinking']} | {payload['messages'][0]['content']}"
        if text == "markup":
            answer = '<img src="https://never.invalid/abc" onerror="window.bad=true"><script>window.bad=true</script> **Aman** [klik](javascript:alert(1))'
        if text == "long":
            answer = "Daftar\n\n" + "\n".join(
                f"{n}. Contoh teks untuk menguji fitur gulir." for n in range(1, 71)
            )
        completion = {
            "object": "chat.completion",
            "model": MODEL,
            "choices": [
                {
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "completion_tokens": tokens,
                "prompt_tokens": 3,
                "total_tokens": tokens + 3,
            },
        }
        thinking = payload["chat_template_kwargs"].get("enable_thinking", False)
        if thinking:
            completion["choices"][0]["message"]["reasoning_content"] = (
                "Catatan uji <b>aman</b>."
            )
        if not payload["stream"]:
            return web.json_response(completion)
        stream = web.StreamResponse(
            headers={"Content-Type": "text/event-stream; charset=utf-8"}
        )
        await stream.prepare(request)
        await stream.write(b": keepalive\n\n")
        if thinking:
            for piece in ["Catatan ", "uji <b>aman</b>."]:
                event = {"choices": [{"delta": {"reasoning_content": piece}}]}
                await stream.write(("data: " + json.dumps(event) + "\n\n").encode())
        if text == "slow":
            await asyncio.sleep(0.45)
        for chunk in [answer[:5], answer[5:]]:
            if text == "slow":
                await asyncio.sleep(0.35)
            event = {"choices": [{"delta": {"content": chunk}}]}
            data = (
                "data: " + json.dumps(event, ensure_ascii=False) + "\r\n\r\n"
            ).encode("utf-8")
            await stream.write(data[:-5])
            await stream.write(data[-5:])
        if text == "broken":
            await stream.write(b"data: broken\n\n")
        else:
            usage = {"choices": [], "usage": completion["usage"]}
            await stream.write(
                ("data: " + json.dumps(usage) + "\n\ndata: [DONE]\n\n").encode()
            )
        await stream.write_eof()
        return stream


async def start_stack(
    port=0, context=2048, *, access_type=FakeAccounts, vision=True, **settings
):
    fake = FakeEngine()
    fake.metadata["meta"]["n_ctx"] = context
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", fake.serve)
    engine = TestServer(app, handler_cancellation=True)
    await engine.start_server()
    config = Config(
        ip_secret="private-test-salt-" + "s" * 32,
        engine_port=engine.port,
        context=context,
        **settings,
    )
    access = access_type(config)
    api = TestServer(
        create_app(
            config,
            Selection(
                GROUP.revision,
                GROUP.quant,
                GROUP.parts,
                Part(PROJECTOR, 12, "b" * 64) if vision else None,
            ),
            ENGINE_KEY,
            access=access,
        ),
        port=port,
        handler_cancellation=True,
    )
    await api.start_server()
    return SimpleNamespace(
        fake=fake, engine=engine, api=api, config=config, access=access
    )


async def local():
    from tests.test_accounts import StubAccounts

    stack = await start_stack(18952)
    modes = [await start_stack(port) for port in (18955, 18956, 18957)]
    accounts = [
        await start_stack(port, access_type=StubAccounts)
        for port in (18958, 18959, 18960)
    ]
    large = await start_stack(18953, context=1_048_576)
    expired = await start_stack(18954, access_type=InvalidSession)
    try:
        print(f"Mock API at {stack.api.make_url('/')}", flush=True)
        await asyncio.to_thread(sys.stdin.buffer.read, 1)
    finally:
        for server in (*modes, *accounts, expired, large, stack):
            await server.api.close()
            await server.engine.close()


if __name__ == "__main__":
    asyncio.run(local())
