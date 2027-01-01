"""Local-only test double for llama-server. This file is never imported on launch."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from api import create_app
from config import GPU, MODEL, Config
from weights import Part, Selection

TEST_KEY = "local-test-" + "t" * 36
ENGINE_KEY = "isolated-fake-engine"
GROUP = Selection("e" * 40, "Q4_K_M", (Part("mock-Q4_K_M.gguf", 12, "0" * 64),))
DEVICE = GPU("NVIDIA A10", 23028, 3028, 20000, 14, 51, "GPU-mock")


class FakeEngine:
    def __init__(self):
        self.ready = True
        self.history = []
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
        payload = await request.json()
        if request.path == "/apply-template":
            return web.json_response(
                {"prompt": " ".join(m["content"] for m in payload["messages"])}
            )
        if request.path == "/tokenize":
            return web.json_response({"tokens": [1] * len(payload["content"])})
        if request.path != "/v1/chat/completions":
            raise web.HTTPNotFound()
        self.history.append(payload)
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
            "usage": {"completion_tokens": 5, "prompt_tokens": 3, "total_tokens": 8},
        }
        if not payload["stream"]:
            return web.json_response(completion)
        stream = web.StreamResponse(
            headers={"Content-Type": "text/event-stream; charset=utf-8"}
        )
        await stream.prepare(request)
        await stream.write(b": keepalive\n\n")
        for chunk in [answer[:5], answer[5:]]:
            event = {"choices": [{"delta": {"content": chunk}}]}
            data = (
                "data: " + json.dumps(event, ensure_ascii=False) + "\r\n\r\n"
            ).encode("utf-8")
            await stream.write(data[:-5])
            await stream.write(data[-5:])
        if text == "broken":
            await stream.write(b"data: broken\n\n")
        else:
            await stream.write(
                b'data: {"choices":[],"usage":{"completion_tokens":5}}\n\ndata: [DONE]\n\n'
            )
        await stream.write_eof()
        return stream


async def start_stack(port=0):
    fake = FakeEngine()
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", fake.serve)
    engine = TestServer(app, handler_cancellation=True)
    await engine.start_server()
    config = Config(key=TEST_KEY, engine_port=engine.port, context=2048)
    api = TestServer(
        create_app(config, GROUP, ENGINE_KEY), port=port, handler_cancellation=True
    )
    await api.start_server()
    return SimpleNamespace(fake=fake, engine=engine, api=api, config=config)


async def local():
    with patch("api.gpu_info", return_value=DEVICE):
        stack = await start_stack(18952)
        try:
            print(f"Mock API at {stack.api.make_url('/')}", flush=True)
            await asyncio.to_thread(sys.stdin.buffer.read, 1)
        finally:
            await stack.api.close()
            await stack.engine.close()


if __name__ == "__main__":
    asyncio.run(local())
