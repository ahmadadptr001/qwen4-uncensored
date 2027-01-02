import asyncio
import io
import json
import unittest
from unittest.mock import Mock

import aiohttp
from aiohttp.test_utils import TestServer
from api import create_app
from chat import ApiError, fit_context, validate
from config import MODEL, SetupError
from engine import warmup
from fake_engine import ENGINE_KEY, GROUP, TEST_KEY, start_stack

MESSAGES = [{"role": "user", "content": "Halo"}]
CHAT = "/v1/chat/completions"
SOCKET = "/v1/chat/stream"
AUTH = {"Authorization": "Bearer " + TEST_KEY}


class ContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_trims_oldest_complete_turns_only(self):
        system = {"role": "system", "content": "S" * 10}
        messages = [system]
        for n in range(4):
            messages.extend(
                [
                    {"role": "user", "content": str(n) * 10},
                    {"role": "assistant", "content": "a" * 10},
                ]
            )
        messages.extend(MESSAGES)
        payload = validate({"messages": messages, "max_tokens": 10}, 2048)

        async def count(items, kwargs):
            return sum(len(m["content"]) for m in items)

        self.assertTrue(await fit_context(payload, 80, count))
        self.assertEqual(payload["messages"], [system] + messages[5:])
        self.assertFalse(await fit_context(payload, 120, count))

    async def test_last_turn_protected(self):
        payload = validate({"messages": MESSAGES}, 2048)

        async def count(*args):
            return 2032

        with self.assertRaises(ApiError) as caught:
            await fit_context(payload, 2048, count)
        self.assertEqual(caught.exception.status, 422)

    async def test_native_ceiling_with_large_prompt_uses_counted_tokens(self):
        # No model or megabyte-scale tokenizer response required for this check.
        context = 1_048_576
        payload = validate(
            {
                "messages": [{"role": "user", "content": "a" * 100_000}],
                "max_tokens": context,
            },
            context,
        )

        async def count(*_):
            return 900_000

        self.assertFalse(await fit_context(payload, context, count))
        self.assertEqual(payload["max_tokens"], 148_560)

    def test_rejects_invalid_roles_and_options(self):
        bad = [
            None,
            True,
            {},
            [],
            {"messages": []},
            {"messages": [1]},
            {"messages": [{"role": "assistant", "content": "invalid"}]},
            {"messages": [{"role": "user", "content": ""}]},
            {"messages": [{"role": "user", "content": "\ud800"}]},
            {"messages": MESSAGES * 2},
            {"messages": MESSAGES + [{"role": "assistant", "content": "answer"}]},
        ]
        for arg in [
            {"stream": "true"},
            {"thinking": 1},
            {"max_tokens": 0},
            {"max_tokens": True},
            {"max_tokens": 2049},
            {"temperature": float("nan")},
            {"temperature": 5},
            {"top_p": -1},
            {"model": "not-this-one"},
            {"tools": [1]},
            {"chat_template": "xx"},
        ]:
            bad.append({"messages": MESSAGES, **arg})
        for data in bad:
            with self.subTest(case=repr(data)), self.assertRaises(ApiError):
                validate(data, 2048)


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = await start_stack()
        self.addAsyncCleanup(self.stack.engine.close)
        self.addAsyncCleanup(self.stack.api.close)
        self.client = aiohttp.ClientSession(
            base_url=str(self.stack.api.make_url("/")),
            timeout=aiohttp.ClientTimeout(total=5),
        )
        self.addAsyncCleanup(self.client.close)
        self.fake = self.stack.fake

    async def send(self, text="Halo", **opts):
        return await self.client.post(
            CHAT,
            json={"messages": [{"role": "user", "content": text}], **opts},
            headers=AUTH,
        )

    async def test_only_health_is_public(self):
        for path in ["/v1/models", "/v1/status", CHAT]:
            for auth in [{}, {"Authorization": "Bearer " + "x" * 32}]:
                async with self.client.request(
                    "POST" if path == CHAT else "GET", path, headers=auth
                ) as result:
                    self.assertEqual(result.status, 401)
                    self.assertEqual(result.headers["WWW-Authenticate"], "Bearer")
                    self.assertNotIn(TEST_KEY, await result.text())
        self.assertFalse(self.fake.auth)
        async with self.client.get("/health") as result:
            self.assertEqual(result.status, 200)
            self.assertEqual(await result.json(), {"status": "ok"})
        self.assertEqual(self.fake.auth, ["Bearer " + ENGINE_KEY])

    async def test_status_and_models(self):
        for _ in range(2):
            async with self.client.get("/v1/status", headers=AUTH) as resp:
                self.assertEqual(resp.headers["Cache-Control"], "no-store")
                data = await resp.json()
                self.assertTrue(data["ready"])
                self.assertSetEqual(
                    set(data),
                    {
                        "ready",
                        "model",
                        "context",
                        "max_output_tokens",
                        "max_message_chars",
                        "max_body_bytes",
                        "vision",
                        "busy",
                        "streaming",
                        "tools",
                        "accounts",
                    },
                )
                self.assertEqual(data["context"], 2048)
                self.assertEqual(data["max_output_tokens"], 2048)
                self.assertEqual(data["max_message_chars"], 24000)
                self.assertEqual(data["max_body_bytes"], 8 * 1024 * 1024)
                self.assertNotIn(TEST_KEY, await resp.text())
        async with self.client.get("/v1/models", headers=AUTH) as resp:
            self.assertEqual((await resp.json())["data"][0]["id"], MODEL)

    async def test_guest_sees_no_deployment_metadata(self):
        async with self.client.get("/v1/status", headers={"X-Qwen-Guest": "1"}) as resp:
            status = await resp.json()
            self.assertTrue(status["ready"])
            for field in (
                "gpu",
                "used",
                "kv_cache_type",
                "filename",
                "revision",
                "quant",
                "context_train",
                "temperature",
            ):
                self.assertNotIn(field, status)

    async def test_absent_inference(self):
        self.fake.ready = False
        async with self.client.get("/health") as resp:
            self.assertEqual(resp.status, 503)
        async with await self.send() as resp:
            self.assertEqual(resp.status, 503)

    async def test_json_and_engine_credentials(self):
        async with await self.send(
            thinking=True, temperature=0.0, top_p=1, max_tokens=64
        ) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(
                (await resp.json())["choices"][0]["message"]["content"],
                "Balasan uji 🌱",
            )
        self.assertEqual(set(self.fake.auth), {"Bearer " + ENGINE_KEY})
        self.assertEqual(
            self.fake.history[-1]["chat_template_kwargs"], {"enable_thinking": True}
        )
        self.assertEqual(self.fake.history[-1]["temperature"], 0.0)

    async def test_stream(self):
        async with await self.send(stream=True) as resp:
            self.assertEqual(resp.content_type, "text/event-stream")
            stream = await resp.text()
            self.assertIn("🌱", stream)
            self.assertIn("completion_tokens", stream)
            self.assertTrue(stream.endswith("data: [DONE]\n\n"))
            self.assertNotIn("error", stream)

    async def test_thinking_matches_in_json_sse_and_websocket(self):
        async with await self.send(thinking=True) as response:
            message = (await response.json())["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "Catatan uji <b>aman</b>.")
        async with await self.send(stream=True, thinking=True) as response:
            events = [
                json.loads(line[6:])
                for line in (await response.text()).splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
        async with self.client.ws_connect(SOCKET, headers=AUTH) as ws:
            await ws.send_json({"messages": MESSAGES, "thinking": True})
            self.assertEqual(
                await ws.receive_json(),
                {"type": "start", "trimmed": False, "max_tokens": 1024},
            )
            frames = [msg.data async for msg in ws]
        self.assertEqual(frames[-1], "[DONE]")
        self.assertEqual([json.loads(frame) for frame in frames[:-1]], events)
        deltas = [item["choices"][0]["delta"] for item in events if item["choices"]]
        self.assertEqual(
            "".join(d.get("reasoning_content", "") for d in deltas),
            message["reasoning_content"],
        )
        self.assertEqual(
            "".join(d.get("content", "") for d in deltas), message["content"]
        )
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 5)
        self.assertTrue(self.fake.history[-1]["stream_options"]["include_usage"])
        self.assertEqual(set(self.fake.auth), {"Bearer " + ENGINE_KEY})

    async def test_socket_auth_and_input_checks_precede_generation(self):
        for headers in [{}, {"Authorization": "Bearer bad"}]:
            with self.assertRaises(aiohttp.WSServerHandshakeError) as caught:
                await self.client.ws_connect(SOCKET, headers=headers)
            self.assertEqual(caught.exception.status, 401)
        async with self.client.get(SOCKET, headers=AUTH) as res:
            self.assertEqual(res.status, 400)
        for data in [
            "bad",
            "[]",
            '{"messages":[]}',
            '{"stream":false}',
            '{"messages":[{"role":"user","content":"ok"}],"thinking":3}',
        ]:
            async with self.client.ws_connect(SOCKET, headers=AUTH) as ws:
                await ws.send_str(data)
                self.assertEqual((await ws.receive_json())["error"]["code"], 400)
        self.assertFalse(self.fake.history)

    async def test_socket_cancel_before_first_token_and_same_gpu_lock(self):
        async with self.client.ws_connect(SOCKET, headers=AUTH) as ws:
            await ws.send_json({"messages": [{"role": "user", "content": "busy"}]})
            await asyncio.wait_for(self.fake.processing.wait(), timeout=2)
            async with await self.send() as resp:
                self.assertEqual(resp.status, 429)
            async with self.client.ws_connect(SOCKET, headers=AUTH) as other:
                await other.send_json({"messages": MESSAGES})
                self.assertEqual((await other.receive_json())["error"]["code"], 429)
        try:
            await asyncio.wait_for(self.fake.cancelled.wait(), timeout=2)
            async with await self.send() as resp:
                self.assertEqual(resp.status, 200)
        finally:
            self.fake.release.set()

    async def test_socket_trimming_and_no_extra_thoughts_when_disabled(self):
        history = [
            {"role": "user", "content": "a" * 1400},
            {"role": "assistant", "content": "b"},
        ]
        async with self.client.ws_connect(SOCKET, headers=AUTH) as ws:
            await ws.send_json({"messages": history + MESSAGES, "stream": True})
            self.assertTrue((await ws.receive_json())["trimmed"])
            events = [msg.data async for msg in ws]
            self.assertNotIn("reasoning_content", "".join(events))
            self.assertEqual(events[-1], "[DONE]")
        self.assertEqual(self.fake.history[-1]["messages"], MESSAGES)

    async def test_socket_upstream_error_never_looks_complete(self):
        for text in ["broken", "upstream-error", "wrong-type"]:
            async with self.client.ws_connect(SOCKET, headers=AUTH) as ws:
                await ws.send_json({"messages": [{"role": "user", "content": text}]})
                frames = [msg.data async for msg in ws]
                self.assertNotIn("[DONE]", frames)
                self.assertNotIn("secret", "".join(frames))
                self.assertEqual(json.loads(frames[-1])["error"]["code"], 502)

    async def test_interrupted_stream(self):
        async with await self.send("broken", stream=True) as resp:
            self.assertIn('data: {"error"', await resp.text())

    async def test_invalid_body_and_size(self):
        for body, status in [(b"{", 400), (io.BytesIO(b"x" * 8_400_000), 413)]:
            async with self.client.post(
                CHAT, data=body, headers={**AUTH, "Content-Type": "application/json"}
            ) as resp:
                self.assertEqual(resp.status, status)
        async with self.client.post(CHAT, data="not json", headers=AUTH) as resp:
            self.assertEqual(resp.status, 415)
        async with await self.send("x" * 24001) as resp:
            self.assertEqual(resp.status, 413)
        self.assertEqual(self.fake.history, [])

    async def test_long_context(self):
        before = [
            {"role": "user", "content": "z" * 1400},
            {"role": "assistant", "content": "ok"},
        ]
        async with await self.send(messages=before + MESSAGES) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers["X-Context-Trimmed"], "1")
            self.assertEqual(self.fake.history[-1]["messages"], MESSAGES)
        async with await self.send("y" * 1500) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers["X-Max-Tokens-Effective"], "532")
            self.assertEqual(self.fake.history[-1]["max_tokens"], 532)
        async with await self.send("y" * 2032) as resp:
            self.assertEqual(resp.status, 422)

    async def test_output_above_4096_across_transports(self):
        stack = await start_stack(context=8192)
        self.addAsyncCleanup(stack.engine.close)
        self.addAsyncCleanup(stack.api.close)
        body = {
            "messages": [{"role": "user", "content": "many-tokens"}],
            "max_tokens": 6144,
        }
        async with aiohttp.ClientSession(
            base_url=str(stack.api.make_url("/")), headers=AUTH
        ) as client:
            async with client.post(CHAT, json=body) as reply:
                result = await reply.json()
                self.assertEqual(reply.headers["X-Max-Tokens-Effective"], "6144")
                self.assertEqual(result["usage"]["completion_tokens"], 4500)
                self.assertEqual(
                    result["choices"][0]["message"]["content"], "x " * 4500
                )
            async with client.post(CHAT, json={**body, "stream": True}) as reply:
                self.assertEqual(reply.headers["X-Max-Tokens-Effective"], "6144")
                chunks = [
                    line[6:]
                    for line in (await reply.text()).splitlines()
                    if line.startswith("data: ")
                ]
            async with client.ws_connect(SOCKET) as ws:
                await ws.send_json(body)
                self.assertEqual((await ws.receive_json())["max_tokens"], 6144)
                self.assertEqual([msg.data async for msg in ws], chunks)
            self.assertEqual(chunks[-1], "[DONE]")
            self.assertEqual(json.loads(chunks[-2])["usage"]["completion_tokens"], 4500)
            self.assertEqual(
                "".join(
                    json.loads(chunk)["choices"][0]["delta"]["content"]
                    for chunk in chunks[:-2]
                ),
                "x " * 4500,
            )
            self.assertEqual([p["max_tokens"] for p in stack.fake.history], [6144] * 3)
            async with client.post(CHAT, json={**body, "max_tokens": 8193}) as reply:
                self.assertEqual(reply.status, 400)

    async def test_large_ceiling_keeps_history_and_reports_remaining_space(self):
        messages = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "answer"},
        ] + MESSAGES
        available = 2048 - 16 - len("old answer Halo")
        async with self.client.ws_connect(SOCKET, headers=AUTH) as ws:
            await ws.send_json({"messages": messages, "max_tokens": 2048})
            start = await ws.receive_json()
            self.assertFalse(start["trimmed"])
            self.assertEqual(start["max_tokens"], available)
            self.assertEqual(self.fake.history[-1]["messages"], messages)
            self.assertEqual(self.fake.history[-1]["max_tokens"], available)

    async def test_million_character_prompt_passes_http_and_socket(self):
        # One character = one token only in the fake tokenizer.
        stack = await start_stack(context=1_048_576)
        self.addAsyncCleanup(stack.engine.close)
        self.addAsyncCleanup(stack.api.close)
        body = {
            "messages": [{"role": "user", "content": "x" * 1_000_000}],
            "max_tokens": 131_072,
        }
        async with aiohttp.ClientSession(
            base_url=str(stack.api.make_url("/")), headers=AUTH
        ) as client:
            async with client.get("/v1/status") as response:
                status = await response.json()
                self.assertEqual(status["context"], 1_048_576)
                self.assertEqual(status["max_body_bytes"], 8 * 1024 * 1024)
                self.assertNotIn("kv_cache_type", status)
            async with client.post(CHAT, json=body) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["X-Max-Tokens-Effective"], "48560")
                self.assertEqual(stack.fake.history[-1]["messages"], body["messages"])
            async with client.ws_connect(SOCKET) as ws:
                await ws.send_json(body)
                self.assertEqual((await ws.receive_json())["max_tokens"], 48_560)
                self.assertEqual([msg.data async for msg in ws][-1], "[DONE]")
        self.assertEqual(
            [entry["max_tokens"] for entry in stack.fake.history], [48_560, 48_560]
        )

    async def test_runtime_size_and_gguf_metadata(self):
        for info, active, _trained, _source in [
            (
                {"meta": {"n_ctx": 1024, "n_ctx_train": 1048576}},
                1024,
                1048576,
                "llama.cpp",
            ),
            ({"context_length": 1536}, 1536, None, "llama.cpp"),
            ({"meta": {"n_ctx": 8192, "n_ctx_train": 32768}}, 2048, 32768, "llama.cpp"),
            ({"meta": {"n_ctx": 8192, "n_ctx_train": 1792}}, 1792, 1792, "llama.cpp"),
            ({"meta": {"n_ctx": True, "n_ctx_train": "bad"}}, 2048, None, "config"),
            (None, 2048, None, "config"),
        ]:
            self.fake.metadata = info
            app = create_app(
                self.stack.config,
                GROUP,
                ENGINE_KEY,
                verify_template=True,
                access=self.stack.access,
            )
            async with (
                TestServer(app) as server,
                aiohttp.ClientSession(
                    base_url=str(server.make_url("/")), headers=AUTH
                ) as client,
            ):
                async with client.get("/v1/status") as resp:
                    status = await resp.json()
                    self.assertEqual(status["context"], active)
                    self.assertNotIn("context_train", status)
                    self.assertNotIn("context_source", status)
                    self.assertNotIn("context_requested", status)
                    self.assertEqual(status["max_output_tokens"], active)
                async with client.post(
                    CHAT, json={"messages": MESSAGES, "max_tokens": active + 1}
                ) as resp:
                    self.assertEqual(resp.status, 400)

    async def test_errors_do_not_leak_details(self):
        for text in ["upstream-error", "wrong-type"]:
            async with await self.send(text, stream=True) as resp:
                self.assertEqual(resp.status, 502)
                self.assertNotIn("secret", await resp.text())

    async def test_only_one_generation_at_once(self):
        task = asyncio.create_task(self.send("busy"))
        await asyncio.wait_for(self.fake.processing.wait(), timeout=2)
        try:
            async with await self.send() as resp:
                self.assertEqual(resp.status, 429)
            async with self.client.get("/v1/status", headers=AUTH) as resp:
                self.assertTrue((await resp.json())["busy"])
        finally:
            self.fake.release.set()
            async with await task as resp:
                self.assertEqual(resp.status, 200)

    async def test_disconnect_releases_slot(self):
        task = asyncio.create_task(self.send("busy"))
        await asyncio.wait_for(self.fake.processing.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        try:
            await asyncio.wait_for(self.fake.cancelled.wait(), timeout=2)
            async with await self.send() as resp:
                self.assertEqual(resp.status, 200)
        finally:
            self.fake.release.set()

    async def test_warmup_requires_actual_completion(self):
        proc = Mock()
        proc.poll.return_value = None
        await warmup(self.stack.config, ENGINE_KEY, proc)
        self.assertEqual(self.fake.history[-1]["max_tokens"], 2)
        proc.poll.return_value = 1
        with self.assertRaises(SetupError):
            await warmup(self.stack.config, ENGINE_KEY, proc)

    async def test_template_and_tokenizer_checked_on_startup(self):
        app = create_app(
            self.stack.config,
            GROUP,
            ENGINE_KEY,
            verify_template=True,
            access=self.stack.access,
        )
        async with TestServer(app):
            self.assertEqual(self.fake.auth, ["Bearer " + ENGINE_KEY] * 2)
            self.assertEqual(self.fake.history, [])
