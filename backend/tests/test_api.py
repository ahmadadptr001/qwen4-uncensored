import asyncio
import unittest
from unittest.mock import Mock, patch

import aiohttp
from aiohttp.test_utils import TestServer
from api import create_app
from chat import ApiError, fit_context, validate
from config import MODEL, SetupError
from engine import warmup
from fake_engine import DEVICE, ENGINE_KEY, GROUP, TEST_KEY, start_stack

MESSAGES = [{"role": "user", "content": "Halo"}]
CHAT = "/v1/chat/completions"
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
            return 2000

        with self.assertRaises(ApiError) as caught:
            await fit_context(payload, 2048, count)
        self.assertEqual(caught.exception.status, 422)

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
            {"max_tokens": 1025},
            {"temperature": float("nan")},
            {"temperature": 5},
            {"top_p": -1},
            {"model": "not-this-one"},
            {"tools": []},
            {"chat_template": "xx"},
        ]:
            bad.append({"messages": MESSAGES, **arg})
        for data in bad:
            with self.subTest(case=repr(data)), self.assertRaises(ApiError):
                validate(data, 2048)


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        gpu = patch("api.gpu_info", return_value=DEVICE)
        self.metrics = gpu.start()
        self.addCleanup(gpu.stop)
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
                self.assertEqual(data["gpu"], "NVIDIA A10")
                self.assertEqual(data["context"], 2048)
                self.assertNotIn(TEST_KEY, await resp.text())
        self.metrics.assert_called_once()
        async with self.client.get("/v1/models", headers=AUTH) as resp:
            self.assertEqual((await resp.json())["data"][0]["id"], MODEL)

    async def test_metrics_missing_does_not_break_chat(self):
        self.metrics.side_effect = SetupError("test")
        async with self.client.get("/v1/status", headers=AUTH) as resp:
            status = await resp.json()
            self.assertTrue(status["ready"])
            self.assertIsNone(status["gpu"])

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

    async def test_interrupted_stream(self):
        async with await self.send("broken", stream=True) as resp:
            self.assertIn('data: {"error"', await resp.text())

    async def test_invalid_body_and_size(self):
        for body, status in [(b"{", 400), (b"x" * 600000, 413)]:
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
            self.assertEqual(resp.status, 422)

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
        app = create_app(self.stack.config, GROUP, ENGINE_KEY, verify_template=True)
        async with TestServer(app):
            self.assertEqual(self.fake.auth, ["Bearer " + ENGINE_KEY] * 2)
            self.assertEqual(self.fake.history, [])
