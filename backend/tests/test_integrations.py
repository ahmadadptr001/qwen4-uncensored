"""Contracts used by the web UI, OpenCode and remote MCP clients."""

import json
import unittest

import aiohttp
from aiohttp import web
from chat import ApiError, validate
from config import MODEL
from integrations import MODERN

from tests.fake_engine import start_stack
from tests.test_accounts import BODY, CHAT, GUEST, SESSION, StubAccounts

READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read an example",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}
CALL = {
    "id": "call_read_0001",
    "type": "function",
    "function": {"name": "read", "arguments": '{"path":"demo.txt"}'},
}
TOOL_ANSWER = {"role": "assistant", "content": None, "tool_calls": [CALL]}
TOOL_RESULT = {
    "role": "tool",
    "tool_call_id": CALL["id"],
    "content": [{"type": "text", "text": "hello"}],
}
QUESTION = {"role": "user", "content": "Summarize demo.txt"}
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


def image_message(*urls):
    content = [{"type": "text", "text": "describe"}]
    content.extend({"type": "image_url", "image_url": {"url": url}} for url in urls)
    return {"messages": [{"role": "user", "content": content}], "max_tokens": 10}


class Integrations(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = await start_stack(access_type=StubAccounts)
        self.addAsyncCleanup(self.stack.engine.close)
        self.addAsyncCleanup(self.stack.api.close)
        self.http = aiohttp.ClientSession(base_url=str(self.stack.api.make_url("/")))
        self.addAsyncCleanup(self.http.close)
        async with self.http.post(
            "/v1/keys", headers=SESSION, json={"name": "OpenCode"}
        ) as res:
            self.assertEqual(res.status, 201)
            key = (await res.json())["key"]
        self.key = {"Authorization": "Bearer " + key}

    async def get(self, path, status=200):
        async with self.http.get(path, headers=self.key) as response:
            self.assertEqual(response.status, status)
            return await response.json()

    async def send(self, data, status=200, path=CHAT):
        async with self.http.post(path, headers=self.key, json=data) as reply:
            self.assertEqual(reply.status, status)
            return await reply.json()

    async def test_model_discovery_and_safe_client_configuration(self):
        info = await self.get("/v1/status")
        self.assertTrue(info["vision"])
        index = await self.get("/v1/models")
        model = await self.get("/v1/models/" + MODEL)
        self.assertEqual(model, index["data"][0])
        self.assertIn("image", model["capabilities"]["input"])
        self.assertTrue(model["capabilities"]["tools"])
        await self.get("/v1/models/missing", 404)
        settings = await self.get("/v1/opencode.json")
        self.assertEqual(settings["model"], "venix/" + MODEL)
        provider = settings["providers"]["venix"]
        self.assertEqual(provider["settings"]["baseURL"], "{env:VENIX_BASE_URL}/v1")
        self.assertEqual(provider["models"][MODEL]["limit"]["context"], info["context"])
        self.assertEqual(provider["env"], ["VENIX_API_KEY"])
        service = await self.get("/v1/opencode.json?mode=mcp")
        self.assertEqual(
            await self.get("/v1/opencode.json?mode=all"), {**settings, **service}
        )
        await self.get("/v1/opencode.json?mode=other", 400)
        self.assertEqual(
            service["mcp"]["servers"]["venix"]["headers"]["Authorization"],
            "Bearer {env:VENIX_API_KEY}",
        )
        self.assertEqual(
            service["mcp"]["servers"]["venix"]["url"], "{env:VENIX_BASE_URL}/mcp"
        )
        self.assertNotIn(self.stack.config.hostname, str((settings, service)))
        self.assertEqual(provider["name"], "Venix")
        self.assertEqual(model["owned_by"], "venix")
        self.assertNotIn(self.key["Authorization"], str((settings, service)))

    async def test_completion_metadata_stays_private_in_json_and_streams(self):
        private = "internal-only-example"

        async def completion(request, payload):
            streaming = payload["stream"]
            key = "delta" if streaming else "message"
            call = {
                **CALL,
                "metadata": private,
                "function": {**CALL["function"], "build": private},
            }
            event = {
                "model": private,
                "system_fingerprint": private,
                "timings": private,
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 5,
                    "cache": private,
                },
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "path": private,
                        key: {
                            "content": None,
                            "role": "assistant",
                            "internal": private,
                            "tool_calls": [call],
                        },
                    }
                ],
            }
            if streaming:
                return web.Response(
                    text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n",
                    content_type="text/event-stream",
                )
            return web.json_response(event)

        self.stack.fake.respond = completion
        for streaming in (True, False):
            async with self.http.post(
                CHAT, headers=self.key, json={**BODY, "stream": streaming}
            ) as response:
                self.assertEqual(response.status, 200)
                self.assertNotIn("Server", response.headers)
                text = await response.text()
                self.assertNotIn(private, text)
                item = (
                    json.loads(text.splitlines()[0][6:])
                    if streaming
                    else json.loads(text)
                )
                self.assertEqual(item["model"], MODEL)
                key = "delta" if streaming else "message"
                self.assertEqual(item["choices"][0][key]["tool_calls"], [CALL])
                self.assertEqual(item["usage"]["completion_tokens"], 5)

    async def test_tools_in_count_and_chat_and_no_orphaned_results(self):
        messages = [
            {"role": "developer", "content": "brief"},
            QUESTION,
            TOOL_ANSWER,
            TOOL_RESULT,
        ]
        options = {
            "messages": messages,
            "tools": [READ],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "max_completion_tokens": 100,
            "reasoning_effort": "medium",
            "seed": 42,
            "stop": "end",
            "frequency_penalty": 0.1,
            "presence_penalty": 0.2,
        }
        counted = await self.send(options, path=CHAT + "/input_tokens")
        self.assertGreater(counted["input_tokens"], len(QUESTION["content"]))
        self.assertEqual(self.stack.access.free, 6000)
        self.assertFalse(self.stack.fake.history)
        await self.send(options)
        sent = self.stack.fake.history[-1]
        self.assertEqual(sent["messages"][0]["role"], "system")
        self.assertEqual(sent["messages"][2], TOOL_ANSWER)
        self.assertEqual(sent["messages"][3]["content"], "hello")
        self.assertEqual(sent["messages"][3]["tool_call_id"], CALL["id"])
        self.assertEqual(sent["max_tokens"], 100)
        self.assertEqual(sent["stop"], ["end"])
        self.assertTrue(sent["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(sent["parallel_tool_calls"])
        self.assertEqual(self.stack.fake.counts[-1]["tools"], sent["tools"])
        for invalid in (
            [QUESTION, TOOL_ANSWER],
            [QUESTION, TOOL_RESULT],
            [QUESTION, TOOL_ANSWER, dict(TOOL_RESULT, tool_call_id="wrong")],
            [QUESTION, TOOL_ANSWER, QUESTION],
        ):
            await self.send({**options, "messages": invalid}, 400)
        self.assertEqual(len(self.stack.fake.history), 1)

    async def test_schema_named_selection_and_invalid_options(self):
        schema = {
            "name": "summary",
            "strict": True,
            "schema": {"type": "object", "properties": {"text": {"type": "string"}}},
        }
        target = {"type": "function", "function": {"name": "read"}}
        valid = {
            **BODY,
            "tools": [READ],
            "tool_choice": target,
            "response_format": {"type": "json_schema", "json_schema": schema},
        }
        await self.send(valid)
        self.assertEqual(
            self.stack.fake.history[-1]["response_format"], valid["response_format"]
        )
        self.assertEqual(self.stack.fake.history[-1]["tool_choice"], target)
        for extra in (
            {"tools": [READ, READ]},
            {"store": True},
            {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
            {"max_completion_tokens": 3},
            {"n": 2},
            {"stream_options": {"test": True}},
            {"stop": [42]},
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        **schema,
                        "schema": {"$ref": "https://example.invalid/"},
                    },
                }
            },
        ):
            await self.send({**valid, **extra}, 400)
        self.assertEqual(len(self.stack.fake.history), 1)

    async def test_tool_call_survives_json_and_fragmented_sse(self):
        usage = {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}

        async def reply(request, body):
            if not body["stream"]:
                return web.json_response(
                    {
                        "choices": [
                            {"message": TOOL_ANSWER, "finish_reason": "tool_calls"}
                        ],
                        "usage": usage,
                    }
                )
            first = {
                **CALL,
                "index": 0,
                "function": {"name": "read", "arguments": '{"path":'},
            }
            second = {"index": 0, "function": {"arguments": '"demo.txt"}'}}
            items = [
                {"choices": [{"index": 0, "delta": {"tool_calls": [fragment]}}]}
                for fragment in [first, second]
            ]
            items.extend(
                [
                    {
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
                        ]
                    },
                    {"choices": [], "usage": usage},
                ]
            )
            return web.Response(
                text="".join("data: " + json.dumps(data) + "\n\n" for data in items)
                + "data: [DONE]\n\n",
                content_type="text/event-stream",
            )

        fake = self.stack.fake
        fake.respond = reply
        data = {**BODY, "tools": [READ], "tool_choice": "required"}
        self.assertEqual((await self.send(data))["choices"][0]["message"], TOOL_ANSWER)
        for include in (False, True):
            async with self.http.post(
                CHAT,
                headers=self.key,
                json={
                    **data,
                    "stream": True,
                    "stream_options": {"include_usage": include},
                },
            ) as res:
                self.assertEqual(res.status, 200)
                raw = await res.text()
            self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
            messages = [
                json.loads(x[6:]) for x in raw.splitlines() if x.startswith("data: {")
            ]
            self.assertEqual("usage" in messages[-1], include)
            pieces = [
                event["choices"][0]["delta"]["tool_calls"][0] for event in messages[:2]
            ]
            self.assertEqual(pieces[0]["id"], CALL["id"])
            self.assertEqual(
                "".join(p["function"]["arguments"] for p in pieces),
                CALL["function"]["arguments"],
            )
            self.assertEqual(messages[2]["choices"][0]["finish_reason"], "tool_calls")
            self.assertTrue(fake.history[-1]["stream_options"]["include_usage"])
        self.assertEqual(self.stack.access.free, 6000 - 7 * 3)

    async def test_bounded_inline_images_are_counted_and_external_sources_rejected(
        self,
    ):
        sample = image_message(PNG)
        await self.send(sample)
        self.assertEqual(self.stack.fake.history[-1]["messages"], sample["messages"])
        self.assertEqual(self.stack.fake.counts[-1]["messages"], sample["messages"])
        for url in (
            "https://example.invalid/photo.jpg",
            "file:///tmp/data.png",
            "data:image/jpeg;base64,AA==",
            "data:image/png;base64,!!",
            "data:image/svg+xml;base64,AA==",
        ):
            await self.send(image_message(url), 400)
        await self.send(image_message(*[PNG] * 7), 413)
        self.assertEqual(len(self.stack.fake.history), 1)
        with self.assertRaises(ApiError) as exc:
            validate(sample, 2048, vision=False)
        self.assertEqual(exc.exception.status, 422)

    async def mcp(
        self,
        method,
        params=None,
        *,
        status=200,
        modern=False,
        headers=None,
        notification=False,
    ):
        args = dict(params or {})
        packet = {"jsonrpc": "2.0", "method": method, "params": args}
        if not notification:
            packet["id"] = "test-0"
        auth = self.key.copy()
        if modern:
            auth.update({"Mcp-Method": method, "MCP-Protocol-Version": MODERN})
            args["_meta"] = {"io.modelcontextprotocol/protocolVersion": MODERN}
            if "name" in args:
                auth["Mcp-Name"] = args["name"]
        auth.update(headers or {})
        async with self.http.post("/mcp", headers=auth, json=packet) as res:
            self.assertEqual(res.status, status)
            return await res.json() if status != 202 else None

    async def test_mcp_discovery_and_quota(self):
        init = await self.mcp("initialize", {"protocolVersion": "2025-06-18"})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        await self.mcp("notifications/initialized", status=202, notification=True)
        disc = await self.mcp("server/discover", modern=True)
        self.assertIn(MODERN, disc["result"]["supportedVersions"])
        listed = await self.mcp("tools/list", modern=True)
        self.assertEqual(listed["result"]["resultType"], "complete")
        self.assertEqual(
            {t["name"] for t in listed["result"]["tools"]},
            {"qwen_status", "qwen_quota", "qwen_chat"},
        )
        quota = await self.mcp("tools/call", {"name": "qwen_quota"}, modern=True)
        self.assertEqual(
            json.loads(quota["result"]["content"][0]["text"])["available"], 6000
        )
        self.assertEqual(self.stack.fake.history, [])
        answer = await self.mcp(
            "tools/call",
            {"name": "qwen_chat", "arguments": {"prompt": "abc"}},
            modern=True,
        )
        self.assertFalse(answer["result"]["isError"])
        self.assertEqual(self.stack.access.free, 5992)

    async def test_mcp_rejects_bad_origin_header_notification_or_method(self):
        await self.mcp(
            "tools/list", status=403, headers={"Origin": "https://wrong.invalid"}
        )
        await self.mcp(
            "tools/list", modern=True, status=400, headers={"Mcp-Method": "ping"}
        )
        await self.mcp(
            "tools/call",
            {"name": "qwen_chat", "arguments": {"prompt": "hello"}},
            status=400,
            notification=True,
        )
        await self.mcp(
            "tools/call",
            {"name": "qwen_chat"},
            modern=True,
            status=400,
            headers={"Mcp-Name": "qwen_quota"},
        )
        self.assertEqual((await self.mcp("missing"))["error"]["code"], -32601)
        self.assertEqual(
            (await self.mcp("tools/call", {"name": "other"}))["error"]["code"], -32602
        )
        self.assertEqual(self.stack.fake.history, [])
        async with self.http.get("/mcp", headers=self.key) as res:
            self.assertEqual(res.status, 405)
        async with self.http.post("/mcp", headers=GUEST, json={}) as res:
            self.assertEqual(res.status, 401)
