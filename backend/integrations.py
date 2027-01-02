"""OpenCode v2 configuration and stateless MCP over Streamable HTTP."""

import json

from accounts import IDENTITY, read_body
from aiohttp import web
from chat import ApiError, body_limit
from config import MODEL

PROVIDER = "venix"
MODERN = "2026-07-28"
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER = {"name": "venix-qwen", "title": "Venix Uncensored", "version": "1.0.0"}
CAPABILITIES = {"tools": {"listChanged": False}}
CACHE = {"ttlMs": 0, "cacheScope": "private"}


def opencode_config(base, context, *, mcp=False, vision=False):
    result = {"$schema": "https://opencode.ai/config.json"}
    if mcp:
        result["mcp"] = {
            "servers": {
                PROVIDER: {
                    "type": "remote",
                    "url": base + "/mcp",
                    "oauth": False,
                    "codemode": False,
                    "headers": {"Authorization": "Bearer {env:VENIX_API_KEY}"},
                }
            }
        }
    else:
        result.update(
            {
                "model": PROVIDER + "/" + MODEL,
                "providers": {
                    PROVIDER: {
                        "name": "Venix",
                        "env": ["VENIX_API_KEY"],
                        "package": "@opencode/ai/providers/openai-compatible",
                        "settings": {"baseURL": base + "/v1"},
                        "models": {
                            MODEL: {
                                "name": "Qwen4 Uncensored",
                                "capabilities": {
                                    "tools": True,
                                    "temperature": True,
                                    "input": ["text", "image"] if vision else ["text"],
                                    "output": ["text"],
                                },
                                "limit": {
                                    "context": context,
                                    "output": min(65536, max(1, context // 2)),
                                },
                            }
                        },
                    }
                },
            }
        )
    return result


def tool(name, description, properties=None, required=None):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
            "additionalProperties": False,
        },
    }


TOOLS = [
    tool("qwen_status", "Check the Qwen model, effective context size and readiness."),
    tool(
        "qwen_quota",
        "Show remaining free and paid tokens for the current credential and IP.",
    ),
    tool(
        "qwen_chat",
        "Ask Qwen a text question. This consumes the user's token balance.",
        {
            "prompt": {"type": "string", "minLength": 1},
            "max_tokens": {
                "type": "integer",
                "minimum": 1,
                "description": "Maximum reply tokens within the model context.",
            },
            "temperature": {"type": "number", "minimum": 0, "maximum": 2},
        },
        ["prompt"],
    ),
]


async def mcp(backend, request):
    if request.headers.get("Origin") not in (None, backend.config.public_url):
        raise ApiError(403, "Origin MCP ditolak.")
    if request.method != "POST":
        return web.Response(status=405, headers={"Allow": "POST"})
    try:
        packet = await read_body(request, limit=body_limit(backend.config.context))
    except ApiError as exc:
        if exc.status != 400:
            raise
        return web.json_response(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            },
            status=400,
        )
    ref = packet.get("id")
    method = packet.get("method")
    params = packet.get("params", {})
    header = request.headers.get("MCP-Protocol-Version")

    def response(*, result=None, code=0, message="", status=200):
        obj = {"jsonrpc": "2.0", "id": ref if type(ref) in (int, str) else None}
        if code:
            obj["error"] = {"code": code, "message": message}
        else:
            obj["result"] = (
                {**result, "resultType": "complete"}
                if header == MODERN and method.startswith("tools/")
                else result
            )
        return web.json_response(obj, status=status)

    if (
        packet.get("jsonrpc") != "2.0"
        or not isinstance(method, str)
        or ("id" in packet and type(ref) not in (int, str))
    ):
        return response(code=-32600, message="Invalid Request", status=400)
    if not isinstance(params, dict):
        return response(code=-32602, message="Invalid params")
    if header and header not in (*LEGACY, MODERN):
        return response(code=-32600, message="Unsupported protocol version", status=400)
    modern = header == MODERN or method == "server/discover"
    if modern:
        meta = params.get("_meta", {})
        if (
            not isinstance(meta, dict)
            or header != MODERN
            or meta.get("io.modelcontextprotocol/protocolVersion") != MODERN
            or request.headers.get("Mcp-Method") != method
            or (
                method == "tools/call"
                and request.headers.get("Mcp-Name") != params.get("name")
            )
        ):
            return response(code=-32600, message="MCP header mismatch", status=400)
    if "id" not in packet:
        # Never run a billable tool from an unacknowledged notification.
        if method.startswith("notifications/"):
            return web.Response(status=202)
        return response(code=-32600, message="Request id required", status=400)
    if method == "server/discover":
        return response(
            result={
                **CACHE,
                "supportedVersions": [MODERN, *LEGACY],
                "_meta": {"io.modelcontextprotocol/serverInfo": SERVER},
                "capabilities": CAPABILITIES,
            }
        )
    if method == "initialize" and not modern:
        version = params.get("protocolVersion")
        return response(
            result={
                "protocolVersion": version if version in LEGACY else LEGACY[0],
                "serverInfo": SERVER,
                "capabilities": CAPABILITIES,
            }
        )
    if method == "ping":
        return response(result={})
    if method == "tools/list":
        return response(result={"tools": TOOLS, **(CACHE if modern else {})})
    if method != "tools/call":
        return response(code=-32601, message="Method not found")
    name = params.get("name")
    args = params.get("arguments", {})
    definition = next((item for item in TOOLS if item["name"] == name), None)
    if (
        not definition
        or not isinstance(args, dict)
        or set(args) - set(definition["inputSchema"]["properties"])
    ):
        return response(code=-32602, message="Unknown tool or invalid arguments")
    person = request[IDENTITY]
    try:
        if name == "qwen_status":
            out = json.dumps(
                {
                    "model": MODEL,
                    "context_length": backend.context,
                    "ready": await backend.ready(),
                    "busy": backend.lock.locked(),
                }
            )
        elif name == "qwen_quota":
            out = json.dumps(await backend.access.balance(person))
        else:
            prompt = args.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                return response(code=-32602, message="prompt is required")
            body = {
                "messages": [{"role": "user", "content": prompt}],
                **{k: v for k, v in args.items() if k != "prompt"},
            }
            async with backend.completion(body, person, source="mcp") as (
                upstream,
                _,
                _,
                meter,
            ):
                result = await backend.result(upstream, meter)
                out = result["choices"][0]["message"]["content"]
                if not isinstance(out, str):
                    raise ApiError(502, "Jawaban model tidak valid.")
    except ApiError as exc:
        return response(
            result={"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        )
    return response(
        result={"content": [{"type": "text", "text": out}], "isError": False}
    )
