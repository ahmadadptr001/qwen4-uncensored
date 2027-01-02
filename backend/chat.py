"""Validated text chat, OpenAI tool rounds and turn-preserving context fitting."""

import json
import math
import re

from config import MODEL

CONTEXT_MARGIN = 16
DEFAULT_OUTPUT = 1024
NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
CALL_ID = re.compile(r"[A-Za-z0-9_.:-]{1,256}")


def message_limit(context):
    return max(24_000, context * 4)


def body_limit(context):
    return max(512 * 1024, context * 8)


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


def check(ok, detail="Parameter tidak didukung."):
    if not ok:
        raise ApiError(400, detail)


def text_value(value, limit, *, blank=False):
    check(
        isinstance(value, str) and (blank or value.strip()) and "\0" not in value,
        "Isi pesan harus berupa teks.",
    )
    if len(value) > limit:
        raise ApiError(413, "Pesan terlalu panjang.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ApiError(400, "Karakter Unicode tidak valid.") from exc
    return value


def text_content(value, limit, *, blank=False):
    if isinstance(value, list):
        parts = []
        for part in value:
            check(
                isinstance(part, dict)
                and part.get("type") in ("text", "input_text", "output_text"),
                "Konten tidak valid. Lampirkan gambar melalui image_url pada pesan user.",
            )
            parts.append(text_value(part.get("text"), limit, blank=True))
        value = "\n".join(parts)
    return text_value(value, limit, blank=blank)


def function_name(value):
    check(isinstance(value, str) and NAME.fullmatch(value), "Nama tool tidak valid.")
    return value


def schema(value):
    # JSON schemas describe tools. Never fetch a remote reference or pass an
    # arbitrary engine option through a schema wrapper.
    check(isinstance(value, dict), "Skema tool harus berupa objek JSON.")

    def inspect(obj, depth):
        check(depth <= 48, "Skema terlalu dalam.")
        if isinstance(obj, dict):
            for key, item in obj.items():
                if key == "$ref":
                    check(
                        isinstance(item, str) and item.startswith("#"),
                        "Referensi skema harus lokal.",
                    )
                inspect(item, depth + 1)
        elif isinstance(obj, list):
            for item in obj:
                inspect(item, depth + 1)

    inspect(value, 0)
    return value


def tools_for(data):
    entries = data.get("tools", [])
    check(
        isinstance(entries, list) and len(entries) <= 256,
        "Kirim paling banyak 256 tool.",
    )
    result = []
    names = set()
    for entry in entries:
        check(isinstance(entry, dict) and entry.get("type") == "function")
        definition = entry.get("function")
        check(isinstance(definition, dict), "Definisi tool tidak valid.")
        name = function_name(definition.get("name"))
        check(name not in names, "Nama tool harus unik.")
        names.add(name)
        clean = {
            "name": name,
            "parameters": schema(
                definition.get("parameters", {"type": "object", "properties": {}})
            ),
        }
        if "description" in definition:
            clean["description"] = text_value(
                definition["description"], 65536, blank=True
            )
        if "strict" in definition:
            check(type(definition["strict"]) is bool)
            clean["strict"] = definition["strict"]
        result.append({"type": "function", "function": clean})
    options = {}
    if result:
        options["tools"] = result
    if "parallel_tool_calls" in data:
        check(type(data["parallel_tool_calls"]) is bool)
        if result:
            options["parallel_tool_calls"] = data["parallel_tool_calls"]
    if "tool_choice" in data:
        choice = data["tool_choice"]
        if isinstance(choice, dict):
            fn = choice.get("function")
            check(choice.get("type") == "function" and isinstance(fn, dict))
            name = function_name(fn.get("name"))
            check(name in names, "Tool yang dipilih tidak tersedia.")
            choice = {"type": "function", "function": {"name": name}}
        else:
            check(
                choice in ("auto", "none", "required")
                and (result or choice != "required")
            )
        if result:
            options["tool_choice"] = choice
    return options


def user_content(body, limit, vision):
    if not isinstance(body, list) or not any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in body
    ):
        return text_content(body, limit)
    if not vision:
        raise ApiError(422, "Model belum mendukung gambar.")
    from vision import image_part

    parts = []
    size = 0
    for part in body:
        check(isinstance(part, dict))
        if part.get("type") == "image_url":
            parts.append(image_part(part))
        else:
            text = text_content([part], limit, blank=True)
            size += len(text)
            if text:
                parts.append({"type": "text", "text": text})
    if size > limit:
        raise ApiError(413, "Pesan terlalu panjang.")
    return parts


def history(data, context, vision=False):
    raw = data.get("messages")
    check(isinstance(raw, list) and 1 <= len(raw) <= 2048, "Kirim 1–2048 pesan.")
    limit = message_limit(context)
    messages = []
    pending = set()
    system = []
    for m in raw:
        check(isinstance(m, dict), "Setiap pesan harus berupa objek.")
        role = m.get("role")
        check(
            role in ("system", "developer", "user", "assistant", "tool"),
            "Role pesan tidak valid.",
        )
        allowed = {"role", "content", "name"}
        if role == "assistant":
            allowed.update(("tool_calls", "reasoning_content", "reasoning"))
        if role == "tool":
            allowed.add("tool_call_id")
        check(not set(m) - allowed)
        if "name" in m:
            function_name(m["name"])
        body = m.get("content")
        if role in ("system", "developer"):
            check(not messages, "Tempatkan instruksi sistem di awal.")
            system.append(text_content(body, limit))
            continue
        if pending:
            check(role == "tool", "Hasil tool belum lengkap.")
        if role == "tool":
            ref = m.get("tool_call_id")
            check(isinstance(ref, str) and ref in pending, "tool_call_id tidak cocok.")
            pending.remove(ref)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": ref,
                    "content": text_content(body, limit, blank=True),
                }
            )
            continue
        if role == "assistant":
            check(
                messages and messages[-1]["role"] in ("user", "tool"),
                "Jawaban harus mengikuti pesan atau hasil tool.",
            )
            calls = m.get("tool_calls") or []
            check(isinstance(calls, list) and len(calls) <= 128)
            item = {
                "role": role,
                "content": None
                if body is None and calls
                else text_content(body, limit, blank=bool(calls)),
            }
            thought = m.get("reasoning_content", m.get("reasoning"))
            if thought is not None:
                item["reasoning_content"] = text_value(thought, limit, blank=True)
            for call in calls:
                check(isinstance(call, dict) and call.get("type") == "function")
                ref = call.get("id")
                check(
                    isinstance(ref, str)
                    and CALL_ID.fullmatch(ref)
                    and ref not in pending,
                    "ID tool tidak valid.",
                )
                pending.add(ref)
                fn = call.get("function")
                check(isinstance(fn, dict))
                arguments = fn.get("arguments")
                if isinstance(arguments, dict):
                    arguments = json.dumps(
                        arguments, ensure_ascii=False, separators=(",", ":")
                    )
                text_value(arguments, limit, blank=True)
                # A client can return a tool parsing error to let the model repair
                # malformed arguments. Preserve the exact argument string.
                item.setdefault("tool_calls", []).append(
                    {
                        "type": "function",
                        "id": ref,
                        "function": {
                            "name": function_name(fn.get("name")),
                            "arguments": arguments,
                        },
                    }
                )
            messages.append(item)
            continue
        content = user_content(body, limit, vision)
        if messages and messages[-1]["role"] == "user":
            check(
                "tools" in data or "stream_options" in data,
                "Pisahkan pesan user dengan jawaban.",
            )
            if isinstance(content, list) or isinstance(messages[-1]["content"], list):

                def parts(value):
                    return (
                        value
                        if isinstance(value, list)
                        else [{"type": "text", "text": value}]
                    )

                messages[-1]["content"] = parts(messages[-1]["content"]) + parts(
                    content
                )
                continue
            messages[-1]["content"] = text_value(
                messages[-1]["content"] + "\n\n" + content, limit
            )
        else:
            messages.append({"role": role, "content": content})
    check(
        messages and not pending and messages[-1]["role"] in ("user", "tool"),
        "Akhiri percakapan dengan pertanyaan atau semua hasil tool.",
    )
    if vision:
        from vision import MAX_IMAGES

        if (
            sum(
                p.get("type") == "image_url"
                for m in messages
                if isinstance(m["content"], list)
                for p in m["content"]
            )
            > MAX_IMAGES
        ):
            raise ApiError(413, f"Maksimal {MAX_IMAGES} gambar per permintaan.")
    if system:
        messages.insert(
            0, {"role": "system", "content": text_value("\n\n".join(system), limit)}
        )
    return messages


def validate(data, context, *, vision=False):
    check(isinstance(data, dict), "Body harus berupa objek JSON.")
    accepted = {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "stream",
        "thinking",
        "reasoning_effort",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "stream_options",
        "stop",
        "response_format",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "n",
        "user",
        "metadata",
        "store",
    }
    check(not set(data) - accepted)
    check(data.get("model", MODEL) == MODEL, "Model tidak tersedia.")
    check(
        type(data.get("n", 1)) is int and data.get("n", 1) == 1, "Hanya n=1 didukung."
    )
    check(
        data.get("store", False) is False,
        "Penyimpanan percakapan di server tidak tersedia.",
    )
    for name in ("stream", "thinking"):
        check(
            type(data.get(name, False)) is bool,
            "stream dan thinking harus berupa boolean.",
        )
    effort = data.get("reasoning_effort", "none")
    check(effort in ("none", "minimal", "low", "medium", "high", "xhigh"))
    check(
        not ("max_tokens" in data and "max_completion_tokens" in data),
        "Pilih satu batas keluaran.",
    )
    maximum = data.get(
        "max_completion_tokens", data.get("max_tokens", min(DEFAULT_OUTPUT, context))
    )
    check(
        type(maximum) is int and 1 <= maximum <= context,
        f"max_tokens harus antara 1 dan {context}.",
    )
    options = data.get("stream_options", {})
    check(
        isinstance(options, dict)
        and not set(options) - {"include_usage", "include_obfuscation"}
        and all(type(v) is bool for v in options.values())
    )

    def number(name, default, low, high):
        number = data.get(name, default)
        check(
            type(number) in (int, float)
            and low <= number <= high
            and math.isfinite(number),
            f"{name} harus antara {low} dan {high}.",
        )
        return number

    payload = {
        "model": MODEL,
        "messages": history(data, context, vision),
        "temperature": number("temperature", 0.7, 0, 2),
        "top_p": number("top_p", 0.9, 0, 1),
        "max_tokens": maximum,
        "stream": data.get("stream", False),
        "chat_template_kwargs": {
            "enable_thinking": data.get("thinking", effort != "none")
        },
        **tools_for(data),
    }
    if payload["stream"]:
        # Accounting always needs the final usage, even if the caller hides it.
        payload["stream_options"] = {"include_usage": True}
    for name in ("frequency_penalty", "presence_penalty"):
        if name in data:
            payload[name] = number(name, 0, -2, 2)
    if "seed" in data:
        check(type(data["seed"]) is int and -1 <= data["seed"] <= 2**32 - 1)
        payload["seed"] = data["seed"]
    if "stop" in data and data["stop"] is not None:
        stop = data["stop"]
        if isinstance(stop, str):
            stop = [stop]
        check(isinstance(stop, list) and len(stop) <= 16)
        payload["stop"] = [text_value(part, 1024, blank=True) for part in stop]
    if "response_format" in data:
        fmt = data["response_format"]
        check(
            isinstance(fmt, dict)
            and fmt.get("type") in ("text", "json_object", "json_schema")
        )
        result = {"type": fmt["type"]}
        if fmt["type"] == "json_schema":
            spec = fmt.get("json_schema")
            check(isinstance(spec, dict) and type(spec.get("strict", False)) is bool)
            result["json_schema"] = {
                "name": function_name(spec.get("name")),
                "schema": schema(spec.get("schema")),
                "strict": spec.get("strict", False),
            }
        payload["response_format"] = result
    return payload


async def fit_context(payload, context, count, *, with_usage=False):
    """Trim whole user turns only. Never orphan an assistant call or its results."""
    messages = payload["messages"]
    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
    requested = payload["max_tokens"]
    reserve = min(requested, DEFAULT_OUTPUT)
    options = {
        k: payload[k]
        for k in ("tools", "tool_choice", "parallel_tool_calls")
        if k in payload
    }

    def subset(index):
        return messages[: starts[0]] + messages[starts[index] :]

    async def available(index):
        args = (subset(index), payload["chat_template_kwargs"])
        used = await count(*args, options) if options else await count(*args)
        return context - CONTEXT_MARGIN - used

    remaining = await available(0)
    if remaining < reserve and len(starts) > 1:
        low, high = 1, len(starts) - 1
        remaining = await available(high)
        if remaining >= reserve:
            while low < high:
                mid = (low + high) // 2
                space = await available(mid)
                if space >= reserve:
                    high, remaining = mid, space
                else:
                    low = mid + 1
        payload["messages"] = subset(high)
    if remaining < 1:
        raise ApiError(422, "Instruksi, tool dan giliran terakhir memenuhi konteks.")
    payload["max_tokens"] = min(requested, remaining)
    trimmed = len(payload["messages"]) != len(messages)
    return (trimmed, context - CONTEXT_MARGIN - remaining) if with_usage else trimmed
