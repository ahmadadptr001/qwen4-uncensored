"""Narrow OpenAI-style text input and turn-preserving context fitting."""

import math

from config import MODEL


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


def validate(data, context):
    if not isinstance(data, dict):
        raise ApiError(400, "Body harus berupa objek JSON.")
    accepted = {
        "model",
        "messages",
        "max_tokens",
        "temperature",
        "top_p",
        "stream",
        "thinking",
    }
    if set(data) - accepted:
        raise ApiError(400, "Parameter tidak didukung.")
    if data.get("model", MODEL) != MODEL:
        raise ApiError(400, "Model tidak tersedia.")
    messages = data.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 81:
        raise ApiError(400, "Kirim 1–80 pesan dan satu instruksi sistem opsional.")
    expected = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ApiError(400, "Setiap pesan harus memiliki role dan content.")
        role, text = message["role"], message["content"]
        if not isinstance(text, str) or not text.strip() or "\0" in text:
            raise ApiError(400, "Isi pesan harus berupa teks.")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ApiError(400, "Karakter Unicode tidak valid.") from exc
        if len(text) > 24000:
            raise ApiError(413, "Pesan terlalu panjang.")
        if index == 0 and role == "system":
            continue
        if role != expected or index >= 80 + (messages[0]["role"] == "system"):
            raise ApiError(400, "Urutan pesan harus user, assistant, lalu user.")
        expected = "assistant" if role == "user" else "user"
    if messages[-1]["role"] != "user":
        raise ApiError(400, "Pesan terakhir harus dari user.")
    if any(type(data.get(name, False)) is not bool for name in ("stream", "thinking")):
        raise ApiError(400, "stream dan thinking harus berupa boolean.")
    limit = min(4096, context // 2)
    maximum = data.get("max_tokens", min(1024, limit))
    if type(maximum) is not int or not 1 <= maximum <= limit:
        raise ApiError(400, f"max_tokens harus antara 1 dan {limit}.")

    def number(name, default, low, high):
        number = data.get(name, default)
        if (
            type(number) not in (int, float)
            or not low <= number <= high
            or not math.isfinite(number)
        ):
            raise ApiError(400, f"{name} harus antara {low} dan {high}.")
        return number

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": number("temperature", 0.7, 0, 2),
        "top_p": number("top_p", 0.9, 0.05, 1),
        "max_tokens": maximum,
        "stream": data.get("stream", False),
        "chat_template_kwargs": {"enable_thinking": data.get("thinking", False)},
    }
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
    return payload


async def fit_context(payload, context, count):
    """Keep the system prompt and newest question, cutting only whole older turns."""
    messages = payload["messages"]
    start = int(messages[0]["role"] == "system")
    budget = context - payload["max_tokens"] - 16

    async def fits(skip):
        subset = messages[:start] + messages[start + 2 * skip :]
        return await count(subset, payload["chat_template_kwargs"]) <= budget

    if await fits(0):
        return False
    low, high = 1, (len(messages) - start - 1) // 2
    if high == 0 or not await fits(high):
        raise ApiError(422, "Pesan dan batas jawaban melebihi jendela konteks.")
    while low < high:
        mid = (low + high) // 2
        if await fits(mid):
            high = mid
        else:
            low = mid + 1
    payload["messages"] = messages[:start] + messages[start + 2 * low :]
    return True
