"""One atomic reservation per inference, followed by idempotent settlement."""

import asyncio
import sys
from uuid import uuid4

import aiohttp
from chat import ApiError


def token_number(value):
    return type(value) is int and value >= 0


class Meter:
    def __init__(self, access, principal, input_tokens, source):
        self.access = access
        self.principal = principal
        self.source = source
        self.id = str(uuid4())
        self.prompt = input_tokens
        self.reserved = 0
        self.spent = None
        self.fragments = []
        self.settled = False
        self.settlement = None

    async def reserve(self, maximum):
        person = self.principal
        if person.kind == "session":
            await self.access.summary(person)
        row = await self.access.rpc(
            "reserve",
            user=person.user,
            ip=person.ip,
            id=self.id,
            env=self.access.environment,
            input=self.prompt,
            output=maximum,
            source=self.source,
        )
        allowed = row.get("output")
        if type(allowed) is not int or not 1 <= allowed <= maximum:
            raise ApiError(503, "Kuota tidak dapat diperiksa.")
        self.reserved = self.prompt + allowed
        return allowed

    def record(self, event):
        usage = event.get("usage")
        if isinstance(usage, dict):
            output = usage.get("completion_tokens", usage.get("output_tokens"))
            prompt = usage.get("prompt_tokens", usage.get("input_tokens", self.prompt))
            if token_number(output) and token_number(prompt) and prompt:
                self.spent = (prompt, output)
        if not isinstance(event.get("choices", []), list):
            raise ApiError(502, "Format jawaban tidak valid.")
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                raise ApiError(502, "Format jawaban tidak valid.")
            delta = choice.get("delta") or choice.get("message") or {}
            if not isinstance(delta, dict):
                continue
            for value in (
                delta.get("content"),
                delta.get("reasoning_content"),
                choice.get("text"),
            ):
                if isinstance(value, str) and value:
                    self.fragments.append(value)
            for call in delta.get("tool_calls") or []:
                if not isinstance(call, dict) or not isinstance(
                    call.get("function", {}), dict
                ):
                    raise ApiError(502, "Format panggilan tool tidak valid.")
                function = call.get("function") or {}
                for key in ("name", "arguments"):
                    if isinstance(function.get(key), str) and function[key]:
                        self.fragments.append(function[key])

    async def finish(self, tokenize):
        if not self.reserved or self.settled:
            return
        if self.spent is not None:
            prompt, output = self.spent
        elif self.fragments:
            # Disconnect or broken upstream before include_usage. Count only
            # the text generated so far, including tool calls and reasoning.
            prompt = self.prompt
            try:
                output = await asyncio.wait_for(
                    tokenize("".join(self.fragments)), timeout=10
                )
            except (
                ApiError,
                TimeoutError,
                asyncio.TimeoutError,
                ValueError,
                OSError,
                aiohttp.ClientError,
            ):
                # The tokenizer went down too. Never bill an unverified output.
                output = 0
        else:
            prompt = output = 0
        prompt = min(self.reserved, prompt)
        output = min(self.reserved - prompt, output)
        for attempt in range(3):
            try:
                await self.access.rpc("finish", id=self.id, input=prompt, output=output)
                self.settled = True
                self.fragments.clear()
                return
            except ApiError:
                if attempt == 2:
                    # No prompt or credential in logs. A database administrator
                    # can safely replay the exact same settlement by id.
                    print(
                        f"Kuota perlu rekonsiliasi qwen_finish({self.id}, {prompt}, {output})",
                        file=sys.stderr,
                    )
                    raise
                await asyncio.sleep(0.15 * (attempt + 1))
