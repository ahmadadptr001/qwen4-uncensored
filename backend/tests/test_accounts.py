"""Exercise the real auth/credit middleware without creating external users."""

import asyncio
import hashlib
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import aiohttp
from accounts import Accounts, ApiError, Identity, check_accounts, client_hash, key_hash
from config import DEFAULT_HOSTNAME, Config, SetupError, child_environment
from meter import Meter
from multidict import CIMultiDict

from tests.fake_engine import TEST_KEY, start_stack

USER = "aaaa1111-1111-4111-8111-111111111111"
ACCESS = "session.test." + "t" * 36
REFRESH = "refresh-" + "z" * 32
SESSION = {"Authorization": "Bearer " + ACCESS}
GUEST = {"X-Qwen-Guest": "1"}
CHAT = "/v1/chat/completions"
BODY = {"messages": [{"role": "user", "content": "abc"}], "max_tokens": 7}
SALT = "s" * 48


class StubAccounts(Accounts):
    """Imitate only Supabase's HTTP boundary for backend and browser tests."""

    def __init__(self, config):
        super().__init__(config)
        self.records = {}
        self.ids = {}
        self.role = "user"
        self.free = 6000
        self.paid = 0
        self.reservations = {}
        self.finished = []
        self.calls = []
        self.cancelled = False
        self.accepted_email = "user@example.test"
        self.confirmed = True
        self.signup_code = None
        self.autoconfirm = False
        self.email_sent = 0

    async def supabase(self, method, path, data=None, *, private=False, token=None):
        if not private:
            if path == "/auth/v1/settings":
                return {
                    "external": {"email": True},
                    "mailer_autoconfirm": self.autoconfirm,
                    "disable_signup": False,
                }
            if path in ("/auth/v1/signup", "/auth/v1/resend"):
                if path.endswith("/signup"):
                    self.confirmed = False
                    self.accepted_email = data["email"]
                    self.signup_code = "073926"
                elif (
                    data == {"email": self.accepted_email, "type": "signup"}
                    and not self.confirmed
                ):
                    self.signup_code = "98706135"
                else:
                    return {}
                self.email_sent += 1
                return {"id": USER} if path.endswith("/signup") else {}
            if path == "/auth/v1/verify" or path.startswith("/auth/v1/token"):
                if path == "/auth/v1/verify":
                    if not self.signup_code or data != {
                        "type": "signup",
                        "email": self.accepted_email,
                        "token": self.signup_code,
                    }:
                        raise ApiError(422, "Kode tidak valid.")
                    self.signup_code = None
                    self.confirmed = True
                elif (
                    data.get("password") != "pass-test-user"
                    and data.get("refresh_token") != REFRESH
                ):
                    raise ApiError(401, "Login ditolak.")
                if not self.confirmed:
                    raise ApiError(403, "Konfirmasi email.")
                return {
                    "user": {
                        "id": USER,
                        "email": self.accepted_email,
                        "email_confirmed_at": "date",
                    },
                    "access_token": ACCESS,
                    "refresh_token": REFRESH,
                    "expires_in": 3600,
                }
            if token != ACCESS:
                raise ApiError(401, "Token ditolak.")
            if path.startswith("/auth/v1/logout"):
                return {}
            return {
                "id": USER,
                "email_confirmed_at": "date" if self.confirmed else None,
                "user_metadata": {"role": "admin"},
            }
        name = path.split("qwen_")[-1]
        p = {k[2:]: v for k, v in data.items()}
        self.calls.append((name, p))
        if name == "account":
            return {
                "email": self.accepted_email if p["user"] else None,
                "role": self.role if p["user"] else "guest",
                "user_id": p["user"],
                "environment": "sandbox",
                "free": self.free,
                "paid": self.paid if p["user"] else 0,
            }
        if name == "keys":
            if p["action"] == "create":
                item = str(uuid4())
                self.ids[p["digest"]] = item
                self.records[item] = {
                    "name": p["name"],
                    "hint": p["hint"],
                    "id": item,
                    "created_at": "2027-01-01T00:00:00Z",
                }
            if p["action"] == "revoke":
                self.records.pop(p["id"], None)
            return {"keys": list(self.records.values())}
        if name == "key_owner":
            if self.ids.get(p["digest"]) not in self.records:
                return {"error": "auth"}
            return {"user_id": USER}
        if name == "order":
            if p["action"] == "list":
                return {"orders": []}
            return {
                "id": p["id"],
                "status": "pending" if p["action"] == "attach" else "creating",
                "checkout": p.get("url"),
            }
        if name == "payment":
            return {
                "status": p["status"],
                "credited": 1000000 if p["status"] == "paid" else 0,
            }
        if name == "admin":
            if self.role != "admin":
                return {"error": "forbidden"}
            return {
                "total": 1,
                "payments": 0,
                "users": [
                    {
                        "email": self.accepted_email,
                        "role": self.role,
                        "user_id": USER,
                        "balance": self.paid,
                    }
                ],
            }
        if name == "reserve":
            total = self.free + (self.paid if p["user"] else 0)
            if total <= p["input"]:
                return {"error": "quota", "input": p["input"], "available": total}
            self.reservations[p["id"]] = p
            return {"output": min(total - p["input"], p["output"])}
        if name == "finish":
            if p["id"] in self.reservations:
                r = self.reservations.pop(p["id"])
                self.finished.append((r, p))
                used = p["input"] + p["output"]
                self.paid -= max(0, used - self.free)
                self.free = max(0, self.free - used)
            return {"settled": True}
        raise AssertionError(name)


class AccountTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = await start_stack(access_type=StubAccounts)
        self.addAsyncCleanup(self.stack.engine.close)
        self.addAsyncCleanup(self.stack.api.close)
        self.service = self.stack.access
        self.http = aiohttp.ClientSession(base_url=str(self.stack.api.make_url("/")))
        self.addAsyncCleanup(self.http.close)

    async def call(self, path, status=200, *, method="GET", headers=None, body=None):
        async with self.http.request(method, path, headers=headers, json=body) as resp:
            self.assertEqual(resp.status, status, path)
            self.assertIn("no-store", resp.headers["Cache-Control"])
            return await resp.json()

    async def make_key(self):
        data = await self.call(
            "/v1/keys", 201, method="POST", headers=SESSION, body={"name": "Laptop"}
        )
        self.assertTrue(data["key"].startswith("sk-venix-"))
        self.assertNotIn(data["key"], str(self.service.calls))
        self.assertIn(key_hash(data["key"]), self.service.ids)
        return {"Authorization": "Bearer " + data["key"]}, data["keys"][0]["id"]

    async def test_signup_confirmation_login_refresh_logout(self):
        form = {"email": "user@example.test", "password": "pass-test-user"}
        await self.call(
            "/v1/auth/register", 400, method="POST", body={**form, "role": "admin"}
        )
        data = await self.call("/v1/auth/register", 202, method="POST", body=form)
        self.assertTrue(data["confirmation_required"])
        await self.call(
            "/v1/auth/login", 401, method="POST", body={**form, "password": "wrong"}
        )
        await self.call("/v1/auth/login", 403, method="POST", body=form)
        otp = await self.call(
            "/v1/auth/verify",
            method="POST",
            body={"email": form["email"], "code": "073926"},
        )
        signed = await self.call("/v1/auth/login", method="POST", body=form)
        self.assertEqual(signed, otp)
        self.assertEqual(signed["access_token"], ACCESS)
        updated = await self.call(
            "/v1/auth/refresh", method="POST", body={"refresh_token": REFRESH}
        )
        self.assertEqual(updated, signed)
        await self.call("/v1/auth/logout", method="POST", headers=SESSION)
        self.service.confirmed = False
        await self.call("/v1/account", 401, headers=SESSION)

    async def test_previous_personal_key_requires_an_active_digest(self):
        raw = "sk-legacy-" + "x" * 48
        key = {"Authorization": "Bearer " + raw}
        await self.call("/v1/quota", 401, headers=key)
        _, kid = await self.make_key()
        self.service.ids[key_hash(raw)] = kid
        self.assertEqual((await self.call("/v1/quota", headers=key))["available"], 6000)
        await self.call("/v1/keys/" + kid, method="DELETE", headers=SESSION)
        await self.call("/v1/quota", 401, headers=key)

    async def test_key_requires_registration_but_never_requires_credit(self):
        self.service.free = 0
        await self.call("/v1/keys", 401, headers=GUEST, method="POST", body={})
        await self.call(
            "/v1/keys", 401, headers={"Authorization": "Bearer " + TEST_KEY}
        )
        key, kid = await self.make_key()
        listed = await self.call("/v1/keys", headers=SESSION)
        self.assertNotIn("digest", str(listed))
        self.assertNotIn(key["Authorization"][7:], str(listed))
        self.assertEqual((await self.call("/v1/quota", headers=key))["available"], 0)
        for path in ("/v1/keys", "/v1/admin/users", "/v1/account", "/v1/payments"):
            await self.call(path, 403, headers=key)
        await self.call(CHAT, 402, method="POST", headers=key, body=BODY)
        self.assertEqual(self.stack.fake.history, [])
        await self.call("/v1/keys/" + kid, method="DELETE", headers=SESSION)
        await self.call("/v1/models", 401, headers=key)
        await self.call("/mcp", 401, method="POST", headers=key, body={})

    async def test_user_metadata_cannot_grant_admin(self):
        account = await self.call("/v1/account", headers=SESSION)
        self.assertEqual(account["role"], "user")
        await self.call("/v1/admin/users", 403, headers=SESSION)
        await self.call(
            "/v1/admin/users/" + USER + "/role",
            403,
            headers=SESSION,
            method="PATCH",
            body={"role": "admin"},
        )
        self.service.role = "admin"
        await self.call("/v1/admin/users?offset=0", headers=SESSION)
        await self.call(
            "/v1/admin/users/" + USER + "/role",
            400,
            headers=SESSION,
            method="PATCH",
            body={"role": "root"},
        )

    async def test_web_api_mcp_and_socket_share_credits_and_cap(self):
        self.service.free = 30
        key, _ = await self.make_key()
        await self.call(CHAT, headers=GUEST, method="POST", body=BODY)
        self.assertEqual((await self.call("/v1/account", headers=SESSION))["free"], 22)
        async with self.http.post(
            CHAT,
            headers=key,
            json={**BODY, "stream": True, "stream_options": {"include_usage": False}},
        ) as resp:
            self.assertNotIn("usage", await resp.text())
        self.assertEqual((await self.call("/v1/quota", headers=key))["available"], 14)
        async with self.http.ws_connect("/v1/chat/stream", headers=SESSION) as ws:
            await ws.send_json(BODY)
            self.assertEqual((await ws.receive_json())["max_tokens"], 7)
            self.assertEqual([v.data async for v in ws][-1], "[DONE]")
        packet = {
            "id": 5,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "qwen_chat", "arguments": {"prompt": "abc"}},
        }
        await self.call("/mcp", headers=key, method="POST", body=packet)
        self.assertEqual(self.stack.fake.history[-1]["max_tokens"], 3)
        self.assertEqual(self.service.free, 0)
        self.assertEqual(
            [v["source"] for v, _ in self.service.finished],
            ["web", "api", "web", "mcp"],
        )
        self.assertFalse(self.service.reservations)
        self.assertEqual(len({v["ip"] for v, _ in self.service.finished}), 1)
        for auth in (GUEST, SESSION, key):
            await self.call(CHAT, 402, headers=auth, method="POST", body=BODY)
        self.service.paid = 6
        await self.call(CHAT, 402, headers=GUEST, method="POST", body=BODY)
        await self.call(CHAT, headers=key, method="POST", body=BODY)
        self.assertEqual(self.service.paid, 0)

    async def test_error_before_generation_refunds_and_partial_stream_bills(self):
        await self.call(
            CHAT,
            502,
            method="POST",
            headers=GUEST,
            body={"messages": [{"role": "user", "content": "upstream-error"}]},
        )
        self.assertEqual(self.service.free, 6000)
        async with self.http.post(
            CHAT,
            headers=GUEST,
            json={"messages": [{"role": "user", "content": "broken"}], "stream": True},
        ) as resp:
            await resp.read()
        self.assertLess(self.service.free, 6000)
        self.assertFalse(self.service.reservations)

    async def test_cancelled_reservation_is_released(self):
        original = self.service.rpc
        pending = asyncio.Event()
        resume = asyncio.Event()

        async def delayed(name, **fields):
            result = await original(name, **fields)
            if name == "reserve":
                pending.set()
                await resume.wait()
            return result

        self.service.rpc = delayed
        task = asyncio.create_task(
            self.call(CHAT, method="POST", headers=GUEST, body=BODY)
        )
        await asyncio.wait_for(pending.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.04)
        resume.set()
        for _ in range(100):
            if self.service.finished:
                break
            await asyncio.sleep(0.01)
        self.assertFalse(self.service.reservations)
        self.assertEqual(self.service.free, 6000)

    async def test_client_ip_trusts_only_the_loopback_tunnel_and_normalizes_v6(self):
        cfg = self.stack.config

        def digest(ip, host=DEFAULT_HOSTNAME, remote="127.0.0.1"):
            req = SimpleNamespace(
                host=host,
                remote=remote,
                headers=CIMultiDict(
                    {"CF-Connecting-IP": ip, "X-Forwarded-For": "10.0.0.1"}
                ),
            )
            return client_hash(req, cfg)

        self.assertEqual(digest("::ffff:192.0.2.1"), digest("192.0.2.1"))
        self.assertNotEqual(digest("192.0.2.2"), digest("192.0.2.1"))
        self.assertEqual(digest("192.0.2.2", remote="192.0.2.1"), digest("192.0.2.1"))
        self.assertEqual(
            digest("192.0.2.2", "localhost"), digest("192.0.2.1", "localhost")
        )
        self.assertNotEqual(
            digest("192.0.2.1"), hashlib.sha256(b"192.0.2.1").hexdigest()
        )
        with self.assertRaises(ApiError):
            digest("invalid")

    async def test_meter_retries_the_same_id_once_and_uses_real_usage(self):
        self.service.rpc = AsyncMock(
            side_effect=[{"output": 30}, ApiError(503, "busy"), {"settled": True}]
        )
        meter = Meter(self.service, Identity(USER, "a" * 64, "key"), 10, "api")
        await meter.reserve(30)
        meter.record({"usage": {"prompt_tokens": 9, "completion_tokens": 7}})
        await meter.finish(None)
        await meter.finish(None)
        calls = self.service.rpc.await_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1], calls[2])
        self.assertEqual(calls[-1].kwargs, {"id": meter.id, "input": 9, "output": 7})

    async def test_secrets_are_not_inherited_and_unsafe_payment_setup_blocks_only_checkout(
        self,
    ):
        fields = {
            k: "secret"
            for k in (
                "SUPABASE_SECRET_KEY",
                "SUPABASE_PUBLISHABLE_KEY",
                "MIDTRANS_SERVER_KEY",
                "MIDTRANS_SIGNATURE_SECRET_KEY",
                "IP_HASH_SECRET",
                "VENIX_API_KEY",
                "API_KEY",
            )
        }
        with patch.dict(os.environ, fields):
            self.assertFalse(set(fields) & child_environment().keys())
        cfg = Config(ip_secret=SALT)
        with self.assertRaises(SetupError):
            await check_accounts(cfg)
        base = replace(
            cfg,
            supabase_public="sb_publishable_test",
            supabase_secret="sb_secret_test",
            supabase_url="https://test.supabase.co",
        )
        bad = replace(
            base, midtrans_signature="test", midtrans_server="Mid-server-test"
        )
        self.assertFalse(Accounts(bad).payments_enabled)
        with (
            patch.object(
                Accounts,
                "supabase",
                AsyncMock(
                    side_effect=[
                        {"external": {"email": True}, "mailer_autoconfirm": False},
                        {"version": 1},
                    ]
                ),
            ),
            patch("payments.Payments.midtrans", new_callable=AsyncMock) as midtrans,
        ):
            await check_accounts(bad, probe=True)
            midtrans.assert_not_awaited()
