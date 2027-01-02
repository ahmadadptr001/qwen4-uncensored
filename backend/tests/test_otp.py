"""Signup OTP lifecycle against the real HTTP client and a local mail double."""

import json
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import aiohttp
from accounts import Accounts, check_accounts
from aiohttp import web
from aiohttp.test_utils import TestServer
from config import Config, SetupError

from tests.fake_engine import start_stack
from tests.test_accounts import ACCESS, REFRESH, SESSION, USER, StubAccounts

ADDRESS = "user@example.test"
FORM = {"email": ADDRESS, "password": "pass-test-user"}
REGISTER = "/v1/auth/register"
VERIFY = "/v1/auth/verify"
RESEND = "/v1/auth/resend"


class SignupConfirmation(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = await start_stack(access_type=StubAccounts)
        self.addAsyncCleanup(self.stack.engine.close)
        self.addAsyncCleanup(self.stack.api.close)
        self.access = self.stack.access
        self.http = aiohttp.ClientSession(base_url=str(self.stack.api.make_url("/")))
        self.addAsyncCleanup(self.http.close)

    async def post(self, path, data, status):
        async with self.http.post(path, json=data) as r:
            self.assertEqual(r.status, status, path)
            self.assertIn("no-store", r.headers["Cache-Control"])
            result = await r.json()
            if status != 200:
                self.assertNotIn(ACCESS, str(result))
                self.assertNotIn(REFRESH, str(result))
                self.assertNotIn(ADDRESS, str(result))
            if status == 429:
                self.assertEqual(r.headers.get("Retry-After"), "60")
            return result

    async def test_signup_waits_for_the_matching_mailbox_and_one_time_code(self):
        answer = await self.post(
            REGISTER, {**FORM, "email": " USER@EXAMPLE.TEST "}, 202
        )
        self.assertEqual(answer, {"confirmation_required": True, "resend_after": 60})
        self.assertEqual(self.access.email_sent, 1)
        self.assertFalse(self.access.confirmed)
        self.assertNotIn(ADDRESS, str(self.access.attempts))
        await self.post("/v1/auth/login", FORM, 403)
        async with self.http.post(
            "/v1/keys", json={"name": "pending"}, headers=SESSION
        ) as r:
            self.assertEqual(r.status, 401)
        self.assertEqual(self.access.records, {})
        await self.post(VERIFY, {"email": "other@example.test", "code": "073926"}, 422)
        await self.post(VERIFY, {"email": ADDRESS, "code": "013926"}, 422)
        ok = await self.post(VERIFY, {"email": ADDRESS, "code": "073926"}, 200)
        self.assertEqual(ok["access_token"], ACCESS)
        self.assertNotIn("user", ok)
        await self.post(VERIFY, {"email": ADDRESS, "code": "073926"}, 422)
        async with self.http.post(
            "/v1/keys", json={"name": "ok"}, headers=SESSION
        ) as r:
            self.assertEqual(r.status, 201)

    async def test_mail_cooldown_and_resend_invalidates_old_code(self):
        await self.post(REGISTER, FORM, 202)
        await self.post(RESEND, {"email": ADDRESS.upper()}, 429)
        await self.post(REGISTER, FORM, 429)
        self.assertEqual(self.access.email_sent, 1)
        for key in list(self.access.attempts):
            if key[-1] == "signup_mail":
                self.access.attempts[key] = (self.access.attempts[key][0] - 61, 1)
        await self.post(RESEND, {"email": ADDRESS}, 202)
        self.assertEqual(self.access.email_sent, 2)
        await self.post(VERIFY, {"email": ADDRESS, "code": "073926"}, 422)
        await self.post(VERIFY, {"email": ADDRESS, "code": "98706135"}, 200)

    async def test_never_leak_a_session_if_autoconfirm_enabled(self):
        self.access.autoconfirm = True
        await self.post(REGISTER, FORM, 503)
        await self.post(RESEND, {"email": ADDRESS}, 503)
        self.assertEqual(self.access.email_sent, 0)
        self.access.supabase = AsyncMock(
            side_effect=[
                {"mailer_autoconfirm": False, "external": {"email": True}},
                {"access_token": ACCESS, "refresh_token": REFRESH},
            ]
        )
        await self.post(REGISTER, FORM, 503)

    async def test_confirmation_requires_numeric_string_no_caller_control_of_type(self):
        for wrong in (73926, True, None, "１２３４５６", "12345", "1234AB", "4" * 65):
            await self.post(VERIFY, {"email": ADDRESS, "code": wrong}, 400)
        await self.post(
            VERIFY, {"email": ADDRESS, "code": "123456", "type": "recovery"}, 400
        )
        await self.post(RESEND, {"email": ADDRESS, "type": "magiclink"}, 400)
        await self.post(RESEND, {"email": "bad"}, 400)
        self.assertEqual(self.access.email_sent, 0)

    async def test_verify_attempt_throttle_does_not_stop_existing_login(self):
        for _ in range(5):
            await self.post(VERIFY, {"email": ADDRESS, "code": "091246"}, 422)
        await self.post(VERIFY, {"email": ADDRESS.upper(), "code": "091246"}, 429)
        await self.post("/v1/auth/login", FORM, 200)

    async def test_email_and_confirmation_bound_to_verified_account(self):
        for user, expected in [
            (None, 401),
            ({"id": USER, "email": ADDRESS, "email_confirmed_at": None}, 403),
            (
                {
                    "id": USER,
                    "email": "another@example.test",
                    "email_confirmed_at": "date",
                },
                401,
            ),
            (
                {
                    "id": USER,
                    "email": ADDRESS,
                    "email_confirmed_at": "date",
                    "is_anonymous": True,
                },
                401,
            ),
        ]:
            self.access.supabase = AsyncMock(
                return_value={
                    "user": user,
                    "access_token": ACCESS,
                    "refresh_token": REFRESH,
                }
            )
            await self.post(VERIFY, {"email": ADDRESS, "code": "073926"}, expected)

    async def test_account_check_reports_unavailable_signup_without_sending_mail(self):
        cfg = replace(
            Config(ip_secret="s" * 36),
            supabase_url="https://test.supabase.co",
            supabase_public="public",
            supabase_secret="private",
        )
        for settings in (
            {"mailer_autoconfirm": True},
            {"mailer_autoconfirm": False, "disable_signup": True},
            {},
        ):
            with (
                patch.object(
                    Accounts, "supabase", AsyncMock(return_value=settings)
                ) as api,
                self.assertRaises(SetupError),
            ):
                await check_accounts(cfg, probe=True)
            api.assert_awaited_once_with("GET", "/auth/v1/settings")

    async def test_actual_auth_http_paths_keys_and_errors(self):
        seen = []

        async def upstream(req):
            data = await req.json() if req.method == "POST" else {}
            seen.append(
                (
                    req.method,
                    req.path_qs,
                    data,
                    req.headers.get("apikey"),
                    req.headers.get("Authorization"),
                )
            )
            if req.path == "/auth/v1/settings":
                return web.json_response(
                    {"external": {"email": True}, "mailer_autoconfirm": False}
                )
            if req.path in ("/auth/v1/signup", "/auth/v1/resend"):
                return web.json_response({})
            if req.path == "/auth/v1/verify":
                return web.json_response(
                    {"error_code": "otp_expired", "msg": "internal details 012345"},
                    status=403,
                )
            return web.json_response(
                {"error_code": "email_not_confirmed", "msg": "internal details"},
                status=400,
            )

        app = web.Application()
        app.router.add_route("*", "/{rest:.*}", upstream)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.access.config = replace(
            self.access.config,
            supabase_url=str(server.make_url("/")).rstrip("/"),
            supabase_public="sb_publishable_unit",
            supabase_secret="sb_secret_unit",
        )
        self.access.supabase = Accounts.supabase.__get__(self.access)
        await self.post(REGISTER, FORM, 202)
        data = await self.post(VERIFY, {"email": ADDRESS, "code": "012345"}, 422)
        self.assertNotIn("internal", json.dumps(data))
        self.assertNotIn("012345", json.dumps(data))
        await self.post("/v1/auth/login", FORM, 403)
        await self.post(RESEND, {"email": "other@example.test"}, 202)
        self.assertEqual(seen[1][1:3], ("/auth/v1/signup", FORM))
        self.assertEqual(
            seen[2][1:3],
            (
                "/auth/v1/verify",
                {"email": ADDRESS, "token": "012345", "type": "signup"},
            ),
        )
        self.assertEqual(
            seen[-1][1:3],
            ("/auth/v1/resend", {"email": "other@example.test", "type": "signup"}),
        )
        self.assertTrue(all(row[3:] == ("sb_publishable_unit", None) for row in seen))
