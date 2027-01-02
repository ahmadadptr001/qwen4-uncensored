"""Offline tests for the hosted checkout and verified reconciliation."""

import hashlib
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import aiohttp
from accounts import PRICE, WEBHOOK, Accounts, ApiError, check_accounts
from config import Config, SetupError
from payments import Payments, verify_notification, verify_status

from tests.fake_engine import start_stack
from tests.test_accounts import GUEST, SESSION, StubAccounts

ORDER = "qw-" + "a" * 32
SIGNATURE = "notification-fixture"
SERVER = "SB-Mid-server-" + "fixture"
CFG = Config(ip_secret="s" * 48, midtrans_server=SERVER, midtrans_signature=SIGNATURE)
STATUS = {
    "order_id": ORDER,
    "transaction_id": "transaction-one",
    "status_code": "200",
    "gross_amount": "10000.00",
    "currency": "IDR",
    "fraud_status": "accept",
    "transaction_status": "settlement",
}


def signed(**changes):
    value = {**STATUS, **changes}
    raw = "".join(value[field] for field in ("order_id", "status_code", "gross_amount"))
    value["signature_key"] = hashlib.sha512((raw + SIGNATURE).encode()).hexdigest()
    return value


class PaymentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = await start_stack(
            access_type=StubAccounts,
            midtrans_server=SERVER,
            midtrans_signature=SIGNATURE,
        )
        self.addAsyncCleanup(self.stack.engine.close)
        self.addAsyncCleanup(self.stack.api.close)
        self.http = aiohttp.ClientSession(base_url=str(self.stack.api.make_url("/")))
        self.addAsyncCleanup(self.http.close)
        self.calls = self.stack.access.calls

    async def post(self, path, status, body, headers=None):
        async with self.http.post(path, headers=headers, json=body) as result:
            self.assertEqual(result.status, status)
            parsed = await result.json()
            for secret in (SIGNATURE, SERVER):
                self.assertNotIn(secret, str(parsed))
            return parsed

    def test_separate_keys_and_strict_amount(self):
        self.assertEqual(verify_notification(signed(), SIGNATURE), ORDER)
        bad = [
            {**signed(), "gross_amount": "10000"},
            {**signed(), "signature_key": "0" * 128},
            {**signed(), "order_id": None},
            signed(order_id="../bad"),
            signed(currency="USD"),
            signed(gross_amount="10000.01"),
            signed(gross_amount="9000"),
            signed(gross_amount="1e4"),
        ]
        for value in bad:
            with self.assertRaises(ApiError):
                verify_notification(value, SIGNATURE)
        with self.assertRaises(ApiError):
            verify_notification(signed(), SERVER)

    def test_credited_only_on_verified_acceptance(self):
        for state in ("settlement", "capture"):
            self.assertEqual(
                verify_status(ORDER, dict(STATUS, transaction_status=state))["status"],
                "paid",
            )
        for fields in (
            {"status_code": "201"},
            {"fraud_status": "challenge"},
            {"fraud_status": None},
            {"transaction_status": "pending"},
        ):
            self.assertEqual(
                verify_status(ORDER, {**STATUS, **fields})["status"], "pending"
            )
        for fields in (
            {"transaction_id": None},
            {"currency": "USD"},
            {"gross_amount": "10001"},
            {"order_id": "wrong"},
            {"transaction_status": "partial_refund", "refund_amount": "11000"},
        ):
            with self.assertRaises(ApiError):
                verify_status(ORDER, {**STATUS, **fields})
        self.assertEqual(
            verify_status(ORDER, dict(STATUS, transaction_status="chargeback"))[
                "refund"
            ],
            PRICE,
        )
        self.assertEqual(
            verify_status(
                ORDER,
                dict(
                    STATUS, transaction_status="partial_refund", refund_amount="2000.00"
                ),
            )["refund"],
            2000,
        )

    async def test_webhook_cannot_choose_status_or_credit(self):
        with patch.object(Payments, "midtrans", new_callable=AsyncMock) as get:
            await self.post(WEBHOOK, 403, {**signed(), "signature_key": "b" * 128})
            await self.post(WEBHOOK, 400, signed(gross_amount="10.00"))
            get.assert_not_awaited()
            get.return_value = None
            await self.post(WEBHOOK, 503, signed())
            get.return_value = dict(STATUS, order_id="bogus")
            await self.post(WEBHOOK, 400, signed())
            self.assertEqual(self.calls, [])
            get.return_value = dict(STATUS, transaction_status="pending")
            self.assertEqual(await self.post(WEBHOOK, 200, signed()), {"ok": True})
            self.assertEqual(self.calls[-1][1]["status"], "pending")
            get.return_value = STATUS
            await self.post(WEBHOOK, 200, signed(transaction_status="pending"))
            self.assertEqual(
                self.calls[-1],
                (
                    "payment",
                    {
                        "env": "sandbox",
                        "id": ORDER,
                        "transaction": STATUS["transaction_id"],
                        "amount": PRICE,
                        "status": "paid",
                        "refund": 0,
                    },
                ),
            )
            get.assert_awaited_with(ORDER)

    async def test_checkout_is_session_only_and_uses_fixed_package(self):
        checkout = "https://app.sandbox.midtrans.com/snap/v4/redirection/demo"
        with patch.object(Payments, "midtrans", new_callable=AsyncMock) as mid:
            await self.post("/v1/payments", 401, {}, GUEST)
            await self.post(
                "/v1/payments", 400, {"amount": 1, "tokens": 100000000}, SESSION
            )
            await self.post("/v1/payments", 400, {"request_id": "bad"}, SESSION)
            mid.assert_not_awaited()
            mid.return_value = {"redirect_url": checkout}
            req = str(uuid4())
            created = await self.post("/v1/payments", 201, {"request_id": req}, SESSION)
            self.assertEqual(created["checkout"], checkout)
            self.assertEqual(self.calls[-2][1]["request"], req)
            mid.assert_awaited_once_with(created["id"], create=True)
            mid.return_value = {
                "redirect_url": "https://app.sandbox.midtrans.com.invalid/snap/x"
            }
            await self.post("/v1/payments", 502, {}, SESSION)
            self.assertEqual(self.calls[-1][1]["action"], "failed")
            mid.return_value = STATUS
            result = await self.post(f"/v1/payments/{ORDER}/refresh", 200, {}, SESSION)
            self.assertEqual(result, {"id": ORDER, "status": "paid"})
            self.assertEqual(self.calls[-2][1]["action"], "get")

    async def test_no_network_when_config_incomplete_or_wrong_environment(self):
        for cfg in (
            replace(CFG, midtrans_env="production"),
            replace(CFG, midtrans_server=""),
            replace(CFG, midtrans_signature=""),
            replace(CFG, midtrans_signature=SERVER),
        ):
            access = Accounts(cfg)
            self.assertFalse(access.payments_enabled)
            with self.assertRaises(ApiError) as raised:
                await Payments(access).midtrans(ORDER, create=True)
            self.assertEqual(raised.exception.status, 503)

    async def test_probe_only_reads_sandbox_and_never_charges(self):
        cfg = replace(
            CFG,
            supabase_url="https://test.supabase.co",
            supabase_public="public",
            supabase_secret="private",
        )
        for environment in ("sandbox", "production"):
            ready = (
                cfg
                if environment == "sandbox"
                else replace(cfg, midtrans_env="production", midtrans_server=SERVER[3:])
            )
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
                patch.object(Payments, "midtrans", AsyncMock(return_value=None)) as mid,
            ):
                await check_accounts(ready, probe=True)
                if environment == "sandbox":
                    mid.assert_awaited_once()
                    self.assertRegex(mid.await_args.args[0], r"^qw-[0-9a-f]{32}$")
                    self.assertFalse(mid.await_args.kwargs.get("create"))
                else:
                    mid.assert_not_awaited()
        with (
            patch.object(
                Accounts,
                "supabase",
                AsyncMock(
                    side_effect=[
                        {"external": {"email": True}, "mailer_autoconfirm": False},
                        {"version": 0},
                    ]
                ),
            ),
            self.assertRaises(SetupError),
        ):
            await check_accounts(cfg)

    async def test_api_host_headers_and_checkout_detail(self):
        for env, server, domain in (
            ("sandbox", SERVER, "sandbox.midtrans.com"),
            ("production", SERVER[3:], "midtrans.com"),
        ):
            acc = Accounts(replace(CFG, midtrans_env=env, midtrans_server=server))
            with patch("aiohttp.ClientSession") as mock:
                acc.session = mock.return_value
                response = acc.session.request.return_value.__aenter__.return_value
                response.status = 201
                response.json = AsyncMock(return_value={"redirect_url": "dummy"})
                await Payments(acc).midtrans(ORDER, create=True)
                sent = acc.session.request.call_args
                self.assertEqual(
                    sent.args, ("POST", f"https://app.{domain}/snap/v1/transactions")
                )
                self.assertFalse(sent.kwargs["allow_redirects"])
                self.assertEqual(
                    sent.kwargs["headers"]["Authorization"],
                    aiohttp.encode_basic_auth(server),
                )
                self.assertEqual(
                    sent.kwargs["json"]["transaction_details"],
                    {"order_id": ORDER, "gross_amount": 10000},
                )
                response.status = 404
                self.assertIsNone(await Payments(acc).midtrans(ORDER))
                self.assertEqual(
                    acc.session.request.call_args.args,
                    ("GET", f"https://api.{domain}/v2/{ORDER}/status"),
                )
                response.status = 401
                with self.assertRaises(ApiError):
                    await Payments(acc).midtrans(ORDER)
