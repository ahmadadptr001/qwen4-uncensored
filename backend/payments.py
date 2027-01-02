"""Hosted Snap checkout and verified payment notifications. No card data here."""

import asyncio
import hashlib
import hmac
import re
from uuid import uuid4

import aiohttp
from accounts import PRICE, WEBHOOK, identifier, read_body
from aiohttp import web
from chat import ApiError

ORDER = re.compile(r"qw-[0-9a-f]{32}")
REVERSE = ("refund", "chargeback", "partial_refund", "partial_chargeback")


def rupiah(raw):
    value = str(raw)
    if not re.fullmatch(r"[0-9]{1,10}(?:\.0{1,2})?", value):
        raise ApiError(400, "Nominal tidak valid.")
    return int(value.partition(".")[0])


def verify_notification(data, secret):
    fields = [
        data.get(k)
        for k in ("order_id", "status_code", "gross_amount", "signature_key")
    ]
    if not secret or not all(isinstance(x, str) for x in fields):
        raise ApiError(403, "Notifikasi tidak sah.")
    order, code, total, signature = fields
    if (
        not ORDER.fullmatch(order)
        or not re.fullmatch(r"[0-9]{3}", code)
        or not re.fullmatch(r"[a-fA-F0-9]{128}", signature)
    ):
        raise ApiError(403, "Notifikasi tidak sah.")
    expected = hashlib.sha512((order + code + total + secret).encode()).hexdigest()
    if not hmac.compare_digest(signature.lower(), expected):
        raise ApiError(403, "Tanda tangan Midtrans tidak cocok.")
    if rupiah(total) != PRICE or data.get("currency", "IDR") != "IDR":
        raise ApiError(400, "Nominal atau mata uang tidak sesuai.")
    return order


def verify_status(order, data):
    """Never use the browser, a redirect or the webhook status to grant tokens."""
    tx = data.get("transaction_id")
    if (
        data.get("order_id") != order
        or not isinstance(tx, str)
        or not re.fullmatch(r"[\w-]{1,128}", tx)
        or rupiah(data.get("gross_amount")) != PRICE
        or data.get("currency") != "IDR"
    ):
        raise ApiError(400, "Referensi pembayaran tidak sesuai.")
    state = data.get("transaction_status")
    refund = 0
    if state in ("settlement", "capture"):
        if (
            str(data.get("status_code")) != "200"
            or data.get("fraud_status") != "accept"
        ):
            state = "pending"
        else:
            state = "paid"
    elif state in REVERSE:
        refund = (
            PRICE
            if state in ("refund", "chargeback")
            else rupiah(data.get("refund_amount"))
        )
        if not 0 < refund <= PRICE:
            raise ApiError(400, "Jumlah pengembalian dana tidak sesuai.")
    elif state not in ("expire", "cancel", "deny"):
        state = "pending"
    return {"transaction": tx, "status": state, "amount": PRICE, "refund": refund}


class Payments:
    def __init__(self, access):
        self.accounts = access
        self.cfg = access.config
        self.env = access.environment
        self.domain = (
            "sandbox.midtrans.com" if self.env == "sandbox" else "midtrans.com"
        )

    def enabled(self):
        if not self.accounts.payments_enabled:
            raise ApiError(503, "Pembayaran belum diaktifkan.")

    async def midtrans(self, order, *, create=False):
        self.enabled()
        url = f"https://api.{self.domain}/v2/{order}/status"
        data = None
        if create:
            url = f"https://app.{self.domain}/snap/v1/transactions"
            data = {
                "transaction_details": {"order_id": order, "gross_amount": PRICE},
                "item_details": [
                    {
                        "id": "venix-1m",
                        "price": PRICE,
                        "quantity": 1,
                        "name": "Venix Uncensored - 1 juta token",
                    }
                ],
                "credit_card": {"secure": True},
            }
        try:
            async with self.accounts.session.request(
                "POST" if create else "GET",
                url,
                json=data,
                headers={
                    "Accept": "application/json",
                    "Authorization": aiohttp.encode_basic_auth(
                        self.cfg.midtrans_server
                    ),
                },
                timeout=aiohttp.ClientTimeout(total=12 if create else 7),
                allow_redirects=False,
            ) as response:
                if response.status == 404 and not create:
                    return None
                if response.status not in (200, 201):
                    raise ApiError(502, "Midtrans belum dapat memproses transaksi.")
                result = await response.json(content_type=None)
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ValueError,
            RecursionError,
        ) as exc:
            raise ApiError(
                502, "Midtrans belum dapat dihubungi. Cek riwayat pembayaran."
            ) from exc
        if not isinstance(result, dict):
            raise ApiError(502, "Respons Midtrans tidak valid.")
        if not create and str(result.get("status_code")) == "404":
            return None  # Snap has not received a payment method yet.
        return result

    async def orders(self, request):
        identity = self.accounts.require_session(request)
        await self.accounts.summary(identity)
        ctx = {"user": identity.user, "env": self.env}
        if request.method != "POST":
            return web.json_response(
                await self.accounts.rpc("order", **ctx, action="list")
            )
        self.enabled()
        body = await read_body(request, {"request_id"})
        request_id = identifier(body.get("request_id") or uuid4())
        order = "qw-" + uuid4().hex
        item = await self.accounts.rpc(
            "order", **ctx, action="create", id=order, request=request_id
        )
        if item["id"] != order:
            return web.json_response(item)
        try:
            snap = await self.midtrans(order, create=True)
            checkout = snap.get("redirect_url")
            if not isinstance(checkout, str) or not checkout.startswith(
                f"https://app.{self.domain}/snap/"
            ):
                raise ApiError(502, "URL pembayaran tidak valid.")
        except ApiError:
            await self.accounts.rpc("order", **ctx, action="failed", id=order)
            raise
        attached = await self.accounts.rpc(
            "order", **ctx, action="attach", id=order, url=checkout
        )
        return web.json_response(attached, status=201)

    async def reconcile(self, order):
        state = await self.midtrans(order)
        if state is None:
            return None
        return await self.accounts.rpc(
            "payment", env=self.env, id=order, **verify_status(order, state)
        )

    async def refresh(self, request):
        identity = self.accounts.require_session(request)
        self.accounts.throttle(identity.user, "payments", 20)
        order = request.match_info["id"]
        if not ORDER.fullmatch(order):
            raise ApiError(404, "Transaksi tidak ditemukan.")
        previous = await self.accounts.rpc(
            "order", env=self.env, user=identity.user, action="get", id=order
        )
        updated = await self.reconcile(order)
        return web.json_response(
            {"id": order, "status": (updated or previous)["status"]}
        )

    async def webhook(self, request):
        self.enabled()
        order = verify_notification(
            await read_body(request, limit=65536), self.cfg.midtrans_signature
        )
        if await self.reconcile(order) is None:
            raise ApiError(503, "Status Midtrans belum tersedia.")
        return web.json_response({"ok": True})

    def routes(self):
        return [
            web.get("/v1/payments", self.orders),
            web.post("/v1/payments", self.orders),
            web.post("/v1/payments/{id}/refresh", self.refresh),
            web.post(WEBHOOK, self.webhook),
        ]
