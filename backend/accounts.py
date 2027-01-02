"""Supabase Auth, personal API keys and role-checked account operations."""

import asyncio
import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from uuid import UUID

import aiohttp
from aiohttp import web
from chat import ApiError
from config import Config, SetupError

TRIAL = 6_000
PACKAGE = 1_000_000
PRICE = 10_000
WEBHOOK = "/v1/payments/midtrans/webhook"
AUTH_ROUTES = (
    "/v1/auth/register",
    "/v1/auth/login",
    "/v1/auth/refresh",
    "/v1/auth/verify",
    "/v1/auth/resend",
)
GUEST_ROUTES = {
    "/v1/account",
    "/v1/quota",
    "/v1/status",
    "/v1/models",
    "/v1/chat/completions",
    "/v1/chat/stream",
    "/v1/chat/completions/input_tokens",
    "/v1/opencode.json",
}
KEY_PREFIX = "sk-venix-"
RPC_ERRORS = {
    "auth": (401, "Sesi kedaluwarsa atau kunci sudah dicabut."),
    "forbidden": (403, "Akses ditolak."),
    "missing": (404, "Data tidak ditemukan."),
    "invalid": (400, "Permintaan tidak valid."),
    "key_limit": (409, "Maksimal sepuluh kunci aktif. Cabut salah satu kunci."),
    "order_limit": (429, "Terlalu banyak transaksi. Coba lagi nanti."),
}


@dataclass(frozen=True)
class Identity:
    user: str | None
    ip: str
    kind: str


IDENTITY = web.RequestKey("identity", Identity)


def identifier(value):
    try:
        return str(UUID(str(value)))
    except ValueError as exc:
        raise ApiError(400, "ID tidak valid.") from exc


async def read_body(request, fields=None, *, limit=16384):
    if request.content_type != "application/json":
        raise ApiError(415, "Gunakan Content-Type application/json.")
    if (request.content_length or 0) > limit:
        raise ApiError(413, "Body terlalu besar.")
    raw = bytearray()
    async for piece in request.content.iter_chunked(8192):
        raw.extend(piece)
        if len(raw) > limit:
            raise ApiError(413, "Body terlalu besar.")
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ApiError(400, "JSON tidak valid.") from exc
    if not isinstance(obj, dict) or (fields is not None and set(obj) - set(fields)):
        raise ApiError(400, "Kolom permintaan tidak valid.")
    return obj


def client_hash(request, config: Config):
    """The origin listens on loopback only. Never use client X-Forwarded-For."""
    try:
        peer = ipaddress.ip_address(request.remote)
        host = request.host.partition(":")[0].lower()
        if peer.is_loopback and (
            host == config.hostname
            or (config.tunnel_mode == "quick" and host.endswith(".trycloudflare.com"))
        ):
            addresses = request.headers.getall("CF-Connecting-IP", [])
            if len(addresses) != 1:
                raise ValueError
            peer = ipaddress.ip_address(addresses[0])
        if isinstance(peer, ipaddress.IPv6Address) and peer.ipv4_mapped:
            peer = peer.ipv4_mapped
    except (ValueError, TypeError) as exc:
        raise ApiError(400, "Alamat klien tidak dapat diverifikasi.") from exc
    return hmac.new(config.ip_secret.encode(), peer.packed, hashlib.sha256).hexdigest()


def key_hash(raw):
    return hashlib.sha256(raw.encode()).hexdigest()


def signup_issue(settings):
    if settings.get("mailer_autoconfirm") is not False:
        return "Aktifkan Confirm email di pengaturan Auth Supabase agar kode pendaftaran wajib diverifikasi."
    if settings.get("disable_signup"):
        return "Pendaftaran pengguna baru belum aktif di pengaturan Auth Supabase."
    external = settings.get("external")
    if not isinstance(external, dict) or external.get("email") is not True:
        return "Aktifkan Email di Authentication → Providers Supabase."
    return ""


class Accounts:
    def __init__(self, config):
        self.config = config
        self.environment = config.midtrans_env
        self.session: aiohttp.ClientSession
        self.attempts = OrderedDict()

    @property
    def payment_issue(self):
        cfg = self.config
        if not cfg.midtrans_server and not cfg.midtrans_signature:
            return "kunci belum diatur."
        if not cfg.midtrans_server or not cfg.midtrans_signature:
            return "isi MIDTRANS_SERVER_KEY dan MIDTRANS_SIGNATURE_SECRET_KEY bersama."
        prefix = "SB-Mid-server-" if self.environment == "sandbox" else "Mid-server-"
        if not cfg.midtrans_server.startswith(prefix):
            return "MIDTRANS_SERVER_KEY tidak cocok dengan MIDTRANS_ENV. Gunakan kedua kunci dari lingkungan yang sama."
        if cfg.midtrans_server == cfg.midtrans_signature:
            return "gunakan Signature Secret Key terpisah dari Server Key."
        return ""

    @property
    def payments_enabled(self):
        return not self.payment_issue

    def throttle(self, ip, action, limit=15):
        key = (ip, action)
        now = time.monotonic()
        start, n = self.attempts.pop(key, (now, 0))
        if now - start >= 60:
            start, n = now, 0
        self.attempts[key] = (start, n + 1)
        if len(self.attempts) > 10000:
            self.attempts.popitem(last=False)
        if n >= limit:
            raise ApiError(429, "Terlalu banyak percobaan. Tunggu satu menit.")

    async def supabase(self, method, path, data=None, *, private=False, token=None):
        cfg = self.config
        key = cfg.supabase_secret if private else cfg.supabase_public
        if not key or not cfg.supabase_url:
            raise ApiError(503, "Layanan akun belum tersedia.")
        headers = {"apikey": key, "Accept": "application/json"}
        # sb_secret_ and sb_publishable_ keys belong only in apikey.
        if token or key.startswith("eyJ"):
            headers["Authorization"] = "Bearer " + (token or key)
        try:
            async with self.session.request(
                method,
                cfg.supabase_url + path,
                headers=headers,
                json=data,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=12),
            ) as response:
                status = response.status
                if status == 204:
                    return {}
                value = await response.json(content_type=None)
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ValueError,
            RecursionError,
        ) as exc:
            raise ApiError(503, "Layanan akun tidak dapat dihubungi.") from exc
        if not 200 <= status < 300:
            if status == 429:
                raise ApiError(429, "Batas percobaan tercapai. Tunggu sebentar.")
            if private:
                raise ApiError(
                    503,
                    "Data akun belum dapat diproses. Coba lagi nanti.",
                )
            if status in (400, 401, 403, 422):
                reason = value.get("error_code") if isinstance(value, dict) else None
                if path.endswith("/verify"):
                    raise ApiError(
                        422, "Kode salah atau sudah kedaluwarsa. Periksa email terbaru."
                    )
                if path.endswith("/resend"):
                    raise ApiError(
                        400, "Permintaan kode belum berhasil. Periksa alamat email."
                    )
                if "grant_type=password" in path and reason == "email_not_confirmed":
                    raise ApiError(403, "Verifikasi email sebelum masuk.")
                if path.endswith("/signup"):
                    raise ApiError(
                        400,
                        "Pendaftaran gagal. Periksa email dan ketentuan kata sandi.",
                    )
                if "grant_type=password" in path:
                    raise ApiError(
                        401,
                        "Email atau kata sandi salah, atau email belum dikonfirmasi.",
                    )
                raise ApiError(401, "Sesi sudah berakhir. Silakan masuk kembali.")
            raise ApiError(503, "Layanan akun tidak tersedia.")
        if not isinstance(value, dict):
            raise ApiError(503, "Respons layanan akun tidak valid.")
        return value

    async def rpc(self, procedure, **fields):
        result = await self.supabase(
            "POST",
            "/rest/v1/rpc/qwen_" + procedure,
            {"p_" + k: v for k, v in fields.items()},
            private=True,
        )
        problem = result.get("error")
        if problem == "quota":
            available = int(result["available"])
            prompt = int(result["input"])
            raise ApiError(
                402,
                f"Sisa {available:,} token. Masukan memerlukan {prompt:,} token. Persingkat pesan atau masuk dan isi ulang.".replace(
                    ",", "."
                ),
            )
        if problem:
            raise ApiError(*RPC_ERRORS.get(problem, (503, "Layanan akun bermasalah.")))
        return result

    async def authenticate(self, request):
        address = client_hash(request, self.config)
        auth = request.headers.getall("Authorization", [])
        if (
            not auth
            and request.headers.get("X-Qwen-Guest") == "1"
            and request.path in GUEST_ROUTES
        ):
            return Identity(None, address, "guest")
        if len(auth) != 1 or not re.fullmatch(
            r"Bearer [A-Za-z0-9._~-]{20,8192}", auth[0]
        ):
            raise ApiError(401, "Gunakan Bearer token dari akun.")
        token = auth[0][7:]
        # Existing personal keys remain usable only when their stored digest matches.
        if re.fullmatch(r"sk-[a-z0-9]{2,20}-[A-Za-z0-9_-]{48}", token):
            data = await self.rpc("key_owner", digest=key_hash(token))
            return Identity(identifier(data["user_id"]), address, "key")
        if token.count(".") != 2:
            raise ApiError(401, "API key tidak valid.")
        # Validate the JWT against Auth. Never trust a decoded claim or
        # user-editable metadata to assign a role.
        profile = await self.supabase("GET", "/auth/v1/user", token=token)
        if (
            not profile.get("email_confirmed_at")
            or not profile.get("id")
            or profile.get("is_anonymous")
        ):
            raise ApiError(401, "Konfirmasikan alamat email terlebih dahulu.")
        return Identity(identifier(profile["id"]), address, "session")

    async def auth(self, request):
        path = request.path
        address = client_hash(request, self.config)
        self.throttle(address, "auth")
        if path == "/v1/auth/logout":
            self.require_session(request)
            await self.supabase(
                "POST",
                "/auth/v1/logout?scope=local",
                token=request.headers["Authorization"][7:],
            )
            return web.json_response({"ok": True})

        email = None
        if path == "/v1/auth/refresh":
            data = await read_body(request, {"refresh_token"})
            refresh = data.get("refresh_token")
            if not isinstance(refresh, str) or not 6 <= len(refresh) <= 4096:
                raise ApiError(400, "Token sesi tidak valid.")
            endpoint = "/auth/v1/token?grant_type=refresh_token"
        else:
            action = path.rsplit("/", 1)[-1]
            fields = {"verify": {"email", "code"}, "resend": {"email"}}.get(
                action, {"email", "password"}
            )
            data = await read_body(request, fields)
            raw_email = data.get("email")
            if (
                not isinstance(raw_email, str)
                or len(raw_email) > 254
                or not raw_email.isprintable()
                or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", raw_email.strip())
            ):
                raise ApiError(400, "Alamat email tidak valid.")
            email = raw_email.strip().lower()
            # Limit delivery and guesses across different IPs without retaining email addresses.
            mailbox = hmac.new(
                self.config.ip_secret.encode(), b"otp:" + email.encode(), hashlib.sha256
            ).hexdigest()
            if action in ("register", "login"):
                password = data.get("password")
                if (
                    not isinstance(password, str)
                    or not (8 if action == "register" else 1) <= len(password) <= 256
                ):
                    raise ApiError(400, "Kata sandi tidak valid.")
            if action in ("register", "resend"):
                settings = await self.supabase("GET", "/auth/v1/settings")
                if signup_issue(settings):
                    raise ApiError(
                        503, "Verifikasi email belum tersedia. Coba lagi nanti."
                    )
                self.throttle(mailbox, "signup_mail", 1)
                try:
                    if action == "register":
                        # Supabase sends the Confirm signup email using the project's SMTP.
                        result = await self.supabase(
                            "POST",
                            "/auth/v1/signup",
                            {"email": email, "password": password},
                        )
                    else:
                        result = await self.supabase(
                            "POST",
                            "/auth/v1/resend",
                            {"email": email, "type": "signup"},
                        )
                except ApiError as exc:
                    if exc.status == 400:
                        self.attempts.pop((mailbox, "signup_mail"), None)
                    raise
                # Even after an external settings change, never sign in through signup.
                if (
                    result.get("access_token")
                    or result.get("refresh_token")
                    or result.get("session")
                ):
                    raise ApiError(503, "Konfirmasi email belum aktif.")
                return web.json_response(
                    {"confirmation_required": True, "resend_after": 60}, status=202
                )
            if action == "verify":
                code = data.get("code")
                if not isinstance(code, str) or not re.fullmatch(r"[0-9]{6,64}", code):
                    raise ApiError(400, "Masukkan kode angka dari email.")
                self.throttle(mailbox, "verify_signup", 5)
                # Only signup confirmations may be redeemed here. Recovery and
                # email-change challenges must not be accepted by this route.
                endpoint = "/auth/v1/verify"
                data = {"type": "signup", "email": email, "token": code}
            else:
                endpoint = "/auth/v1/token?grant_type=password"
                data = {"email": email, "password": password}
        result = await self.supabase("POST", endpoint, data)
        if not all(
            isinstance(result.get(k), str) and result[k]
            for k in ("access_token", "refresh_token")
        ):
            raise ApiError(503, "Sesi akun tidak valid.")
        user = result.get("user")
        if not isinstance(user, dict) or not user.get("id") or user.get("is_anonymous"):
            raise ApiError(401, "Sesi akun tidak valid.")
        if not user.get("email_confirmed_at"):
            raise ApiError(403, "Verifikasi email sebelum masuk.")
        if email is not None and (
            not isinstance(user.get("email"), str) or user["email"].lower() != email
        ):
            raise ApiError(401, "Sesi akun tidak cocok.")
        return web.json_response(
            {
                k: result[k]
                for k in ("access_token", "refresh_token", "expires_in")
                if k in result
            }
        )

    @staticmethod
    def require_session(request):
        principal = request[IDENTITY]
        if principal.kind != "session":
            raise ApiError(
                403 if principal.user else 401,
                "Masuk lewat akun untuk mengelola akses.",
            )
        return principal

    async def summary(self, principal):
        profile = await self.rpc(
            "account", user=principal.user, ip=principal.ip, env=self.environment
        )
        return {
            **profile,
            "available": profile["free"] + profile["paid"],
            "trial": TRIAL,
            "recharge": {
                "enabled": self.payments_enabled,
                "price": PRICE,
                "tokens": PACKAGE,
            },
        }

    async def balance(self, principal):
        profile = await self.summary(principal)
        return {
            k: profile[k] for k in ("available", "free", "paid", "trial", "environment")
        }

    async def profile(self, request):
        principal = request[IDENTITY]
        if request.path == "/v1/quota":
            return web.json_response(await self.balance(principal))
        if principal.kind == "key":
            raise ApiError(403, "API key hanya bisa melihat kuota lewat /v1/quota.")
        return web.json_response(await self.summary(principal))

    async def keys(self, request):
        principal = self.require_session(request)
        # Create the verified account row even for clients skipping /v1/account.
        await self.summary(principal)
        if request.method == "POST":
            self.throttle(principal.user, "keys", 10)
            data = await read_body(request, {"name"})
            name = data.get("name", "OpenCode")
            if (
                not isinstance(name, str)
                or not 1 <= len(name.strip()) <= 48
                or not name.isprintable()
            ):
                raise ApiError(400, "Nama kunci harus 1–48 karakter.")
            raw = KEY_PREFIX + secrets.token_urlsafe(36)
            result = await self.rpc(
                "keys",
                user=principal.user,
                action="create",
                name=name.strip(),
                digest=key_hash(raw),
                hint=KEY_PREFIX + "…" + raw[-6:],
            )
            return web.json_response({**result, "key": raw}, status=201)
        if request.method == "DELETE":
            return web.json_response(
                await self.rpc(
                    "keys",
                    user=principal.user,
                    action="revoke",
                    id=identifier(request.match_info["id"]),
                )
            )
        return web.json_response(
            await self.rpc("keys", user=principal.user, action="list")
        )

    async def admin(self, request):
        principal = self.require_session(request)
        options = {}
        offset = request.query.get("offset", "0")
        if not re.fullmatch(r"[0-9]{1,7}", offset):
            raise ApiError(400, "Offset tidak valid.")
        if request.method == "PATCH":
            data = await read_body(request, {"role"})
            if data.get("role") not in ("user", "admin"):
                raise ApiError(400, "Peran tidak valid.")
            options = {
                "target": identifier(request.match_info["id"]),
                "role": data["role"],
            }
        result = await self.rpc(
            "admin",
            user=principal.user,
            env=self.environment,
            offset=int(offset),
            **options,
        )
        return web.json_response(result)

    def routes(self):
        return [
            *(web.post(path, self.auth) for path in (*AUTH_ROUTES, "/v1/auth/logout")),
            web.get("/v1/account", self.profile),
            web.get("/v1/quota", self.profile),
            web.get("/v1/keys", self.keys),
            web.post("/v1/keys", self.keys),
            web.delete("/v1/keys/{id}", self.keys),
            web.get("/v1/admin/users", self.admin),
            web.patch("/v1/admin/users/{id}/role", self.admin),
        ]


async def check_accounts(config, *, probe=False):
    if not (config.supabase_url and config.supabase_public and config.supabase_secret):
        raise SetupError(
            "Lengkapi SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY dan SUPABASE_SECRET_KEY di backend/.env lalu jalankan backend/supabase.sql pada SQL Editor."
        )
    if (
        config.supabase_public == config.supabase_secret
        or config.supabase_public.startswith("sb_secret_")
        or config.supabase_secret.startswith("sb_publishable_")
    ):
        raise SetupError(
            "Periksa Publishable key dan Secret key Supabase. Keduanya harus berbeda."
        )
    access = Accounts(config)
    async with aiohttp.ClientSession(
        trust_env=False, cookie_jar=aiohttp.DummyCookieJar()
    ) as session:
        access.session = session
        try:
            settings = await access.supabase("GET", "/auth/v1/settings")
            issue = signup_issue(settings)
            if issue:
                if probe:
                    raise SetupError(issue)
                print(f"Pendaftaran dinonaktifkan. {issue}")
            else:
                print(
                    "Konfirmasi email aktif · verifikasi OTP wajib untuk pendaftaran."
                )
            if (await access.rpc("version")).get("version") != 1:
                raise SetupError("Perbarui skema dengan backend/supabase.sql.")
        except ApiError as exc:
            raise SetupError(
                f"Pemeriksaan Supabase gagal. {exc} Periksa kedua kunci dan skema supabase.sql."
            ) from exc
        print("Supabase siap · akun dan kuota aktif.")
        if not access.payments_enabled:
            print(f"Isi ulang dinonaktifkan. {access.payment_issue}")
            return
        print(f"Konfigurasi Midtrans {config.midtrans_env} terisi.")
        if probe and config.midtrans_env == "sandbox":
            from payments import Payments

            # Read a fresh, nonexistent order. Do not create a checkout or charge.
            try:
                result = await Payments(access).midtrans("qw-" + secrets.token_hex(16))
            except ApiError as exc:
                raise SetupError(
                    "Cek status Midtrans Sandbox gagal. Periksa Server Key dan jaringan."
                ) from exc
            if result is not None:
                raise SetupError(
                    "Respons tidak sesuai dari Midtrans Sandbox. Periksa Server Key."
                )
            print(
                "Midtrans Sandbox merespons pemeriksaan status. Tidak ada transaksi baru."
            )


if __name__ == "__main__":
    try:
        asyncio.run(check_accounts(Config.load(), probe=True))
    except SetupError as exc:
        raise SystemExit(str(exc)) from None
