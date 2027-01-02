"""One-command Linux entry point and first-run Cloudflare provisioning."""

import base64
import getpass
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
import warnings
from dataclasses import replace
from http.client import HTTPException
from urllib.parse import urlencode

if __name__ == "__main__" and sys.version_info < (3, 10):
    sys.exit("Diperlukan Python 3.10 atau lebih baru.")

from config import (
    DEFAULT_HOSTNAME,
    DEFAULT_TUNNEL,
    LEGACY_HOSTNAME,
    LEGACY_TUNNEL,
    PREVIOUS_DEDICATED,
    ROOT,
    Config,
    SetupError,
)

RUNTIME = ROOT / ".runtime"
CLOUDFLARE = "https://api.cloudflare.com/client/v4"
UUID = r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}"
TAG = r"[a-f0-9]{32}"
USER_VERIFY = "/user/tokens/verify"
TOKEN_PAGE = "https://dash.cloudflare.com/?to=/:account/settings/profile/api-tokens"
TUNNEL_PAGE = "https://dash.cloudflare.com/?to=/:account/tunnels"
TOKEN_HELP = (
    "Tempel nilai rahasia lengkap dari Copy setelah Create token (User API Token cfut_…). "
    "Jika sudah tertutup dan belum disalin, buat token baru."
)


class TokenError(SetupError):
    """An operator can correct the input before any Cloudflare write."""


def api_secret(value):
    token = re.sub(
        r"^(?:Authorization:\s*)?Bearer\s+", "", value.strip(), flags=re.IGNORECASE
    )
    if re.fullmatch(TAG, token, re.IGNORECASE):
        raise TokenError("Yang ditempel tampak seperti ID Cloudflare. " + TOKEN_HELP)
    if token.startswith("cfk_"):
        raise TokenError("Jangan pakai Global API Key. " + TOKEN_HELP)
    if token.startswith("eyJ") and len(token) > 100:
        raise TokenError(
            "Untuk Tunnel Token gunakan TUNNEL_TOKEN atau tempel di prompt terminal. "
            "Pastikan tunnel hanya meneruskan trafik ke API ini."
        )
    # Old user and account tokens have no prefix. Do not drop the prefix of
    # current credentials or try to distinguish old tokens by their contents.
    if token.startswith(("cfut_", "cfat_")):
        valid = re.fullmatch(r"[A-Za-z0-9._~-]{40,507}", token[5:])
    else:
        valid = re.fullmatch(r"[A-Za-z0-9_-]{40}", token)
    if not valid:
        raise TokenError("Format Cloudflare API Token tidak sesuai. " + TOKEN_HELP)
    return token


def error_codes(payload):
    """Only copy numeric codes. Cloudflare messages can echo user input."""
    errors = payload.get("errors") if isinstance(payload, dict) else None
    codes = []
    for _ in range(4):
        if not isinstance(errors, list):
            break
        nested = []
        for error in errors[:8]:
            if not isinstance(error, dict):
                continue
            code = error.get("code")
            if type(code) is int and 0 < code < 100_000_000 and code not in codes:
                codes.append(code)
            chain = error.get("error_chain")
            if isinstance(chain, list):
                nested.extend(chain[:8])
        errors = nested
    return codes[:8]


def api_failure(method, path, status, payload):
    # Never include raw URLs, request headers, or the provider's free-form text.
    step, hint = {
        ("GET", "verify"): (
            "memeriksa User API Token",
            "Periksa nilai dan masa berlaku User API Token. Izin DNS belum diperiksa.",
        ),
        ("GET", "zones"): (
            "mencari zona",
            "Periksa izin Zone Read dan cakupan zona domain.",
        ),
        ("GET", "dns_records"): (
            "membaca DNS",
            "Periksa izin DNS Edit pada zona domain.",
        ),
        ("POST", "dns_records"): (
            "membuat CNAME",
            "Periksa DNS Edit dan record lama di DNS → Records.",
        ),
        ("GET", "cfd_tunnel"): (
            "mencari Named Tunnel",
            "Periksa Cloudflare Tunnel Edit pada akun domain.",
        ),
        ("POST", "cfd_tunnel"): (
            "membuat Named Tunnel",
            "Periksa Cloudflare Tunnel Edit dan nama tunnel.",
        ),
        ("GET", "configurations"): (
            "membaca rute tunnel",
            "Periksa pengelolaan tunnel di dashboard Cloudflare.",
        ),
        ("PUT", "configurations"): (
            "menyimpan rute tunnel",
            "Periksa izin Cloudflare Tunnel Edit dan rute hostname.",
        ),
        ("GET", "token"): (
            "mengambil Tunnel Token",
            "Periksa Cloudflare Tunnel Edit pada akun domain.",
        ),
    }.get(
        (method, path.rsplit("/", 1)[-1]),
        (
            "membaca tunnel tujuan CNAME",
            "Periksa apakah CNAME menuju tunnel aktif di akun ini dan izin Cloudflare Tunnel Edit tersedia.",
        ),
    )
    codes = error_codes(payload)
    label = f"Cloudflare HTTP {status}" if status else "Cloudflare menolak permintaan"
    if codes:
        label += " · CF " + "/".join(map(str, codes))
    failure = SetupError
    if status == 429:
        hint = "Batas permintaan tercapai. Coba lagi nanti."
    elif status and status >= 500:
        hint = "Layanan Cloudflare sedang bermasalah. Coba lagi nanti."
    elif status == 403 and not (isinstance(payload, dict) and "errors" in payload):
        hint = (
            "Respons 403 tidak memuat rincian API Cloudflare. "
            "Periksa akses jaringan server ke api.cloudflare.com. Jangan tambah izin token."
        )
    elif 6111 in codes or status == 401 or (path == USER_VERIFY and 1000 in codes):
        hint = "Kredensial ditolak. " + TOKEN_HELP
        if method == "GET" and path in (USER_VERIFY, "/zones"):
            failure = TokenError
    elif 6003 in codes:
        hint = "Cloudflare menolak header permintaan. Periksa format API Token."
    elif status == 403 and path != USER_VERIFY:
        hint += (
            " Cek akun pemilik domain dan Client IP address filtering untuk IP keluar server. "
            "Jangan pilih semua izin."
        )
    elif path.endswith("/dns_records") and any(
        c in codes for c in (81053, 81057, 81058)
    ):
        hint = "Record DNS bentrok. Periksa DNS → Records sebelum mengubah record yang ada."
    return failure(f"{label} saat {step}. {hint}")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The provisioning token must never follow a redirect.
        return None


class Cloudflare:
    """Small, fixed-origin API client. Only the connector token survives setup."""

    def __init__(self, token):
        self._token = api_secret(token)
        self._http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )

    def request(self, method, path, body=None, **query):
        url = CLOUDFLARE + path
        if query:
            url += "?" + urlencode(query)
        headers = {
            "Authorization": "Bearer " + self._token,
            "Accept": "application/json",
            "User-Agent": "Venix-API/1.0",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            url,
            method=method,
            headers=headers,
            data=json.dumps(body).encode() if body is not None else None,
        )
        try:
            with self._http.open(req, timeout=20) as response:
                data = json.loads(response.read(2 * 1024 * 1024))
        except urllib.error.HTTPError as exc:
            with exc:
                try:
                    error = json.loads(exc.read(65536))
                except (OSError, HTTPException, ValueError, RecursionError):
                    error = None
            raise api_failure(method, path, exc.code, error) from None
        except (OSError, HTTPException, ValueError, RecursionError):
            raise SetupError(
                "Tidak dapat membaca API Cloudflare. Periksa internet dan coba lagi."
            ) from None
        if (
            not isinstance(data, dict)
            or data.get("success") is not True
            or "result" not in data
        ):
            raise api_failure(method, path, None, data)
        result = data["result"]
        if isinstance(result, list):
            page = data.get("result_info") or {}
            if not isinstance(page, dict) or page.get(
                "total_count", len(result)
            ) != len(result):
                raise SetupError(
                    "Hasil Cloudflare tidak lengkap. Periksa DNS dan nama tunnel."
                )
        return result

    def find(self, path, **params):
        items = self.request("GET", path, **params)
        if (
            not isinstance(items, list)
            or len(items) > 1
            or any(not isinstance(i, dict) for i in items)
        ):
            raise SetupError(
                "Ada beberapa hasil atau format tidak dikenal. Periksa Cloudflare."
            )
        return items[0] if items else None

    def provision(self, config: Config):
        check_destination(config)
        host = config.hostname
        zone_name = host.split(".", 1)[1]
        # This endpoint is specific to user tokens. Account/legacy tokens
        # instead prove access with the scoped read of the zone itself.
        if self._token.startswith("cfut_"):
            info = self.request("GET", USER_VERIFY)
            if not isinstance(info, dict) or info.get("status") != "active":
                raise TokenError(
                    "User API Token belum aktif, sudah kedaluwarsa, atau dinonaktifkan. "
                    + TOKEN_HELP
                )
            print("User API Token aktif.", flush=True)
        print(f"Memeriksa zona {zone_name} dan DNS {host}…", flush=True)
        zone = self.find("/zones", name=zone_name)
        if not zone or zone.get("name") != zone_name:
            raise SetupError(
                f"Zona {zone_name} tidak terlihat. Periksa akun, izin Zone Read dan cakupan token untuk {zone_name}."
            )
        if zone.get("status") != "active":
            raise SetupError(
                f"Zona {zone_name} belum aktif di Cloudflare. Periksa status zona dan nameserver."
            )
        zone_id = checked_id(zone, "id", TAG)
        account = checked_id(zone.get("account"), "id", TAG)
        records = f"/zones/{zone_id}/dns_records"
        tunnels = f"/accounts/{account}/cfd_tunnel"
        record = self.find(records, name=host)
        if record is not None:
            target = str(record.get("content", "")).rstrip(".").lower()
            match = re.fullmatch(rf"({UUID})\.cfargotunnel\.com", target)
            if (
                record.get("name") != host
                or record.get("type") != "CNAME"
                or not match
                or record.get("proxied") is not True
            ):
                raise SetupError(
                    f"DNS {host} sudah dipakai atau belum Proxied. Periksa DNS → Records. "
                    "Hanya CNAME Proxied ke <ID>.cfargotunnel.com yang dapat dipakai otomatis. DNS dibiarkan utuh."
                )
            existing_id = match[1]
            existing = self.request("GET", f"{tunnels}/{existing_id}")
            if checked_id(existing, "id", UUID) != existing_id:
                raise SetupError("Target DNS tidak cocok dengan tunnel di akun ini.")
        else:
            existing = self.find(tunnels, name=config.tunnel_name, is_deleted="false")
            if existing is not None and existing.get("name") != config.tunnel_name:
                raise SetupError("Nama tunnel tidak cocok. Periksa TUNNEL_NAME.")

        if existing is None:
            print(
                f"Membuat Named Tunnel {config.tunnel_name} untuk {host}…", flush=True
            )
            tunnel = self.request(
                "POST",
                tunnels,
                {"name": config.tunnel_name, "config_src": "cloudflare"},
            )
        else:
            tunnel = existing
        tunnel_id = checked_id(tunnel, "id", UUID)
        if tunnel.get("account_tag", account) != account:
            raise SetupError("Tunnel dan zona berada di akun Cloudflare yang berbeda.")
        # Existing installations may still use the dedicated connector created
        # before the rename. Reuse it only for an exact, already-routed match.
        previous = (
            record is not None
            and host == DEFAULT_HOSTNAME
            and config.tunnel_name == DEFAULT_TUNNEL
            and tunnel.get("name") == PREVIOUS_DEDICATED
        )
        if (
            host == DEFAULT_HOSTNAME
            and tunnel.get("name") != config.tunnel_name
            and not previous
        ):
            raise SetupError(
                f"Tunnel untuk {host} tidak cocok dengan {config.tunnel_name}. "
                "Periksa DNS dan nama tunnel khusus Venix. Tidak ada rute lama yang diganti."
            )
        if tunnel.get("deleted_at"):
            raise SetupError(
                f"Tunnel untuk {host} sudah dihapus. Periksa target CNAME di DNS → Records."
            )
        source = tunnel.get("config_src")
        if source == "local" or (
            source is None and tunnel.get("remote_config") is False
        ):
            raise SetupError(
                f"Tunnel untuk {host} dikelola lewat berkas lokal. Gunakan tunnel khusus Venix "
                "yang dikelola Cloudflare. Konfigurasi tunnel lama dibiarkan utuh."
            )
        endpoint = f"{tunnels}/{tunnel_id}"
        settings = {}
        if existing is not None:
            current = self.request("GET", endpoint + "/configurations")
            if not isinstance(current, dict) or not isinstance(
                current.get("config"), dict
            ):
                raise SetupError(
                    "Konfigurasi tunnel belum tersedia. Periksa di Networking → Tunnels."
                )
            if (
                current.get("tunnel_id", tunnel_id) != tunnel_id
                or current.get("account_id", account) != account
            ):
                raise SetupError(
                    "Konfigurasi tunnel tidak cocok dengan ID tunnel atau akun."
                )
            # The detail endpoint can omit config_src. remote_config is deprecated.
            # The configuration endpoint also declares which side owns the routes.
            owner = current.get("source") or source
            if owner != "cloudflare" and not (
                owner is None and tunnel.get("remote_config") is True
            ):
                raise SetupError(
                    "Tidak bisa memastikan bahwa rute tunnel dikelola oleh Cloudflare. "
                    "Periksa pengelolaannya di Networking → Tunnels."
                )
            settings = current["config"]
        update = route_config(settings, config)
        if previous and update is not None:
            raise SetupError(
                "Periksa rute konektor khusus yang lama. Tidak ada perubahan DNS."
            )
        if existing is not None:
            print(f"Menggunakan Named Tunnel yang sudah ada untuk {host}.", flush=True)
        token = tunnel.get("token") or self.request("GET", endpoint + "/token")
        check_token(token, account=account, tunnel_id=tunnel_id)
        if update is not None:
            self.request("PUT", endpoint + "/configurations", {"config": update})
        if record is None:
            # POST is create-only. Never replace an old record or a concurrent change.
            self.request(
                "POST",
                records,
                {
                    "type": "CNAME",
                    "name": host,
                    "content": tunnel_id + ".cfargotunnel.com",
                    "proxied": True,
                },
            )
        print(
            f"Rute Cloudflare siap · {config.public_url} → {config.local_url}",
            flush=True,
        )
        return token


def check_destination(config: Config):
    """Never reattach the previous shared application tunnel after an upgrade."""
    if config.hostname == LEGACY_HOSTNAME or (
        config.hostname == DEFAULT_HOSTNAME
        and config.tunnel_name.lower() == LEGACY_TUNNEL
    ):
        raise SetupError(
            f"Tunnel lama dipakai aplikasi lain. Gunakan TUNNEL_HOSTNAME={DEFAULT_HOSTNAME}, "
            f"TUNNEL_NAME={DEFAULT_TUNNEL}, dan kosongkan TUNNEL_TOKEN lama di .env atau lingkungan."
        )


def checked_id(item, field, pattern):
    value = item.get(field) if isinstance(item, dict) else None
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise SetupError("Cloudflare tidak mengembalikan ID yang valid.")
    return value


def route_config(settings, config):
    """Only configure an empty dedicated tunnel. Never replace existing services."""
    rules = settings.get("ingress", [])
    fallback = {"service": "http_status:404"}
    if not isinstance(rules, list) or any(not isinstance(r, dict) for r in rules):
        raise SetupError("Format ingress tunnel tidak valid.")
    if (
        rules
        and rules[-1].get("service") == "http_status:404"
        and not rules[-1].get("hostname")
        and not rules[-1].get("path")
    ):
        fallback = rules[-1]
        rules = rules[:-1]
    if not rules:
        route = {
            "hostname": config.hostname,
            "service": config.local_url,
            "originRequest": {},
        }
        return {**settings, "ingress": [route, fallback]}
    if (
        len(rules) != 1
        or rules[0].get("hostname") != config.hostname
        or rules[0].get("path")
    ):
        raise SetupError(
            "Tunnel memiliki rute lain. Gunakan tunnel khusus untuk API ini. Rute yang ada dibiarkan utuh."
        )
    if rules[0].get("service") not in (
        config.local_url,
        f"http://localhost:{config.port}",
    ):
        raise SetupError(
            f"Rute {config.hostname} mengarah ke layanan lain. Periksa target {config.local_url} di Networking → Tunnels."
        )
    return None


def check_token(token, *, account=None, tunnel_id=None):
    # cloudflared's connector token is a base64 JSON envelope. Catch accidentally
    # pasted API tokens, install commands or a mismatched connector before caching.
    try:
        if not isinstance(token, str) or not 32 <= len(token) <= 16384:
            raise ValueError
        fields = json.loads(base64.b64decode(token, validate=True))
        if (
            not isinstance(fields, dict)
            or not re.fullmatch(TAG, fields.get("a", ""))
            or not re.fullmatch(UUID, fields.get("t", ""))
            or not isinstance(fields.get("s"), str)
            or not fields["s"]
            or (account is not None and fields["a"] != account)
            or (tunnel_id is not None and fields["t"] != tunnel_id)
        ):
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        raise SetupError(
            "Tunnel Token salah atau tidak cocok. Salin token konektor saja. Untuk memperbarui cache jalankan python server.py --setup."
        ) from None


def ask_secret(prompt):
    if not sys.stdin.isatty():
        raise SetupError(
            "Buka terminal privat server atau atur CLOUDFLARE_API_TOKEN / TUNNEL_TOKEN di secret lingkungan."
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            return getpass.getpass(prompt).strip()
    except (EOFError, getpass.GetPassWarning):
        raise SetupError(
            "Terminal tidak mendukung input rahasia. Gunakan terminal privat server."
        ) from None


def prompt_connector(config):
    print(
        f"Jika tunnel khusus sudah memiliki rute {config.hostname} → {config.local_url}, "
        f"salin Tunnel Token (eyJ…) dari Overview → Tunnel token di {TUNNEL_PAGE}\n"
        f"Untuk mengatur rute dan DNS otomatis, gunakan User API Token (cfut_…) dari {TOKEN_PAGE}\n"
        "Cukup Cloudflare Tunnel Edit pada akun domain, Zone Read dan DNS Edit pada zona domain.\n"
        "Jika tab Routes memuat aplikasi lain, jangan jalankan token tunnel itu di notebook.",
        flush=True,
    )
    for attempt in range(3):
        value = ask_secret("Tunnel Token atau Cloudflare API Token (tersembunyi): ")
        try:
            if value and not (value.startswith("eyJ") and len(value) > 100):
                return Cloudflare(value).provision(config)
            if not value:
                value = ask_secret("Tunnel Token (tersembunyi): ")
            try:
                check_token(value)
            except SetupError:
                raise TokenError(
                    "Tunnel Token tidak valid. Salin token lengkap dari Overview → Tunnel token."
                ) from None
            print(
                "Menggunakan Tunnel Token. DNS dan rute Cloudflare tidak diubah.",
                flush=True,
            )
            return value
        except TokenError as exc:
            if attempt == 2:
                raise
            print(f"{exc} Coba lagi atau tekan Ctrl+C untuk berhenti.", flush=True)


def prepare_tunnel(config: Config, *, renew=False):
    if config.tunnel_mode == "quick":
        if renew:
            raise SetupError("Gunakan TUNNEL_MODE=named untuk menyiapkan domain tetap.")
        return config
    check_destination(config)
    print(f"Named Tunnel · {config.public_url} → {config.local_url}", flush=True)
    path = RUNTIME / f"{config.hostname}-{config.port}.token"
    if config.tunnel_token:
        check_token(config.tunnel_token)
        print(
            "TUNNEL_TOKEN tersedia. Menggunakan rute yang sudah dikonfigurasi di Cloudflare."
        )
        return config
    if path.exists() and not renew:
        if path.is_symlink() or not path.is_file():
            raise SetupError("Berkas token tunnel tidak valid.")
        if os.name == "posix" and path.stat().st_mode & 0o077:
            raise SetupError(f"Batasi akses berkas token dengan chmod 600 {path}.")
        try:
            token = path.read_text(encoding="ascii").strip()
        except UnicodeError:
            raise SetupError(
                "Cache token rusak. Jalankan python server.py --setup."
            ) from None
        check_token(token)
        return replace(config, tunnel_token=token)

    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if api_token:
        token = Cloudflare(api_token).provision(config)
    else:
        token = prompt_connector(config)
    RUNTIME.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        temp = os.path.join(tmp, "connector")
        with os.fdopen(
            os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
            "w",
            encoding="ascii",
        ) as fh:
            fh.write(token)
        os.replace(temp, path)
    print(
        "Tunnel Token disimpan di .runtime untuk startup berikutnya. Cloudflare API Token tidak disimpan."
    )
    return replace(config, tunnel_token=token)


if __name__ == "__main__":
    from launch import cli

    commands = {"--setup": "tunnel-setup", "--check-accounts": "accounts-check"}
    args = sys.argv[1:]
    cli(
        [commands[args[0]]]
        if len(args) == 1 and args[0] in commands
        else ["server", *args]
    )
