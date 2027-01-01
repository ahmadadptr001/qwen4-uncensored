"""One-command ModelScope entry point and first-run Cloudflare provisioning."""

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
from urllib.parse import urlencode

if __name__ == "__main__" and sys.version_info < (3, 10):
    sys.exit("Diperlukan Python 3.10 atau lebih baru.")

from config import ROOT, Config, SetupError

RUNTIME = ROOT / ".runtime"
CLOUDFLARE = "https://api.cloudflare.com/client/v4"
UUID = r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}"
TAG = r"[a-f0-9]{32}"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The provisioning token must never follow a redirect.
        return None


class Cloudflare:
    """Small, fixed-origin API client. Only the connector token survives setup."""

    def __init__(self, token):
        if not re.fullmatch(r"[A-Za-z0-9._~-]{20,512}", token):
            raise SetupError(
                "Gunakan Cloudflare API Token, tanpa awalan Bearer atau perintah shell."
            )
        self._token = token
        self._http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )

    def request(self, method, path, body=None, **query):
        url = CLOUDFLARE + path
        if query:
            url += "?" + urlencode(query)
        req = urllib.request.Request(
            url,
            method=method,
            headers={
                "Authorization": "Bearer " + self._token,
                "Content-Type": "application/json",
            },
            data=json.dumps(body).encode() if body is not None else None,
        )
        try:
            with self._http.open(req, timeout=20) as response:
                data = json.loads(response.read(2 * 1024 * 1024))
        except urllib.error.HTTPError as exc:
            exc.close()
            hint = {
                400: "Periksa konfigurasi, nama tunnel, dan konflik DNS.",
                401: "Periksa Cloudflare API Token.",
                403: "Periksa izin Zone Read, DNS Edit dan Cloudflare Tunnel Edit.",
                404: "Tunnel atau konfigurasi tidak ditemukan. Periksa target CNAME di Cloudflare.",
                409: "Ada konflik pada DNS atau tunnel. Periksa dashboard Cloudflare.",
                429: "Batas permintaan tercapai. Coba lagi nanti.",
            }.get(exc.code, "Periksa layanan Cloudflare dan coba kembali.")
            raise SetupError(f"Cloudflare HTTP {exc.code}. {hint}") from None
        except (OSError, ValueError, RecursionError):
            raise SetupError(
                "Tidak dapat membaca API Cloudflare. Periksa internet dan coba lagi."
            ) from None
        if (
            not isinstance(data, dict)
            or data.get("success") is not True
            or "result" not in data
        ):
            raise SetupError(
                "Operasi Cloudflare gagal. Periksa izin dan konfigurasi akun."
            )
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
        host = config.hostname
        zone_name = host.split(".", 1)[1]
        zone = self.find("/zones", name=zone_name)
        if not zone or zone.get("name") != zone_name or zone.get("status") != "active":
            raise SetupError(
                f"Zona {zone_name} belum aktif atau tidak dapat diakses oleh token."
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
            if (
                tunnel.get("deleted_at")
                or tunnel.get("config_src") == "local"
                or (
                    tunnel.get("config_src") != "cloudflare"
                    and tunnel.get("remote_config") is not True
                )
            ):
                raise SetupError(
                    "Diperlukan tunnel aktif atau siap pakai yang dikelola di dashboard Cloudflare."
                )
            print(f"Menggunakan Named Tunnel yang sudah ada untuk {host}.", flush=True)
        tunnel_id = checked_id(tunnel, "id", UUID)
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
            if current.get("tunnel_id", tunnel_id) != tunnel_id:
                raise SetupError(
                    "Konfigurasi tunnel tidak sesuai dengan ID yang diminta."
                )
            settings = current["config"]
        update = route_config(settings, config)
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
            "Buka terminal privat ModelScope atau atur CLOUDFLARE_API_TOKEN / TUNNEL_TOKEN di secret lingkungan."
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            return getpass.getpass(prompt).strip()
    except (EOFError, getpass.GetPassWarning):
        raise SetupError(
            "Terminal tidak mendukung input rahasia. Gunakan terminal privat ModelScope."
        ) from None


def prepare_tunnel(config: Config, *, renew=False):
    if config.tunnel_mode == "quick":
        if renew:
            raise SetupError("Gunakan TUNNEL_MODE=named untuk menyiapkan domain tetap.")
        return config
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
    if not api_token:
        print(
            "Penyiapan satu kali. Buka https://dash.cloudflare.com/profile/api-tokens\n"
            "Buat token terbatas untuk akun dan zona ini dengan izin Cloudflare Tunnel Edit, Zone Read, DNS Edit.\n"
            "Tekan Enter tanpa mengisi bila sudah memiliki Tunnel Token dan rute yang benar.",
            flush=True,
        )
        api_token = ask_secret("Cloudflare API Token (tersembunyi): ")
    if api_token:
        token = Cloudflare(api_token).provision(config)
    else:
        token = ask_secret(
            "Tunnel Token dari konektor yang sudah dikonfigurasi (tersembunyi): "
        )
        check_token(token)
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

    cli(["tunnel-setup"] if sys.argv[1:] == ["--setup"] else ["server", *sys.argv[1:]])
