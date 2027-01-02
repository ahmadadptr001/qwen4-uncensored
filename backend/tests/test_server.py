"""Offline checks for the Python launcher, tunnel lifetime and copyable settings."""

import asyncio
import base64
import hashlib
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call, patch

import aiohttp
import engine
import launch
import server
import tunnel
from aiohttp import web
from aiohttp.test_utils import TestServer, unused_port
from config import (
    DEFAULT_HOSTNAME,
    DNS_ZONE,
    LEGACY_HOSTNAME,
    LEGACY_TUNNEL,
    PREVIOUS_DEDICATED,
    ROOT,
    Config,
    SetupError,
)

from tests.fake_engine import DEVICE, ENGINE_KEY, GROUP, TEST_KEY, start_stack

CONFIG = Config(ip_secret=TEST_KEY, port=8010, tunnel_mode="quick")
URL = "https://round-leaf-test-case.trycloudflare.com"


ACCOUNT = "a" * 32
ZONE_ID = "b" * 32
ID = "12345678-1234-4000-a000-abcdef123456"
HOST = DEFAULT_HOSTNAME
ZONE = {
    "name": DNS_ZONE,
    "id": ZONE_ID,
    "status": "active",
    "account": {"id": ACCOUNT},
}
RECORD = {
    "type": "CNAME",
    "name": HOST,
    "content": ID + ".cfargotunnel.com",
    "proxied": True,
}
TUNNEL = {"id": ID, "name": "venix", "config_src": "cloudflare"}
ROUTE = {"hostname": HOST, "service": "http://127.0.0.1:8000", "originRequest": {}}
FALLBACK = {"service": "http_status:404"}
RULES = {"ingress": [ROUTE, FALLBACK]}
ADMIN = "mock-scoped-admin-".ljust(40, "x")
USER_API = "cfut_" + ADMIN + "test00"
ACCOUNT_API = "cfat_" + ADMIN + "test00"
TOKEN = base64.b64encode(
    json.dumps({"a": ACCOUNT, "t": ID, "s": "c2VjcmV0"}).encode()
).decode()
NAMED = Config(ip_secret=TEST_KEY, tunnel_token=TOKEN)


class ProvisionTests(unittest.TestCase):
    """Validate provider URLs and writes with fake Cloudflare API replies."""

    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.secret = ADMIN
        self.client = server.Cloudflare(self.secret)
        self.requests = []
        self.data = []
        self.client._http.open = self.handle

    def handle(self, req, timeout):
        self.assertEqual(timeout, 20)
        self.assertTrue(
            req.full_url.startswith("https://api.cloudflare.com/client/v4/")
        )
        self.assertEqual(req.get_header("Authorization"), "Bearer " + self.secret)
        self.assertEqual(req.get_header("Accept"), "application/json")
        self.assertEqual(
            req.get_header("Content-type"),
            "application/json" if req.data is not None else None,
        )
        body = json.loads(req.data) if req.data else None
        self.assertNotIn(ADMIN, str(body))
        self.assertNotIn(TEST_KEY, str(body))
        self.requests.append((req.method, req.full_url.split("/client/v4")[1], body))
        result = self.data.pop(0)
        if isinstance(result, Exception):
            raise result
        return io.BytesIO(json.dumps({"success": True, "result": result}).encode())

    def http_error(self, status, *errors):
        body = {"success": False, "errors": list(errors), "result": None}
        return server.urllib.error.HTTPError(
            "https://invalid",
            status,
            self.secret,
            {},
            io.BytesIO(json.dumps(body).encode()),
        )

    def test_user_token_verified_first_without_misidentifying_account_tokens(self):
        for secret in (USER_API, ACCOUNT_API, ADMIN):
            with (
                self.subTest(prefix=secret[:5]),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.secret = secret
                client = server.Cloudflare("  Authorization: Bearer " + secret + "  ")
                client._http.open = self.handle
                self.requests.clear()
                self.data = [[ZONE], [RECORD], TUNNEL, {"config": RULES}, TOKEN]
                if secret == USER_API:
                    self.data.insert(0, {"status": "active", "id": ACCOUNT})
                self.assertEqual(client.provision(NAMED), TOKEN)
                urls = [req[1] for req in self.requests]
                if secret == USER_API:
                    self.assertEqual(urls.pop(0), "/user/tokens/verify")
                    self.assertIn("User API Token aktif", output.getvalue())
                self.assertEqual(urls[0], f"/zones?name={DNS_ZONE}")
                self.assertNotIn("/user/tokens/verify", urls)
                self.assertNotIn(secret, output.getvalue())

    def test_invalid_input_never_sent_and_hidden_prompt_can_be_corrected(self):
        invalid = [
            ACCOUNT,
            "cfk_" + ADMIN,
            "cfut_incomplete",
            USER_API[:40],
            ACCOUNT_API[:40],
            "Bearer " + ZONE_ID,
            TOKEN,
            ADMIN + "\r\nInjected: " + ADMIN,
            "curl https://example.org/",
            "a" * 25,
        ]
        with patch("server.urllib.request.build_opener") as opener:
            for value in invalid:
                with self.assertRaises(server.TokenError) as caught:
                    server.Cloudflare(value)
                self.assertNotIn(value, str(caught.exception))
            opener.assert_not_called()
        with (
            patch("server.ask_secret", side_effect=[ACCOUNT, "", TOKEN]) as ask,
            redirect_stdout(io.StringIO()) as log,
        ):
            self.assertEqual(server.prompt_connector(NAMED), TOKEN)
        self.assertEqual(ask.call_count, 3)
        self.assertIn("ID Cloudflare", log.getvalue())
        self.assertNotIn(ACCOUNT, log.getvalue())
        self.assertNotIn(TOKEN, log.getvalue())

    def test_nested_400_diagnosed_without_printing_provider_input_and_retry_succeeds(
        self,
    ):
        self.secret = USER_API
        error = self.http_error(
            400,
            {
                "code": 6003,
                "message": USER_API,
                "error_chain": [
                    {"code": 6111, "message": "Bearer " + TOKEN},
                    {"code": TEST_KEY, "message": ACCOUNT},
                ],
            },
        )
        self.data = [
            error,
            {"status": "active"},
            [ZONE],
            [RECORD],
            TUNNEL,
            {"config": RULES},
            TOKEN,
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("server.RUNTIME", Path(directory)),
            patch("server.ask_secret", side_effect=[USER_API, USER_API]) as ask,
            patch("server.urllib.request.build_opener", return_value=self.client._http),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(
                server.prepare_tunnel(Config(ip_secret=TEST_KEY)).tunnel_token, TOKEN
            )
            self.assertEqual(next(Path(directory).iterdir()).read_text(), TOKEN)
        self.assertTrue(error.closed)
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(
            [r[1] for r in self.requests][:3],
            [
                "/user/tokens/verify",
                "/user/tokens/verify",
                f"/zones?name={DNS_ZONE}",
            ],
        )
        self.assertTrue(all(r[0] == "GET" for r in self.requests))
        self.assertIn(
            "HTTP 400 · CF 6003/6111 saat memeriksa User API Token", output.getvalue()
        )
        for secret in (USER_API, TOKEN, TEST_KEY, ACCOUNT):
            self.assertNotIn(secret, output.getvalue())

    def test_revoked_expired_and_invalid_user_tokens_cannot_reach_dns(self):
        self.secret = USER_API
        client = server.Cloudflare(self.secret)
        client._http.open = self.handle
        for result in (
            {"status": "disabled"},
            {"status": "expired"},
            self.http_error(400, {"code": 1000}),
        ):
            self.data = [result]
            with self.assertRaises(server.TokenError):
                client.provision(NAMED)
        self.assertEqual(self.requests, [("GET", "/user/tokens/verify", None)] * 3)

    def test_early_400_distinguishes_zone_dns_and_tunnel_without_retrying_writes(self):
        for preceding, step in [
            ([], "mencari zona"),
            ([[ZONE]], "membaca DNS"),
            ([[ZONE], [RECORD]], "membaca tunnel tujuan CNAME"),
            ([[ZONE], []], "mencari Named Tunnel"),
            ([[ZONE], [], []], "membuat Named Tunnel"),
            ([[ZONE], [RECORD], TUNNEL], "membaca rute tunnel"),
            ([[ZONE], [RECORD], TUNNEL, {"config": RULES}], "mengambil Tunnel Token"),
            ([[ZONE], [], [], {**TUNNEL, "token": TOKEN}], "menyimpan rute tunnel"),
            ([[ZONE], [], [], {**TUNNEL, "token": TOKEN}, {}], "membuat CNAME"),
        ]:
            self.data = [
                *preceding,
                self.http_error(400, {"code": 1234, "message": ADMIN}),
            ]
            with (
                self.subTest(step=step),
                patch("server.Cloudflare", return_value=self.client),
                patch("server.ask_secret", return_value=ADMIN) as ask,
                self.assertRaises(SetupError) as caught,
            ):
                server.prompt_connector(NAMED)
            ask.assert_called_once()
            self.assertIn("HTTP 400 · CF 1234 saat " + step, str(caught.exception))
            self.assertNotIn(ADMIN, str(caught.exception))
            self.assertNotIn(ACCOUNT, str(caught.exception))

    def test_error_payload_is_bounded_even_when_not_json(self):
        secret = ("<html>" + ADMIN + "</html>").encode() * 2000
        response = io.BytesIO(secret)
        error = server.urllib.error.HTTPError(
            "https://invalid", 400, ADMIN, {}, response
        )
        self.data = [error]
        with (
            patch.object(response, "read", wraps=response.read) as read,
            self.assertRaises(SetupError) as caught,
        ):
            self.client.provision(NAMED)
        read.assert_called_once_with(65536)
        self.assertIn("HTTP 400 saat mencari zona", str(caught.exception))
        self.assertNotIn(ADMIN, str(caught.exception))
        self.assertTrue(response.closed)

    def test_403_after_verification_distinguishes_authorization_from_non_api_page(self):
        self.secret = USER_API
        client = server.Cloudflare(USER_API)
        client._http.open = self.handle
        for previous, problem, stage, hint in (
            (
                [],
                self.http_error(403, {"code": 10000}),
                "memeriksa User API Token",
                "masa berlaku",
            ),
            (
                [{"status": "active"}],
                self.http_error(403, {"code": 10000}),
                "mencari zona",
                "Zone Read",
            ),
            (
                [{"status": "active"}, [ZONE]],
                self.http_error(403, {"code": 10000}),
                "membaca DNS",
                "DNS Edit",
            ),
            (
                [{"status": "active"}, [ZONE], [RECORD]],
                self.http_error(403, {"code": 10000}),
                "membaca tunnel tujuan CNAME",
                "Cloudflare Tunnel Edit",
            ),
            (
                [],
                server.urllib.error.HTTPError(
                    "https://invalid",
                    403,
                    USER_API,
                    {},
                    io.BytesIO(("<html>" + USER_API + "</html>").encode()),
                ),
                "memeriksa User API Token",
                "akses jaringan",
            ),
        ):
            self.requests.clear()
            self.data = [*previous, problem]
            with (
                self.subTest(stage=stage, hint=hint),
                self.assertRaises(SetupError) as caught,
            ):
                client.provision(NAMED)
            msg = str(caught.exception)
            self.assertIn("HTTP 403", msg)
            self.assertIn(stage, msg)
            self.assertIn(hint, msg)
            self.assertNotIn(USER_API, msg)
            self.assertEqual("Client IP address filtering" in msg, bool(previous))
            self.assertTrue(all(r[0] == "GET" for r in self.requests))

    def test_connector_pasted_at_first_prompt_uses_no_management_api(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("server.RUNTIME", Path(directory)),
            patch("server.ask_secret", return_value=TOKEN) as ask,
            patch("server.Cloudflare") as admin,
            redirect_stdout(io.StringIO()) as output,
        ):
            config = Config(ip_secret=TEST_KEY)
            self.assertEqual(server.prepare_tunnel(config), NAMED)
            self.assertEqual(server.prepare_tunnel(config), NAMED)
            ask.assert_called_once()
            admin.assert_not_called()
            self.assertNotIn(TOKEN, output.getvalue())
            self.assertIn("DNS dan rute Cloudflare tidak diubah", output.getvalue())

    def test_shared_tunnel_with_three_apps_is_not_attached_or_modified(self):
        routes = [
            {"hostname": "example.org", "service": "http://localhost:3000"},
            {"hostname": "www.example.org", "service": "http://localhost:3000"},
            ROUTE,
            FALLBACK,
        ]
        self.secret = USER_API
        self.data = [
            {"status": "active"},
            [ZONE],
            [RECORD],
            {**TUNNEL, "status": "down"},
            {"config": {"ingress": routes}},
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("server.RUNTIME", Path(directory)),
            patch("server.ask_secret", return_value=USER_API) as ask,
            patch("server.urllib.request.build_opener", return_value=self.client._http),
        ):
            with self.assertRaisesRegex(SetupError, "rute lain"):
                server.prepare_tunnel(Config(ip_secret=TEST_KEY))
            ask.assert_called_once()
            self.assertFalse(list(Path(directory).iterdir()))
        self.assertTrue(all(r[0] == "GET" for r in self.requests))
        self.assertTrue(self.requests[-1][1].endswith("/configurations"))
        self.assertFalse(any(r[1].endswith("/token") for r in self.requests))

    def test_malformed_connector_can_be_corrected_without_using_management_api(self):
        with (
            patch("server.ask_secret", side_effect=[TOKEN[:-8], TOKEN]) as ask,
            patch("server.Cloudflare") as admin,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(server.prompt_connector(NAMED), TOKEN)
            self.assertEqual(ask.call_count, 2)
            admin.assert_not_called()
            self.assertNotIn(TOKEN[:-8], output.getvalue())

    def test_repeated_bad_secret_stops_without_cache_or_provider_writes(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("server.RUNTIME", Path(directory)),
            patch("server.ask_secret", return_value=ZONE_ID) as ask,
            patch("server.urllib.request.build_opener") as opener,
        ):
            with self.assertRaises(server.TokenError):
                server.prepare_tunnel(Config(ip_secret=TEST_KEY))
            self.assertEqual(ask.call_count, 3)
            opener.assert_not_called()
            self.assertFalse(list(Path(directory).iterdir()))

    def test_existing_dedicated_dns_tunnel_reused_without_writes(self):
        self.data = [
            [ZONE],
            [RECORD],
            TUNNEL,
            {"config": RULES, "tunnel_id": ID},
            TOKEN,
        ]
        with redirect_stdout(io.StringIO()) as output:
            token = self.client.provision(Config(ip_secret=TEST_KEY))
        self.assertNotIn(ADMIN, output.getvalue())
        self.assertNotIn(TOKEN, output.getvalue())
        self.assertEqual(token, TOKEN)
        base = f"/accounts/{ACCOUNT}/cfd_tunnel/{ID}"
        expected = [
            f"/zones?name={DNS_ZONE}",
            f"/zones/{ZONE_ID}/dns_records?name={HOST}",
            base,
            base + "/configurations",
            base + "/token",
        ]
        self.assertEqual(self.requests, [("GET", path, None) for path in expected])

    def test_creates_tunnel_route_and_dns_only_when_missing(self):
        self.data = [
            [ZONE],
            [],
            [],
            {**TUNNEL, "name": "venix", "token": TOKEN},
            {},
            RECORD,
        ]
        self.assertEqual(self.client.provision(Config(ip_secret=TEST_KEY)), TOKEN)
        tunnels = f"/accounts/{ACCOUNT}/cfd_tunnel"
        self.assertEqual(
            self.requests[2:],
            [
                ("GET", tunnels + "?name=venix&is_deleted=false", None),
                ("POST", tunnels, {"name": "venix", "config_src": "cloudflare"}),
                ("PUT", tunnels + "/" + ID + "/configurations", {"config": RULES}),
                ("POST", f"/zones/{ZONE_ID}/dns_records", RECORD),
            ],
        )

    def test_legacy_config_provisions_only_ai_and_reuses_its_own_cache(self):
        self.secret = USER_API
        self.data = [
            {"status": "active"},
            [ZONE],
            [],
            [],
            {
                "id": ID,
                "name": "venix",
                "account_tag": ACCOUNT,
                "remote_config": True,
                "token": TOKEN,
            },
            {"config": RULES},
            RECORD,
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / ".runtime"
            runtime.mkdir()
            old_cache = runtime / f"{LEGACY_HOSTNAME}-8000.token"
            old_cache.write_text("untouched-old-connector")
            env = root / ".env"
            old = f"API_KEY={TEST_KEY}\nTUNNEL_MODE=named\nTUNNEL_HOSTNAME={LEGACY_HOSTNAME}\nTUNNEL_NAME=venix\nTUNNEL_TOKEN=\nCONTEXT_SIZE=65536\n"
            env.write_text(old)
            with (
                patch("server.RUNTIME", runtime),
                patch("server.ask_secret", return_value=USER_API) as prompt,
                patch(
                    "server.urllib.request.build_opener", return_value=self.client._http
                ),
                redirect_stderr(io.StringIO()) as log,
            ):
                config = server.prepare_tunnel(Config.load(root))
                self.assertEqual(config, server.prepare_tunnel(Config.load(root)))
            prompt.assert_called_once()
            self.assertNotEqual(config.ip_secret, TEST_KEY)
            self.assertEqual(config.public_url, f"https://{HOST}")
            self.assertEqual(config.context, 65536)
            self.assertTrue(
                env.read_text().startswith(old.replace(LEGACY_HOSTNAME, HOST))
            )
            self.assertEqual(old_cache.read_text(), "untouched-old-connector")
            self.assertEqual((runtime / f"{HOST}-8000.token").read_text(), TOKEN)
            self.assertNotIn(TEST_KEY, log.getvalue())
            self.assertEqual(log.getvalue().count("diperbarui"), 1)
        self.assertEqual(
            self.requests[2][1], f"/zones/{ZONE_ID}/dns_records?name={HOST}"
        )
        self.assertEqual(
            self.requests[3][1],
            f"/accounts/{ACCOUNT}/cfd_tunnel?name=venix&is_deleted=false",
        )
        self.assertEqual(
            self.requests[-1], ("POST", f"/zones/{ZONE_ID}/dns_records", RECORD)
        )
        self.assertNotIn(LEGACY_HOSTNAME, str(self.requests))
        self.assertFalse(any(r[0] in ("PATCH", "DELETE") for r in self.requests))

    def test_previous_dedicated_connector_can_only_reuse_an_exact_route(self):
        for rules, allowed in ((RULES, True), ({"ingress": [FALLBACK]}, False)):
            self.requests.clear()
            self.data = [
                [ZONE],
                [RECORD],
                {**TUNNEL, "name": PREVIOUS_DEDICATED},
                {"config": rules},
                TOKEN,
            ]
            if allowed:
                self.assertEqual(self.client.provision(NAMED), TOKEN)
            else:
                with self.assertRaises(SetupError):
                    self.client.provision(NAMED)
            self.assertTrue(all(method == "GET" for method, *_ in self.requests))

    def test_dedicated_tunnel_check_does_not_touch_a_shared_tunnel(self):
        for old in (
            replace(NAMED, hostname=LEGACY_HOSTNAME),
            replace(NAMED, tunnel_name=LEGACY_TUNNEL),
        ):
            with self.assertRaisesRegex(SetupError, "Tunnel lama"):
                server.prepare_tunnel(old)
            with self.assertRaisesRegex(SetupError, "Tunnel lama"):
                self.client.provision(old)
        self.assertEqual(self.requests, [])
        self.data = [[ZONE], [RECORD], {**TUNNEL, "name": LEGACY_TUNNEL}]
        with self.assertRaisesRegex(SetupError, "tidak cocok"):
            self.client.provision(NAMED)
        self.assertEqual(len(self.requests), 3)
        self.assertTrue(all(req[0] == "GET" for req in self.requests))

    def test_explicit_old_connector_cannot_move_with_hostname_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = f"API_KEY={TEST_KEY}\nTUNNEL_HOSTNAME={LEGACY_HOSTNAME}\nTUNNEL_TOKEN={TOKEN}\n"
            path = root / ".env"
            path.write_text(original)
            with self.assertRaisesRegex(SetupError, "Tunnel lama"):
                server.prepare_tunnel(Config.load(root))
            with (
                patch.dict(os.environ, {"TUNNEL_HOSTNAME": HOST}),
                self.assertRaisesRegex(SetupError, "TUNNEL_TOKEN"),
            ):
                Config.load(root)
            self.assertTrue(path.read_text().startswith(original))

    def test_upgrades_quoted_old_hostname_but_leaves_other_domains_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = root / ".env"
            env.write_text(
                f'API_KEY={TEST_KEY}\nTUNNEL_HOSTNAME = "{LEGACY_HOSTNAME.upper()}"\nTUNNEL_NAME={LEGACY_TUNNEL}\n'
            )
            config = Config.load(root)
            self.assertEqual((config.hostname, config.tunnel_name), (HOST, "venix"))
            self.assertEqual(config, Config.load(root))
            custom = f"API_KEY={TEST_KEY}\nTUNNEL_HOSTNAME=chat.example.org\nTUNNEL_NAME=my-tunnel\n"
            env.write_text(custom)
            self.assertEqual(Config.load(root).hostname, "chat.example.org")
            self.assertTrue(env.read_text().startswith(custom))

    def test_configuration_source_can_confirm_cloudflare_for_down_tunnel(self):
        metadata = {"id": ID, "name": "venix", "status": "down"}
        self.data = [
            [ZONE],
            [RECORD],
            metadata,
            {
                "config": RULES,
                "source": "cloudflare",
                "tunnel_id": ID,
                "account_id": ACCOUNT,
            },
            TOKEN,
        ]
        self.assertEqual(self.client.provision(NAMED), TOKEN)
        self.assertTrue(all(req[0] == "GET" for req in self.requests))
        for details in (
            {},
            {"source": "local"},
            {"source": "cloudflare", "account_id": ZONE_ID},
        ):
            self.data = [[ZONE], [RECORD], metadata, {"config": RULES, **details}]
            with self.assertRaises(SetupError):
                self.client.provision(NAMED)
            self.assertTrue(self.requests[-1][1].endswith("/configurations"))

    def test_empty_tunnel_retains_options_and_custom_port(self):
        extra = {"warp-routing": {"enabled": False}}
        self.data = [
            [ZONE],
            [],
            [{**TUNNEL, "name": "venix"}],
            {"config": {**extra, "ingress": [FALLBACK]}},
            TOKEN,
            {},
            RECORD,
        ]
        self.client.provision(Config(ip_secret=TEST_KEY, port=8765))
        self.assertEqual(
            self.requests[-2][2],
            {
                "config": {
                    **extra,
                    "ingress": [
                        {**ROUTE, "service": "http://127.0.0.1:8765"},
                        FALLBACK,
                    ],
                }
            },
        )
        self.assertEqual(self.requests[-1][2], RECORD)
        self.assertEqual([x[0] for x in self.requests].count("POST"), 1)

    def test_conflicting_or_malformed_dns_never_overwritten(self):
        for records in [
            [{**RECORD, "type": "A", "content": "192.0.2.4"}],
            [{**RECORD, "type": "AAAA", "content": "::1"}],
            [{**RECORD, "content": "other.example"}],
            [{**RECORD, "content": RECORD["content"] + ".example"}],
            [{**RECORD, "proxied": False}],
            [{**RECORD, "name": f"www.{DNS_ZONE}"}],
            [RECORD, RECORD],
            None,
            [None],
        ]:
            self.data = [[ZONE], records]
            with self.subTest(records=records), self.assertRaises(SetupError):
                self.client.provision(NAMED)
        self.assertTrue(all(r[0] == "GET" for r in self.requests))

    def test_rejects_other_ingress_or_private_engine_port(self):
        for rules in [
            [{**ROUTE, "service": "http://127.0.0.1:8081"}, FALLBACK],
            [
                ROUTE,
                {"hostname": "other.example", "service": "ssh://localhost:22"},
                FALLBACK,
            ],
            [{**ROUTE, "path": "/api"}, FALLBACK],
            [{"hostname": f"*.{DNS_ZONE}", "service": ROUTE["service"]}, FALLBACK],
            [None],
            None,
        ]:
            self.data = [[ZONE], [RECORD], TUNNEL, {"config": {"ingress": rules}}]
            with self.subTest(rules=rules), self.assertRaises(SetupError):
                self.client.provision(NAMED)
        self.assertTrue(all(r[0] == "GET" for r in self.requests))

    def test_wrong_account_bad_zone_or_deleted_tunnel_stop(self):
        for data in [
            [[]],
            [[{**ZONE, "id": "../wrong"}]],
            [[{**ZONE, "status": "pending"}]],
            [[ZONE], [RECORD], {**TUNNEL, "deleted_at": "2027-01-01"}],
            [[ZONE], [RECORD], {**TUNNEL, "config_src": "local"}],
            [[ZONE], [RECORD], None],
            [[ZONE], [RECORD], TUNNEL, {"config": None}],
            [[ZONE], [RECORD], TUNNEL, {"config": RULES}, ADMIN],
        ]:
            self.data = data
            with self.assertRaises(SetupError):
                self.client.provision(NAMED)
        with self.assertRaises(SetupError):
            server.check_token(TOKEN, account="c" * 32)
        with self.assertRaises(SetupError):
            server.check_token(TOKEN, tunnel_id=ID[::-1])
        self.assertTrue(all(r[0] == "GET" for r in self.requests))

    def test_api_error_and_redirect_do_not_leak_tokens(self):
        for code in [301, 400, 401, 403, 404, 409, 429, 500]:
            self.data = [
                server.urllib.error.HTTPError("https://invalid", code, ADMIN, {}, None)
            ]
            with self.assertRaises(SetupError) as caught:
                self.client.provision(NAMED)
            self.assertNotIn(ADMIN, str(caught.exception))
            self.assertIn(str(code), str(caught.exception))
        self.assertIsNone(
            server.NoRedirect().redirect_request(
                None, None, 302, "", {}, "https://bad.invalid/"
            )
        )
        for reply in (
            b"not-json",
            b'{"success":false}',
            b'{"result":[],"success":true,"result_info":{"total_count":2}}',
        ):
            with (
                patch.object(self.client._http, "open", return_value=io.BytesIO(reply)),
                self.assertRaises(SetupError),
            ):
                self.client.provision(NAMED)

    def test_hidden_api_setup_caches_connector_only_and_restart_is_offline(self):
        config = Config(ip_secret=TEST_KEY)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("server.RUNTIME", Path(folder)),
            patch("server.ask_secret", return_value=ADMIN) as prompt,
            patch("server.Cloudflare", return_value=self.client) as factory,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.data = [[ZONE], [RECORD], TUNNEL, {"config": RULES}, TOKEN]
            first = server.prepare_tunnel(config)
            second = server.prepare_tunnel(config)
            self.assertEqual(first, second)
            self.assertEqual(first.tunnel_token, TOKEN)
            factory.assert_called_once_with(ADMIN)
            prompt.assert_called_once()
            values = list(Path(folder).iterdir())
            self.assertEqual(len(values), 1)
            self.assertEqual(values[0].read_text(), TOKEN)
            if os.name == "posix":
                self.assertEqual(values[0].stat().st_mode & 0o777, 0o600)
            self.assertNotIn(ADMIN, output.getvalue())
            self.assertNotIn(TOKEN, output.getvalue())
            self.assertNotIn(TEST_KEY, output.getvalue())

    def test_existing_credentials_bypass_api_and_renewal_is_explicit(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("server.RUNTIME", Path(folder)),
            patch("server.ask_secret", side_effect=["", TOKEN, "", TOKEN]) as prompt,
            patch("server.Cloudflare") as factory,
        ):
            self.assertEqual(server.prepare_tunnel(NAMED), NAMED)
            self.assertEqual(server.prepare_tunnel(CONFIG), CONFIG)
            self.assertFalse(list(Path(folder).iterdir()))
            config = replace(NAMED, tunnel_token="")
            self.assertEqual(server.prepare_tunnel(config), NAMED)
            self.assertEqual(server.prepare_tunnel(config), NAMED)
            self.assertEqual(prompt.call_count, 2)
            self.assertEqual(server.prepare_tunnel(config, renew=True), NAMED)
            self.assertEqual(prompt.call_count, 4)
            factory.assert_not_called()

    def test_no_secret_prompt_on_unprotected_stdin_and_no_automatic_quick_tunnel(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("server.RUNTIME", Path(folder)),
            patch("server.sys.stdin.isatty", return_value=False),
            patch("server.getpass.getpass") as prompt,
        ):
            with self.assertRaises(SetupError):
                server.prepare_tunnel(Config(ip_secret=TEST_KEY))
            prompt.assert_not_called()
            self.assertFalse(list(Path(folder).iterdir()))
        with self.assertRaises(SetupError):
            tunnel.tunnel_env(Config(ip_secret=TEST_KEY))

    def test_environment_isolated_and_provisioning_key_never_saved(self):
        secrets = {
            "CLOUDFLARE_API_TOKEN": ADMIN,
            "TUNNEL_TOKEN": TOKEN,
            "TUNNEL_URL": "http://bad.invalid",
            "HF_TOKEN": "private",
            "API_KEY": TEST_KEY,
        }
        with (
            patch.dict(os.environ, secrets),
            tempfile.TemporaryDirectory() as folder,
            patch("server.RUNTIME", Path(folder)),
            patch("server.Cloudflare", return_value=self.client),
            patch("server.ask_secret") as prompt,
        ):
            self.data = [[ZONE], [RECORD], TUNNEL, {"config": RULES}, TOKEN]
            config = server.prepare_tunnel(Config(ip_secret=TEST_KEY))
            prompt.assert_not_called()
            self.assertEqual(tunnel.tunnel_env(config), {"TUNNEL_TOKEN": TOKEN})
            self.assertEqual(tunnel.tunnel_env(CONFIG), {})
            self.assertFalse(secrets.keys() & engine.environment(DEVICE).keys())
            self.assertNotIn(TOKEN, repr(config))
            self.assertNotIn(ADMIN, repr(config))

    def test_linux_setup_from_server_then_standard_start_reuses_cached_credentials(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".env.example").write_bytes((ROOT / ".env.example").read_bytes())
            config = Config.load(root)
            runtime = root / ".runtime"
            self.data = [[ZONE], [RECORD], TUNNEL, {"config": RULES}, TOKEN]
            seen = Mock()
            with (
                patch.object(sys, "platform", "linux"),
                patch.dict(sys.modules, {"fcntl": Mock(LOCK_EX=2, LOCK_NB=4)}),
                patch("launch.RUNTIME", runtime),
                patch("server.RUNTIME", runtime),
                patch("launch.os.chdir"),
                patch("launch.os.umask"),
                patch("launch.Config.load", return_value=config),
                patch("launch.require_server", return_value=DEVICE) as gpu,
                patch("launch.ensure_runtime") as venv,
                patch("tunnel.cloudflared", return_value="mock-cloudflared"),
                patch("server.Cloudflare", return_value=self.client) as provider,
                patch("server.ask_secret", return_value=ADMIN) as prompt,
                patch("accounts.check_accounts"),
                patch("engine.check_ports"),
                patch("engine.build_engine", return_value=Path("mock-llama")),
                patch("weights.inspect_hub", return_value=GROUP) as hub,
                patch("weights.download") as download,
                patch("engine.run", seen),
                redirect_stdout(io.StringIO()) as output,
            ):
                with patch.object(sys, "argv", ["server.py", "--setup"]):
                    runpy.run_path(str(ROOT / "server.py"), run_name="__main__")
                gpu.assert_not_called()
                venv.assert_not_called()
                hub.assert_not_called()
                download.assert_not_called()
                seen.assert_not_called()
                with patch.object(sys, "argv", ["server.py"]):
                    runpy.run_path(str(ROOT / "server.py"), run_name="__main__")
            self.assertEqual(config.ip_secret, Config.load(root).ip_secret)
            self.assertEqual(seen.call_args.args[0].tunnel_token, TOKEN)
            self.assertTrue(seen.call_args.kwargs["public"])
            gpu.assert_called_once_with(0)
            venv.assert_called_once_with("server")
            provider.assert_called_once_with(ADMIN)
            prompt.assert_called_once()
            self.assertNotIn(ADMIN, output.getvalue())
            self.assertNotIn(TOKEN, output.getvalue())
            self.assertNotIn(TOKEN, (root / ".env").read_text())

    def test_dns_failure_preserves_previous_token_and_subsequent_retry_recovers(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("server.RUNTIME", Path(directory)),
            patch.dict(os.environ, {"CLOUDFLARE_API_TOKEN": ADMIN}),
            patch("server.Cloudflare", return_value=self.client),
        ):
            config = Config(ip_secret=TEST_KEY)
            path = Path(directory) / f"{HOST}-8000.token"
            path.write_text("old")
            duplicate = server.urllib.error.HTTPError(
                "https://invalid", 409, "conflict", {}, None
            )
            self.data = [[ZONE], [], [], {**TUNNEL, "token": TOKEN}, {}, duplicate]
            with self.assertRaisesRegex(SetupError, "409"):
                server.prepare_tunnel(config, renew=True)
            self.assertEqual(path.read_text(), "old")
            self.data = [[ZONE], [RECORD], TUNNEL, {"config": RULES}, TOKEN]
            self.assertEqual(
                server.prepare_tunnel(config, renew=True).tunnel_token, TOKEN
            )
            self.assertEqual(path.read_text(), TOKEN)
            self.assertEqual(
                len(
                    [
                        r
                        for r in self.requests
                        if r[0] == "POST" and "cfd_tunnel" in r[1]
                    ]
                ),
                1,
            )
            self.assertTrue(all(r[0] not in ("PATCH", "DELETE") for r in self.requests))

    def test_defaults_work_for_older_dotenv_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".env").write_text(f"API_KEY={TEST_KEY}\nPORT=8010\n")
            cfg = Config.load(root)
            self.assertEqual(cfg.local_url, "http://127.0.0.1:8010")
            self.assertEqual(cfg.public_url, f"https://{HOST}")
            self.assertEqual(cfg.tunnel_mode, "named")
            with patch.dict(
                os.environ, {"TUNNEL_MODE": "quick", "TUNNEL_TOKEN": TOKEN}
            ):
                self.assertEqual(Config.load(root).tunnel_token, "")
            for val in [
                "http://bad.com",
                "bad.com",
                "ai.example.org:8081",
                "ai.example.org/a",
                "x.trycloudflare.com",
                "a.cfargotunnel.com",
                "user@ai.example.org",
                "api.127.0.0.1",
                "../bad",
            ]:
                with (
                    patch.dict(os.environ, {"TUNNEL_HOSTNAME": val}),
                    self.assertRaises(SetupError),
                ):
                    Config.load(root)


class LaunchTests(unittest.TestCase):
    def test_python_server_with_no_arguments(self):
        with patch.object(sys, "argv", ["server.py"]), patch("launch.cli") as cli:
            runpy.run_path(str(ROOT / "server.py"), run_name="__main__")
        cli.assert_called_once_with(["server"])

    def test_setup_entrypoint_without_gpu(self):
        with (
            patch.object(sys, "argv", ["server.py", "--setup"]),
            patch("launch.cli") as cli,
        ):
            runpy.run_path(str(ROOT / "server.py"), run_name="__main__")
        cli.assert_called_once_with(["tunnel-setup"])

    def test_failed_tunnel_setup_precedes_download(self):
        with (
            patch("accounts.check_accounts"),
            patch("engine.check_ports"),
            patch("launch.configure_tunnel", side_effect=SetupError("DNS")),
            patch("weights.inspect_hub") as inspect,
            patch("weights.download") as download,
            self.assertRaisesRegex(SetupError, "DNS"),
        ):
            launch.operate("server", Config(ip_secret=TEST_KEY), DEVICE)
        inspect.assert_not_called()
        download.assert_not_called()

    def test_linux_check_precedes_configuration_and_runtime(self):
        with (
            patch.object(sys, "platform", "win32"),
            patch("launch.Config.load") as load,
            patch("launch.ensure_runtime") as runtime,
            self.assertRaisesRegex(SetupError, "Linux"),
        ):
            launch.main(["server"])
        load.assert_not_called()
        runtime.assert_not_called()

    def test_virtualenv_relaunch_preserves_server_mode(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("launch.RUNTIME", Path(directory)),
            patch("launch.subprocess.run") as run,
            patch("launch.os.execv") as execute,
        ):
            env = Path(directory) / "venv"
            env.mkdir()
            python = env / "bin" / "python"
            launch.ensure_runtime("server")
            self.assertEqual(run.call_count, 2)
            self.assertIn("venv", run.call_args_list[0].args[0])
            self.assertIn("pip", run.call_args_list[1].args[0])
            execute.assert_called_once_with(
                str(python), [str(python), "-u", str(ROOT / "launch.py"), "server"]
            )
            python.parent.mkdir()
            python.touch()
            with patch.object(sys, "prefix", str(env)):
                launch.ensure_runtime("server")
            self.assertEqual(run.call_count, 2)
            self.assertEqual(execute.call_count, 1)

    def test_server_prepares_one_revision_then_starts_public_api(self):
        flow = Mock()
        flow.inspect.return_value = GROUP
        flow.tunnel.return_value = CONFIG
        flow.build.return_value = Path("mock-llama")
        with (
            patch("accounts.check_accounts"),
            patch("engine.check_ports", flow.ports),
            patch("launch.configure_tunnel", side_effect=flow.tunnel) as setup,
            patch("weights.inspect_hub", flow.inspect),
            patch("engine.build_engine", flow.build),
            patch("weights.download", flow.download),
            patch("engine.run", flow.run),
            redirect_stdout(io.StringIO()) as output,
        ):
            launch.operate("server", CONFIG, DEVICE)
        self.assertEqual(
            flow.mock_calls,
            [
                call.ports(CONFIG),
                call.tunnel(CONFIG),
                call.inspect(CONFIG),
                call.build(CONFIG, DEVICE, allow_build=True),
                call.download(CONFIG, GROUP),
                call.run(CONFIG, GROUP, DEVICE, Path("mock-llama"), public=True),
            ],
        )
        setup.assert_called_once_with(CONFIG)
        for step in range(1, 6):
            self.assertIn(f"[{step}/5]", output.getvalue())
        self.assertNotIn(TEST_KEY, output.getvalue())

    def test_port_conflict_cannot_start_a_download(self):
        with (
            patch("accounts.check_accounts"),
            patch("engine.check_ports", side_effect=SetupError("port")),
            patch("weights.inspect_hub") as inspect,
            patch("weights.download") as download,
            patch("engine.run") as run,
            self.assertRaisesRegex(SetupError, "port"),
        ):
            launch.operate("server", CONFIG, DEVICE)
        inspect.assert_not_called()
        download.assert_not_called()
        run.assert_not_called()

    def test_shell_start_stays_local(self):
        with (
            patch("accounts.check_accounts"),
            patch("engine.check_ports"),
            patch("weights.inspect_hub", return_value=GROUP),
            patch("engine.build_engine", return_value=Path("binary")),
            patch("weights.download"),
            patch("engine.run") as run,
        ):
            launch.operate("start", CONFIG, DEVICE)
        self.assertFalse(run.call_args.kwargs["public"])


class CloudflaredTests(unittest.TestCase):
    def test_only_quick_tunnel_origins_accepted(self):
        for line in [f"INF |  {URL}    |", f'"{URL}/"', URL]:
            self.assertEqual(tunnel.QUICK_URL.search(line)[0], URL)
        for line in [
            "https://api.trycloudflare.com/tunnel",
            "http://example.trycloudflare.com",
            "https://-bad.trycloudflare.com",
            "https://a.b.trycloudflare.com",
            URL + ".invalid",
            URL + "@bad.invalid",
            URL + "/not-origin",
            URL + ":80",
        ]:
            self.assertIsNone(tunnel.QUICK_URL.search(line))

    def test_cloudflared_install_verifies_before_use_and_reuse(self):
        data = b"fake-cloudflared"
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("tunnel.RUNTIME", Path(folder)),
            patch("tunnel.platform.machine", return_value="x86_64"),
            patch("tunnel.shutil.which", return_value=None),
            patch("tunnel.CLOUDFLARED_SHA", hashlib.sha256(data).hexdigest()),
            patch(
                "tunnel.urllib.request.urlopen",
                side_effect=[io.BytesIO(b"wrong"), io.BytesIO(data)],
            ) as get,
        ):
            binary = Path(folder) / "cloudflared"
            with self.assertRaisesRegex(SetupError, "Checksum"):
                tunnel.cloudflared()
            self.assertFalse(binary.exists())
            self.assertEqual(tunnel.cloudflared(), str(binary))
            self.assertEqual(binary.read_bytes(), data)
            self.assertEqual(tunnel.cloudflared(), str(binary))
            binary.write_bytes(b"corrupt")
            with self.assertRaisesRegex(SetupError, "Checksum"):
                tunnel.cloudflared()
            self.assertEqual(get.call_count, 2)

    def test_installed_cloudflared_does_not_download(self):
        with (
            patch("tunnel.shutil.which", return_value="/bin/cloudflared"),
            patch("tunnel.urllib.request.urlopen") as get,
        ):
            self.assertEqual(tunnel.cloudflared(), "/bin/cloudflared")
        get.assert_not_called()


class PublicAPITests(unittest.IsolatedAsyncioTestCase):
    def make_process(self, output, *, eof=False):
        stream = asyncio.StreamReader()
        stream.feed_data(output.encode())
        if eof:
            stream.feed_eof()
        return Mock(returncode=None, stdout=stream, wait=AsyncMock(return_value=0))

    async def test_named_launch_verifies_instance_without_printing_credentials(self):
        stack = await start_stack()
        factory = patch("api.Accounts", return_value=stack.access)
        factory.start()
        self.addCleanup(factory.stop)
        self.addAsyncCleanup(stack.engine.close)
        self.addAsyncCleanup(stack.api.close)
        config = replace(stack.config, port=unused_port(), tunnel_token=TOKEN)
        proc = Mock(returncode=None)
        running = asyncio.Event()

        async def wait():
            if proc.returncode is not None:
                return proc.returncode
            running.set()
            await asyncio.Event().wait()

        def stop():
            proc.returncode = 0

        proc.wait = AsyncMock(side_effect=wait)
        proc.terminate.side_effect = stop
        model = Mock()
        model.poll.return_value = None
        check = tunnel.public_health

        async def probe(url, *, expected):
            self.assertEqual(url, f"https://{HOST}")
            self.assertRegex(expected, "^[a-f0-9]{32}$")
            self.assertNotIn(TEST_KEY, output.getvalue())
            self.assertTrue(await check(config.local_url, expected=expected))
            return True

        with (
            patch.object(asyncio.get_running_loop(), "add_signal_handler"),
            patch("tunnel.cloudflared", return_value="cloudflared"),
            patch("tunnel.public_health", side_effect=probe),
            patch("tunnel.asyncio.create_subprocess_exec", return_value=proc) as spawn,
            patch.dict(
                os.environ,
                {
                    "CLOUDFLARE_API_TOKEN": ADMIN,
                    "API_KEY": TEST_KEY,
                    "HF_TOKEN": "private-hf",
                },
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            task = asyncio.create_task(
                engine.supervise(config, GROUP, ENGINE_KEY, model, public=True)
            )
            try:
                await asyncio.wait_for(running.wait(), timeout=4)
                self.assertIn("Tunnel terverifikasi", output.getvalue())
                self.assertIn(
                    f"BASE_URL=https://{HOST}\nSTREAM=auto",
                    output.getvalue(),
                )
                async with aiohttp.ClientSession(trust_env=False) as client:
                    async with client.get(config.local_url + "/v1/status") as result:
                        self.assertEqual(result.status, 401)
                    async with client.get(
                        config.local_url + "/v1/models",
                        headers={"Authorization": "Bearer " + TEST_KEY},
                    ) as result:
                        self.assertEqual(result.status, 200)
                        self.assertNotIn(TOKEN, await result.text())
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertEqual(
            spawn.call_args.args, ("cloudflared", "tunnel", "--no-autoupdate", "run")
        )
        env = spawn.call_args.kwargs["env"]
        self.assertEqual(env["TUNNEL_TOKEN"], TOKEN)
        self.assertFalse({"API_KEY", "CLOUDFLARE_API_TOKEN", "HF_TOKEN"} & env.keys())
        for secret in [TOKEN, ADMIN, ENGINE_KEY, "private-hf", "trycloudflare.com"]:
            self.assertNotIn(secret, output.getvalue())
        proc.terminate.assert_called_once()

    async def test_named_public_probe_rejects_different_healthy_instance(self):
        seen = []

        async def health(request):
            seen.append((request.path, request.headers.get("Authorization")))
            return web.json_response(
                {"status": "ok"}, headers={"X-Qwen-Instance": "b" * 32}
            )

        app = web.Application()
        app.router.add_get("/health", health)
        async with TestServer(app) as origin:
            url = str(origin.make_url("/")).rstrip("/")
            self.assertEqual(await tunnel.local_instance(url), "b" * 32)
            with patch("tunnel.asyncio.sleep", new=AsyncMock()):
                self.assertFalse(await tunnel.public_health(url, expected="a" * 32))
                self.assertTrue(await tunnel.public_health(url, expected="b" * 32))
        self.assertEqual(seen, [("/health", None)] * 8)

    async def test_wrong_route_or_rejected_token_never_prints_key_or_uses_quick(self):
        proc = Mock(returncode=None, wait=AsyncMock(return_value=1))
        with (
            patch("tunnel.local_instance", return_value="a" * 32),
            patch("tunnel.public_health", return_value=False),
            patch("tunnel.asyncio.create_subprocess_exec", return_value=proc) as spawn,
            redirect_stdout(io.StringIO()) as output,
            self.assertRaisesRegex(SetupError, "Named Tunnel terputus"),
        ):
            await tunnel.watch_tunnel(NAMED, "cloudflared")
        self.assertIn("belum mencapai API ini", output.getvalue())
        self.assertNotIn(TEST_KEY, output.getvalue())
        self.assertNotIn("BASE_URL=", output.getvalue())
        self.assertNotIn("--url", spawn.call_args.args)

    async def test_named_tunnel_does_not_start_against_wrong_local_service(self):
        with (
            patch("tunnel.local_instance", side_effect=SetupError("health")),
            patch("tunnel.asyncio.create_subprocess_exec") as spawn,
            self.assertRaises(SetupError),
        ):
            await tunnel.watch_tunnel(NAMED, "cloudflared")
        spawn.assert_not_called()

    async def test_inference_then_tunnel_and_authenticated_api_then_shutdown(self):
        stack = await start_stack()
        factory = patch("api.Accounts", return_value=stack.access)
        factory.start()
        self.addCleanup(factory.stop)
        self.addAsyncCleanup(stack.engine.close)
        self.addAsyncCleanup(stack.api.close)
        config = replace(stack.config, port=unused_port(), tunnel_mode="quick")
        origin = f"http://127.0.0.1:{config.port}"
        proc = self.make_process(f"INF preparing\nINF | {URL}   |\n")
        model = Mock()
        model.poll.return_value = None
        ready = asyncio.Event()
        original_health = tunnel.public_health

        async def probe(url):
            self.assertEqual(url, URL)
            self.assertEqual(
                stack.fake.history[0]["messages"][0]["content"], "Balas OK"
            )
            healthy = await original_health(origin)
            ready.set()
            return healthy

        secrets = {
            "HF_TOKEN": "private-hf",
            "API_KEY": TEST_KEY,
            "TUNNEL_TOKEN": "private-tunnel",
        }
        with (
            patch.object(asyncio.get_running_loop(), "add_signal_handler"),
            patch.dict(os.environ, secrets),
            patch("tunnel.cloudflared", return_value="mock-cloudflared"),
            patch("tunnel.asyncio.create_subprocess_exec", return_value=proc) as spawn,
            patch("tunnel.public_health", side_effect=probe),
            redirect_stdout(io.StringIO()) as output,
        ):
            task = asyncio.create_task(
                engine.supervise(config, GROUP, ENGINE_KEY, model, public=True)
            )
            try:
                await asyncio.wait_for(ready.wait(), timeout=5)
                async with aiohttp.ClientSession(trust_env=False) as client:
                    async with client.get(origin + "/v1/models") as result:
                        self.assertEqual(result.status, 401)
                    async with client.get(
                        origin + "/v1/models",
                        headers={"Authorization": f"Bearer {TEST_KEY}"},
                    ) as result:
                        self.assertEqual(result.status, 200)
                        self.assertNotIn(TEST_KEY, await result.text())
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        spawn.assert_awaited_once()
        self.assertEqual(
            spawn.call_args.args, ("mock-cloudflared", "tunnel", "--url", origin)
        )
        self.assertFalse(secrets.keys() & spawn.call_args.kwargs["env"].keys())
        self.assertIn(f"BASE_URL={URL}\nSTREAM=auto", output.getvalue())
        self.assertIn("Tunnel terverifikasi", output.getvalue())
        self.assertNotIn(ENGINE_KEY, output.getvalue())
        self.assertNotIn("private-hf", output.getvalue())
        proc.terminate.assert_called_once()
        proc.wait.assert_awaited_once()
        async with aiohttp.ClientSession(trust_env=False) as client:
            with self.assertRaises(aiohttp.ClientConnectionError):
                await client.get(origin + "/health")

    async def test_failed_warmup_never_opens_tunnel(self):
        model = Mock()
        model.poll.return_value = 1
        with (
            patch.object(asyncio.get_running_loop(), "add_signal_handler"),
            patch("tunnel.serve_tunnel") as serve,
            self.assertRaisesRegex(SetupError, "llama-server"),
        ):
            await engine.supervise(CONFIG, GROUP, ENGINE_KEY, model, public=True)
        serve.assert_not_called()

    async def test_probe_never_sends_keys_or_follows_redirects(self):
        seen = []

        async def handle(request):
            seen.append((request.path, request.headers.get("Authorization")))
            if request.path == "/health":
                raise web.HTTPFound("/elsewhere")
            return web.json_response({"status": "ok"})

        app = web.Application()
        app.router.add_get("/{path:.*}", handle)
        async with TestServer(app) as server:
            with patch("tunnel.asyncio.sleep", new=AsyncMock()):
                self.assertFalse(
                    await tunnel.public_health(str(server.make_url("/")).rstrip("/"))
                )
        self.assertEqual(seen, [("/health", None)] * 6)

    async def test_tunnel_exits_before_url(self):
        proc = self.make_process("INF no URL\n", eof=True)
        with (
            patch("tunnel.asyncio.create_subprocess_exec", return_value=proc),
            patch("tunnel.public_health") as probe,
            redirect_stdout(io.StringIO()) as output,
            self.assertRaisesRegex(SetupError, "belum memberikan URL"),
        ):
            await tunnel.watch_tunnel(CONFIG, "mock-cloudflared")
        self.assertNotIn(TEST_KEY, output.getvalue())
        probe.assert_not_called()
        proc.terminate.assert_called_once()

    async def test_unverified_url_and_disconnect(self):
        proc = self.make_process(f"INF | {URL} |\n", eof=True)
        with (
            patch("tunnel.asyncio.create_subprocess_exec", return_value=proc),
            patch("tunnel.public_health", return_value=False),
            redirect_stdout(io.StringIO()) as output,
            self.assertRaisesRegex(SetupError, "terputus"),
        ):
            await tunnel.watch_tunnel(CONFIG, "mock-cloudflared")
        self.assertIn("belum terverifikasi", output.getvalue())
        self.assertIn(f"BASE_URL={URL}", output.getvalue())
        proc.terminate.assert_called_once()

    async def test_reconnect_without_restarting_model(self):
        with (
            patch("tunnel.cloudflared", return_value="mock-cloudflared"),
            patch(
                "tunnel.watch_tunnel",
                side_effect=[SetupError("putus"), asyncio.CancelledError],
            ) as watch,
            patch("tunnel.asyncio.sleep", new=AsyncMock()) as sleep,
            self.assertRaises(asyncio.CancelledError),
        ):
            await tunnel.serve_tunnel(CONFIG)
        self.assertEqual(watch.await_count, 2)
        sleep.assert_awaited_once_with(3)
