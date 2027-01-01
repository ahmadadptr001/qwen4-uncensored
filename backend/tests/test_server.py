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
from contextlib import redirect_stdout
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
from config import ROOT, Config, SetupError

from tests.fake_engine import DEVICE, ENGINE_KEY, GROUP, TEST_KEY, start_stack

CONFIG = Config(key=TEST_KEY, port=8010, tunnel_mode="quick")
URL = "https://round-leaf-test-case.trycloudflare.com"


ACCOUNT = "a" * 32
ZONE_ID = "b" * 32
ID = "12345678-1234-4000-a000-abcdef123456"
HOST = "api.syntra.fun"
ZONE = {
    "name": "syntra.fun",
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
TUNNEL = {"id": ID, "name": "existing-tunnel", "config_src": "cloudflare"}
ROUTE = {"hostname": HOST, "service": "http://127.0.0.1:8000", "originRequest": {}}
FALLBACK = {"service": "http_status:404"}
RULES = {"ingress": [ROUTE, FALLBACK]}
ADMIN = "mock-scoped-admin-" + "x" * 24
TOKEN = base64.b64encode(
    json.dumps({"a": ACCOUNT, "t": ID, "s": "c2VjcmV0"}).encode()
).decode()
NAMED = Config(key=TEST_KEY, tunnel_token=TOKEN)


class ProvisionTests(unittest.TestCase):
    """Validate provider URLs and writes with fake Cloudflare API replies."""

    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.client = server.Cloudflare(ADMIN)
        self.requests = []
        self.data = []
        self.client._http.open = self.handle

    def handle(self, req, timeout):
        self.assertEqual(timeout, 20)
        self.assertTrue(
            req.full_url.startswith("https://api.cloudflare.com/client/v4/")
        )
        self.assertEqual(req.get_header("Authorization"), "Bearer " + ADMIN)
        body = json.loads(req.data) if req.data else None
        self.assertNotIn(ADMIN, str(body))
        self.assertNotIn(TEST_KEY, str(body))
        self.requests.append((req.method, req.full_url.split("/client/v4")[1], body))
        result = self.data.pop(0)
        if isinstance(result, Exception):
            raise result
        return io.BytesIO(json.dumps({"success": True, "result": result}).encode())

    def test_dns_tunnel_wins_over_different_name_without_writes(self):
        self.data = [
            [ZONE],
            [RECORD],
            TUNNEL,
            {"config": RULES, "tunnel_id": ID},
            TOKEN,
        ]
        with redirect_stdout(io.StringIO()) as output:
            token = self.client.provision(Config(key=TEST_KEY))
        self.assertNotIn(ADMIN, output.getvalue())
        self.assertNotIn(TOKEN, output.getvalue())
        self.assertEqual(token, TOKEN)
        base = f"/accounts/{ACCOUNT}/cfd_tunnel/{ID}"
        expected = [
            "/zones?name=syntra.fun",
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
            {**TUNNEL, "name": "qwen-syntra", "token": TOKEN},
            {},
            RECORD,
        ]
        self.assertEqual(self.client.provision(Config(key=TEST_KEY)), TOKEN)
        tunnels = f"/accounts/{ACCOUNT}/cfd_tunnel"
        self.assertEqual(
            self.requests[2:],
            [
                ("GET", tunnels + "?name=qwen-syntra&is_deleted=false", None),
                ("POST", tunnels, {"name": "qwen-syntra", "config_src": "cloudflare"}),
                ("PUT", tunnels + "/" + ID + "/configurations", {"config": RULES}),
                ("POST", f"/zones/{ZONE_ID}/dns_records", RECORD),
            ],
        )

    def test_empty_tunnel_retains_options_and_custom_port(self):
        extra = {"warp-routing": {"enabled": False}}
        self.data = [
            [ZONE],
            [],
            [{**TUNNEL, "name": "qwen-syntra"}],
            {"config": {**extra, "ingress": [FALLBACK]}},
            TOKEN,
            {},
            RECORD,
        ]
        self.client.provision(Config(key=TEST_KEY, port=8765))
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
            [{**RECORD, "name": "www.syntra.fun"}],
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
            [{"hostname": "*.syntra.fun", "service": ROUTE["service"]}, FALLBACK],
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
        config = Config(key=TEST_KEY)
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
                server.prepare_tunnel(Config(key=TEST_KEY))
            prompt.assert_not_called()
            self.assertFalse(list(Path(folder).iterdir()))
        with self.assertRaises(SetupError):
            tunnel.tunnel_env(Config(key=TEST_KEY))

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
            config = server.prepare_tunnel(Config(key=TEST_KEY))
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
            self.assertEqual(config.key, Config.load(root).key)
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
            config = Config(key=TEST_KEY)
            path = Path(directory) / "api.syntra.fun-8000.token"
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
            self.assertEqual(cfg.public_url, "https://api.syntra.fun")
            self.assertEqual(cfg.tunnel_mode, "named")
            with patch.dict(
                os.environ, {"TUNNEL_MODE": "quick", "TUNNEL_TOKEN": TOKEN}
            ):
                self.assertEqual(Config.load(root).tunnel_token, "")
            for val in [
                "http://bad.com",
                "bad.com",
                "api.syntra.fun:8081",
                "api.syntra.fun/a",
                "x.trycloudflare.com",
                "a.cfargotunnel.com",
                "user@api.syntra.fun",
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
            patch("engine.check_ports"),
            patch("launch.configure_tunnel", side_effect=SetupError("DNS")),
            patch("weights.inspect_hub") as inspect,
            patch("weights.download") as download,
            self.assertRaisesRegex(SetupError, "DNS"),
        ):
            launch.operate("server", Config(key=TEST_KEY), DEVICE)
        inspect.assert_not_called()
        download.assert_not_called()

    def test_linux_check_precedes_configuration_and_runtime(self):
        with (
            patch.object(sys, "platform", "win32"),
            patch("launch.Config.load") as load,
            patch("launch.ensure_runtime") as runtime,
            self.assertRaisesRegex(SetupError, "Linux ModelScope"),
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

    async def test_named_launch_verifies_instance_before_printing_credentials(self):
        stack = await start_stack()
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
            self.assertEqual(url, "https://api.syntra.fun")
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
                    "BASE_URL=https://api.syntra.fun\nAPI_KEY="
                    + TEST_KEY
                    + "\nSTREAM=auto",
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
        self.assertIn(
            f"BASE_URL={URL}\nAPI_KEY={TEST_KEY}\nSTREAM=auto", output.getvalue()
        )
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
