"""Offline checks for the Python launcher, tunnel lifetime and copyable settings."""

import asyncio
import hashlib
import io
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
import tunnel
from aiohttp import web
from aiohttp.test_utils import TestServer, unused_port
from config import ROOT, Config, SetupError

from tests.fake_engine import DEVICE, ENGINE_KEY, GROUP, TEST_KEY, start_stack

CONFIG = Config(key=TEST_KEY, port=8010)
URL = "https://round-leaf-test-case.trycloudflare.com"


class LaunchTests(unittest.TestCase):
    def test_python_server_with_no_arguments(self):
        with patch.object(sys, "argv", ["server.py"]), patch("launch.cli") as cli:
            runpy.run_path(str(ROOT / "server.py"), run_name="__main__")
        cli.assert_called_once_with(["server"])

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
        flow.build.return_value = Path("mock-llama")
        with (
            patch("engine.check_ports", flow.ports),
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
                call.inspect(CONFIG),
                call.build(CONFIG, DEVICE, allow_build=True),
                call.download(CONFIG, GROUP),
                call.run(CONFIG, GROUP, DEVICE, Path("mock-llama"), public=True),
            ],
        )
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

    async def test_inference_then_tunnel_and_authenticated_api_then_shutdown(self):
        stack = await start_stack()
        self.addAsyncCleanup(stack.engine.close)
        self.addAsyncCleanup(stack.api.close)
        config = replace(stack.config, port=unused_port())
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
