"""Manage a Quick Tunnel to the authenticated API, never to llama-server."""

import asyncio
import hashlib
import os
import platform
import re
import shutil
import tempfile
import urllib.request
from contextlib import suppress
from pathlib import Path

from config import MODEL, ROOT, Config, SetupError

RUNTIME = ROOT / ".runtime"
CLOUDFLARED_TAG = "2026.12.2"
CLOUDFLARED_SHA = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"
QUICK_URL = re.compile(
    r"(?<![\w:/])https://[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.trycloudflare\.com(?=/?(?:\s|[|\"']|$))",
    re.ASCII,
)


def tunnel_env():
    # The CLI needs network/proxy settings, not API keys or other tunnel credentials.
    return {
        key: value
        for key, value in os.environ.items()
        if key != "API_KEY" and not key.startswith(("HF_", "TUNNEL_", "LLAMA_ARG_"))
    }


def verify_binary(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CLOUDFLARED_SHA:
        raise SetupError("Checksum cloudflared salah. Binary tidak dijalankan.")


def cloudflared() -> str:
    installed = shutil.which("cloudflared")
    if installed:
        return installed
    if platform.machine() != "x86_64":
        raise SetupError("Instal cloudflared untuk arsitektur server ini.")
    binary = RUNTIME / "cloudflared"
    if binary.exists():
        verify_binary(binary)
        return str(binary)
    print("Mengunduh cloudflared dan memeriksa SHA-256…", flush=True)
    url = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_TAG}/cloudflared-linux-amd64"
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        partial = Path(tmp) / "cloudflared"
        with (
            urllib.request.urlopen(url, timeout=60) as source,
            partial.open("wb") as dest,
        ):
            shutil.copyfileobj(source, dest)
        verify_binary(partial)
        partial.chmod(0o700)
        partial.replace(binary)
    return str(binary)


async def public_health(url: str) -> bool:
    import aiohttp

    # Probe only the public readiness endpoint. Never transmit credentials here.
    timeout = aiohttp.ClientTimeout(total=4)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
        for attempt in range(6):
            if attempt:
                await asyncio.sleep(2)
            try:
                async with client.get(
                    url + "/health", allow_redirects=False
                ) as response:
                    if response.status == 200 and await response.json() == {
                        "status": "ok"
                    }:
                        return True
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                continue
    return False


def banner(config: Config, url: str, verified: bool):
    status = (
        "Tunnel terverifikasi"
        if verified
        else "URL diterbitkan, /health publik belum terverifikasi"
    )
    print(
        f"\nQwen Uncensored · {status}\n"
        f"Model   {MODEL}  ·  konteks diminta {config.context} token\n"
        f"API     http://127.0.0.1:{config.port}\n"
        f"Health  {url}/health\n"
        f"Status  {url}/v1/status\n"
        f"Chat    {url}/v1/chat/completions\n"
        "\nSalin tiga baris berikut ke frontend/.env. Rahasiakan API_KEY.\n\n"
        f"BASE_URL={url}\n"
        f"API_KEY={config.key}\n"
        "STREAM=auto\n\n"
        "Biarkan terminal ini terbuka. Ctrl+C menghentikan tunnel, API, dan model.\n",
        flush=True,
    )


async def stop_tunnel(proc):
    if proc.returncode is not None:
        return
    with suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except asyncio.TimeoutError:
        with suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()


async def watch_tunnel(config: Config, tool: str):
    proc = await asyncio.create_subprocess_exec(
        tool,
        "tunnel",
        "--url",
        f"http://127.0.0.1:{config.port}",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=tunnel_env(),
        start_new_session=True,
    )
    try:
        # Cloudflared prints a framed URL on stderr before DNS propagation completes.
        deadline = asyncio.get_running_loop().time() + 75
        while True:
            try:
                line = await asyncio.wait_for(
                    proc.stdout.readline(), deadline - asyncio.get_running_loop().time()
                )
            except asyncio.TimeoutError as exc:
                raise SetupError(
                    "Cloudflare belum memberikan URL dalam 75 detik."
                ) from exc
            if not line:
                raise SetupError(
                    "Cloudflare belum memberikan URL. Periksa jaringan dan konfigurasi cloudflared."
                )
            match = QUICK_URL.search(line.decode("utf-8", "replace"))
            if match:
                url = match[0]
                break
        print(f"Memeriksa {url}/health …", flush=True)
        verified = await public_health(url)
        if proc.returncode is None:
            banner(config, url, verified)
            # Drain diagnostics so cloudflared cannot block on a full pipe.
            while await proc.stdout.read(16384):
                pass
        raise SetupError(
            "Quick Tunnel terputus. URL bisa berubah saat tersambung kembali."
        )
    finally:
        await stop_tunnel(proc)


async def serve_tunnel(config: Config):
    delay = 3
    while True:
        try:
            tool = await asyncio.to_thread(cloudflared)
            await watch_tunnel(config, tool)
        except (SetupError, OSError) as exc:
            reason = str(exc) if isinstance(exc, SetupError) else type(exc).__name__
            print(
                f"{reason} API lokal tetap aktif. Mencoba tunnel lagi dalam {delay} detik.",
                flush=True,
            )
            await asyncio.sleep(delay)
            delay = min(60, delay * 2)
