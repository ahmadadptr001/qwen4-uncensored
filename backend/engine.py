"""Prepare a CUDA llama-server, verify real inference, then expose only the API."""

import asyncio
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import aiohttp
from aiohttp import web
from api import create_app
from config import GPU, MODEL, ROOT, Config, SetupError, child_environment
from weights import Selection

RELEASE = "v1.3.0"
COMMIT = "f1abd29bce8675f9c57a8d970e8a520b37f87b2a"
RUNTIME = ROOT / ".runtime"


def environment(gpu):
    clean = child_environment()
    clean["CUDA_VISIBLE_DEVICES"] = gpu.uuid
    return clean


def build_engine(config: Config, gpu: GPU, allow_build=True):
    source = RUNTIME / f"llama.cpp-{RELEASE}"
    binary = source / "build/bin/llama-server"
    env = environment(gpu)
    if config.llama:
        path = shutil.which(config.llama)
        if not path:
            raise SetupError("LLAMA_SERVER tidak menunjuk ke executable yang valid.")
        binary = Path(path).resolve()
    elif not binary.exists():
        if not allow_build:
            raise SetupError("llama-server belum tersedia. Jalankan build dahulu.")
        missing = [
            name
            for name in ("git", "cmake", "nvcc", "c++", "make")
            if not shutil.which(name)
        ]
        if missing:
            raise SetupError(
                "Lengkapi image CUDA server dengan "
                + ", ".join(missing)
                + " atau atur LLAMA_SERVER."
            )
        if not source.exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--branch",
                    RELEASE,
                    "--single-branch",
                    "--depth",
                    "1",
                    "https://github.com/ggml-org/llama.cpp.git",
                    str(source),
                ],
                env=env,
                check=True,
            )
        actual = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True, env=env
        ).strip()
        if actual != COMMIT:
            raise SetupError("Commit llama.cpp tidak sesuai versi yang dipatok.")
        subprocess.run(
            [
                "cmake",
                "-S",
                str(source),
                "-B",
                str(source / "build"),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_CUDA=ON",
                "-DCMAKE_CUDA_ARCHITECTURES=86",
                "-DGGML_NATIVE=OFF",
                "-DLLAMA_BUILD_SERVER=ON",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_APP=OFF",
                "-DLLAMA_BUILD_UI=OFF",
                "-DLLAMA_USE_PREBUILT_UI=OFF",
                "-DLLAMA_OPENSSL=OFF",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(source / "build"),
                "--config",
                "Release",
                "--target",
                "llama-server",
                "--parallel",
                str(config.jobs),
            ],
            env=env,
            check=True,
        )
    devices = subprocess.run(
        [str(binary), "--list-devices"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    if devices.returncode or not re.search(
        r"\bCUDA\d+:", devices.stdout + devices.stderr
    ):
        raise SetupError(
            "llama-server tidak mendeteksi CUDA. Periksa build dan driver NVIDIA."
        )
    print("llama-server mengenali perangkat CUDA.")
    return binary


def command(config: Config, group: Selection, binary: Path, key_file: Path):
    # Let llama.cpp inspect the tensor layout and decide how much to offload.
    # A fixed GPU layer count would prevent its automatic fit calculation.
    placement = (
        ["--fit", "on", "--fit-target", str(config.reserve or 1536)]
        if config.gpu_layers is None
        else ["--fit", "off", "--gpu-layers", str(config.gpu_layers)]
    )
    return [
        str(binary),
        "--model",
        str(group.directory(config) / group.first),
        *(
            [
                "--mmproj",
                str(group.directory(config) / group.projector.name),
                "--no-mmproj-offload",
                "--image-max-tokens",
                "1536",
            ]
            if group.projector
            else []
        ),
        "--alias",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(config.engine_port),
        "--api-key-file",
        str(key_file),
        "--no-webui",
        "--jinja",
        "--reasoning-format",
        "deepseek",
        "--parallel",
        "1",
        "--ctx-size",
        str(config.context),
        "--flash-attn",
        "auto" if config.cache_type == "f16" else "on",
        "--cache-type-k",
        config.cache_type,
        "--cache-type-v",
        config.cache_type,
        # Avoid duplicating large, inactive prompts in host memory.
        *(["--cache-ram", "0"] if config.context >= 131_072 else []),
        *placement,
        "--batch-size",
        "512",
        "--ubatch-size",
        "256",
    ]


async def warmup(config, key, proc):
    url = f"http://127.0.0.1:{config.engine_port}"
    deadline = time.monotonic() + 600
    async with aiohttp.ClientSession(
        headers={"Authorization": f"Bearer {key}"}, trust_env=False
    ) as client:
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if os.name == "posix" and exit_code == -signal.SIGKILL:
                raise SetupError(
                    "llama-server menerima SIGKILL. Periksa batas RAM kontainer dan log OOM server."
                )
            if exit_code is not None:
                raise SetupError(
                    f"llama-server berhenti (exit {exit_code}). Periksa log GGUF dan CUDA. "
                    "Jika memori habis, coba CONTEXT_SIZE=65536 python server.py."
                )
            try:
                async with client.get(
                    url + "/health",
                    timeout=aiohttp.ClientTimeout(total=4),
                    allow_redirects=False,
                ) as reply:
                    if reply.status == 200:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(1)
        else:
            raise SetupError("Model belum siap setelah 10 menit.")
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Balas OK"}],
            "max_tokens": 2,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            async with client.post(
                url + "/v1/chat/completions",
                json=request,
                timeout=aiohttp.ClientTimeout(total=90),
                allow_redirects=False,
            ) as reply:
                result = await reply.json(content_type=None)
                if (
                    reply.status != 200
                    or not result.get("choices")
                    or result.get("usage", {}).get("completion_tokens", 0) < 1
                ):
                    raise SetupError("Uji inferensi pertama tidak menghasilkan token.")
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            raise SetupError(
                "Uji inferensi gagal. Periksa kompatibilitas template chat dan llama.cpp."
            ) from exc


async def supervise(config, group, key, proc, *, public=False):
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    if task is not None and os.name == "posix":
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        loop.add_signal_handler(signal.SIGINT, task.cancel)
    await warmup(config, key, proc)
    app = create_app(config, group, key, verify_template=True)
    runner = web.AppRunner(
        app, access_log=None, handler_cancellation=True, shutdown_timeout=5
    )
    tunnel_task = None
    try:
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", config.port)
        await site.start()
        print(f"API siap di http://127.0.0.1:{config.port} · {MODEL} · {group.quant}")
        if public:
            from tunnel import serve_tunnel

            print("Membuka Cloudflare Tunnel…", flush=True)
            tunnel_task = asyncio.create_task(serve_tunnel(config))
        else:
            print("Gunakan terminal kedua untuk perintah tunnel.")
        while proc.poll() is None:
            if tunnel_task is not None and tunnel_task.done():
                await tunnel_task
                raise SetupError("Pengelola tunnel berhenti.")
            await asyncio.sleep(1)
        raise SetupError("Proses llama-server berhenti.")
    finally:
        try:
            if tunnel_task is not None:
                tunnel_task.cancel()
                with suppress(asyncio.CancelledError):
                    await tunnel_task
        finally:
            await runner.cleanup()


def check_ports(config):
    for port in (config.port, config.engine_port):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise SetupError(
                    f"Port {port} sudah dipakai. Sesuaikan backend/.env."
                ) from exc


def run(config, group, gpu, binary, *, public=False):
    check_ports(config)
    print(
        f"Target konteks {config.context} token · cache K/V {config.cache_type} · 1 slot.",
        flush=True,
    )
    key = secrets.token_urlsafe(40)
    with tempfile.TemporaryDirectory(dir=RUNTIME) as temp:
        key_file = Path(temp) / "engine.key"
        key_file.write_text(key + "\n", encoding="ascii")
        key_file.chmod(0o600)
        if config.gpu_layers is None:
            print(
                f"llama.cpp · pembagian GPU/RAM otomatis · margin GPU {config.reserve or 1536} MiB."
            )
        else:
            print(
                f"llama.cpp · maksimum {config.gpu_layers} layer di GPU, sisanya di RAM."
            )
        proc = subprocess.Popen(
            command(config, group, binary, key_file), env=environment(gpu)
        )
        try:
            asyncio.run(supervise(config, group, key, proc, public=public))
        except asyncio.CancelledError:
            pass
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
