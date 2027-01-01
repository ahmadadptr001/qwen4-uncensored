"""Linux-only operator commands. Importing this module never contacts the Hub."""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from config import ROOT, Config, SetupError, require_server

RUNTIME = ROOT / ".runtime"
CLOUDFLARED_TAG = "2026.12.2"
CLOUDFLARED_SHA = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"


def ensure_runtime(command):
    env = RUNTIME / "venv"
    python = env / "bin" / "python"
    if Path(sys.prefix).resolve() == env.resolve():
        return
    if not python.exists():
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
    requirements = ROOT / "requirements.txt"
    marker = env / "studio-requirements.txt"
    if not marker.exists() or marker.read_bytes() != requirements.read_bytes():
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-r",
                str(requirements),
            ],
            check=True,
        )
        shutil.copyfile(requirements, marker)
    os.execv(str(python), [str(python), "-u", str(ROOT / "launch.py"), command])


def tunnel(config):
    tool = shutil.which("cloudflared")
    if not tool:
        if platform.machine() != "x86_64":
            raise SetupError("Instal cloudflared untuk arsitektur server ini.")
        binary = RUNTIME / "cloudflared"
        if not binary.exists():
            url = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_TAG}/cloudflared-linux-amd64"
            partial = binary.with_suffix(".partial")
            with (
                urllib.request.urlopen(url, timeout=60) as src,
                partial.open("wb") as dest,
            ):
                shutil.copyfileobj(src, dest)
            if hashlib.sha256(partial.read_bytes()).hexdigest() != CLOUDFLARED_SHA:
                raise SetupError(
                    "Checksum cloudflared tidak cocok. Unduhan tidak dijalankan."
                )
            partial.chmod(0o700)
            partial.replace(binary)
        if hashlib.sha256(binary.read_bytes()).hexdigest() != CLOUDFLARED_SHA:
            raise SetupError("Periksa checksum cloudflared di .runtime.")
        tool = str(binary)
    url = f"http://127.0.0.1:{config.port}"
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            url + "/health", timeout=5
        ) as response:
            if response.status != 200:
                raise SetupError("API belum siap.")
    except OSError as exc:
        raise SetupError("API belum siap. Jalankan start di terminal pertama.") from exc
    print("Gunakan URL https://….trycloudflare.com sebagai BASE_URL di frontend/.env.")
    os.execv(tool, [tool, "tunnel", "--url", url])


def main():
    parser = argparse.ArgumentParser(description="Qwen API untuk A10 ModelScope")
    parser.add_argument(
        "command",
        choices=(
            "init",
            "key",
            "check",
            "download",
            "build",
            "start",
            "serve",
            "tunnel",
        ),
    )
    args = parser.parse_args()
    if sys.platform != "linux":
        raise SetupError("Perintah ini hanya untuk terminal Linux ModelScope.")
    os.chdir(ROOT)
    os.umask(0o077)
    config = Config.load()
    if args.command == "init":
        print("Konfigurasi siap di backend/.env. Kunci yang sudah ada dipertahankan.")
        return
    if args.command == "key":
        print(config.key)
        return
    gpu = require_server(config.gpu_index)
    RUNTIME.mkdir(mode=0o700, exist_ok=True)
    if args.command == "tunnel":
        tunnel(config)
        return
    ensure_runtime(args.command)
    # Keep Hub caches and temporary downloads on the selected server disk.
    os.environ["HF_HOME"] = str(config.model_dir / ".hub")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import fcntl

    from engine import build_engine, run
    from weights import download, inspect_hub, offline

    with (RUNTIME / "operator.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SetupError(
                "Perintah backend lain masih berjalan di folder ini."
            ) from exc
        if args.command == "build":
            build_engine(config, gpu)
            return
        group = offline(config) if args.command == "serve" else inspect_hub(config)
        if args.command == "check":
            print("Pemeriksaan selesai. Bobot model tidak diunduh.")
            return
        if args.command == "download":
            download(config, group)
            return
        binary = build_engine(config, gpu, allow_build=args.command == "start")
        if args.command == "start":
            download(config, group)
        run(config, group, gpu, binary)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except SetupError as exc:
        sys.exit(f"Gagal: {exc}")
    except subprocess.CalledProcessError as exc:
        sys.exit(
            f"Gagal menjalankan {Path(exc.cmd[0]).name} (exit {exc.returncode}). Lihat log di atas."
        )
    except OSError as exc:
        sys.exit(
            f"Kesalahan sistem: {exc.strerror or type(exc).__name__}. Periksa disk, jaringan, dan dependensi."
        )
