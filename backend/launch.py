"""Linux-only operator commands. Importing this module never contacts the Hub."""

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from config import ROOT, Config, SetupError, require_server

RUNTIME = ROOT / ".runtime"


def ensure_runtime(command):
    env = RUNTIME / "venv"
    python = env / "bin" / "python"
    if not python.exists():
        print("Menyiapkan lingkungan Python di .runtime/venv…", flush=True)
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
    if Path(sys.prefix).resolve() != env.resolve():
        os.execv(str(python), [str(python), "-u", str(ROOT / "launch.py"), command])


def tunnel(config):
    from tunnel import cloudflared, tunnel_env

    url = f"http://127.0.0.1:{config.port}"
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            url + "/health", timeout=5
        ) as response:
            if response.status != 200:
                raise SetupError("API belum siap.")
    except OSError as exc:
        raise SetupError("API belum siap. Jalankan start di terminal pertama.") from exc
    tool = cloudflared()
    print("Gunakan URL https://….trycloudflare.com sebagai BASE_URL di frontend/.env.")
    os.execve(tool, [tool, "tunnel", "--url", url], tunnel_env())


def main(argv=None):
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
            "server",
            "tunnel",
        ),
    )
    args = parser.parse_args(argv)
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

    with (RUNTIME / "operator.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SetupError(
                "Perintah backend lain masih berjalan di folder ini."
            ) from exc
        operate(args.command, config, gpu)


def operate(command, config, gpu):
    from engine import build_engine, check_ports, run
    from weights import download, inspect_hub, offline

    public = command == "server"
    if command == "build":
        build_engine(config, gpu)
        return
    if command in ("start", "serve", "server"):
        check_ports(config)
    if public:
        print("[1/5] Qwen Uncensored · konfigurasi, Python, GPU, dan port siap.")
        print("[2/5] Memeriksa repositori, berkas GGUF, dan kapasitas server…")
    group = offline(config) if command == "serve" else inspect_hub(config)
    if command == "check":
        print("Pemeriksaan selesai. Bobot model tidak diunduh.")
        return
    if command == "download":
        download(config, group)
        return
    if public:
        print("[3/5] Menyiapkan llama.cpp dan memeriksa CUDA…")
    binary = build_engine(config, gpu, allow_build=command != "serve")
    if command in ("start", "server"):
        if public:
            print("[4/5] Menyiapkan bobot dan memeriksa SHA-256…")
        download(config, group)
    if public:
        print("[5/5] Memuat model, menguji inferensi, lalu membuka Cloudflare Tunnel…")
    run(config, group, gpu, binary, public=public)


def cli(argv=None):
    try:
        main(argv)
    except KeyboardInterrupt:
        sys.exit(130)
    except SetupError as exc:
        sys.exit(f"Gagal: {exc}")
    except subprocess.TimeoutExpired as exc:
        sys.exit(f"Waktu tunggu {Path(exc.cmd[0]).name} habis.")
    except subprocess.CalledProcessError as exc:
        sys.exit(
            f"Gagal menjalankan {Path(exc.cmd[0]).name} (exit {exc.returncode}). Lihat log di atas."
        )
    except OSError as exc:
        sys.exit(
            f"Kesalahan sistem: {exc.strerror or type(exc).__name__}. Periksa disk, jaringan, dan dependensi."
        )


if __name__ == "__main__":
    cli()
