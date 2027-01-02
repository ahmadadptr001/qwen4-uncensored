"""Configuration shared by the Linux launcher and the API process."""

import os
import re
import secrets
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
REPO = "chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF"
MODEL = "Qwen4-35B-A3B"
HUB = "https://huggingface.co"
MIB = 1024 * 1024
# https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json
NATIVE_CONTEXT = 1_048_576
CONTEXT_MARKER = "# Qwen4 | konteks bawaan 1048576 token"
DEFAULT_HOSTNAME = "ai.syntra.fun"
# The old connectors belong to this DNS zone. Do not repoint shared routes.
DNS_ZONE = DEFAULT_HOSTNAME.partition(".")[2]
LEGACY_HOSTNAME = "api." + DNS_ZONE
LEGACY_TUNNEL = DNS_ZONE.partition(".")[0]
PREVIOUS_DEDICATED = "qwen-" + LEGACY_TUNNEL
DEFAULT_TUNNEL = "venix"


def child_environment():
    """Keep server credentials out of tools, package installs and the model."""
    return {
        k: v
        for k, v in os.environ.items()
        if k not in ("API_KEY", "CLOUDFLARE_API_TOKEN", "CF_API_TOKEN")
        and not k.endswith("_API_KEY")
        and not k.startswith(
            (
                "HF_",
                "TUNNEL_",
                "LLAMA_ARG_",
                "SUPABASE_",
                "MIDTRANS_",
                "IP_HASH_",
                "VENIX_",
            )
        )
    }


class SetupError(Exception):
    """An operator-facing error which is safe to print."""


def init_env(root: Path = ROOT) -> Path:
    env = root / ".env"
    exists = env.exists()
    source = env if exists else root / ".env.example"
    original = content = source.read_text(encoding="utf-8-sig")
    settings = read_env(source)
    # Upgrade the former Qwen hostname, never a hand-configured connector.
    # The new hostname also selects a separate token cache in server.py.
    if (
        exists
        and settings.get("TUNNEL_HOSTNAME", "").lower() == LEGACY_HOSTNAME
        and settings.get("TUNNEL_NAME", DEFAULT_TUNNEL)
        in (DEFAULT_TUNNEL, PREVIOUS_DEDICATED, LEGACY_TUNNEL)
        and not settings.get("TUNNEL_TOKEN")
        and not os.environ.get("TUNNEL_TOKEN")
        and os.environ.get("TUNNEL_HOSTNAME", DEFAULT_HOSTNAME).lower()
        == DEFAULT_HOSTNAME
    ):
        content = re.sub(
            r"^[ \t]*TUNNEL_HOSTNAME[ \t]*=.*$",
            f"TUNNEL_HOSTNAME={DEFAULT_HOSTNAME}",
            content,
            flags=re.MULTILINE,
        )
        if settings.get("TUNNEL_NAME") in (LEGACY_TUNNEL, PREVIOUS_DEDICATED):
            content = re.sub(
                r"^[ \t]*TUNNEL_NAME[ \t]*=.*$",
                f"TUNNEL_NAME={DEFAULT_TUNNEL}",
                content,
                flags=re.MULTILINE,
            )
        print(
            f"Alamat Venix di backend/.env diperbarui ke {DEFAULT_HOSTNAME}. DNS lama tetap utuh.",
            file=sys.stderr,
        )
    # Upgrade only the former 8192 default in an old project template, once.
    # Preserve custom files, operator overrides and subsequent edits to 8192.
    if (
        exists
        and "CONTEXT_SIZE" not in os.environ
        and settings.get("CONTEXT_SIZE") == "8192"
        and CONTEXT_MARKER not in content
        and content.startswith(
            ("# Disalin otomatis ke .env oleh ", "# Qwen Uncensored API | NVIDIA A10")
        )
        and content.splitlines().count("CONTEXT_SIZE=8192") == 1
    ):
        content = re.sub(
            r"^CONTEXT_SIZE=8192$",
            f"{CONTEXT_MARKER}\nCONTEXT_SIZE={NATIVE_CONTEXT}",
            content,
            flags=re.MULTILINE,
        )
        print(
            "Konteks bawaan lama 8192 diperbarui ke 1048576 di backend/.env.",
            file=sys.stderr,
        )
    # Keep old operator settings intact. API_KEY is obsolete and is never
    # accepted as a bearer or reused to pseudonymize visitors.
    defaults = {
        "SUPABASE_URL": "",
        "SUPABASE_PUBLISHABLE_KEY": "",
        "SUPABASE_SECRET_KEY": "",
        "IP_HASH_SECRET": "",
        "MIDTRANS_ENV": "sandbox",
        "MIDTRANS_SERVER_KEY": "",
        "MIDTRANS_SIGNATURE_SECRET_KEY": "",
    }
    missing = [f"{k}={v}" for k, v in defaults.items() if k not in settings]
    if missing:
        content = (
            content.rstrip()
            + "\n\n# Akun dan kuota Venix\n"
            + "\n".join(missing)
            + "\n"
        )
    if not settings.get("IP_HASH_SECRET") and not os.environ.get("IP_HASH_SECRET"):
        content = re.sub(
            r"^[ \t]*IP_HASH_SECRET[ \t]*=.*$",
            "IP_HASH_SECRET=" + secrets.token_urlsafe(48),
            content,
            flags=re.MULTILINE,
        )
    if not exists or content != original:
        output_path = env.with_name(".env.tmp") if exists else env
        fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(content)
        if exists:
            os.replace(output_path, env)
    return env


def read_env(path: Path):
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if not sep or not re.fullmatch("[A-Z_]+", name.strip()):
            raise SetupError("Periksa format KEY=value di backend/.env.")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[name.strip()] = value
    return values


@dataclass(frozen=True, repr=False)
class Config:
    ip_secret: str
    vision: str = "auto"
    supabase_url: str = ""
    supabase_public: str = ""
    supabase_secret: str = ""
    midtrans_env: str = "sandbox"
    midtrans_server: str = ""
    midtrans_signature: str = ""
    port: int = 8000
    engine_port: int = 8081
    context: int = NATIVE_CONTEXT
    kv_cache: str = "auto"
    reserve: int | None = None
    gpu_layers: int | None = None
    gpu_index: int = 0
    quant: str = "AUTO"
    filename: str = ""
    model_dir: Path = ROOT / ".runtime" / "models"
    token: str = ""
    hub: str = HUB
    llama: str = ""
    jobs: int = 4
    tunnel_mode: str = "named"
    hostname: str = DEFAULT_HOSTNAME
    tunnel_name: str = DEFAULT_TUNNEL
    tunnel_token: str = ""

    @property
    def public_url(self):
        return "https://" + self.hostname

    @property
    def local_url(self):
        return f"http://127.0.0.1:{self.port}"

    @property
    def cache_type(self):
        if self.kv_cache != "auto":
            return self.kv_cache
        return "q8_0" if self.context >= 131_072 else "f16"

    @classmethod
    def load(cls, root: Path = ROOT):
        env = read_env(init_env(root))

        def value(name, default=""):
            return os.environ.get(name, env.get(name, default)).strip()

        def number(name, default, lower, upper):
            text = value(name, str(default))
            if not text.isdigit() or not lower <= int(text) <= upper:
                raise SetupError(f"{name} harus antara {lower} dan {upper}.")
            return int(text)

        salt = value("IP_HASH_SECRET")
        if not re.fullmatch(r"[a-zA-Z0-9._~-]{32,256}", salt):
            raise SetupError("IP_HASH_SECRET harus 32–256 karakter URL-safe.")
        supabase = value("SUPABASE_URL").rstrip("/")
        if supabase and not re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co", supabase):
            raise SetupError("Gunakan Project URL https://<project-ref>.supabase.co.")
        vision = value("VISION", "auto").lower()
        if vision not in ("auto", "on", "off"):
            raise SetupError("VISION harus auto, on atau off.")
        payment_env = value("MIDTRANS_ENV", "sandbox")
        if payment_env not in ("sandbox", "production"):
            raise SetupError("MIDTRANS_ENV harus sandbox atau production.")
        port = number("PORT", 8000, 1024, 65535)
        engine_port = number("ENGINE_PORT", 8081, 1024, 65535)
        if port == engine_port:
            raise SetupError("PORT dan ENGINE_PORT harus berbeda.")
        endpoint = value("HF_ENDPOINT", HUB).rstrip("/")
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path
        ):
            raise SetupError("HF_ENDPOINT harus berupa origin HTTPS.")
        token = value("HF_TOKEN")
        if endpoint != HUB and token:
            raise SetupError(
                "HF_TOKEN hanya boleh dikirim ke huggingface.co. Kosongkan untuk mirror publik."
            )
        context = number("CONTEXT_SIZE", NATIVE_CONTEXT, 2048, NATIVE_CONTEXT)
        cache = value("KV_CACHE_TYPE", "auto").lower()
        if cache not in ("auto", "f16", "q8_0", "q4_0"):
            raise SetupError("KV_CACHE_TYPE harus auto, f16, q8_0, atau q4_0.")
        mode = value("TUNNEL_MODE", "named").lower()
        host = value("TUNNEL_HOSTNAME", DEFAULT_HOSTNAME).lower()
        name = value("TUNNEL_NAME", DEFAULT_TUNNEL)
        if mode not in ("named", "quick"):
            raise SetupError("TUNNEL_MODE harus named atau quick.")
        if mode == "named":
            if (
                host == DEFAULT_HOSTNAME
                and env.get("TUNNEL_TOKEN")
                and env.get("TUNNEL_HOSTNAME", "").lower() == LEGACY_HOSTNAME
                and "TUNNEL_TOKEN" not in os.environ
            ):
                raise SetupError(
                    "TUNNEL_TOKEN di backend/.env masih terikat ke alamat lama. "
                    "Kosongkan nilai itu lalu jalankan python server.py."
                )
            labels = host.split(".")
            if (
                len(host) > 253
                or len(labels) < 3
                or not labels[-1].isalpha()
                or not all(
                    re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                    for label in labels
                )
                or host.endswith((".trycloudflare.com", ".cfargotunnel.com"))
            ):
                raise SetupError(
                    "TUNNEL_HOSTNAME harus berupa subdomain, misalnya ai.example.com, tanpa https, port, atau path."
                )
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", name):
                raise SetupError(
                    "TUNNEL_NAME harus 1–63 karakter huruf, angka, tanda hubung atau garis bawah."
                )
        return cls(
            ip_secret=salt,
            vision=vision,
            supabase_url=supabase,
            supabase_public=value("SUPABASE_PUBLISHABLE_KEY"),
            supabase_secret=value("SUPABASE_SECRET_KEY"),
            midtrans_env=payment_env,
            midtrans_server=value("MIDTRANS_SERVER_KEY"),
            midtrans_signature=value("MIDTRANS_SIGNATURE_SECRET_KEY"),
            tunnel_mode=mode,
            hostname=host,
            tunnel_name=name,
            tunnel_token=value("TUNNEL_TOKEN") if mode == "named" else "",
            port=port,
            engine_port=engine_port,
            context=context,
            kv_cache=cache,
            reserve=None
            if value("VRAM_RESERVE_MIB", "auto").lower() == "auto"
            else number("VRAM_RESERVE_MIB", 3072, 1536, 8192),
            gpu_layers=None
            if value("GPU_LAYERS", "auto").lower() == "auto"
            else number("GPU_LAYERS", 1, 1, 1024),
            gpu_index=number("GPU_INDEX", 0, 0, 127),
            quant=value("GGUF_QUANT", "auto").upper(),
            filename=value("GGUF_FILE"),
            model_dir=(
                root / Path(value("MODEL_DIR", ".runtime/models")).expanduser()
            ).resolve(),
            token=token,
            hub=endpoint,
            llama=value("LLAMA_SERVER"),
            jobs=number("BUILD_JOBS", 4, 1, 32),
        )


@dataclass(frozen=True)
class GPU:
    name: str
    total: int
    free: int
    used: int
    utilization: int | None
    temperature: int | None
    uuid: str


def gpu_info(index: int) -> GPU:
    try:
        status = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            env=child_environment(),
            check=True,
            timeout=4,
            text=True,
        )
        fields = [s.strip() for s in status.stdout.strip().split(",")]
        name, total, free, used, util, temp, uuid = fields
        return GPU(
            name,
            int(total),
            int(free),
            int(used),
            int(util) if util.isdigit() else None,
            int(temp) if temp.isdigit() else None,
            uuid,
        )
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise SetupError(
            "GPU tidak terdeteksi. Periksa nvidia-smi dan GPU_INDEX di server."
        ) from exc


def require_server(index: int) -> GPU:
    if sys.platform != "linux":
        raise SetupError("Khusus terminal Linux. Gunakan simulasi frontend di laptop.")
    gpu = gpu_info(index)
    if not re.search(r"\bA10G?\b", gpu.name, re.IGNORECASE) or gpu.total < 21000:
        raise SetupError(
            "Diperlukan NVIDIA A10 24 GB. Periksa alokasi server dan GPU_INDEX."
        )
    return gpu
