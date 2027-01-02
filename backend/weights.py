"""Select, acquire and validate exactly one revision of the requested GGUF."""

import hashlib
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath

from config import GPU, MIB, REPO, Config, SetupError, require_server

# Prefer a balanced 4-bit quantization. VRAM is a preference, not a file size limit.
PREFERENCE = (
    "Q4_K_M",
    "Q4_K_S",
    "Q4_K_XL",
    "Q4_K",
    "Q4_1",
    "Q4_0",
    "IQ4_XS",
    "IQ4_NL",
    "Q3_K_L",
    "Q3_K_M",
    "Q3_K_XL",
    "Q3_K_S",
    "IQ3_M",
    "IQ3_S",
    "IQ3_XXS",
    "Q2_K",
    "IQ2_M",
    "IQ2_S",
    "IQ2_XS",
    "IQ2_XXS",
)
SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT = re.compile(
    r"(?<![A-Z0-9])((?:I?Q[1-8]|TQ[12])(?:_[A-Z0-9]+)*|[BF]*F(?:16|32))(?![A-Z0-9])"
)
PROJECTOR = "mmproj-Qwen4-35B-A3B-BF16.gguf"
DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Part:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Selection:
    revision: str
    quant: str
    parts: tuple[Part, ...]
    projector: Part | None = None

    @property
    def files(self):
        return self.parts + ((self.projector,) if self.projector else ())

    @property
    def size(self):
        return sum(p.size for p in self.parts)

    @property
    def first(self):
        return self.parts[0].name

    def directory(self, config: Config):
        return config.model_dir / self.revision


def valid_part(part: Part) -> bool:
    return (
        isinstance(part.name, str)
        and part.name.lower().endswith(".gguf")
        and "\\" not in part.name
        and not part.name.startswith("/")
        and not any(c in ("", ".", "..") for c in part.name.split("/"))
        and all(char.isprintable() for char in part.name)
        and isinstance(part.size, int)
        and part.size > 4
        and isinstance(part.sha256, str)
        and DIGEST.fullmatch(part.sha256) is not None
    )


def catalog(revision: str, files: list[Part]) -> list[Selection]:
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise SetupError("Hub tidak memberikan revisi commit yang valid.")
    groups = {}
    for part in files:
        if not valid_part(part):
            continue
        name = PurePosixPath(part.name).name.lower()
        if any(
            skip in name
            for skip in ("mmproj", "projector", "imatrix", "vocab", "draft-model")
        ):
            continue
        match = SPLIT.fullmatch(part.name)
        if match:
            stem, idx, count = match.groups()
            index, total = int(idx), int(count)
        elif re.search(r"-\d+-of-\d+", name):
            continue
        else:
            stem, index, total = part.name[:-5], 1, 1
        groups.setdefault((stem, total), []).append((index, part))
    options = []
    for (stem, total), entries in groups.items():
        if total < 1 or len(entries) != total:
            continue
        entries.sort(key=lambda entry: entry[0])
        if any(idx != i for i, (idx, _) in enumerate(entries, 1)):
            continue
        match = QUANT.search(PurePosixPath(stem).name.upper())
        quant = match[1] if match else "CUSTOM"
        options.append(Selection(revision, quant, tuple(p for _, p in entries)))
    return sorted(options, key=lambda group: (group.size, group.first))


def budget_bytes(gpu: GPU, config: Config):
    # Keep the short-context A10 estimate. Above 16K, extrapolating this
    # overhead at 128 KiB/token would reserve over 128 GiB for a 1M window.
    # Qwen4 has 10 attention layers, 2 KV heads, 256 dimensions per head.
    # Allow 5 KiB/token for the sparse index and round up the total.
    reserve_mib = config.reserve
    if reserve_mib is None:
        reserve_mib = 2560 + max(0, min(config.context, 16384) - 4096) // 8
        kib_per_token = {"f16": 25, "q8_0": 16, "q4_0": 11}[config.cache_type]
        reserve_mib += (max(0, config.context - 16384) * kib_per_token + 1023) // 1024
    return max(0, gpu.free - reserve_mib) * MIB


def choose(options: list[Selection], config: Config, gpu: GPU):
    if not options:
        raise SetupError(
            "Tidak ada GGUF lengkap dengan ukuran dan checksum di repositori."
        )
    budget = budget_bytes(gpu, config)
    candidates = options
    if config.filename:
        candidates = [s for s in candidates if s.first == config.filename]
    elif config.quant != "AUTO":
        candidates = [s for s in candidates if s.quant == config.quant]
    else:
        candidates = [s for s in candidates if s.quant in PREFERENCE]
        candidates.sort(key=lambda s: PREFERENCE.index(s.quant))
    if not candidates:
        raise SetupError("Varian tidak ditemukan. Pilih GGUF_FILE dari daftar check.")
    for group in candidates:
        if group.size <= budget:
            return group
    # llama.cpp can keep part of the model in system memory. Stay within the
    # requested quant/file and minimize spill if no candidate fits entirely.
    return min(candidates, key=lambda group: group.size)


def readable(n: int):
    return f"{n / (1024 * MIB):.2f} GiB"


def available_ram(meminfo=Path("/proc/meminfo"), cgroup=Path("/sys/fs/cgroup")):
    """Best-effort Linux estimate, accounting for notebook container limits."""
    estimates = []
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                estimates.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    for directory, limit_name, usage_name in (
        (cgroup, "memory.max", "memory.current"),
        (cgroup / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ):
        try:
            limit = int((directory / limit_name).read_text().strip())
            used = int((directory / usage_name).read_text().strip())
        except (OSError, ValueError):
            continue
        # cgroup v1 represents unlimited memory with a very large integer.
        if 0 < limit < 2**60 and used >= 0:
            estimates.append(max(0, limit - used))
    return min(estimates, default=None)


def report_placement(group: Selection, config: Config, gpu: GPU):
    budget = budget_bytes(gpu, config)
    difference = group.size - budget
    if difference <= 0:
        return
    print(
        f"GPU + RAM · GGUF {readable(group.size)} · anggaran VRAM {readable(budget)} · "
        f"selisih {readable(difference)}. Tetap lanjut dengan llama.cpp."
    )
    ram = available_ram()
    if ram is not None:
        print(f"Perkiraan RAM server yang masih tersedia {readable(ram)}.")
        if ram < difference:
            print(
                "Peringatan: RAM terbatas. Pemuatan bisa lambat atau proses dihentikan sistem."
            )
    print(
        "Pembagian bobot aktual ditentukan saat model dimuat. Sisakan RAM untuk inferensi."
    )


def disk_check(group: Selection, config: Config):
    target = group.directory(config)
    target.mkdir(parents=True, exist_ok=True)
    required = 0
    for part in group.files:
        path = target / part.name
        if not path.is_file() or path.stat().st_size != part.size:
            required += part.size
    free = shutil.disk_usage(target).free
    print(f"Disk kosong {readable(free)} · berkas baru {readable(required)}")
    if free < required + 1024 * MIB:
        raise SetupError("Ruang disk kurang. Sediakan ukuran unduhan ditambah 1 GiB.")


def hub_error(exc: Exception):
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return SetupError(
            "Akses Hub ditolak. Periksa izin repositori dan HF_TOKEN di server."
        )
    if status == 404:
        return SetupError(
            f"Repositori atau berkas tidak ditemukan di Hub untuk {REPO}."
        )
    return SetupError(
        f"Hub gagal diakses ({status or type(exc).__name__}). Periksa koneksi server dan HF_ENDPOINT."
    )


def inspect_hub(config: Config) -> Selection:
    gpu = require_server(config.gpu_index)
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

    print(
        f"{gpu.name} · VRAM bebas {readable(gpu.free * MIB)} · anggaran {readable(budget_bytes(gpu, config))}"
    )
    print(f"Sumber {config.hub}/{REPO}")
    try:
        info = HfApi(endpoint=config.hub, token=config.token or False).model_info(
            REPO,
            files_metadata=True,
            timeout=35,
        )
    except Exception as exc:
        raise hub_error(exc) from exc
    entries = []
    for file in info.siblings or []:
        if not file.rfilename.lower().endswith(".gguf"):
            continue
        lfs = file.lfs
        digest = (
            lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        )
        entries.append(Part(file.rfilename, file.size or 0, digest or ""))
    options = catalog(info.sha, entries)
    for group in options:
        print(f"  {group.quant:<12} {readable(group.size):>11}  {group.first}")
    selected = choose(options, config, gpu)
    if config.vision != "off":
        projector = next(
            (p for p in entries if valid_part(p) and p.name == PROJECTOR), None
        )
        if not projector and config.vision == "on":
            raise SetupError(
                f"Proyektor gambar {PROJECTOR} tidak tersedia di revisi ini."
            )
        if projector:
            selected = replace(selected, projector=projector)
            print(f"Gambar aktif · {projector.name} · {readable(projector.size)} · CPU")
        else:
            print("Proyektor gambar tidak tersedia. Melanjutkan dengan teks.")
    report_placement(selected, config, gpu)
    print(
        f"Pilihan {selected.first} · {len(selected.parts)} bagian · revisi {selected.revision}"
    )
    for part in selected.files:
        url = hf_hub_url(
            REPO, part.name, revision=selected.revision, endpoint=config.hub
        )
        try:
            headers = get_hf_file_metadata(
                url, token=config.token or False, timeout=35, endpoint=config.hub
            )
        except Exception as exc:
            raise hub_error(exc) from exc
        if headers.size is not None and headers.size != part.size:
            raise SetupError(f"Ukuran metadata tidak konsisten untuk {part.name}.")
    disk_check(selected, config)
    return selected


def verify(path: Path, part: Part):
    if not path.is_file() or path.stat().st_size != part.size:
        raise SetupError(f"Berkas belum lengkap: {part.name}. Jalankan download.")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise SetupError(f"Header GGUF tidak valid: {part.name}.")
        handle.seek(0)
        for chunk in iter(lambda: handle.read(8 * MIB), b""):
            digest.update(chunk)
    if digest.hexdigest() != part.sha256:
        raise SetupError(
            f"SHA-256 tidak cocok: {part.name}. Pindahkan berkas rusak dan jalankan download lagi."
        )


def download(config: Config, group: Selection):
    choose([group], config, require_server(config.gpu_index))
    from huggingface_hub import hf_hub_download

    target = group.directory(config)
    disk_check(group, config)
    for part in group.files:
        path = target / part.name
        if not path.is_file() or path.stat().st_size != part.size:
            try:
                hf_hub_download(
                    repo_id=REPO,
                    filename=part.name,
                    revision=group.revision,
                    local_dir=target,
                    token=config.token or False,
                    endpoint=config.hub,
                    etag_timeout=35,
                )
            except Exception as exc:
                raise hub_error(exc) from exc
        print(f"Memverifikasi {part.name}")
        verify(path, part)
    tmp = config.model_dir / "selection.partial"
    tmp.write_text(
        json.dumps({"repo": REPO, **asdict(group)}, indent=2), encoding="utf-8"
    )
    os.replace(tmp, config.model_dir / "selection.json")
    print("Seluruh bagian GGUF terverifikasi.")


def offline(config: Config) -> Selection:
    gpu = require_server(config.gpu_index)
    try:
        data = json.loads(
            (config.model_dir / "selection.json").read_text(encoding="utf-8")
        )
        if data["repo"] != REPO:
            raise ValueError
        groups = catalog(data["revision"], [Part(**item) for item in data["parts"]])
        projector = Part(**data["projector"]) if data.get("projector") else None
        if projector and (not valid_part(projector) or projector.name != PROJECTOR):
            raise ValueError
        if len(groups) != 1 or len(groups[0].parts) != len(data["parts"]):
            raise ValueError
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise SetupError(
            "Manifest lokal tidak valid. Jalankan start atau download terlebih dahulu."
        ) from exc
    group = choose(groups, config, gpu)
    if config.vision == "on" and not projector:
        raise SetupError("Jalankan download untuk menambahkan proyektor gambar.")
    if config.vision != "off":
        group = replace(group, projector=projector)
    report_placement(group, config, gpu)
    for part in group.files:
        verify(group.directory(config) / part.name, part)
    return group
