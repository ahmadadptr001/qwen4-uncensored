"""Offline fixtures only. No model, GPU, or real Hub is accessed."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from config import (
    GPU,
    MIB,
    NATIVE_CONTEXT,
    REPO,
    ROOT,
    Config,
    SetupError,
    gpu_info,
    read_env,
    require_server,
)
from engine import command, environment
from weights import (
    PROJECTOR,
    Part,
    Selection,
    available_ram,
    budget_bytes,
    catalog,
    choose,
    disk_check,
    download,
    inspect_hub,
    offline,
    report_placement,
    verify,
)

REVISION = "d" * 40
PAYLOAD = b"GGUFstub"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
PART = Part("qwen-Q4_K_M.gguf", len(PAYLOAD), DIGEST)
GPU_FIXTURE = GPU("NVIDIA A10", 23028, 22500, 528, 3, 44, "GPU-example")
CONFIG = Config(ip_secret="a" * 40, context=8192)
GROUP = Selection(REVISION, "Q4_K_M", (PART,))
SERVER_GPU = replace(GPU_FIXTURE, free=22712, used=316)
SERVER_PART = Part(
    "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", round(33.53 * 1024 * MIB), DIGEST
)
SERVER_GROUP = Selection(REVISION, "Q4_K_M", (SERVER_PART,))


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.bash = shutil.which("bash")
        if os.name == "nt" and (git := shutil.which("git")):
            git_bash = Path(git).parent.parent / "bin" / "bash.exe"
            if git_bash.is_file():
                self.bash = str(git_bash)
        if not self.bash:
            self.skipTest("Bash tidak tersedia")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.backend = Path(folder.name) / "mock backend"
        self.backend.mkdir()
        shutil.copyfile(ROOT / "run.sh", self.backend / "run.sh")
        (self.backend / "modelscope.sh").write_text(
            'echo "$@" >> steps\nif [[ "$1" == "$FAIL_STEP" ]]; then exit 42; fi\n',
            encoding="utf-8",
            newline="\n",
        )

    def run_script(self, *, fail="", from_root=False, args=()):
        result = subprocess.run(
            [self.bash, "mock backend/run.sh" if from_root else "run.sh", *args],
            cwd=self.backend.parent if from_root else self.backend,
            env={**os.environ, "FAIL_STEP": fail},
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        steps = self.backend / "steps"
        return (
            result.returncode,
            steps.read_text().splitlines() if steps.exists() else [],
        )

    def test_runs_from_project_root_and_backend(self):
        self.assertEqual(
            self.run_script(from_root=True), (0, ["init", "check", "start"])
        )
        self.assertEqual(self.run_script(), (0, ["init", "check", "start"] * 2))

    def test_stops_on_failed_init(self):
        self.assertEqual(self.run_script(fail="init"), (42, ["init"]))

    def test_stops_on_failed_check(self):
        self.assertEqual(self.run_script(fail="check"), (42, ["init", "check"]))

    def test_forwards_start_exit_code(self):
        self.assertEqual(
            self.run_script(fail="start"), (42, ["init", "check", "start"])
        )

    def test_unexpected_arguments_cannot_start_a_download(self):
        self.assertEqual(self.run_script(args=("check",)), (2, []))


class ConfigTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / ".env.example").write_text(
            "API_KEY=\nPORT=8000\n", encoding="utf-8"
        )

    def test_generates_random_ip_secret_once(self):
        first = Config.load(self.folder)
        second = Config.load(self.folder)
        self.assertEqual(first.ip_secret, second.ip_secret)
        self.assertGreater(len(first.ip_secret), 31)
        self.assertNotIn(first.ip_secret, repr(first))

    def test_public_env_examples_and_key_initialization(self):
        sample = ROOT / ".env.examples"
        values = read_env(sample)
        self.assertEqual(values, read_env(ROOT / ".env.example"))
        self.assertNotIn("API_KEY", values)
        self.assertEqual(values["SUPABASE_SECRET_KEY"], "")
        self.assertEqual(values["MIDTRANS_SERVER_KEY"], "")
        self.assertEqual(values["HF_TOKEN"], "")
        env = self.folder / ".env"
        env.write_bytes(sample.read_bytes())
        config = Config.load(self.folder)
        self.assertGreater(len(config.ip_secret), 31)
        self.assertEqual(config.ip_secret, Config.load(self.folder).ip_secret)
        self.assertEqual(config.context, 1_048_576)
        self.assertEqual(config.cache_type, "q8_0")
        self.assertEqual(config.model_dir, self.folder / ".runtime" / "models")

    def test_previous_generated_defaults_upgrade_exactly_once(self):
        path = self.folder / ".env"
        for header in [
            '# Disalin otomatis ke .env oleh "bash modelscope.sh init".',
            '# Disalin otomatis ke .env oleh "python server.py".',
            "# Qwen Uncensored API | NVIDIA A10 24 GB | ModelScope",
        ]:
            key = "k" * 40
            old = f"{header}\nAPI_KEY={key}\nPORT=9876\nCONTEXT_SIZE=8192\nHF_TOKEN=example\n"
            path.write_text(old, encoding="utf-8")
            with patch("sys.stderr", new_callable=io.StringIO) as log:
                config = Config.load(self.folder)
            self.assertEqual(config.context, NATIVE_CONTEXT)
            self.assertNotEqual(config.ip_secret, key)
            self.assertNotIn(key, log.getvalue())
            self.assertEqual(config.token, "example")
            self.assertEqual(config.port, 9876)
            upgraded = path.read_text(encoding="utf-8")
            self.assertEqual(upgraded.count("CONTEXT_SIZE=1048576"), 1)
            path.write_text(
                upgraded.replace("CONTEXT_SIZE=1048576", "CONTEXT_SIZE=8192"),
                encoding="utf-8",
            )
            self.assertEqual(Config.load(self.folder).context, 8192)

    def test_preserves_custom_files_and_explicit_context(self):
        path = self.folder / ".env"
        for header, n in [
            ("# Manual", 8192),
            ("# Disalin otomatis ke .env oleh script", 32768),
        ]:
            original = f"{header}\nAPI_KEY={'x' * 40}\nCONTEXT_SIZE={n}\n"
            path.write_text(original, encoding="utf-8")
            self.assertEqual(Config.load(self.folder).context, n)
            self.assertTrue(path.read_text(encoding="utf-8").startswith(original))
        with patch.dict(os.environ, {"CONTEXT_SIZE": "1000000"}):
            self.assertEqual(Config.load(self.folder).context, 1_000_000)

    def test_long_context_uses_quantized_cache_and_full_slot(self):
        default = Config.load(self.folder)
        self.assertEqual(default.context, NATIVE_CONTEXT)
        for size, cache, expected in [
            (1_048_576, "auto", "q8_0"),
            (8192, "auto", "f16"),
            (131072, "q4_0", "q4_0"),
            (1_048_576, "f16", "f16"),
        ]:
            config = replace(default, context=size, kv_cache=cache)
            args = command(
                config, SERVER_GROUP, Path("llama-server"), Path("engine.key")
            )
            self.assertEqual(args[args.index("--ctx-size") + 1], str(size))
            self.assertEqual(
                args[args.index("--flash-attn") + 1],
                "auto" if expected == "f16" else "on",
            )
            for flag in ("--cache-type-k", "--cache-type-v"):
                self.assertEqual(args[args.index(flag) + 1], expected)
            if size >= 131072:
                self.assertEqual(args[args.index("--cache-ram") + 1], "0")
        self.assertLess(
            budget_bytes(SERVER_GPU, default), budget_bytes(SERVER_GPU, CONFIG)
        )
        self.assertGreater(budget_bytes(SERVER_GPU, default), 0)
        self.assertEqual(choose([SERVER_GROUP], default, SERVER_GPU), SERVER_GROUP)

    def test_context_accepts_native_range(self):
        for n in [2048, 16384, 32768, 131072, 1_048_576]:
            with (
                self.subTest(context=n),
                patch.dict(os.environ, {"CONTEXT_SIZE": str(n)}),
            ):
                config = Config.load(self.folder)
                self.assertEqual(config.context, n)

    def test_rejects_invalid_config(self):
        for changes in [
            {"PORT": "8081"},
            {"CONTEXT_SIZE": "1048832"},
            {"CONTEXT_SIZE": "1792"},
            {"CONTEXT_SIZE": "1048577"},
            {"KV_CACHE_TYPE": "invalid"},
            {"GPU_LAYERS": "all"},
            {"GPU_LAYERS": "0"},
            {"GPU_LAYERS": "-1"},
            {"GPU_LAYERS": "3.5"},
            {"IP_HASH_SECRET": "short"},
            {"SUPABASE_URL": "https://wrong.example.org"},
            {"MIDTRANS_ENV": "invalid"},
            {"HF_ENDPOINT": "http://untrusted.invalid"},
            {"HF_ENDPOINT": "https://alternate.invalid", "HF_TOKEN": "dummy"},
            {"BUILD_JOBS": "-2"},
            {"GPU_INDEX": "x"},
        ]:
            with (
                self.subTest(fields=changes),
                patch.dict(os.environ, changes),
                self.assertRaises(SetupError),
            ):
                Config.load(self.folder)

    def test_non_linux_guard_precedes_gpu_and_hub(self):
        with (
            patch("config.sys.platform", "win32"),
            patch("config.gpu_info") as read,
            self.assertRaises(SetupError),
        ):
            inspect_hub(CONFIG)
        read.assert_not_called()

    def test_wrong_gpu_rejected(self):
        with (
            patch("config.sys.platform", "linux"),
            patch(
                "config.gpu_info", return_value=replace(GPU_FIXTURE, name="NVIDIA A100")
            ),
            self.assertRaises(SetupError),
        ):
            require_server(0)

    def test_metrics_unavailable_values(self):
        row = "NVIDIA A10, 23028, 21000, 2028, [N/A], 48, GPU-test"
        with patch("config.subprocess.run", return_value=SimpleNamespace(stdout=row)):
            info = gpu_info(0)
        self.assertIsNone(info.utilization)
        self.assertEqual(info.temperature, 48)

    def test_llama_is_loopback_scoped_and_receives_no_external_secrets(self):
        with patch.dict(
            os.environ,
            {"HF_TOKEN": "secret", "API_KEY": "secret", "LLAMA_ARG_HOST": "bad"},
        ):
            proc = environment(GPU_FIXTURE)
        self.assertEqual(proc, {"CUDA_VISIBLE_DEVICES": "GPU-example"})
        args = command(CONFIG, GROUP, Path("llama-server"), Path("test.key"))
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--parallel") + 1], "1")
        self.assertIn("--api-key-file", args)
        self.assertNotIn(CONFIG.ip_secret, args)

    def test_existing_env_automatically_uses_gpu_and_ram(self):
        config = Config.load(self.folder)
        self.assertIsNone(config.gpu_layers)
        args = command(config, SERVER_GROUP, Path("llama-server"), Path("engine.key"))
        self.assertEqual(args[args.index("--fit") + 1], "on")
        self.assertEqual(args[args.index("--fit-target") + 1], "1536")
        self.assertNotIn("--gpu-layers", args)
        self.assertNotIn("--cpu-moe", args)
        self.assertNotIn("--mlock", args)

    def test_manual_layer_limit_is_independent_of_fit_margin(self):
        with patch.dict(os.environ, {"GPU_LAYERS": "16", "VRAM_RESERVE_MIB": "4096"}):
            config = Config.load(self.folder)
        args = command(config, SERVER_GROUP, Path("llama-server"), Path("engine.key"))
        self.assertEqual(args[args.index("--fit") + 1], "off")
        self.assertEqual(args[args.index("--gpu-layers") + 1], "16")
        self.assertNotIn("--fit-target", args)
        auto = command(
            replace(config, gpu_layers=None),
            SERVER_GROUP,
            Path("llama-server"),
            Path("engine.key"),
        )
        self.assertEqual(auto[auto.index("--fit-target") + 1], "4096")
        self.assertNotIn("--gpu-layers", auto)


class SelectionTests(unittest.TestCase):
    def test_ignores_projectors_incomplete_splits_and_paths(self):
        invalid = [
            "../other.gguf",
            "a/../../x.gguf",
            "/tmp/test.gguf",
            "a\\x.gguf",
            "mmproj-F16.gguf",
            "vocab.gguf",
            "catalog.md",
            "x-Q5_K_S-00001-of-00002.gguf",
            "x-Q4-1-of-3.gguf",
        ]
        options = catalog(
            REVISION,
            [replace(PART, name=x) for x in invalid] + [replace(PART, sha256=""), PART],
        )
        self.assertEqual(options, [GROUP])

    def test_split_sorting_and_exact_quant(self):
        parts = [
            replace(PART, name=f"files/Qwen-Q4_K_M-0000{n}-of-00002.gguf")
            for n in (2, 1)
        ]
        groups = catalog(REVISION, parts)
        self.assertEqual(groups[0].quant, "Q4_K_M")
        self.assertEqual(groups[0].size, 2 * PART.size)
        self.assertIn("00001", groups[0].first)
        self.assertEqual(
            choose(groups, replace(CONFIG, filename=groups[0].first), GPU_FIXTURE),
            groups[0],
        )
        with self.assertRaises(SetupError):
            choose(groups, replace(CONFIG, quant="Q4"), GPU_FIXTURE)

    def test_auto_respects_vram_and_does_not_choose_unrecognized_names(self):
        small = replace(PART, name="qwen-Q3_K_M.gguf", size=16000 * MIB)
        medium = replace(PART, size=19000 * MIB)
        large = replace(PART, name="qwen-Q8_0.gguf", size=35000 * MIB)
        unknown = replace(PART, name="qwen-test.gguf", size=10000 * MIB)
        groups = catalog(REVISION, [small, medium, large, unknown])
        self.assertEqual(choose(groups, CONFIG, GPU_FIXTURE).quant, "Q4_K_M")
        self.assertEqual(
            choose(groups, replace(CONFIG, context=16384), GPU_FIXTURE).quant, "Q3_K_M"
        )
        self.assertEqual(
            choose(groups, CONFIG, replace(GPU_FIXTURE, free=19600)).quant, "Q3_K_M"
        )
        self.assertEqual(
            choose(groups, CONFIG, replace(GPU_FIXTURE, free=12000)).quant, "Q3_K_M"
        )
        with self.assertRaises(SetupError):
            choose(catalog(REVISION, [unknown]), CONFIG, GPU_FIXTURE)
        with self.assertRaises(SetupError):
            choose([], CONFIG, GPU_FIXTURE)
        self.assertEqual(budget_bytes(replace(GPU_FIXTURE, free=512), CONFIG), 0)

    def test_a10_33_gib_gguf_selected_even_with_19_gib_budget(self):
        self.assertEqual(choose([SERVER_GROUP], CONFIG, SERVER_GPU), SERVER_GROUP)
        smaller = replace(GROUP, quant="Q3_K_S")
        options = [smaller, SERVER_GROUP]
        self.assertEqual(choose(options, CONFIG, SERVER_GPU), smaller)
        for config in [
            replace(CONFIG, quant="Q4_K_M"),
            replace(CONFIG, filename=SERVER_PART.name),
        ]:
            self.assertEqual(choose(options, config, SERVER_GPU), SERVER_GROUP)

    def test_host_memory_reading_accounts_for_container_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meminfo = folder / "meminfo"
            self.assertIsNone(available_ram(meminfo, folder))
            meminfo.write_text("MemAvailable: 67108864 kB\n")
            self.assertEqual(available_ram(meminfo, folder), 65536 * MIB)
            (folder / "memory.max").write_text("max")
            (folder / "memory.current").write_text(str(1024 * MIB))
            self.assertEqual(available_ram(meminfo, folder), 65536 * MIB)
            (folder / "memory.max").write_text(str(20480 * MIB))
            self.assertEqual(available_ram(meminfo, folder), 19456 * MIB)
            (folder / "memory.max").write_text("max")
            legacy = folder / "memory"
            legacy.mkdir()
            (legacy / "memory.limit_in_bytes").write_text(str(20480 * MIB))
            (legacy / "memory.usage_in_bytes").write_text(str(4096 * MIB))
            self.assertEqual(available_ram(meminfo, folder), 16384 * MIB)

    def test_low_ram_is_a_warning_not_a_file_size_veto(self):
        with (
            patch("weights.available_ram", return_value=512 * MIB),
            redirect_stdout(io.StringIO()) as output,
        ):
            report_placement(SERVER_GROUP, CONFIG, SERVER_GPU)
        self.assertIn("Peringatan", output.getvalue())
        self.assertIn("Tetap lanjut", output.getvalue())
        with (
            patch("weights.available_ram", return_value=None),
            redirect_stdout(io.StringIO()) as output,
        ):
            report_placement(SERVER_GROUP, CONFIG, SERVER_GPU)
        self.assertIn("GPU + RAM", output.getvalue())

    def test_invalid_revision_rejected(self):
        with self.assertRaises(SetupError):
            catalog("../../bad", [PART])

    def test_insufficient_disk(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("weights.shutil.disk_usage", return_value=SimpleNamespace(free=20)),
            self.assertRaises(SetupError),
        ):
            disk_check(GROUP, replace(CONFIG, model_dir=Path(temp)))

    def test_signature_size_and_hash_must_all_match(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mock.bin"
            for bad in [b"GG", b"HTMLstub", b"GGUFxxxx"]:
                path.write_bytes(bad)
                with self.assertRaises(SetupError):
                    verify(path, PART)
            path.write_bytes(PAYLOAD)
            verify(path, PART)


class MockHubTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.conf = replace(CONFIG, model_dir=Path(temp.name))
        self.hub = Mock()
        self.hub.HfApi.return_value.model_info.return_value = SimpleNamespace(
            sha=REVISION,
            siblings=[
                SimpleNamespace(
                    rfilename=PART.name, size=PART.size, lfs={"sha256": DIGEST}
                )
            ],
        )
        self.hub.get_hf_file_metadata.return_value = SimpleNamespace(size=PART.size)
        for stub in (
            patch.dict(sys.modules, {"huggingface_hub": self.hub}),
            patch("weights.require_server", return_value=GPU_FIXTURE),
            patch(
                "weights.shutil.disk_usage", return_value=SimpleNamespace(free=1024**4)
            ),
        ):
            stub.start()
            self.addCleanup(stub.stop)

    def test_check_only_uses_metadata(self):
        self.assertEqual(inspect_hub(self.conf), GROUP)
        self.hub.HfApi.return_value.model_info.assert_called_once_with(
            REPO, files_metadata=True, timeout=35
        )
        self.hub.get_hf_file_metadata.assert_called_once()
        self.hub.hf_hub_download.assert_not_called()

    def test_matching_projector_pinned_verified_and_loaded_with_cpu_offload(self):
        siblings = self.hub.HfApi.return_value.model_info.return_value.siblings
        siblings.append(
            SimpleNamespace(rfilename=PROJECTOR, size=PART.size, lfs={"sha256": DIGEST})
        )
        selected = inspect_hub(self.conf)
        self.hub.hf_hub_download.assert_not_called()
        self.assertEqual(selected.first, PART.name)
        self.assertEqual(selected.projector.name, PROJECTOR)
        self.assertEqual(len(selected.files), 2)

        def write_stub(**kw):
            (kw["local_dir"] / kw["filename"]).write_bytes(PAYLOAD)

        self.hub.hf_hub_download.side_effect = write_stub
        download(self.conf, selected)
        calls = self.hub.hf_hub_download.call_args_list
        self.assertEqual([c.kwargs["revision"] for c in calls], [REVISION, REVISION])
        self.assertEqual([c.kwargs["filename"] for c in calls], [PART.name, PROJECTOR])
        self.assertEqual(offline(self.conf), selected)
        args = command(self.conf, selected, Path("llama-server"), Path("engine.key"))
        self.assertEqual(Path(args[args.index("--mmproj") + 1]).name, PROJECTOR)
        self.assertIn("--no-mmproj-offload", args)
        self.assertEqual(args[args.index("--image-max-tokens") + 1], "1536")
        text = replace(self.conf, vision="off")
        self.assertEqual(inspect_hub(text), GROUP)
        self.assertEqual(offline(text), GROUP)
        self.assertNotIn("--mmproj", command(text, GROUP, Path("server"), Path("key")))
        (selected.directory(self.conf) / PROJECTOR).write_bytes(b"GGUFxxxx")
        with self.assertRaises(SetupError):
            offline(self.conf)

    def test_vision_on_requires_compatible_projector_and_space(self):
        forced = replace(self.conf, vision="on")
        with self.assertRaisesRegex(SetupError, "Proyektor"):
            inspect_hub(forced)
        siblings = self.hub.HfApi.return_value.model_info.return_value.siblings
        siblings.append(
            SimpleNamespace(rfilename=PROJECTOR, size=PART.size, lfs={"sha256": DIGEST})
        )
        with (
            patch(
                "weights.shutil.disk_usage",
                return_value=SimpleNamespace(free=1024**3 + PART.size),
            ),
            self.assertRaisesRegex(SetupError, "disk"),
        ):
            inspect_hub(forced)
        self.hub.hf_hub_download.assert_not_called()

    def test_server_log_scenario_through_check_download_and_serve(self):
        sibling = self.hub.HfApi.return_value.model_info.return_value.siblings[0]
        sibling.rfilename = SERVER_PART.name
        sibling.size = SERVER_PART.size
        self.hub.get_hf_file_metadata.return_value.size = SERVER_PART.size
        with (
            patch("weights.require_server", return_value=SERVER_GPU),
            patch("weights.available_ram", return_value=19 * 1024 * MIB),
            patch("weights.verify") as verify_mock,
            redirect_stdout(io.StringIO()) as output,
        ):
            selected = inspect_hub(self.conf)
            self.hub.hf_hub_download.assert_not_called()
            self.assertEqual(selected, SERVER_GROUP)
            download(self.conf, selected)
            self.hub.hf_hub_download.assert_called_once()
            self.assertEqual(
                self.hub.hf_hub_download.call_args.kwargs["filename"], SERVER_PART.name
            )
            self.assertEqual(offline(self.conf), selected)
            self.assertEqual(verify_mock.call_count, 2)
        for text in ["22.18 GiB", "19.18 GiB", "33.53 GiB", "14.35 GiB", "GPU + RAM"]:
            self.assertIn(text, output.getvalue())

    def test_hybrid_does_not_skip_disk_or_metadata_checks(self):
        sibling = self.hub.HfApi.return_value.model_info.return_value.siblings[0]
        sibling.size = SERVER_PART.size
        with patch("weights.available_ram", return_value=None):
            with self.assertRaisesRegex(SetupError, "metadata"):
                inspect_hub(self.conf)
            self.hub.get_hf_file_metadata.return_value.size = SERVER_PART.size
            with (
                patch(
                    "weights.shutil.disk_usage",
                    return_value=SimpleNamespace(free=30 * 1024 * MIB),
                ),
                self.assertRaisesRegex(SetupError, "disk"),
            ):
                inspect_hub(self.conf)
        self.hub.hf_hub_download.assert_not_called()

    def test_revision_pinned_reuse_and_offline(self):
        def fake_file(**options):
            (options["local_dir"] / options["filename"]).write_bytes(PAYLOAD)

        self.hub.hf_hub_download.side_effect = fake_file
        download(self.conf, GROUP)
        download(self.conf, GROUP)
        self.hub.hf_hub_download.assert_called_once()
        self.assertEqual(
            self.hub.hf_hub_download.call_args.kwargs["revision"], REVISION
        )
        self.assertEqual(offline(self.conf), GROUP)
        self.hub.HfApi.assert_not_called()
        manifest = self.conf.model_dir / "selection.json"
        changed = json.loads(manifest.read_text())
        changed["parts"][0]["name"] = "../elsewhere.gguf"
        manifest.write_text(json.dumps(changed))
        with self.assertRaises(SetupError):
            offline(self.conf)

    def test_no_manifest_if_gguf_validation_fails(self):
        self.hub.hf_hub_download.side_effect = lambda **kw: (
            kw["local_dir"] / kw["filename"]
        ).write_bytes(b"GGUFxxxx")
        with self.assertRaises(SetupError):
            download(self.conf, GROUP)
        self.assertFalse((self.conf.model_dir / "selection.json").exists())

    def test_unavailable_repo_no_fallback_and_no_token_leak(self):
        for code in [401, 403, 404, 500]:
            exc = RuntimeError("sensitive-token")
            exc.response = SimpleNamespace(status_code=code)
            self.hub.HfApi.return_value.model_info.side_effect = exc
            with self.assertRaises(SetupError) as caught:
                inspect_hub(self.conf)
            self.assertNotIn("sensitive-token", str(caught.exception))
        self.hub.hf_hub_download.assert_not_called()
