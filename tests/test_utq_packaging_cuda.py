# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for CUDA wheel builds, encoder discovery and unified-memory reporting."""
from __future__ import annotations

import contextlib
import hashlib
import io
from itertools import combinations
import json
import os
import pathlib
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from utq import _native, cli
from utq._core import enc_common
from utq.cli import cmd_doctor
from utq.encode import cuda
from utq.pack import constants

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_wheels.sh"


class TestCudaWheelLookup(unittest.TestCase):
    def test_cuda_abi_version(self):
        header = SCRIPT.parents[1] / "kernels/cuda/utq_cuda_runtime.h"
        self.assertRegex(header.read_text(), r"(?m)^#define UTQ_CUDA_ABI_VERSION\s+3u$")

    def test_gate_four_venv_lib64_symlink(self):
        assertion = next(line for line in SCRIPT.read_text().splitlines() if line.startswith("assert enc == "))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = root / "lib" / "utq" / "_libs" / "libutq_trellis_enc.so"
            lib.parent.mkdir(parents=True)
            lib.touch()
            (root / "lib64").symlink_to("lib", target_is_directory=True)
            package = SimpleNamespace(__file__=root / "lib64" / "utq" / "__init__.py")
            scope = dict(utq=package, pathlib=pathlib, enc=lib.resolve())
            exec(assertion, scope)
            with self.assertRaises(AssertionError):
                exec(assertion, dict(scope, enc=root / lib.name))

    def test_sm121_runtime_and_encoder_without_compiler(self):
        self.assertIn(121, _native._BUNDLED_CUDA_SMS)
        env = {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_CUDA_ENCODER_LIB": ""}
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(os.environ, env),
            patch.object(_native, "_pkg_dir", return_value=Path(td)),
            patch.object(cuda, "_pkg_dir", return_value=Path(td)),
            patch.object(cuda, "find_nvcc", side_effect=AssertionError("unexpected compiler probe")),
            patch.object(cuda, "detect_cuda_arch", side_effect=AssertionError("unexpected device probe")),
            patch.object(enc_common, "locate_cuda_encoder_sources", side_effect=AssertionError("unexpected sources")),
        ):
            libs = Path(td) / "_libs"
            libs.mkdir()
            runtime = libs / "libutq_cuda_runtime.so"
            runtime.touch()
            self.assertEqual(_native.resolve_cuda_runtime(auto_build=False, arch="sm_121a").path, runtime)
            encoder = libs / "libutq_trellis_enc.so"
            encoder.touch()
            self.assertEqual(cuda.ensure_libutq_enc(), encoder)
            encoder = encoder.rename(libs / "libutq_enc.so")
            self.assertEqual(cuda.ensure_libutq_enc(), encoder)
            with patch.object(_native, "_bundled_elf_machine_matches", return_value=False):
                self.assertIsNone(_native.resolve_cuda_encoder())

    def test_encoder_minimum_sm_checks_selected_device_without_probing_for_hashes(self):
        capability = Mock(side_effect=lambda device: (7, 5) if device == 1 else (8, 0))
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, get_device_capability=capability))
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(os.environ, {"UTQ_CUDA_ENCODER_LIB": "", "UTQ_CUDA_ARCH": ""}),
            patch.dict(sys.modules, {"torch": torch}),
            patch.object(cuda, "_pkg_dir", return_value=Path(td)),
            patch.object(enc_common, "collect_encoder_provenance_files", return_value=[]),
        ):
            lib = Path(td) / "_libs" / "libutq_trellis_enc.so"
            lib.parent.mkdir()
            lib.write_bytes(b"wheel")
            with self.assertRaisesRegex(RuntimeError, "sm_75"):
                cuda.ensure_libutq_enc(device_id=1)
            capability.assert_called_once_with(1)
            self.assertEqual(cuda.ensure_libutq_enc(device_id=0), lib)
            capability.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "sm_70"):
                cuda.ensure_libutq_enc(arch="sm_70")
            with patch.dict(os.environ, {"UTQ_CUDA_ARCH": "compute_75"}):
                with self.assertRaisesRegex(RuntimeError, "compute_75"):
                    _native.resolve_cuda_encoder(Path(td))
                self.assertEqual(len(cuda.get_encoder_source_tag()), 12)
            capability.assert_not_called()

    def test_encoder_override_and_wheel_provenance(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(os.environ, {"UTQ_CUDA_ENCODER_LIB": "", "UTQ_SCALE_REFIT": "1"}),
            patch.object(cuda, "_pkg_dir", return_value=Path(td)),
            patch.object(enc_common, "collect_encoder_provenance_files", return_value=[Path(td) / "dep.py"]),
        ):
            lib = Path(td) / "_libs" / "libutq_trellis_enc.so"
            lib.parent.mkdir()
            lib.write_bytes(b"wheel")
            (Path(td) / "dep.py").write_bytes(b"python")
            digest = hashlib.sha256(b"lib_wheel:wheeldep.py\x00python").hexdigest()[:12]
            self.assertEqual(cuda.get_encoder_source_tag(), digest)
            lib.write_bytes(b"changed")
            self.assertNotEqual(cuda.get_encoder_source_tag(), digest)
            override = Path(td) / "override.so"
            with patch.dict(os.environ, {"UTQ_CUDA_ENCODER_LIB": str(override)}):
                for resolve in (cuda.ensure_libutq_enc, cuda.get_encoder_source_tag):
                    with self.assertRaisesRegex(FileNotFoundError, "UTQ_CUDA_ENCODER_LIB"):
                        resolve()
                override.write_bytes(b"wheel")
                self.assertEqual(cuda.ensure_libutq_enc(), override)
                digest = hashlib.sha256(b"ext:wheeldep.py\x00python").hexdigest()[:12]
                self.assertEqual(cuda.get_encoder_source_tag(), "ext_" + digest)


class TestUnifiedMemory(unittest.TestCase):
    def _doctor(self, torch, *args, row="NVIDIA GB10, [N/A], 12.1, 580.0"):
        output = io.StringIO()
        with (
            patch.object(cmd_doctor.shutil, "which", return_value="nvidia-smi"),
            patch.object(cmd_doctor, "_run_cmd", return_value=row),
            patch.object(cmd_doctor, "_probe_cublas_available", return_value=None),
            patch.object(cmd_doctor, "_probe_vllm_plugin_registered", return_value=False),
            patch.dict(sys.modules, {"torch": torch}),
            contextlib.redirect_stdout(output),
        ):
            cli.main(["doctor", "--json", *args])
        return json.loads(output.getvalue())["hardware"]

    def test_cuda_device_capacity_takes_precedence(self):
        props = Mock(return_value=SimpleNamespace(total_memory=119 << 30))
        torch = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=props))
        with patch.object(cmd_doctor, "linux_host_ram_gib", return_value=(128, 92)):
            hw = self._doctor(torch)
        props.assert_called_once_with(0)
        self.assertIs(hw["unified_memory"], True)
        self.assertEqual(hw["vram_gib"], 119)
        self.assertEqual(hw["sm"], "sm_121")
        self.assertTrue(any("bundled" in warning for warning in hw["warnings"]))
        self.assertFalse(any("nvcc" in warning for warning in hw["warnings"]))

    def test_meminfo_when_torch_absent_or_cuda_unavailable(self):
        broken = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=Mock(side_effect=RuntimeError)))
        for torch, total, expected in [(None, "MemTotal: 134217728 kB", 128), (broken, "", 96)]:
            with (
                self.subTest(total=total),
                patch("utq._ple_policy.pathlib") as paths,
            ):
                paths.Path.return_value.read_text.return_value = f"{total}\nMemAvailable: 100663296 kB\n"
                hw = self._doctor(torch)
                paths.Path.assert_called_with("/proc/meminfo")
                self.assertIs(hw["unified_memory"], True)
                self.assertEqual(hw["vram_gib"], expected)
                self.assertEqual(hw["host_ram_avail_gib"], 96)

    def test_vram_override_and_discrete_gpu(self):
        with patch.object(cmd_doctor, "linux_host_ram_gib", return_value=(128, 96)):
            self.assertEqual(self._doctor(None, "--vram-gib", "48")["vram_gib"], 48)
            with patch.object(cmd_doctor, "_unified_memory_gib") as probe:
                for value, expected in [("24576", 24), ("[N/A]", 0)]:
                    hw = self._doctor(None, row=f"NVIDIA RTX, {value}, 8.9, 580.0")
                    self.assertEqual(hw["vram_gib"], expected)
                    self.assertFalse(hw.get("unified_memory"))
                probe.assert_not_called()


def _elf_header(machine):
    return b"\x7fELF\x02\x01\x01".ljust(18, b"\0") + machine.to_bytes(2, "little")


class TestCudaWheelBuild(unittest.TestCase):
    def test_docker_targets(self):
        for target, platform in [("--linux-cuda", "linux/amd64"), ("--linux-cuda-aarch64", "linux/arm64")]:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as td:
                # Intercept the container invocation before any network access.
                script = 'docker() { printf "%s\\n" "$@"; }; source "$0" "$@"'
                result = subprocess.run(
                    ["bash", "-c", script, str(SCRIPT), target, "--compile-cuda-only",
                     "--encoder-sm80-ptx", "--out-dir", td],
                    text=True, capture_output=True, check=True,
                )
                args = result.stdout.splitlines()
                self.assertEqual(args[args.index("--platform") + 1], platform)
                self.assertIn(target, args)
                self.assertIn("--encoder-sm80-ptx", args)
                self.assertIn("--compile-cuda-only", args)
                self.assertIn("--in-container", args)
                self.assertNotIn("--gpus", args)

    def test_invalid_flags(self):
        for args in [
            ("--linux-cuda", "--linux-cuda-aarch64"), ("--encoder-sm80-ptx", "--sdist"),
            ("--compile-cuda-only", "--sdist"), ("--linux-cuda", "--compile-cuda-only", "--cuda-libs-dir", "."),
            ("--linux-cuda", "--cuda-libs-dir", ".", "--encoder-sm80-ptx"),
        ]:
            result = subprocess.run(["bash", str(SCRIPT), *args], text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("ERROR", result.stderr)

    def _run_build_step(self, td, command, *args):
        # Source the actual build functions without launching a container.
        script = 'docker() { :; }; source "$0" "$@"\n' + command
        return subprocess.run(
            ["bash", "-c", script, str(SCRIPT), "--out-dir", td, "--python", sys.executable, *args],
            text=True, capture_output=True,
        )

    def test_cross_install_cuda_registry(self):
        from utq._core.compat import shard_compat_fingerprint_from_header
        from utq.index._helpers import _verify_source_provenance_symmetric
        from utq.pack.finalize_checks import _enforce_shard_metadata_consistency

        def header(tag):
            meta = dict(model_fingerprint="f" * 64, weight_content_fp="a" * 64, seed="0x55545131",
                        layer_idx="0", encoder_tag=tag, scope="experts")
            tensor = {"dtype": "U32", "shape": [1, 1, 1, 8], "data_offsets": [0, 32]}
            return {"__metadata__": meta, "model.layers.0.mlp.experts.gate_proj.trellis": tensor}

        env = {"UTQ_SCALE_REFIT": "1", "UTQ_CUDA_ENCODER_LIB": "", "UTQ_SRC_DIR": ""}
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, env):
            root = Path(td)
            command = 'CUDA_LIBS_DIR="$OUT_DIR"; stage_clean_utq "$OUT_DIR/stage"'
            name = "libutq_trellis_enc.so"
            for arch in ("x86_64", "aarch64"):
                lib = root / f"cuda-{arch}" / name
                lib.parent.mkdir()
                lib.write_bytes(_elf_header(62 if arch == "x86_64" else 183))
            result = self._run_build_step(td, command, "--linux-cuda")
            self.assertEqual(result.returncode, 0, result.stderr)
            pkg = root / "stage" / "python" / "utq"
            data = json.loads((pkg / "pack" / "equivalent_encoder_tags.json").read_text())
            libs = pkg / "_libs"
            libs.mkdir()
            with patch.object(cuda, "_pkg_dir", return_value=pkg):
                tags = {"source": cuda.get_encoder_source_tag()}
                for arch in ("x86_64", "aarch64"):
                    (libs / name).write_bytes((root / f"cuda-{arch}" / name).read_bytes())
                    with patch("platform.machine", return_value=arch):
                        tags[arch] = cuda.get_encoder_source_tag()
                (libs / name).unlink()
                # A macOS installation resolves CUDA provenance from its packaged sources.
                (libs / "libutq_metal_enc.dylib").touch()
                tags["macOS"] = cuda.get_encoder_source_tag()
            self.assertEqual(tags["macOS"], tags["source"])
            self.assertEqual(len(set(tags.values())), 3)
            committed, = [g for g in constants.UTQ_EQUIVALENT_ENCODER_TAG_GROUPS if tags["source"] in g]
            expected = [*committed, tags["x86_64"], tags["aarch64"]]
            self.assertEqual([g for g in data["groups"] if set(expected).intersection(g)], [expected])
            self.assertEqual(len({data["ranks"][tag] for tag in tags.values()}), 1)
            with (
                patch.object(constants, "UTQ_EQUIVALENT_ENCODER_TAG_GROUPS", data["groups"]),
                patch.object(constants, "_EQUIVALENT_ENCODER_TAG_RANKS", data["ranks"]),
            ):
                self.assertTrue(constants.encoder_tags_equivalent(tags.values()))
                for a, b in combinations(tags, 2):
                    with self.subTest(installs=(a, b)):
                        headers = {k: (header(tags[k]), 0) for k in (a, b)}
                        fp = shard_compat_fingerprint_from_header(headers[a][0], ctx="test")
                        mixed = _verify_source_provenance_symmetric("0", [a, b], headers, fp)
                        finalized = _enforce_shard_metadata_consistency([
                            (k, {"encoder_tag": tags[k]}, i) for i, k in enumerate((a, b))
                        ])
                        self.assertEqual(mixed["encoder_tag"], finalized["encoder_tag"])
                for bad in ("metal_9c4152df5267", "237a5d4de1e0", "unknown"):
                    self.assertFalse(constants.encoder_tags_equivalent([tags["x86_64"], bad]))

    def test_rebuild_from_sdist_preserves_registered_cuda_tags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for arch, machine in (("x86_64", 62), ("aarch64", 183)):
                (root / arch).write_bytes(_elf_header(machine))
            register = 'register_cuda_tags "$OUT_DIR/stage" "" "$OUT_DIR/x86_64"'
            both = register + ' "$OUT_DIR/aarch64"'
            result = self._run_build_step(td, 'stage_clean_utq "$OUT_DIR/stage"; ' + both, "--linux-cuda")
            self.assertEqual(result.returncode, 0, result.stderr)
            registry = root / "stage/python/utq/pack/equivalent_encoder_tags.json"
            # A no-op rebuild must preserve even the original JSON formatting.
            registry.write_text(json.dumps(json.loads(registry.read_bytes())))
            original = registry.read_bytes()
            for command in (register, both):
                result = self._run_build_step(td, command, "--linux-cuda")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(registry.read_bytes(), original)

            for case in ("rank", "legacy", "metal"):
                with self.subTest(case=case):
                    data = json.loads(original)
                    legacy, cuda_group, metal = data["groups"]
                    binary = cuda_group[-2]
                    if case == "rank":
                        data["ranks"][binary] += 1
                    else:
                        (legacy if case == "legacy" else metal).append(binary)
                    registry.write_text(json.dumps(data))
                    result = self._run_build_step(td, register, "--linux-cuda")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(binary, result.stderr)

    def test_registry_requires_both_distinct_binaries(self):
        with tempfile.TemporaryDirectory() as td:
            x86, arm = [Path(td) / f"cuda-{arch}" / "libutq_trellis_enc.so" for arch in ("x86_64", "aarch64")]
            x86.parent.mkdir()
            arm.parent.mkdir()
            cases = [
                (_elf_header(62), b"", "Missing or empty"),
                (b"placeholder".ljust(18, b"\0") + b">\0", _elf_header(183), "x86_64 ELF"),
                (_elf_header(183), _elf_header(62), "x86_64 ELF"),
                (_elf_header(62), _elf_header(62), "aarch64 ELF"),
                (_elf_header(62), b"\x7fELF", "aarch64 ELF"),
            ]
            for i, (first, second, error) in enumerate(cases):
                with self.subTest(case=i):
                    x86.write_bytes(first)
                    arm.write_bytes(second)
                    command = f'CUDA_LIBS_DIR="$OUT_DIR"; stage_clean_utq "$OUT_DIR/stage-{i}"'
                    result = self._run_build_step(td, command, "--linux-cuda")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)

    def test_size_gate_is_strict(self):
        with tempfile.TemporaryDirectory() as td:
            wheel = Path(td) / "test.whl"
            for size, success in [(94_999_999, True), (95_000_000, False)]:
                with wheel.open("wb") as handle:
                    handle.truncate(size)
                result = self._run_build_step(td, 'check_cuda_wheel_size "${OUT_DIR}/test.whl"', "--linux-cuda")
                self.assertEqual(result.returncode == 0, success, result.stderr)
                if not success:
                    self.assertIn("--encoder-sm80-ptx", result.stderr)

    def test_encoder_compiler_flags(self):
        command = """
            nvcc() { printf '%s\\n' "$@" > "${OUT_DIR}/flags"; return 1; }
            build_cuda_library "${OUT_DIR}" "${OUT_DIR}/build.log" libutq_trellis_enc.so
        """
        for options, expected in [
            (["--linux-cuda"], {80, 86, 89, 90, 100, 120, 121}),
            (["--linux-cuda-aarch64"], {90, 121}),
            (["--linux-cuda", "--encoder-sm80-ptx"], {80}),
        ]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as td:
                self._run_build_step(td, command, *options)
                flags = (Path(td) / "flags").read_text().splitlines()
                self.assertIn("-Xfatbin=-compress-all", flags)
                self.assertIn("-gencode=arch=compute_80,code=compute_80", flags)
                self.assertEqual({int(f.split("sm_")[-1]) for f in flags if ",code=sm_" in f}, expected)
                self.assertTrue(any(f.endswith("/_libs/libutq_trellis_enc.so") for f in flags))

    def test_aarch64_runtime_and_selector_flags(self):
        command = """
            nvcc() { printf '%s\n' "$@" > "${OUT_DIR}/flags"; return 1; }
            build_cuda_library "${OUT_DIR}" "${OUT_DIR}/build.log" LIBRARY
        """
        for lib in ("libutq_cuda_runtime.so", "libutq_selector2.so", "libutq_trellis_enc.so"):
            with self.subTest(lib=lib), tempfile.TemporaryDirectory() as td:
                self._run_build_step(td, command.replace("LIBRARY", lib), "--linux-cuda-aarch64")
                flags = (Path(td) / "flags").read_text().splitlines()
                for sm in (90, 121):
                    self.assertEqual(flags.count(f"-gencode=arch=compute_{sm},code=sm_{sm}"), 1)
                for sm in (89, 90):
                    self.assertEqual(f"-gencode=arch=compute_{sm},code=compute_{sm}" in flags,
                                     lib == "libutq_cuda_runtime.so")

    def test_ptxas_checks_sm121_coverage_and_spills(self):
        with tempfile.TemporaryDirectory() as td:
            for arch, spill, success in [("sm_121", 0, True), ("sm_121", 8, False), ("sm_120", 0, False)]:
                command = f"""
                    nvcc() {{
                        echo "ptxas info : Compiling entry function 'kernel' for 'sm_90'"
                        echo "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
                        echo "ptxas info : Compiling entry function 'kernel' for '{arch}'"
                        echo "    0 bytes stack frame, {spill} bytes spill stores, 0 bytes spill loads"
                    }}
                    strip() {{ :; }}
                    # Stop at the ELF check. The preceding ptxas gate executes as in the container.
                    run_gate() {{
                        if [[ "$2" == */_libs/* ]]; then return 0; fi
                        "{sys.executable}" "$@"
                    }}
                    PYTHON_BIN=run_gate
                    build_cuda_library "${{OUT_DIR}}" "${{OUT_DIR}}/build.log" libutq_cuda_runtime.so
                """
                result = self._run_build_step(td, command, "--linux-cuda-aarch64")
                self.assertEqual(result.returncode == 0, success, result.stderr)
                if not success:
                    self.assertIn("Missing arch or non-zero", result.stderr)


if __name__ == "__main__":
    unittest.main()
