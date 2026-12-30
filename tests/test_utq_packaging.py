# SPDX-License-Identifier: Apache-2.0
"""Unit tests for UTQ packaging: `_native.py` resolution, `card.py`, and built dist artifacts."""
from __future__ import annotations

import argparse
import array
import io
import json
import os
import pathlib
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
import zipfile

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
UTQ_DIST = UTQ_ROOT / "dist"

if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))
_existing_utq = sys.modules.get("utq")
if _existing_utq is not None and getattr(_existing_utq, "__file__", None) is None:
    _pkg_dir = str(UTQ_PY / "utq")
    if _pkg_dir not in list(_existing_utq.__path__):
        _existing_utq.__path__ = [_pkg_dir, *list(_existing_utq.__path__)]

from utq import _native, card; from utq.encode import metal as metal_enc  # noqa: E402, E702
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    write_aligned_safetensors_streaming,
)


def _find_dist_file(pattern: str) -> pathlib.Path | None:
    if not UTQ_DIST.is_dir():
        return None
    matches = sorted(UTQ_DIST.glob(pattern))
    return matches[-1] if matches else None


def _make_synthetic_mtlb(os_major: int, os_minor: int, payload: bytes = b"") -> bytes:
    """Build a minimal 24-byte Apple Metal MTLB header for deterministic unit testing."""
    total_size = 24 + len(payload)
    return struct.pack("<4sHHHBBHHQ", b"MTLB", 0x8001, 2, 8, 0, 0x81, os_major, os_minor, total_size) + payload


def _parse_mtlb_osver(data: bytes) -> tuple[int, int]:
    """Parse `(os_major, os_minor)` from an Apple Metal `MTLB` binary header."""
    if len(data) < 24 or data[:4] != b"MTLB":
        raise ValueError("Invalid MTLB header (missing magic or truncated < 24 bytes)")
    _, _, _, _, _, _, os_maj, os_min, _ = struct.unpack_from("<4sHHHBBHHQ", data, 0)
    return (int(os_maj), int(os_min))


def _verify_macos_wheel_metallibs(whl_path: pathlib.Path) -> dict[str, tuple[int, int]]:
    """Parse MTLB headers of all bundled `*.metallib` files in a macOS wheel and enforce OS min targets."""
    osvers: dict[str, tuple[int, int]] = {}
    with zipfile.ZipFile(whl_path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".metallib"):
                continue
            ver = _parse_mtlb_osver(zf.read(name))
            base = pathlib.Path(name).name
            osvers[base] = ver
            if base in ("utq_metal32.metallib", "utq_trellis_enc_m32.metallib") and ver > (15, 0):
                raise AssertionError(
                    f"{name} MTLB osver={ver[0]}.{ver[1]} exceeds max macOS 15.0 deployment target"
                )
            if base == "utq_metal4.metallib" and ver > (26, 0):
                raise AssertionError(
                    f"{name} MTLB osver={ver[0]}.{ver[1]} exceeds max macOS 26.0 deployment target"
                )
    return osvers


def _verify_sdist_tar_ownership(sdist_path: pathlib.Path) -> None:
    """Assert every tar entry in an sdist is normalized to `uid=0, gid=0, uname='root', gname='root'`."""
    with tarfile.open(sdist_path, "r:gz") as tf:
        bad = [
            (m.name, m.uid, m.gid, m.uname, m.gname)
            for m in tf.getmembers()
            if m.uid != 0 or m.gid != 0 or m.uname != "root" or m.gname != "root"
        ]
    if bad:
        raise AssertionError(f"Non-root tar ownership leaked in {sdist_path.name}: {bad[:5]}")


def _build_synthetic_complete_dir(
    root: pathlib.Path,
    *,
    license_text: str | None = (UTQ_ROOT / "LICENSE").read_text(encoding="utf-8"),
) -> pathlib.Path:
    """Create a verified packaging_mode='complete' utq.v1 directory with mixed rates + passthrough."""
    base_dir = root / "src_base_checkpoint"
    out_dir = root / "out_utq_checkpoint"
    base_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    (base_dir / "config.json").write_text(
        json.dumps({
            "architectures": ["DemoForCausalLM"],
            "model_type": "demo",
            "num_hidden_layers": 1,
            "hidden_size": 128,
        }) + "\n",
        encoding="utf-8",
    )
    (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    if license_text is not None:
        (base_dir / "LICENSE").write_text(license_text, encoding="utf-8")
    (base_dir / "NOTICE").write_text("Upstream Model Notice\n", encoding="utf-8")

    p_q = "model.layers.0.self_attn.q_proj"
    p_k = "model.layers.0.self_attn.k_proj"
    write_aligned_safetensors_streaming(
        base_dir / "model.safetensors",
        [
            TensorWriteSpec(f"{p_q}.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
            TensorWriteSpec(f"{p_k}.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
            TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
        ],
    )

    # Mixed rates: q_proj @ 4.0 bpw (rate_x2=8, cb=2), k_proj @ 2.5 bpw (rate_x2=5, cb=0) sharing s_u
    tw_q = array.array("I", [0x11223344] * (1 * 16 * (4 * 8))).tobytes()
    tw_k = array.array("I", [0x55667788] * (1 * 16 * (4 * 5))).tobytes()
    sr = array.array("f", [0.1] * 32).tobytes()
    su = array.array("I", [0xA5A5A5A5] * 4).tobytes()
    specs = [
        TensorWriteSpec(f"{p_q}.trellis", "U32", [1, 16, 32], tw_q),
        TensorWriteSpec(f"{p_q}.scales", "F32", [32], sr),
        TensorWriteSpec(f"{p_q}.signs", "U32", [4], su),
        TensorWriteSpec(f"{p_k}.trellis", "U32", [1, 16, 20], tw_k),
        TensorWriteSpec(f"{p_k}.scales", "F32", [32], sr),
    ]
    meta = {
        "format": "utq.v1",
        "min_reader_version": "1",
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "layer_idx": "0",
        "codebook_map_json": json.dumps({p_q: 2, p_k: 0}),
        "bpw_x2_map_json": json.dumps({p_q: 8, p_k: 5}),
        "signs_alias_json": json.dumps({p_k: f"{p_q}.signs"}),
        "scope": "dense",
        "block_ldl": "8",
        "warm_steps": "64",
        "used_hessian": "true",
    }
    write_aligned_safetensors_streaming(out_dir / "model-utq-L000.safetensors", specs, metadata=meta)
    finalize_utq_dir(out_dir, complete_from=base_dir, base_revision="abc12345")
    return out_dir


class TestNativeRuntimeLocator(unittest.TestCase):
    def test_cuda_resolution_order_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            arg_so = root / "arg.so"
            env_so = root / "env.so"
            wheel_dir = root / "wheel_libs"
            wheel_dir.mkdir()
            wheel_so = wheel_dir / "libutq_cuda_runtime.so"
            fake_repo = root / "fake_repo"
            local_dir = fake_repo / "kernels" / "cuda"
            local_dir.mkdir(parents=True)
            local_so = local_dir / "libutq_cuda_runtime.so"
            cache_dir = root / "cache"
            cache_dir.mkdir()

            for p in (arg_so, env_so, wheel_so, local_so):
                p.write_bytes(b"\x7fELF")

            # 1. Explicit runtime_lib arg beats env + wheel + local
            with (
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": str(env_so)}, clear=False),
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.object(_native, "_utq_root", return_value=fake_repo),
            ):
                art = _native.resolve_cuda_runtime(auto_build=False, runtime_lib=arg_so)
                self.assertEqual(art.path, arg_so)
                self.assertEqual(art.source, "arg")
                self.assertEqual(_native.get_last_cuda_runtime_provenance(), art)

            # 2. UTQ_CUDA_RUNTIME_LIB env beats wheel + local
            with (
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": str(env_so)}, clear=False),
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.object(_native, "_utq_root", return_value=fake_repo),
            ):
                got = _native.locate_cuda_runtime(auto_build=False)
                self.assertEqual(got, env_so)
                prov = _native.get_last_cuda_runtime_provenance()
                self.assertIsNotNone(prov)
                assert prov is not None
                self.assertEqual(prov.source, "env")

            # 3. Bundled wheel `_libs/libutq_cuda_runtime.so` beats local & NEVER touches nvcc or GPU detection
            with (
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": ""}, clear=False),
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.object(_native, "_utq_root", return_value=fake_repo),
                mock.patch.object(_native, "find_nvcc") as m_nvcc,
                mock.patch.object(_native, "detect_cuda_arch") as m_arch,
            ):
                art = _native.resolve_cuda_runtime(auto_build=True)
                self.assertEqual(art.path, wheel_so)
                self.assertEqual(art.source, "wheel")
                self.assertEqual(_native.get_last_cuda_runtime_provenance(), art)
                m_nvcc.assert_not_called()
                m_arch.assert_not_called()

            # 4. Local source-tree build beats cache when wheel lib absent
            empty_wheel = root / "empty_wheel"
            empty_wheel.mkdir()
            with (
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": ""}, clear=False),
                mock.patch.object(_native, "_libs_dir", return_value=empty_wheel),
                mock.patch.object(_native, "_utq_root", return_value=fake_repo),
            ):
                art = _native.resolve_cuda_runtime(auto_build=False)
                self.assertEqual(art.path, local_so)
                self.assertEqual(art.source, "local")

            # 5. Missing bundled + local + cache without nvcc fails closed with FileNotFoundError
            local_so.unlink()
            with (
                mock.patch.dict(
                    os.environ,
                    {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_CACHE_DIR": str(cache_dir), "UTQ_CUDA_ARCH": ""},
                    clear=False,
                ),
                mock.patch.object(_native, "_libs_dir", return_value=empty_wheel),
                mock.patch.object(_native, "_utq_root", return_value=UTQ_ROOT),
                mock.patch.object(_native, "detect_cuda_arch", side_effect=RuntimeError("no gpu")),
                mock.patch.object(_native, "find_nvcc") as m_nvcc,
            ):
                with self.assertRaises(FileNotFoundError):
                    _native.locate_cuda_runtime(auto_build=False)
                m_nvcc.assert_not_called()

    def test_auto_build_static_cudart_without_werror_then_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            empty_wheel = root / "empty_wheel"
            empty_wheel.mkdir()
            cache_dir = root / "cache"
            captured_cmds: list[list[str]] = []

            def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                captured_cmds.append(list(cmd))
                out_idx = cmd.index("-o") + 1
                pathlib.Path(cmd[out_idx]).write_bytes(b"\x7fELFbuilt")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.dict(
                    os.environ,
                    {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_CACHE_DIR": str(cache_dir)},
                    clear=False,
                ),
                mock.patch.object(_native, "_libs_dir", return_value=empty_wheel),
                mock.patch.object(_native, "find_nvcc", return_value=("/fake/bin/nvcc", [], [])),
                mock.patch.object(_native.subprocess, "run", side_effect=_fake_run),
            ):
                built = _native.resolve_cuda_runtime(auto_build=True, arch="sm_89")
                self.assertEqual(built.source, "built")
                self.assertTrue(built.path.is_file())
                self.assertEqual(len(captured_cmds), 1)
                cmd = captured_cmds[0]
                self.assertIn("-cudart", cmd)
                self.assertEqual(cmd[cmd.index("-cudart") + 1], "static")
                self.assertIn("-arch=sm_89", cmd)
                self.assertFalse(any("-Werror" in tok for tok in cmd))

                # Second call with auto_build=False hits content-hashed cache without invoking nvcc
                cached = _native.resolve_cuda_runtime(auto_build=False, arch="sm_89")
                self.assertEqual(cached.source, "cache")
                self.assertEqual(cached.path, built.path)
                self.assertEqual(len(captured_cmds), 1)

    def test_metal_locator_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            wheel_dir = root / "wheel_libs"
            wheel_dir.mkdir()
            m4 = wheel_dir / "utq_metal4.metallib"
            m32 = wheel_dir / "utq_metal32.metallib"
            dylib = wheel_dir / "libutq_metal_runtime.dylib"
            env_m = root / "custom.metallib"
            for p in (m4, m32, dylib, env_m):
                p.write_bytes(b"TEST")

            with (
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.object(_native.platform, "mac_ver", return_value=("26.0", ("", "", ""), "arm64")),
                mock.patch.dict(
                    os.environ,
                    {"UTQ_METAL_METALLIB": "", "UTQ_METAL_RUNTIME_LIB": ""},
                    clear=False,
                ),
            ):
                a4 = _native.resolve_metal_metallib(prefer_metal4=True)
                a32 = _native.resolve_metal_metallib(prefer_metal4=False)
                art = _native.resolve_metal_runtime()
                assert a4 is not None and a32 is not None and art is not None
                self.assertEqual((a4.path, a4.source), (m4, "wheel"))
                self.assertEqual((a32.path, a32.source), (m32, "wheel"))
                self.assertEqual((art.path, art.source), (dylib, "wheel"))

            with mock.patch.dict(os.environ, {"UTQ_METAL_METALLIB": str(env_m)}, clear=False):
                a_env = _native.resolve_metal_metallib(prefer_metal4=True)
                assert a_env is not None
                self.assertEqual((a_env.path, a_env.source), (env_m, "env"))

    def test_metal_locator_os_gated_metal4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            wheel_dir = root / "wheel_libs"
            wheel_dir.mkdir()
            m4 = wheel_dir / "utq_metal4.metallib"
            m32 = wheel_dir / "utq_metal32.metallib"
            m4.write_bytes(_make_synthetic_mtlb(26, 0))
            m32.write_bytes(_make_synthetic_mtlb(15, 0))

            # macOS 15.4 MUST select utq_metal32.metallib even when prefer_metal4=True!
            with (
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.object(_native.platform, "mac_ver", return_value=("15.4", ("", "", ""), "arm64")),
                mock.patch.dict(os.environ, {"UTQ_METAL_METALLIB": ""}, clear=False),
            ):
                got_15 = _native.resolve_metal_metallib(prefer_metal4=True)
                assert got_15 is not None
                self.assertEqual((got_15.path, got_15.source), (m32, "wheel"))

            # macOS 26.0 MUST select utq_metal4.metallib when prefer_metal4=True, and m32 when False
            with (
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.object(_native.platform, "mac_ver", return_value=("26.0", ("", "", ""), "arm64")),
                mock.patch.dict(os.environ, {"UTQ_METAL_METALLIB": ""}, clear=False),
            ):
                got_26_m4 = _native.resolve_metal_metallib(prefer_metal4=True)
                got_26_m32 = _native.resolve_metal_metallib(prefer_metal4=False)
                assert got_26_m4 is not None and got_26_m32 is not None
                self.assertEqual((got_26_m4.path, got_26_m4.source), (m4, "wheel"))
                self.assertEqual((got_26_m32.path, got_26_m32.source), (m32, "wheel"))

            # macOS 15.4 MUST NOT return an incompatible Metal 4.0 metallib when m32 is absent
            m32.unlink()
            with (
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.object(_native, "_utq_root", return_value=root / "empty_repo"),
                mock.patch.object(_native.platform, "mac_ver", return_value=("15.4", ("", "", ""), "arm64")),
                mock.patch.dict(os.environ, {"UTQ_METAL_METALLIB": ""}, clear=False),
            ):
                self.assertIsNone(_native.resolve_metal_metallib(prefer_metal4=True))

    def test_metallib_mtlb_header_osver_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # Valid macOS wheel: utq_metal32.metallib (15.0), utq_trellis_enc_m32.metallib (15.0) & utq_metal4.metallib (26.0)
            good_whl = root / "utq-0.1.0-py3-none-macosx_15_0_arm64.whl"
            with zipfile.ZipFile(good_whl, "w") as zf:
                zf.writestr("utq/_libs/utq_metal32.metallib", _make_synthetic_mtlb(15, 0))
                zf.writestr("utq/_libs/utq_trellis_enc_m32.metallib", _make_synthetic_mtlb(15, 0))
                zf.writestr("utq/_libs/utq_metal4.metallib", _make_synthetic_mtlb(26, 0))
            osvers = _verify_macos_wheel_metallibs(good_whl)
            self.assertEqual(osvers["utq_metal32.metallib"], (15, 0))
            self.assertEqual(osvers["utq_trellis_enc_m32.metallib"], (15, 0))
            self.assertEqual(osvers["utq_metal4.metallib"], (26, 0))

            # Reject utq_metal32.metallib stamped with macOS 27.2 (fails on macOS 15!)
            bad_m32_whl = root / "bad_m32.whl"
            with zipfile.ZipFile(bad_m32_whl, "w") as zf:
                zf.writestr("utq/_libs/utq_metal32.metallib", _make_synthetic_mtlb(27, 2))
                zf.writestr("utq/_libs/utq_metal4.metallib", _make_synthetic_mtlb(26, 0))
            with self.assertRaises(AssertionError):
                _verify_macos_wheel_metallibs(bad_m32_whl)

            # Reject utq_trellis_enc_m32.metallib stamped with macOS 26.0 (fails on macOS 15!)
            bad_enc32_whl = root / "bad_enc32.whl"
            with zipfile.ZipFile(bad_enc32_whl, "w") as zf:
                zf.writestr("utq/_libs/utq_trellis_enc_m32.metallib", _make_synthetic_mtlb(26, 0))
            with self.assertRaises(AssertionError):
                _verify_macos_wheel_metallibs(bad_enc32_whl)

            # Reject utq_metal4.metallib stamped with macOS 27.2 (exceeds 26.0!)
            bad_m4_whl = root / "bad_m4.whl"
            with zipfile.ZipFile(bad_m4_whl, "w") as zf:
                zf.writestr("utq/_libs/utq_metal32.metallib", _make_synthetic_mtlb(15, 0))
                zf.writestr("utq/_libs/utq_metal4.metallib", _make_synthetic_mtlb(27, 2))
            with self.assertRaises(AssertionError):
                _verify_macos_wheel_metallibs(bad_m4_whl)

            # Reject malformed/non-MTLB bytes
            corrupt_whl = root / "corrupt.whl"
            with zipfile.ZipFile(corrupt_whl, "w") as zf:
                zf.writestr("utq/_libs/utq_metal32.metallib", b"NOT_MTLB")
            with self.assertRaises(ValueError):
                _verify_macos_wheel_metallibs(corrupt_whl)

            # Also verify any locally compiled metallibs in python/utq/_libs/ directly
            libs_dir = UTQ_PY / "utq" / "_libs"
            m32_real = libs_dir / "utq_metal32.metallib"
            m4_real = libs_dir / "utq_metal4.metallib"
            enc32_real = libs_dir / "utq_trellis_enc_m32.metallib"
            if m32_real.is_file() and m4_real.is_file():
                real_whl = root / "real_libs.whl"
                with zipfile.ZipFile(real_whl, "w") as zf:
                    zf.write(m32_real, "utq/_libs/utq_metal32.metallib")
                    zf.write(m4_real, "utq/_libs/utq_metal4.metallib")
                    if enc32_real.is_file():
                        zf.write(enc32_real, "utq/_libs/utq_trellis_enc_m32.metallib")
                real_vers = _verify_macos_wheel_metallibs(real_whl)
                self.assertLessEqual(real_vers["utq_metal32.metallib"], (15, 0))
                self.assertLessEqual(real_vers["utq_metal4.metallib"], (26, 0))
                if enc32_real.is_file():
                    self.assertLessEqual(real_vers["utq_trellis_enc_m32.metallib"], (15, 0))

    def test_sdist_tar_ownership_and_manifest_completeness(self) -> None:
        manifest_path = UTQ_ROOT / "MANIFEST.in"
        self.assertTrue(manifest_path.is_file(), "utq/MANIFEST.in missing")
        manifest_text = manifest_path.read_text(encoding="utf-8")
        for req in (
            "INTEGRATING.md",
            "scripts/lint.sh",
            "recursive-include quantizer *.cu *.metal *.mm",
            "kernels/metal",
            "conformance",
            "reference",
            "*.so",
            "*.dylib",
            "*.metallib",
        ):
            self.assertIn(req, manifest_text)

        pyproject_path = UTQ_ROOT / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file(), "utq/pyproject.toml missing")
        pyproject_text = pyproject_path.read_text(encoding="utf-8")
        self.assertIn('"utq._native_quantizer" = ["*.cu", "*.metal", "*.mm"]', pyproject_text)

        # Ensure Metal encoder native sources exist on disk in quantizer/
        self.assertTrue((UTQ_ROOT / "quantizer" / "utq_trellis_enc.metal").is_file())
        self.assertTrue((UTQ_ROOT / "quantizer" / "utq_metal_enc.mm").is_file())

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            clean_tar = root / "utq-0.1.0-clean.tar.gz"
            with tarfile.open(clean_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("utq-0.1.0/SPEC.md")
                payload = b"# UTQ\n"
                ti.size = len(payload)
                ti.uid = 0
                ti.gid = 0
                ti.uname = "root"
                ti.gname = "root"
                tf.addfile(ti, io.BytesIO(payload))
            _verify_sdist_tar_ownership(clean_tar)

            leaky_tar = root / "utq-0.1.0-leaky.tar.gz"
            with tarfile.open(leaky_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("utq-0.1.0/SPEC.md")
                payload = b"# UTQ\n"
                ti.size = len(payload)
                ti.uid = 501
                ti.gid = 20
                ti.uname = "alice"
                ti.gname = "staff"
                tf.addfile(ti, io.BytesIO(payload))
            with self.assertRaises(AssertionError):
                _verify_sdist_tar_ownership(leaky_tar)

    def test_metal_encoder_installed_wheel_layout(self) -> None:
        """Verify `_locate_metal_encoder_sources`, `get_metal_encoder_source_tag`, and wheel `_libs` resolution."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fake_pkg = root / "site-packages" / "utq"
            (fake_pkg / "adapters").mkdir(parents=True)
            (fake_pkg / "encode").mkdir(parents=True)
            (fake_pkg / "_native_quantizer").mkdir(parents=True)
            (fake_pkg / "_native_include").mkdir(parents=True)
            empty_repo = root / "not_a_repo"
            empty_repo.mkdir()

            for rel in (
                "adapters/base.py",
                "adapters/hf_generic.py",
                "embed_head.py",
                "encode/math_ops.py",
                "encode/metal.py",
                "pack.py",
                "pipeline.py",
                "calibrate.py",
                "decode.py",
            ):
                (fake_pkg / rel).write_text(f"# {rel}\n", encoding="utf-8")
            (fake_pkg / "_native_quantizer" / "utq_trellis_enc.metal").write_text("// metal\n", encoding="utf-8")
            (fake_pkg / "_native_quantizer" / "utq_metal_enc.mm").write_text("// mm\n", encoding="utf-8")
            (fake_pkg / "_native_include" / "utq_v1.h").write_text("// header\n", encoding="utf-8")

            clean_env = {"UTQ_SRC_DIR": "", "UTQ_METAL_ENC_LIB": "", "UTQ_METAL_ENC_METALLIB": ""}
            with (
                mock.patch.dict(os.environ, clean_env, clear=False),
                mock.patch.object(metal_enc, "_pkg_dir", return_value=fake_pkg),
                mock.patch.object(metal_enc, "_utq_root", return_value=empty_repo),
            ):
                # 1. Source/sdist install layout (no _libs/) resolves _native_quantizer + _native_include
                msrc, mmsrc, inc_dir = metal_enc._locate_metal_encoder_sources()
                self.assertEqual(msrc, fake_pkg / "_native_quantizer" / "utq_trellis_enc.metal")
                self.assertEqual(mmsrc, fake_pkg / "_native_quantizer" / "utq_metal_enc.mm")
                self.assertEqual(inc_dir, fake_pkg / "_native_include")
                src_tag = metal_enc.get_metal_encoder_source_tag()
                self.assertTrue(src_tag.startswith("metal_"))
                self.assertEqual(len(src_tag), len("metal_") + 12)

                # 2. Prebuilt macOS wheel layout (_libs/ bundled) resolves without touching clang++/xcrun
                libs = fake_pkg / "_libs"
                libs.mkdir()
                b_dylib = libs / "libutq_metal_enc.dylib"
                b_mtlb = libs / "utq_trellis_enc_m32.metallib"
                b_dylib.write_bytes(b"\xcf\xfa\xed\xfeDYLIB")
                b_mtlb.write_bytes(_make_synthetic_mtlb(15, 0, b"SHADER"))

                wheel_tag = metal_enc.get_metal_encoder_source_tag()
                self.assertTrue(wheel_tag.startswith("metal_"))
                self.assertNotEqual(wheel_tag, src_tag)

                with (
                    mock.patch.object(metal_enc, "is_apple_silicon_macos", return_value=True),
                    mock.patch.object(metal_enc, "_find_clangxx") as m_cxx,
                ):
                    got_dylib, got_mtlb = metal_enc.ensure_libutq_metal_enc()
                    self.assertEqual(got_dylib, b_dylib)
                    self.assertEqual(got_mtlb, b_mtlb)
                    m_cxx.assert_not_called()


class TestModelCardGenerator(unittest.TestCase):
    def test_generate_card_exact_bytes_quickstarts_and_hygiene(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            udir = _build_synthetic_complete_dir(root)
            out_md = udir / "README.md"

            expected_utq_bytes = (udir / "model-utq-L000.safetensors").stat().st_size
            expected_pt_bytes = (udir / "model-utq-passthrough.safetensors").stat().st_size
            expected_total_bytes = expected_utq_bytes + expected_pt_bytes

            md, summary = card.generate_model_card(
                udir,
                repo_id="org/Demo-UTQ-Mixed",
                out_path=out_md,
                base_model="org/Demo-Base",
                license_id="auto",
                strict_align=True,
                check_sha256=True,
            )

            self.assertTrue(out_md.is_file())
            self.assertEqual(out_md.read_text(encoding="utf-8"), md)
            self.assertEqual(summary["packaging_mode"], "complete")
            self.assertEqual(summary["utq_shard_bytes"], expected_utq_bytes)
            self.assertEqual(summary["passthrough_shard_bytes"], expected_pt_bytes)
            self.assertEqual(summary["total_bytes"], expected_total_bytes)
            self.assertGreater(summary["aux_files_bytes"], 0)
            self.assertEqual(summary["all_files_bytes"], expected_total_bytes + summary["aux_files_bytes"])
            self.assertEqual(summary["n_utq_shards"], 1)
            self.assertEqual(summary["n_passthrough_shards"], 1)
            self.assertEqual(summary["n_quantized_tensors"], 2)
            self.assertEqual(summary["n_passthrough_tensors"], 1)
            self.assertAlmostEqual(summary["avg_quant_bpw"], 3.25, places=3)

            # Frontmatter checks (pipeline_tag, base_model_relation: quantized, canonical UTQ tags, zero default x_handle!)
            self.assertTrue(
                md.startswith(
                    "---\n"
                    "license: apache-2.0\n"
                    "pipeline_tag: text-generation\n"
                    "library_name: utq\n"
                    "base_model: org/Demo-Base\n"
                    "base_model_relation: quantized\n"
                    "tags:\n"
                    "  - utq\n"
                    "  - utq-v1\n"
                    "  - quantization\n"
                    "  - trellis-quantization\n"
                    "  - utq_source\n"
                    "  - utq_bpw:3.25\n"
                    "---"
                )
            )
            self.assertNotIn("library_name: transformers", md)

            # Exact byte numbers + rate/codebook breakdown present (no formula VRAM estimates!)
            for tok in (f"{expected_total_bytes:,} B", f"{expected_utq_bytes:,} B", f"{expected_pt_bytes:,} B", "weights_gib", "checkpoint_gib", "utq_shards_gib", "passthrough_gib", "effective_weight_bpw", "estimated_resident_gib"):
                self.assertIn(tok, md)
            self.assertNotIn("Est. Peak VRAM", md)
            self.assertIn("not measured", md)
            self.assertIn("No evaluation report supplied.", md)
            self.assertIn("gauss128_i8", md)
            self.assertIn("gauss1024_i8", md)
            self.assertIn("2.5–4.0 bpw", md)
            self.assertIn("abc12345", md)

            # Engine quickstarts, default omits X handle, zero "planned" / "week 1" / "day-1"
            self.assertIn("https://github.com/swbiggart/utq", md)
            self.assertNotIn("x.com/", md)
            self.assertNotIn("Follow @", md)
            self.assertIn("## Runtime support and quickstart", md)
            self.assertIn("pip install vllm utq", md)
            self.assertIn("vllm serve org/Demo-UTQ-Mixed --quantization utq", md)
            self.assertIn('pip install "mlx-lm>=0.32.2" utq', md)
            self.assertIn("utq mlx generate org/Demo-UTQ-Mixed", md)
            self.assertIn('utq.hf.load("org/Demo-UTQ-Mixed"', md)
            self.assertIn("AutoModelForCausalLM.from_pretrained", md)
            self.assertNotIn("planned", md.lower())
            self.assertNotIn("not supported", md.lower())
            self.assertNotIn("week 1", md.lower())
            self.assertNotIn("day 1", md.lower())
            self.assertNotIn("day-1", md.lower())
            self.assertIn("Native CUDA / Metal C ABI", md)
            self.assertIn("SPEC.md", md)
            self.assertIn("INTEGRATING.md", md)
            self.assertIn("QTIP", md)
            self.assertIn("EXL3", md)
            self.assertIn("TFQ5", md)

            # Passing --x-handle explicitly adds the X link; --eval-report + --measured-vram-gib embed receipts
            eval_payload = {
                "schema": "utq.eval_report.v1",
                "arm_name": "Demo-UTQ-Mixed",
                "engine_kind": "utq_hf_native",
                "kl_precision": "fp64_unclamped",
                "track": "wikitext2",
                "panel_sha256": "a" * 64,
                "metadata": {"utq_config_sha256": summary["utq_config_sha256"]},
                "footprint": {"device_vram_post_load_gib": 15.29, "peak_vram_gib": 16.31},
                "summary": {
                    "n_docs": 580,
                    "scored_tokens": 147900,
                    "mean_kl": 0.00788,
                    "kl_ci95": [0.00750, 0.00831],
                    "median_doc_kl": 0.00668,
                    "top1_pct": 96.24,
                    "confident_flip_pct": 0.412,
                    "delta_ppl": 0.0188,
                    "neg_kl_token_count": 0,
                },
            }
            eval_json = root / "eval_receipt.json"
            eval_json.write_text(json.dumps(eval_payload), encoding="utf-8")
            ftab = root / "family.md"
            ftab.write_text("| Tier | VRAM | Total |\n|---|---:|---:|\n| `16G-BF16` | 15.98 GiB | 54.13 GiB |\n", encoding="utf-8")
            md_with_receipt, _ = card.generate_model_card(
                udir,
                repo_id="org/Demo-UTQ-Mixed",
                x_handle="woolsey",
                collection_url="https://huggingface.co/collections/swbiggart/utq",
                family_table_path=ftab,
                eval_report_path=eval_json,
                measured_vram_gib=16.31,
            )
            self.assertIn("Follow @woolsey on X", md_with_receipt)
            self.assertIn("https://x.com/woolsey", md_with_receipt)
            self.assertIn("https://huggingface.co/collections/swbiggart/utq", md_with_receipt)
            self.assertIn("## All UTQ sizes for this model", md_with_receipt)
            self.assertIn("16G-BF16", md_with_receipt)
            self.assertIn("utq-v1", md_with_receipt)
            self.assertIn("trellis-quantization", md_with_receipt)
            md_ple = card.render_model_card(
                dict(summary, ple_bytes=10 * (1 << 30), non_ple_weight_bytes=14 * (1 << 30), total_bytes=24 * (1 << 30)),
                repo_id="org/Demo-UTQ-PLE",
            )
            self.assertIn("14.000 GiB non-PLE weights", md_ple)
            self.assertIn("10.000 GiB PLE table", md_ple)
            self.assertIn("Offloaded PLE Table (stored)", md_ple)
            self.assertLess(
                md_with_receipt.index("### 4. Local verification"),
                md_with_receipt.index("## All UTQ sizes for this model"),
            )
            self.assertIn(
                "Follow-%40demo__user",
                card.render_model_card(summary, repo_id="org/Demo", x_handle="demo_user"),
            )
            with self.assertRaises(ValueError):
                card.render_model_card(
                    summary,
                    repo_id="org/Demo",
                    collection_url="http://evil.example/x](bad)",
                )
            self.assertIn("## Evaluation results", md_with_receipt)
            self.assertNotIn("## Quality Evaluation Receipt", md_with_receipt)
            self.assertIn("0.00788 [0.00750, 0.00831]", md_with_receipt)
            self.assertIn("16.310 GiB", md_with_receipt)
            # Measured VRAM from --measured-vram-gib must NOT be repeated across unrelated runtimes!
            self.assertEqual(md_with_receipt.count("16.310 GiB"), 2)  # once in Checkpoint Summary + once in eval footprint
            md_vram_only, _ = card.generate_model_card(
                udir,
                repo_id="org/Demo-UTQ-Mixed",
                measured_vram_gib=16.31,
            )
            self.assertEqual(md_vram_only.count("16.310 GiB"), 1)
            self.assertNotIn("No evaluation report supplied.", md_with_receipt)

            # Zero engine-coupling or local filesystem path leakage!
            forbidden_coupling = "hybrid" + "afd"
            self.assertNotIn(forbidden_coupling, md.lower())
            self.assertNotIn(str(root), md)
            self.assertNotIn(str(udir), md)
            self.assertNotIn("src_base_checkpoint", md)
            self.assertNotIn("out_utq_checkpoint", md)

    def test_card_license_defaults_to_auto_and_strict_other_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Custom license merely MENTIONING Apache License Version 2.0 in body MUST resolve to 'other'!
            udir = _build_synthetic_complete_dir(
                root,
                license_text=(
                    "Acme Custom Model License v1.0\n"
                    "Some components are derived from Apache License Version 2.0.\n"
                    "Commercial deployment requires separate permission.\n"
                ),
            )
            md, summary = card.generate_model_card(udir, repo_id="org/Custom-UTQ")
            self.assertEqual(summary["detected_license"], "other")
            self.assertTrue(md.startswith("---\nlicense: other\nlicense_name: upstream-license\nlicense_link: ./LICENSE\n"))
            self.assertNotIn("license: apache-2.0", md)

            # 2. Multi-file disagreement (LICENSE=Apache 2.0 + MODEL_LICENSE=custom) MUST resolve to 'other'!
            multi_dir = root / "multi_lic"
            multi_dir.mkdir()
            (multi_dir / "LICENSE").write_text((UTQ_ROOT / "LICENSE").read_text(encoding="utf-8"), encoding="utf-8")
            (multi_dir / "MODEL_LICENSE").write_text("Custom Research License\nNo redistribution.\n", encoding="utf-8")
            self.assertEqual(card._detect_license_spdx(multi_dir), "other")

            # 3. When LICENSE file is absent completely, _detect_license_spdx MUST return 'other'
            empty_dir = root / "no_license_dir"
            empty_dir.mkdir()
            self.assertEqual(card._detect_license_spdx(empty_dir), "other")

            # 4. CLI defaults: --license is 'auto', --x-handle is None!
            parser = argparse.ArgumentParser(prog="utq")
            sub = parser.add_subparsers(dest="cmd", required=True)
            card.register_cli(sub)
            ns = parser.parse_args(["card", str(udir), "--repo-id", "org/Custom-UTQ"])
            self.assertEqual(ns.license, "auto")
            self.assertIsNone(ns.x_handle)
            self.assertIsNone(ns.eval_report)
            self.assertIsNone(ns.measured_vram_gib)

    def test_register_cli_and_fail_closed_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            udir = _build_synthetic_complete_dir(root)
            out_md = root / "card_out" / "README.md"

            parser = argparse.ArgumentParser(prog="utq")
            sub = parser.add_subparsers(dest="cmd", required=True)
            card.register_cli(sub)

            args = parser.parse_args([
                "card",
                str(udir),
                "--repo-id",
                "org/Cli-Demo",
                "--license",
                "mit",
                "--output",
                str(out_md),
            ])
            rc = args.func(args)
            self.assertEqual(rc, 0)
            text = out_md.read_text(encoding="utf-8")
            self.assertIn("license: mit", text)
            self.assertIn("vllm serve org/Cli-Demo --quantization utq", text)

            # Tamper utq_config.json -> must fail closed and not write output
            bad_out = root / "should_not_exist.md"
            cfg_p = udir / "utq_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["min_reader_version"] = 99
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                card.generate_model_card(udir, repo_id="org/Bad", out_path=bad_out)
            self.assertFalse(bad_out.exists())


if __name__ == "__main__":
    unittest.main()
