# SPDX-License-Identifier: Apache-2.0
"""UTQ packaging artifacts tests."""
from __future__ import annotations

import base64
import csv
import email
import hashlib
import io
import os
import pathlib
import tarfile
import unittest
import zipfile

from test_utq_packaging import (
    _find_dist_file,
    _verify_macos_wheel_metallibs,
    _verify_sdist_tar_ownership,
)


def _verify_wheel_record(whl_path: pathlib.Path) -> tuple[list[str], str, str, str]:
    """Verify every SHA-256 digest & byte length in a wheel's .dist-info/RECORD."""
    with zipfile.ZipFile(whl_path, "r") as zf:
        names = zf.namelist()
        record_name = next(n for n in names if n.endswith(".dist-info/RECORD"))
        wheel_name = next(n for n in names if n.endswith(".dist-info/WHEEL"))
        meta_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
        ep_name = next(n for n in names if n.endswith(".dist-info/entry_points.txt"))

        record_text = zf.read(record_name).decode("utf-8")
        recorded: set[str] = set()
        for row in csv.reader(io.StringIO(record_text)):
            if not row:
                continue
            fname, digest, size_str = row
            recorded.add(fname)
            if fname == record_name:
                continue
            data = zf.read(fname)
            assert int(size_str) == len(data), f"{fname}: size {size_str} != {len(data)}"
            algo, b64 = digest.split("=", 1)
            assert algo == "sha256", f"{fname}: unexpected hash algorithm {algo}"
            exp = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            assert b64 == exp, f"{fname}: sha256 mismatch"
        assert set(names) == recorded, f"RECORD mismatch: missing={set(names) - recorded} extra={recorded - set(names)}"
        return (
            names,
            zf.read(wheel_name).decode("utf-8"),
            zf.read(meta_name).decode("utf-8"),
            zf.read(ep_name).decode("utf-8"),
        )


class TestBuiltDistArtifacts(unittest.TestCase):
    def _artifact(self, pattern: str) -> pathlib.Path:
        path = _find_dist_file(pattern)
        if path is None:
            reason = f"Missing dist/{pattern}"
            if os.getenv("UTQ_REQUIRE_DIST_ARTIFACTS", "").strip().lower() in {"1", "true", "yes", "on"}:
                self.fail(reason)
            self.skipTest(reason)
        return path

    def _check_dependencies(self, pkg_meta: str) -> None:
        requirements = email.message_from_string(pkg_meta).get_all("Requires-Dist", [])
        hard_reqs = [req for req in requirements if "extra ==" not in req]
        self.assertEqual(hard_reqs, [])

    def test_sdist_contents_and_purity(self) -> None:
        sdist = self._artifact("utq-*.tar.gz")
        with tarfile.open(sdist, "r:gz") as tf:
            names = tf.getnames()
        self.assertFalse(
            any(n.endswith((".so", ".dylib", ".metallib")) for n in names),
            f"sdist must not bundle platform binaries: {[n for n in names if n.endswith(('.so', '.dylib', '.metallib'))]}",
        )
        for suffix in (
            "/docker/Dockerfile.vllm", "/docker/README.md",
            "/SPEC.md", "/INTEGRATING.md", "/LICENSE", "/NOTICE", "/THIRD_PARTY_NOTICES.md",
            "/include/utq_v1.h", "/quantizer/utq_trellis_enc.cu", "/quantizer/utq_trellis_enc.metal",
            "/quantizer/utq_metal_enc.mm", "/kernels/cuda/utq_cuda_runtime.cu",
            "/kernels/metal/utq_kernels.metal", "/kernels/mlx/header_core.metal",
            "/kernels/mlx/exact_verify_lm.metal", "/kernels/mlx/exact_verify_can.metal",
            "/conformance/run.py", "/reference/utq_decode_ref.py", "/spec/luts.bin",
            "/tools/build_public_panel_v1.py", "/tools/repack_wire_names.py", "/tools/build_reuse_hashes.py",
            "/python/utq/_native.py", "/python/utq/_native_mlx.py",
            "/python/utq/_core/__init__.py", "/python/utq/pack/__init__.py", "/python/utq/allocate/__init__.py",
            "/python/utq/calibrate/__init__.py", "/python/utq/card/__init__.py", "/python/utq/cli/__init__.py",
            "/python/utq/eval/__init__.py", "/python/utq/embed_head/__init__.py", "/python/utq/hf/__init__.py",
            "/python/utq/mlx/__init__.py", "/python/utq/mlx/exact_verify.py", "/python/utq/pipeline/__init__.py",
            "/python/utq/vllm/__init__.py", "/scripts/lint.sh",
        ):
            self.assertTrue(any(n.endswith(suffix) for n in names), f"sdist missing {suffix}")
        _verify_sdist_tar_ownership(sdist)

    def test_manylinux_cuda_wheel_integrity(self) -> None:
        self._check_linux_wheel("manylinux_2_28_x86_64")

    def test_manylinux_aarch64_cuda_wheel_integrity(self) -> None:
        self._check_linux_wheel("manylinux_2_28_aarch64")

    def _check_linux_wheel(self, platform: str) -> None:
        tag = f"py3-none-{platform}"
        path = self._artifact(f"utq-*-{tag}.whl")
        names, wheel_meta, pkg_meta, ep_text = _verify_wheel_record(path)
        with zipfile.ZipFile(path) as zf:
            for lib in ("libutq_cuda_runtime.so", "libutq_selector2.so", "libutq_trellis_enc.so"):
                with zf.open(f"utq/_libs/{lib}") as stream:
                    self.assertEqual(stream.read(4), b"\x7fELF", lib)
        for req in (
            "utq/vllm/replay.py", "utq/vllm/fixed_batch.py",
            "utq/_native.py", "utq/_core/__init__.py", "utq/pack/__init__.py",
            "utq/allocate/__init__.py", "utq/calibrate/__init__.py", "utq/card/__init__.py", "utq/cli/__init__.py",
            "utq/eval/__init__.py", "utq/embed_head/__init__.py", "utq/hf/__init__.py",
            "utq/mlx/__init__.py", "utq/mlx/exact_verify.py", "utq/_native_mlx/exact_verify_lm.metal",
            "utq/_native_mlx/exact_verify_can.metal", "utq/pipeline/__init__.py", "utq/vllm/__init__.py",
        ):
            self.assertIn(req, names)
        self.assertTrue(any(n.endswith("share/utq/tools/repack_wire_names.py") for n in names))
        self.assertTrue(any(n.endswith("share/utq/tools/build_reuse_hashes.py") for n in names))
        wheel_msg = email.message_from_string(wheel_meta)
        self.assertEqual(wheel_msg.get("Root-Is-Purelib"), "false")
        self.assertEqual(wheel_msg.get_all("Tag"), [tag])
        self.assertEqual(wheel_msg.get_payload().strip(), "")
        self._check_dependencies(pkg_meta)
        self.assertIn("[vllm.general_plugins]", ep_text)
        self.assertIn("utq = utq.vllm:register_plugin", ep_text)

    def test_macos_metal_wheel_integrity(self) -> None:
        path = self._artifact("utq-*-py3-none-macosx_15_0_arm64.whl")
        names, wheel_meta, pkg_meta, _ = _verify_wheel_record(path)
        self._check_dependencies(pkg_meta)
        for req in (
            "utq/_libs/utq_metal32.metallib", "utq/_libs/utq_metal4.metallib",
            "utq/_libs/libutq_metal_runtime.dylib", "utq/_libs/utq_trellis_enc_m32.metallib",
            "utq/_libs/libutq_metal_enc.dylib", "utq/_native_quantizer/utq_trellis_enc.metal",
            "utq/_native_quantizer/utq_metal_enc.mm", "utq/mlx/exact_verify.py",
            "utq/_native_mlx/exact_verify_lm.metal", "utq/_native_mlx/exact_verify_can.metal",
        ):
            self.assertIn(req, names)
        self.assertTrue(any(n.endswith("share/utq/tools/repack_wire_names.py") for n in names))
        self.assertTrue(any(n.endswith("share/utq/tools/build_reuse_hashes.py") for n in names))
        wheel_msg = email.message_from_string(wheel_meta)
        self.assertEqual(wheel_msg.get("Root-Is-Purelib"), "false")
        self.assertEqual(wheel_msg.get_all("Tag"), ["py3-none-macosx_15_0_arm64"])
        self.assertEqual(wheel_msg.get_payload().strip(), "")
        osvers = _verify_macos_wheel_metallibs(path)
        self.assertLessEqual(osvers["utq_metal32.metallib"], (15, 0))
        self.assertLessEqual(osvers["utq_trellis_enc_m32.metallib"], (15, 0))
        self.assertLessEqual(osvers["utq_metal4.metallib"], (26, 0))


if __name__ == "__main__":
    unittest.main()
