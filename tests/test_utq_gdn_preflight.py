# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the `[gdn]` optional extra and GDN/Triton/FLA CLI preflight checks."""
from __future__ import annotations

import contextlib
import importlib.metadata
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq.cli import main as cli_main  # noqa: E402
from utq.cli.gdn_preflight import (  # noqa: E402
    collect_gdn_preflight_warnings,
    format_gdn_doctor_line,
    model_has_gdn_layers,
    probe_gdn_runtime,
)
from utq.pv_tuning._seq_compat import detect_fast_gdn_kernels  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli_main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class TestGdnPreflight(unittest.TestCase):
    def test_model_has_gdn_layers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            lin = root / "gdn_cfg"
            lin.mkdir()
            (lin / "config.json").write_text(
                json.dumps({"text_config": {"layer_types": ["linear_attention", "full_attention"]}}),
                encoding="utf-8",
            )
            self.assertTrue(model_has_gdn_layers(lin))

            idx_only = root / "gdn_idx"
            idx_only.mkdir()
            (idx_only / "config.json").write_text(json.dumps({"model_type": "custom"}), encoding="utf-8")
            (idx_only / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.layers.0.linear_attn.in_proj_qkv.weight": "s.safetensors"}}),
                encoding="utf-8",
            )
            self.assertTrue(model_has_gdn_layers(idx_only))

            llama = root / "llama"
            llama.mkdir()
            (llama / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            self.assertFalse(model_has_gdn_layers(llama))
            self.assertFalse(model_has_gdn_layers(root / "missing"))
            self.assertFalse(model_has_gdn_layers(None))

    def test_probe_gdn_runtime_states(self) -> None:
        # Missing fla.ops.gated_delta_rule
        with (
            mock.patch("utq.cli.gdn_preflight._has_module", side_effect=lambda n: n == "einops"),
            mock.patch("utq.cli.gdn_preflight.find_triton_c_compiler", return_value="/usr/bin/gcc"),
        ):
            r = probe_gdn_runtime(sm="sm_120")
        self.assertFalse(r["fla_ready"])
        self.assertEqual(len(r["warnings"]), 1)
        self.assertIn('utq[gdn]', r["warnings"][0])
        self.assertIn("not installed", format_gdn_doctor_line(r))

        # Installed fla + einops, missing C compiler
        with (
            mock.patch("utq.cli.gdn_preflight._has_module", return_value=True),
            mock.patch("utq.cli.gdn_preflight.find_triton_c_compiler", return_value=None),
        ):
            r = probe_gdn_runtime(sm="sm_120")
        self.assertFalse(r["fla_ready"])
        self.assertEqual(len(r["warnings"]), 1)
        self.assertIn("no C compiler", r["warnings"][0])
        self.assertIn("missing C compiler", format_gdn_doctor_line(r))

        # Ready on Blackwell with Triton 3.6.0 -> advisory warning
        with (
            mock.patch("utq.cli.gdn_preflight._has_module", return_value=True),
            mock.patch("utq.cli.gdn_preflight.find_triton_c_compiler", return_value="/usr/bin/gcc"),
            mock.patch("utq.cli.gdn_preflight.importlib.metadata.version", return_value="3.6.0"),
        ):
            r = probe_gdn_runtime(sm="sm_120")
        self.assertTrue(r["fla_ready"])
        self.assertEqual(len(r["warnings"]), 1)
        self.assertIn("3.7.1", r["warnings"][0])
        self.assertIn("fla ready (triton 3.6.0, cc=gcc)", format_gdn_doctor_line(r))

        # Ready on Blackwell with Triton 3.7.1 -> zero warnings
        with (
            mock.patch("utq.cli.gdn_preflight._has_module", return_value=True),
            mock.patch("utq.cli.gdn_preflight.find_triton_c_compiler", return_value="/usr/bin/gcc"),
            mock.patch("utq.cli.gdn_preflight.importlib.metadata.version", return_value="3.7.1"),
        ):
            r = probe_gdn_runtime(sm="sm_120")
        self.assertTrue(r["fla_ready"])
        self.assertEqual(r["warnings"], [])

        # Missing triton distribution handled cleanly
        with (
            mock.patch("utq.cli.gdn_preflight._has_module", return_value=False),
            mock.patch(
                "utq.cli.gdn_preflight.importlib.metadata.version",
                side_effect=importlib.metadata.PackageNotFoundError("triton"),
            ),
        ):
            r = probe_gdn_runtime()
        self.assertIsNone(r["triton_version"])

    def test_collect_gdn_warnings_gated_by_cuda_and_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            gdn = root / "gdn"
            gdn.mkdir()
            (gdn / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
            llama = root / "llama"
            llama.mkdir()
            (llama / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            with mock.patch("utq.cli.gdn_preflight.probe_gdn_runtime", return_value={"warnings": ["w1"]}):
                self.assertEqual(collect_gdn_preflight_warnings(model_dir=gdn, is_cuda=False), [])
                self.assertEqual(collect_gdn_preflight_warnings(model_dir=llama, is_cuda=True), [])
                self.assertEqual(collect_gdn_preflight_warnings(model_dir=gdn, is_cuda=True), ["w1"])

    def test_detect_fast_gdn_kernels_checks_fla_ops_and_cc(self) -> None:
        def _fake_spec(name: str) -> bool:
            return name in ("fla", "einops")  # bare fla without fla.ops.gated_delta_rule

        with (
            mock.patch("utq.pv_tuning._seq_compat._safe_find_spec", side_effect=_fake_spec),
            mock.patch("utq.pv_tuning._seq_compat._has_triton_c_compiler", return_value=True),
        ):
            res = detect_fast_gdn_kernels()
        self.assertFalse(res["fla"])
        self.assertFalse(res["fla_ready"])
        self.assertTrue(res["triton_c_compiler"])

        with (
            mock.patch("utq.pv_tuning._seq_compat._safe_find_spec", side_effect=lambda n: n != "causal_conv1d"),
            mock.patch("utq.pv_tuning._seq_compat._has_triton_c_compiler", return_value=False),
        ):
            res2 = detect_fast_gdn_kernels()
        self.assertTrue(res2["fla"])
        self.assertFalse(res2["triton_c_compiler"])
        self.assertFalse(res2["fla_ready"])

    def test_convert_and_tune_dry_run_emit_warnings_only_for_gdn_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            gdn = root / "gdn_model"
            gdn.mkdir()
            (gdn / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
            llama = root / "llama_model"
            llama.mkdir()
            (llama / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            corp = root / "pv.jsonl"
            corp.write_text('{"text":"hi"}\n', encoding="utf-8")
            ckpt = root / "ckpt"
            ckpt.mkdir()

            with mock.patch("utq.cli.gdn_preflight.probe_gdn_runtime", return_value={"warnings": ["need utq[gdn]"]}):
                rc, out, err = _run_cli([
                    "convert", str(gdn), "-o", str(root / "o1"), "-b", "4.0",
                    "--device", "cuda:0", "--dry-run", "--json",
                ])
                self.assertEqual(rc, 0, err)
                self.assertEqual(json.loads(out)["warnings"], ["need utq[gdn]"])

                rc2, out2, err2 = _run_cli([
                    "convert", str(llama), "-o", str(root / "o2"), "-b", "4.0",
                    "--device", "cuda:0", "--dry-run", "--json",
                ])
                self.assertEqual(rc2, 0, err2)
                self.assertNotIn("warnings", json.loads(out2))

                rc3, out3, err3 = _run_cli([
                    "tune", "run", str(ckpt), "--base-model", str(gdn), "-o", str(root / "o3"),
                    "--corpus", str(corp), "--device", "cuda:0", "--dry-run", "--json",
                ])
                self.assertEqual(rc3, 0, err3)
                self.assertEqual(json.loads(out3)["warnings"], ["need utq[gdn]"])

                rc4, out4, err4 = _run_cli([
                    "tune", "run", str(ckpt), "--base-model", str(gdn), "-o", str(root / "o4"),
                    "--corpus", str(corp), "--device", "mps", "--dry-run", "--json",
                ])
                self.assertEqual(rc4, 0, err4)
                self.assertNotIn("warnings", json.loads(out4))

    def test_doctor_includes_gdn_kernels_on_linux_cuda(self) -> None:
        fake_gdn = {
            "fla_ops_installed": False, "einops_installed": False, "causal_conv1d_installed": False,
            "c_compiler": "/usr/bin/gcc", "triton_version": "3.6.0", "fla_ready": False,
            "warnings": ["gdn missing"],
        }
        fake_gpus = [{"index": 0, "name": "RTX PRO 6000", "vram_gib": 96.0, "sm": "sm_120", "driver": "595"}]
        with (
            mock.patch("utq.cli.cmd_doctor.platform.system", return_value="Linux"),
            mock.patch("utq.cli.cmd_doctor._detect_nvidia_gpus", return_value=fake_gpus),
            mock.patch("utq.cli.cmd_doctor._probe_cublas_available", return_value=None),
            mock.patch("utq.cli.cmd_doctor._pkg_version", return_value=None),
            mock.patch("utq.cli.cmd_doctor.linux_host_ram_gib", return_value=(128.0, 100.0)),
            mock.patch("utq.cli.gdn_preflight.probe_gdn_runtime", return_value=fake_gdn),
        ):
            rc, out, err = _run_cli(["doctor", "--platform", "cuda", "--json"])
        self.assertEqual(rc, 0, err)
        hw = json.loads(out)["hardware"]
        self.assertEqual(hw["gdn_kernels"], fake_gdn)
        self.assertIn("gdn missing", hw["warnings"])

    def test_broken_fla_oserror_does_not_abort_probes(self) -> None:
        from utq.cli.gdn_preflight import _has_module
        from utq.pv_tuning._seq_compat import _safe_find_spec

        with mock.patch("importlib.util.find_spec", side_effect=OSError("bad native lib")):
            self.assertFalse(_has_module("fla.ops.gated_delta_rule"))
            self.assertFalse(_safe_find_spec("fla.ops.gated_delta_rule"))


if __name__ == "__main__":
    unittest.main()
