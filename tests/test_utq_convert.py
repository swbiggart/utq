# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the single-command end-to-end `utq convert` workflow."""
from __future__ import annotations

import contextlib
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


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli_main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class TestUtqConvert(unittest.TestCase):
    def _make_model_dir(self, root: pathlib.Path) -> pathlib.Path:
        mdir = root / "model_bf16"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps({
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "hidden_size": 128,
            "intermediate_size": 256,
            "head_dim": 32,
            "vocab_size": 512,
        }), encoding="utf-8")
        return mdir

    def test_dry_run_pure_stdlib_zero_writes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_utq"
            with mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=None):
                rc, out, err = _run_cli(["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--dry-run", "--json"])
            self.assertEqual(rc, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["packaging_mode"], "complete")
            self.assertEqual(payload["dataset"], "mix")
            self.assertFalse(odir.exists())

    def test_validation_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out"
            pv_corp = root / "pv.jsonl"
            pv_corp.write_text('{"text":"hi"}\n', encoding="utf-8")
            bad_argvs = (
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--kv-gib", "2.0"],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--packaging-mode", "overlay",
                 "--ple-quant", "nf4_gs64"],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--allow-rtn-fallback", "--mode", "sequential"],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--hessian-dir", str(root / "h"),
                 "--corpus", str(pv_corp)],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--hessian-dir", str(root / "missing_h")],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--pv-corpus", str(pv_corp)],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--pv-preset", "fast"],
                ["convert", str(mdir), "-o", str(mdir), "-b", "4.0"],
                ["convert", str(mdir), "-o", "/", "-b", "4.0"],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--progress-jsonl", str(odir / "p.jsonl")],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--pv-tune", "--pv-corpus", str(pv_corp),
                 "--progress-jsonl", str(root / ".utq-pv-cand.out" / "p.jsonl")],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--mix-corpus", str(pv_corp)],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--capture-lm-head-fisher",
                 "--no-lm-head-fisher"],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--stream-layers", "--gpus", "0,1"],
                ["convert", str(mdir), "-o", str(odir), "-b", "4.0", "--viterbi-warmup-steps", "0"],
                ["convert", str(mdir), "-o", str(odir), "-b", "1.0", "--codebook-id", "1"],
            )
            for argv in bad_argvs:
                rc, _, _ = _run_cli(argv)
                self.assertEqual(rc, 2, f"expected exit 2 for {argv}")

    def test_sequential_rejects_incompatible_flags_without_hessian_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_seq_bad"
            cases = (
                ["--save-hessians-dir", str(root / "save_h")],
                ["--shard-pool", str(root / "pool")],
            )
            for extra in cases:
                rc, _, err = _run_cli(["convert", str(mdir), "-o", str(odir), "-b", "3.5", "--preset", "quality", "--mode", "sequential", *extra])
                self.assertEqual(rc, 2, f"expected exit 2 for {extra}")
                self.assertIn("--mode standard", err, f"expected --mode standard hint for {extra}: {err}")

    def test_route_inline_sequential_apple_silicon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_seq_mps"
            for dev_flag, mock_arm in (("--device", False), ("--device", True)):
                dev_val = "metal" if not mock_arm else "auto"
                seen_cfgs: list[object] = []
                fake_cal = mock.MagicMock()
                fake_cal.CalibrationConfig = lambda **kw: type("CC", (), kw)()
                fake_seq = mock.MagicMock()
                fake_seq.run_sequential_calibration.side_effect = lambda cfg, **_kw: seen_cfgs.append(cfg) or {}
                with (
                    mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()),
                    mock.patch("utq.cli.cmd_convert._is_apple_silicon", return_value=mock_arm),
                    mock.patch.dict(
                        sys.modules,
                        {"utq.calibrate": fake_cal, "utq.pipeline.sequential_runner": fake_seq},
                    ),
                    mock.patch("utq.cli.cmd_convert.finalize_utq_dir", return_value={"total_bytes": 100}),
                    mock.patch("utq.cli.cmd_convert.verify_utq_dir", return_value={"ok": True}),
                ):
                    rc, out, err = _run_cli([
                        "convert", str(mdir), "-o", str(odir), "-b", "3.5", "--preset", "quality", "--mode", "sequential",
                        dev_flag, dev_val, "--json",
                    ])
                self.assertEqual(rc, 0, err)
                self.assertEqual(json.loads(out)["route"], "inline")
                self.assertEqual(len(seen_cfgs), 1)
                self.assertEqual(getattr(seen_cfgs[0], "device"), "mps")
                self.assertEqual(getattr(seen_cfgs[0], "device_id"), 0)

    def test_tui_json_clean_stdout_and_dry_run_plan_render(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_tui"
            hdir = root / "hess"
            hdir.mkdir()
            fake_plan = {
                "model_dir_name": mdir.name,
                "granularity": "layer",
                "target_gib": 16.0,
                "avg_quant_bpw": 3.5,
                "rate_spec": "0:3.0,1:4.0",
                "predicted_kl_reduction_vs_uniform_pct": 12.0,
                "recommendation": "mixed_recommended",
                "summary": {"avg_quant_bpw": 3.5, "estimated_resident_gib": 15.2},
                "budget_breakdown_bytes": {
                    "fixed_resident_bytes": 1 << 30,
                    "quantized_bytes": 12 << 30,
                    "kv_reserve_bytes": 2 << 30,
                    "offloaded_bytes": 0,
                    "total_resident_bytes": 15 << 30,
                },
                "layers": {"0": {"bpw_x2": 6, "cb_id": 0, "bytes": 6 << 30},
                           "1": {"bpw_x2": 8, "cb_id": 1, "bytes": 6 << 30}},
            }
            with mock.patch("utq.cli.cmd_convert.plan_allocation", return_value=fake_plan):
                rc, out, err = _run_cli([
                    "convert", str(mdir), "-o", str(odir), "--target-gib", "16", "--dry-run",
                ])
            self.assertEqual(rc, 0, err)
            self.assertIn("Weighted avg bpw", out)
            self.assertIn("3.50", out)
            self.assertFalse(odir.exists())

            fake_pipe = mock.MagicMock()
            fake_pipe.QuantizeConfig = lambda **kw: type("QC", (), kw)()
            fake_pipe.quantize_model.return_value = {"out_dir": str(odir)}
            with (
                mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()),
                mock.patch("utq.cli.cmd_convert.plan_allocation", return_value=fake_plan),
                mock.patch("utq.cli.convert_preflight.shutil.disk_usage", return_value=mock.Mock(free=32 << 30)),
                mock.patch.dict(sys.modules, {"utq.pipeline": fake_pipe}),
                mock.patch("utq.cli.cmd_convert.finalize_utq_dir", return_value={"total_bytes": 4096}),
                mock.patch("utq.cli.cmd_convert.verify_utq_dir", return_value={"ok": True}),
            ):
                rc_j, out_j, err_j = _run_cli([
                    "convert", str(mdir), "-o", str(odir), "--target-gib", "16",
                    "--hessian-dir", str(hdir), "--json",
                ])
            self.assertEqual(rc_j, 0, err_j)
            self.assertEqual(err_j, "")
            payload = json.loads(out_j)
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["verify"]["ok"])

    def test_route_pre_captured_finalize_verify_and_pv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_utq"
            hdir = root / "hessians"
            hdir.mkdir()
            pv_corp = root / "pv.jsonl"
            pv_corp.write_text('{"text":"row"}\n', encoding="utf-8")

            fake_pipe = mock.MagicMock()
            fake_pipe.QuantizeConfig = lambda **kw: type("QC", (), kw)()
            fake_pipe.quantize_model.return_value = {"out_dir": str(odir)}
            calls: list[str] = []

            def _fake_fin(out_p: pathlib.Path, **kw: object) -> dict[str, object]:
                calls.append("finalize")
                self.assertEqual(kw.get("complete_from"), mdir)
                self.assertIsNone(kw.get("model_dir"))
                return {"out_dir": str(out_p), "total_bytes": 12345, "packaging_mode": "complete"}

            def _fake_ver(path: pathlib.Path, **kw: object) -> dict[str, object]:
                calls.append(f"verify:{path.name}")
                self.assertTrue(kw.get("strict_align"))
                return {"ok": True, "path": str(path)}

            def _fake_pv(*_a: object, **kw: object) -> dict[str, object]:
                calls.append("pv")
                return {"out_dir": str(pathlib.Path(str(kw["ckpt_dir"])).with_name("out_utq-pv"))}

            with (
                mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()),
                mock.patch.dict(sys.modules, {"utq.pipeline": fake_pipe}),
                mock.patch("utq.cli.cmd_convert.finalize_utq_dir", side_effect=_fake_fin),
                mock.patch("utq.cli.cmd_convert.verify_utq_dir", side_effect=_fake_ver),
                mock.patch("utq.cli.cmd_convert._maybe_run_post_quant_pv_tune", side_effect=_fake_pv),
            ):
                rc, out, err = _run_cli([
                    "convert", str(mdir), "-o", str(odir), "-b", "4.0", "--hessian-dir", str(hdir),
                    "--pv-tune", "--pv-corpus", str(pv_corp), "--check-sha256",
                ])
            self.assertEqual(rc, 0, err)
            self.assertEqual(calls, ["finalize", "verify:out_utq", "pv", "verify:out_utq-pv"])
            self.assertIn("Next: utq serve", out)
            self.assertIn("out_utq-pv", out)

    def test_route_two_step_cleans_temp_hessians(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_two"
            seen_h: list[pathlib.Path] = []

            fake_cal = mock.MagicMock()
            fake_cal.CalibrationConfig = lambda **kw: type("CC", (), kw)()

            def _fake_run_cal(cfg: object) -> dict[str, object]:
                seen_h.append(getattr(cfg, "save_hessians_dir"))
                return {}

            fake_cal.run_calibration.side_effect = _fake_run_cal
            fake_pipe = mock.MagicMock()
            fake_pipe.QuantizeConfig = lambda **kw: type("QC", (), kw)()
            fake_pipe.quantize_model.return_value = {"out_dir": str(odir)}

            with (
                mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()),
                mock.patch("utq.cli.cmd_convert._is_apple_silicon", return_value=True),
                mock.patch.dict(sys.modules, {"utq.calibrate": fake_cal, "utq.pipeline": fake_pipe}),
                mock.patch("utq.cli.cmd_convert.finalize_utq_dir", return_value={"total_bytes": 100}),
                mock.patch("utq.cli.cmd_convert.verify_utq_dir", return_value={"ok": True}),
            ):
                rc, _, err = _run_cli(
                    ["convert", str(mdir), "-o", str(odir), "-b", "3.0", "--device", "auto", "--json"]
                )
            self.assertEqual(rc, 0, err)
            self.assertEqual(len(seen_h), 1)
            self.assertFalse(seen_h[0].exists(), "temporary Hessian dir should be cleaned up")

    def test_route_inline_sequential(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_seq"
            fake_cal = mock.MagicMock()
            fake_cal.CalibrationConfig = lambda **kw: type("CC", (), kw)()
            fake_seq = mock.MagicMock()
            fake_seq.run_sequential_calibration.return_value = {}

            with (
                mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()),
                mock.patch.dict(
                    sys.modules,
                    {"utq.calibrate": fake_cal, "utq.pipeline.sequential_runner": fake_seq},
                ),
                mock.patch("utq.cli.cmd_convert.finalize_utq_dir", return_value={"total_bytes": 100}),
                mock.patch("utq.cli.cmd_convert.verify_utq_dir", return_value={"ok": True}),
            ):
                rc, out, err = _run_cli([
                    "convert", str(mdir), "-o", str(odir), "-b", "3.5", "--preset", "quality", "--mode", "sequential",
                    "--device", "cuda:0", "--json",
                ])
            self.assertEqual(rc, 0, err)
            fake_seq.run_sequential_calibration.assert_called_once()
            self.assertEqual(json.loads(out)["route"], "inline")

    def test_real_mps_inline_validator_and_cli_gate(self) -> None:
        from utq._cli_util import CliUsageError, parse_calibrate_device
        from utq.calibrate.data import CalibrationConfig, _validate_calibrate_config

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_mps_real"
            for dev in ("mps", "metal"):
                cfg = CalibrationConfig(
                    model_dir=mdir, cal_path=None, out_dirs={"3.5": odir},
                    device=dev, hessians_only=False, dataset="mix",
                )
                with self.assertRaises(ValueError):
                    _validate_calibrate_config(cfg)
                self.assertEqual(_validate_calibrate_config(cfg, allow_mps_inline=True), ("mps", 0))
                with self.assertRaises(CliUsageError):
                    parse_calibrate_device(dev, None, hessians_only=False)
                self.assertEqual(
                    parse_calibrate_device(dev, None, hessians_only=False, allow_mps_inline=True), ("mps", 0)
                )

    def test_budget_planning_honors_exclude_proj_and_real_summary(self) -> None:
        from utq.allocate.planner import plan_allocation_from_headers
        from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

        # 8192x8192 BF16 projection = 128 MiB; target_gib=0.0625 (64 MiB) fits only if not excluded.
        hdrs = {
            "model.layers.0.self_attn.o_proj.weight": ("BF16", [128, 128], 128 * 128 * 2),
            "model.layers.0.linear_attn.out_proj.weight": ("BF16", [8192, 8192], 8192 * 8192 * 2),
        }
        p_incl = plan_allocation_from_headers(hdrs, "toy", target_gib=0.0625, min_bpw=2.0, max_bpw=6.0)
        self.assertLessEqual(p_incl["estimated_resident_gib"], 0.0625)
        with self.assertRaises(ValueError):
            plan_allocation_from_headers(
                hdrs, "toy", target_gib=0.0625, min_bpw=2.0, max_bpw=6.0,
                exclude_proj=("linear_attn.out_proj",),
            )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            write_aligned_safetensors_streaming(
                mdir / "model.safetensors",
                [
                    TensorWriteSpec("model.layers.0.self_attn.o_proj.weight", "BF16", [128, 128], b"\x00" * 32768),
                    TensorWriteSpec("model.layers.1.self_attn.o_proj.weight", "BF16", [128, 128], b"\x00" * 32768),
                ],
            )
            odir = root / "out_plan_real"
            plan_p = root / "saved.json"
            plan_p.write_text(json.dumps({
                "schema_version": "utq.plan.v1", "model_dir_name": mdir.name, "scope": "all",
                "layers": {"0": {"bpw_x2": 6, "cb_id": 0}, "1": {"bpw_x2": 8, "cb_id": 1}},
            }), encoding="utf-8")
            rc_excl, _, _ = _run_cli([
                "convert", str(mdir), "-o", str(odir), "--plan", str(plan_p),
                "--exclude-proj", "linear_attn.out_proj", "--dry-run",
            ])
            self.assertEqual(rc_excl, 2)

            rc_j, out_j, err_j = _run_cli([
                "convert", str(mdir), "-o", str(odir), "--target-gib", "1.0", "--dry-run", "--json",
            ])
            self.assertEqual(rc_j, 0, err_j)
            ps = json.loads(out_j)["plan_summary"]
            self.assertIsInstance(ps, dict)
            self.assertIsInstance(ps["avg_quant_bpw"], float)
            self.assertIsInstance(ps["estimated_resident_gib"], float)

            rc_t, out_t, err_t = _run_cli([
                "convert", str(mdir), "-o", str(odir), "--target-gib", "1.0", "--dry-run",
            ])
            self.assertEqual(rc_t, 0, err_t)
            self.assertIn("Plan:", out_t)
            self.assertNotIn("Rate spec:  None", out_t)

    def test_input_progress_overlap_overlay_and_dry_run_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_val"
            corp = root / "cal.jsonl"
            corp.write_text('{"text":"ok"}\n', encoding="utf-8")
            mcorp = root / "mix.jsonl"
            mcorp.write_text('{"text":"mix"}\n', encoding="utf-8")
            plan_p = root / "plan.json"
            plan_p.write_text(json.dumps({
                "schema_version": "utq.plan.v1", "model_dir_name": mdir.name, "scope": "all",
                "layers": {"0": {"bpw_x2": 6, "cb_id": 0}},
            }), encoding="utf-8")
            for argv in (
                ["convert", str(mdir), "-o", str(odir), "-b", "3.0", "--corpus", str(corp),
                 "--progress-jsonl", str(corp), "--dry-run"],
                ["convert", str(mdir), "-o", str(odir), "-b", "3.0", "--corpus", str(corp),
                 "--mix-corpus", str(mcorp), "--progress-jsonl", str(mcorp), "--dry-run"],
                ["convert", str(mdir), "-o", str(odir), "--plan", str(plan_p),
                 "--progress-jsonl", str(plan_p), "--dry-run"],
                ["convert", str(mdir), "-o", str(odir), "-b", "3.0", "--corpus", str(root / "missing.jsonl"),
                 "--dry-run"],
                ["convert", str(mdir), "-o", str(odir), "-b", "3.0", "--corpus", str(corp),
                 "--mix-corpus", str(root / "missing_mix.jsonl"), "--dry-run"],
                ["convert", str(mdir), "-o", str(odir), "-b", "3.0", "--progress-jsonl", "", "--dry-run"],
                ["convert", str(mdir), "-o", str(odir), "-b", "3.0", "--device", "cuda:0",
                 "--capture-lm-head-fisher", "--dry-run"],
            ):
                rc, _, _ = _run_cli(argv)
                self.assertEqual(rc, 2, f"expected exit 2 for {argv}")

            # Overlay into existing complete dir fails closed in dry-run too.
            complete_out = root / "existing_complete"
            complete_out.mkdir()
            (complete_out / "model-utq-passthrough.safetensors").write_bytes(b"")
            rc_ov, _, _ = _run_cli([
                "convert", str(mdir), "-o", str(complete_out), "-b", "3.0",
                "--packaging-mode", "overlay", "--dry-run",
            ])
            self.assertEqual(rc_ov, 2)

            complete_cfg = root / "existing_complete_cfg"
            complete_cfg.mkdir()
            (complete_cfg / "utq_config.json").write_text(json.dumps({"packaging_mode": "complete"}), encoding="utf-8")
            rc_ov2, _, _ = _run_cli([
                "convert", str(mdir), "-o", str(complete_cfg), "-b", "3.0",
                "--packaging-mode", "overlay", "--dry-run",
            ])
            self.assertEqual(rc_ov2, 2)

    def test_two_step_plan_scope_and_deterministic_capture(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_twostep_det"
            from utq.allocate import plan_allocation
            from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

            write_aligned_safetensors_streaming(mdir / "model.safetensors", [
                TensorWriteSpec(f"model.layers.{i}.self_attn.o_proj.weight", "BF16", [128, 128], bytes(32768))
                for i in range(2)
            ])
            plan_p = root / "plan_all.json"
            plan_p.write_text(json.dumps(plan_allocation(mdir, target_bpw=4, scope="all")), encoding="utf-8")
            rc_bad, _, _ = _run_cli([
                "convert", str(mdir), "-o", str(odir), "--plan", str(plan_p), "--scope", "dense", "--dry-run",
            ])
            self.assertEqual(rc_bad, 2)

            seen_scopes: list[str] = []
            seen_excludes: list[tuple[str, ...]] = []
            det_flags: list[tuple[bool, int | None]] = []
            fake_cal = mock.MagicMock()
            fake_cal.CalibrationConfig = lambda **kw: type("CC", (), kw)()
            fake_cal.run_calibration.side_effect = lambda cfg: (
                seen_scopes.append(getattr(cfg, "scope")),
                seen_excludes.append(tuple(getattr(cfg, "exclude_proj") or ())),
            ) and {}
            fake_pipe = mock.MagicMock()
            fake_pipe.QuantizeConfig = lambda **kw: type("QC", (), kw)()
            fake_pipe.quantize_model.side_effect = lambda cfg: seen_scopes.append(getattr(cfg, "scope")) or {}

            @contextlib.contextmanager
            def _spy_det(enabled: bool, seed: int | None = None):
                det_flags.append((bool(enabled), seed))
                yield

            fake_seq_prog = mock.MagicMock()
            fake_seq_prog.deterministic_execution.side_effect = _spy_det
            fake_seq = mock.MagicMock()
            fake_seq.progress = fake_seq_prog

            with (
                mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()),
                mock.patch("utq.cli.cmd_convert._is_apple_silicon", return_value=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "utq.calibrate": fake_cal,
                        "utq.pipeline": fake_pipe,
                        "utq.sequential": fake_seq,
                        "utq.sequential.progress": fake_seq_prog,
                    },
                ),
                mock.patch(
                    "utq.cli.cmd_convert.finalize_utq_dir",
                    return_value={"total_bytes": 100, "packaging_mode": "complete"},
                ),
                mock.patch("utq.cli.cmd_convert.verify_utq_dir", return_value={"ok": True}),
            ):
                rc, out, err = _run_cli([
                    "convert", str(mdir), "-o", str(odir), "--plan", str(plan_p),
                    "--deterministic", "--seed", "19", "--device", "auto", "--json",
                ])
                rc_ex, out_ex, err_ex = _run_cli([
                    "convert", str(mdir), "-o", str(root / "out_twostep_excl"), "-b", "3.0",
                    "--exclude-proj", "self_attn.q_proj", "--seed", "23", "--device", "auto", "--json",
                ])
            self.assertEqual(rc, 0, out + err)
            self.assertEqual(rc_ex, 0, out_ex + err_ex)
            self.assertEqual(seen_scopes, ["all", "all", "auto", "auto"])
            self.assertEqual(seen_excludes, [(), ("self_attn.q_proj",)])
            self.assertEqual(det_flags, [(True, 19), (False, 23)])

    def test_filesystem_alias_path_collisions(self) -> None:
        import os
        from utq.cli._convert_helpers import _is_case_insensitive_dir, _paths_overlap

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_dir"
            corp = root / "cal.jsonl"
            corp.write_text('{"text":"ok"}\n', encoding="utf-8")
            hlink = root / "log"
            os.link(corp, hlink)

            self.assertTrue(_paths_overlap(corp, hlink))
            rc_hl, _, _ = _run_cli([
                "convert", str(mdir), "-o", str(odir), "-b", "3.0",
                "--corpus", str(corp), "--progress-jsonl", str(hlink), "--dry-run",
            ])
            self.assertEqual(rc_hl, 2)

            if _is_case_insensitive_dir(root):
                cases = (
                    (corp, root / "CAL.jsonl", [
                        "convert", str(mdir), "-o", str(odir), "-b", "3.0",
                        "--corpus", str(corp), "--progress-jsonl", str(root / "CAL.jsonl"), "--dry-run",
                    ]),
                    (mdir / "config.json", root / "MODEL_BF16" / "config.json", [
                        "convert", str(mdir), "-o", str(odir), "-b", "3.0",
                        "--progress-jsonl", str(root / "MODEL_BF16" / "config.json"), "--dry-run",
                    ]),
                    (mdir, root / "MODEL_BF16" / "new_log.jsonl", [
                        "convert", str(mdir), "-o", str(odir), "-b", "3.0",
                        "--progress-jsonl", str(root / "MODEL_BF16" / "new_log.jsonl"), "--dry-run",
                    ]),
                    (odir, root / "OUT_DIR" / "p.jsonl", [
                        "convert", str(mdir), "-o", str(odir), "-b", "3.0",
                        "--progress-jsonl", str(root / "OUT_DIR" / "p.jsonl"), "--dry-run",
                    ]),
                )
                for p_a, p_b, argv in cases:
                    self.assertTrue(_paths_overlap(p_a, p_b), f"expected overlap: {p_a} vs {p_b}")
                    rc_ci, _, _ = _run_cli(argv)
                    self.assertEqual(rc_ci, 2, f"expected exit 2 for {argv}")

    def test_external_hardlink_progress_and_apfs_unicode_alias(self) -> None:
        import os
        from utq._core.term import open_safe_progress_handle
        from utq.cli._convert_helpers import _paths_overlap

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            cfg_p = mdir / "config.json"
            orig_bytes = cfg_p.read_bytes()
            ext_link = root / "external_log.jsonl"
            os.link(cfg_p, ext_link)
            odir = root / "out_hl"

            for extra in (["--dry-run"], []):
                with mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()):
                    rc, _, _ = _run_cli([
                        "convert", str(mdir), "-o", str(odir), "-b", "3.0",
                        "--progress-jsonl", str(ext_link), *extra,
                    ])
                self.assertEqual(rc, 2)
                self.assertFalse(odir.exists())
                self.assertEqual(cfg_p.read_bytes(), orig_bytes)

            with self.assertRaises(ValueError):
                open_safe_progress_handle(ext_link)
            self.assertEqual(cfg_p.read_bytes(), orig_bytes)

            if sys.platform == "darwin":
                out_nfc = root / "caf\u00e9"
                prog_nfd = root / "cafe\u0301" / "utq_config.json"
                self.assertTrue(_paths_overlap(out_nfc, prog_nfd))
                for extra in (["--dry-run"], []):
                    with mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()):
                        rc_u, _, _ = _run_cli([
                            "convert", str(mdir), "-o", str(out_nfc), "-b", "3.0",
                            "--progress-jsonl", str(prog_nfd), *extra,
                        ])
                    self.assertEqual(rc_u, 2)
                    self.assertFalse(out_nfc.exists())

    def test_no_dirs_created_on_usage_plan_or_missing_dep_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_model_dir(root)
            odir = root / "out_never"
            hdir = root / "h_never"
            pdir = root / "pool_never"
            bad_plan = root / "bad_plan.json"
            bad_plan.write_text("{not valid json", encoding="utf-8")

            # 1. Invalid --chat-template off with default --dataset mix
            rc1, _, _ = _run_cli([
                "convert", str(mdir), "-o", str(odir), "-b", "3.0", "--chat-template", "off",
                "--save-hessians-dir", str(hdir), "--shard-pool", str(pdir),
            ])
            self.assertEqual(rc1, 2)
            for p in (odir, hdir, pdir):
                self.assertFalse(p.exists(), f"{p} should not be created on usage error")

            # 2. Malformed --plan JSON exits 2 and names the plan file
            rc2, _, err2 = _run_cli([
                "convert", str(mdir), "-o", str(odir), "--plan", str(bad_plan),
                "--save-hessians-dir", str(hdir), "--shard-pool", str(pdir),
            ])
            self.assertEqual(rc2, 2)
            self.assertIn(bad_plan.name, err2)
            for p in (odir, hdir, pdir):
                self.assertFalse(p.exists(), f"{p} should not be created on bad --plan")

            # 3. Missing torch dependency leaves output dirs untouched
            with mock.patch(
                "utq.cli.cmd_convert.importlib.util.find_spec",
                side_effect=lambda name: None if name == "torch" else object(),
            ):
                rc3, _, _ = _run_cli([
                    "convert", str(mdir), "-o", str(odir), "-b", "3.0",
                    "--save-hessians-dir", str(hdir), "--shard-pool", str(pdir),
                ])
            self.assertNotEqual(rc3, 0)
            for p in (odir, hdir, pdir):
                self.assertFalse(p.exists(), f"{p} should not be created when torch is missing")


if __name__ == "__main__":
    unittest.main()
