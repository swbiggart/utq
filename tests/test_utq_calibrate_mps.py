# SPDX-License-Identifier: Apache-2.0
"""Tests for Apple Silicon MPS / CPU device selection and live MPS Hessian calibration."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(UTQ_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(UTQ_ROOT / "python"))

import utq.calibrate as utq_cal  # noqa: E402
import utq.cli as cli  # noqa: E402
from utq.calibrate import CalibrationConfig, run_calibration  # noqa: E402
from utq.calibrate.data import _load_hf_model  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


class TestCalibrateMpsCliAndConfig(unittest.TestCase):
    """Verify `--device mps|metal|cpu|auto|cuda:N` validation and fail-closed guards."""

    def test_cli_accepts_mps_metal_cpu_for_hessians_only_and_rejects_inline(self) -> None:
        captured: list[CalibrationConfig] = []

        def _fake_run(cfg: CalibrationConfig) -> dict[str, Any]:
            captured.append(cfg)
            return {
                "mode": "hessians_only",
                "save_hessians_dir": str(cfg.save_hessians_dir),
                "layers": [0],
                "lm_head_hessian": {"captured": False, "reason": "tied_embeddings"},
                "total_elapsed_s": 0.1,
            }

        with (
            mock.patch.object(importlib.util, "find_spec", return_value=object()),
            mock.patch.object(utq_cal, "run_calibration", side_effect=_fake_run),
        ):
            for raw_dev, exp_dev in (
                ("mps", "mps"),
                ("metal", "mps"),
                ("mps:0", "mps"),
                ("cpu", "cpu"),
                ("auto", "auto"),
                ("cuda:2", "cuda:2"),
            ):
                rc, _out, err = _run_cli([
                    "calibrate", "./m", "--corpus", "c.jsonl",
                    "--hessians-only", "--save-hessians-dir", "./h",
                    "--device", raw_dev, "--json",
                ])
                self.assertEqual((rc, err), (0, ""), f"device={raw_dev!r} failed: {err}")
                self.assertEqual(captured[-1].device, exp_dev)
                self.assertEqual(captured[-1].device_id, 2 if raw_dev == "cuda:2" else 0)

        for bad_dev in ("mps", "metal", "cpu"):
            rc, _out, err = _run_cli([
                "calibrate", "./m", "--corpus", "c.jsonl",
                "--target", "4.0=./out", "--device", bad_dev,
            ])
            self.assertEqual(rc, 2)
            self.assertIn("--hessians-only", err)

        rc_conflict, _o, err_c = _run_cli([
            "calibrate", "./m", "--corpus", "c.jsonl",
            "--hessians-only", "--save-hessians-dir", "./h",
            "--device", "mps", "--gpus", "0,1",
        ])
        self.assertEqual(rc_conflict, 2)
        self.assertIn("cannot combine --device and --gpus", err_c)

        rc_bad, _o, err_b = _run_cli([
            "calibrate", "./m", "--corpus", "c.jsonl",
            "--hessians-only", "--save-hessians-dir", "./h",
            "--device", "rocm:0",
        ])
        self.assertEqual(rc_bad, 2)
        self.assertIn("invalid --device", err_b)

    def test_runner_fails_closed_when_requested_device_unavailable(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.backends = types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False)
        )
        fake_torch.device = lambda s: types.SimpleNamespace(type=str(s).split(":")[0])

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            cfg_mps = CalibrationConfig(
                model_dir=pathlib.Path("./m"),
                cal_path=pathlib.Path("c.jsonl"),
                hessians_only=True,
                save_hessians_dir=pathlib.Path("./h"),
                device="mps",
            )
            with self.assertRaisesRegex(RuntimeError, "MPS is not available"):
                run_calibration(cfg_mps)

            cfg_cuda = CalibrationConfig(
                model_dir=pathlib.Path("./m"),
                cal_path=pathlib.Path("c.jsonl"),
                hessians_only=True,
                save_hessians_dir=pathlib.Path("./h"),
                device="cuda:0",
            )
            with self.assertRaisesRegex(RuntimeError, "CUDA is not available"):
                run_calibration(cfg_cuda)

            with mock.patch("utq.calibrate.runner.ensure_libutq_enc") as mock_enc:
                for bad_inline in (
                    CalibrationConfig(
                        model_dir=pathlib.Path("./m"),
                        cal_path=pathlib.Path("c.jsonl"),
                        out_dirs={"4.0": pathlib.Path("./o")},
                        device="cuda:0",
                    ),
                    CalibrationConfig(
                        model_dir=pathlib.Path("./m"),
                        cal_path=pathlib.Path("c.jsonl"),
                        out_dirs={"4.0": pathlib.Path("./o")},
                        gpus=[0],
                    ),
                    CalibrationConfig(
                        model_dir=pathlib.Path("./m"),
                        cal_path=pathlib.Path("c.jsonl"),
                        out_dirs={"4.0": pathlib.Path("./o")},
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, "CUDA"):
                        run_calibration(bad_inline)
                mock_enc.assert_not_called()

    def test_calibration_config_positional_compatibility(self) -> None:
        cfg = CalibrationConfig(pathlib.Path("./m"), pathlib.Path("c.jsonl"), {}, None, None, 0, [0, 1])
        self.assertEqual(cfg.layers, [0, 1])
        self.assertIsNone(cfg.device)

    def test_load_hf_model_respects_mps_and_cpu_targets(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"
        calls: list[dict[str, Any]] = []

        class _DummyModel:
            _no_placement_params = ["per_layer_embed.weight"]

            def __init__(self) -> None:
                self.moved: list[Any] = []

            def named_modules(self) -> list[tuple[str, Any]]:
                return [("", self)]

            def to(self, dev: Any) -> _DummyModel:
                self.moved.append(dev)
                return self

            def eval(self) -> _DummyModel:
                return self

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda p, **kw: object())
        fake_tf.AutoConfig = types.SimpleNamespace(
            from_pretrained=lambda p, **kw: types.SimpleNamespace(model_type="llama")
        )
        fake_tf.AutoModelForCausalLM = types.SimpleNamespace(
            _no_placement_params=["per_layer_embed.weight"],
            from_pretrained=lambda p, **kw: calls.append(kw) or _DummyModel(),
        )

        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td)
            (mdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.per_layer_embed.weight": "s0.safetensors"}}),
                encoding="utf-8",
            )
            with (
                mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf}),
                mock.patch.object(importlib.util, "find_spec", return_value=object()),
            ):
                _load_hf_model(mdir, 0, device="mps")
                _load_hf_model(mdir, 0, device="cpu")
            self.assertEqual(calls[0]["device_map"], {"": "mps", "model.per_layer_embed": "cpu"})
            self.assertEqual(calls[1]["device_map"], {"": "cpu"})

            with (
                mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf}),
                mock.patch.object(importlib.util, "find_spec", return_value=None),
            ):
                _tok, m_mps = _load_hf_model(mdir, 0, device="mps")
                _tok2, m_cpu = _load_hf_model(mdir, 0, device="cpu")
            self.assertEqual(m_mps.moved, ["mps"])
            self.assertEqual(m_cpu.moved, [])


class TestCalibrateLiveMpsParity(unittest.TestCase):
    """Live Apple Silicon MPS eager vs streamed vs CPU Hessian + Fisher parity."""

    @unittest.skipUnless(
        os.environ.get("UTQ_RUN_METAL_GPU_TESTS", "").strip() == "1",
        "Set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon to run live MPS Hessian calibration parity",
    )
    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_live_mps_eager_stream_and_cpu_hessian_parity(self) -> None:
        import torch

        mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
        if not (mps_mod is not None and mps_mod.is_available()):
            self.skipTest("Apple Silicon MPS not available")

        from test_utq_calibrate_stream_real import (
            _assert_hessian_dirs_match,
            _build_real_torch_tiny_hybrid_model,
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "tiny-mps-lm"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            cal_p = root / "cal.jsonl"
            cal_p.write_text(
                "\n".join(json.dumps({"text": " ".join(f"w{i + d * 5}" for i in range(40))}) for d in range(2))
                + "\n",
                encoding="utf-8",
            )
            tok = types.SimpleNamespace(
                encode=lambda txt, add_special_tokens=False: [sum(ord(c) for c in w) % 64 for w in txt.split()]
            )

            base_cpu = _build_real_torch_tiny_hybrid_model(torch.float32)
            m_mps_eager = _build_real_torch_tiny_hybrid_model(torch.float32)
            m_mps_eager.load_state_dict(base_cpu.state_dict())
            m_mps_eager = m_mps_eager.to("mps")
            m_mps_stream = _build_real_torch_tiny_hybrid_model(torch.float32)
            m_mps_stream.load_state_dict(base_cpu.state_dict())

            h_cpu, h_mps_e, h_mps_s = root / "h_cpu", root / "h_mps_e", root / "h_mps_s"
            for dev_s, stream_f, mdl, out_d in (
                ("cpu", False, base_cpu, h_cpu),
                ("mps", False, m_mps_eager, h_mps_e),
                ("mps", True, m_mps_stream, h_mps_s),
            ):
                cfg = CalibrationConfig(
                    model_dir=mdir,
                    cal_path=cal_p,
                    out_dirs={},
                    cal_docs=2,
                    cal_len=16,
                    layers_per_wave=1,
                    save_hessians_dir=out_d,
                    hessians_only=True,
                    capture_lm_head_fisher=True,
                    stream_layers=stream_f,
                    device=dev_s,
                )
                with mock.patch("utq.calibrate.runner._load_hf_model", return_value=(tok, mdl)):
                    summ = run_calibration(cfg)
                self.assertEqual(summ["mode"], "hessians_only")
                self.assertTrue((out_d / "lm_head_fisher.pt").is_file())
                self.assertTrue((out_d / "MANIFEST.sha256").is_file())

            _assert_hessian_dirs_match(
                self, h_mps_e, h_mps_s, n_layers=2, hidden_size=16, tol=1e-4, tag="mps_eager_vs_stream"
            )
            _assert_hessian_dirs_match(
                self, h_cpu, h_mps_e, n_layers=2, hidden_size=16, tol=1e-4, tag="cpu_vs_mps_eager"
            )
            f_cpu = torch.load(h_cpu / "lm_head_fisher.pt", map_location="cpu", weights_only=True)["fisher"]
            f_mps = torch.load(h_mps_e / "lm_head_fisher.pt", map_location="cpu", weights_only=True)["fisher"]
            self.assertLessEqual(float((f_cpu - f_mps).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
