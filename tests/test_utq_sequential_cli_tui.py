# SPDX-License-Identifier: Apache-2.0
"""Tests for `utq.sequential` CLI wiring (`--mode`, `--deterministic`), TUI/callbacks, and shard_write split."""
from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._cli_util import CliUsageError  # noqa: E402
from utq._core.env import temporary_env  # noqa: E402
from utq.cli import build_parser  # noqa: E402
from utq.pipeline import QuantizeConfig, resolve_quantize_mode  # noqa: E402
from utq.pipeline.sequential_runner import (  # noqa: E402
    build_layer_provenance_hfp,
    encode_pipeline_target,
    lookup_cross_gram,
    summarize_refit_metrics,
)
from utq.plugins import UTQ_ENCODER_PLUGINS_ENV  # noqa: E402
from utq.sequential import (  # noqa: E402
    QepHyperparams,
    SequentialConfig,
    SequentialProgressReporter,
    create_sequential_tui,
    deterministic_execution,
    encode_weight_qep,
    format_scale_refit_summary,
    format_seq_hessian_fingerprint,
    run_dual_stream_layers,
    shard_io,
    shard_write,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeTTY(io.StringIO):
    def __init__(self, *, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class _MockEncoder:
    torch_device = "cpu"

    def pack_su_device(self, su_dev: Any) -> Any:
        import torch

        bits = (su_dev.to(torch.float32) < 0).to(torch.int64).reshape(-1, 32)
        shifts = torch.arange(32, dtype=torch.int64, device=su_dev.device)
        return (bits << shifts).sum(dim=-1).to(torch.int32)

    def quantize_device_ldlq(
        self, w_unit: Any, d_L: Any, shared_H: bool, d_lut_pos: Any, cid: int, rate_x2: int, **kw: Any
    ):
        import torch

        ec, pad_n, pad_k = w_unit.shape
        wq = torch.where(w_unit >= 0, torch.full_like(w_unit, 0.75), torch.full_like(w_unit, -0.75))
        words = torch.zeros((ec, pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=torch.int32, device=w_unit.device)
        return wq, words, ec * pad_n, 0


class TestSequentialCliTuiAndDeterminism(unittest.TestCase):
    def test_shard_io_and_shard_write_split_reexports(self) -> None:
        self.assertIs(shard_io.write_healed_shard_atomic, shard_write.write_healed_shard_atomic)
        self.assertIs(shard_io._apply_dense_updates, shard_write._apply_dense_updates)
        self.assertIs(shard_io._apply_moe_expert_updates, shard_write._apply_moe_expert_updates)

    def test_mode_resolution_and_quantize_config_validation(self) -> None:
        self.assertEqual(resolve_quantize_mode(None, "fast"), "standard")
        self.assertEqual(resolve_quantize_mode(None, "balanced"), "standard")
        self.assertEqual(resolve_quantize_mode(None, "quality"), "standard")
        self.assertEqual(resolve_quantize_mode("standard", "quality"), "standard")
        self.assertEqual(resolve_quantize_mode("sequential", "fast"), "sequential")
        with self.assertRaises(ValueError):
            resolve_quantize_mode("invalid", "balanced")

        cfg_def = QuantizeConfig(model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"))
        self.assertEqual(cfg_def.mode, "standard")
        self.assertFalse(cfg_def.deterministic)
        cfg_seq = QuantizeConfig(model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"), mode="sequential", deterministic=True)
        self.assertEqual(cfg_seq.mode, "sequential")
        self.assertTrue(cfg_seq.deterministic)
        with self.assertRaises(ValueError):
            QuantizeConfig(model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"), mode="bad")
        with self.assertRaises(ValueError):
            QuantizeConfig(model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"), deterministic=1)  # type: ignore[arg-type]

        # SequentialConfig deterministic validation and fingerprint separation
        self.assertFalse(SequentialConfig().deterministic)
        self.assertTrue(SequentialConfig(deterministic=True).deterministic)
        with self.assertRaises(ValueError):
            SequentialConfig(deterministic=1)  # type: ignore[arg-type]
        hp = QepHyperparams()
        fp0 = format_seq_hessian_fingerprint("h:base", hyperparams=hp, deterministic=False)
        fp1 = format_seq_hessian_fingerprint("h:base", hyperparams=hp, deterministic=True)
        self.assertNotEqual(fp0, fp1)

    def test_cli_quantize_and_calibrate_mode_deterministic_forwarding(self) -> None:
        parser = build_parser()

        # 1. quantize default / quality / explicit override / deterministic
        q_bal = parser.parse_args(["quantize", "./m", "-o", "./out", "-b", "3.0"])
        self.assertIsNone(q_bal.mode)
        self.assertFalse(q_bal.deterministic)

        q_qual = parser.parse_args(["quantize", "./m", "-o", "./out", "-b", "3.0", "--preset", "quality", "--deterministic"])
        self.assertIsNone(q_qual.mode)
        self.assertTrue(q_qual.deterministic)

        q_ovr = parser.parse_args(["quantize", "./m", "-o", "./out", "-b", "3.0", "--preset", "quality", "--mode", "standard"])
        self.assertEqual(q_ovr.mode, "standard")

        q_seq_json = parser.parse_args(["quantize", "./m", "-o", "./out", "-b", "3.0", "--mode", "sequential", "--json"])
        self.assertEqual(q_seq_json.mode, "sequential")

        captured_q: list[QuantizeConfig] = []
        with contextlib.redirect_stdout(io.StringIO()), mock.patch(
            "utq.cli.cmd_quant.importlib.util.find_spec", return_value=object()
        ), mock.patch(
            "utq.pipeline.quantize_model",
            side_effect=lambda cfg, **_kw: captured_q.append(cfg) or {"encoded_layers": 0, "out_dir": str(cfg.out_dir)},
        ):
            for ns in (q_bal, q_qual, q_ovr, q_seq_json):
                self.assertEqual(ns.func(ns), 0)

        self.assertEqual([c.mode for c in captured_q], ["standard", "standard", "standard", "sequential"])
        self.assertEqual([c.deterministic for c in captured_q], [False, True, False, False])
        self.assertEqual([c.no_tui for c in captured_q], [False, False, False, True])

        # 2. calibrate: quality defaults to standard; explicit --mode sequential dispatches sequential; --mode sequential + --hessians-only rejected
        c_bad = parser.parse_args([
            "calibrate", "./m", "--corpus", "./c.jsonl", "--hessians-only", "--save-hessians-dir", "./h", "--mode", "sequential",
        ])
        with self.assertRaisesRegex(CliUsageError, "cannot be combined with --hessians-only"):
            c_bad.func(c_bad)

        c_ho_qual = parser.parse_args([
            "calibrate", "./m", "--corpus", "./c.jsonl", "--hessians-only", "--save-hessians-dir", "./h", "--preset", "quality",
        ])
        cal_std_calls: list[Any] = []
        cal_seq_calls: list[tuple[Any, dict[str, Any]]] = []
        with contextlib.redirect_stdout(io.StringIO()), mock.patch(
            "utq.cli.cmd_quant.importlib.util.find_spec", return_value=object()
        ), mock.patch(
            "utq.calibrate.run_calibration",
            side_effect=lambda cfg: cal_std_calls.append(cfg)
            or (
                {"layers": [], "save_hessians_dir": str(cfg.save_hessians_dir)}
                if cfg.hessians_only
                else {"3.0": {"out_dir": "./out", "encoded_layers": 1}}
            ),
        ), mock.patch(
            "utq.pipeline.sequential_runner.run_sequential_calibration",
            side_effect=lambda cfg, **kw: cal_seq_calls.append((cfg, kw)) or {"3.0": {"out_dir": "./out", "encoded_layers": 1}},
        ):
            # --preset quality with --hessians-only stays standard
            self.assertEqual(c_ho_qual.func(c_ho_qual), 0)
            self.assertEqual(len(cal_std_calls), 1)
            self.assertEqual(len(cal_seq_calls), 0)

            # explicit --mode sequential with --target routes to sequential calibration with deterministic=True & json_mode=True
            c_seq = parser.parse_args([
                "calibrate", "./m", "--corpus", "./c.jsonl", "--target", "3.0=./out",
                "--preset", "quality", "--mode", "sequential", "--deterministic", "--json",
            ])
            self.assertEqual(c_seq.func(c_seq), 0)
            self.assertEqual(len(cal_seq_calls), 1)
            self.assertTrue(cal_seq_calls[0][1]["deterministic"])
            self.assertTrue(cal_seq_calls[0][1]["json_mode"])
            self.assertTrue(cal_seq_calls[0][0].no_tui)

            # --preset quality without --mode defaults to standard
            c_ovr = parser.parse_args([
                "calibrate", "./m", "--corpus", "./c.jsonl", "--target", "3.0=./out",
                "--preset", "quality",
            ])
            self.assertEqual(c_ovr.func(c_ovr), 0)
            self.assertEqual(len(cal_std_calls), 2)

    def test_encoder_plugin_path_unchanged_with_mode_and_deterministic(self) -> None:
        calls: list[tuple[QuantizeConfig, dict[str, str]]] = []

        class _Plugin:
            name = "custom_seq"
            description = "custom test plugin"

            def quantize(self, cfg: QuantizeConfig, opts: Any) -> dict[str, Any]:
                calls.append((cfg, dict(opts)))
                return {"ok": True, "mode": cfg.mode, "deterministic": cfg.deterministic, "out_dir": str(cfg.out_dir)}

        ep = SimpleNamespace(name="custom_seq", value="ext:p", load=lambda: _Plugin())
        eps = SimpleNamespace(select=lambda *, group: [ep] if group == "utq.encoders" else [])
        parser = build_parser()
        ns = parser.parse_args([
            "quantize", "./m", "-o", "./out", "-b", "3.0",
            "--encoder", "custom_seq", "--encoder-opt", "k=v",
            "--mode", "sequential", "--deterministic", "--json",
        ])
        buf = io.StringIO()
        with (
            temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}),
            mock.patch.object(importlib.metadata, "entry_points", return_value=eps),
            mock.patch("utq.cli.cmd_quant.importlib.util.find_spec", return_value=object()),
            contextlib.redirect_stdout(buf),
        ):
            self.assertEqual(ns.func(ns), 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0].mode, "sequential")
        self.assertTrue(calls[0][0].deterministic)
        self.assertEqual(calls[0][1], {"k": "v"})
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["mode"], "sequential")
        self.assertTrue(parsed["deterministic"])

    def test_tui_phase_timings_scale_refit_summary_and_no_tui_json_guards(self) -> None:
        summary = format_scale_refit_summary({
            "scale_beta_reject_rate": 0.05,
            "scale_beta_clip_rate": 0.02,
            "scale_beta_min": 0.85,
            "scale_beta_max": 1.18,
        })
        self.assertIn("95.0% acc", summary)
        self.assertIn("clip 2.0%", summary)
        self.assertIn("b=[0.85,1.18]", summary)
        self.assertEqual(
            summarize_refit_metrics([
                {"scale_beta_reject_rate": 0.0, "scale_beta_clip_rate": 0.0, "scale_beta_min": 0.9, "scale_beta_max": 1.1},
                {"scale_beta_reject_rate": 0.1, "scale_beta_clip_rate": 0.04, "scale_beta_min": 0.8, "scale_beta_max": 1.2},
            ]),
            format_scale_refit_summary({
                "scale_beta_reject_rate": 0.05, "scale_beta_clip_rate": 0.02,
                "scale_beta_min": 0.8, "scale_beta_max": 1.2,
            }),
        )

        # --json and --no-tui both force non-live plain fallback even on a TTY stream
        with tempfile.TemporaryDirectory() as td:
            jsonl_p = pathlib.Path(td) / "seq_progress.jsonl"
            tty = _FakeTTY(tty=True)
            tui_json = create_sequential_tui(
                title="DemoModel", layer_ids=[0, 1], backend="GPU0", json_mode=True, stream=tty, progress_jsonl=jsonl_p,
            )
            self.assertFalse(tui_json.live)
            tui_no = create_sequential_tui(
                title="DemoModel", layer_ids=[0, 1], backend="GPU0", no_tui=True, stream=_FakeTTY(tty=True),
            )
            self.assertFalse(tui_no.live)

            events: list[dict[str, Any]] = []
            rep = SequentialProgressReporter(tui=tui_json, progress_cb=events.append, stage_key="sequential", worker="GPU0")
            with tui_json:
                tui_json.start_stage("capture")
                rep.capture_done(elapsed_s=0.4, num_docs=4)
                tui_json.start_stage("sequential")
                rep.layer_start(0)
                rep.layer_done(
                    0, elapsed_s=1.5,
                    result={
                        "snr_db": 23.4, "h_err_pct": 0.32, "fb_pct": 0.0,
                        "scale_beta_reject_rate": 0.04, "scale_beta_clip_rate": 0.01,
                        "scale_beta_min": 0.88, "scale_beta_max": 1.12,
                        "timings": {"capture": 0.2, "accum": 0.3, "viterbi": 0.7, "write": 0.3},
                    },
                )
                frame = tui_json.render_frame(color=False, width=96)
            self.assertIn("capture 0.2s / accum 0.3s / viterbi 0.7s / write 0.3s", frame)
            self.assertIn("refit 96.0% acc", frame)
            self.assertIn("Layers (2)", frame)
            self.assertEqual([e["event"] for e in events], ["capture_done", "layer_start", "layer_done"])
            recs = [json.loads(line) for line in jsonl_p.read_text(encoding="utf-8").splitlines() if line.strip()]
            done_rec = next(r for r in recs if r["event"] == "layer_done")
            self.assertEqual(set(done_rec["timings"].keys()), {"capture", "accum", "viterbi", "write"})

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_deterministic_execution_and_dual_stream_progress_callback(self) -> None:
        import torch
        import torch.nn as nn
        from utq.encode.math_ops import make_rademacher_su

        prev_det = torch.are_deterministic_algorithms_enabled()
        with deterministic_execution(False, seed=99):
            self.assertEqual(torch.are_deterministic_algorithms_enabled(), prev_det)

        draws: list[torch.Tensor] = []
        for _ in range(2):
            with deterministic_execution(True, seed=12345):
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                draws.append(torch.randn(8, 8))
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), prev_det)
        self.assertTrue(torch.equal(draws[0], draws[1]))

        # encode_weight_qep + encode_pipeline_target in sequential deterministic mode
        torch.manual_seed(5)
        enc = _MockEncoder()
        w = torch.randn(32, 128, dtype=torch.float32)
        x = torch.randn(24, 128, dtype=torch.float64)
        h = (x.T @ x) / 24.0
        c = (torch.randn(24, 128, dtype=torch.float64).T @ x) / 24.0
        su = make_rademacher_su(128, 17, torch.device("cpu"))
        q1, m1 = encode_weight_qep(enc, w, h, c, su, rate_x2=4, cb_id=0, deterministic=True, seed=42)
        q2, m2 = encode_weight_qep(enc, w, h, c, su, rate_x2=4, cb_id=0, deterministic=True, seed=42)
        self.assertTrue(torch.equal(q1.trellis_i32, q2.trellis_i32))
        self.assertTrue(torch.equal(q1.s_row_eff_f32, q2.s_row_eff_f32))
        self.assertEqual(m1, m2)

        cfg_seq = QuantizeConfig(
            model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"), mode="sequential", deterministic=True
        )
        tgt = SimpleNamespace(prefix="model.layers.0.self_attn.q_proj", weight=w, hessian_key="qkv")
        h_dict = {"qkv": h, "qkv_cross": c}
        self.assertIs(lookup_cross_gram(h_dict, "qkv"), c)
        qp, mp = encode_pipeline_target(
            enc=enc, tgt=tgt, H=h, h_dict=h_dict, su_f32=su, t_rx2=4, t_cid=0, shared_H=True, cfg=cfg_seq
        )
        self.assertIsNotNone(mp)
        self.assertTrue(torch.equal(qp.trellis_i32, q1.trellis_i32))
        self.assertIn(":seq=", build_layer_provenance_hfp("raw:fp", cfg_seq, is_moe=False))
        cfg_seq_d1 = QuantizeConfig(
            model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"), mode="sequential", damp=1e-3, shrink_alpha=200.0, deterministic=True
        )
        cfg_seq_d2 = QuantizeConfig(
            model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"), mode="sequential", damp=5e-2, shrink_alpha=200.0, deterministic=True
        )
        cfg_seq_s2 = QuantizeConfig(
            model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"), mode="sequential", damp=1e-3, shrink_alpha=50.0, deterministic=True
        )
        self.assertEqual(
            build_layer_provenance_hfp("raw:fp", cfg_seq_d1, is_moe=False),
            build_layer_provenance_hfp("raw:fp", cfg_seq_d2, is_moe=False),
        )
        self.assertNotEqual(
            build_layer_provenance_hfp("raw:fp", cfg_seq_d1, is_moe=False),
            build_layer_provenance_hfp("raw:fp", cfg_seq_s2, is_moe=False),
        )
        with self.assertRaisesRegex(ValueError, "Sequential mode requires Hessians"):
            encode_pipeline_target(
                enc=enc, tgt=tgt, H=None, h_dict={}, su_f32=su, t_rx2=4, t_cid=0, shared_H=True, cfg=cfg_seq
            )
        with self.assertRaisesRegex(ValueError, "cross-Gram"):
            encode_pipeline_target(
                enc=enc, tgt=tgt, H=h, h_dict={"qkv": h}, su_f32=su, t_rx2=4, t_cid=0, shared_H=True, cfg=cfg_seq
            )

        # Dual-stream runner invokes TUI and progress_cb with deterministic=True
        class _MiniLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(8, 8, bias=False)

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                return hidden_states + 0.1 * self.lin(hidden_states)

        class _MiniModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.layers = nn.ModuleList([_MiniLayer(), _MiniLayer()])

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                del use_cache
                h = self.emb(input_ids)
                for lyr in self.layers:
                    h = lyr(h)
                return h

        mm = _MiniModel()
        ev_log: list[dict[str, Any]] = []
        tui = create_sequential_tui(title="Mini", layer_ids=[0, 1], no_tui=True, stream=_FakeTTY(tty=False))
        with tui:
            tui.start_stage("capture")
            tui.start_stage("sequential")
            run_dual_stream_layers(
                model=mm, layers_mod=mm.layers, layer_pfx="layers",
                cal_docs=[torch.tensor([[1, 2, 3]])], device=torch.device("cpu"),
                on_layer=lambda ctx: {"timings": {"accum": 0.01, "viterbi": 0.02, "write": 0.01}, "scale_beta_reject_rate": 0.0},
                config=SequentialConfig(apply_int8_aux_in_student=False, deterministic=True, seed=7),
                tui=tui, progress_cb=ev_log.append, stage_key="sequential", worker_label="CPU",
            )
            frame_done = tui.render_frame(color=False, width=96)
        self.assertIn("100.0%  DONE", frame_done)
        self.assertEqual([e["event"] for e in ev_log], ["capture_done", "layer_start", "layer_done", "layer_start", "layer_done"])

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch required")
    def test_run_sequential_calibration_tiny_moe_end_to_end(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from utq.calibrate.data import CalibrationConfig
        from utq.pipeline.sequential_runner import run_sequential_calibration

        class _Tok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del text, add_special_tokens
                return [1, 2, 3, 4, 5, 6, 7, 8]

        class _TinyExpert(nn.Module):
            def __init__(self, h: int, inter: int) -> None:
                super().__init__()
                self.gate_proj = nn.Linear(h, inter, bias=False)
                self.up_proj = nn.Linear(h, inter, bias=False)
                self.down_proj = nn.Linear(inter, h, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class _TinyMoe(nn.Module):
            def __init__(self, h: int, inter: int, n_e: int = 2) -> None:
                super().__init__()
                self.top_k = 1
                self.gate = nn.Linear(h, n_e, bias=False)
                self.experts = nn.ModuleList([_TinyExpert(h, inter) for _ in range(n_e)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                scores = torch.softmax(self.gate(x), dim=-1)
                top_w, top_i = torch.topk(scores, k=1, dim=-1)
                out = torch.zeros_like(x)
                for e_idx, exp in enumerate(self.experts):
                    m = (top_i.squeeze(-1) == e_idx)
                    if bool(m.any().item()):
                        out[m] = exp(x[m]) * top_w[m]
                return out

        class _TinyLayer(nn.Module):
            def __init__(self, h: int = 128, inter: int = 128) -> None:
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.q_proj = nn.Linear(h, h, bias=False)
                self.self_attn.o_proj = nn.Linear(h, h, bias=False)
                self.mlp = _TinyMoe(h, inter, n_e=2)

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                h = hidden_states + 0.1 * self.self_attn.o_proj(self.self_attn.q_proj(hidden_states))
                return h + 0.1 * self.mlp(h)

        class _TinyCausal(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(model_type="qwen3_moe", num_hidden_layers=1, hidden_size=128, num_experts_per_tok=1)
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(16, 128)
                self.model.layers = nn.ModuleList([_TinyLayer(128, 128)])

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                del use_cache
                h = self.model.embed_tokens(input_ids)
                for lyr in self.model.layers:
                    h = lyr(h)
                return h

        class _CtxMockEnc(_MockEncoder):
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir, odir = root / "model", root / "out"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe", "num_hidden_layers": 1}), encoding="utf-8")
            (mdir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

            write_aligned_safetensors_streaming(
                mdir / "model.safetensors",
                [TensorWriteSpec("model.embed_tokens.weight", "BF16", [16, 128], b"\x00" * (16 * 128 * 2))],
            )
            cal_p = root / "cal.jsonl"
            cal_p.write_text(json.dumps({"text": "Synthetic calibration sequence for sequential QEP."}) + "\n", encoding="utf-8")
            cfg = CalibrationConfig(
                model_dir=mdir, cal_path=cal_p, out_dirs={"2.0": odir},
                device="cpu", hessians_only=False, cal_docs=1, cal_len=4,
                scope="all", finalize=True, require_license=True, no_tui=True,
            )
            tiny_model = _TinyCausal().eval()
            with (
                mock.patch("utq.calibrate.data._validate_calibrate_config", return_value=("cuda", 0)),
                mock.patch("utq.calibrate.data._load_hf_model", return_value=(_Tok(), tiny_model)),
                mock.patch("utq.pipeline.sequential_runner._open_seq_encoder", return_value=(_CtxMockEnc(), "mock", "CPU")),
                mock.patch("utq.pipeline.sequential_runner.get_encoder_source_tag", return_value="mock"),
            ):
                res = run_sequential_calibration(cfg, deterministic=True, seed=7, json_mode=True)
            self.assertIn("2.0", res)
            self.assertTrue((odir / "model-utq-L000.safetensors").is_file())
            self.assertTrue((odir / "trajectory_manifest.json").is_file())
            self.assertTrue((odir / "utq_config.json").is_file())

            # Explicit dense_rate override must apply to dense projections while MoE experts keep base rate.
            odir_ov = root / "out_ov"
            cfg_ov = CalibrationConfig(
                model_dir=mdir, cal_path=cal_p, out_dirs={"2.0": odir_ov},
                device="cpu", hessians_only=False, cal_docs=1, cal_len=4,
                scope="all", dense_rate="4.0", finalize=True, require_license=True, no_tui=True,
            )
            with (
                mock.patch("utq.calibrate.data._validate_calibrate_config", return_value=("cuda", 0)),
                mock.patch("utq.calibrate.data._load_hf_model", return_value=(_Tok(), _TinyCausal().eval())),
                mock.patch("utq.pipeline.sequential_runner._open_seq_encoder", return_value=(_CtxMockEnc(), "mock", "CPU")),
                mock.patch("utq.pipeline.sequential_runner.get_encoder_source_tag", return_value="mock"),
            ):
                run_sequential_calibration(cfg_ov, deterministic=True, seed=7, json_mode=True)
            from utq._core.paths import read_safetensors_header

            hdr_ov, _, _ = read_safetensors_header(odir_ov / "model-utq-L000.safetensors")
            rmap = json.loads(hdr_ov["__metadata__"]["bpw_x2_map_json"])
            self.assertEqual(rmap["model.layers.0.self_attn.q_proj"], 8)
            self.assertEqual(rmap["model.layers.0.self_attn.o_proj"], 8)
            for role in ("gate_proj", "up_proj", "down_proj"):
                self.assertEqual(rmap[f"model.layers.0.mlp.experts.{role}"], 4)

            # Explicit cb_id=1 + non-canonical MoE projection names (w1/w3/w2) must honor cb_id & proj_names.
            class _MixtralStyleLayer(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.self_attn = nn.Module()
                    self.self_attn.q_proj = nn.Linear(128, 128, bias=False)
                    self.self_attn.o_proj = nn.Linear(128, 128, bias=False)
                    self.block_sparse_moe = nn.Module()
                    self.block_sparse_moe.top_k = 2
                    self.block_sparse_moe.gate = nn.Linear(128, 2, bias=False)
                    self.block_sparse_moe.experts = nn.ModuleList([nn.Module() for _ in range(2)])
                    for ex in self.block_sparse_moe.experts:
                        ex.w1 = nn.Linear(128, 128, bias=False)
                        ex.w3 = nn.Linear(128, 128, bias=False)
                        ex.w2 = nn.Linear(128, 128, bias=False)

                def forward(self, h: torch.Tensor, **_: Any) -> tuple[torch.Tensor]:
                    x = self.self_attn.o_proj(self.self_attn.q_proj(h))
                    w = torch.softmax(self.block_sparse_moe.gate(x), dim=-1)
                    y = sum(w[..., i : i + 1] * ex.w2(ex.w1(x) + ex.w3(x)) for i, ex in enumerate(self.block_sparse_moe.experts))
                    return (h + 0.01 * y,)

            class _MixtralCausal(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = nn.Module()
                    self.model.embed_tokens = nn.Embedding(16, 128)
                    self.model.layers = nn.ModuleList([_MixtralStyleLayer()])
                    self.lm_head = nn.Linear(128, 16, bias=False)

                def forward(self, input_ids: torch.Tensor, **_: Any) -> Any:
                    h = self.model.embed_tokens(input_ids)
                    for lay in self.model.layers:
                        h = lay(h)[0]
                    return type("Out", (), {"logits": self.lm_head(h)})()

            odir_cb = root / "out_cb1"
            cfg_cb = CalibrationConfig(
                model_dir=mdir, cal_path=cal_p, out_dirs={"4.0": odir_cb},
                device="cpu", hessians_only=False, cal_docs=1, cal_len=4,
                cb_id=1, scope="experts", finalize=False, require_license=False, no_tui=True,
            )
            with (
                mock.patch("utq.calibrate.data._validate_calibrate_config", return_value=("cuda", 0)),
                mock.patch("utq.calibrate.data._load_hf_model", return_value=(_Tok(), _MixtralCausal().eval())),
                mock.patch("utq.pipeline.sequential_runner._open_seq_encoder", return_value=(_CtxMockEnc(), "mock", "CPU")),
                mock.patch("utq.pipeline.sequential_runner.get_encoder_source_tag", return_value="mock"),
            ):
                run_sequential_calibration(cfg_cb, deterministic=True, seed=7, json_mode=True)
            hdr_cb, _, _ = read_safetensors_header(odir_cb / "model-utq-L000.safetensors")
            self.assertEqual(hdr_cb["__metadata__"]["codebook_id"], "1")
            self.assertEqual(
                set(json.loads(hdr_cb["__metadata__"]["bpw_x2_map_json"]).keys()),
                {f"model.layers.0.block_sparse_moe.experts.{r}" for r in ("w1", "w3", "w2")},
            )

            # Unsupported sequential overrides & projection-plan + dense conflict fail closed.
            from utq.calibrate.hybrid import TargetRateSpec, validate_sequential_target_overrides

            with self.assertRaisesRegex(ValueError, "projection-granularity"):
                validate_sequential_target_overrides(
                    cfg_cb,
                    "all",
                    {"plan:p.json:dense=4.0": TargetRateSpec(base_spec="plan:p.json", dense_rx2=8, dense_cid=2)},
                    True,
                    preloaded_plans={"plan:p.json:dense=4.0": {"granularity": "projection"}},
                )

            class _DenseOnlyLayer(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.self_attn = nn.Module()
                    self.self_attn.q_proj = nn.Linear(128, 128, bias=False)

                def forward(self, h: torch.Tensor, **_: Any) -> tuple[torch.Tensor]:
                    return (h + 0.01 * self.self_attn.q_proj(h),)

            class _DenseCausal(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = nn.Module()
                    self.model.embed_tokens = nn.Embedding(16, 128)
                    self.model.layers = nn.ModuleList([_DenseOnlyLayer()])
                    self.lm_head = nn.Linear(128, 16, bias=False)

                def forward(self, input_ids: torch.Tensor, **_: Any) -> Any:
                    h = self.model.embed_tokens(input_ids)
                    for lay in self.model.layers:
                        h = lay(h)[0]
                    return type("Out", (), {"logits": self.lm_head(h)})()

            for bad_cfg, bad_model in (
                (
                    CalibrationConfig(
                        model_dir=mdir, cal_path=cal_p, out_dirs={"2.0": root / "out_bad1"},
                        device="cpu", hessians_only=False, cal_docs=1, cal_len=4,
                        scope="all", dense_hessian_dir=root / "dh", finalize=False, require_license=False, no_tui=True,
                    ),
                    _TinyCausal().eval(),
                ),
                (
                    CalibrationConfig(
                        model_dir=mdir, cal_path=cal_p, out_dirs={"2.0": root / "out_bad2"},
                        device="cpu", hessians_only=False, cal_docs=1, cal_len=4,
                        scope="experts", dense_rate="4.0", finalize=False, require_license=False, no_tui=True,
                    ),
                    _TinyCausal().eval(),
                ),
                (
                    CalibrationConfig(
                        model_dir=mdir, cal_path=cal_p, out_dirs={"2.0": root / "out_bad3"},
                        device="cpu", hessians_only=False, cal_docs=1, cal_len=4,
                        scope="experts", layers=[0], finalize=False, require_license=False, no_tui=True,
                    ),
                    _DenseCausal().eval(),
                ),
            ):
                with (
                    mock.patch("utq.calibrate.data._validate_calibrate_config", return_value=("cuda", 0)),
                    mock.patch("utq.calibrate.data._load_hf_model", return_value=(_Tok(), bad_model)),
                    mock.patch("utq.pipeline.sequential_runner._open_seq_encoder", return_value=(_CtxMockEnc(), "mock", "CPU")),
                    mock.patch("utq.pipeline.sequential_runner.get_encoder_source_tag", return_value="mock"),
                    self.assertRaises(ValueError),
                ):
                    run_sequential_calibration(bad_cfg, deterministic=True, seed=7, json_mode=True)


if __name__ == "__main__":
    unittest.main()
