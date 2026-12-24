#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive stdlib + torch-guarded unit tests for `utq 0.2.0` CLI/TUI overhaul."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core import enc_common, term  # noqa: E402
from utq._core.encode_tui import PROGRESS_JSONL_SCHEMA, EncodeProgressTUI, StageSpec  # noqa: E402
from utq._core.env import temporary_env  # noqa: E402
from utq.calibrate.data import CalibrationConfig  # noqa: E402
from utq.calibrate.hybrid import quantize_calibrated_lm_heads, resolve_target_extra_rates  # noqa: E402
from utq.cli import build_parser, main as cli_main  # noqa: E402
from utq.cli.cmd_completion import generate_completion_script  # noqa: E402
from utq.cli.cmd_tune import _cmd_tune_gate, _config_from_run_args  # noqa: E402
from utq.cli.plan_render import _RATE_STYLE, render_plan  # noqa: E402
from utq.pv_tuning.config import PV_PRESET_DEFAULTS, resolve_pv_preset  # noqa: E402


class _FakeStream(io.StringIO):
    def __init__(self, *, tty: bool = True, encoding: str = "utf-8") -> None:
        super().__init__()
        self._tty = tty
        self._enc = encoding

    def isatty(self) -> bool:
        return self._tty

    @property
    def encoding(self) -> str:
        return self._enc


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli_main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _write_1p0_shard(path: pathlib.Path) -> None:
    """Write a minimal valid 1.0 bpw (bpw_x2=2, 8 uint32 words) utq.v1 safetensors shard."""
    # Shape [1, 1, 8] -> 8 uint32 words = 32 bytes; scales [1, 32] F32 = 128 bytes; signs [1, 1] U32 = 4 bytes
    hdr: dict[str, Any] = {
        "__metadata__": {
            "format": "utq.v1",
            "min_reader_version": "1",
            "bpw_x2": "2",
            "codebook_id": "0",
            "required_features": '["lsb_ring","packed_1bit_u32_signs","rate_1p0"]',
        },
        "model.layers.0.mlp.down_proj.trellis": {"dtype": "U32", "shape": [1, 1, 8], "data_offsets": [0, 32]},
        "model.layers.0.mlp.down_proj.scales": {"dtype": "F32", "shape": [32], "data_offsets": [32, 160]},
        "model.layers.0.mlp.down_proj.signs": {"dtype": "U32", "shape": [1], "data_offsets": [160, 164]},
    }
    hb = json.dumps(hdr).encode("utf-8")
    pad = (16384 - ((8 + len(hb)) % 16384)) % 16384
    hb_padded = hb + (b" " * pad)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb_padded)))
        fh.write(hb_padded)
        fh.write(b"\x00" * 164)


class TestTerminalAndProvenance(unittest.TestCase):
    def test_ui_modules_carved_out_of_encoder_provenance(self) -> None:
        pkg_dir = UTQ_ROOT / "python" / "utq"
        for backend in ("cuda", "metal"):
            rels = {p.relative_to(pkg_dir).as_posix() for p in enc_common.collect_encoder_provenance_files(pkg_dir, backend=backend)}
            self.assertNotIn("_core/encode_tui.py", rels)
            self.assertNotIn("_core/term.py", rels)
            self.assertIn("_core/paths.py", rels)
            self.assertIn("_core/enc_common.py", rels)

    def test_color_and_live_tui_precedence(self) -> None:
        base_env = {"NO_COLOR": "", "TERM": "xterm-256color", "FORCE_COLOR": "", "CLICOLOR_FORCE": "", "CI": "", "GITHUB_ACTIONS": "", "UTQ_NO_TUI": "", "UTQ_QUIET": ""}
        tty = _FakeStream(tty=True)
        pipe = _FakeStream(tty=False)

        with temporary_env(base_env), term.cli_display_prefs(color_mode="auto", quiet=False):
            self.assertTrue(term.use_color(tty))
            self.assertFalse(term.use_color(pipe))
            self.assertTrue(term.supports_live_tui(tty))
            self.assertFalse(term.supports_live_tui(pipe))

        # --color=always colors static output on non-TTY, NEVER forces live cursor redraws on non-TTY
        with temporary_env(base_env), term.cli_display_prefs(color_mode="always", quiet=False):
            self.assertTrue(term.use_color(pipe))
            self.assertFalse(term.supports_live_tui(pipe))
            self.assertTrue(term.supports_live_tui(tty))

        # NO_COLOR disables both color and live mode (even under --color=always for live!)
        with temporary_env({**base_env, "NO_COLOR": "1"}):
            with term.cli_display_prefs(color_mode="auto", quiet=False):
                self.assertFalse(term.use_color(tty))
                self.assertFalse(term.supports_live_tui(tty))
            with term.cli_display_prefs(color_mode="always", quiet=False):
                self.assertTrue(term.use_color(tty))
                self.assertFalse(term.supports_live_tui(tty))

        # --color=never disables both color and live mode even with FORCE_COLOR=1
        with temporary_env({**base_env, "FORCE_COLOR": "1"}), term.cli_display_prefs(color_mode="never", quiet=False):
            self.assertFalse(term.use_color(tty))
            self.assertFalse(term.supports_live_tui(tty))

        # CI=true disables live TUI on TTY
        with temporary_env({**base_env, "CI": "true"}), term.cli_display_prefs(color_mode="auto", quiet=False):
            self.assertFalse(term.supports_live_tui(tty))

        # quiet disables live TUI
        with temporary_env(base_env), term.cli_display_prefs(color_mode="auto", quiet=True):
            self.assertTrue(term.is_quiet())
            self.assertFalse(term.supports_live_tui(tty))

    def test_unicode_ascii_fallback_and_cursor_restore_registry(self) -> None:
        ascii_st = _FakeStream(tty=False, encoding="ascii")
        self.assertFalse(term.supports_unicode(ascii_st))
        tui = EncodeProgressTUI(
            title="AsciiModel",
            subtitle="test",
            backend="CPU",
            stages=[StageSpec("encode", "Encode", total=4)],
            layer_ids=[0, 1, 2, 3],
            stream=ascii_st,
            no_tui=True,
        )
        tui.start_stage("encode")
        tui.mark_layers([0], "done", stage_key="encode")
        tui.mark_layers([1], "resumed", stage_key="encode")
        tui.layer_start(2, worker="W0", stage_key="encode")
        tui.mark_layers([3], "failed", stage_key="encode")
        frame = tui.render_frame(color=False, width=96)
        frame.encode("ascii")  # Must be 100% pure ASCII!
        self.assertIn("#", frame)
        self.assertIn("=", frame)
        self.assertIn("*", frame)
        self.assertIn("x", frame)

        # Cursor restore registry restores hidden cursors cleanly
        cur_buf = _FakeStream(tty=True)
        term.register_hidden_cursor(cur_buf)
        term.restore_all_cursors()
        self.assertEqual(cur_buf.getvalue(), "\x1b[?25h")

    def test_progress_jsonl_run_start_throttled_stage_progress_and_all_phases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / "prog.jsonl"
            buf = _FakeStream(tty=False)
            with EncodeProgressTUI(
                title="PhaseModel",
                backend="CUDA",
                stages=[StageSpec("pv", "Stage-1 PV", total=4, unit="layers")],
                layer_ids=[0, 1],
                stream=buf,
                no_tui=True,
                progress_jsonl=jpath,
                min_interval_s=10.0,
            ) as tui:
                tui.start_stage("pv", total=4, detail="init")
                tui.update_stage("pv", done=1, detail="step1")
                tui.update_stage("pv", done=2, detail="step2")  # throttled (within 10s)
                tui.update_stage("pv", done=4, detail="done_all")  # terminal count -> emitted!
                tui.layer_done(0, elapsed_s=1.0, timings={"pv_s1": 0.4, "pv_s2": 0.3, "mix": 0.2, "corpus": 0.1})
                frame = tui.render_frame(color=False, width=96)
                self.assertIn("pv_s1 0.4s / pv_s2 0.3s / mix 0.2s / corpus 0.1s", frame)
                tui.finish_stage("pv", ok=True)

            recs = [json.loads(ln) for ln in jpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(recs[0]["event"], "run_start")
            self.assertEqual(recs[0]["schema_version"], PROGRESS_JSONL_SCHEMA)
            self.assertEqual(recs[0]["n_layers"], 2)
            prog_evs = [r for r in recs if r["event"] == "stage_progress"]
            self.assertEqual([r["done"] for r in prog_evs], [1, 4])


class TestCliPolishAndCompletion(unittest.TestCase):
    def test_global_flags_on_root_group_and_leaf_and_omlx_passthrough(self) -> None:
        p = build_parser()
        # Root before subcommand
        ns1 = p.parse_args(["-q", "--color", "never", "codebooks"])
        self.assertTrue(ns1.quiet)
        self.assertEqual(ns1.color, "never")
        # Leaf after subcommand
        ns2 = p.parse_args(["codebooks", "--quiet", "--color", "always"])
        self.assertTrue(ns2.quiet)
        self.assertEqual(ns2.color, "always")
        # Group parser flags (`tune`, `index`, `mlx`)
        ns3 = p.parse_args(["index", "-q", "--color", "never", "verify", "idx.json"])
        self.assertTrue(ns3.quiet)
        self.assertEqual(ns3.color, "never")
        ns4 = p.parse_args(["tune", "--color", "never", "gate", "--corpus-manifest", "m.json", "--baseline-xood", "a.json", "--candidate-xood", "b.json"])
        self.assertEqual(ns4.color, "never")
        ns5 = p.parse_args(["mlx", "-q", "serve", "./model"])
        self.assertTrue(ns5.quiet)
        # omlx serve passthrough remains intact
        ns6 = p.parse_args(["omlx", "serve", "--model-dir", "./m", "--color", "never"])
        self.assertEqual(ns6.cmd, "omlx")
        self.assertEqual(ns6.action, "serve")
        self.assertIn("--color", ns6.arguments)

    def test_completion_subcommand_all_shells_and_bash_syntax(self) -> None:
        for sh in ("bash", "zsh", "fish"):
            rc, out, err = _run_cli(["completion", sh])
            self.assertEqual(rc, 0, err)
            self.assertEqual(err, "")
            self.assertNotIn("`", out, f"completion {sh} must not contain backticks")
            self.assertIn("quantize", out)
            self.assertIn("completion", out)
            self.assertIn("build-corpus", out)

        # Reject --json and -o on completion
        for bad in (["completion", "bash", "--json"], ["completion", "bash", "-o", "out.sh"]):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    build_parser().parse_args(bad)
                self.assertEqual(cm.exception.code, 2)

        # Verify generated bash script passes `bash -n`
        if shutil.which("bash"):
            script = generate_completion_script("bash")
            proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
            self.assertEqual(proc.returncode, 0, f"bash -n failed: {proc.stderr}")

    def test_pv_preset_resolution_and_explicit_overrides(self) -> None:
        self.assertEqual(PV_PRESET_DEFAULTS, {"fast": (1, 8), "balanced": (2, 16), "thorough": (3, 32)})
        self.assertEqual(resolve_pv_preset("fast"), (1, 8))
        self.assertEqual(resolve_pv_preset("balanced"), (2, 16))
        self.assertEqual(resolve_pv_preset("thorough"), (3, 32))
        self.assertEqual(resolve_pv_preset("thorough", s1_pv_cycles=5), (5, 32))
        self.assertEqual(resolve_pv_preset("fast", s2_steps=20), (1, 20))

        p = build_parser()
        base = ["tune", "run", "./ckpt", "--base-model", "./base", "-o", "./out", "--corpus", "./c.jsonl"]
        cfg_def = _config_from_run_args(p.parse_args(base))
        self.assertEqual((cfg_def.stage1.pv_cycles, cfg_def.stage2.steps), (2, 16))
        cfg_fast = _config_from_run_args(p.parse_args([*base, "--pv-preset", "fast"]))
        self.assertEqual((cfg_fast.stage1.pv_cycles, cfg_fast.stage2.steps), (1, 8))
        cfg_tho = _config_from_run_args(p.parse_args([*base, "--pv-preset", "thorough"]))
        self.assertEqual((cfg_tho.stage1.pv_cycles, cfg_tho.stage2.steps), (3, 32))
        cfg_ov = _config_from_run_args(p.parse_args([*base, "--pv-preset", "thorough", "--s2-steps", "12"]))
        self.assertEqual((cfg_ov.stage1.pv_cycles, cfg_ov.stage2.steps), (3, 12))

    def test_tune_gate_output_flag_and_exit_1_on_reject(self) -> None:
        p = build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            man = root / "corpus.manifest.json"
            man.write_text(json.dumps({"zero_overlap": True, "corpus_sha256": "a" * 64}), encoding="utf-8")
            bx, cx = root / "bx.json", root / "cx.json"
            bf, cf = root / "bf.json", root / "cf.json"
            bw, cw = root / "bw.json", root / "cw.json"
            # Candidate REGRESSES on xood -> REJECT
            bx.write_text(json.dumps({"summary": {"mean_kl": 0.10}}), encoding="utf-8")
            cx.write_text(json.dumps({"summary": {"mean_kl": 0.15}}), encoding="utf-8")
            bf.write_text(json.dumps({"summary": {"mean_kl": 0.10}}), encoding="utf-8")
            cf.write_text(json.dumps({"summary": {"mean_kl": 0.08}}), encoding="utf-8")
            bw.write_text(json.dumps({"student_ppl": 9.0}), encoding="utf-8")
            cw.write_text(json.dumps({"student_ppl": 8.9}), encoding="utf-8")
            out_file = root / "gate.json"
            prog_file = root / "gate_prog.jsonl"

            ns = p.parse_args([
                "tune", "gate",
                "--corpus-manifest", str(man),
                "--baseline-xood", str(bx), "--candidate-xood", str(cx),
                "--baseline-fast-core", str(bf), "--candidate-fast-core", str(cf),
                "--baseline-wt2", str(bw), "--candidate-wt2", str(cw),
                "--allow-unbound", "-o", str(out_file), "--progress-jsonl", str(prog_file), "--json",
            ])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = _cmd_tune_gate(ns)
            self.assertEqual(rc, 1)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["decision"], "REJECT")
            self.assertTrue(out_file.is_file())
            self.assertTrue(prog_file.is_file())
            ev_types = [json.loads(ln)["event"] for ln in prog_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertIn("run_start", ev_types)

    def test_calibrate_embed_bpw_validation_and_aux_wiring(self) -> None:
        # Reject --embed-bpw with --hessians-only
        rc, _, err = _run_cli([
            "calibrate", "./m", "--corpus", "./c.jsonl",
            "--hessians-only", "--save-hessians-dir", "./h", "--embed-bpw", "4.0",
        ])
        self.assertEqual(rc, 2)
        self.assertIn("--embed-bpw", err)
        self.assertIn("--hessians-only", err)

        # TargetRateSpec resolves embed_rx2 cleanly while keeping parse_calibrate_target_spec 3-tuple
        tr = resolve_target_extra_rates("2.5", default_embed_rate="4.0")
        self.assertEqual(tr.embed_rx2, 8)
        self.assertIsNone(tr.lm_head_rx2)

        # Embed-only target invokes quantize_embed_and_lm_head with keep_embed=True
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            odir = root / "out"
            odir.mkdir()
            cfg = CalibrationConfig(model_dir=root / "m", out_dirs={"2.5": odir}, embed_rate="4.0")
            calls: list[dict[str, Any]] = []
            prune_calls: list[tuple[bool, bool]] = []
            with mock.patch("utq.embed_head.prune_stale_aux_shards", side_effect=lambda _d, keep_embed, keep_lm_head: prune_calls.append((keep_embed, keep_lm_head))), mock.patch(
                "utq.embed_head.quantize_embed_and_lm_head",
                side_effect=lambda **kw: calls.append(kw) or {"embed": {"bpw": 4.0}},
            ):
                res = quantize_calibrated_lm_heads(
                    cfg=cfg, target_rate_specs={"2.5": tr}, lm_head_acc=None,
                    primary_gid=0, so_path=None, model_fp="fp", enc_tag="tag",
                )
            self.assertEqual(prune_calls, [(True, False)])
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["embed_rate"], 4.0)
            self.assertIsNone(calls[0]["lm_head_rate"])
            self.assertIn("2.5", res)

    def test_inspect_1p0_bpw_and_weighted_avg_bpw_label_and_rate_style(self) -> None:
        self.assertIn(2, _RATE_STYLE)
        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "model-utq-L000.safetensors"
            _write_1p0_shard(sp)
            rc, out, err = _run_cli(["inspect", str(sp)])
            self.assertEqual(rc, 0, err)
            self.assertIn("Precision:", out)
            self.assertIn("1.0 bpw", out)
            self.assertNotIn("0.0b", out)

            rc_j, out_j, _ = _run_cli(["inspect", str(sp), "--json"])
            self.assertEqual(rc_j, 0)
            obj = json.loads(out_j)
            self.assertEqual(obj["bitrate"], "1.0 bpw")
            self.assertEqual(obj["bpw_x2_set"], [2])

        # Verify plan_render renders 1.0 bpw and "Weighted avg bpw" label
        plan_1p0 = {
            "model_dir_name": "Demo-1p0",
            "granularity": "layer",
            "target_gib": 4.0,
            "avg_quant_bpw": 1.0,
            "predicted_kl_reduction_vs_uniform_pct": 0.0,
            "recommendation": "uniform_sufficient",
            "rate_spec": "0:1.0,1:2.0",
            "budget_breakdown_bytes": {
                "fixed_resident_bytes": 1 << 30,
                "quantized_bytes": 2 << 30,
                "kv_reserve_bytes": 0,
                "offloaded_bytes": 0,
                "total_resident_bytes": 3 << 30,
            },
            "layers": {
                "0": {"bpw_x2": 2, "cb_id": 0, "bytes": 1 << 30},
                "1": {"bpw_x2": 4, "cb_id": 0, "bytes": 1 << 30},
            },
        }
        plain = render_plan(plan_1p0, color=False, width=92)
        rich = render_plan(plan_1p0, color=True, width=92)
        self.assertIn("Weighted avg bpw: 1.00 bpw (", plain)
        self.assertNotIn("bpw average", plain)
        self.assertIn("Weighted avg bpw", rich)
        self.assertIn("1.0b", rich)

    def test_broken_pipe_clean_exit_and_progress_jsonl_flags_present(self) -> None:
        # Non-stdout BrokenPipeError (e.g. network socket) MUST fail with exit 1, not exit 0
        with mock.patch("utq.cli.cmd_inspect.verify_lut_hashes", side_effect=BrokenPipeError("socket epipe")):
            rc, _out, err = _run_cli(["codebooks"])
            self.assertEqual(rc, 1)
            self.assertIn("socket epipe", err)

        # Actual stdout BrokenPipeError (closed stdout pipe) exits 0 cleanly
        class _BrokenStdout(io.StringIO):
            def write(self, s: str) -> int:
                raise BrokenPipeError("broken stdout")

        from utq.cli import main as cli_main

        with contextlib.redirect_stdout(_BrokenStdout()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli_main(["codebooks"]), 0)

        # Verify leading global flags on `utq omlx -q serve` and Fish/Zsh completion fixes
        p = build_parser()
        ns_omlx = p.parse_args(["omlx", "-q", "serve", "--help"])
        self.assertTrue(ns_omlx.quiet)
        from utq.cli.cmd_completion import generate_completion_script

        fish_s = generate_completion_script("fish")
        self.assertIn("-o tp", fish_s)
        self.assertNotIn("-s tp", fish_s)
        self.assertNotIn("-l json -rF", fish_s)
        zsh_s = generate_completion_script("zsh")
        self.assertIn('_utq "$@"', zsh_s)
        for argv in (
            ["quantize", "./m", "-o", "./o", "-b", "3.0", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["calibrate", "./m", "--corpus", "c.jsonl", "--hessians-only", "--save-hessians-dir", "./h", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["mix", "--recipe", "r.json", "-o", "./o", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["search", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["index", "build", "--source", "./s", "-o", "i.json", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["index", "stats", "./s", "--device", "cpu", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["trace-router", "./m", "--prompts", "p.jsonl", "-o", "rp.json", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["tune", "run", "./c", "--base-model", "./b", "-o", "./o", "--corpus", "c.jsonl", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["tune", "build-corpus", "--dataset", "pv-mix", "--eval-scrub", "e.jsonl", "-o", "c.jsonl", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["tune", "gate", "--corpus-manifest", "m.json", "--baseline-xood", "a.json", "--candidate-xood", "b.json", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["eval", "./m", "--wikitext", "w.txt", "--no-tui", "--progress-jsonl", "p.jsonl"],
            ["compare", "a.json", "b.json", "--no-tui", "--progress-jsonl", "p.jsonl"],
        ):
            ns = p.parse_args(argv)
            self.assertTrue(ns.no_tui, f"--no-tui not parsed for {argv}")
            self.assertEqual(ns.progress_jsonl, "p.jsonl", f"--progress-jsonl not parsed for {argv}")

    def test_index_stats_device_forwarding_and_mps_fallback(self) -> None:
        captured: list[dict[str, Any]] = []
        with mock.patch(
            "utq.cli.cmd_index_ops.compute_source_stats",
            side_effect=lambda src, **kw: captured.append({"src": src, **kw}) or {
                "schema_version": "utq.stats.v1",
                "layers": {},
                "metric_source": "scale_energy_proxy",
                "compat_fingerprint": "0" * 64,
            },
        ):
            rc, out, err = _run_cli(["index", "stats", "./src", "--device", "CUDA:1", "--json"])
            self.assertEqual(rc, 0, err)
            self.assertEqual(err, "")
            self.assertEqual(captured[0]["device"], "cuda:1")

        # MPS fallback guard when dequantize_utq_tensor raises RuntimeError on mps
        if importlib.util.find_spec("torch") is not None:
            import torch
            from utq.index.stats import _dequant_pair_on_device

            seen_devs: list[str] = []

            def _fake_deq(_tw: Any, _sr: Any, _su: Any, *, cb_id: int, device: str = "cpu") -> Any:
                seen_devs.append(device)
                if device == "mps":
                    raise RuntimeError("MPS unsupported op")
                return torch.ones((4, 4), dtype=torch.float32)

            with mock.patch("utq.decode.dequantize_utq_tensor", side_effect=_fake_deq):
                w_d, w_r, used_dev = _dequant_pair_on_device(None, None, None, 0, None, None, None, 0, device="mps")
            self.assertEqual(used_dev, "cpu")
            self.assertEqual(seen_devs, ["mps", "cpu", "cpu"])
            self.assertEqual(tuple(w_d.shape), (4, 4))
            self.assertEqual(tuple(w_r.shape), (4, 4))

    def test_third_party_notices_clean_room_attributions(self) -> None:
        notices = (UTQ_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        for req in (
            "FITQ 2.0",
            "https://github.com/Morrowmake/fitq",
            "CuteAFD",
            "https://github.com/tpurtell/cuteafd",
            "QuIP#",
            "QTIP",
            "GPTQ",
            "SqueezeLLM",
            "PV-Tuning",
        ):
            self.assertIn(req, notices, f"Missing required attribution {req!r} in THIRD_PARTY_NOTICES.md")


if __name__ == "__main__":
    unittest.main()
