# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the stdlib-only Live Horizon Encoder TUI and CLI `--no-tui` wiring."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import tempfile
import threading
import unittest
from unittest import mock

from utq._core.env import temporary_env
from utq.calibrate.data import CalibrationConfig
from utq.cli import build_parser
from utq.cli.encode_tui import EncodeProgressTUI, StageSpec
from utq.pipeline.config import QuantizeConfig

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class _FakeTTY(io.StringIO):
    def __init__(self, *, tty: bool = True) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _clean_tty_env() -> dict[str, str]:
    return {"UTQ_NO_TUI": "", "UTQ_QUIET": "", "NO_COLOR": "", "CI": "", "GITHUB_ACTIONS": "", "TERM": "xterm-256color"}


class TestEncodeProgressTUI(unittest.TestCase):
    def test_frame_layout_width_and_ansi(self) -> None:
        stages = [
            StageSpec("encode", "Encode layers", total=40, unit="layers"),
            StageSpec("embed_head", "Embed / LM head", total=2, unit="shards"),
            StageSpec("finalize", "Finalize", total=0, unit=""),
        ]
        tui = EncodeProgressTUI(
            title="TestModel-35B",
            subtitle="3.5 bpw · balanced · 40L",
            backend="CUDA (GPU0,GPU1)",
            stages=stages,
            layer_ids=list(range(40)),
            stream=_FakeTTY(tty=False),
            no_tui=True,
        )
        tui.start_stage("encode")
        tui.mark_layers([0, 1, 2], "resumed", stage_key="encode")
        tui.mark_layers([3], "pooled", stage_key="encode")
        tui.layer_start(4, worker="GPU0", stage_key="encode")
        tui.layer_done(
            4,
            worker="GPU0",
            elapsed_s=12.4,
            snr_db=21.30,
            h_err_pct=0.084,
            fb_pct=0.02,
            timings={"capture_s": 1.4, "accum_s": 2.8, "quant_viterbi_s": 7.6, "write_s": 0.6},
            stage_key="encode",
        )
        tui.layer_start(5, worker="GPU1", stage_key="encode")
        tui.layer_done(
            5,
            worker="GPU1",
            elapsed_s=11.8,
            snr_db=21.50,
            h_err_pct=0.076,
            fb_pct=0.04,
            timings={"capture": 1.2, "accum": 2.6, "viterbi": 7.4, "write": 0.6},
            stage_key="encode",
        )
        tui.layer_start(6, worker="GPU0", stage_key="encode")
        tui.mark_layers([7], "failed", stage_key="encode")

        for w in (80, 96):
            plain = tui.render_frame(color=False, width=w)
            self.assertNotIn("\x1b", plain)
            plines = plain.splitlines()
            self.assertLessEqual(len(plines), 18)
            for ln in plines:
                self.assertLessEqual(len(ln), w, f"Line exceeded {w} cols: {ln!r}")
            self.assertIn("TestModel-35B", plines[0])
            self.assertIn("CUDA (GPU0,GPU1)", plines[0])
            self.assertIn("RUNNING", plain)
            self.assertIn("QUEUED", plain)
            self.assertIn("▪", plain)
            self.assertIn("█", plain)
            self.assertIn("▒", plain)
            self.assertIn("✕", plain)
            self.assertIn("░", plain)
            self.assertIn("SNR 21.40 dB", plain)
            self.assertIn("H_err 0.080%", plain)
            self.assertIn("fb 0.03%", plain)
            self.assertIn("capture 1.3s / accum 2.7s / viterbi 7.5s / write 0.6s", plain)
            self.assertIn("GPU0:L006", plain)
            self.assertIn("L005", plain)
            self.assertIn("L004", plain)

        colored = tui.render_frame(color=True, width=96)
        self.assertIn("\x1b[", colored)
        clines = colored.splitlines()
        self.assertLessEqual(len(clines), 18)
        for ln in clines:
            self.assertLessEqual(len(_strip_ansi(ln)), 96)

    def test_multi_chunk_gt_64_layers_and_rulers(self) -> None:
        tui = EncodeProgressTUI(
            title="LargeModel-80L",
            backend="CUDA",
            stages=[StageSpec("encode", "Encode layers", total=80)],
            layer_ids=list(range(80)),
            stream=_FakeTTY(tty=False),
            no_tui=True,
        )
        tui.start_stage("encode")
        tui.mark_layers(range(0, 64), "done", stage_key="encode")
        tui.mark_layers(range(64, 72), "resumed", stage_key="encode")
        tui.layer_start(72, worker="GPU0", stage_key="encode")

        frame = tui.render_frame(color=False, width=96)
        lines = frame.splitlines()
        self.assertLessEqual(len(lines), 18)
        for ln in lines:
            self.assertLessEqual(len(ln), 96)
        self.assertIn("  " + ("█" * 64), frame)
        self.assertIn("  " + ("▪" * 8) + "▒" + ("░" * 7), frame)
        self.assertIn("63", frame)
        self.assertIn("64", frame)
        self.assertIn("79", frame)

    def test_live_tty_redraw_and_cursor_restore_on_success(self) -> None:
        buf = _FakeTTY(tty=True)
        with temporary_env(_clean_tty_env()):
            with EncodeProgressTUI(
                title="LiveModel",
                backend="CUDA",
                stages=[StageSpec("encode", "Encode layers", total=2)],
                layer_ids=[0, 1],
                stream=buf,
                min_interval_s=0.0,
                width=96,
            ) as tui:
                self.assertTrue(tui.live)
                tui.start_stage("encode")
                tui.layer_start(0, worker="GPU0", stage_key="encode")
                tui.layer_done(0, worker="GPU0", elapsed_s=1.2, snr_db=20.0, stage_key="encode")
                tui.layer_start(1, worker="GPU0", stage_key="encode")
                tui.layer_done(1, worker="GPU0", elapsed_s=1.1, snr_db=20.5, stage_key="encode")
                tui.finish_stage("encode")

        raw = buf.getvalue()
        self.assertIn("\x1b[?25l", raw)
        self.assertRegex(raw, r"\x1b\[\d+A\r\x1b\[J")
        self.assertTrue(raw.endswith("\x1b[?25h"))
        self.assertIn("DONE", _strip_ansi(raw))

    def test_live_tty_restores_cursor_even_on_exception(self) -> None:
        buf = _FakeTTY(tty=True)
        with temporary_env(_clean_tty_env()):
            with self.assertRaises(RuntimeError):
                with EncodeProgressTUI(
                    title="CrashModel",
                    backend="CUDA",
                    stages=[StageSpec("encode", "Encode layers", total=4)],
                    layer_ids=[0, 1, 2, 3],
                    stream=buf,
                    min_interval_s=0.0,
                    width=96,
                ) as tui:
                    tui.start_stage("encode")
                    tui.layer_start(0, worker="GPU0", stage_key="encode")
                    raise RuntimeError("boom")

        raw = buf.getvalue()
        self.assertIn("\x1b[?25l", raw)
        self.assertTrue(raw.endswith("\x1b[?25h"))
        clean = _strip_ansi(raw)
        self.assertIn("FAILED", clean)
        self.assertIn("✕", clean)

    def test_log_clears_live_block_prints_and_redraws_underneath(self) -> None:
        buf = _FakeTTY(tty=True)
        with temporary_env(_clean_tty_env()):
            with EncodeProgressTUI(
                title="LogModel",
                backend="Metal",
                stages=[StageSpec("encode", "Encode layers", total=2)],
                layer_ids=[0, 1],
                stream=buf,
                min_interval_s=0.0,
                width=96,
            ) as tui:
                tui.start_stage("encode")
                before = len(buf.getvalue())
                tui.log("utq: checkpoint note")
                after = buf.getvalue()[before:]
                self.assertRegex(after, r"^\x1b\[\d+A\r\x1b\[Jutq: checkpoint note\n")
                self.assertIn("LogModel", _strip_ansi(after))
        self.assertTrue(buf.getvalue().endswith("\x1b[?25h"))

    def test_degradation_matrix(self) -> None:
        # 1. Non-TTY falls back to plain single-line stderr with zero ANSI
        non_tty = _FakeTTY(tty=False)
        with temporary_env(_clean_tty_env()):
            with EncodeProgressTUI(
                title="PlainModel",
                stages=[StageSpec("encode", "Encode layers", total=1)],
                layer_ids=[0],
                stream=non_tty,
                width=96,
            ) as tui:
                self.assertFalse(tui.live)
                tui.start_stage("encode")
                tui.layer_done(0, worker="GPU0", elapsed_s=2.0, plain_line="utq: GPU0 L000 exact plain")
                tui.log("utq: extra line")
        self.assertNotIn("\x1b", non_tty.getvalue())
        self.assertIn("utq: GPU0 L000 exact plain\n", non_tty.getvalue())
        self.assertIn("utq: extra line\n", non_tty.getvalue())

        # 2. --no-tui flag disables live mode on TTY
        with temporary_env(_clean_tty_env()):
            tui = EncodeProgressTUI("M", stream=_FakeTTY(tty=True), no_tui=True, width=96)
            self.assertFalse(tui.live)

        # 3. UTQ_NO_TUI=1 disables live mode on TTY
        with temporary_env({**_clean_tty_env(), "UTQ_NO_TUI": "1"}):
            tui = EncodeProgressTUI("M", stream=_FakeTTY(tty=True), width=96)
            self.assertFalse(tui.live)

        # 4. UTQ_QUIET=1 silences all output
        quiet_buf = _FakeTTY(tty=True)
        with temporary_env({**_clean_tty_env(), "UTQ_QUIET": "1"}):
            with EncodeProgressTUI("M", stages=[StageSpec("encode", "Encode", total=1)], layer_ids=[0], stream=quiet_buf, width=96) as tui:
                self.assertTrue(tui.quiet)
                self.assertFalse(tui.live)
                tui.start_stage("encode", plain_line="should not print")
                tui.layer_done(0, plain_line="should not print")
                tui.log("should not print")
        self.assertEqual(quiet_buf.getvalue(), "")

        # 5. NO_COLOR=1 disables live mode on TTY
        with temporary_env({**_clean_tty_env(), "NO_COLOR": "1"}):
            tui = EncodeProgressTUI("M", stream=_FakeTTY(tty=True), width=96)
            self.assertFalse(tui.live)

        # 6. TERM=dumb disables live mode on TTY
        with temporary_env({**_clean_tty_env(), "TERM": "dumb"}):
            tui = EncodeProgressTUI("M", stream=_FakeTTY(tty=True), width=96)
            self.assertFalse(tui.live)

        # 7. Narrow terminal (< 80 cols) disables live mode on TTY
        with temporary_env(_clean_tty_env()):
            tui = EncodeProgressTUI("M", stream=_FakeTTY(tty=True), width=79)
            self.assertFalse(tui.live)

    def test_multithread_concurrency_and_progress_jsonl(self) -> None:
        buf = _FakeTTY(tty=True)
        n_layers = 32
        with tempfile.TemporaryDirectory(prefix="utq_tui_") as td:
            jpath = pathlib.Path(td) / "progress.jsonl"
            with temporary_env(_clean_tty_env()):
                with EncodeProgressTUI(
                    title="ConcurrentModel",
                    backend="CUDA (4x)",
                    stages=[StageSpec("encode", "Encode layers", total=n_layers)],
                    layer_ids=list(range(n_layers)),
                    stream=buf,
                    progress_jsonl=jpath,
                    min_interval_s=0.0,
                    width=96,
                ) as tui:
                    tui.start_stage("encode")
                    errors: list[Exception] = []

                    def _worker(wid: int) -> None:
                        try:
                            for lid in range(wid, n_layers, 4):
                                tui.layer_start(lid, worker=f"GPU{wid}", stage_key="encode")
                                if lid % 8 == 0:
                                    tui.log(f"utq: worker GPU{wid} checkpoint L{lid:03d}")
                                tui.layer_done(
                                    lid,
                                    worker=f"GPU{wid}",
                                    elapsed_s=0.5 + 0.01 * lid,
                                    snr_db=20.0 + 0.05 * lid,
                                    h_err_pct=0.1,
                                    fb_pct=0.02,
                                    timings={"capture": 0.1, "accum": 0.1, "viterbi": 0.25, "write": 0.05},
                                    stage_key="encode",
                                )
                        except Exception as exc:
                            errors.append(exc)

                    threads = [threading.Thread(target=_worker, args=(w,)) for w in range(4)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()
                    self.assertEqual(errors, [])
                    tui.finish_stage("encode")
                    final_frame = tui.render_frame(color=False, width=96)
                    self.assertIn("32/32", final_frame)
                    self.assertIn("100.0%", final_frame)

            self.assertTrue(buf.getvalue().endswith("\x1b[?25h"))
            recs = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
            layer_recs = [r for r in recs if r.get("event") == "layer_done"]
            stage_starts = [r for r in recs if r.get("event") == "stage_start"]
            stage_dones = [r for r in recs if r.get("event") == "stage_done"]
            self.assertEqual(len(layer_recs), n_layers)
            self.assertEqual(sorted(r["layer_id"] for r in layer_recs), list(range(n_layers)))
            self.assertEqual(len(stage_starts), 1)
            self.assertEqual(len(stage_dones), 1)
            self.assertEqual(stage_dones[0]["status"], "done")
            self.assertIn("timings", layer_recs[0])

    def test_cli_no_tui_parsing_and_config_forwarding(self) -> None:
        parser = build_parser()
        q_default = parser.parse_args(["quantize", "./m", "-o", "./out", "-b", "3.0"])
        self.assertFalse(q_default.no_tui)
        q_no_tui = parser.parse_args(["quantize", "./m", "-o", "./out", "-b", "3.0", "--no-tui"])
        self.assertTrue(q_no_tui.no_tui)

        c_default = parser.parse_args(["calibrate", "./m", "--corpus", "./c.jsonl", "--hessians-only", "--save-hessians-dir", "./h"])
        self.assertFalse(c_default.no_tui)
        c_no_tui = parser.parse_args(["calibrate", "./m", "--corpus", "./c.jsonl", "--hessians-only", "--save-hessians-dir", "./h", "--no-tui"])
        self.assertTrue(c_no_tui.no_tui)

        self.assertFalse(QuantizeConfig(model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o")).no_tui)
        self.assertTrue(QuantizeConfig(model_dir=pathlib.Path("m"), out_dir=pathlib.Path("o"), no_tui=True).no_tui)
        self.assertFalse(CalibrationConfig(model_dir=pathlib.Path("m")).no_tui)
        self.assertTrue(CalibrationConfig(model_dir=pathlib.Path("m"), no_tui=True).no_tui)

        # Verify _cmd_quantize forwards args.no_tui into QuantizeConfig
        captured_q: list[QuantizeConfig] = []
        with contextlib.redirect_stdout(io.StringIO()), mock.patch(
            "utq.cli.cmd_quant.importlib.util.find_spec", return_value=object()
        ), mock.patch(
            "utq.pipeline.quantize_model",
            side_effect=lambda cfg, **_kw: captured_q.append(cfg) or {"encoded_layers": 0, "out_dir": str(cfg.out_dir)},
        ):
            rc = q_no_tui.func(q_no_tui)
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured_q), 1)
        self.assertTrue(captured_q[0].no_tui)

        # Verify _cmd_calibrate forwards args.no_tui into CalibrationConfig
        captured_c: list[CalibrationConfig] = []
        with contextlib.redirect_stdout(io.StringIO()), mock.patch(
            "utq.cli.cmd_quant.importlib.util.find_spec", return_value=object()
        ), mock.patch(
            "utq.calibrate.run_calibration",
            side_effect=lambda cfg: captured_c.append(cfg) or {"layers": [], "save_hessians_dir": str(cfg.save_hessians_dir)},
        ):
            rc = c_no_tui.func(c_no_tui)
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured_c), 1)
        self.assertTrue(captured_c[0].no_tui)

    def test_zero_percent_unknown_eta_not_done_until_all_terminal(self) -> None:
        tui = EncodeProgressTUI(
            title="StartModel",
            backend="CUDA",
            stages=[StageSpec("encode", "Encode layers", total=4)],
            layer_ids=[0, 1, 2, 3],
            stream=_FakeTTY(tty=False),
            no_tui=True,
        )
        # All layers pending, 0 completed, ETA unknown -> must show unknown ETA, never DONE.
        frame0 = tui.render_frame(color=False, width=96)
        self.assertIn("0.0%  ETA —", frame0)
        self.assertNotIn("DONE", frame0)

        # Stage running with 1 active layer and 3 pending, still 0 completed -> still unknown ETA, not DONE.
        tui.start_stage("encode")
        tui.layer_start(0, worker="GPU0", stage_key="encode")
        frame1 = tui.render_frame(color=False, width=96)
        self.assertIn("0.0%  ETA —", frame1)
        self.assertNotIn("DONE", frame1)
        narrow1 = tui.render_frame(color=False, width=60)
        self.assertIn("0.0%", narrow1)
        self.assertIn("ETA —", narrow1)
        self.assertNotIn("DONE", narrow1)

        # Complete all layers into terminal states -> DONE appears only now.
        tui.layer_done(0, worker="GPU0", elapsed_s=1.0, stage_key="encode")
        tui.mark_layers([1, 2], "resumed", stage_key="encode")
        tui.layer_done(3, worker="GPU0", elapsed_s=1.0, stage_key="encode")
        frame_done = tui.render_frame(color=False, width=96)
        self.assertIn("100.0%  DONE", frame_done)
        narrow_done = tui.render_frame(color=False, width=60)
        self.assertIn("DONE", narrow_done)

    def test_live_resize_below_80_cols_single_non_wrapping_line(self) -> None:
        buf = _FakeTTY(tty=True)
        cur_width = [96]
        with temporary_env(_clean_tty_env()), mock.patch(
            "utq._core.encode_tui.terminal_width",
            side_effect=lambda fallback=96, *, stream=None: cur_width[0],
        ):
            tui = EncodeProgressTUI(
                title="ResizeTestModel-422B",
                backend="CUDA (GPU0)",
                stages=[StageSpec("encode", "Encode layers", total=4)],
                layer_ids=[0, 1, 2, 3],
                stream=buf,
                min_interval_s=0.0,
            )
            self.assertTrue(tui.live)
            tui.start_stage("encode")
            initial_lines = tui._rendered_lines
            self.assertGreater(initial_lines, 1)

            # Live shrink to 60 columns -> single non-wrapping line clipped <= 60 cols.
            cur_width[0] = 60
            pos_60 = len(buf.getvalue())
            tui.layer_start(0, worker="GPU0", stage_key="encode")
            chunk_60 = buf.getvalue()[pos_60:]
            prefix_60 = f"\x1b[{initial_lines}A\r\x1b[J"
            self.assertTrue(chunk_60.startswith(prefix_60))
            body_60 = chunk_60[len(prefix_60) :]
            self.assertTrue(body_60.endswith("\n"))
            line_60 = body_60[:-1]
            self.assertNotIn("\n", line_60)
            self.assertLessEqual(len(_strip_ansi(line_60)), 60)
            self.assertNotIn("DONE", _strip_ansi(line_60))
            self.assertEqual(tui._rendered_lines, 1)

            # Further live shrink to 40 columns -> exact 1-line cursor-up and <= 40 cols.
            cur_width[0] = 40
            pos_40 = len(buf.getvalue())
            tui.layer_done(0, worker="GPU0", elapsed_s=1.5, snr_db=20.2, stage_key="encode")
            chunk_40 = buf.getvalue()[pos_40:]
            self.assertTrue(chunk_40.startswith("\x1b[1A\r\x1b[J"))
            body_40 = chunk_40[len("\x1b[1A\r\x1b[J") :]
            self.assertTrue(body_40.endswith("\n"))
            line_40 = body_40[:-1]
            self.assertNotIn("\n", line_40)
            self.assertLessEqual(len(_strip_ansi(line_40)), 40)
            self.assertEqual(tui._rendered_lines, 1)

            # Explicit narrow render_frame widths behave consistently without throwing or overflowing.
            for w in (60, 40, 12, 1, 0):
                rendered = tui.render_frame(color=False, width=w)
                self.assertNotIn("\n", rendered)
                self.assertLessEqual(len(rendered), max(1, w))

            # close() performs exact 1-line redraw and restores cursor cleanly.
            pos_close = len(buf.getvalue())
            tui.close(ok=True)
            chunk_close = buf.getvalue()[pos_close:]
            self.assertTrue(chunk_close.startswith("\x1b[1A\r\x1b[J"))
            self.assertTrue(chunk_close.endswith("\x1b[?25h"))
            final_body = chunk_close[len("\x1b[1A\r\x1b[J") : -len("\x1b[?25h")]
            self.assertTrue(final_body.endswith("\n"))
            self.assertNotIn("\n", final_body[:-1])
            self.assertLessEqual(len(_strip_ansi(final_body[:-1])), 40)


if __name__ == "__main__":
    unittest.main()
