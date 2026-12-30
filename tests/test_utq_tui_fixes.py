# SPDX-License-Identifier: Apache-2.0
"""Regression tests for live frames, plain progress, and CLI telemetry."""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import re
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock

from utq._cli_util import CliUsageError, resolve_progress_jsonl
from utq._core.encode_tui import EncodeProgressTUI, PROGRESS_JSONL_SCHEMA, StageSpec
from utq._core.env import temporary_env
from utq._core.term import is_quiet, open_safe_progress_handle, terminal_width
from utq.cli import main
from utq.cli.plan_render import render_plan
from utq.sequential.progress import SequentialProgressReporter, create_sequential_tui


def _plain(text):
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)


def _cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(argv)
    return rc, json.loads(out.getvalue()), err.getvalue()


class _TTY(io.StringIO):
    def isatty(self):
        return True


class TestFrames(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(temporary_env({
            "UTQ_NO_TUI": "", "UTQ_QUIET": "", "NO_COLOR": "", "CI": "", "GITHUB_ACTIONS": "", "TERM": "xterm",
        }))
        self.clock = stack.enter_context(mock.patch("utq._core.encode_tui.time")).monotonic
        self.clock.return_value = 100.0

    @unittest.skipUnless(os.name == "posix", "requires a POSIX PTY")
    def test_stderr_pty_width_overrides_redirected_stdout_and_columns(self):
        import fcntl
        import pty
        import termios

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)

        def resize(columns):
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, columns, 0, 0))

        with os.fdopen(slave, "w", encoding="utf-8") as tty, contextlib.redirect_stderr(tty), \
                contextlib.redirect_stdout(io.StringIO()), temporary_env({"COLUMNS": "120"}):
            resize(96)
            with EncodeProgressTUI("Long title " * 10, layer_ids=[0, 1]) as tui:
                self.assertTrue(tui.live)
                for width in (60, 70):
                    resize(width)
                    self.assertEqual(terminal_width(stream=sys.stderr), width)
                    tui.layer_start(0, worker="GPU0")
                    self.assertEqual(tui._rendered_lines, 1)
                    frame = _plain(tui.render_frame())
                    self.assertLessEqual(len(frame), width)
                    self.assertNotIn("\n", frame)
            self.assertFalse(EncodeProgressTUI("Narrow").live)
        self.assertEqual(terminal_width(stream=io.StringIO()), terminal_width())

    def test_forced_start_and_idle_tick_then_join(self):
        refreshed = threading.Event()

        class ClockTTY(_TTY):
            def write(self, text):
                if "00:07" in text:
                    refreshed.set()
                return super().write(text)

        stream = ClockTTY()
        with EncodeProgressTUI("Tick", stream=stream, width=80, layer_ids=[1, 2], min_interval_s=60) as tui:
            ticker = tui._display._ticker
            self.assertTrue(ticker.daemon)
            tui.start_stage("encode", total=2)
            before = stream.tell()
            tui.layer_start(1, worker="GPU0")
            self.assertIn("GPU0:L001", _plain(stream.getvalue()[before:]))
            self.clock.return_value += 7
            self.assertTrue(refreshed.wait(3), "clock did not advance while the layer was busy")
        self.assertFalse(ticker.is_alive())
        self.assertTrue(stream.getvalue().endswith("\x1b[?25h"))
        stream.close()
        tui.close()

    def test_manually_closed_display_starts_only_when_used(self):
        original = sys.stderr
        tui = EncodeProgressTUI("Tune", stream=_TTY(), width=96)
        self.assertIs(sys.stderr, original)
        try:
            tui.start_stage("stage1")
            self.assertIsNot(sys.stderr, original)
            ticker = tui._display._ticker
            self.assertTrue(ticker.is_alive())
        finally:
            tui.close()
        self.assertFalse(ticker.is_alive())
        self.assertIs(sys.stderr, original)

    def test_worker_transition_and_wave_capture_rate(self):
        with EncodeProgressTUI("GPUs", layer_ids=range(5), quiet=True) as tui:
            tui.start_stage("encode", total=5)
            tui.layer_start(0, worker="GPU0")
            tui.layer_start(1, worker="GPU1")
            self.clock.return_value += 10
            tui.layer_done(0, worker="GPU0")
            self.assertIn("ETA 00:20", tui.render_frame(width=80))
            tui.layer_start(2, worker="GPU0")
            self.assertIn("ETA 00:20", tui.render_frame(width=80))

        with EncodeProgressTUI("Waves", layer_ids=range(6), quiet=True) as tui:
            tui.start_stage("calibrate", total=6)
            tui.mark_layers([0, 1], "resumed")
            self.clock.return_value += 70
            tui.layer_done(2, elapsed_s=5)
            tui.layer_done(3, elapsed_s=5)
            self.assertEqual(tui.render_frame(width=80).count("ETA 01:10"), 2)

    def test_long_stage_time_is_visible_at_minimum_width(self):
        with EncodeProgressTUI("Long", stages=[StageSpec("s", "Verify", 4, "files")], quiet=True) as tui:
            tui.start_stage("s")
            self.clock.return_value += 5001
            tui.update_stage("s", done=1)
            frame = tui.render_frame(width=80)
            self.assertIn("1:23:21 ETA 4h10m", frame)
            self.assertLessEqual(max(map(len, frame.splitlines())), 80)

    def test_stage_lines_throttle_and_explicit_lines(self):
        for quiet, no_tui in ((False, True), (False, False), (True, False)):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                    EncodeProgressTUI("Stages", no_tui=no_tui, quiet=quiet, min_interval_s=10) as tui:
                tui.start_stage("verify", total=5)
                tui.update_stage("verify", done=1)
                tui.update_stage("verify", done=2)
                tui.update_stage("verify", done=3, plain_line="explicit")
                self.clock.return_value += 11
                tui.update_stage("verify", done=4)
                tui.finish_stage("verify")
                tui.start_stage("hidden", plain_line="")
                tui.finish_stage("hidden", plain_line="custom")
            self.assertEqual(out.getvalue(), "")
            self.assertEqual(err.getvalue().splitlines(), [] if quiet else [
                "utq: verify start 0/5 layers", "utq: verify progress 1/5 layers", "explicit",
                "utq: verify progress 4/5 layers", "utq: verify done 5/5 layers", "custom",
            ])

    def test_stderr_proxy_lines_nested_contexts_and_interrupt(self):
        original, stream = sys.stderr, _TTY()
        with self.assertRaises(KeyboardInterrupt):
            with EncodeProgressTUI("Outer", stream=stream, width=96) as outer:
                outer.start_stage("one")
                proxy = sys.stderr
                self.assertIsNot(proxy, original)
                proxy.write("first ")
                worker = threading.Thread(target=lambda: print("worker", file=sys.stderr))
                worker.start()
                worker.join()
                print("line\n\nsecond line", file=sys.stderr)
                with self.assertRaises(RuntimeError):
                    with EncodeProgressTUI("Inner", stream=stream, width=96) as inner:
                        self.assertIsNot(sys.stderr, proxy)
                        inner.start_stage("two")
                        print("inside", file=sys.stderr)
                        raise RuntimeError("test")
                self.assertIs(sys.stderr, proxy)
                sys.stderr.write("tail")
                raise KeyboardInterrupt
        self.assertIs(sys.stderr, original)
        raw = stream.getvalue()
        for message in ("worker", "first line", "second line", "inside", "tail"):
            self.assertEqual(raw.count("\x1b[J" + message + "\n"), 1)
        self.assertTrue(raw.endswith("\x1b[?25h"))

    def test_layer_state_events_and_subset_filter(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "progress.jsonl"
            with create_sequential_tui(
                title="Sparse", layer_ids=[2, 4, 6], progress_jsonl=path, quiet=True,
            ) as tui:
                tui.start_stage("sequential")
                reporter = SequentialProgressReporter(tui=tui, worker="GPU0")
                reporter.layer_start(0)
                reporter.layer_done(0, elapsed_s=200, result={"state": "resumed"})
                tui.mark_layers([1], "pooled")
                for lid, state in ((2, "resumed"), (4, "pooled"), (6, "failed")):
                    reporter.layer_start(lid)
                    tui.mark_layers([lid], state, stage_key="sequential")
                    self.assertEqual(tui._active_workers, {})
                    self.assertEqual(tui._layer_start_ts, {})
                self.assertIn("Layers (3)", tui.render_frame(width=80))
                self.assertEqual(tui._stages["sequential"].done, 2)
                tui.finish_stage("sequential", ok=False)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]["schema_version"], PROGRESS_JSONL_SCHEMA)
            self.assertTrue(all("wall_s" in row for row in rows))
            self.assertEqual([(r["event"], r["layer_id"]) for r in rows if "layer_id" in r], [
                ("layer_start", 2), ("layer_resumed", 2), ("layer_start", 4),
                ("layer_pooled", 4), ("layer_start", 6), ("layer_failed", 6),
            ])
        with EncodeProgressTUI("Dynamic", quiet=True) as dynamic:
            dynamic.layer_start(7)
            dynamic.layer_done(7)
            dynamic.mark_layers([9], "pooled")
            self.assertIn("Layers (2)", dynamic.render_frame(width=80))


class TestPlanAndCLI(unittest.TestCase):
    def test_plan_80_columns(self):
        gib = 1024 ** 3
        plan = {
            "budget_breakdown_bytes": {
                "fixed_resident_bytes": 10 * gib, "quantized_bytes": 100 * gib, "kv_reserve_bytes": 12 * gib,
                "offloaded_bytes": 180 * gib, "total_resident_bytes": 122 * gib,
            },
            "memory_budget": {
                "tensor_parallel_size": 1, "device_memory_bytes": 128 * gib, "max_model_len": 131072,
                "kv_cache_dtype": "float16", "fits_margin_bytes": 6 * gib,
            },
            "target_gib": 128, "model_dir_name": "Demo", "granularity": "layer", "avg_quant_bpw": 3.1,
            "predicted_kl_reduction_vs_uniform_pct": 11.3, "recommendation": "mixed_recommended",
            "layers": {str(i): {"bpw_x2": i % 10 + 2} for i in range(100)},
            "rate_spec": ",".join(f"{i}=3.0" for i in range(100)),
        }
        rows = _plain(render_plan(plan, color=True, width=80)).splitlines()
        for row in rows:
            self.assertLessEqual(len(row), 80, row)
        idx = next(i for i, line in enumerate(rows) if "Layers (100)" in line)
        self.assertEqual(len(rows[idx]), 80)
        self.assertTrue(rows[idx + 1].startswith(" " * 19 + "0"))
        self.assertTrue(rows[idx + 3].startswith(" " * 19 + "61"))
        self.assertIn("1.0b", rows[idx + 4])
        self.assertIn("Rate spec", "\n".join(rows))
        for row in rows[idx + 1:]:
            if row and "Rate spec" not in row:
                self.assertEqual(len(row) - len(row.lstrip()), 19, row)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires FIFO support")
    def test_unsafe_progress_destinations_are_usage_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            regular = root / "file"
            regular.touch()
            (root / "link").symlink_to(regular)
            os.link(regular, root / "hard")
            os.mkfifo(root / "pipe")
            for path in (root / "link", root / "pipe", root, root / "hard"):
                with self.subTest(path=path):
                    with self.assertRaises(CliUsageError):
                        resolve_progress_jsonl(mock.Mock(progress_jsonl=path), "--progress-jsonl")
                    rc, result, _ = _cli([
                        "quantize", "model", "-o", str(root / "out"), "-b", "3.0",
                        "--progress-jsonl", str(path), "--json",
                    ])
                    self.assertEqual(rc, 2)
                    self.assertEqual(result["code"], "ERR_INVALID_ARGS")
                    self.assertIn("--progress-jsonl", result["error"])
            self.assertEqual(regular.read_bytes(), b"")

    def test_json_quiet_progress_for_quantize_and_calibrate(self):
        def run(cfg):
            self.assertTrue(cfg.no_tui)
            with EncodeProgressTUI("Model", no_tui=cfg.no_tui) as tui:
                tui.start_stage("stage")
                tui.layer_done(1)
                tui.finish_stage("stage")
            return {"ok": True}

        with mock.patch("utq.cli.cmd_quant.importlib.util.find_spec", return_value=object()), \
                mock.patch("utq.pipeline.quantize_model", side_effect=run), \
                mock.patch("utq.calibrate.run_calibration", side_effect=run):
            for argv in (["quantize", "m", "-o", "out", "-b", "3.0"],
                         ["calibrate", "m", "--corpus", "c.jsonl", "--hessians-only", "--save-hessians-dir", "h"]):
                self.assertEqual(_cli(argv + ["--json"]), (0, {"ok": True}, ""))

    def test_convert_subset_eta_safe_events_and_standard_summary(self):
        with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as stack:
            root = pathlib.Path(td)
            model, path = root / "model", root / "progress.jsonl"
            model.mkdir()
            (model / "config.json").write_text(json.dumps({
                "model_type": "llama", "num_hidden_layers": 6, "num_attention_heads": 4,
                "hidden_size": 128, "intermediate_size": 256, "vocab_size": 512,
            }))

            def sequential(cfg, *, progress_cb, **kwargs):
                self.assertTrue(cfg.no_tui and kwargs["json_mode"] and is_quiet())
                for lid in range(6):
                    progress_cb({"event": "layer_start", "layer_idx": lid})
                    progress_cb({"event": "layer_done", "layer_idx": lid, "elapsed_s": 3,
                                 "state": "resumed" if lid == 0 else "done"})

            stack.enter_context(mock.patch("utq.cli.cmd_convert.importlib.util.find_spec", return_value=object()))
            stack.enter_context(mock.patch("utq.pipeline.sequential_runner.run_sequential_calibration", sequential))
            stack.enter_context(mock.patch("utq.cli.cmd_convert.finalize_utq_dir", return_value={"total_bytes": 100}))
            stack.enter_context(mock.patch("utq.cli.cmd_convert.verify_utq_dir", return_value={"ok": True}))
            stack.enter_context(mock.patch("utq.calibrate.run_calibration", return_value={}))
            handle = stack.enter_context(mock.patch("utq.cli.eta_live.open_safe_progress_handle",
                                                    wraps=open_safe_progress_handle))
            base = ["convert", str(model), "-b", "3.5", "--device", "cuda:0", "--json"]
            rc, report, err = _cli(base + [
                "-o", str(root / "sparse"), "--mode", "sequential", "--layers", "2,4", "--progress-jsonl", str(path),
            ])
            self.assertEqual((rc, err), (0, ""), report)
            handle.assert_called_once_with(path)
            eta = report["eta_summary"]
            self.assertEqual((eta["completed_layers"], eta["remaining_layers"], eta["total_layers"]), (2, 0, 2))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            updates = [r for r in rows if r["event"] == "eta_update"]
            self.assertEqual([r["layer_id"] for r in updates], [2, 4])
            self.assertEqual([r["layer_idx"] for r in updates], [2, 4])
            self.assertEqual([r["remaining_layers"] for r in updates], [1, 0])
            self.assertTrue(all(r["wall_s"] >= 0 for r in updates))
            rc, report, err = _cli(base + ["-o", str(root / "standard"), "--mode", "standard"])
            self.assertEqual((rc, err), (0, ""), report)
            self.assertNotIn("eta_summary", report)
