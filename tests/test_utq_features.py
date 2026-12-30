#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for UTQ 0.1.1 features: doctor, serve, bench, mmap NF4 PLE, Range retry & mix progress."""
from __future__ import annotations

import contextlib
import datetime
import email.utils
import http.server
import io
import json
import pathlib
import sys
import tempfile
import threading
import unittest
import urllib.error
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq import cli  # noqa: E402
from utq._ple_policy import resolve_vllm_ple_mmap  # noqa: E402
from utq.cli import cmd_bench, cmd_doctor, cmd_serve  # noqa: E402
from utq.index._progress import MixProgress, _fmt_eta  # noqa: E402
from utq.index.range_io import _RangeShardSource, _is_retryable_exc, _retry_delay_seconds  # noqa: E402
from utq.vllm import qwen4_aux  # noqa: E402

try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    fail_chat_400 = False
    omit_usage = False

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "mock-utq-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.path == "/v1/chat/completions" and self.fail_chat_400:
            body = json.dumps({"error": {"message": "requires native chat encoding"}}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/chat/completions":
            events = [
                {"choices": [{"delta": {"content": "Cache "}}]},
                {"choices": [{"delta": {"content": "coherence "}}]},
                {"choices": [{"delta": {"content": "holds."}}]},
            ]
        elif self.path == "/v1/completions":
            events = [
                {"choices": [{"text": "Cache "}]},
                {"choices": [{"text": "holds."}]},
            ]
        else:
            self.send_response(404)
            self.end_headers()
            return
        if not self.omit_usage:
            events.append({"choices": [], "usage": {"prompt_tokens": 128, "completion_tokens": 12}})
        lines = [f"data: {json.dumps(ev)}\n\n" for ev in events] + ["data: [DONE]\n\n"]
        payload = "".join(lines).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class TestDoctorServeBenchCLI(unittest.TestCase):
    def test_doctor_offline_cuda_24g_16g_ram_matches_hardware_guide(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["doctor", "--vram-gib", "24", "--ram-gib", "16", "--sm", "sm_86", "--json"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["hardware"]["platform"], "cuda")
        self.assertEqual(doc["hardware"]["sm"], "sm_86")
        rec = doc["recommendation"]
        self.assertIsNotNone(rec["recommended"])
        self.assertEqual(rec["recommended"]["slug"], "3.6bpw-18G")
        self.assertTrue(rec["use_ple_mmap"])
        self.assertIn("--ple-mmap on", rec["serve_command"])
        self.assertIn("UTQ_VLLM_PLE_MMAP=1", rec["raw_command"])
        self.assertIn("--enforce-eager", rec["raw_command"])
        by_slug = {s["slug"]: s for s in rec["slots"]}
        self.assertEqual(by_slug["2.0bpw-12G"]["layout"], "uniform (K=1)")
        self.assertEqual(by_slug["5.0bpw-23G"]["layout"], "uniform (K=1)")

        # 24 GiB LM-only unlocks 4.0bpw-19G
        buf_lm = io.StringIO()
        with contextlib.redirect_stdout(buf_lm):
            rc_lm = cli.main(["doctor", "--vram-gib", "24", "--ram-gib", "32", "--lm-only", "--json"])
        self.assertEqual(rc_lm, 0)
        self.assertEqual(json.loads(buf_lm.getvalue())["recommendation"]["recommended"]["slug"], "4.0bpw-19G")

    def test_doctor_16g_gpu_and_macos_48g_residency(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["doctor", "--vram-gib", "16", "--ram-gib", "32", "--json"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["recommendation"]["recommended"]["slug"], "2.0bpw-12G")
        self.assertTrue(doc["recommendation"]["use_lm_only"])
        self.assertFalse(doc["recommendation"]["use_ple_mmap"])

        buf_mac = io.StringIO()
        with contextlib.redirect_stdout(buf_mac):
            rc_mac = cli.main(["doctor", "--mac-ram-gib", "48", "--json"])
        self.assertEqual(rc_mac, 0)
        doc_mac = json.loads(buf_mac.getvalue())
        self.assertEqual(doc_mac["hardware"]["platform"], "macos")
        self.assertEqual(doc_mac["recommendation"]["recommended"]["slug"], "4.0bpw-19G")
        self.assertEqual(doc_mac["recommendation"]["max_fitting"]["slug"], "5.0bpw-23G")
        # 48 GB Mac uses SSD NF4 PLE (10.13 + 19.04 + 8.0 = 37.17 > 36.0 GiB working set)
        self.assertTrue(doc_mac["recommendation"]["use_ssd_ple"])

        # 64 GB Mac with 0 swap recommends 4.7bpw-22G with resident NF4 PLE (nonzero swap forces SSD)
        buf_mac64 = io.StringIO()
        with contextlib.redirect_stdout(buf_mac64):
            cli.main(["doctor", "--mac-ram-gib", "64", "--json"])
        doc_mac64 = json.loads(buf_mac64.getvalue())
        self.assertEqual(doc_mac64["recommendation"]["recommended"]["slug"], "4.7bpw-22G")
        self.assertFalse(doc_mac64["recommendation"]["use_ssd_ple"])
        rec_swap = cmd_doctor.recommend_for_hardware({"platform": "macos", "ram_gib": 64.0, "swap_used_mb": 128.0})
        self.assertTrue(rec_swap["use_ssd_ple"])

        # 32 GB NVIDIA quick pick is 4.0bpw-19G while max_fitting is 5.0bpw-23G
        buf_32 = io.StringIO()
        with contextlib.redirect_stdout(buf_32):
            cli.main(["doctor", "--vram-gib", "32", "--ram-gib", "64", "--json"])
        doc_32 = json.loads(buf_32.getvalue())
        self.assertEqual(doc_32["recommendation"]["recommended"]["slug"], "4.0bpw-19G")
        self.assertEqual(doc_32["recommendation"]["max_fitting"]["slug"], "5.0bpw-23G")

        buf_sm121 = io.StringIO()
        with contextlib.redirect_stdout(buf_sm121):
            cli.main(["doctor", "--vram-gib", "128", "--sm", "sm_121", "--json"])
        warns_121 = json.loads(buf_sm121.getvalue())["hardware"]["warnings"]
        self.assertTrue(any("sm_121" in w and "bundled" in w for w in warns_121))
        self.assertFalse(any("nvcc JIT" in w for w in warns_121))

    def test_mmap_resolution_consistent_across_doctor_serve_and_vllm(self) -> None:
        cases = [
            (32.0, 12.0, "auto", True),
            (64.0, 50.0, "1", True),
            (16.0, 10.0, "0", False),
            (64.0, 50.0, "auto", False),
        ]
        for tot, avail, env_val, expected in cases:
            with mock.patch.dict("os.environ", {"UTQ_VLLM_PLE_MMAP": env_val}), mock.patch.object(
                qwen4_aux, "_linux_host_ram_gib", return_value=(tot, avail)
            ):
                resolved, _ = resolve_vllm_ple_mmap("auto", total_gib=tot, avail_gib=avail)
                self.assertEqual(resolved, expected)
                self.assertEqual(qwen4_aux.ple_mmap_enabled(), expected)
                hw = {
                    "platform": "cuda",
                    "vram_gib": 32.0,
                    "host_ram_gib": tot,
                    "host_ram_avail_gib": avail,
                }
                rec = cmd_doctor.recommend_for_hardware(hw)
                self.assertEqual(rec["use_ple_mmap"], expected)
                self.assertIn(f"UTQ_VLLM_PLE_MMAP={'1' if expected else '0'}", rec["raw_command"])
                self.assertEqual("--enforce-eager" in rec["raw_command"], expected)
                buf = io.StringIO()
                with mock.patch.object(cmd_serve, "detect_hardware", return_value=hw), contextlib.redirect_stdout(buf):
                    rc = cli.main(["serve", "swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G", "--dry-run", "--json"])
                self.assertEqual(rc, 0)
                plan = json.loads(buf.getvalue())
                self.assertEqual("--enforce-eager" in plan["command"], expected)
                self.assertEqual(plan["env_overrides"]["UTQ_VLLM_PLE_MMAP"], "1" if expected else "0")

    def test_serve_apple_auto_selects_mlx_for_remote_repo_and_rejects_remote_omlx(self) -> None:
        hw_mac = {"platform": "macos", "ram_gib": 64.0}
        buf = io.StringIO()
        with mock.patch.object(cmd_serve, "detect_hardware", return_value=hw_mac), mock.patch(
            "importlib.util.find_spec", return_value=object()
        ), contextlib.redirect_stdout(buf):
            rc = cli.main(["serve", "swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G", "--dry-run", "--json"])
        self.assertEqual(rc, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["backend"], "mlx")

        # Explicit --backend omlx with non-local repo fails cleanly with exit 2
        err_buf = io.StringIO()
        with mock.patch.object(cmd_serve, "detect_hardware", return_value=hw_mac), contextlib.redirect_stdout(err_buf):
            rc_err = cli.main(
                ["serve", "swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G", "--backend", "omlx", "--dry-run", "--json"]
            )
        self.assertEqual(rc_err, 2)
        self.assertIn("local checkpoint", err_buf.getvalue())

        # Local directory selects omlx when installed
        with tempfile.TemporaryDirectory() as td:
            ckpt = pathlib.Path(td) / "model"
            ckpt.mkdir()
            (ckpt / "utq_config.json").write_text("{}", encoding="utf-8")
            buf_loc = io.StringIO()
            with mock.patch.object(cmd_serve, "detect_hardware", return_value=hw_mac), mock.patch(
                "importlib.util.find_spec", return_value=object()
            ), contextlib.redirect_stdout(buf_loc):
                rc_loc = cli.main(["serve", str(ckpt), "--dry-run", "--json"])
            self.assertEqual(rc_loc, 0)
            plan_loc = json.loads(buf_loc.getvalue())
            self.assertEqual(plan_loc["backend"], "omlx")
            self.assertIn(td, plan_loc["command"])

    def test_serve_redacts_api_key_rejects_bad_combos_and_enables_eager_for_mmap(self) -> None:
        buf = io.StringIO()
        with mock.patch.object(
            cmd_serve,
            "detect_hardware",
            return_value={"platform": "cuda", "vram_gib": 16.0, "host_ram_gib": 16.0, "host_ram_avail_gib": 10.0},
        ), contextlib.redirect_stdout(buf):
            rc = cli.main(
                [
                    "serve",
                    "swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G",
                    "--backend",
                    "vllm",
                    "--mtp",
                    "--api-key",
                    "super-secret-token-xyz",
                    "--max-model-len",
                    "8192",
                    "--dry-run",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        raw_json = buf.getvalue()
        self.assertNotIn("super-secret-token-xyz", raw_json)
        plan = json.loads(raw_json)
        self.assertIn("<redacted>", plan["command"])
        self.assertIn("--language-model-only", plan["command"])
        self.assertIn("--enforce-eager", plan["command"])
        self.assertIn("--speculative-config", plan["command"])

        # Reject --api-key on Apple backends (oMLX / MLX)
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(err_buf):
            rc_bad_auth = cli.main(
                ["serve", "./my-model", "--backend", "mlx", "--api-key", "secret", "--dry-run", "--json"]
            )
        self.assertEqual(rc_bad_auth, 2)
        self.assertIn("--api-key is only supported with --backend vllm", err_buf.getvalue())

        # Reject --json without --dry-run
        err_json = io.StringIO()
        with contextlib.redirect_stdout(err_json):
            rc_bad_json = cli.main(["serve", "./my-model", "--backend", "vllm", "--json"])
        self.assertEqual(rc_bad_json, 2)
        self.assertIn("--dry-run", err_json.getvalue())

    def test_bench_streaming_chat_and_completions_fallback(self) -> None:
        class _ChatOk(_MockOpenAIHandler):
            fail_chat_400 = False
            omit_usage = False

        class _ChatFallbackNoUsage(_MockOpenAIHandler):
            fail_chat_400 = True
            omit_usage = True

        for handler_cls, expect_ep, expect_usage in (
            (_ChatOk, "/v1/chat/completions", True),
            (_ChatFallbackNoUsage, "/v1/completions", False),
        ):
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                buf = io.StringIO()
                mock_hw = {"platform": "cuda", "gpu_name": "MockGPU", "sm": "sm_120"}
                with mock.patch.object(cmd_bench, "detect_hardware", return_value=mock_hw), contextlib.redirect_stdout(
                    buf
                ):
                    rc = cli.main(
                        [
                            "bench",
                            "--url",
                            f"http://127.0.0.1:{port}",
                            "--prompt-tokens",
                            "64",
                            "--max-tokens",
                            "16",
                            "--warmup",
                            "0",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0)
                out = json.loads(buf.getvalue())
                self.assertEqual(out["runs"][0]["endpoint"], expect_ep)
                if expect_usage:
                    self.assertEqual(out["runs"][0]["prompt_tokens"], 128)
                    self.assertGreater(out["runs"][0]["decode_tok_s"], 0.0)
                else:
                    self.assertIsNone(out["runs"][0]["prompt_tokens"])
                    self.assertIsNone(out["runs"][0]["decode_tok_s"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_bench_rejects_stream_errors_truncation_and_surfaces_http_errors(self) -> None:
        class _BadStreamHandler(http.server.BaseHTTPRequestHandler):
            mode = "error_event"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.mode == "models_401":
                    body = b'{"error": "bad api key"}'
                    self.send_response(401)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps({"data": [{"id": "m"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.mode == "comp_503":
                    body = b'{"error": "engine overloaded"}'
                    self.send_response(503)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.mode == "error_event":
                    payload = (
                        'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                        'data: {"error":{"message":"backend failure"}}\n\n'
                    ).encode("utf-8")
                elif self.mode == "sse_error_data_first":
                    payload = (
                        'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                        'data: {"message":"upstream abort"}\n'
                        "event: error\n\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                elif self.mode == "sse_error_event_first":
                    payload = (
                        'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                        "event: error\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                else:
                    # Truncated stream with no [DONE] and no finish_reason
                    payload = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        for mode, expect_substr, ep in (
            ("error_event", "Stream error", "chat"),
            ("sse_error_data_first", "Stream error event", "chat"),
            ("sse_error_event_first", "Stream error event", "chat"),
            ("truncated", "Incomplete stream", "chat"),
            ("comp_503", "engine overloaded", "completions"),
            ("models_401", "bad api key", "auto"),
        ):
            handler = type(f"_H_{mode}", (_BadStreamHandler,), {"mode": mode})
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                if mode == "models_401":
                    with self.assertRaises(RuntimeError) as ctx:
                        cmd_bench._discover_model(f"http://127.0.0.1:{port}", None, 5)
                    self.assertIn(expect_substr, str(ctx.exception))
                else:
                    with self.assertRaises(RuntimeError) as ctx:
                        cmd_bench._run_stream_request(
                            f"http://127.0.0.1:{port}", "m", "hi", max_tokens=8, api_key=None, timeout=5, endpoint=ep
                        )
                    self.assertIn(expect_substr, str(ctx.exception))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_bench_rejects_bad_and_cleartext_remote_urls(self) -> None:
        with self.assertRaises(Exception):
            cmd_bench._validate_base_url("file:///etc/passwd")
        with self.assertRaises(Exception):
            cmd_bench._validate_base_url("http://user:pass@127.0.0.1:8000")
        with self.assertRaises(Exception):
            cmd_bench._validate_base_url("http://example.com:8000")
        url, is_local = cmd_bench._validate_base_url("https://api.example.com/")
        self.assertEqual(url, "https://api.example.com")
        self.assertFalse(is_local)


class TestRangeRetryAndProgress(unittest.TestCase):
    def test_retry_policy_numeric_http_date_and_cap(self) -> None:
        err_429 = urllib.error.HTTPError("https://example.com/a", 429, "Too Many", {"Retry-After": "12"}, None)
        err_404 = urllib.error.HTTPError("https://example.com/a", 404, "Not Found", {}, None)
        err_503 = urllib.error.HTTPError("https://example.com/a", 503, "Busy", {"Retry-After": "999"}, None)
        future_dt = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=9)
        http_date = email.utils.format_datetime(future_dt, usegmt=True)
        err_date = urllib.error.HTTPError("https://example.com/a", 429, "Too Many", {"Retry-After": http_date}, None)
        self.assertTrue(_is_retryable_exc(err_429))
        self.assertTrue(_is_retryable_exc(err_503))
        self.assertFalse(_is_retryable_exc(err_404))
        self.assertEqual(_retry_delay_seconds(err_429, 0), 12.0)
        self.assertEqual(_retry_delay_seconds(err_503, 0), 30.0)
        d_date = _retry_delay_seconds(err_date, 0)
        self.assertGreaterEqual(d_date, 5.0)
        self.assertLessEqual(d_date, 12.0)

    def test_cdn_403_re_resolves_presigned_url_once(self) -> None:
        class _FakeResp:
            status = 206

            def __init__(self, payload: bytes, start: int, total: int) -> None:
                self._payload = payload
                end = start + len(payload) - 1
                self.headers = {"Content-Range": f"bytes {start}-{end}/{total}"}

            def read(self, n: int = -1) -> bytes:
                return self._payload

            def close(self) -> None:
                return

        calls: list[str] = []

        def fake_open(url: str, *, byte_range: tuple[int, int], **kwargs: object):
            calls.append(url)
            if url == "https://huggingface.co/owner/repo/resolve/a/f.safetensors":
                target = "https://cdn.example.com/signed-v1" if len(calls) == 1 else "https://cdn.example.com/signed-v2"
                return _FakeResp(b"X", 0, 16), target, False
            if url == "https://cdn.example.com/signed-v1":
                raise urllib.error.HTTPError(url, 403, "Expired", {}, None)
            return _FakeResp(b"HELLO", byte_range[0], 16), url, False

        src = _RangeShardSource(url="https://huggingface.co/owner/repo/resolve/a/f.safetensors")
        with mock.patch("utq.index.range_io._open_with_safe_redirects", side_effect=fake_open):
            out = src.read_range(0, 5)
        self.assertEqual(out, b"HELLO")
        self.assertIn("https://cdn.example.com/signed-v2", calls)

    def test_keepalive_reuse_stale_reconnect_and_concurrent_read_ranges(self) -> None:
        from utq.index._http_keepalive import close_thread_keepalive_conns

        payload = bytes((i * 37 + 11) % 251 for i in range(65536))
        state = {"accepts": 0, "reqs": 0, "drop_once": False}
        state_lock = threading.Lock()

        class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                with state_lock:
                    state["reqs"] += 1
                    drop_now = state["drop_once"]
                    if drop_now:
                        state["drop_once"] = False
                if drop_now:
                    self.close_connection = True
                    return
                rng = self.headers.get("Range") or ""
                s_str, e_str = rng.replace("bytes=", "").split("-")
                s, e = int(s_str), int(e_str)
                body = payload[s : e + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)

        class _CountingServer(http.server.ThreadingHTTPServer):
            def get_request(self) -> tuple[Any, Any]:
                with state_lock:
                    state["accepts"] += 1
                return super().get_request()

        srv = _CountingServer(("127.0.0.1", 0), _KeepAliveHandler)
        srv.daemon_threads = True
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            src = _RangeShardSource(url=f"http://127.0.0.1:{port}/shard.safetensors")
            with mock.patch("urllib.request.getproxies", return_value={}):
                try:
                    # Serial requests on one thread should reuse one keep-alive TCP socket.
                    for off in (0, 100, 200, 300, 400):
                        self.assertEqual(src.read_range(off, 64), payload[off : off + 64])
                    self.assertEqual(state["accepts"], 1)
                    self.assertGreaterEqual(state["reqs"], 6)

                    # Server drops keep-alive connection mid-idle; client reconnects transparently.
                    with state_lock:
                        state["drop_once"] = True
                    self.assertEqual(src.read_range(512, 128), payload[512:640])
                    self.assertEqual(state["accepts"], 2)

                    # Concurrent read_ranges returns exact slices in order across workers.
                    spans = [(i * 512, i * 512 + 256) for i in range(24)]
                    chunks = src.read_ranges(spans, max_workers=4)
                    self.assertEqual(len(chunks), len(spans))
                    for (s, e), ch in zip(spans, chunks):
                        self.assertEqual(ch, payload[s:e])
                    self.assertLessEqual(state["accepts"], 6)
                finally:
                    close_thread_keepalive_conns()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_keepalive_evicts_on_read_error_informational_and_honors_system_proxy(self) -> None:
        from utq.index import _http_keepalive as hk

        origin = ("http", "127.0.0.1", 9999)
        fake_conn = mock.MagicMock()
        hk._tls_pool()[origin] = fake_conn
        fake_raw = mock.MagicMock()
        fake_raw.status = 206
        fake_raw.headers = {}
        fake_raw.will_close = False
        fake_raw.chunked = True
        fake_raw.length = None
        fake_raw.getheader.return_value = "keep-alive"
        fake_raw.isclosed.return_value = True
        fake_raw.read.side_effect = OSError("malformed chunk")
        ka = hk._KeepAliveResponse(fake_raw, fake_conn, origin)
        with self.assertRaises(OSError):
            ka.read(16)
        ka.close()
        self.assertNotIn(origin, hk._tls_pool())
        fake_conn.close.assert_called_once()

        # 1xx informational status must never drain or keep the socket pooled.
        info_conn = mock.MagicMock()
        info_resp = mock.MagicMock()
        info_resp.status = 102
        info_resp.reason = "Processing"
        info_resp.headers = {}
        info_resp.will_close = False
        info_resp.chunked = False
        info_resp.length = 0
        info_resp.getheader.return_value = "keep-alive"
        info_conn.getresponse.return_value = info_resp
        with (
            mock.patch.object(hk, "_uses_proxy_for_origin", return_value=False),
            mock.patch.object(hk, "_get_keepalive_conn", return_value=(info_conn, False)),
        ):
            hk._tls_pool()[origin] = info_conn
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                hk.open_http_once(
                    "http://127.0.0.1:9999/a",
                    origin,
                    byte_range=(0, 3),
                    auth_token=None,
                    same_auth=False,
                    timeout=5,
                    fallback_opener=mock.MagicMock(),
                )
            self.assertEqual(ctx.exception.code, 102)
            self.assertNotIn(origin, hk._tls_pool())
            info_conn.close.assert_called_once()

        # System/env proxy detection respects getproxies() and proxy_bypass().
        with (
            mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.example:8080"}),
            mock.patch("urllib.request.proxy_bypass", side_effect=lambda h: h == "127.0.0.1"),
        ):
            self.assertTrue(hk._uses_proxy_for_origin(("https", "huggingface.co", 443)))
            self.assertFalse(hk._uses_proxy_for_origin(("http", "huggingface.co", 80)))
            self.assertFalse(hk._uses_proxy_for_origin(("https", "127.0.0.1", 443)))

    def test_concurrent_cdn_refresh_generation_prevents_stale_url_overwrite(self) -> None:
        class _FakeResp:
            status = 206

            def __init__(self, body: bytes, start: int, total: int, etag: str = '"same-obj-v1"') -> None:
                self._body = body
                self.headers = {
                    "Content-Range": f"bytes {start}-{start + len(body) - 1}/{total}",
                    "ETag": etag,
                }

            def read(self, n: int = -1) -> bytes:
                return self._body

            def close(self) -> None:
                return None

        t1_in_flight = threading.Event()
        t2_refreshed = threading.Event()
        resolve_count = {"n": 0}
        lock = threading.Lock()

        def fake_open(url: str, *, byte_range: tuple[int, int], **_kw: Any) -> tuple[Any, str, bool]:
            if url.startswith("https://huggingface.co/"):
                with lock:
                    resolve_count["n"] += 1
                    ver = resolve_count["n"]
                cdn = f"https://cdn.example.com/signed-v{ver}"
                return _FakeResp(b"A", 0, 32), cdn, False
            if url == "https://cdn.example.com/signed-v1":
                if byte_range == (0, 3):
                    t1_in_flight.set()
                    t2_refreshed.wait(timeout=5.0)
                    return _FakeResp(b"OLD1", 0, 32), url, False
                raise urllib.error.HTTPError(url, 403, "Expired", {}, None)
            if url == "https://cdn.example.com/signed-v2":
                t2_refreshed.set()
                return _FakeResp(b"NEW2", byte_range[0], 32), url, False
            raise AssertionError(f"Unexpected url {url}")

        src = _RangeShardSource(url="https://huggingface.co/owner/repo/resolve/a/f.safetensors")
        with mock.patch("utq.index.range_io._open_with_safe_redirects", side_effect=fake_open):
            src._resolve_once()
            self.assertEqual(src._resolved_url, "https://cdn.example.com/signed-v1")
            out: dict[str, bytes] = {}

            def run_old() -> None:
                out["old"] = src.read_range(0, 4)

            def run_refresh() -> None:
                t1_in_flight.wait(timeout=5.0)
                out["new"] = src.read_range(4, 4)

            th1 = threading.Thread(target=run_old)
            th2 = threading.Thread(target=run_refresh)
            th1.start()
            th2.start()
            th1.join(timeout=5.0)
            th2.join(timeout=5.0)
            self.assertEqual(out["old"], b"OLD1")
            self.assertEqual(out["new"], b"NEW2")
            self.assertEqual(src._resolved_url, "https://cdn.example.com/signed-v2")

        # Obsolete resolution must retry when generation advances while cache is empty.
        src2 = _RangeShardSource(url="https://huggingface.co/owner/repo/resolve/a/f.safetensors")
        calls2 = {"n": 0}

        def fake_open_gen_race(url: str, *, byte_range: tuple[int, int], **_kw: Any) -> tuple[Any, str, bool]:
            calls2["n"] += 1
            if calls2["n"] == 1:
                with src2._lock:
                    src2._resolve_gen += 1
                return _FakeResp(b"A", 0, 32), "https://cdn.example.com/obsolete-v1", False
            return _FakeResp(b"A", 0, 32), "https://cdn.example.com/fresh-v2", False

        with mock.patch("utq.index.range_io._open_with_safe_redirects", side_effect=fake_open_gen_race):
            url_out, _auth_out, gen_out = src2._get_target_and_auth()
            self.assertEqual(url_out, "https://cdn.example.com/fresh-v2")
            self.assertEqual(gen_out, 1)
            self.assertEqual(src2._resolved_url, "https://cdn.example.com/fresh-v2")
            self.assertEqual(calls2["n"], 2)

    def test_mix_progress_formatting_and_quiet_flag(self) -> None:
        self.assertEqual(_fmt_eta(65.0), "01:05")
        self.assertEqual(_fmt_eta(3665.0), "1:01:05")
        buf = io.StringIO()
        prog = MixProgress(4, enabled=True, stream=buf)
        prog.update("0", "per_expert", bytes_fetched=1 << 28)
        prog.update("1", "whole_layer", bytes_fetched=1 << 28, resumed=True)
        txt = buf.getvalue()
        self.assertIn("layer 1/4 (L0, per_expert)", txt)
        self.assertIn("layer 2/4 (L1, resumed)", txt)
        self.assertIn("(resumed 1)", txt)


class TestLinuxMmapPleFallback(unittest.TestCase):
    def test_ple_mmap_env_and_auto_ram_detection(self) -> None:
        with mock.patch.dict("os.environ", {"UTQ_VLLM_PLE_MMAP": "1"}):
            self.assertTrue(qwen4_aux.ple_mmap_enabled())
        with mock.patch.dict("os.environ", {"UTQ_VLLM_PLE_MMAP": "0"}):
            self.assertFalse(qwen4_aux.ple_mmap_enabled())
        with mock.patch.dict("os.environ", {"UTQ_VLLM_PLE_MMAP": "auto"}), mock.patch.object(
            qwen4_aux, "_linux_host_ram_gib", return_value=(16.0, 12.0)
        ):
            self.assertTrue(qwen4_aux.ple_mmap_enabled())
        with mock.patch.dict("os.environ", {"UTQ_VLLM_PLE_MMAP": "auto"}), mock.patch.object(
            qwen4_aux, "_linux_host_ram_gib", return_value=(64.0, 48.0)
        ):
            self.assertFalse(qwen4_aux.ple_mmap_enabled())

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_alloc_mmap_tensor_unlinked_and_storage_owned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            backing = pathlib.Path(td) / "ple_map"
            backing.mkdir()
            t, mm = qwen4_aux._alloc_mmap_tensor(backing, "weight", (8, 32), torch.uint8)
            # Backing path is unlinked immediately while mapping stays valid via tensor storage.
            self.assertFalse((backing / "weight.bin").exists())
            alias = t[3]
            t[3, 5] = 177
            mm.flush()
            self.assertEqual(int(alias[5].item()), 177)
            del t, alias, mm


if __name__ == "__main__":
    unittest.main()
