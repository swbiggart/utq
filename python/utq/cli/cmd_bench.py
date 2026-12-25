# SPDX-License-Identifier: Apache-2.0
"""Lightweight OpenAI-compatible smoke benchmark for UTQ servers (`utq bench`, stdlib-only)."""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .._cli_util import CliUsageError, add_global_flags
from .cmd_doctor import detect_hardware

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_REDIRECTS = 5
_FAILURE_FINISH_REASONS = frozenset({"error", "failed", "abort", "aborted", "cancelled", "canceled"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _url_origin(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlsplit(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("https", "http") or not host:
        raise CliUsageError(f"invalid --url {url!r}: expected https:// or loopback http:// URL with host")
    if parsed.username is not None or parsed.password is not None:
        raise CliUsageError("refusing --url with embedded credentials; pass --api-key instead")
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise CliUsageError(f"refusing cleartext http:// to non-loopback host {host!r}; use https://")
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return scheme, host, int(port)


def _validate_base_url(url: str) -> tuple[str, bool]:
    raw = url.strip().rstrip("/")
    _scheme, host, _port = _url_origin(raw)
    return raw, host in _LOOPBACK_HOSTS


def _open_safe(
    url: str,
    *,
    method: str,
    data: bytes | None,
    api_key: str | None,
    timeout: int,
    accept: str,
) -> Any:
    """Open URL with manual redirect handling that enforces https/loopback and strips Bearer on origin change."""
    cur_url = url
    auth_origin = _url_origin(cur_url)
    same_auth = True
    for _ in range(_MAX_REDIRECTS + 1):
        hdrs = {"Accept": accept}
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        if api_key and same_auth:
            hdrs["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(cur_url, data=data, headers=hdrs, method=method)
        try:
            return _NO_REDIRECT_OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as err:
            if err.code in (301, 302, 303, 307, 308):
                loc = err.headers.get("Location") if err.headers else None
                err.close()
                if not loc:
                    raise
                nxt_url = urllib.parse.urljoin(cur_url, loc.strip())
                nxt_origin = _url_origin(nxt_url)
                if nxt_origin != auth_origin or (auth_origin[0] == "https" and nxt_origin[0] != "https"):
                    same_auth = False
                cur_url = nxt_url
                continue
            raise
    raise urllib.error.URLError(f"Exceeded max redirects ({_MAX_REDIRECTS}) for {url!r}")


def _read_http_error(err: urllib.error.HTTPError, url: str) -> str:
    """Read a bounded error body, always close the error stream, and format an actionable message."""
    detail = ""
    try:
        raw = err.read(4096)
        if raw:
            detail = raw.decode("utf-8", errors="replace").strip()[:300]
    except Exception:
        pass
    finally:
        try:
            err.close()
        except Exception:
            pass
    msg = f"HTTP {err.code} from {url}"
    return f"{msg}: {detail}" if detail else msg


def _discover_model(base_url: str, api_key: str | None, timeout: int) -> str:
    models_url = f"{base_url}/v1/models"
    try:
        resp = _open_safe(
            models_url, method="GET", data=None, api_key=api_key, timeout=timeout, accept="application/json"
        )
    except urllib.error.HTTPError as err:
        raise RuntimeError(_read_http_error(err, models_url)) from err
    try:
        data = json.loads(resp.read().decode("utf-8"))
    finally:
        resp.close()
    models = data.get("data") or []
    if not models or not isinstance(models[0], dict) or not models[0].get("id"):
        raise RuntimeError(f"No served model returned by {models_url}")
    return str(models[0]["id"])


def _build_prompt(target_tokens: int) -> str:
    seed = (
        "The cache coherence protocol tracks shared memory lines across cores and validates "
        "deterministic state transitions under concurrent load. "
    )
    reps = max(1, (int(target_tokens) + 17) // 18)
    body = (seed * reps).strip()
    return f"{body}\n\nSummarize the key invariant above in one concise paragraph."


def _run_stream_once(
    base_url: str,
    endpoint_path: str,
    payload: dict[str, Any],
    *,
    api_key: str | None,
    timeout: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    saw_done = False
    saw_finish_reason = False
    url = f"{base_url}{endpoint_path}"
    resp = _open_safe(
        url,
        method="POST",
        data=json.dumps(payload).encode("utf-8"),
        api_key=api_key,
        timeout=timeout,
        accept="text/event-stream",
    )

    def _dispatch_sse(ev_name: str, data_lines: list[str]) -> bool:
        nonlocal first_tok_t, usage, saw_done, saw_finish_reason
        if ev_name == "error":
            detail = "\n".join(data_lines).strip()[:300]
            raise RuntimeError(f"Stream error event from {url}: {detail or 'error'}")
        if not data_lines:
            return False
        body = "\n".join(data_lines).strip()
        if body == "[DONE]":
            saw_done = True
            return True
        event = json.loads(body)
        if isinstance(event, dict) and event.get("error") is not None:
            raise RuntimeError(f"Stream error from {url}: {str(event['error'])[:300]}")
        if not isinstance(event, dict):
            return False
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        choices = event.get("choices") or []
        if choices and isinstance(choices[0], dict):
            raw_fr = choices[0].get("finish_reason")
            if raw_fr is not None:
                if str(raw_fr).strip().lower() in _FAILURE_FINISH_REASONS:
                    raise RuntimeError(f"Stream terminated with failure finish_reason={raw_fr!r} from {url}")
                saw_finish_reason = True
            delta = choices[0].get("delta") or {}
            piece = (
                choices[0].get("text")
                or delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("reasoning")
                or ""
            )
            if piece:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                text_parts.append(str(piece))
        return False

    try:
        ev_name = ""
        data_lines: list[str] = []
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                done = _dispatch_sse(ev_name, data_lines)
                ev_name = ""
                data_lines = []
                if done:
                    break
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                ev_name = line[6:].strip().lower()
            elif line.startswith("data:"):
                val = line[5:]
                data_lines.append(val[1:] if val.startswith(" ") else val)
        if not saw_done and (ev_name or data_lines):
            _dispatch_sse(ev_name, data_lines)
    finally:
        resp.close()

    if not saw_done and not saw_finish_reason:
        raise RuntimeError(f"Incomplete stream from {url}: ended without [DONE] or finish_reason")

    t1 = time.perf_counter()
    total_s = max(t1 - t0, 1e-6)
    ttft_s = max((first_tok_t - t0) if first_tok_t is not None else total_s, 1e-6)
    raw_pt = usage.get("prompt_tokens")
    raw_ct = usage.get("completion_tokens")
    prompt_toks = int(raw_pt) if isinstance(raw_pt, int) and raw_pt > 0 else None
    comp_toks = int(raw_ct) if isinstance(raw_ct, int) and raw_ct > 0 else None
    prompt_tok_s = round(prompt_toks / ttft_s, 1) if prompt_toks is not None else None
    if comp_toks is not None and comp_toks > 1 and first_tok_t is not None:
        decode_s = max(t1 - first_tok_t, 1e-6)
        decode_tok_s: float | None = round((comp_toks - 1) / decode_s, 1)
    else:
        decode_tok_s = None
    output_text = "".join(text_parts).strip()
    if not output_text:
        raise RuntimeError("Server returned an empty completion stream")
    return {
        "endpoint": endpoint_path,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "total_ms": round(total_s * 1000.0, 1),
        "prompt_tok_s": prompt_tok_s,
        "decode_tok_s": decode_tok_s,
        "preview": output_text[:80],
    }


def _run_stream_request(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    api_key: str | None,
    timeout: int,
    endpoint: str = "auto",
) -> dict[str, Any]:
    chat_payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    comp_payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if endpoint == "completions":
        try:
            return _run_stream_once(base_url, "/v1/completions", comp_payload, api_key=api_key, timeout=timeout)
        except urllib.error.HTTPError as err:
            raise RuntimeError(_read_http_error(err, f"{base_url}/v1/completions")) from err
    try:
        return _run_stream_once(base_url, "/v1/chat/completions", chat_payload, api_key=api_key, timeout=timeout)
    except urllib.error.HTTPError as err:
        msg = _read_http_error(err, f"{base_url}/v1/chat/completions")
        if endpoint == "auto" and int(err.code) == 400:
            try:
                return _run_stream_once(base_url, "/v1/completions", comp_payload, api_key=api_key, timeout=timeout)
            except urllib.error.HTTPError as comp_err:
                raise RuntimeError(_read_http_error(comp_err, f"{base_url}/v1/completions")) from comp_err
        raise RuntimeError(msg) from err


def _parse_prompt_lengths(raw: str) -> list[int]:
    out: list[int] = []
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        if not s.isdigit() or int(s) < 16 or int(s) > 131072:
            raise CliUsageError(f"invalid --prompt-tokens entry {s!r}: expected integer in [16, 131072]")
        out.append(int(s))
    if not out:
        raise CliUsageError("--prompt-tokens must contain at least one length")
    return out


def _cmd_bench(args: argparse.Namespace) -> int:
    base_url, is_local = _validate_base_url(str(args.url))
    lengths = _parse_prompt_lengths(str(args.prompt_tokens))
    if int(args.max_tokens) < 4 or int(args.max_tokens) > 4096:
        raise CliUsageError(f"--max-tokens must be in [4, 4096], got {args.max_tokens}")
    if int(args.timeout) < 5:
        raise CliUsageError(f"--timeout must be >= 5 seconds, got {args.timeout}")

    model = str(args.model).strip() if args.model else _discover_model(base_url, args.api_key, int(args.timeout))
    eff_endpoint = str(args.endpoint)
    for _ in range(max(0, int(args.warmup))):
        warm = _run_stream_request(
            base_url,
            model,
            _build_prompt(64),
            max_tokens=16,
            api_key=args.api_key,
            timeout=int(args.timeout),
            endpoint=eff_endpoint,
        )
        if eff_endpoint == "auto" and warm["endpoint"] == "/v1/completions":
            eff_endpoint = "completions"

    runs: list[dict[str, Any]] = []
    for target_len in lengths:
        res = _run_stream_request(
            base_url,
            model,
            _build_prompt(target_len),
            max_tokens=int(args.max_tokens),
            api_key=args.api_key,
            timeout=int(args.timeout),
            endpoint=eff_endpoint,
        )
        res["target_prompt_tokens"] = target_len
        runs.append(res)

    hw = detect_hardware(platform_override="auto") if is_local else None
    payload: dict[str, Any] = {"ok": True, "url": base_url, "model": model, "runs": runs}
    if hw is not None:
        payload["hardware"] = {
            "platform": hw["platform"],
            "device": hw.get("gpu_name") or hw.get("chip"),
            "vram_gib": hw.get("vram_gib"),
            "ram_gib": hw.get("host_ram_gib") or hw.get("ram_gib"),
            "sm": hw.get("sm"),
        }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"UTQ Endpoint Smoke Benchmark — {model} ({base_url})")
        if hw is not None:
            dev = hw.get("gpu_name") or hw.get("chip")
            print(f"Hardware: {dev} ({hw.get('sm') or hw['platform']})")
        print(f"  {'Prompt':>8} {'Gen':>6} {'TTFT':>9} {'Prefill':>12} {'Decode':>12}")
        for r in runs:
            pt_s = str(r["prompt_tokens"]) if r["prompt_tokens"] is not None else "n/a"
            ct_s = str(r["completion_tokens"]) if r["completion_tokens"] is not None else "n/a"
            pf_s = f"{r['prompt_tok_s']:.1f}/s" if r["prompt_tok_s"] is not None else "n/a"
            dc_s = f"{r['decode_tok_s']:.1f}/s" if r["decode_tok_s"] is not None else "n/a"
            print(f"  {pt_s:>8s} {ct_s:>6s} {r['ttft_ms']:>7.1f}ms {pf_s:>12s} {dc_s:>12s}")
    return 0


def register_bench_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "bench",
        allow_abbrev=False,
        help="Run a quick streaming TTFT, prefill, and decode smoke benchmark against a running server",
        description=(
            "Send streaming OpenAI-compatible completion requests to a running UTQ server "
            "(vLLM, oMLX, or MLX) and report TTFT, prefill throughput, and decode throughput."
        ),
        epilog=(
            "Examples:\n"
            "  utq bench --url http://127.0.0.1:8000\n"
            "  utq bench --url http://127.0.0.1:8000 --prompt-tokens 256,2048,8192 --max-tokens 64 --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Server base URL (https:// or loopback http://)")
    p.add_argument("--model", default=None, help="Served model ID (auto-discovered from /v1/models if omitted)")
    p.add_argument(
        "--endpoint",
        choices=("auto", "chat", "completions"),
        default="auto",
        help="API endpoint (auto tries /v1/chat/completions and falls back to /v1/completions on HTTP 400)",
    )
    p.add_argument("--prompt-tokens", default="256,2048", help="Comma-separated approximate prompt lengths")
    p.add_argument("--max-tokens", type=int, default=64, help="Max generated tokens per prompt (default: 64)")
    p.add_argument("--warmup", type=int, default=1, help="Warmup requests before timing (default: 1)")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p.add_argument("--timeout", type=int, default=180, help="Per-request HTTP timeout in seconds (default: 180)")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON receipt")
    add_global_flags(p)
    p.set_defaults(func=_cmd_bench)
