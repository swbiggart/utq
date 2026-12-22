# SPDX-License-Identifier: Apache-2.0
"""Hardened coalesced HTTP `Range` and local shard reader with manual redirect & Bearer-strip safety."""
from __future__ import annotations

import concurrent.futures
import datetime
import email.utils
import http.client
import json
import math
import os
import pathlib
import random
import re
import shutil
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Sequence

from .._core.env import env_int, env_str
from .._core.paths import read_safetensors_header, require_safe_rel_path
from ..pack import is_pinned_commit_sha, is_valid_hf_repo_id, validate_safe_shard_filename
from ._http_keepalive import close_thread_keepalive_conns, open_http_once

_COALESCE_GAP_BYTES = 262144
_STREAM_CHUNK = 4 * 1024 * 1024
_MAX_REDIRECTS = 5
_MAX_HTTP200_FALLBACK = 64 * 1024 * 1024
_MAX_HTTP_ATTEMPTS = 6
_MAX_RETRY_SLEEP_SEC = 30.0
_RANGE_MAX_WORKERS = 16
_RETRYABLE_HTTP_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
_CDN_EXPIRED_HTTP_CODES = frozenset({403, 410})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_CONTENT_RANGE_RX = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    """Compute bounded exponential backoff (honoring numeric or HTTP-date `Retry-After`)."""
    if isinstance(exc, urllib.error.HTTPError) and exc.headers is not None:
        raw_ra = exc.headers.get("Retry-After")
        if raw_ra:
            s_ra = str(raw_ra).strip()
            try:
                ra = float(s_ra)
                if math.isfinite(ra) and ra >= 0.0:
                    return min(ra, _MAX_RETRY_SLEEP_SEC)
            except ValueError:
                try:
                    dt = email.utils.parsedate_to_datetime(s_ra)
                    if dt is not None:
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=datetime.timezone.utc)
                        delta = (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
                        if math.isfinite(delta) and delta >= 0.0:
                            return min(delta, _MAX_RETRY_SLEEP_SEC)
                except Exception:
                    pass
    base = min(0.25 * (2**attempt), _MAX_RETRY_SLEEP_SEC)
    return base + random.uniform(0.0, min(0.25, base * 0.25))


def _close_http_error(exc: Exception) -> None:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            exc.close()
        except Exception:
            pass


class RemoteShardChangedError(IOError):
    """Raised when a remote shard validator/ETag changes mid-read or across CDN refresh."""


def _redact_url_for_error(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    netloc = p.netloc.rsplit("@", 1)[-1]
    return urllib.parse.urlunsplit((p.scheme, netloc, p.path, "", ""))


def _extract_strong_etag(headers: Any) -> str | None:
    if headers is None:
        return None
    raw = headers.get("X-Linked-Etag") or headers.get("ETag")
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or s[:2].lower() == "w/":
        return None
    tag = s.strip('"').strip()
    if not tag:
        return None
    return tag.lower() if len(tag) == 64 and all(c in "0123456789abcdefABCDEF" for c in tag) else tag


def _is_retryable_exc(exc: Exception) -> bool:
    if isinstance(exc, RemoteShardChangedError):
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code) in _RETRYABLE_HTTP_CODES
    return isinstance(exc, (urllib.error.URLError, TimeoutError, IOError, http.client.HTTPException, ConnectionError))


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _url_origin(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlsplit(url)
    scheme, host = (parsed.scheme or "").lower(), (parsed.hostname or "").lower()
    safe_url = _redact_url_for_error(url)
    if scheme not in ("https", "http"):
        raise ValueError(f"Unsupported URL scheme {scheme!r} in {safe_url!r} (only https:// or loopback http://)")
    if not host:
        raise ValueError(f"URL missing host: {safe_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Refusing URL with embedded credentials: {safe_url!r}")
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise ValueError(f"Refusing cleartext http:// to non-loopback host {host!r}")
    return scheme, host, int(parsed.port if parsed.port is not None else (443 if scheme == "https" else 80))


def _open_with_safe_redirects(
    url: str,
    *,
    byte_range: tuple[int, int],
    auth_token: str | None,
    auth_origin: tuple[str, str, int] | None,
    timeout: int = 120,
) -> tuple[Any, str, bool]:
    """Open URL with manual bounded redirect following, stripping Authorization on any origin change."""
    cur_url = url
    cur_origin = _url_origin(cur_url)
    same_auth = auth_origin is not None and cur_origin == auth_origin

    for _hop in range(_MAX_REDIRECTS + 1):
        try:
            resp = open_http_once(
                cur_url,
                cur_origin,
                byte_range=byte_range,
                auth_token=auth_token,
                same_auth=same_auth,
                timeout=timeout,
                fallback_opener=_NO_REDIRECT_OPENER,
            )
            return resp, cur_url, same_auth
        except urllib.error.HTTPError as err:
            if err.code in (301, 302, 303, 307, 308):
                loc = err.headers.get("Location")
                _close_http_error(err)
                if not loc:
                    raise
                nxt_url = urllib.parse.urljoin(cur_url, loc.strip())
                nxt_origin = _url_origin(nxt_url)
                if auth_origin is None or nxt_origin != auth_origin:
                    same_auth = False
                elif auth_origin[0] == "https" and nxt_origin[0] != "https":
                    same_auth = False
                cur_url = nxt_url
                cur_origin = nxt_origin
                continue
            raise
    raise urllib.error.URLError(f"Exceeded max redirects ({_MAX_REDIRECTS}) fetching {_redact_url_for_error(url)!r}")


class _RangeShardSource:
    """Reads safetensors headers and coalesced byte ranges from a local file or HTTP URL."""

    def __init__(
        self,
        *,
        local_path: pathlib.Path | None = None,
        url: str | None = None,
        auth_token: str | None = None,
        strict_partial: bool = False,
    ) -> None:
        self.local_path = local_path
        self.url = url
        self._auth_token = auth_token
        self._auth_origin: tuple[str, str, int] | None = _url_origin(url) if url is not None else None
        self._resolved_url: str | None = None
        self._same_host_as_auth = True
        self._strict_partial = bool(strict_partial)
        self._hdr: dict[str, Any] | None = None
        self._data_start: int = 0
        self.last_etag: str | None = None
        self._pinned_validator: str | None = None
        self._unvalidated_gen: int | None = None
        self._unvalidated_url: str | None = None
        self.remote_total_bytes: int | None = None
        self._verified_buf: bytes | None = None
        self.bytes_fetched: int = 0
        self.http_requests: int = 0
        self._resolve_gen: int = 0
        self._lock = threading.Lock()

    def _pin_validator_locked(self, validator: str) -> None:
        self._pinned_validator = validator
        if len(validator) == 64 and all(c in "0123456789abcdef" for c in validator):
            self.last_etag = validator

    def _check_and_pin_validator_locked(
        self, validator: str | None, *, resolve_gen: int, final_url: str, accepts_data: bool
    ) -> None:
        safe_url = _redact_url_for_error(final_url)
        if self._unvalidated_gen is not None:
            if (
                validator is not None or resolve_gen != self._unvalidated_gen
                or self._resolve_gen != self._unvalidated_gen or final_url != self._unvalidated_url
            ):
                raise RemoteShardChangedError(
                    f"Remote shard changed or redirected without strong ETag after data for {safe_url}"
                )
            return
        if self._pinned_validator is not None:
            if validator is None or validator != self._pinned_validator:
                raise RemoteShardChangedError(
                    f"Remote shard validator changed ({validator!r} != {self._pinned_validator!r}) for {safe_url}"
                )
            return
        if resolve_gen != self._resolve_gen:
            raise RemoteShardChangedError(
                f"Remote shard URL refreshed across unvalidated gen ({resolve_gen} != {self._resolve_gen}) {safe_url}"
            )
        if validator is not None:
            self._pin_validator_locked(validator)
        elif accepts_data:
            self._unvalidated_gen, self._unvalidated_url = resolve_gen, final_url

    def set_verified_buffer(self, data: bytes) -> None:
        """Pin subsequent reads to a SHA-verified buffer and confirm its header matches any prior cached header."""
        if len(data) < 16:
            raise ValueError(f"Verified shard buffer too small ({len(data)} bytes)")
        (hlen,) = struct.unpack("<Q", data[:8])
        if hlen <= 0 or 8 + hlen > len(data):
            raise ValueError(f"Invalid header length {hlen} in verified shard buffer ({len(data)} bytes)")
        buf_hdr = json.loads(data[8 : 8 + hlen].decode("utf-8"))
        buf_dstart = 8 + hlen
        if self._hdr is not None and (buf_hdr != self._hdr or buf_dstart != self._data_start):
            raise ValueError("Remote safetensors header disagrees with SHA-verified shard bytes")
        self._hdr = buf_hdr
        self._data_start = buf_dstart
        self._verified_buf = data
        self.remote_total_bytes = len(data)

    def _resolve_state(self) -> tuple[str, bool, int]:
        while True:
            with self._lock:
                if self._resolved_url is not None:
                    return self._resolved_url, self._same_host_as_auth, self._resolve_gen
                assert self.url is not None
                url_to_open = self.url
                start_gen = self._resolve_gen
            last_err: Exception | None = None
            resolved: tuple[str, bool] | None = None
            for attempt in range(_MAX_HTTP_ATTEMPTS):
                try:
                    resp, final_url, same_auth = _open_with_safe_redirects(
                        url_to_open,
                        byte_range=(0, 0),
                        auth_token=self._auth_token,
                        auth_origin=self._auth_origin,
                        timeout=60,
                    )
                    try:
                        resp.read(1)
                        val = _extract_strong_etag(getattr(resp, "headers", None))
                    finally:
                        resp.close()
                    resolved = (final_url, same_auth, val)
                    break
                except Exception as exc:
                    if not _is_retryable_exc(exc) or attempt + 1 >= _MAX_HTTP_ATTEMPTS:
                        raise
                    delay = _retry_delay_seconds(exc, attempt)
                    _close_http_error(exc)
                    last_err = exc
                    time.sleep(delay)
            if resolved is None:
                assert last_err is not None
                raise last_err
            final_url, same_auth, val = resolved
            with self._lock:
                if self._resolved_url is not None:
                    return self._resolved_url, self._same_host_as_auth, self._resolve_gen
                if self._resolve_gen != start_gen:
                    # Generation advanced while cache remained empty; retry under the new generation.
                    continue
                self._check_and_pin_validator_locked(
                    val, resolve_gen=start_gen, final_url=final_url, accepts_data=False
                )
                self._resolved_url = final_url
                self._same_host_as_auth = same_auth
                return final_url, same_auth, start_gen

    def _resolve_once(self) -> str:
        return self._resolve_state()[0]

    def _get_target_and_auth(self) -> tuple[str, bool, int]:
        return self._resolve_state()

    def read_range(self, start: int, length: int) -> bytes:
        if start < 0 or length < 0:
            raise ValueError(f"Invalid byte range start={start}, length={length}")
        if length == 0:
            return b""
        if self._verified_buf is not None:
            if start + length > len(self._verified_buf):
                raise IOError(
                    f"Verified buffer range out of bounds: {start}+{length} > {len(self._verified_buf)}"
                )
            return self._verified_buf[start : start + length]
        if self.local_path is not None:
            with self.local_path.open("rb") as f:
                f.seek(start)
                data = f.read(length)
            if len(data) != length:
                raise IOError(f"Short local read from {self.local_path}: got {len(data)}, expected {length}")
            with self._lock:
                self.bytes_fetched += length
            return data

        target, same_auth_cur, resolve_gen = self._get_target_and_auth()
        last_err: Exception | None = None
        req_end = start + length - 1
        cdn_re_resolved = False
        for attempt in range(_MAX_HTTP_ATTEMPTS):
            try:
                with self._lock:
                    self.http_requests += 1
                resp, final_url, same_auth = _open_with_safe_redirects(
                    target,
                    byte_range=(start, req_end),
                    auth_token=self._auth_token if same_auth_cur else None,
                    auth_origin=self._auth_origin if same_auth_cur else None,
                    timeout=120,
                )
                req_gen = resolve_gen
                safe_url = _redact_url_for_error(final_url)
                try:
                    val = _extract_strong_etag(getattr(resp, "headers", None))
                    with self._lock:
                        self._check_and_pin_validator_locked(
                            val, resolve_gen=req_gen, final_url=final_url, accepts_data=True
                        )
                        if self._resolve_gen == req_gen:
                            self._resolved_url = final_url
                            self._same_host_as_auth = same_auth_cur and same_auth
                            same_auth_cur = self._same_host_as_auth
                        elif self._resolved_url is not None:
                            target = self._resolved_url
                            same_auth_cur = self._same_host_as_auth
                            resolve_gen = self._resolve_gen
                    status = int(getattr(resp, "status", 200))
                    if status == 206:
                        cr = resp.headers.get("Content-Range") or ""
                        m = _CONTENT_RANGE_RX.match(cr.strip())
                        if m is None:
                            raise IOError(f"HTTP 206 missing/invalid Content-Range {cr!r} from {safe_url}")
                        r_s, r_e, r_tot = int(m.group(1)), int(m.group(2)), m.group(3)
                        if r_tot == "*":
                            raise IOError(f"HTTP 206 unknown Content-Range total '*' rejected for {safe_url}")
                        tot_int = int(r_tot)
                        if r_s != start or r_e != req_end or r_e >= tot_int:
                            raise IOError(f"HTTP 206 Content-Range mismatch: got {cr!r}, expected {start}-{req_end}")
                        with self._lock:
                            if self.remote_total_bytes is not None and self.remote_total_bytes != tot_int:
                                raise IOError(
                                    f"HTTP 206 Content-Range total changed ({tot_int} != {self.remote_total_bytes})"
                                )
                            self.remote_total_bytes = tot_int
                        data = resp.read(length + 1)
                        if len(data) != length:
                            raise IOError(f"HTTP 206 byte length mismatch ({len(data)} != {length}) from {safe_url}")
                    elif status == 200:
                        if self._strict_partial:
                            raise IOError(
                                f"Server returned HTTP 200 instead of 206 Partial Content for {safe_url}; "
                                "refusing full-shard fallback in strict Range mode"
                            )
                        cl_raw = resp.headers.get("Content-Length")
                        if cl_raw is None or not str(cl_raw).strip().isdigit():
                            raise IOError(f"HTTP 200 fallback without valid Content-Length rejected for {safe_url}")
                        cl = int(str(cl_raw).strip())
                        if cl > _MAX_HTTP200_FALLBACK or start + length > cl:
                            raise IOError(
                                f"Server ignored Range header (HTTP 200, Content-Length={cl}); "
                                f"refusing unbounded download for {safe_url}"
                            )
                        with self._lock:
                            if self.remote_total_bytes is not None and self.remote_total_bytes != cl:
                                raise IOError(f"HTTP 200 Content-Length changed ({cl} != {self.remote_total_bytes})")
                            self.remote_total_bytes = cl
                        body = resp.read(cl + 1)
                        if len(body) != cl:
                            raise IOError(f"Short HTTP 200 body ({len(body)} != {cl}) from {safe_url}")
                        data = body[start : start + length]
                    else:
                        raise IOError(f"Unexpected HTTP status {status} for Range request on {safe_url}")
                finally:
                    resp.close()
                with self._lock:
                    self.bytes_fetched += length
                return data
            except urllib.error.HTTPError as exc:
                last_err = exc
                # Presigned CDN redirect URLs can expire during long mixes; re-resolve from origin once.
                if (
                    int(exc.code) in _CDN_EXPIRED_HTTP_CODES
                    and not cdn_re_resolved
                    and self.url is not None
                    and target != self.url
                ):
                    _close_http_error(exc)
                    cdn_re_resolved = True
                    with self._lock:
                        if self._unvalidated_gen is not None:
                            raise RemoteShardChangedError(
                                f"Remote shard CDN URL expired without strong ETag after accepting data "
                                f"for {_redact_url_for_error(target)}"
                            )
                        if self._resolve_gen == resolve_gen and self._resolved_url == target:
                            self._resolve_gen += 1
                            self._resolved_url = None
                            self._same_host_as_auth = True
                    target, same_auth_cur, resolve_gen = self._get_target_and_auth()
                    continue
                if not _is_retryable_exc(exc) or attempt + 1 >= _MAX_HTTP_ATTEMPTS:
                    raise
                delay = _retry_delay_seconds(exc, attempt)
                _close_http_error(exc)
                time.sleep(delay)
            except Exception as exc:
                last_err = exc
                if not _is_retryable_exc(exc) or attempt + 1 >= _MAX_HTTP_ATTEMPTS:
                    raise
                time.sleep(_retry_delay_seconds(exc, attempt))
        assert last_err is not None
        raise last_err

    def read_ranges(
        self,
        spans: Sequence[tuple[int, int]],
        *,
        max_workers: int | None = None,
    ) -> list[bytes]:
        """Fetch multiple `(start, end)` spans in order using concurrent keep-alive workers for remote HTTP."""
        span_list = [(int(s), int(e)) for s, e in spans]
        for s, e in span_list:
            if s < 0 or e < s:
                raise ValueError(f"Invalid byte span ({s}, {e})")
        if not span_list:
            return []
        raw_w = _RANGE_MAX_WORKERS if max_workers is None else int(max_workers)
        if max_workers is None:
            raw_w = env_int("UTQ_RANGE_WORKERS", _RANGE_MAX_WORKERS)
        workers = max(1, min(32, int(raw_w), len(span_list)))
        if self.local_path is not None or self._verified_buf is not None or workers <= 1:
            return [self.read_range(s, e - s) for s, e in span_list]
        self._resolve_once()
        results: list[bytes | None] = [None] * len(span_list)
        stop_evt = threading.Event()
        batches: list[list[tuple[int, int, int]]] = [[] for _ in range(workers)]
        for idx, (s, e) in enumerate(span_list):
            batches[idx % workers].append((idx, s, e))

        def _worker(batch: list[tuple[int, int, int]]) -> None:
            try:
                for idx, s, e in batch:
                    if stop_evt.is_set():
                        return
                    results[idx] = self.read_range(s, e - s)
            except BaseException:
                stop_evt.set()
                raise
            finally:
                close_thread_keepalive_conns()

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker, b) for b in batches if b]
            for fut in futs:
                fut.result()
        return [b if b is not None else b"" for b in results]

    def header(self) -> tuple[dict[str, Any], int]:
        if self._hdr is not None:
            return self._hdr, self._data_start
        if self.local_path is not None:
            hdr, data_start, _ = read_safetensors_header(self.local_path)
            self._hdr, self._data_start = hdr, data_start
            return hdr, data_start

        probe = self.read_range(0, 8)
        (hlen,) = struct.unpack("<Q", probe)
        if hlen <= 0 or hlen > (128 << 20):
            raise ValueError(f"Invalid remote safetensors header length: {hlen}")
        raw_hdr = self.read_range(8, hlen)
        self._hdr = json.loads(raw_hdr.decode("utf-8"))
        self._data_start = 8 + hlen
        return self._hdr, self._data_start

    def read_tensor_bytes(self, key: str) -> bytes:
        hdr, dstart = self.header()
        s0, s1 = int(hdr[key]["data_offsets"][0]), int(hdr[key]["data_offsets"][1])
        return self.read_range(dstart + s0, s1 - s0)

    def stream_full_to(self, dst_path: pathlib.Path, total_bytes: int) -> None:
        if total_bytes <= 0:
            raise ValueError(f"total_bytes must be positive, got {total_bytes}")
        if self.local_path is not None:
            shutil.copyfile(self.local_path, dst_path)
            actual = dst_path.stat().st_size
            if actual != total_bytes:
                raise IOError(f"Local shard size mismatch: {actual} != expected {total_bytes}")
            self.bytes_fetched += actual
            return
        off = 0
        with dst_path.open("wb") as out_f:
            while off < total_bytes:
                chunk = min(_STREAM_CHUNK, total_bytes - off)
                out_f.write(self.read_range(off, chunk))
                if self.remote_total_bytes is not None and self.remote_total_bytes != total_bytes:
                    raise ValueError(
                        f"Remote shard actual HTTP size {self.remote_total_bytes} != expected {total_bytes}"
                    )
                off += chunk
            out_f.flush()
            os.fsync(out_f.fileno())


def _coalesce_spans(spans: list[tuple[int, int]], *, max_gap: int = _COALESCE_GAP_BYTES) -> list[tuple[int, int]]:
    """Coalesce sorted `(start, end)` byte spans separated by `<= max_gap` (default 256 KiB)."""
    if not spans:
        return []
    gap = max(0, int(max_gap))
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _default_hf_shard_url(repo_id: str, revision: str, filename: str) -> str:
    endpoint = (env_str("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    _url_origin(endpoint)
    if not is_valid_hf_repo_id(repo_id):
        raise ValueError(f"Invalid HF repo_id={repo_id!r}")
    if not is_pinned_commit_sha(revision):
        raise ValueError(f"HF source revision must be a pinned 40-char commit SHA, got {revision!r}")
    safe_fn = validate_safe_shard_filename(filename, "hf_shard_url")
    return f"{endpoint}/{repo_id}/resolve/{revision}/{safe_fn}"


def _open_source_shard(
    source_spec: dict[str, Any],
    filename: str,
    *,
    hf_token: str | None = None,
    url_resolver: Callable[[str, str, str], str] | None = None,
    strict_partial: bool = False,
) -> _RangeShardSource:
    safe_fn = validate_safe_shard_filename(filename, "source_shard")
    kind = str(source_spec.get("source_kind", ""))
    if kind == "local":
        base_dir = pathlib.Path(source_spec["local_dir"]).expanduser().resolve()
        cand = require_safe_rel_path(base_dir, safe_fn, "source_shard")
        return _RangeShardSource(local_path=cand, strict_partial=strict_partial)
    if kind != "hf":
        raise ValueError(
            f"Unsupported source_kind={kind!r} for shard fetch (expected 'hf' with pinned SHA or 'local')"
        )
    repo_id = source_spec.get("repo_id")
    if not is_valid_hf_repo_id(repo_id):
        raise ValueError(f"Invalid HF repo_id={repo_id!r}")
    rev = source_spec.get("revision")
    if not is_pinned_commit_sha(rev):
        raise ValueError(f"HF source revision must be a pinned 40-char commit SHA, got {rev!r}")
    fn_url = url_resolver or _default_hf_shard_url
    url = fn_url(str(repo_id), str(rev), safe_fn)
    return _RangeShardSource(url=url, auth_token=hf_token, strict_partial=strict_partial)
