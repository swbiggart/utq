# SPDX-License-Identifier: Apache-2.0
"""Thread-local HTTP/1.1 keep-alive transport for coalesced Range shard reads (stdlib-only)."""
from __future__ import annotations

import http.client
import io
import ssl
import urllib.error
import urllib.parse
import urllib.request
from threading import Lock, local as thread_local
from typing import Any

_TLS_CONNS = thread_local()
_SSL_CTX_LOCK = Lock()
_SSL_CTX: ssl.SSLContext | None = None
_STALE_CONN_EXCS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    BrokenPipeError,
    ConnectionResetError,
    OSError,
)


def _ssl_context() -> ssl.SSLContext:
    global _SSL_CTX
    with _SSL_CTX_LOCK:
        if _SSL_CTX is None:
            _SSL_CTX = ssl.create_default_context()
        return _SSL_CTX


def _uses_proxy_for_origin(origin: tuple[str, str, int]) -> bool:
    scheme, host, _port = origin
    proxies = urllib.request.getproxies()
    if not (proxies.get(scheme) or "").strip():
        return False
    return not urllib.request.proxy_bypass(host)


def _tls_pool() -> dict[tuple[str, str, int], http.client.HTTPConnection]:
    pool = getattr(_TLS_CONNS, "pool", None)
    if pool is None:
        pool = {}
        _TLS_CONNS.pool = pool
    return pool


def close_thread_keepalive_conns() -> None:
    """Close and clear all thread-local HTTP keep-alive connections."""
    pool = getattr(_TLS_CONNS, "pool", None)
    if not pool:
        return
    for conn in list(pool.values()):
        try:
            conn.close()
        except Exception:
            pass
    pool.clear()


def _evict_keepalive_conn(origin: tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
    pool = _tls_pool()
    if pool.get(origin) is conn:
        pool.pop(origin, None)
    try:
        conn.close()
    except Exception:
        pass


def _get_keepalive_conn(origin: tuple[str, str, int], timeout: int) -> tuple[http.client.HTTPConnection, bool]:
    pool = _tls_pool()
    conn = pool.get(origin)
    if conn is not None and conn.sock is not None:
        conn.timeout = timeout
        try:
            conn.sock.settimeout(timeout)
        except Exception:
            _evict_keepalive_conn(origin, conn)
            conn = None
        else:
            return conn, True
    if conn is not None:
        _evict_keepalive_conn(origin, conn)
    scheme, host, port = origin
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=_ssl_context())
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    pool[origin] = conn
    return conn, False


class _KeepAliveResponse:
    """Thin wrapper over `http.client.HTTPResponse` that retains clean keep-alive connections."""

    def __init__(
        self,
        resp: http.client.HTTPResponse,
        conn: http.client.HTTPConnection,
        origin: tuple[str, str, int],
    ) -> None:
        self._resp = resp
        self._conn = conn
        self._origin = origin
        self._closed = False
        self._read_failed = False
        self.status = int(resp.status)
        self.headers = resp.headers

    def read(self, amt: int | None = None) -> bytes:
        try:
            return self._resp.read() if amt is None else self._resp.read(amt)
        except BaseException:
            self._read_failed = True
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        conn_hdr = str(self._resp.getheader("Connection") or "").lower()
        drained = (
            not self._read_failed
            and (self._resp.isclosed() or (not self._resp.chunked and self._resp.length == 0))
        )
        if self._read_failed or self._resp.will_close or "close" in conn_hdr or not drained:
            try:
                self._resp.close()
            finally:
                _evict_keepalive_conn(self._origin, self._conn)


def open_http_once(
    cur_url: str,
    cur_origin: tuple[str, str, int],
    *,
    byte_range: tuple[int, int],
    auth_token: str | None,
    same_auth: bool,
    timeout: int,
    fallback_opener: urllib.request.OpenerDirector,
) -> Any:
    """Issue a single HTTP Range GET with thread-local keep-alive (falling back to urllib when proxied)."""
    if _uses_proxy_for_origin(cur_origin):
        req = urllib.request.Request(cur_url, method="GET")
        req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
        if auth_token and same_auth:
            req.add_header("Authorization", f"Bearer {auth_token}")
        return fallback_opener.open(req, timeout=timeout)
    parsed = urllib.parse.urlsplit(cur_url)
    target_path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    hdrs: dict[str, str] = {
        "Range": f"bytes={byte_range[0]}-{byte_range[1]}",
        "Connection": "keep-alive",
        "Accept-Encoding": "identity",
    }
    if auth_token and same_auth:
        hdrs["Authorization"] = f"Bearer {auth_token}"
    for retry_stale in (True, False):
        conn, reused = _get_keepalive_conn(cur_origin, timeout)
        try:
            conn.request("GET", target_path, headers=hdrs)
            resp = conn.getresponse()
        except _STALE_CONN_EXCS:
            _evict_keepalive_conn(cur_origin, conn)
            if reused and retry_stale:
                continue
            raise
        except Exception:
            _evict_keepalive_conn(cur_origin, conn)
            raise
        status = int(resp.status)
        if status in (200, 206):
            return _KeepAliveResponse(resp, conn, cur_origin)
        resp_hdrs = resp.headers
        reason = resp.reason
        conn_hdr = str(resp.getheader("Connection") or "").lower()
        can_drain = (
            status >= 200
            and not resp.will_close and "close" not in conn_hdr
            and not resp.chunked and resp.length is not None and resp.length <= 65536
        )
        if can_drain:
            try:
                resp.read(65536)
                if not resp.isclosed():
                    _evict_keepalive_conn(cur_origin, conn)
            except Exception:
                _evict_keepalive_conn(cur_origin, conn)
        else:
            try:
                resp.close()
            finally:
                _evict_keepalive_conn(cur_origin, conn)
        raise urllib.error.HTTPError(cur_url, status, reason, resp_hdrs, io.BytesIO(b""))
    parsed = urllib.parse.urlsplit(cur_url)
    safe_url = f"{cur_origin[0]}://{cur_origin[1]}:{cur_origin[2]}{parsed.path or '/'}"
    raise urllib.error.URLError(f"Failed to open HTTP keep-alive connection to {safe_url!r}")


__all__ = ["close_thread_keepalive_conns", "open_http_once"]
