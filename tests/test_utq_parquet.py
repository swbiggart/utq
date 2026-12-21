# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only unit and crafted-boundary robustness tests for `utq.calibrate._parquet`."""
from __future__ import annotations

import gzip
import http.server
import io
import pathlib
import re
import struct
import sys
import threading
import time
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq.calibrate import _parquet as pq  # noqa: E402


def _uvarint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _zz(n: int) -> bytes:
    return _uvarint((n << 1) ^ (n >> 63))


def _struct(fields: list[tuple[int, int, bytes]]) -> bytes:
    out, prev = bytearray(), 0
    for fid, ftype, val in fields:
        delta = fid - prev
        out += bytes([(delta << 4) | ftype]) if 0 < delta <= 15 else (bytes([ftype]) + _zz(fid))
        out += val
        prev = fid
    out.append(0)
    return bytes(out)


def _tbin(b: bytes) -> bytes:
    return _uvarint(len(b)) + b


def _tlist(etype: int, items: list[bytes]) -> bytes:
    n = len(items)
    hdr = bytes([(n << 4) | etype]) if n < 15 else (bytes([0xF0 | etype]) + _uvarint(n))
    return hdr + b"".join(items)


def _pstr(s: bytes) -> bytes:
    return struct.pack("<I", len(s)) + s


def _compress(codec: int, raw: bytes) -> bytes:
    if codec == 0:
        return raw
    if codec == 1:
        n = len(raw)
        if n == 0:
            return b"\x00"
        hdr = bytes([(n - 1) << 2]) if n <= 60 else (b"\xf4" + struct.pack("<H", n - 1))
        return _uvarint(n) + hdr + raw
    return gzip.compress(raw)


def _build_parquet(
    *,
    codec: int = 0,
    v2: bool = False,
    dictionary: bool = False,
    optional: bool = False,
    extra_comp_bytes: int = 0,
    rg_extra_vals: int = 0,
    bad_utf8: bool = False,
    nested_shadow: bool = False,
    extra_meta_field: tuple[int, int, bytes] | None = None,
    custom_chunk: bytes | None = None,
    custom_n_vals: int | None = None,
    n_row_groups: int = 1,
) -> bytes:
    if custom_chunk is not None:
        chunks = [custom_chunk]
        rg_n_vals = custom_n_vals if custom_n_vals is not None else 1
        chunk_uncomp = len(custom_chunk)
        has_dict = False
        dict_prefix_len = 0
    else:
        chunks = []
        has_dict = dictionary
        dict_prefix_len = 0
        chunk_uncomp = 0
        rg_n_vals = (3 if optional else 2) + rg_extra_vals
        for rg_i in range(n_row_groups):
            w0 = (f"row{rg_i}_" + "a" * 32).encode("utf-8")
            w1 = (b"\xff" * 8) if bad_utf8 else (f"row{rg_i}_" + "b" * 32).encode("utf-8")
            words = _pstr(w0) + _pstr(w1)
            prefix = b""
            dict_uncomp_delta = 0
            if dictionary:
                comp_dict = _compress(codec, words)
                d_hdr = _struct([(1, 5, _zz(2)), (2, 5, _zz(len(words))), (3, 5, _zz(len(comp_dict))), (7, 12, _struct([(1, 5, _zz(2)), (2, 5, _zz(0))]))])
                prefix = d_hdr + comp_dict
                dict_prefix_len = len(prefix)
                dict_uncomp_delta = len(words) - len(comp_dict)
            vals = b"\x01\x03\x02" if dictionary else words
            n_page = 3 if optional else 2
            enc = 8 if dictionary else 0
            levels = b"\x03\x05" if optional else b""
            if v2:
                dph = _struct([
                    (1, 5, _zz(n_page)), (2, 5, _zz(int(optional))), (3, 5, _zz(n_page)),
                    (4, 5, _zz(enc)), (5, 5, _zz(len(levels))), (6, 5, _zz(0)), (7, 1, b""),
                ])
                comp_body = levels + _compress(codec, vals)
                raw_body = levels + vals
                ph_fid = 8
            else:
                dph = _struct([(1, 5, _zz(n_page)), (2, 5, _zz(enc)), (3, 5, _zz(3)), (4, 5, _zz(3))])
                raw_body = (_pstr(levels) if levels else b"") + vals
                comp_body = _compress(codec, raw_body)
                ph_fid = 5
            ph = _struct([
                (1, 5, _zz(3 if v2 else 0)),
                (2, 5, _zz(len(raw_body))),
                (3, 5, _zz(len(comp_body) + extra_comp_bytes)),
                (ph_fid, 12, dph),
            ])
            chunks.append(prefix + ph + comp_body)
            chunk_uncomp = len(ph) + len(raw_body) + (len(prefix) + dict_uncomp_delta if dictionary else 0)

    schema_items = [_struct([(4, 8, _tbin(b"schema")), (5, 5, _zz(2 if nested_shadow else 1))])]
    if nested_shadow:
        schema_items.append(_struct([(3, 5, _zz(1)), (4, 8, _tbin(b"meta")), (5, 5, _zz(1))]))
        schema_items.append(_struct([(1, 5, _zz(6)), (3, 5, _zz(1)), (4, 8, _tbin(b"text")), (6, 5, _zz(0))]))
    schema_items.append(_struct([(1, 5, _zz(6)), (3, 5, _zz(int(optional))), (4, 8, _tbin(b"text")), (6, 5, _zz(0))]))
    schema = _tlist(12, schema_items)

    rg_structs: list[bytes] = []
    offset = 4
    for ch in chunks:
        cm_fields = [
            (1, 5, _zz(6)),
            (2, 9, _tlist(5, [_zz(0), _zz(3), _zz(8)])),
            (3, 9, _tlist(8, [_tbin(b"text")])),
            (4, 5, _zz(codec)),
            (5, 6, _zz(rg_n_vals)),
            (6, 6, _zz(chunk_uncomp)),
            (7, 6, _zz(len(ch))),
            (9, 6, _zz(offset + dict_prefix_len)),
        ]
        if has_dict:
            cm_fields.append((11, 6, _zz(offset)))
        cm = _struct(cm_fields)
        col_chunk = _struct([(2, 6, _zz(0)), (3, 12, cm)])
        rg_structs.append(_struct([(1, 9, _tlist(12, [col_chunk])), (2, 6, _zz(chunk_uncomp)), (3, 6, _zz(rg_n_vals))]))
        offset += len(ch)

    footer_fields = [
        (1, 5, _zz(1)),
        (2, 9, schema),
        (3, 6, _zz(rg_n_vals * len(chunks))),
        (4, 9, _tlist(12, rg_structs)),
    ]
    if extra_meta_field is not None:
        footer_fields.append(extra_meta_field)
    footer = _struct(footer_fields)
    return b"PAR1" + b"".join(chunks) + footer + struct.pack("<I", len(footer)) + b"PAR1"


class _FakeResp:
    def __init__(self, body: bytes, headers: dict[str, str], status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.headers = headers
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *_a: Any) -> bool:
        return False


def _read_blob(blob: bytes, *, limit: int | None = None, ignore_range: bool = False) -> tuple[list[str], list[tuple[str, str | None]]]:
    reqs: list[tuple[str, str | None]] = []

    def _fake_urlopen(req: Any, timeout: Any = None) -> _FakeResp:
        del timeout
        method = req.get_method()
        rng = req.get_header("Range")
        reqs.append((method, rng))
        if method == "HEAD":
            return _FakeResp(b"", {"Content-Length": str(len(blob))}, 200)
        if rng and not ignore_range:
            m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
            assert m is not None
            a, b = int(m.group(1)), int(m.group(2))
            part = blob[a : b + 1]
            return _FakeResp(part, {"Content-Length": str(len(part))}, 206)
        return _FakeResp(blob, {"Content-Length": str(len(blob))}, 200)

    out: list[str] = []
    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        for s in pq._iter_parquet_text_column("https://offline.invalid/data.parquet"):
            out.append(s)
            if limit is not None and len(out) >= limit:
                break
    return out, reqs


class TestParquetReaderAndHardening(unittest.TestCase):
    def test_valid_24_matrix_nested_shadow_and_early_stop(self) -> None:
        exp = ["row0_" + "a" * 32, "row0_" + "b" * 32]
        for codec in (0, 1, 2):
            for v2 in (False, True):
                for dictionary in (False, True):
                    for optional in (False, True):
                        blob = _build_parquet(codec=codec, v2=v2, dictionary=dictionary, optional=optional)
                        got, _ = _read_blob(blob)
                        self.assertEqual(got, exp, f"codec={codec} v2={v2} dict={dictionary} opt={optional}")

        # Nested optional struct field named "text" must NOT shadow top-level required "text" column.
        nested_blob = _build_parquet(codec=1, v2=False, dictionary=False, optional=False, nested_shadow=True)
        got_nested, _ = _read_blob(nested_blob)
        self.assertEqual(got_nested, exp)

        # Multi-row-group early stop must not fetch later row groups.
        multi_blob = _build_parquet(codec=1, n_row_groups=4)
        got_early, reqs = _read_blob(multi_blob, limit=2)
        self.assertEqual(got_early, exp)
        self.assertEqual(len(reqs), 4)  # HEAD + tail + footer + RG0 only

    def test_thrift_bool_collections_consume_bytes_and_reject_huge_counts(self) -> None:
        # Valid list<bool> [True, False, True] and map<bool,bool> {True: False} consume 1 byte per bool element.
        valid_list = bytes([(3 << 4) | 2, 1, 0, 1])
        vals, pos = pq._thrift_parse_val(valid_list, 0, 9)
        self.assertEqual((vals, pos), ([True, False, True], 4))

        valid_map = _uvarint(1) + bytes([(2 << 4) | 2, 1, 0])
        mval, mpos = pq._thrift_parse_val(valid_map, 0, 11)
        self.assertEqual((mval, mpos), ({True: False}, 4))

        # Crafted huge bool list / map counts must fail immediately (zero hang).
        huge_map = _build_parquet(extra_meta_field=(99, 11, _uvarint(1 << 62) + bytes([(1 << 4) | 1])))
        huge_list = _build_parquet(extra_meta_field=(99, 9, bytes([0xF0 | 1]) + _uvarint(10**12)))
        for label, bad_blob in (("map_bool_huge", huge_map), ("list_bool_huge", huge_list)):
            t0 = time.monotonic()
            with self.assertRaises(EOFError, msg=label):
                _read_blob(bad_blob)
            self.assertLess(time.monotonic() - t0, 0.5, label)

    def test_crafted_malformed_pages_decompression_bombs_and_utf8(self) -> None:
        # 1. Invalid UTF-8 rejected strictly.
        with self.assertRaises(UnicodeDecodeError):
            _read_blob(_build_parquet(bad_utf8=True))

        # 2. Page declaring 1 extra compressed byte beyond chunk rejected.
        with self.assertRaises(ValueError):
            _read_blob(_build_parquet(extra_comp_bytes=1))

        # 3. Row-group value count mismatch (3 declared, 2 supplied) rejected.
        with self.assertRaises(ValueError):
            _read_blob(_build_parquet(rg_extra_vals=1))

        # 4. Negative compressed_page_size rewind attack rejected immediately.
        neg_hdr = None
        for guess in range(8, 64):
            cand = _struct([
                (1, 5, _zz(2)), (2, 5, _zz(0)), (3, 5, _zz(-guess)),
                (7, 12, _struct([(1, 5, _zz(0)), (2, 5, _zz(0))])),
            ])
            if len(cand) == guess:
                neg_hdr = cand
                break
        assert neg_hdr is not None
        with self.assertRaises(ValueError):
            _read_blob(_build_parquet(custom_chunk=neg_hdr, custom_n_vals=1))

        # 5. bit_width == 0 dictionary page claiming 2**27 values rejected immediately.
        dvals = _pstr(b"A")
        dhdr = _struct([(1, 5, _zz(2)), (2, 5, _zz(len(dvals))), (3, 5, _zz(len(dvals))), (7, 12, _struct([(1, 5, _zz(1)), (2, 5, _zz(0))]))])
        huge_n = 1 << 27
        rle = _uvarint(huge_n << 1) + b"\x01"
        raw = struct.pack("<I", len(rle)) + rle + b"\x00"
        dph = _struct([(1, 5, _zz(huge_n)), (2, 5, _zz(8)), (3, 5, _zz(3)), (4, 5, _zz(3))])
        phdr = _struct([(1, 5, _zz(0)), (2, 5, _zz(len(raw))), (3, 5, _zz(len(raw))), (5, 12, dph)])
        t0 = time.monotonic()
        with self.assertRaises(ValueError):
            _read_blob(_build_parquet(custom_chunk=dhdr + dvals + phdr + raw, custom_n_vals=huge_n))
        self.assertLess(time.monotonic() - t0, 0.5)

        # 6. GZIP bomb (20 MiB zeros compressed, declared uncomp_size=10) rejected without full inflation.
        bomb_gz = gzip.compress(b"\x00" * (20 << 20), compresslevel=9)
        t0 = time.monotonic()
        with self.assertRaises(ValueError):
            pq._decompress_parquet_page(bomb_gz, 2, 10)
        self.assertLess(time.monotonic() - t0, 0.2)

        # 7. Snappy offset 0 and expansion bomb rejected immediately.
        with self.assertRaises(ValueError):
            pq._snappy_decompress(_uvarint(8) + b"\x00a\x01\x00")
        bomb_snappy = _uvarint(10) + b"\x00a" + (bytes([((64 - 1) << 2) | 2]) + b"\x01\x00") * 50000
        t0 = time.monotonic()
        with self.assertRaises(ValueError):
            pq._snappy_decompress(bomb_snappy, expected_len=10)
        self.assertLess(time.monotonic() - t0, 0.1)

        # 8. Truncated footer, bad magic, and HTTP 200 ignoring Range rejected.
        good = _build_parquet(codec=1)
        for bad in (good[:-2], good[:-4] + b"XXXX"):
            with self.assertRaises((ValueError, EOFError)):
                _read_blob(bad)
        with self.assertRaises(RuntimeError):
            _read_blob(good, ignore_range=True)

    def test_head_redirect_preserves_head_never_issues_unranged_get(self) -> None:
        blob = _build_parquet(codec=1, dictionary=True)
        seen: list[tuple[str, str, str | None]] = []

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

            def do_HEAD(self) -> None:
                seen.append(("HEAD", self.path, self.headers.get("Range")))
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "/target.parquet")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()

            def do_GET(self) -> None:
                rng = self.headers.get("Range")
                seen.append(("GET", self.path, rng))
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "/target.parquet")
                    self.end_headers()
                    return
                if not rng:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                    return
                m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
                assert m is not None
                a, b = int(m.group(1)), int(m.group(2))
                part = blob[a : b + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(part)))
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
                self.end_headers()
                self.wfile.write(part)

        srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            got = list(pq._iter_parquet_text_column(f"http://127.0.0.1:{port}/redirect"))
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5)
        self.assertEqual(got, ["row0_" + "a" * 32, "row0_" + "b" * 32])
        self.assertIn(("HEAD", "/redirect", None), seen)
        self.assertIn(("HEAD", "/target.parquet", None), seen)
        unranged_gets = [r for r in seen if r[0] == "GET" and r[2] is None]
        self.assertEqual(unranged_gets, [], f"Unexpected un-ranged GET after HEAD redirect: {seen}")


if __name__ == "__main__":
    unittest.main()
