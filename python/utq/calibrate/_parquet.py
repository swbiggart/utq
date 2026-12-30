# SPDX-License-Identifier: Apache-2.0
"""Minimal stdlib-only HTTP-Range Parquet column reader (Thrift Compact + Snappy/Gzip/Plain)."""
from __future__ import annotations

import re
import struct
import urllib.request
import zlib
from typing import Any

_HTTP_UA = "utq-calibrate-hmix/0.1"
_MAX_PAGE_BYTES = 64 * 1024 * 1024
_MAX_PAGE_VALUES = 1_048_576
_MAX_THRIFT_DEPTH = 64
_CONTENT_RANGE_RX = re.compile(r"^bytes\s+\d+-\d+/(\d+)$", re.IGNORECASE)
_STDLIB_URLOPEN = urllib.request.urlopen


class _HeadRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve `HEAD` method across 301/302/303/307/308 redirects so size probes never issue full GETs."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and req.get_method() == "HEAD":
            new_req.method = "HEAD"
        return new_req


_HEAD_OPENER = urllib.request.build_opener(_HeadRedirectHandler())


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("Varint overflow in Parquet stream")
    raise EOFError("Truncated varint in Parquet stream")


def _thrift_parse_val(
    buf: bytes,
    pos: int,
    ftype: int,
    *,
    in_collection: bool = False,
    depth: int = 0,
) -> tuple[Any, int]:
    if depth > _MAX_THRIFT_DEPTH:
        raise ValueError("Parquet Thrift metadata exceeds maximum nesting depth")
    n = len(buf)
    if ftype in (1, 2):
        if in_collection:
            if pos >= n:
                raise EOFError("Truncated boolean element in Parquet Thrift collection")
            return (buf[pos] != 0), pos + 1
        return (ftype == 1), pos
    if ftype == 3:
        if pos >= n:
            raise EOFError("Truncated byte field in Parquet Thrift metadata")
        return buf[pos], pos + 1
    if ftype in (4, 5, 6):
        zz, pos = _read_varint(buf, pos)
        return (zz >> 1) ^ -(zz & 1), pos
    if ftype == 7:
        if pos + 8 > n:
            raise EOFError("Truncated double field in Parquet Thrift metadata")
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if ftype == 8:
        ln, pos = _read_varint(buf, pos)
        end = pos + ln
        if ln < 0 or end > n:
            raise EOFError("Truncated binary field in Parquet Thrift metadata")
        return buf[pos:end], end
    if ftype in (9, 10):
        if pos >= n:
            raise EOFError("Truncated list header in Parquet Thrift metadata")
        hb = buf[pos]
        pos += 1
        cnt = (hb >> 4) & 0xF
        etype = hb & 0xF
        if cnt == 15:
            cnt, pos = _read_varint(buf, pos)
        if not (1 <= etype <= 12):
            raise ValueError(f"Unsupported Parquet Thrift list element type {etype}")
        if cnt > n - pos:
            raise EOFError("Parquet Thrift list length exceeds remaining buffer")
        items: list[Any] = []
        for _ in range(cnt):
            v, pos = _thrift_parse_val(buf, pos, etype, in_collection=True, depth=depth + 1)
            items.append(v)
        return items, pos
    if ftype == 11:
        cnt, pos = _read_varint(buf, pos)
        if cnt == 0:
            return {}, pos
        if pos >= n:
            raise EOFError("Truncated map type byte in Parquet Thrift metadata")
        kv = buf[pos]
        pos += 1
        kt, vt = (kv >> 4) & 0xF, kv & 0xF
        if not (1 <= kt <= 12) or not (1 <= vt <= 12):
            raise ValueError(f"Unsupported Parquet Thrift map types ({kt}, {vt})")
        if cnt * 2 > n - pos:
            raise EOFError("Parquet Thrift map length exceeds remaining buffer")
        out: dict[Any, Any] = {}
        for _ in range(cnt):
            k, pos = _thrift_parse_val(buf, pos, kt, in_collection=True, depth=depth + 1)
            v, pos = _thrift_parse_val(buf, pos, vt, in_collection=True, depth=depth + 1)
            try:
                out[k] = v
            except TypeError:
                pass
        return out, pos
    if ftype == 12:
        return _thrift_parse_struct(buf, pos, depth=depth + 1)
    raise ValueError(f"Unsupported Parquet Thrift field type {ftype}")


def _thrift_parse_struct(buf: bytes, pos: int, *, depth: int = 0) -> tuple[dict[int, Any], int]:
    if depth > _MAX_THRIFT_DEPTH:
        raise ValueError("Parquet Thrift metadata exceeds maximum nesting depth")
    fields: dict[int, Any] = {}
    fid = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        if b == 0:
            return fields, pos
        delta = (b >> 4) & 0xF
        ftype = b & 0xF
        if delta == 0:
            zz, pos = _read_varint(buf, pos)
            fid = (zz >> 1) ^ -(zz & 1)
        else:
            fid += delta
        fields[fid], pos = _thrift_parse_val(buf, pos, ftype, in_collection=False, depth=depth + 1)
    raise EOFError("Unterminated Parquet Thrift struct")


def _snappy_decompress(src: bytes, expected_len: int | None = None) -> bytes:
    """Pure-stdlib Snappy block decompressor with strict output-length bounds."""
    uncomp_len, pos = _read_varint(src, 0)
    if uncomp_len > _MAX_PAGE_BYTES:
        raise ValueError(f"Snappy declared length {uncomp_len} exceeds safety cap {_MAX_PAGE_BYTES}")
    if expected_len is not None and uncomp_len != expected_len:
        raise ValueError(f"Snappy header length {uncomp_len} != expected {expected_len}")
    n = len(src)
    out = bytearray()
    while pos < n:
        tag = src[pos]
        pos += 1
        ttype = tag & 0x03
        if ttype == 0:
            ln = tag >> 2
            if ln < 60:
                ln += 1
            else:
                nb = ln - 59
                if pos + nb > n:
                    raise EOFError("Truncated Snappy literal length")
                ln = int.from_bytes(src[pos : pos + nb], "little") + 1
                pos += nb
            if pos + ln > n:
                raise EOFError("Truncated Snappy literal payload")
            if len(out) + ln > uncomp_len:
                raise ValueError(f"Snappy literal exceeds declared length {uncomp_len}")
            out.extend(src[pos : pos + ln])
            pos += ln
        else:
            if ttype == 1:
                if pos >= n:
                    raise EOFError("Truncated Snappy 1-byte copy")
                length = ((tag >> 2) & 0x07) + 4
                offset = ((tag & 0xE0) << 3) | src[pos]
                pos += 1
            elif ttype == 2:
                if pos + 2 > n:
                    raise EOFError("Truncated Snappy 2-byte copy")
                length = (tag >> 2) + 1
                offset = src[pos] | (src[pos + 1] << 8)
                pos += 2
            else:
                if pos + 4 > n:
                    raise EOFError("Truncated Snappy 4-byte copy")
                length = (tag >> 2) + 1
                offset = int.from_bytes(src[pos : pos + 4], "little")
                pos += 4
            if offset <= 0 or offset > len(out):
                raise ValueError(f"Invalid Snappy copy offset {offset} at output length {len(out)}")
            if len(out) + length > uncomp_len:
                raise ValueError(f"Snappy copy exceeds declared length {uncomp_len}")
            if offset >= length:
                start = len(out) - offset
                out.extend(out[start : start + length])
            else:
                for _ in range(length):
                    out.append(out[-offset])
    if len(out) != uncomp_len:
        raise ValueError(f"Snappy length mismatch: got {len(out)}, expected {uncomp_len}")
    return bytes(out)


def _gzip_decompress_bounded(payload: bytes, max_size: int) -> bytes:
    """Decompress a GZIP Parquet page without ever inflating beyond `max_size + 1` bytes."""
    if max_size < 0 or max_size > _MAX_PAGE_BYTES:
        raise ValueError(f"Invalid Parquet GZIP uncompressed size {max_size}")
    if not payload:
        raise EOFError("Empty Parquet GZIP page payload")
    buf = payload
    parts: list[bytes] = []
    total = 0
    while buf:
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            chunk = decomp.decompress(buf, max_size - total + 1)
        except zlib.error as exc:
            raise ValueError(f"Corrupt Parquet GZIP page: {exc}") from exc
        total += len(chunk)
        if total > max_size or decomp.unconsumed_tail:
            raise ValueError(f"Parquet GZIP page exceeds declared uncompressed size {max_size}")
        try:
            tail = decomp.flush()
        except zlib.error as exc:
            raise ValueError(f"Corrupt Parquet GZIP trailer: {exc}") from exc
        total += len(tail)
        if total > max_size:
            raise ValueError(f"Parquet GZIP page exceeds declared uncompressed size {max_size}")
        if not decomp.eof:
            raise EOFError("Truncated Parquet GZIP page (missing CRC/ISIZE trailer)")
        if chunk:
            parts.append(chunk)
        if tail:
            parts.append(tail)
        buf = decomp.unused_data
    return b"".join(parts)


def _decompress_parquet_page(payload: bytes, codec: int, uncomp_size: int) -> bytes:
    if uncomp_size < 0 or uncomp_size > _MAX_PAGE_BYTES:
        raise ValueError(f"Invalid Parquet uncompressed page size {uncomp_size}")
    if codec == 0:
        raw = payload
    elif codec == 1:
        raw = _snappy_decompress(payload, expected_len=uncomp_size)
    elif codec == 2:
        raw = _gzip_decompress_bounded(payload, uncomp_size)
    else:
        raise RuntimeError(f"Unsupported Parquet compression codec={codec}")
    if len(raw) != uncomp_size:
        raise ValueError(f"Parquet page size mismatch: got {len(raw)}, expected {uncomp_size}")
    return raw


def _decode_rle_bitpacked(buf: bytes, pos: int, count: int, bit_width: int) -> tuple[list[int], int]:
    if count < 0 or count > _MAX_PAGE_VALUES:
        raise ValueError(f"Parquet RLE/bit-packed value count {count} out of range [0, {_MAX_PAGE_VALUES}]")
    if bit_width < 0 or bit_width > 32:
        raise ValueError(f"Invalid Parquet RLE/bit-packed bit_width={bit_width}")
    if count == 0:
        return [], pos
    if bit_width == 0:
        return [0] * count, pos
    vals: list[int] = []
    mask = (1 << bit_width) - 1
    rle_bytes = (bit_width + 7) // 8
    while len(vals) < count:
        hdr, pos = _read_varint(buf, pos)
        if hdr & 1:
            n_groups = hdr >> 1
            if n_groups <= 0:
                raise ValueError("Zero-length Parquet bit-packed run")
            n_bytes = n_groups * bit_width
            if pos + n_bytes > len(buf):
                raise EOFError("Truncated Parquet bit-packed run")
            bits = int.from_bytes(buf[pos : pos + n_bytes], "little")
            pos += n_bytes
            take = min(n_groups * 8, count - len(vals))
            for i in range(take):
                vals.append((bits >> (i * bit_width)) & mask)
        else:
            run_len = hdr >> 1
            if run_len <= 0:
                raise ValueError("Zero-length Parquet RLE run")
            if pos + rle_bytes > len(buf):
                raise EOFError("Truncated Parquet RLE run")
            v = int.from_bytes(buf[pos : pos + rle_bytes], "little")
            pos += rle_bytes
            take = min(run_len, count - len(vals))
            vals.extend([v] * take)
    return vals, pos


def _decode_plain_strings(buf: bytes, pos: int, count: int) -> tuple[list[str], int]:
    if count < 0 or count > _MAX_PAGE_VALUES:
        raise ValueError(f"Parquet PLAIN string count {count} out of range [0, {_MAX_PAGE_VALUES}]")
    out: list[str] = []
    n = len(buf)
    for _ in range(count):
        if pos + 4 > n:
            raise EOFError("Truncated Parquet PLAIN string length")
        slen = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if pos + slen > n:
            raise EOFError("Truncated Parquet PLAIN string payload")
        out.append(buf[pos : pos + slen].decode("utf-8", "strict"))
        pos += slen
    return out, pos


def _probe_parquet_size(url: str) -> int:
    """Obtain remote Parquet file size via HEAD (preserving HEAD across redirects) or 1-byte Range fallback."""
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": _HTTP_UA})
    use_head_opener = urllib.request.urlopen is _STDLIB_URLOPEN
    opener_fn = _HEAD_OPENER.open if use_head_opener else urllib.request.urlopen
    with opener_fn(head_req, timeout=30) as resp:
        clen = resp.headers.get("Content-Length")
    if clen:
        file_size = int(clen)
    elif use_head_opener:
        probe_req = urllib.request.Request(url, headers={"User-Agent": _HTTP_UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(probe_req, timeout=30) as resp:
            cr = resp.headers.get("Content-Range") or ""
            resp.read(1)
        m = _CONTENT_RANGE_RX.match(cr.strip())
        if not m:
            raise RuntimeError(f"Parquet URL did not return Content-Length or Content-Range: {url}")
        file_size = int(m.group(1))
    else:
        raise RuntimeError(f"Parquet URL did not return Content-Length: {url}")
    if file_size < 12:
        raise ValueError(f"Invalid Parquet file size {file_size}")
    return file_size


def _http_range_get(url: str | bytes, start: int, end_inclusive: int) -> bytes:
    if start < 0 or end_inclusive < start:
        raise ValueError(f"Invalid HTTP Range {start}-{end_inclusive}")
    if isinstance(url, bytes):
        return url[start : end_inclusive + 1]
    expected = end_inclusive - start + 1
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _HTTP_UA, "Range": f"bytes={start}-{end_inclusive}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", None)
        if status is not None and status != 206:
            raise RuntimeError(f"HTTP Range {start}-{end_inclusive} expected status 206, got {status}")
        data = resp.read(expected + 1)
    if len(data) != expected:
        raise RuntimeError(f"HTTP Range {start}-{end_inclusive} returned {len(data)}/{expected} bytes")
    return data


def _resolve_top_level_max_def(schema_elems: list[Any], col_b: bytes, column: str) -> int:
    """Resolve top-level column repetition type without letting nested struct fields shadow it."""
    if not schema_elems or not isinstance(schema_elems[0], dict):
        return 1
    root_children = max(0, int(schema_elems[0].get(5, 0)))
    idx = 1
    for _ in range(root_children):
        if idx >= len(schema_elems):
            break
        se = schema_elems[idx]
        idx += 1
        if not isinstance(se, dict):
            continue
        n_sub = max(0, int(se.get(5, 0)))
        if n_sub == 0 and se.get(4) == col_b:
            rep = int(se.get(3, 1))
            if rep == 2:
                raise ValueError(f"Repeated Parquet column {column!r} is not supported")
            return 0 if rep == 0 else 1
        rem = n_sub
        while rem > 0 and idx < len(schema_elems):
            child = schema_elems[idx]
            idx += 1
            rem -= 1
            if isinstance(child, dict):
                rem += max(0, int(child.get(5, 0)))
    return 1


def _iter_parquet_text_column(
    url: str | bytes, column: str = "text", *, file_size: int | None = None, reject_nulls: bool = False
) -> Any:
    """Stream UTF-8 strings from a flat Parquet column via HTTP Range requests (stdlib-only)."""
    if isinstance(url, bytes):
        file_size = len(url)
    elif file_size is None:
        file_size = _probe_parquet_size(url)

    tail = _http_range_get(url, file_size - 8, file_size - 1)
    footer_len, magic = struct.unpack("<I4s", tail)
    if magic != b"PAR1" or footer_len <= 0 or footer_len > file_size - 12:
        raise ValueError("Invalid Parquet footer magic or length")

    footer_start = file_size - 8 - footer_len
    footer = _http_range_get(url, footer_start, file_size - 9)
    meta, _ = _thrift_parse_struct(footer, 0)
    col_b = column.encode("utf-8")
    max_def_level = _resolve_top_level_max_def(meta.get(2) or [], col_b, column)

    for rg in meta.get(4) or []:
        target_cm: dict[int, Any] | None = None
        for col in rg.get(1) or []:
            cm = col.get(3) if isinstance(col, dict) else None
            if isinstance(cm, dict) and cm.get(3) == [col_b]:
                target_cm = cm
                break
        if target_cm is None:
            raise KeyError(f"Parquet row group missing column {column!r}")

        codec = int(target_cm[4])
        rg_vals = int(target_cm[5])
        comp_sz = int(target_cm[7])
        data_off = int(target_cm[9])
        dict_off = target_cm.get(11)
        if rg_vals < 0 or comp_sz <= 0:
            raise ValueError(f"Invalid Parquet column chunk metadata: rg_vals={rg_vals}, comp_sz={comp_sz}")
        chunk_start = int(dict_off) if (isinstance(dict_off, int) and 0 < dict_off < data_off) else data_off
        if chunk_start < 4 or chunk_start + comp_sz > footer_start:
            raise ValueError(f"Parquet column chunk [{chunk_start}, {chunk_start + comp_sz}) out of bounds")
        chunk = _http_range_get(url, chunk_start, chunk_start + comp_sz - 1)

        pos = 0
        emitted = 0
        dict_vals: list[str] = []
        while pos < len(chunk) and emitted < rg_vals:
            phdr, pos = _thrift_parse_struct(chunk, pos)
            ptype = int(phdr[1])
            uncomp_sz = int(phdr[2])
            comp_page_sz = int(phdr[3])
            if uncomp_sz < 0 or comp_page_sz < 0 or pos + comp_page_sz > len(chunk):
                raise ValueError(
                    f"Invalid Parquet page sizes: uncomp={uncomp_sz}, comp={comp_page_sz}, remaining={len(chunk) - pos}"
                )
            if uncomp_sz > _MAX_PAGE_BYTES:
                raise ValueError(f"Parquet page uncompressed size {uncomp_sz} exceeds safety cap {_MAX_PAGE_BYTES}")
            payload = chunk[pos : pos + comp_page_sz]
            pos += comp_page_sz

            if ptype == 2:
                raw = _decompress_parquet_page(payload, codec, uncomp_sz)
                dict_vals, _ = _decode_plain_strings(raw, 0, int(phdr[7][1]))
                continue

            if ptype == 0:
                raw = _decompress_parquet_page(payload, codec, uncomp_sz)
                dph = phdr[5]
                n_vals, enc = int(dph[1]), int(dph[2])
                if n_vals < 0 or n_vals > _MAX_PAGE_VALUES or emitted + n_vals > rg_vals:
                    raise ValueError(f"Parquet v1 page value count {n_vals} exceeds row group bounds")
                p = 0
                if max_def_level > 0:
                    if p + 4 > len(raw):
                        raise EOFError("Truncated Parquet v1 definition-level length")
                    def_len = struct.unpack_from("<I", raw, p)[0]
                    p += 4
                    if p + def_len > len(raw):
                        raise EOFError("Truncated Parquet v1 definition-level buffer")
                    def_levels, _ = _decode_rle_bitpacked(raw[p : p + def_len], 0, n_vals, max_def_level.bit_length())
                    p += def_len
                    if any(lv > max_def_level for lv in def_levels):
                        raise ValueError("Parquet definition level exceeds max_def_level")
                    n_non_null = sum(1 for lv in def_levels if lv == max_def_level)
                else:
                    def_levels = None
                    n_non_null = n_vals
                val_buf, val_pos = raw, p
            elif ptype == 3:
                dph2 = phdr[8]
                n_vals, n_nulls, enc = int(dph2[1]), int(dph2[2]), int(dph2[4])
                def_len, rep_len, is_comp = int(dph2[5]), int(dph2[6]), bool(dph2.get(7, True))
                if n_vals < 0 or n_vals > _MAX_PAGE_VALUES or emitted + n_vals > rg_vals:
                    raise ValueError(f"Parquet v2 page value count {n_vals} exceeds row group bounds")
                if n_nulls < 0 or n_nulls > n_vals or def_len < 0 or rep_len < 0:
                    raise ValueError("Invalid Parquet v2 page header counts/lengths")
                p = rep_len + def_len
                if p > len(payload) or p > uncomp_sz:
                    raise EOFError("Truncated Parquet v2 level buffers")
                if max_def_level > 0 and def_len > 0:
                    def_levels, _ = _decode_rle_bitpacked(
                        payload[rep_len:p], 0, n_vals, max_def_level.bit_length()
                    )
                    if any(lv > max_def_level for lv in def_levels):
                        raise ValueError("Parquet v2 definition level exceeds max_def_level")
                else:
                    def_levels = None
                n_non_null = n_vals - n_nulls
                if def_levels is not None and sum(1 for lv in def_levels if lv == max_def_level) != n_non_null:
                    raise ValueError("Parquet v2 null count disagrees with definition levels")
                if is_comp:
                    val_buf = _decompress_parquet_page(payload[p:], codec, uncomp_sz - p)
                else:
                    val_buf = payload[p:]
                    if len(val_buf) != uncomp_sz - p:
                        raise ValueError(f"Parquet v2 uncompressed size mismatch: {len(val_buf)} != {uncomp_sz - p}")
                val_pos = 0
            else:
                raise RuntimeError(f"Unsupported Parquet page type={ptype}")

            if reject_nulls and n_non_null != n_vals:
                raise ValueError(f"Unexpected null in Parquet column {column!r}")
            if enc in (2, 8):
                if n_non_null == 0:
                    strings: list[str] = []
                else:
                    if not dict_vals:
                        raise ValueError("Parquet dictionary-encoded page missing dictionary page")
                    if val_pos >= len(val_buf):
                        raise EOFError("Truncated Parquet dictionary index bit-width")
                    bw = val_buf[val_pos]
                    val_pos += 1
                    idxs, _ = _decode_rle_bitpacked(val_buf, val_pos, n_non_null, bw)
                    n_dict = len(dict_vals)
                    if any(idx >= n_dict for idx in idxs):
                        raise ValueError("Parquet dictionary index out of bounds")
                    strings = [dict_vals[idx] for idx in idxs]
            elif enc == 0:
                strings, _ = _decode_plain_strings(val_buf, val_pos, n_non_null)
            else:
                raise RuntimeError(f"Unsupported Parquet value encoding={enc}")

            if pos == len(chunk) and emitted + n_vals != rg_vals:
                raise ValueError(
                    f"Parquet row group value count mismatch: decoded {emitted + n_vals}, expected {rg_vals}"
                )

            if def_levels is None:
                for s in strings:
                    yield s
                    emitted += 1
            else:
                s_idx = 0
                for lv in def_levels:
                    if lv == max_def_level:
                        yield strings[s_idx]
                        s_idx += 1
                    emitted += 1

        if emitted != rg_vals:
            raise ValueError(f"Parquet row group value count mismatch: decoded {emitted}, expected {rg_vals}")


__all__ = ["_iter_parquet_text_column"]
