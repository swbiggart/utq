# SPDX-License-Identifier: Apache-2.0
"""utq_decode_ref — Minimal Normative Reference Decoder for `utq.v1`.

Zero torch, CUDA, or Metal dependencies. Uses NumPy when installed and falls back
seamlessly to pure Python 3.9+ stdlib with bit-identical L1/L2 output.
Implements the frozen specification in `SPEC.md` directly from `spec/luts.bin`.
"""
from __future__ import annotations

import array
import hashlib
import json
import math
import pathlib
import struct
from typing import Any

try:
    import numpy as _np
except ImportError:
    _np = None  # type: ignore[assignment]

UTQ_MUL_CONST = 0x6B859E4D
UTQ_MAX_READER_VERSION = 1
UTQ_KNOWN_FEATURES = frozenset({"lsb_ring", "packed_1bit_u32_signs", "embedding", "tied_weights", "rate_1p0"})
UTQ_VALID_KINDS = frozenset({"dense", "moe", "embedding"})
HAD128_INV = 1.0 / math.sqrt(128.0)

CB_LAYOUT: dict[int, tuple[int, int, int, str]] = {
    # cb_id -> (offset_in_luts_bin, n_bytes, hash_shift, pinned_sha256)
    0: (0, 128, 25, "aa6c06926a77149c7b67b85133a65713c8d2236701877be30701b06b589a43e9"),
    1: (128, 512, 23, "78d6360ee930903895b2d4951be44af853634b3cb0123cd5ba91257684a27b79"),
    2: (640, 1024, 22, "2dc4ad45759e26f61077cff63e76155ccb91b79e3a8b284a8b5dc4e0c46a6fee"),
}
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def valid_rate_cb(rate_x2: int, cb_id: int) -> bool:
    if rate_x2 < 2 or rate_x2 > 12:
        return False
    return (cb_id == 0) if rate_x2 <= 7 else (cb_id in (1, 2))


def load_canonical_luts(luts_bin: str | pathlib.Path | None = None) -> dict[int, list[int]]:
    """Load and SHA-256 verify all 3 canonical signed int8 LUTs from `spec/luts.bin`."""
    p = pathlib.Path(luts_bin) if luts_bin else (pathlib.Path(__file__).resolve().parents[1] / "spec" / "luts.bin")
    blob = p.read_bytes()
    if len(blob) != 1664:
        raise ValueError(f"{p}: expected 1664 bytes, got {len(blob)}")
    out: dict[int, list[int]] = {}
    for cid, (off, n, _, exp_sha) in CB_LAYOUT.items():
        chunk = blob[off : off + n]
        got_sha = hashlib.sha256(chunk).hexdigest()
        if got_sha != exp_sha:
            raise ValueError(f"{p}: cb={cid} SHA-256 mismatch ({got_sha} != {exp_sha})")
        arr = array.array("b")
        arr.frombytes(chunk)
        out[cid] = list(arr)
    return out


def _strict_int(raw: Any, label: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{label}: boolean {raw!r} is not a valid integer")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        return int(raw.strip(), 10)
    raise ValueError(f"{label}: invalid integer {raw!r}")


def validate_and_load_shard(path: str | pathlib.Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Validate all `utq.v1` shard invariants (alignment-agnostic per SPEC §2) and return `(header, tensors_bytes)`."""
    p = pathlib.Path(path)
    raw = p.read_bytes()
    if len(raw) < 16:
        raise ValueError(f"{p}: file too small")
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    if hdr_len == 0 or 8 + hdr_len > len(raw):
        raise ValueError(f"{p}: invalid header length {hdr_len}")
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"{p}: safetensors header must be a JSON object")
    payload = raw[8 + hdr_len :]
    meta = hdr.get("__metadata__", {})
    if not isinstance(meta, dict):
        raise ValueError(f"{p}: __metadata__ must be a JSON object")

    if "min_reader_version" in meta:
        mv = _strict_int(meta["min_reader_version"], f"{p}:min_reader_version")
        if mv < 1 or mv > UTQ_MAX_READER_VERSION:
            raise ValueError(f"{p}: unsupported min_reader_version={mv}")
    if "required_features_json" in meta:
        feats = json.loads(meta["required_features_json"])
        if not isinstance(feats, list) or not all(isinstance(f, str) for f in feats):
            raise ValueError(f"{p}: required_features_json must be a list of strings")
        if any(f not in UTQ_KNOWN_FEATURES for f in feats):
            raise ValueError(f"{p}: unsupported required_features_json={feats!r}")
    if "mul_const" not in meta or int(str(meta["mul_const"]), 0) != UTQ_MUL_CONST:
        raise ValueError(f"{p}: invalid or missing mul_const")
    if meta.get("bit_order") != "lsb_ring":
        raise ValueError(f"{p}: invalid or missing bit_order")
    if "codebook_id" not in meta and "codebook_map_json" not in meta:
        raise ValueError(f"{p}: missing required codebook_id or codebook_map_json")

    # Enforce frozen ABI flags whenever present in shard __metadata__
    if "rot_out" in meta and str(meta["rot_out"]).strip().lower() not in ("0", "false"):
        raise ValueError(f"{p}: unsupported rot_out={meta['rot_out']!r}")
    if "tail_bite" in meta and str(meta["tail_bite"]).strip().lower() not in ("1", "true"):
        raise ValueError(f"{p}: unsupported tail_bite={meta['tail_bite']!r}")
    if "signs_dtype" in meta and str(meta["signs_dtype"]).strip() != "packed_1bit_u32":
        raise ValueError(f"{p}: unsupported signs_dtype={meta['signs_dtype']!r}")
    if "tile_shape" in meta and str(meta["tile_shape"]).strip() != "32x8":
        raise ValueError(f"{p}: unsupported tile_shape={meta['tile_shape']!r}")
    if "hadamard_block" in meta and _strict_int(meta["hadamard_block"], f"{p}:hadamard_block") != 128:
        raise ValueError(f"{p}: unsupported hadamard_block={meta['hadamard_block']!r}")
    if "scale_factor" in meta:
        srf = float(str(meta["scale_factor"]).strip())
        if not math.isfinite(srf) or srf != 128.0:
            raise ValueError(f"{p}: unsupported scale_factor={meta['scale_factor']!r}")

    spans = []
    tensors: dict[str, bytes] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"{p}:{k}: tensor descriptor must be a JSON object")
        dt, sh, offs = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if dt not in DTYPE_BYTES or not isinstance(sh, list) or not isinstance(offs, list):
            raise ValueError(f"{p}:{k}: invalid dtype/shape/offsets")
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in sh):
            raise ValueError(f"{p}:{k}: invalid tensor shape {sh!r}")
        if len(offs) != 2 or offs[0] < 0 or offs[0] > offs[1] or offs[1] > len(payload):
            raise ValueError(f"{p}:{k}: invalid data_offsets {offs!r}")
        exp = DTYPE_BYTES[dt]
        for d in sh:
            exp *= int(d)
        if offs[1] - offs[0] != exp:
            raise ValueError(f"{p}:{k}: byte span mismatch")
        if k.endswith(".scales") and dt != "F32":
            raise ValueError(f"{p}:{k}: scales must be F32, got {dt}")
        if k.endswith(".signs") and dt != "U32":
            raise ValueError(f"{p}:{k}: signs must be U32, got {dt}")
        spans.append((offs[0], offs[1], k))
        tensors[k] = payload[offs[0] : offs[1]]
    spans.sort()
    cur = 0
    for s, e, k in spans:
        if s != cur:
            raise ValueError(f"{p}:{k}: gap or overlap in data_offsets")
        cur = e
    if cur != len(payload):
        raise ValueError(f"{p}: trailing/truncated payload bytes")

    su_aliases: dict[str, str] = {}
    if "signs_alias_json" in meta:
        parsed_al = json.loads(meta["signs_alias_json"])
        if not isinstance(parsed_al, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and v for k, v in parsed_al.items()
        ):
            raise ValueError(f"{p}: invalid signs_alias_json")
        su_aliases = dict(parsed_al)

    cb_map: dict[str, int] | None = None
    if "codebook_map_json" in meta:
        parsed_cb = json.loads(meta["codebook_map_json"])
        if not isinstance(parsed_cb, dict):
            raise ValueError(f"{p}: codebook_map_json must be a JSON object")
        cb_map = {}
        for ck, cv in parsed_cb.items():
            iv = _strict_int(cv, f"{p}:codebook_map_json[{ck!r}]")
            if iv not in CB_LAYOUT:
                raise ValueError(f"{p}: unknown codebook_id={iv} in codebook_map_json[{ck!r}]")
            cb_map[str(ck)] = iv

    meta_cb: int | None = None
    if "codebook_id" in meta:
        meta_cb = _strict_int(meta["codebook_id"], f"{p}:codebook_id")
        if meta_cb not in CB_LAYOUT:
            raise ValueError(f"{p}: unknown codebook_id={meta_cb}")
    if cb_map is not None and meta_cb is not None:
        for ck, iv in cb_map.items():
            if iv != meta_cb:
                raise ValueError(
                    f"{p}: codebook_id={meta_cb} conflicts with codebook_map_json[{ck!r}]={iv}"
                )

    meta_rate: int | None = None
    if "bpw_x2" in meta:
        meta_rate = _strict_int(meta["bpw_x2"], f"{p}:bpw_x2")
        if meta_rate < 2 or meta_rate > 12:
            raise ValueError(f"{p}: bpw_x2={meta_rate} out of range 2..12")

    rate_map: dict[str, int] | None = None
    if "bpw_x2_map_json" in meta:
        parsed_rm = json.loads(meta["bpw_x2_map_json"])
        if not isinstance(parsed_rm, dict):
            raise ValueError(f"{p}: bpw_x2_map_json must be a JSON object")
        rate_map = {}
        for rk, rv in parsed_rm.items():
            ir = _strict_int(rv, f"{p}:bpw_x2_map_json[{rk!r}]")
            if ir < 2 or ir > 12:
                raise ValueError(f"{p}: bpw_x2_map_json[{rk!r}]={ir} out of range 2..12")
            if meta_rate is not None and ir != meta_rate:
                raise ValueError(f"{p}: bpw_x2={meta_rate} conflicts with bpw_x2_map_json[{rk!r}]={ir}")
            rate_map[str(rk)] = ir

    kind_map: dict[str, str] = {}
    if "kind_map_json" in meta:
        parsed_km = json.loads(meta["kind_map_json"])
        if not isinstance(parsed_km, dict):
            raise ValueError(f"{p}: kind_map_json must be a JSON object")
        for kk, kv in parsed_km.items():
            sv = str(kv)
            if sv not in UTQ_VALID_KINDS:
                raise ValueError(f"{p}: invalid kind_map_json[{kk!r}]={sv!r}")
            kind_map[str(kk)] = sv

    orig_shapes: dict[str, Any] = {}
    if "orig_shapes_json" in meta:
        parsed_os = json.loads(meta["orig_shapes_json"])
        if not isinstance(parsed_os, dict):
            raise ValueError(f"{p}: orig_shapes_json must be a JSON object")
        orig_shapes = {str(ok): ov for ok, ov in parsed_os.items()}

    for k in list(tensors):
        if not k.endswith(".trellis"):
            continue
        pfx = k.removesuffix(".trellis")
        tsh = hdr[k]["shape"]
        if hdr[k]["dtype"] != "U32" or len(tsh) not in (3, 4):
            raise ValueError(f"{p}:{k}: invalid trellis shape/dtype")
        n_rt, n_cb, nw = int(tsh[-3]), int(tsh[-2]), int(tsh[-1])
        if n_rt <= 0 or n_cb <= 0 or (len(tsh) == 4 and int(tsh[0]) <= 0):
            raise ValueError(f"{p}:{k}: non-positive trellis dimension in {tsh}")
        if nw % 4 != 0 or not (8 <= nw <= 48) or (n_cb * 8) % 128 != 0:
            raise ValueError(f"{p}:{k}: invalid trellis rate/K geometry {tsh}")
        rx2 = nw // 4

        if len(tsh) == 4:
            e_dim = int(tsh[0])
            padded_shape = [e_dim, n_rt * 32, n_cb * 8]
            exp_srow_shape = [e_dim, n_rt * 32]
            valid_su_shapes = ([n_cb * 8 // 32], [e_dim, n_cb * 8 // 32])
        else:
            padded_shape = [n_rt * 32, n_cb * 8]
            exp_srow_shape = [n_rt * 32]
            valid_su_shapes = ([n_cb * 8 // 32],)

        if pfx in kind_map:
            km = kind_map[pfx]
            if km == "moe" and len(tsh) != 4:
                raise ValueError(f"{p}:{pfx}: kind='moe' requires 4D trellis, got {tsh}")
            if km in ("dense", "embedding") and len(tsh) != 3:
                raise ValueError(f"{p}:{pfx}: kind={km!r} requires 3D trellis, got {tsh}")

        if pfx in orig_shapes:
            orig = orig_shapes[pfx]
            if not isinstance(orig, list) or len(orig) != len(padded_shape):
                raise ValueError(f"{p}:{pfx}: orig_shape {orig!r} rank mismatch vs padded {padded_shape}")
            for i, (od, pd) in enumerate(zip(orig, padded_shape)):
                if isinstance(od, bool) or not isinstance(od, int) or od <= 0 or od > pd:
                    raise ValueError(f"{p}:{pfx}: orig_shape[{i}]={od!r} out of range 1..{pd}")
            if len(padded_shape) == 3 and orig[0] != padded_shape[0]:
                raise ValueError(f"{p}:{pfx}: MoE orig_shape[0]={orig[0]} != E={padded_shape[0]}")

        if meta_rate is not None and meta_rate != rx2:
            raise ValueError(f"{p}:{pfx}: shard bpw_x2={meta_rate} contradicts trellis width bpw_x2={rx2}")
        if rate_map is not None and pfx in rate_map and rate_map[pfx] != rx2:
            raise ValueError(f"{p}:{pfx}: bpw_x2_map_json={rate_map[pfx]} contradicts trellis width bpw_x2={rx2}")

        if cb_map is not None:
            if pfx not in cb_map:
                raise ValueError(f"{p}:{pfx}: missing entry in codebook_map_json")
            cid = cb_map[pfx]
            if meta_cb is not None and cid != meta_cb:
                raise ValueError(f"{p}:{pfx}: codebook_id={meta_cb} conflicts with codebook_map_json={cid}")
        else:
            cid = meta_cb
        if cid is None or not valid_rate_cb(rx2, cid):
            raise ValueError(f"{p}:{pfx}: invalid (bpw_x2={rx2}, codebook_id={cid})")

        srow_key = f"{pfx}.scales"
        if srow_key not in tensors:
            raise ValueError(f"{p}:{pfx}: missing .scales")
        if hdr[srow_key]["dtype"] != "F32" or hdr[srow_key]["shape"] != exp_srow_shape:
            raise ValueError(
                f"{p}:{srow_key}: invalid dtype/shape ({hdr[srow_key]['dtype']}, {hdr[srow_key]['shape']}), "
                f"expected (F32, {exp_srow_shape})"
            )

        su_direct = f"{pfx}.signs"
        if su_direct in tensors and pfx in su_aliases and su_aliases[pfx] != su_direct:
            raise ValueError(f"{p}:{pfx}: conflicting {su_direct} and signs_alias_json={su_aliases[pfx]!r}")
        su_key = su_direct if su_direct in tensors else su_aliases.get(pfx)
        if not su_key or su_key not in tensors:
            raise ValueError(f"{p}:{pfx}: missing .signs or broken same-shard signs_alias")
        if hdr[su_key]["dtype"] != "U32" or hdr[su_key]["shape"] not in valid_su_shapes:
            raise ValueError(
                f"{p}:{su_key}: referenced signs has invalid dtype/shape "
                f"({hdr[su_key]['dtype']}, {hdr[su_key]['shape']}), expected U32 in {valid_su_shapes}"
            )
    return hdr, tensors


def fwht128_blocks_f64(vec: list[float]) -> list[float]:
    """Orthonormal Sylvester FWHT-128 applied independently to each 128-element block (FP64)."""
    n = len(vec)
    if n % 128 != 0:
        raise ValueError(f"K={n} must be multiple of 128")
    out = list(vec)
    for blk in range(0, n, 128):
        step = 1
        while step < 128:
            for base in range(blk, blk + 128, step * 2):
                for i in range(step):
                    a = out[base + i]
                    b = out[base + i + step]
                    out[base + i] = a + b
                    out[base + i + step] = a - b
            step <<= 1
        for i in range(blk, blk + 128):
            out[i] *= HAD128_INV
    return out


def _decode_codes_and_wrot_np(
    tw_bytes: bytes, tshape: list[int], srow_bytes: bytes, cb_id: int, luts: dict[int, list[int]]
) -> tuple[bytes, bytes]:
    np = _np
    is_dense = len(tshape) == 3
    tw = np.frombuffer(tw_bytes, dtype="<u4").reshape((1, *tshape) if is_dense else tuple(tshape))
    E, n_rt, n_cb, nw = tw.shape
    rx2 = nw // 4
    ke, ko = rx2 >> 1, (rx2 + 1) >> 1
    N, K = n_rt * 32, n_cb * 8
    sr = np.frombuffer(srow_bytes, dtype="<f4").reshape(E, N)
    zeros = np.zeros((E, n_rt, n_cb, 2), dtype=np.uint64)
    tw_u64 = tw.astype(np.uint64)
    ring = np.concatenate([tw_u64[..., -1:], tw_u64, zeros], axis=-1)
    lanes = np.arange(32, dtype=np.uint64)
    b0 = 16 + 4 * lanes * rx2 + ke
    widx, off = b0 >> 5, b0 & 31
    t0, t1, t2 = ring[..., widx], ring[..., widx + 1], ring[..., widx + 2]
    lo64 = t0 | (t1 << np.uint64(32))
    bits = np.where(off == 0, lo64, (lo64 >> off) | (t2 << (np.uint64(64) - off)))
    states = np.empty((E, n_rt, n_cb, 32, 8), dtype=np.uint32)
    for pair in range(4):
        states[..., 2 * pair] = ((bits >> np.uint64(pair * rx2)) & np.uint64(0xFFFF)).astype(np.uint32)
        states[..., 2 * pair + 1] = ((bits >> np.uint64(pair * rx2 + ko)) & np.uint64(0xFFFF)).astype(np.uint32)
    states = states.transpose(0, 1, 3, 2, 4).reshape(E, N, K)
    _, _, shift, _ = CB_LAYOUT[cb_id]
    lut = np.asarray(luts[cb_id], dtype=np.int8)
    idx = ((states.astype(np.uint64) * np.uint64(UTQ_MUL_CONST)) & np.uint64(0xFFFFFFFF)) >> np.uint64(shift)
    q_i8 = lut[idx]
    w_rot = (q_i8.astype(np.float32) * np.float32(1.0 / 128.0)) * sr[:, :, None]
    w_rot = np.where(w_rot == np.float32(0.0), np.float32(0.0), w_rot)
    if is_dense:
        q_i8, w_rot = q_i8[0], w_rot[0]
    return q_i8.astype(np.int8, copy=False).tobytes(), w_rot.astype("<f4", copy=False).tobytes()


def decode_codes_and_wrot_bytes(
    tw_bytes: bytes,
    tshape: list[int],
    srow_bytes: bytes,
    cb_id: int,
    *,
    luts: dict[int, list[int]] | None = None,
    use_numpy: bool | None = None,
) -> tuple[bytes, bytes]:
    """Decode L1 signed `int8` code plane bytes and IEEE-754 LE `float32` `W_rot` bytes."""
    if luts is None:
        luts = load_canonical_luts()
    nw = int(tshape[-1])
    if nw % 4 != 0 or not valid_rate_cb(nw // 4, cb_id):
        raise ValueError(f"Invalid (bpw_x2={nw / 4}, cb_id={cb_id})")
    if (use_numpy if use_numpy is not None else (_np is not None)) and _np is not None:
        return _decode_codes_and_wrot_np(tw_bytes, tshape, srow_bytes, cb_id, luts)

    is_dense = len(tshape) == 3
    E = 1 if is_dense else int(tshape[0])
    n_rt, n_cb = int(tshape[-3]), int(tshape[-2])
    N, K, rx2 = n_rt * 32, n_cb * 8, nw // 4
    ke, ko = rx2 >> 1, (rx2 + 1) >> 1
    _, _, shift, _ = CB_LAYOUT[cb_id]
    lut = luts[cb_id]
    tw = struct.unpack(f"<{E * n_rt * n_cb * nw}I", tw_bytes)
    sr = struct.unpack(f"<{E * N}f", srow_bytes)
    q_out = array.array("b", [0]) * (E * N * K)
    w_out = array.array("f", [0.0]) * (E * N * K)
    for e in range(E):
        for rt in range(n_rt):
            for cb in range(n_cb):
                base = ((e * n_rt + rt) * n_cb + cb) * nw
                ring = [tw[base + nw - 1], *tw[base : base + nw], 0, 0]
                for lane in range(32):
                    b0 = 16 + 4 * lane * rx2 + ke
                    wi, off = b0 >> 5, b0 & 31
                    bits = ((ring[wi] | (ring[wi + 1] << 32) | (ring[wi + 2] << 64)) >> off) & 0xFFFFFFFFFFFFFFFF
                    r = rt * 32 + lane
                    sc = sr[e * N + r] * (1.0 / 128.0)
                    row_off = (e * N + r) * K + cb * 8
                    for pair in range(4):
                        s0 = (bits >> (pair * rx2)) & 0xFFFF
                        s1 = (bits >> (pair * rx2 + ko)) & 0xFFFF
                        q0 = lut[((s0 * UTQ_MUL_CONST) & 0xFFFFFFFF) >> shift]
                        q1 = lut[((s1 * UTQ_MUL_CONST) & 0xFFFFFFFF) >> shift]
                        q_out[row_off + 2 * pair] = q0
                        q_out[row_off + 2 * pair + 1] = q1
                        w0 = q0 * sc
                        w1 = q1 * sc
                        w_out[row_off + 2 * pair] = 0.0 if w0 == 0.0 else w0
                        w_out[row_off + 2 * pair + 1] = 0.0 if w1 == 0.0 else w1
    if struct.pack("=f", 1.0) != struct.pack("<f", 1.0):
        w_out.byteswap()
    return q_out.tobytes(), w_out.tobytes()


def unpack_su_signs(su_bytes: bytes, su_shape: list[int]) -> list[list[float]]:
    """Unpack 1-bit `U32` `[K/32]` or `[E, K/32]` into `[[+/-1.0, ...], ...]`."""
    n_u32 = int(su_shape[-1])
    rows = 1 if len(su_shape) == 1 else int(su_shape[0])
    words = struct.unpack(f"<{rows * n_u32}I", su_bytes)
    out: list[list[float]] = []
    for r in range(rows):
        row_w = words[r * n_u32 : (r + 1) * n_u32]
        out.append([-1.0 if ((row_w[k >> 5] >> (k & 31)) & 1) else 1.0 for k in range(n_u32 * 32)])
    return out


def ref_matvec_f64(
    tw_bytes: bytes,
    tshape: list[int],
    srow_bytes: bytes,
    su_bytes: bytes,
    su_shape: list[int],
    cb_id: int,
    x_f32: list[float],
    orig_shape: list[int] | None = None,
    *,
    expert_idx: int = 0,
    luts: dict[int, list[int]] | None = None,
    use_numpy: bool | None = None,
) -> list[float]:
    """Exact FP64 reference matvec `y[orig_N] = W[expert_idx] @ x_pad` matching `include/utq_v1.h`."""
    is_dense = len(tshape) == 3
    E = 1 if is_dense else int(tshape[0])
    N, K = int(tshape[-3]) * 32, int(tshape[-2]) * 8
    eff_N = int(orig_shape[-2]) if orig_shape else N
    eff_K = int(orig_shape[-1]) if orig_shape else K
    q_bytes, _ = decode_codes_and_wrot_bytes(tw_bytes, tshape, srow_bytes, cb_id, luts=luts, use_numpy=use_numpy)
    sr = struct.unpack(f"<{E * N}f", srow_bytes)
    su_all = unpack_su_signs(su_bytes, su_shape)
    su = su_all[0] if len(su_all) == 1 else su_all[expert_idx]
    x_signed = [(float(x_f32[k]) if k < eff_K else 0.0) * su[k] for k in range(K)]
    x_rot = fwht128_blocks_f64(x_signed)
    q_arr = array.array("b")
    q_arr.frombytes(q_bytes)
    e_base = expert_idx * N * K
    y: list[float] = []
    for r in range(eff_N):
        off = e_base + r * K
        acc = 0.0
        for k in range(K):
            acc += (q_arr[off + k] * (1.0 / 128.0)) * x_rot[k]
        y.append(acc * float(sr[expert_idx * N + r]))
    return y


def embedding_lookup_f64(
    tw_bytes: bytes,
    tshape: list[int],
    srow_bytes: bytes,
    su_bytes: bytes,
    su_shape: list[int],
    cb_id: int,
    token_ids: list[int],
    orig_shape: list[int] | None = None,
    *,
    luts: dict[int, list[int]] | None = None,
    use_numpy: bool | None = None,
) -> list[list[float]]:
    """Decode only the required 32-row tile(s) for `token_ids` and return unrotated `[len(ids), orig_K]`."""
    if len(tshape) != 3:
        raise ValueError(f"Expected 3D embedding trellis, got {tshape}")
    n_rt, n_cb, nw = int(tshape[0]), int(tshape[1]), int(tshape[2])
    V_lim = int(orig_shape[0]) if orig_shape else n_rt * 32
    D_lim = int(orig_shape[1]) if orig_shape else n_cb * 8
    K = n_cb * 8
    su = unpack_su_signs(su_bytes, su_shape)[0]
    tile_bytes = n_cb * nw * 4
    out: list[list[float]] = []
    cache: dict[int, tuple[float, ...]] = {}
    for tid in token_ids:
        if tid < 0 or tid >= V_lim:
            raise IndexError(f"token_id={tid} out of range [0, {V_lim})")
        rt, local_r = tid // 32, tid % 32
        if rt not in cache:
            sub_tw = tw_bytes[rt * tile_bytes : (rt + 1) * tile_bytes]
            sub_sr = srow_bytes[rt * 32 * 4 : (rt + 1) * 32 * 4]
            _, wrot_b = decode_codes_and_wrot_bytes(
                sub_tw, [1, n_cb, nw], sub_sr, cb_id, luts=luts, use_numpy=use_numpy
            )
            cache[rt] = struct.unpack(f"<{32 * K}f", wrot_b)
        row_rot = [float(v) for v in cache[rt][local_r * K : (local_r + 1) * K]]
        row_h = fwht128_blocks_f64(row_rot)
        out.append([row_h[k] * su[k] for k in range(D_lim)])
    return out
