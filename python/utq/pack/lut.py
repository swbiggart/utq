# SPDX-License-Identifier: Apache-2.0
"""Canonical Gaussian int8 LUT generation, s_u 1-bit packing, and s_row folding."""
from __future__ import annotations

import array
import hashlib
import math
import sys

from .constants import CB_SPECS, DEFAULT_CB_SCALE, PINNED_LUT_SHA256, UTQ_SCALE_FACTOR


def norm_ppf(p: float) -> float:
    """Acklam rational inverse normal CDF matching include/utq_v1.h bit-for-bit."""
    a = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ]
    b = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def build_signed_i8_lut(cb_id: int) -> tuple[bytes, float]:
    """Return exact signed int8 LUT bytes (`full_sz` signed bytes) and positive magnitude RMS."""
    _, half, _ = CB_SPECS[cb_id]
    full = half * 2
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    raw = []
    for j in range(half):
        p0 = 0.5 + j / float(full)
        p1 = 0.5 + (j + 1) / float(full)
        z0 = 0.0 if j == 0 else norm_ppf(p0)
        phi0 = inv_sqrt2pi * math.exp(-0.5 * z0 * z0)
        phi1 = 0.0 if j == half - 1 else inv_sqrt2pi * math.exp(-0.5 * (norm_ppf(p1) ** 2))
        raw.append(float(full) * (phi0 - phi1))
    top = raw[-1]
    pos = []
    sum_sq = 0.0
    for r in raw:
        m = int(round(127.0 * r / top))
        m = max(1, min(127, m))
        pos.append(m)
        sum_sq += float(m * m)
    rms = math.sqrt(sum_sq / float(half))
    signed = array.array("b", pos + [-m for m in pos])
    return signed.tobytes(), rms


def verify_lut_hashes() -> dict[int, str]:
    """Verify all 3 canonical LUTs match their frozen SHA-256 digests."""
    got: dict[int, str] = {}
    for cid in sorted(CB_SPECS):
        raw, _ = build_signed_i8_lut(cid)
        h = hashlib.sha256(raw).hexdigest()
        if h != PINNED_LUT_SHA256[cid]:
            raise RuntimeError(f"LUT hash drift on cb_id={cid}: got {h}, expected {PINNED_LUT_SHA256[cid]}")
        got[cid] = h
    return got


def pack_signs_from_f16(raw_f16: bytes, shape: list[int]) -> tuple[list[int], bytes]:
    """Convert FP16 +/-1.0 Rademacher signs `[..., K]` into packed 1-bit `U32` `[..., K//32]`."""
    k_dim = shape[-1]
    if k_dim % 32 != 0:
        raise ValueError(f"K={k_dim} must be multiple of 32")
    u16 = array.array("H")
    u16.frombytes(raw_f16)
    if sys.byteorder != "little":
        u16.byteswap()
    n_words = len(u16) // 32
    out = array.array("I", [0]) * n_words
    for wi in range(n_words):
        base = wi * 32
        word = 0
        for bi in range(32):
            h = u16[base + bi]
            if h == 0xBC00:
                word |= 1 << bi
            elif h != 0x3C00:
                raise ValueError(f"Non-Rademacher FP16 value 0x{h:04x} in signs at {base + bi}")
        out[wi] = word
    if sys.byteorder != "little":
        out.byteswap()
    return list(shape[:-1]) + [k_dim // 32], out.tobytes()


def fold_row_scales_f32(raw_f32: bytes, cb_id: int, rate_x2: int, cb_scale: float | None = None) -> bytes:
    """Fold `(cb_scale / rms(m_i8)) * 128.0` into FP32 s_row -> s_row_eff."""
    _, rms = build_signed_i8_lut(cb_id)
    sc = DEFAULT_CB_SCALE[rate_x2] if cb_scale is None else cb_scale
    mult = float((sc / rms) * UTQ_SCALE_FACTOR)
    arr = array.array("f")
    arr.frombytes(raw_f32)
    if sys.byteorder != "little":
        arr.byteswap()
    for i in range(len(arr)):
        arr[i] = arr[i] * mult
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()
