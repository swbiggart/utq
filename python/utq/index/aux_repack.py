# SPDX-License-Identifier: Apache-2.0
"""Vectorized additive passthrough repackers (`int8_gs64`, `nf4_ple_gs64`, `nf4_mtp_gs64`)."""
from __future__ import annotations

import json
import math
import pathlib
import re
import struct
import tempfile
from typing import Any, Callable

from .._core.model_specs import is_replaced_by_utq
from .._core.paths import assert_contained_file, read_safetensors_header, validate_safe_rel_path
from ..pack.aux_quant import (
    aux_scale_key_for_weight,
    is_int8_gs64_candidate,
    is_nf4_mtp_candidate,
)
from ..pack.constants import (
    NF4_LUT_F32,
    UTQ_ALIGN,
    UTQ_AUX_GROUP_SIZE,
    UTQ_FEATURE_NF4_PLE_GS64,
    UTQ_MAX_PASSTHROUGH_SHARD_BYTES,
    UTQ_MIN_READER_VERSION,
)
from ..pack.ple_fp8 import (
    _collect_base_ple_shapes,
    _scan_dir_shard_keys,
    _validate_ple_group_headers,
    extract_ple_embedding_dtype_from_config,
    is_ple_ngram_tensor_key,
)
from ..pack.writer import TensorWriteSpec, write_aligned_safetensors_streaming

_PLE_SHARD_W_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+)\.weight$")
_PLE_UNSHARDED_W_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding)\.weight$")
_PLE_UNSHARDED_SC_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding)\.weight_scale$")


def _raw_bytes_to_f32(raw: bytes, dtype: str, shape: list[int]) -> Any:
    import numpy as np

    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=False)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(shape)
    if dtype == "F8_E4M3":
        try:
            import torch

            t = torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn).reshape(shape)
            return t.float().numpy()
        except ImportError:
            u8 = np.frombuffer(raw, dtype=np.uint8)
            sign = ((u8 >> 7) & 1).astype(np.float32)
            exp = ((u8 >> 3) & 0x0F).astype(np.int32)
            man = (u8 & 0x07).astype(np.float32)
            val = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7))
            val = np.where((exp == 15) & (man == 7), np.nan, val)
            return np.where(sign > 0, -val, val).astype(np.float32).reshape(shape)
    raise ValueError(f"Unsupported source dtype for auxiliary quantization: {dtype!r}")


def quantize_int8_gs64_np(w_f32: Any) -> tuple[bytes, bytes, list[int], list[int]]:
    """Quantize float32 `[..., K]` (`K % 64 == 0`) to symmetric `I8` (IEEE ties-to-even) + `F16` scales."""
    import numpy as np

    arr = np.asarray(w_f32, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[-1] < UTQ_AUX_GROUP_SIZE or (arr.shape[-1] % UTQ_AUX_GROUP_SIZE) != 0:
        raise ValueError(f"int8_gs64 requires rank>=2 and K%64==0, got shape={arr.shape}")
    lead = arr.shape[:-1]
    k = arr.shape[-1]
    ng = k // UTQ_AUX_GROUP_SIZE
    grp = arr.reshape(*lead, ng, UTQ_AUX_GROUP_SIZE)
    amax = np.max(np.abs(grp), axis=-1)
    scales_f16 = (amax / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)[..., None]
    safe_s = np.where(scales_f32 > 0.0, scales_f32, np.float32(1.0))
    scaled = np.where(scales_f32 > 0.0, grp / safe_s, np.float32(0.0))
    q = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8).reshape(*lead, k)
    return (
        np.ascontiguousarray(q).tobytes(),
        np.ascontiguousarray(scales_f16, dtype="<f2").tobytes(),
        list(q.shape),
        list(scales_f16.shape),
    )


def dequantize_int8_gs64_np(q_i8: Any, scales_f16: Any) -> Any:
    """Dequantize `int8_gs64` `[..., K]` + `[..., K // 64]` to float32."""
    import numpy as np

    q = np.asarray(q_i8, dtype=np.float32)
    s = np.asarray(scales_f16, dtype=np.float32)
    return (q.reshape(*q.shape[:-1], s.shape[-1], UTQ_AUX_GROUP_SIZE) * s[..., None]).reshape(q.shape)


def quantize_nf4_gs64_np(w_f32: Any) -> tuple[bytes, bytes, list[int], list[int]]:
    """Quantize float32 `[..., K]` (`K % 64 == 0`) to packed `U8` NF4 nibbles + `F16` group-64 scales."""
    import numpy as np

    arr = np.asarray(w_f32, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[-1] < UTQ_AUX_GROUP_SIZE or (arr.shape[-1] % UTQ_AUX_GROUP_SIZE) != 0:
        raise ValueError(f"nf4_gs64 requires rank>=2 and K%64==0, got shape={arr.shape}")
    lead = arr.shape[:-1]
    k = arr.shape[-1]
    ng = k // UTQ_AUX_GROUP_SIZE
    grp = arr.reshape(*lead, ng, UTQ_AUX_GROUP_SIZE)
    amax = np.max(np.abs(grp), axis=-1)
    scales_f16 = amax.astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)[..., None]
    inv = np.where(scales_f32 > 0.0, 1.0 / np.where(scales_f32 > 0.0, scales_f32, 1.0), 0.0)
    norm = np.clip(grp * inv, -1.0, 1.0)
    lut = np.asarray(NF4_LUT_F32, dtype=np.float32)
    mids = 0.5 * (lut[:-1] + lut[1:])
    idx = np.searchsorted(mids, norm).astype(np.uint8)
    idx = np.where(scales_f32 > 0.0, idx, np.uint8(7)).reshape(*lead, k // 2, 2)
    packed = (idx[..., 0] | (idx[..., 1] << np.uint8(4))).astype(np.uint8)
    return (
        np.ascontiguousarray(packed).tobytes(),
        np.ascontiguousarray(scales_f16, dtype="<f2").tobytes(),
        list(packed.shape),
        list(scales_f16.shape),
    )


def dequantize_nf4_gs64_np(packed_u8: Any, scales_f16: Any) -> Any:
    """Dequantize `nf4_gs64` `U8 [..., K // 2]` + `F16 [..., K // 64]` to float32 `[..., K]`."""
    import numpy as np

    p = np.asarray(packed_u8, dtype=np.uint8)
    s = np.asarray(scales_f16, dtype=np.float32)
    lut = np.asarray(NF4_LUT_F32, dtype=np.float32)
    lo = lut[p & np.uint8(0x0F)]
    hi = lut[(p >> np.uint8(4)) & np.uint8(0x0F)]
    unpacked = np.stack((lo, hi), axis=-1).reshape(*p.shape[:-1], p.shape[-1] * 2)
    return (unpacked.reshape(*p.shape[:-1], s.shape[-1], UTQ_AUX_GROUP_SIZE) * s[..., None]).reshape(unpacked.shape)


def _stream_nf4_tensor_to_files(
    src_path: pathlib.Path,
    abs_start: int,
    nbytes: int,
    src_dtype: str,
    shape: list[int],
    p_path: pathlib.Path,
    s_path: pathlib.Path,
    scalar_scale: float = 1.0,
) -> None:
    """Stream-quantize a tensor to packed NF4 + F16 scale files with bounded chunk memory."""
    import numpy as np

    k = int(shape[-1])
    elem_b = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1}.get(src_dtype)
    if elem_b is None:
        raise ValueError(f"Unsupported source dtype for NF4 streaming: {src_dtype!r}")
    expected_nbytes = elem_b
    for d in shape:
        if int(d) <= 0:
            raise ValueError(f"Invalid NF4 source tensor shape {shape!r}")
        expected_nbytes *= int(d)
    if nbytes != expected_nbytes or abs_start < 0 or abs_start + nbytes > src_path.stat().st_size:
        raise ValueError(
            f"NF4 source span mismatch in {src_path.name}: start={abs_start}, nbytes={nbytes}, expected={expected_nbytes}"
        )
    if len(shape) == 2 and shape[0] > 65536:
        rows = int(shape[0])
        row_b = k * elem_b
        chunk_rows = 65536
        with open(src_path, "rb") as fh, open(p_path, "wb") as pf, open(s_path, "wb") as sf:
            for r0 in range(0, rows, chunk_rows):
                rc = min(chunk_rows, rows - r0)
                fh.seek(abs_start + r0 * row_b)
                w = _raw_bytes_to_f32(fh.read(rc * row_b), src_dtype, [rc, k])
                if scalar_scale != 1.0:
                    w = w * np.float32(scalar_scale)
                pb, sb, _, _ = quantize_nf4_gs64_np(w)
                pf.write(pb)
                sf.write(sb)
        return
    with open(src_path, "rb") as fh:
        fh.seek(abs_start)
        raw = fh.read(nbytes)
    w = _raw_bytes_to_f32(raw, src_dtype, shape)
    if scalar_scale != 1.0:
        w = w * np.float32(scalar_scale)
    pb, sb, _, _ = quantize_nf4_gs64_np(w)
    p_path.write_bytes(pb)
    s_path.write_bytes(sb)


def _file_streamer(path: pathlib.Path, *, unlink_after: bool = False) -> Callable[[Any], int]:
    def _write(dst: Any) -> int:
        written = 0
        try:
            with open(path, "rb") as src:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
                    written += len(chunk)
        finally:
            if unlink_after:
                path.unlink(missing_ok=True)
        return written

    return _write


def _lazy_nf4_streamers(
    src_path: pathlib.Path,
    abs_start: int,
    nbytes: int,
    src_dtype: str,
    shape: list[int],
    scalar_scale: float = 1.0,
) -> tuple[Callable[[Any], int], Callable[[Any], int]]:
    """Compute NF4 payload lazily when first written, keeping peak memory bounded to one tensor."""
    state: dict[str, Any] = {"tmp": None, "p": None, "s": None}

    def _ensure() -> tuple[pathlib.Path, pathlib.Path]:
        if state["p"] is None:
            td = tempfile.TemporaryDirectory(prefix="utq_nf4_")
            root = pathlib.Path(td.name)
            p_p, s_p = root / "w.bin", root / "s.bin"
            _stream_nf4_tensor_to_files(src_path, abs_start, nbytes, src_dtype, shape, p_p, s_p, scalar_scale)
            state["tmp"], state["p"], state["s"] = td, p_p, s_p
        return state["p"], state["s"]

    def _cleanup_if_done() -> None:
        if state["tmp"] is not None and not state["p"].exists() and not state["s"].exists():
            state["tmp"].cleanup()
            state["tmp"] = None

    def _write_p(dst: Any) -> int:
        p_p, _ = _ensure()
        try:
            return _file_streamer(p_p, unlink_after=True)(dst)
        finally:
            _cleanup_if_done()

    def _write_s(dst: Any) -> int:
        _, s_p = _ensure()
        try:
            return _file_streamer(s_p, unlink_after=True)(dst)
        finally:
            _cleanup_if_done()

    return _write_p, _write_s


def _lazy_int8_streamers(
    src_path: pathlib.Path, abs_start: int, nbytes: int, src_dtype: str, shape: list[int]
) -> tuple[Callable[[Any], int], Callable[[Any], int]]:
    """Compute INT8 payload lazily on shard emission and release immediately."""
    state: dict[str, bytes | None] = {"q": None, "s": None}

    def _ensure() -> None:
        if state["q"] is None and state["s"] is None:
            with open(src_path, "rb") as fh:
                fh.seek(abs_start)
                w_f32 = _raw_bytes_to_f32(fh.read(nbytes), src_dtype, shape)
            q_b, s_b, _, _ = quantize_int8_gs64_np(w_f32)
            state["q"], state["s"] = q_b, s_b

    def _write_q(dst: Any) -> int:
        _ensure()
        blob = state["q"] or b""
        state["q"] = None
        dst.write(blob)
        return len(blob)

    def _write_s(dst: Any) -> int:
        _ensure()
        blob = state["s"] or b""
        state["s"] = None
        dst.write(blob)
        return len(blob)

    return _write_q, _write_s


def _read_scalar_f32(src_path: pathlib.Path, abs_start: int, dtype: str) -> float:
    if dtype not in ("F32", "BF16", "F16"):
        raise ValueError(f"Unsupported scalar scale dtype {dtype!r}")
    with open(src_path, "rb") as fh:
        fh.seek(abs_start)
        if dtype == "F32":
            return float(struct.unpack("<f", fh.read(4))[0])
        raw = fh.read(2)
        if dtype == "BF16":
            u16 = struct.unpack("<H", raw)[0]
            return float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
        import numpy as np

        return float(np.frombuffer(raw, dtype="<f2")[0])


def stage_nf4_ple_shards(
    *,
    src_dir: pathlib.Path,
    out_dir: pathlib.Path,
    quantized_prefixes: set[str],
    base_dir: pathlib.Path | None = None,
    max_shard_bytes: int = UTQ_MAX_PASSTHROUGH_SHARD_BYTES,
) -> dict[str, Any]:
    """Validate and stream-quantize BF16/FP8 PLE N-gram shards from `src_dir` into 16 KiB-aligned `nf4_ple_gs64`."""
    shard_to_keys = _scan_dir_shard_keys(src_dir, "ple_nf4_src")
    scalar_scales: dict[str, float] = {}
    ple_headers: dict[str, dict[str, Any]] = {}
    weight_items: list[tuple[str, pathlib.Path, int, int, str, list[int], str]] = []

    _dt_sz = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "U8": 1, "I8": 1}
    for sname in sorted(shard_to_keys):
        v_errs: list[str] = []
        sp = validate_safe_rel_path(src_dir, sname, "ple_nf4_src", v_errs)
        if sp is None or not sp.is_file():
            raise ValueError("; ".join(v_errs) or f"Missing PLE source shard {sname}")
        hdr, data_start, fsize = read_safetensors_header(sp)
        for tk in sorted(shard_to_keys[sname]):
            if not is_ple_ngram_tensor_key(tk):
                continue
            if is_replaced_by_utq(tk, quantized_prefixes):
                raise ValueError(f"PLE tensor {tk!r} conflicts with a UTQ-quantized prefix")
            if tk in ple_headers:
                raise ValueError(f"PLE source {src_dir} contains duplicate tensor {tk!r}")
            if tk not in hdr or not isinstance(hdr[tk], dict):
                raise ValueError(f"PLE tensor {tk!r} listed in index but missing from {sname}")
            tinfo = hdr[tk]
            ple_headers[tk] = tinfo
            dt = str(tinfo.get("dtype") or "")
            sh = [int(d) for d in (tinfo.get("shape") or [])]
            offs = tinfo.get("data_offsets")
            if dt not in _dt_sz or not isinstance(offs, list) or len(offs) != 2:
                raise ValueError(f"Invalid PLE tensor header for {tk!r} in {sname}")
            a0, a1 = int(offs[0]), int(offs[1])
            exp_b = _dt_sz[dt]
            for d in sh:
                if d <= 0:
                    raise ValueError(f"Invalid PLE tensor shape {sh!r} for {tk!r}")
                exp_b *= d
            if a0 < 0 or a1 < a0 or (a1 - a0) != exp_b or data_start + a1 > fsize:
                raise ValueError(f"Invalid PLE tensor byte span [{a0}:{a1}] (expected {exp_b}B) for {tk!r} in {sname}")
            m_sc = _PLE_UNSHARDED_SC_RX.match(tk)
            if m_sc is not None and sh in ([], [1]):
                val = _read_scalar_f32(sp, data_start + a0, dt)
                if not math.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Invalid FP8 PLE scale {tk!r}={val!r}")
                scalar_scales[m_sc.group(1)] = val
                continue
            if _PLE_SHARD_W_RX.match(tk) or _PLE_UNSHARDED_W_RX.match(tk):
                pfx = tk.split(".shard_", 1)[0] if ".shard_" in tk else tk[:-7]
                weight_items.append((tk, sp, data_start + a0, a1 - a0, dt, sh, pfx))

    if not weight_items:
        raise ValueError(f"No PLE N-gram embedding weights found in {src_dir} for --ple-quant nf4_gs64")

    src_cfg_p = assert_contained_file(src_dir, "config.json", "ple_nf4_src")
    src_cfg = json.loads(src_cfg_p.read_text(encoding="utf-8")) if src_cfg_p is not None else {}
    decl_dt = extract_ple_embedding_dtype_from_config(src_cfg if isinstance(src_cfg, dict) else {})
    if decl_dt is None and any(w[4] == "F8_E4M3" for w in weight_items):
        decl_dt = "float8_e4m3fn"
    expected_split: int | None = None
    ref_base = base_dir if base_dir is not None else src_dir
    base_cfg_p = assert_contained_file(ref_base, "config.json", "ple_nf4_base")
    if base_cfg_p is not None:
        bcfg = json.loads(base_cfg_p.read_text(encoding="utf-8"))
        if isinstance(bcfg, dict):
            tc = bcfg.get("text_config") if isinstance(bcfg.get("text_config"), dict) else bcfg
            raw_sp = tc.get("split_ngram_parts") if isinstance(tc, dict) else None
            if isinstance(raw_sp, int) and not isinstance(raw_sp, bool) and raw_sp > 0:
                expected_split = raw_sp
    ple_errs: list[str] = []
    _validate_ple_group_headers(
        ple_headers, expected_split_parts=expected_split, declared_ple_dtype=decl_dt, errors=ple_errs
    )
    if ple_errs:
        raise ValueError(f"Invalid PLE source {src_dir} for --ple-quant nf4_gs64:\n  - " + "\n  - ".join(ple_errs))
    if base_dir is not None:
        for bk, bshape in sorted(_collect_base_ple_shapes(base_dir).items()):
            pinfo = ple_headers.get(bk)
            if pinfo is None:
                raise ValueError(f"PLE source {src_dir} is missing base PLE shard {bk!r}")
            pshape = [int(d) for d in pinfo.get("shape", [])]
            if pshape != bshape:
                raise ValueError(f"PLE source {src_dir} shape mismatch on {bk!r}: {pshape} != base {bshape}")

    pair_bins: list[list[tuple[str, pathlib.Path, int, int, str, list[int], float]]] = []
    cur_items: list[tuple[str, pathlib.Path, int, int, str, list[int], float]] = []
    cur_bytes = 0
    for tk, sp, abs_off, nbytes, dt, sh, pfx in weight_items:
        if len(sh) != 2 or sh[1] < UTQ_AUX_GROUP_SIZE or (sh[1] % UTQ_AUX_GROUP_SIZE) != 0:
            raise ValueError(f"PLE tensor {tk!r} shape {sh} incompatible with nf4_gs64 (D % 64 == 0)")
        if dt == "F8_E4M3":
            if pfx not in scalar_scales:
                raise ValueError(f"FP8 PLE tensor {tk!r} missing mandatory scalar scale '{pfx}.weight_scale'")
            sc = scalar_scales[pfx]
        else:
            sc = 1.0
        pb = sh[0] * (sh[1] // 2) + sh[0] * (sh[1] // UTQ_AUX_GROUP_SIZE) * 2
        if cur_items and cur_bytes + pb > max_shard_bytes:
            pair_bins.append(cur_items)
            cur_items, cur_bytes = [], 0
        cur_items.append((tk, sp, abs_off, nbytes, dt, sh, sc))
        cur_bytes += pb
    if cur_items:
        pair_bins.append(cur_items)

    meta = {
        "schema_version": "utq.v1",
        "min_reader_version": str(UTQ_MIN_READER_VERSION),
        "utq_role": "passthrough",
        "required_features_json": f'["{UTQ_FEATURE_NF4_PLE_GS64}"]',
    }
    emitted: list[tuple[pathlib.Path, list[str], bool]] = []
    emitted_names: set[str] = set()
    n_bins = len(pair_bins)
    for idx, items in enumerate(pair_bins, start=1):
        fname = (
            "model-utq-ple-nf4.safetensors"
            if n_bins == 1
            else f"model-utq-ple-nf4-{idx:05d}-of-{n_bins:05d}.safetensors"
        )
        out_p = out_dir / fname
        bspecs: list[TensorWriteSpec] = []
        for tk, sp, abs_off, nbytes, dt, sh, sc in items:
            p_src, s_src = _lazy_nf4_streamers(sp, abs_off, nbytes, dt, sh, sc)
            bspecs.append(TensorWriteSpec(name=tk, dtype="U8", shape=[sh[0], sh[1] // 2], source=p_src))
            bspecs.append(
                TensorWriteSpec(
                    name=aux_scale_key_for_weight(tk),
                    dtype="F16",
                    shape=[sh[0], sh[1] // UTQ_AUX_GROUP_SIZE],
                    source=s_src,
                )
            )
        write_aligned_safetensors_streaming(out_p, bspecs, metadata=meta, align=UTQ_ALIGN)
        emitted.append((out_p, sorted(s.name for s in bspecs), False))
        emitted_names.add(fname)

    for old in sorted(out_dir.glob("model-utq-ple-*.safetensors")):
        if old.name not in emitted_names:
            old.unlink(missing_ok=True)
    return {
        "ple_embedding_dtype": "nf4_gs64",
        "verbatim_passthrough_shards": [],
        "emitted_records": emitted,
    }


def build_aux_passthrough_transformer(
    *,
    passthrough_quant: str = "none",
    mtp_quant: str = "none",
) -> tuple[Callable[[str, pathlib.Path, int, int, str, list[int]], list[TensorWriteSpec] | None], dict[str, list[str]]]:
    """Return a lazy streaming passthrough transform callback + tracker dict for `int8_gs64` / `nf4_mtp_gs64`."""
    if passthrough_quant not in ("none", "int8_gs64"):
        raise ValueError(f"Unsupported passthrough_quant={passthrough_quant!r} (expected 'none' or 'int8_gs64')")
    if mtp_quant not in ("none", "nf4_gs64"):
        raise ValueError(f"Unsupported mtp_quant={mtp_quant!r} (expected 'none' or 'nf4_gs64')")
    recorded: dict[str, list[str]] = {"int8_gs64": [], "nf4_mtp_gs64": []}

    def _transform(
        tname: str, src_path: pathlib.Path, abs_start: int, nbytes: int, dtype: str, shape: list[int]
    ) -> list[TensorWriteSpec] | None:
        if passthrough_quant == "int8_gs64" and is_int8_gs64_candidate(tname, shape, dtype):
            q_src, s_src = _lazy_int8_streamers(src_path, abs_start, nbytes, dtype, shape)
            recorded["int8_gs64"].append(tname)
            return [
                TensorWriteSpec(name=tname, dtype="I8", shape=list(shape), source=q_src),
                TensorWriteSpec(
                    name=aux_scale_key_for_weight(tname),
                    dtype="F16",
                    shape=[*shape[:-1], shape[-1] // UTQ_AUX_GROUP_SIZE],
                    source=s_src,
                ),
            ]
        if mtp_quant == "nf4_gs64" and is_nf4_mtp_candidate(tname, shape, dtype):
            p_src, s_src = _lazy_nf4_streamers(src_path, abs_start, nbytes, dtype, shape)
            recorded["nf4_mtp_gs64"].append(tname)
            return [
                TensorWriteSpec(name=tname, dtype="U8", shape=[*shape[:-1], shape[-1] // 2], source=p_src),
                TensorWriteSpec(
                    name=aux_scale_key_for_weight(tname),
                    dtype="F16",
                    shape=[*shape[:-1], shape[-1] // UTQ_AUX_GROUP_SIZE],
                    source=s_src,
                ),
            ]
        return None

    return _transform, recorded
