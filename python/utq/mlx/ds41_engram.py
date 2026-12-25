# SPDX-License-Identifier: Apache-2.0
"""Zero-RAM mmap DeepSeek-V4.1 Engram offload and selective safetensors shard reader for MLX."""
from __future__ import annotations

import math
import pathlib
import re
from typing import Any

from .._core.env import env_bool
from .._core.paths import read_safetensors_header
from ._state import _pkg
from .ple_fp8 import _find_model_layers

_OFFLOADED_ENGRAM_CLS: type | None = None

_ST_ITEMSIZE: dict[str, int] = {
    "U32": 4, "I32": 4, "I64": 8, "U8": 1, "I8": 1,
    "F8_E4M3": 1, "F8_E4M3FN": 1, "F8_E8M0": 1, "F8_E8M0FNU": 1,
    "BF16": 2, "F16": 2, "F32": 4,
}
_ENGRAM_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})
_ENGRAM_MXFP_W_DTYPES = frozenset({"F8_E4M3", "F8_E4M3FN", "U8", "I8"})
_ENGRAM_MXFP_S_DTYPES = frozenset({"F8_E8M0", "F8_E8M0FNU", "U8"})
_ENGRAM_OMLX_FP8_W_DTYPES = frozenset({"F8_E4M3", "F8_E4M3FN"})
_ENGRAM_OMLX_FP8_S_DTYPES = frozenset({"F8_E8M0", "F8_E8M0FNU"})


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _validate_st_tensor_span(
    info: Any,
    path: pathlib.Path,
    payload_off: int,
    fsize: int,
    allowed_dtypes: Any,
    *,
    label: str = "tensor",
    expected_ndim: int | None = None,
    positive_dims: bool = False,
) -> tuple[str, list[int], int, int]:
    """Validate safetensors tensor metadata, shape, byte count, and file bounds fail-closed."""
    if not isinstance(info, dict):
        raise ValueError(f"Invalid safetensors descriptor for {label} in {path}")
    dt = str(info.get("dtype") or "")
    if dt not in allowed_dtypes or dt not in _ST_ITEMSIZE:
        raise ValueError(f"Unsupported safetensors dtype {dt!r} for {label} in {path}")
    raw_shape = info.get("shape")
    if not isinstance(raw_shape, list) or not all(_is_strict_int(d) for d in raw_shape):
        raise ValueError(f"Invalid safetensors shape {raw_shape!r} for {label} in {path}")
    if expected_ndim is not None and len(raw_shape) != expected_ndim:
        raise ValueError(f"Expected {expected_ndim}D shape for {label} in {path}, got {raw_shape!r}")
    if any(d <= 0 if positive_dims else d < 0 for d in raw_shape):
        raise ValueError(f"Out-of-range safetensors shape {raw_shape!r} for {label} in {path}")
    offs = info.get("data_offsets")
    if not isinstance(offs, list) or len(offs) != 2 or not all(_is_strict_int(o) for o in offs):
        raise ValueError(f"Invalid safetensors data_offsets {offs!r} for {label} in {path}")
    lo, hi = offs[0], offs[1]
    if payload_off < 0 or lo < 0 or hi < lo or payload_off + hi > fsize:
        raise ValueError(f"Out-of-bounds safetensors payload span [{lo}, {hi}] (file={fsize}) for {label} in {path}")
    nbytes = math.prod(raw_shape) * _ST_ITEMSIZE[dt]
    if (hi - lo) != nbytes:
        raise ValueError(f"Safetensors byte span {hi - lo} != expected {nbytes} for {label} in {path}")
    return dt, list(raw_shape), lo, hi


def validate_engram_descriptors(
    weight_file: pathlib.Path,
    weight_info: Any,
    weight_payload_off: int,
    scale_file: pathlib.Path | None,
    scale_info: Any | None,
    scale_payload_off: int = 0,
    *,
    bias_file: pathlib.Path | None = None,
    bias_info: Any | None = None,
    bias_payload_off: int = 0,
    expected_dims: int | None = None,
    require_same_bias_shard: bool = False,
    omlx_native: bool = False,
    expected_affine_bits: int | None = None,
    expected_affine_group_size: int | None = None,
) -> dict[str, Any]:
    """Validate DS4.1 Engram weight/scale/bias descriptors, dtypes, shapes, and file bounds."""
    wf = pathlib.Path(weight_file)
    w_dt, w_sh, w_lo, _ = _validate_st_tensor_span(
        weight_info, wf, int(weight_payload_off), wf.stat().st_size, _ST_ITEMSIZE,
        label="engram.weight", expected_ndim=2, positive_dims=True,
    )
    rows, raw_cols = w_sh
    if scale_info is None:
        if bias_info is not None:
            raise ValueError("DS4.1 Engram bias tensor supplied without scale tensor")
        if w_dt not in _ENGRAM_FLOAT_DTYPES:
            raise ValueError(f"Unscaled DS4.1 Engram requires float dtype {_ENGRAM_FLOAT_DTYPES}, got {w_dt!r}")
        if expected_dims is not None and raw_cols != int(expected_dims):
            raise ValueError(f"Unscaled DS4.1 Engram dims {raw_cols} != expected {expected_dims}")
        return {
            "mode": None, "w_dtype": w_dt, "rows": rows, "raw_cols": raw_cols, "dims": raw_cols,
            "bits": 16, "group_size": 32, "w_lo": w_lo, "s_info": None, "b_info": None,
        }

    sf = pathlib.Path(scale_file or wf)
    s_dt, s_sh, s_lo, _ = _validate_st_tensor_span(
        scale_info, sf, int(scale_payload_off), sf.stat().st_size, _ST_ITEMSIZE,
        label="engram.scale", expected_ndim=2, positive_dims=True,
    )
    if s_sh[0] != rows:
        raise ValueError(f"DS4.1 Engram scale rows {s_sh[0]} != weight rows {rows}")

    if w_dt in _ENGRAM_MXFP_W_DTYPES and s_dt in _ENGRAM_MXFP_S_DTYPES:
        if bias_info is not None:
            raise ValueError(f"MXFP DS4.1 Engram ({w_dt}, {s_dt}) does not permit bias tensor")
        if raw_cols % 4 != 0:
            raise ValueError(f"DS4.1 Engram packed width {raw_cols} not divisible by 4")
        if raw_cols % 32 == 0 and s_sh[1] == raw_cols // 32:
            mode, bits, dims = "mxfp8", 8, raw_cols
        elif raw_cols % 16 == 0 and s_sh[1] == raw_cols // 16:
            mode, bits, dims = "mxfp4", 4, raw_cols * 2
        else:
            raise ValueError(f"DS4.1 Engram scale shape {s_sh} mismatches weight {w_sh}")
        if omlx_native and (
            mode != "mxfp8" or w_dt not in _ENGRAM_OMLX_FP8_W_DTYPES or s_dt not in _ENGRAM_OMLX_FP8_S_DTYPES
        ):
            raise ValueError(f"Native oMLX DiskEngramEmbedding rejects ({mode}, {w_dt!r}, {s_dt!r})")
        if expected_dims is not None and dims != int(expected_dims):
            raise ValueError(f"DS4.1 Engram dims {dims} != expected {expected_dims}")
        return {
            "mode": mode, "w_dtype": w_dt, "rows": rows, "raw_cols": raw_cols, "dims": dims,
            "bits": bits, "group_size": 32, "w_lo": w_lo,
            "s_info": (sf, s_dt, s_sh, s_lo, int(scale_payload_off)), "b_info": None,
        }

    if w_dt == "U32" and s_dt in _ENGRAM_FLOAT_DTYPES and bias_info is not None:
        bf = pathlib.Path(bias_file or sf)
        if require_same_bias_shard and bf.resolve() != sf.resolve():
            raise ValueError(f"Affine DS4.1 Engram biases ({bf}) must share scales shard ({sf})")
        b_dt, b_sh, b_lo, _ = _validate_st_tensor_span(
            bias_info, bf, int(bias_payload_off), bf.stat().st_size, _ENGRAM_FLOAT_DTYPES,
            label="engram.biases", expected_ndim=2, positive_dims=True,
        )
        if b_sh != s_sh or b_dt != s_dt:
            raise ValueError(f"Affine DS4.1 Engram biases ({b_dt}, {b_sh}) != scales ({s_dt}, {s_sh})")
        dims = int(expected_dims) if expected_dims is not None else raw_cols * 8
        if dims <= 0 or dims % s_sh[1] != 0 or (32 * raw_cols) % dims != 0:
            raise ValueError(f"Invalid affine Engram shapes: {w_sh}, {s_sh}, dims={dims}")
        group_size, bits = dims // s_sh[1], (32 * raw_cols) // dims
        if bits not in (2, 4, 8) or group_size not in (32, 64, 128):
            raise ValueError(f"Unsupported affine Engram (bits={bits}, group_size={group_size})")
        if omlx_native and (
            expected_affine_bits is None or expected_affine_group_size is None
            or bits != int(expected_affine_bits) or group_size != int(expected_affine_group_size)
        ):
            raise ValueError(
                f"Affine DS4.1 Engram ({bits}b, g={group_size}) != config "
                f"({expected_affine_bits}b, g={expected_affine_group_size})"
            )
        return {
            "mode": "affine", "w_dtype": w_dt, "rows": rows, "raw_cols": raw_cols, "dims": dims,
            "bits": bits, "group_size": group_size, "w_lo": w_lo,
            "s_info": (sf, s_dt, s_sh, s_lo, int(scale_payload_off)),
            "b_info": (bf, b_dt, b_sh, b_lo, int(bias_payload_off)),
        }

    raise ValueError(f"Unsupported DS4.1 Engram quantization pair ({w_dt!r}, {s_dt!r}, bias={bias_info is not None})")

_ENGRAM_WEIGHT_RX = re.compile(
    r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?layers\.(\d+)\.engram\.embed\.weight$"
)
_ENGRAM_SCALE_RX = re.compile(
    r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?layers\.(\d+)\.engram\.embed\.scales?$"
)
_ENGRAM_BIAS_RX = re.compile(
    r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?layers\.(\d+)\.engram\.embed\.biases$"
)


def is_ds41_engram_key(key: str) -> bool:
    """Return True iff `key` belongs to a DeepSeek-V4.1 Engram embedding table."""
    return bool(
        _ENGRAM_WEIGHT_RX.match(key) or _ENGRAM_SCALE_RX.match(key) or _ENGRAM_BIAS_RX.match(key)
    )


def _get_offloaded_utq_engram_cls() -> type:
    """Lazily construct and cache `OffloadedUTQEngramEmbedding(mlx.nn.Module)`."""
    global _OFFLOADED_ENGRAM_CLS
    if _OFFLOADED_ENGRAM_CLS is not None:
        return _OFFLOADED_ENGRAM_CLS

    mx, nn = _pkg()._require_mlx()
    import numpy as np

    _NP_DTYPES = {
        "U32": np.uint32,
        "U8": np.uint8,
        "I8": np.uint8,
        "F8_E4M3": np.uint8,
        "F8_E4M3FN": np.uint8,
        "F8_E8M0": np.uint8,
        "F8_E8M0FNU": np.uint8,
        "BF16": np.uint16,
        "F16": np.float16,
        "F32": np.float32,
    }

    class OffloadedUTQEngramEmbedding(nn.Module):
        """Zero-RAM `np.memmap` DS4.1 Engram table (`F8_E4M3` + `F8_E8M0` or affine) with on-the-fly dequant."""

        def __init__(
            self,
            weight_file: pathlib.Path,
            weight_info: dict[str, Any],
            weight_payload_off: int,
            scale_file: pathlib.Path | None = None,
            scale_info: dict[str, Any] | None = None,
            scale_payload_off: int = 0,
            *,
            bias_file: pathlib.Path | None = None,
            bias_info: dict[str, Any] | None = None,
            bias_payload_off: int = 0,
            expected_dims: int | None = None,
            resident: bool = False,
        ) -> None:
            super().__init__()
            spec = validate_engram_descriptors(
                weight_file, weight_info, weight_payload_off,
                scale_file, scale_info, scale_payload_off,
                bias_file=bias_file, bias_info=bias_info, bias_payload_off=bias_payload_off,
                expected_dims=expected_dims,
            )
            mode, w_dtype = spec["mode"], spec["w_dtype"]
            rows, raw_cols, dims = spec["rows"], spec["raw_cols"], spec["dims"]
            bits, group_size, w_start = spec["bits"], spec["group_size"], spec["w_lo"]
            mm_shape = (rows, raw_cols // 4) if mode in ("mxfp8", "mxfp4") else (rows, raw_cols)
            mm_dtype = np.dtype(np.uint32) if mode in ("mxfp8", "mxfp4") else np.dtype(_NP_DTYPES[w_dtype])
            w_mm = np.memmap(
                pathlib.Path(weight_file), mode="r", dtype=mm_dtype,
                offset=int(weight_payload_off) + w_start, shape=mm_shape,
            )

            s_mm, s_mx_dtype = None, None
            if spec["s_info"] is not None:
                sf, s_dt, s_sh, s_lo, s_poff = spec["s_info"]
                s_mm = np.memmap(
                    sf, mode="r", dtype=np.dtype(_NP_DTYPES[s_dt]), offset=s_poff + s_lo, shape=tuple(s_sh)
                )
                if mode in ("mxfp8", "mxfp4"):
                    s_mx_dtype = mx.uint8
                else:
                    s_mx_dtype = mx.bfloat16 if s_dt == "BF16" else (mx.float16 if s_dt == "F16" else mx.float32)

            b_mm, b_mx_dtype = None, None
            if spec["b_info"] is not None:
                bf, b_dt, b_sh, b_lo, b_poff = spec["b_info"]
                b_mm = np.memmap(
                    bf, mode="r", dtype=np.dtype(_NP_DTYPES[b_dt]), offset=b_poff + b_lo, shape=tuple(b_sh)
                )
                b_mx_dtype = mx.bfloat16 if b_dt == "BF16" else (mx.float16 if b_dt == "F16" else mx.float32)

            if resident:
                w_mm = np.array(w_mm, copy=True)
                if s_mm is not None:
                    s_mm = np.array(s_mm, copy=True)
                if b_mm is not None:
                    b_mm = np.array(b_mm, copy=True)

            # Store arrays via object.__setattr__ so model.parameters() omits 188.8 GiB tables.
            object.__setattr__(self, "_w_mm", w_mm)
            object.__setattr__(self, "_s_mm", s_mm)
            object.__setattr__(self, "_b_mm", b_mm)
            object.__setattr__(self, "_s_mx_dtype", s_mx_dtype)
            object.__setattr__(self, "_b_mx_dtype", b_mx_dtype)
            object.__setattr__(self, "_w_dtype_tag", w_dtype)
            object.__setattr__(self, "_mode", mode)
            object.__setattr__(self, "_bits", bits)
            object.__setattr__(self, "_group_size", group_size)
            object.__setattr__(self, "_num_rows", rows)
            object.__setattr__(self, "_dims", dims)
            object.__setattr__(self, "_resident", bool(resident))

        @property
        def num_embeddings(self) -> int:
            return int(self._num_rows)

        @property
        def dims(self) -> int:
            return int(self._dims)

        def _extra_repr(self) -> str:
            st = "resident" if self._resident else "mmap"
            return f"{self._num_rows}, {self._dims}, mode={self._mode or self._w_dtype_tag}, storage={st}"

        def __call__(self, indices: Any) -> Any:
            idx_np = np.asarray(indices, dtype=np.intp)
            if idx_np.size == 0:
                return mx.zeros((*idx_np.shape, self._dims), dtype=mx.bfloat16)
            if int(idx_np.min()) < 0 or int(idx_np.max()) >= self._num_rows:
                raise IndexError(f"OffloadedUTQEngramEmbedding index out of range [0, {self._num_rows})")
            w_raw = np.ascontiguousarray(self._w_mm[idx_np])
            if self._mode is None:
                arr = mx.array(w_raw)
                return arr.view(mx.bfloat16, stream=mx.cpu) if self._w_dtype_tag == "BF16" else arr.astype(mx.bfloat16)
            w_mx = mx.array(w_raw, dtype=mx.uint32)
            s_mx = mx.array(np.ascontiguousarray(self._s_mm[idx_np]))
            if self._s_mx_dtype is not None and s_mx.dtype != self._s_mx_dtype:
                s_mx = s_mx.view(self._s_mx_dtype, stream=mx.cpu)
            b_mx = None
            if self._b_mm is not None:
                b_mx = mx.array(np.ascontiguousarray(self._b_mm[idx_np]))
                if self._b_mx_dtype is not None and b_mx.dtype != self._b_mx_dtype:
                    b_mx = b_mx.view(self._b_mx_dtype, stream=mx.cpu)
            return mx.dequantize(
                w_mx, scales=s_mx, biases=b_mx, group_size=self._group_size,
                bits=self._bits, mode=self._mode, dtype=mx.bfloat16,
            )

    OffloadedUTQEngramEmbedding.__module__ = "utq.mlx"
    OffloadedUTQEngramEmbedding.__qualname__ = "OffloadedUTQEngramEmbedding"
    _OFFLOADED_ENGRAM_CLS = OffloadedUTQEngramEmbedding
    return OffloadedUTQEngramEmbedding


def prepare_mlx_engram_offload(
    model: Any,
    shard_paths: list[pathlib.Path],
    *,
    force_offload: bool = False,
    allowed_layers: set[int] | None = None,
) -> tuple[set[pathlib.Path], set[str]]:
    """Bind memory-mapped `OffloadedUTQEngramEmbedding` views BEFORE `mx.load()` / `sanitize()` for DS4.1 Engram."""
    layers = _find_model_layers(model)
    engram_layers = {
        lid: getattr(layer, "engram")
        for lid, layer in enumerate(layers)
        if getattr(layer, "engram", None) is not None and hasattr(getattr(layer, "engram"), "embed")
    }
    if not engram_layers or not shard_paths:
        if allowed_layers:
            raise ValueError(
                f"DS4.1 MLX skeleton missing engram.embed module(s) for required layer(s) {sorted(allowed_layers)}"
            )
        return set(), set()

    file_keys: dict[pathlib.Path, list[str]] = {}
    weights_by_layer: dict[int, tuple[str, pathlib.Path, dict[str, Any], int]] = {}
    scales_by_layer: dict[int, tuple[str, pathlib.Path, dict[str, Any], int]] = {}
    biases_by_layer: dict[int, tuple[str, pathlib.Path, dict[str, Any], int]] = {}

    for sp in shard_paths:
        if not sp.is_file():
            continue
        hdr, payload_off, _ = read_safetensors_header(sp)
        keys = [k for k in hdr if k != "__metadata__"]
        file_keys[sp] = keys
        for k in keys:
            tinfo = hdr[k]
            if not isinstance(tinfo, dict):
                continue
            mw = _ENGRAM_WEIGHT_RX.match(k)
            if mw is not None:
                lid = int(mw.group(1))
                if allowed_layers is not None and lid not in allowed_layers:
                    continue
                if lid in weights_by_layer:
                    raise ValueError(f"Duplicate DS4.1 Engram weight descriptor for layer {lid}: {k!r}")
                weights_by_layer[lid] = (k, sp, tinfo, payload_off)
                continue
            ms = _ENGRAM_SCALE_RX.match(k)
            if ms is not None:
                lid = int(ms.group(1))
                if allowed_layers is not None and lid not in allowed_layers:
                    continue
                if lid in scales_by_layer:
                    raise ValueError(f"Duplicate DS4.1 Engram scale descriptor for layer {lid}: {k!r}")
                scales_by_layer[lid] = (k, sp, tinfo, payload_off)
                continue
            mb = _ENGRAM_BIAS_RX.match(k)
            if mb is not None:
                lid = int(mb.group(1))
                if allowed_layers is not None and lid not in allowed_layers:
                    continue
                if lid in biases_by_layer:
                    raise ValueError(f"Duplicate DS4.1 Engram bias descriptor for layer {lid}: {k!r}")
                biases_by_layer[lid] = (k, sp, tinfo, payload_off)

    orphan = (set(scales_by_layer) | set(biases_by_layer)) - set(weights_by_layer)
    if orphan:
        raise ValueError(f"Incomplete DS4.1 Engram descriptors without '.weight' for layer(s) {sorted(orphan)}")

    if not weights_by_layer:
        if allowed_layers:
            raise ValueError(f"External DS4.1 Engram shards missing required layer(s) {sorted(allowed_layers)}")
        return set(), set()

    eng_cls = _get_offloaded_utq_engram_cls()
    resident = env_bool("UTQ_MLX_RESIDENT_ENGRAM", False)
    handled_keys: set[str] = set()
    bound_layers: set[int] = set()

    for lid, (wk, wsp, wtinfo, woff) in sorted(weights_by_layer.items()):
        eng = engram_layers.get(lid)
        if eng is None:
            if allowed_layers is not None:
                raise ValueError(f"DS4.1 MLX skeleton missing engram.embed module for layer {lid}")
            continue
        sc = scales_by_layer.get(lid)
        bi = biases_by_layer.get(lid)
        exp_w = getattr(getattr(eng, "embed", None), "weight", None)
        exp_dims = int(exp_w.shape[1]) if exp_w is not None else None
        # Validate EVERY recognized Engram descriptor before deciding whether to offload or pass through.
        v_spec = validate_engram_descriptors(
            wsp, wtinfo, woff,
            sc[1] if sc else None, sc[2] if sc else None, sc[3] if sc else 0,
            bias_file=bi[1] if bi else None, bias_info=bi[2] if bi else None,
            bias_payload_off=bi[3] if bi else 0, expected_dims=exp_dims,
        )
        if exp_w is not None and (int(exp_w.shape[0]), int(exp_w.shape[1])) != (v_spec["rows"], v_spec["dims"]):
            raise ValueError(
                f"DS4.1 Engram layer {lid} shape {(v_spec['rows'], v_spec['dims'])} "
                f"!= skeleton {tuple(int(d) for d in exp_w.shape)}"
            )
        pure_engram_shard = bool(file_keys.get(wsp)) and all(is_ds41_engram_key(k) for k in file_keys[wsp])
        if sc is None and not pure_engram_shard and not force_offload:
            continue
        offloaded = eng_cls(
            wsp, wtinfo, woff,
            sc[1] if sc else None, sc[2] if sc else None, sc[3] if sc else 0,
            bias_file=bi[1] if bi else None, bias_info=bi[2] if bi else None,
            bias_payload_off=bi[3] if bi else 0, expected_dims=exp_dims, resident=resident,
        )
        eng.embed = offloaded
        bound_layers.add(lid)
        handled_keys.add(wk)
        if sc is not None:
            handled_keys.add(sc[0])
        if bi is not None:
            handled_keys.add(bi[0])

    if allowed_layers is not None and bound_layers != allowed_layers:
        raise ValueError(
            f"Incomplete external DS4.1 Engram attachment: bound {sorted(bound_layers)}, expected {sorted(allowed_layers)}"
        )

    skip_files = {sp for sp, keys in file_keys.items() if keys and all(k in handled_keys for k in keys)}
    return skip_files, handled_keys


def load_safetensors_selected_mlx(
    mx: Any,
    shard_path: pathlib.Path,
    *,
    exclude_keys: set[str],
    predicate: Any = None,
) -> dict[str, Any]:
    """Read only non-excluded tensors from a safetensors shard without faulting huge skipped tables."""
    import numpy as np

    hdr, payload_off, _ = read_safetensors_header(shard_path)
    keep = [
        (k, info) for k, info in hdr.items()
        if k != "__metadata__" and isinstance(info, dict) and k not in exclude_keys
        and (predicate is None or predicate(k))
    ]
    if not keep:
        return {}
    _DT = {
        "BF16": (np.uint16, "bfloat16"), "F16": (np.float16, "float16"), "F32": (np.float32, "float32"),
        "U32": (np.uint32, "uint32"), "I32": (np.int32, "int32"), "I64": (np.int64, "int64"),
        "U8": (np.uint8, "uint8"), "I8": (np.int8, "int8"),
        "F8_E4M3": (np.uint8, "uint8"), "F8_E4M3FN": (np.uint8, "uint8"),
        "F8_E8M0": (np.uint8, "uint8"), "F8_E8M0FNU": (np.uint8, "uint8"),
    }
    out: dict[str, Any] = {}
    fsize = shard_path.stat().st_size
    if payload_off < 0 or payload_off > fsize:
        raise ValueError(f"Invalid safetensors header payload offset {payload_off} for {shard_path} (size={fsize})")
    with open(shard_path, "rb") as fh:
        for k, info in keep:
            dt_tag, shape, start, end = _validate_st_tensor_span(info, shard_path, payload_off, fsize, _DT, label=k)
            np_dt, mx_attr = _DT[dt_tag]
            mx_dt = getattr(mx, mx_attr)
            fh.seek(payload_off + start)
            raw = fh.read(end - start)
            if len(raw) != (end - start):
                raise ValueError(f"Truncated read for tensor {k!r} in {shard_path}: got {len(raw)} != {end - start}")
            arr_np = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
            arr = mx.array(arr_np)
            if dt_tag == "BF16":
                arr = arr.view(mx.bfloat16, stream=mx.cpu)
            elif arr.dtype != mx_dt:
                arr = arr.astype(mx_dt)
            out[k] = arr
    return out
