# SPDX-License-Identifier: Apache-2.0
"""Apple Silicon Metal execution of additive `utq.v1` aux passthrough tensors.

- `UTQMLXInt8Linear` (`int8_gs64`): row-invariant fused Metal GEMV for `M <= 16` rows
  (`M=1` decode is bit-identical to every row of an `M=2..16` verify block) and Metal
  dequantization + `mx.matmul` (M5+ Metal 4 NAX GEMM inside MLX) for prefill.
- `OffloadedNF4NGramEmbedding` / `ResidentNF4NGramEmbedding` (`nf4_ple_gs64`): demand-paged
  `np.memmap` SSD rows or device-resident `U8` + `F16` tables with a fused Metal NF4 gather.
- `dequantize_int8_gs64_mlx` / `dequantize_nf4_gs64_mlx` (`nf4_mtp_gs64` 2D and 3D tensors).
"""
from __future__ import annotations

import math
import pathlib
from typing import Any

from .._native_mlx import load_mlx_shader
from ..pack.constants import NF4_LUT_F32, UTQ_AUX_GROUP_SIZE
from ._state import _pkg

INT8_GEMV_MAX_ROWS = 16
_GEMV_MB = 8
_AUX_KERNELS: dict[str, Any] = {}
_NF4_LUT: list[Any] = []
_INT8_LINEAR_CLS: type | None = None
_OFFLOADED_NF4_CLS: type | None = None
_RESIDENT_NF4_CLS: type | None = None


def _get_aux_kernels() -> dict[str, Any]:
    """Lazily compile/cache the `aux_quant.metal` `mx.fast.metal_kernel` handles."""
    if _AUX_KERNELS:
        return _AUX_KERNELS
    mx, _ = _pkg()._require_mlx()
    hdr = load_mlx_shader("_UTQ_MLX_AUX_HEADER")
    specs = (
        ("i8_gemv", ["x", "w", "scales", "params"], ["y"], "_UTQ_MLX_AUX_I8_GEMV_SRC"),
        ("i8_dequant", ["w", "scales", "params"], ["out"], "_UTQ_MLX_AUX_I8_DEQUANT_SRC"),
        ("nf4_dequant", ["packed", "scales", "lut", "params"], ["out"], "_UTQ_MLX_AUX_NF4_DEQUANT_SRC"),
        ("i8_gather", ["w", "scales", "idx", "params"], ["out"], "_UTQ_MLX_AUX_I8_GATHER_SRC"),
        ("nf4_gather", ["packed", "scales", "idx", "lut", "params"], ["out"], "_UTQ_MLX_AUX_NF4_GATHER_SRC"),
    )
    for key, inputs, outputs, section in specs:
        _AUX_KERNELS[key] = mx.fast.metal_kernel(
            name=f"utq_mlx_aux_{key}",
            input_names=inputs,
            output_names=outputs,
            header=hdr,
            source=load_mlx_shader(section),
            ensure_row_contiguous=True,
        )
    return _AUX_KERNELS


def _nf4_lut(mx: Any) -> Any:
    if not _NF4_LUT:
        lut = mx.array(list(NF4_LUT_F32), dtype=mx.float32)
        mx.eval(lut)
        _NF4_LUT.append(lut)
    return _NF4_LUT[0]


def _float_out_dtype(mx: Any, dtype: Any) -> Any:
    return dtype if dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.float32


def _check_group_shapes(w_shape: tuple[int, ...], s_shape: tuple[int, ...], k: int, label: str) -> None:
    if len(w_shape) < 2 or k < UTQ_AUX_GROUP_SIZE or k % UTQ_AUX_GROUP_SIZE != 0:
        raise ValueError(f"{label} requires rank>=2 and K%64==0, got weight shape {w_shape}")
    exp = (*w_shape[:-1], k // UTQ_AUX_GROUP_SIZE)
    if tuple(s_shape) != exp:
        raise ValueError(f"{label} scale shape {tuple(s_shape)} != expected {exp}")


def dequantize_int8_gs64_mlx(weight: Any, weight_scale: Any, out_dtype: Any = None) -> Any:
    """Dequantize `int8_gs64` `I8 [..., K]` + `F16 [..., K // 64]` on Metal (FP32 multiply)."""
    mx, _ = _pkg()._require_mlx()
    if weight.dtype != mx.int8:
        raise ValueError(f"int8_gs64 weight must be int8, got {weight.dtype}")
    if weight_scale.dtype != mx.float16:
        raise ValueError(f"int8_gs64 weight_scale must be float16, got {weight_scale.dtype}")
    w_shape = tuple(int(d) for d in weight.shape)
    k = w_shape[-1] if w_shape else 0
    _check_group_shapes(w_shape, tuple(int(d) for d in weight_scale.shape), k, "int8_gs64")
    dt = _float_out_dtype(mx, out_dtype if out_dtype is not None else mx.bfloat16)
    rows = math.prod(w_shape[:-1])
    out = _get_aux_kernels()["i8_dequant"](
        inputs=[weight.reshape(rows, k), weight_scale.reshape(rows, k // 64), mx.array([rows, k], dtype=mx.uint32)],
        template=[("OutT", dt)],
        grid=(k // 8, rows, 1),
        threadgroup=(min(256, k // 8), 1, 1),
        output_shapes=[(rows, k)],
        output_dtypes=[dt],
    )[0]
    return out.reshape(w_shape)


def dequantize_nf4_gs64_mlx(packed: Any, weight_scale: Any, out_dtype: Any = None) -> Any:
    """Dequantize `nf4_*_gs64` `U8 [..., K // 2]` + `F16 [..., K // 64]` to `[..., K]` on Metal."""
    mx, _ = _pkg()._require_mlx()
    if packed.dtype != mx.uint8:
        raise ValueError(f"nf4_gs64 packed weight must be uint8, got {packed.dtype}")
    if weight_scale.dtype != mx.float16:
        raise ValueError(f"nf4_gs64 weight_scale must be float16, got {weight_scale.dtype}")
    p_shape = tuple(int(d) for d in packed.shape)
    if len(p_shape) < 2:
        raise ValueError(f"nf4_gs64 requires rank>=2 packed tensor, got {p_shape}")
    k = 2 * p_shape[-1]
    out_shape = (*p_shape[:-1], k)
    _check_group_shapes(out_shape, tuple(int(d) for d in weight_scale.shape), k, "nf4_gs64")
    dt = _float_out_dtype(mx, out_dtype if out_dtype is not None else mx.bfloat16)
    rows = math.prod(p_shape[:-1])
    out = _get_aux_kernels()["nf4_dequant"](
        inputs=[packed.reshape(rows, k // 2), weight_scale.reshape(rows, k // 64), _nf4_lut(mx),
                mx.array([rows, k], dtype=mx.uint32)],
        template=[("OutT", dt)],
        grid=(k // 8, rows, 1),
        threadgroup=(min(256, k // 8), 1, 1),
        output_shapes=[(rows, k)],
        output_dtypes=[dt],
    )[0]
    return out.reshape(out_shape)


def _choose_gemv_nr(n_out: int) -> int:
    """Rows per simdgroup: depends only on `N` so every `M` shares one compiled row schedule."""
    return 4 if n_out >= 1024 else (2 if n_out >= 256 else 1)


def _get_utq_mlx_int8_linear_cls() -> type:
    """Lazily construct and cache `UTQMLXInt8Linear(mlx.nn.Module)`."""
    global _INT8_LINEAR_CLS
    if _INT8_LINEAR_CLS is not None:
        return _INT8_LINEAR_CLS
    mx, nn = _pkg()._require_mlx()

    class UTQMLXInt8Linear(nn.Module):
        """`int8_gs64` linear: row-invariant Metal GEMV (`M <= 16`) and dequant + matmul prefill."""

        def __init__(self, weight: Any, weight_scale: Any, bias: Any | None = None) -> None:
            super().__init__()
            if weight.ndim != 2 or weight.dtype != mx.int8:
                raise ValueError(f"int8_gs64 weight must be 2D int8, got {weight.dtype} {tuple(weight.shape)}")
            if weight_scale.dtype != mx.float16:
                raise ValueError(f"int8_gs64 weight_scale must be float16, got {weight_scale.dtype}")
            n_out, k_in = (int(d) for d in weight.shape)
            if n_out <= 0:
                raise ValueError("int8_gs64 weight must have N > 0 rows")
            _check_group_shapes((n_out, k_in), tuple(int(d) for d in weight_scale.shape), k_in, "int8_gs64")
            if bias is not None and (bias.ndim != 1 or int(bias.shape[0]) != n_out):
                raise ValueError(f"bias shape {tuple(bias.shape)} != ({n_out},)")
            self.weight = weight
            self.weight_scale = weight_scale
            if bias is not None:
                self.bias = bias
            self.in_features = k_in
            self.out_features = n_out
            self._nr = _choose_gemv_nr(n_out)
            self._params: dict[tuple[int, int, int], Any] = {}
            self._bound_sig = (id(weight), id(weight_scale), (n_out, k_in), tuple(int(d) for d in weight_scale.shape))

        def _validated_geometry(self) -> tuple[Any, Any, int, int, int]:
            w, s = self["weight"], self["weight_scale"]
            sig = (id(w), id(s), tuple(int(d) for d in w.shape), tuple(int(d) for d in s.shape))
            if sig != self._bound_sig:
                if w.ndim != 2 or w.dtype != mx.int8:
                    raise ValueError(f"int8_gs64 weight must be 2D int8, got {w.dtype} {tuple(w.shape)}")
                if s.dtype != mx.float16:
                    raise ValueError(f"int8_gs64 weight_scale must be float16, got {s.dtype}")
                n_out, k_in = int(w.shape[0]), int(w.shape[1])
                if n_out <= 0:
                    raise ValueError("int8_gs64 weight must have N > 0 rows")
                _check_group_shapes((n_out, k_in), tuple(int(d) for d in s.shape), k_in, "int8_gs64")
                self.in_features, self.out_features = k_in, n_out
                self._nr = _choose_gemv_nr(n_out)
                self._params.clear()
                self._bound_sig = sig
            return w, s, self.out_features, self.in_features, self._nr

        def _extra_repr(self) -> str:
            return f"in_features={self.in_features}, out_features={self.out_features}, int8_gs64, bias={'bias' in self}"

        def _gemv(self, x2d: Any, w: Any, s: Any, n_out: int, k_in: int, nr: int, dt: Any) -> Any:
            m_tot = int(x2d.shape[0])
            pkey = (n_out, k_in, m_tot)
            params = self._params.get(pkey)
            if params is None:
                if len(self._params) >= 32:
                    self._params.clear()
                params = mx.array([n_out, k_in, m_tot], dtype=mx.uint32)
                self._params[pkey] = params
            nsg, mb = 4, _GEMV_MB
            n_tg = (n_out + nr * nsg - 1) // (nr * nsg)
            return _get_aux_kernels()["i8_gemv"](
                inputs=[x2d, w, s, params],
                template=[("InT", dt), ("OutT", dt), ("NR", nr), ("NSG", nsg), ("MB", mb)],
                grid=(n_tg * nsg * 32, (m_tot + mb - 1) // mb, 1),
                threadgroup=(nsg * 32, 1, 1),
                output_shapes=[(m_tot, n_out)],
                output_dtypes=[dt],
            )[0]

        def __call__(self, x: Any) -> Any:
            w, s, n_out, k_in, nr = self._validated_geometry()
            if int(x.shape[-1]) != k_in:
                raise ValueError(f"UTQMLXInt8Linear expected last dim {k_in}, got {int(x.shape[-1])}")
            lead = tuple(int(d) for d in x.shape[:-1])
            dt = _float_out_dtype(mx, x.dtype)
            x2d = (x if x.dtype == dt else x.astype(dt)).reshape(-1, k_in)
            m_tot = int(x2d.shape[0])
            if m_tot == 0:
                y = mx.zeros((0, n_out), dtype=dt)
            elif m_tot <= INT8_GEMV_MAX_ROWS:
                y = self._gemv(x2d, w, s, n_out, k_in, nr, dt)
            else:
                w_deq = dequantize_int8_gs64_mlx(w, s, dt)
                y = mx.matmul(x2d, w_deq.T)
            if "bias" in self:
                b = self["bias"]
                if b.ndim != 1 or int(b.shape[0]) != n_out:
                    raise ValueError(f"bias shape {tuple(b.shape)} != ({n_out},)")
                y = y + (b if b.dtype == dt else b.astype(dt))
            return y.reshape(*lead, n_out)

    UTQMLXInt8Linear.__module__ = "utq.mlx"
    UTQMLXInt8Linear.__qualname__ = "UTQMLXInt8Linear"
    _INT8_LINEAR_CLS = UTQMLXInt8Linear
    return UTQMLXInt8Linear


def _ple_gather(mx: Any, packed: Any, scales: Any, flat_idx: Any, dims: int, out_dtype: Any) -> Any:
    n_idx = int(flat_idx.shape[0])
    rows = int(packed.shape[0])
    int8 = packed.dtype == mx.int8
    inputs = [packed, scales, flat_idx]
    if not int8:
        inputs.append(_nf4_lut(mx))
    inputs.append(mx.array([rows, dims, n_idx], dtype=mx.uint32))
    return _get_aux_kernels()["i8_gather" if int8 else "nf4_gather"](
        inputs=inputs,
        template=[("OutT", out_dtype)],
        grid=(dims // 8, n_idx, 1),
        threadgroup=(min(256, dims // 8), 1, 1),
        output_shapes=[(n_idx, dims)],
        output_dtypes=[out_dtype],
    )[0]


def _get_resident_nf4_ngram_embedding_cls() -> type:
    """Lazily construct and cache `ResidentNF4NGramEmbedding(mlx.nn.Module)`."""
    global _RESIDENT_NF4_CLS
    if _RESIDENT_NF4_CLS is None:
        _RESIDENT_NF4_CLS = _make_resident_ple_cls(int8=False)
    return _RESIDENT_NF4_CLS


def _make_resident_ple_cls(*, int8: bool) -> type:
    name = "ResidentInt8NGramEmbedding" if int8 else "ResidentNF4NGramEmbedding"
    encoding = "int8_gs64" if int8 else "nf4_gs64"
    mx, nn = _pkg()._require_mlx()

    class ResidentPLE(nn.Module):
        """Unified-memory PLE table with F16 group scales."""

        def __init__(self, packed: Any, scales: Any, *, out_dtype: Any = None) -> None:
            super().__init__()
            if packed.ndim != 2 or packed.dtype != (mx.int8 if int8 else mx.uint8):
                raise ValueError(f"Expected 2D {encoding} PLE rows, got {packed.dtype} {tuple(packed.shape)}")
            if scales.dtype != mx.float16:
                raise ValueError(f"Expected float16 {encoding} PLE scales, got {scales.dtype}")
            rows, cols = (int(d) for d in packed.shape)
            dims = cols if int8 else 2 * cols
            _check_group_shapes((rows, dims), tuple(int(d) for d in scales.shape), dims, encoding)
            mx.eval(packed, scales)
            # Hidden from `parameters()` so passthrough completeness checks and `mx.eval(model.parameters())`
            # never treat the table as a dense checkpoint parameter.
            object.__setattr__(self, "_packed", packed)
            object.__setattr__(self, "_scales", scales)
            object.__setattr__(self, "_num_rows", rows)
            object.__setattr__(self, "_dims", dims)
            object.__setattr__(self, "_out_dtype", out_dtype if out_dtype is not None else mx.bfloat16)

        @property
        def num_embeddings(self) -> int:
            return int(self._num_rows)

        @property
        def dims(self) -> int:
            return int(self._dims)

        @property
        def nbytes(self) -> int:
            return int(self._packed.nbytes) + int(self._scales.nbytes)

        def _extra_repr(self) -> str:
            return f"{self._num_rows}, {self._dims}, dtype={encoding}, mode=resident"

        def __call__(self, indices: Any) -> Any:
            idx = indices if isinstance(indices, mx.array) else mx.array(indices)
            int_dtypes = tuple(
                dt for dt in (
                    getattr(mx, "int8", None), getattr(mx, "int16", None), getattr(mx, "int32", None),
                    getattr(mx, "int64", None), getattr(mx, "uint8", None), getattr(mx, "uint16", None),
                    getattr(mx, "uint32", None), getattr(mx, "uint64", None),
                ) if dt is not None
            )
            if idx.dtype not in int_dtypes:
                raise TypeError(f"{name} expects integer indices, got dtype={idx.dtype}")
            shape = tuple(int(d) for d in idx.shape)
            flat = idx.reshape(-1)
            if int(flat.shape[0]) == 0:
                return mx.zeros((*shape, self._dims), dtype=self._out_dtype)
            # Overflow-safe bounds check in original integer dtype before narrowing to int32
            if flat.dtype in (mx.uint8, mx.uint16, mx.uint32, mx.uint64):
                oob = mx.any(flat >= self._num_rows)
            else:
                oob = mx.any((flat < 0) | (flat >= self._num_rows))
            if bool(oob.item()):
                raise IndexError(f"{name} index out of range [0, {self._num_rows})")
            flat_i32 = flat if flat.dtype == mx.int32 else flat.astype(mx.int32)
            out = _ple_gather(mx, self._packed, self._scales, flat_i32, self._dims, self._out_dtype)
            return out.reshape(*shape, self._dims)

    ResidentPLE.__module__ = "utq.mlx"
    ResidentPLE.__name__ = ResidentPLE.__qualname__ = name
    return ResidentPLE


def _tensor_span(
    tensor: dict[str, Any], dtype: str, itemsize: int, label: str, *, payload_offset: int = 0, file_size: int | None = None
) -> tuple[int, int, int]:
    shape = tensor.get("shape")
    offs = tensor.get("data_offsets")
    if (str(tensor.get("dtype") or "") != dtype or not isinstance(shape, list) or len(shape) != 2
            or not isinstance(offs, list) or len(offs) != 2):
        raise ValueError(f"Expected 2D {dtype} {label} tensor descriptor, got {tensor!r}")
    rows, cols = int(shape[0]), int(shape[1])
    start, end = int(offs[0]), int(offs[1])
    if rows <= 0 or cols <= 0 or start < 0 or end < start or end - start != rows * cols * itemsize:
        raise ValueError(f"Invalid {label} tensor bounds/shape: {tensor!r}")
    if payload_offset < 0 or (file_size is not None and payload_offset + end > file_size):
        raise ValueError(f"{label} tensor span [{payload_offset + start}:{payload_offset + end}] exceeds file size {file_size}")
    return rows, cols, start


def _get_offloaded_nf4_ngram_embedding_cls() -> type:
    """Lazily construct and cache `OffloadedNF4NGramEmbedding(mlx.nn.Module)`."""
    global _OFFLOADED_NF4_CLS
    if _OFFLOADED_NF4_CLS is None:
        _OFFLOADED_NF4_CLS = _make_offloaded_ple_cls(int8=False)
    return _OFFLOADED_NF4_CLS


def _make_offloaded_ple_cls(*, int8: bool) -> type:
    name = "OffloadedInt8NGramEmbedding" if int8 else "OffloadedNF4NGramEmbedding"
    encoding = "int8_gs64" if int8 else "nf4_gs64"
    mx, nn = _pkg()._require_mlx()
    import numpy as np

    class OffloadedPLE(nn.Module):
        """Demand-paged `np.memmap` SSD view over grouped PLE rows with exact on-the-fly Metal dequant."""

        def __init__(
            self,
            weight_file: str | pathlib.Path,
            weight_tensor: dict[str, Any],
            weight_payload_offset: int,
            scale_file: str | pathlib.Path,
            scale_tensor: dict[str, Any],
            scale_payload_offset: int,
            *,
            row_offset: int = 0,
            num_rows: int | None = None,
            out_dtype: Any = None,
        ) -> None:
            super().__init__()
            wf_p, sf_p = pathlib.Path(weight_file), pathlib.Path(scale_file)
            total_rows, cols, w_start = _tensor_span(
                weight_tensor, "I8" if int8 else "U8", 1, f"{encoding} PLE weight",
                payload_offset=int(weight_payload_offset), file_size=wf_p.stat().st_size,
            )
            s_rows, n_groups, s_start = _tensor_span(
                scale_tensor, "F16", 2, f"{encoding} PLE weight_scale",
                payload_offset=int(scale_payload_offset), file_size=sf_p.stat().st_size,
            )
            dims = cols if int8 else 2 * cols
            if dims % UTQ_AUX_GROUP_SIZE != 0 or s_rows != total_rows or n_groups != dims // UTQ_AUX_GROUP_SIZE:
                raise ValueError(
                    f"{encoding} PLE scale shape {[s_rows, n_groups]} incompatible with rows={total_rows}, D={dims}"
                )
            r_off = int(row_offset)
            n_rows = (total_rows - r_off) if num_rows is None else int(num_rows)
            if r_off < 0 or n_rows <= 0 or r_off + n_rows > total_rows:
                raise ValueError(f"PLE row slice [{r_off}:{r_off + n_rows}] exceeds shard rows {total_rows}")
            # Store memmaps via object.__setattr__ so `model.parameters()` omits them (0 GB eager eval).
            object.__setattr__(self, "_num_rows", n_rows)
            object.__setattr__(self, "_dims", dims)
            object.__setattr__(self, "_out_dtype", out_dtype if out_dtype is not None else mx.bfloat16)
            object.__setattr__(self, "_rows", np.memmap(
                pathlib.Path(weight_file), mode="r", dtype=np.int8 if int8 else np.uint8,
                offset=int(weight_payload_offset) + w_start + r_off * cols, shape=(n_rows, cols),
            ))
            object.__setattr__(self, "_row_scales", np.memmap(
                pathlib.Path(scale_file), mode="r", dtype="<f2",
                offset=int(scale_payload_offset) + s_start + r_off * n_groups * 2, shape=(n_rows, n_groups),
            ))

        @property
        def num_embeddings(self) -> int:
            return int(self._num_rows)

        @property
        def dims(self) -> int:
            return int(self._dims)

        def _extra_repr(self) -> str:
            return f"{self._num_rows}, {self._dims}, dtype={encoding}, mode=mmap"

        def read_rows(self, row0: int, count: int) -> tuple[Any, Any]:
            """Return contiguous `(weight bytes, scales F16)` numpy copies of rows `[row0, row0 + count)`."""
            r0, cnt = int(row0), int(count)
            if r0 < 0 or cnt < 0 or r0 + cnt > self._num_rows:
                raise IndexError(f"read_rows([{r0}:{r0 + cnt}]) out of range [0, {self._num_rows}]")
            return (np.ascontiguousarray(self._rows[r0:r0 + cnt]),
                    np.ascontiguousarray(self._row_scales[r0:r0 + cnt]))

        def __call__(self, indices: Any) -> Any:
            idx_np = np.asarray(indices)
            if not np.issubdtype(idx_np.dtype, np.integer):
                raise TypeError(f"{name} expects integer indices, got dtype={idx_np.dtype}")
            if idx_np.size == 0:
                return mx.zeros((*idx_np.shape, self._dims), dtype=self._out_dtype)
            if int(idx_np.min()) < 0 or int(idx_np.max()) >= self._num_rows:
                raise IndexError(f"{name} index out of range [0, {self._num_rows})")
            flat = idx_np.reshape(-1)
            raw = mx.array(np.ascontiguousarray(self._rows[flat]), dtype=mx.int8 if int8 else mx.uint8)
            sc = mx.array(np.ascontiguousarray(self._row_scales[flat]).view(np.float16), dtype=mx.float16)
            dequant = dequantize_int8_gs64_mlx if int8 else dequantize_nf4_gs64_mlx
            out = dequant(raw, sc, self._out_dtype)
            return out.reshape(*idx_np.shape, self._dims)

    OffloadedPLE.__module__ = "utq.mlx"
    OffloadedPLE.__name__ = OffloadedPLE.__qualname__ = name
    return OffloadedPLE


__all__ = [
    "INT8_GEMV_MAX_ROWS",
    "dequantize_int8_gs64_mlx",
    "dequantize_nf4_gs64_mlx",
]
