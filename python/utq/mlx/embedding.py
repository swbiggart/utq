# SPDX-License-Identifier: Apache-2.0
"""On-the-fly native Metal `utq.v1` embedding lookup and drop-in `UTQMLXEmbedding` module."""
from __future__ import annotations

from typing import Any

from ..pack import valid_bpw_codebook
from ._state import _LazyWeightBox, _ParamsCache, _pkg, _validate_strict_bounds
from .kernels import _get_kernels, _get_lut_f16
from .layout import _get_lm_kernels, _prepare_module_trellis, _resolve_trellis_layout

_UTQ_MLX_EMBEDDING_CLS: type | None = None
_EMBED_PREFILL_HOST_CHECK_THRESHOLD = 16


def utq_mlx_embedding(
    token_ids: Any,
    trellis: Any,
    s_row: Any,
    s_u: Any,
    codebook_id: int,
    *,
    orig_shape: tuple[int, int] | list[int] | None = None,
    out_dtype: Any = None,
    strict_bounds: bool | str = True,
    layout: str | None = None,
    _params_cache: _ParamsCache | None = None,
) -> Any:
    """Native Metal on-the-fly `utq.v1` embedding lookup decoding only the requested token rows.

    Decodes rows in `[0, orig_V)` without materializing the full `[V, D]` table; enforces
    strict token bounds when `strict_bounds=True` (`"prefill"` skips host sync for `t_tot <= 16`
    decode/MTP-verify steps, relying on the GPU-side bounds guard) and trims padded dims
    via `orig_shape`.
    """
    mx, _ = _pkg()._require_mlx()
    if trellis.ndim != 3:
        raise ValueError(f"Expected 3D embedding trellis [V/32, D/8, 4*r], got {tuple(trellis.shape)}")
    n_rt, n_cb, nwords = (int(d) for d in trellis.shape)
    if nwords % 4 != 0:
        raise ValueError(f"Invalid trellis last dim {nwords} (must be 4 * bpw_x2)")
    rate_x2 = nwords // 4
    cid = int(codebook_id)
    if not valid_bpw_codebook(rate_x2, cid):
        raise ValueError(f"Invalid (bpw_x2={rate_x2}, codebook_id={cid}) pair")

    pad_v = n_rt * 32
    pad_d = n_cb * 8
    if pad_d % 128 != 0:
        raise ValueError(f"Padded D={pad_d} must be a multiple of 128")
    if orig_shape is not None:
        orig_v, orig_d = int(orig_shape[0]), int(orig_shape[1])
    else:
        orig_v, orig_d = pad_v, pad_d
    if not (1 <= orig_v <= pad_v) or not (1 <= orig_d <= pad_d):
        raise ValueError(f"orig_shape={(orig_v, orig_d)} out of bounds for padded {(pad_v, pad_d)}")

    dt = out_dtype if out_dtype is not None else mx.bfloat16
    if dt not in (mx.float32, mx.float16, mx.bfloat16):
        raise ValueError(f"Unsupported embedding out_dtype={dt!r} (expected float32, float16, or bfloat16)")

    lead_shape = tuple(int(d) for d in token_ids.shape)
    flat = token_ids.reshape(-1)
    t_tot = int(flat.shape[0])
    if t_tot == 0:
        return mx.zeros((*lead_shape, orig_d), dtype=dt)

    if flat.dtype in (mx.float16, mx.bfloat16, mx.float32):
        raise TypeError(f"UTQMLXEmbedding expects integer token IDs, got dtype={flat.dtype}")

    strict_bounds = _validate_strict_bounds(strict_bounds)
    do_host_check = (strict_bounds is True) or (
        strict_bounds == "prefill" and t_tot > _EMBED_PREFILL_HOST_CHECK_THRESHOLD
    )
    if do_host_check:
        if flat.dtype in (mx.uint8, mx.uint16, mx.uint32, mx.uint64):
            oob = mx.any(flat >= orig_v)
        else:
            oob = mx.any((flat < 0) | (flat >= orig_v))
        if bool(oob.item()):
            raise IndexError(f"UTQMLXEmbedding token ID out of range [0, {orig_v})")

    # Overflow-safe lazy conversion to int32 (any out-of-range uint32/int64/uint64 maps to -1)
    if flat.dtype == mx.int32:
        ids_i32 = flat
    elif flat.dtype in (mx.int8, mx.int16, mx.uint8, mx.uint16):
        ids_i32 = flat.astype(mx.int32)
    elif flat.dtype in (mx.uint32, mx.uint64):
        ids_i32 = mx.where(flat < orig_v, flat.astype(mx.int32), mx.array(-1, dtype=mx.int32))
    else:
        ids_i32 = mx.where((flat >= 0) & (flat < orig_v), flat.astype(mx.int32), mx.array(-1, dtype=mx.int32))

    is_lm = _resolve_trellis_layout(trellis, layout) == "lane_major"
    k_emb = (_get_lm_kernels() if is_lm else _get_kernels())["embed"]
    lut_f16 = _get_lut_f16(cid)
    pcache = _params_cache if _params_cache is not None else _ParamsCache()
    n_blk128 = pad_d // 128

    p = pcache.get_or_make(mx, ("emb", n_cb, orig_v, orig_d, t_tot), [n_cb, orig_v, orig_d, t_tot])
    out2d = k_emb(
        inputs=[trellis, s_row, s_u, ids_i32, lut_f16, p],
        template=[("CB_ID", cid), ("RATE_X2", rate_x2), ("OutT", dt)],
        grid=(n_blk128 * 32, t_tot, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(t_tot, orig_d)],
        output_dtypes=[dt],
    )[0]
    return out2d.reshape(*lead_shape, orig_d)


def _get_utq_mlx_embedding_cls() -> type:
    """Lazily construct and cache `UTQMLXEmbedding(mlx.nn.Module)`."""
    global _UTQ_MLX_EMBEDDING_CLS
    if _UTQ_MLX_EMBEDDING_CLS is not None:
        return _UTQ_MLX_EMBEDDING_CLS

    mx, nn = _pkg()._require_mlx()

    class UTQMLXEmbedding(nn.Module):
        """Drop-in `mlx.nn.Embedding` executing on-the-fly native Metal `utq.v1` token lookups."""

        def __init__(
            self,
            trellis: Any,
            s_row: Any,
            s_u: Any,
            codebook_id: int,
            *,
            orig_shape: tuple[int, int] | list[int] | None = None,
            out_dtype: Any = None,
            chunk_m: int = 64,
            strict_bounds: bool | str = True,
            layout: str | None = None,
        ) -> None:
            super().__init__()
            if trellis.ndim != 3:
                raise ValueError(f"Expected 3D embedding trellis [V/32, D/8, 4*r], got {tuple(trellis.shape)}")
            n_rt, n_cb, nwords = (int(d) for d in trellis.shape)
            if nwords % 4 != 0:
                raise ValueError(f"Invalid trellis word width {nwords}")
            rate_x2 = nwords // 4
            cid = int(codebook_id)
            if not valid_bpw_codebook(rate_x2, cid):
                raise ValueError(f"Invalid (bpw_x2={rate_x2}, codebook_id={cid}) pair")

            pad_v = n_rt * 32
            pad_d = n_cb * 8
            if pad_d % 128 != 0:
                raise ValueError(f"Padded D={pad_d} must be a multiple of 128")
            if orig_shape is not None:
                orig_v, orig_d = int(orig_shape[0]), int(orig_shape[1])
            else:
                orig_v, orig_d = pad_v, pad_d
            if not (1 <= orig_v <= pad_v) or not (1 <= orig_d <= pad_d):
                raise ValueError(f"orig_shape={(orig_v, orig_d)} out of bounds for padded {(pad_v, pad_d)}")

            if int(s_row.ndim) != 1 or int(s_row.shape[0]) != pad_v:
                raise ValueError(f"scales shape {tuple(s_row.shape)} != expected ({pad_v},)")
            if int(s_u.ndim) != 1 or int(s_u.shape[0]) != pad_d // 32:
                raise ValueError(f"signs shape {tuple(s_u.shape)} != expected ({pad_d // 32},)")

            self.trellis, self._layout = _prepare_module_trellis(mx, trellis, rate_x2, layout)
            self.s_row = s_row if s_row.dtype == mx.float32 else s_row.astype(mx.float32)
            self.s_u = s_u if s_u.dtype == mx.uint32 else s_u.astype(mx.uint32)
            self.num_embeddings = orig_v
            self.dims = orig_d
            self.embedding_dim = orig_d
            self.padded_v = pad_v
            self.padded_d = pad_d
            self.rate_x2 = rate_x2
            self.codebook_id = cid
            self.out_dtype = out_dtype if out_dtype is not None else mx.bfloat16
            self.chunk_m = max(8, int(chunk_m))
            self.strict_bounds = _validate_strict_bounds(strict_bounds)
            self._params_cache = _ParamsCache()
            self._lazy_weight = _LazyWeightBox()

        @property
        def weight(self) -> Any:
            """Lazily materialize dense embedding weights on demand for models accessing `.weight`."""
            w = self._lazy_weight.value
            if w is None:
                w = _pkg().dequantize_utq_mlx(
                    self.trellis,
                    self.s_row,
                    self.s_u,
                    codebook_id=self.codebook_id,
                    orig_shape=(self.num_embeddings, self.dims),
                    out_dtype=self.out_dtype,
                    layout=self._layout,
                )
                self._lazy_weight.value = w
            return w

        def _extra_repr(self) -> str:
            return (
                f"{self.num_embeddings}, {self.dims}, "
                f"rate={self.rate_x2 / 2:.1f}bpw, cb={self.codebook_id}, mode=metal_tile_lookup"
            )

        def __call__(self, x: Any) -> Any:
            return _pkg().utq_mlx_embedding(
                x,
                self.trellis,
                self.s_row,
                self.s_u,
                self.codebook_id,
                orig_shape=(self.num_embeddings, self.dims),
                out_dtype=self.out_dtype,
                strict_bounds=self.strict_bounds,
                layout=self._layout,
                _params_cache=self._params_cache,
            )

        def as_linear(
            self,
            x: Any,
            *,
            stream_giant: bool | None = None,
            exact_fp32: bool | None = None,
        ) -> Any:
            """Execute the compressed embedding table as a tied `lm_head` linear projection."""
            return _pkg().utq_mlx_linear(
                x,
                self.trellis,
                self.s_row,
                self.s_u,
                self.codebook_id,
                orig_shape=(self.num_embeddings, self.dims),
                chunk_m=self.chunk_m,
                stream_giant=stream_giant,
                exact_fp32=exact_fp32,
                layout=self._layout,
                _params_cache=self._params_cache,
            )

    UTQMLXEmbedding.__module__ = "utq.mlx"
    UTQMLXEmbedding.__qualname__ = "UTQMLXEmbedding"
    _UTQ_MLX_EMBEDDING_CLS = UTQMLXEmbedding
    return UTQMLXEmbedding
