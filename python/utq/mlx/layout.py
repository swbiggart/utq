# SPDX-License-Identifier: Apache-2.0
"""Runtime 8-tile lane-major layout tracking, GPU transcode, and Metal kernel registration."""
from __future__ import annotations

from typing import Any
import weakref

from .._core.env import env_str
from .._native_mlx import load_mlx_shader
from ..pack import valid_bpw_codebook
from ._state import _pkg

_VALID_LAYOUTS = frozenset({"lane_major", "canonical"})
_LM_TRELLIS_REFS: dict[int, weakref.ref[Any]] = {}
_LM_KERNELS: dict[str, Any] = {}
_LM_NAX_KERNELS: dict[str, Any] = {}


def _valid_mlx_bpw_codebook(rate_x2: int, cb_id: int) -> bool:
    """Validate `(rate_x2, cb_id)` for MLX dispatch (accepts additive 1.0 bpw `(2, 0)` + `utq.pack`)."""
    r, cid = int(rate_x2), int(cb_id)
    if r == 2 and cid == 0:
        return True
    return bool(valid_bpw_codebook(r, cid))


def _get_default_mlx_layout() -> str:
    """Resolve `UTQ_MLX_LAYOUT` (`'lane_major'` default, or `'canonical'` escape hatch; fail closed on invalid)."""
    raw = env_str("UTQ_MLX_LAYOUT")
    if raw is None:
        return "lane_major"
    low = raw.lower()
    if low not in _VALID_LAYOUTS:
        raise ValueError(f"Invalid UTQ_MLX_LAYOUT={raw!r} (expected 'lane_major' or 'canonical')")
    return low


def _normalize_layout(layout: str | None) -> str:
    """Normalize an explicit layout kwarg or fall back to `UTQ_MLX_LAYOUT`."""
    if layout is None:
        return _get_default_mlx_layout()
    low = str(layout).strip().lower()
    if low not in _VALID_LAYOUTS:
        raise ValueError(f"Unsupported MLX trellis layout={layout!r} (expected 'lane_major' or 'canonical')")
    return low


def _is_lm_trellis(trellis: Any) -> bool:
    """Return True iff `trellis` is a live lane-major-transcoded MLX array."""
    ref = _LM_TRELLIS_REFS.get(id(trellis))
    return ref is not None and ref() is trellis


def _mark_lm_trellis(trellis: Any) -> Any:
    """Register `trellis` in the weakref lane-major registry without extending its lifetime."""
    aid = id(trellis)

    def _on_gc(ref: weakref.ref[Any], key: int = aid) -> None:
        if _LM_TRELLIS_REFS.get(key) is ref:
            _LM_TRELLIS_REFS.pop(key, None)

    _LM_TRELLIS_REFS[aid] = weakref.ref(trellis, _on_gc)
    return trellis


def _resolve_trellis_layout(trellis: Any, layout: str | None = None) -> str:
    """Resolve layout for a functional op (`layout` kwarg if explicit, else auto-detect via registry)."""
    if layout is not None:
        return _normalize_layout(layout)
    return "lane_major" if _is_lm_trellis(trellis) else "canonical"


def _get_lm_kernels() -> dict[str, Any]:
    """Lazily compile/cache all MSL 3.2+ lane-major `mx.fast.metal_kernel` handles."""
    if not _LM_KERNELS:
        mx, _ = _pkg()._require_mlx()
        hdr = load_mlx_shader("_UTQ_MLX_LM_HEADER")
        specs: tuple[tuple[str, str, list[str], list[str], str], ...] = (
            ("transcode_v1_to_lm", "utq_mlx_transcode_v1_to_lm", ["words_v1", "params"], ["words_lm"],
             "_UTQ_MLX_TRANSCODE_LM_SRC"),
            ("dec_c1_1", "utq_mlx_dec_c1_1_lm", ["x", "s_u", "w0", "sr0", "lut_f16", "params"], ["y0"],
             "_UTQ_MLX_DEC_C1_1_LM_SRC"),
            ("dec_c1_2", "utq_mlx_dec_c1_2_lm", ["x", "s_u", "w0", "sr0", "w1", "sr1", "lut_f16", "params"],
             ["y0", "y1"], "_UTQ_MLX_DEC_C1_2_LM_SRC"),
            ("dec_c1_3", "utq_mlx_dec_c1_3_lm",
             ["x", "s_u", "w0", "sr0", "w1", "sr1", "w2", "sr2", "lut_f16", "params"],
             ["y0", "y1", "y2"], "_UTQ_MLX_DEC_C1_3_LM_SRC"),
            ("dec_batch", "utq_mlx_dec_batch_lm", ["words", "s_row", "x_rot", "lut_f16", "params"], ["y"],
             "_UTQ_MLX_DEC_BATCH_LM_SRC"),
            ("dequant_q", "utq_mlx_dequant_q_tile_lm", ["words", "s_row", "lut_f16", "params"], ["out"],
             "_UTQ_MLX_DEQUANT_Q_LM_SRC"),
            ("embed", "utq_mlx_embed_lookup_lm", ["words", "s_row", "s_u", "token_ids", "lut_f16", "params"], ["out"],
             "_UTQ_MLX_EMBED_LM_SRC"),
            ("dequant", "utq_mlx_dequant_lm", ["words", "s_row", "s_u", "lut_f16", "params"], ["out"],
             "_UTQ_MLX_DEQUANT_LM_SRC"),
            ("moe_dec_gu_act", "utq_mlx_moe_dec_gu_act_lm",
             ["x", "expert_ids", "s_u", "wg", "srg", "wu", "sru", "bg", "bu", "lut_f16", "params"], ["out"],
             "_UTQ_MLX_MOE_DEC_GU_ACT_LM_SRC"),
            ("moe_dec_proj", "utq_mlx_moe_dec_proj_lm",
             ["x", "expert_ids", "s_u", "w", "sr", "bias", "lut_f16", "params"], ["out"],
             "_UTQ_MLX_MOE_DEC_PROJ_LM_SRC"),
            ("moe_pre_gu_act", "utq_mlx_moe_pre_gu_act_lm",
             ["wg", "srg", "bg", "wu", "sru", "bu", "x_rot_f16", "x_scale", "tok_order", "tiles", "lut_f16", "params"],
             ["out"], "_UTQ_MLX_MOE_PRE_GU_ACT_LM_SRC"),
            ("moe_pre_proj", "utq_mlx_moe_pre_proj_lm",
             ["words", "s_row", "bias", "x_rot_f16", "x_scale", "tok_order", "tiles", "lut_f16", "params"], ["y"],
             "_UTQ_MLX_MOE_PRE_PROJ_LM_SRC"),
        )
        for key, kname, ins, outs, shader_name in specs:
            _LM_KERNELS[key] = mx.fast.metal_kernel(
                name=kname,
                input_names=ins,
                output_names=outs,
                header=hdr,
                source=load_mlx_shader(shader_name),
                ensure_row_contiguous=True,
            )
    return _LM_KERNELS


def _get_lm_nax_kernels() -> dict[str, Any]:
    """Lazily compile/cache Apple Silicon M5+ Metal 4 NAX lane-major `mx.fast.metal_kernel` handles."""
    if not _LM_NAX_KERNELS:
        mx, _ = _pkg()._require_mlx()
        nax_hdr = load_mlx_shader("_UTQ_MLX_LM_NAX_HEADER")
        specs: tuple[tuple[str, str, list[str], list[str], str], ...] = (
            ("w8a16_sk", "utq_mlx_nax_w8a16_sk_lm", ["words", "s_row", "x_rot", "lut_i8", "params"], ["y"],
             "_UTQ_MLX_NAX_W8A16_SK_LM_SRC"),
            ("fused_i8", "utq_mlx_nax_fused_i8_lm", ["words", "s_row", "q_x", "s_x", "lut_i8", "params"], ["y"],
             "_UTQ_MLX_NAX_FUSED_I8_LM_SRC"),
            ("dequant_i8", "utq_mlx_nax_dequant_i8_lm", ["words", "lut_i8", "params"], ["out"],
             "_UTQ_MLX_NAX_DEQUANT_I8_LM_SRC"),
        )
        for key, kname, ins, outs, shader_name in specs:
            _LM_NAX_KERNELS[key] = mx.fast.metal_kernel(
                name=kname,
                input_names=ins,
                output_names=outs,
                header=nax_hdr,
                source=load_mlx_shader(shader_name),
                ensure_row_contiguous=True,
            )
    return _LM_NAX_KERNELS


def transcode_to_lane_major(trellis: Any, *, rate_x2: int | None = None) -> Any:
    """Transcode a canonical `utq.v1` 3D/4D `uint32` trellis to 8-tile lane-major layout on Metal GPU.

    Preserves exact tensor shape and 1.000x byte footprint; idempotent on already-transcoded tensors.
    """
    mx, _ = _pkg()._require_mlx()
    if trellis.ndim not in (3, 4):
        raise ValueError(f"Expected 3D or 4D trellis tensor, got shape {tuple(trellis.shape)}")
    n_cb = int(trellis.shape[-2])
    nwords = int(trellis.shape[-1])
    if nwords % 4 != 0:
        raise ValueError(f"Invalid trellis last dim {nwords} (must be 4 * bpw_x2)")
    r = nwords // 4
    if rate_x2 is not None and int(rate_x2) != r:
        raise ValueError(f"bpw_x2={rate_x2} disagrees with trellis last dim {nwords}")
    if not (2 <= r <= 12):
        raise ValueError(f"Unsupported bpw_x2={r} (expected 2..12)")
    pad_k = n_cb * 8
    if n_cb <= 0 or pad_k % 128 != 0:
        raise ValueError(
            f"Trellis padded K={pad_k} (n_cb={n_cb}) must be a positive multiple of 128 for lane-major layout"
        )

    tw = trellis if trellis.dtype == mx.uint32 else trellis.astype(mx.uint32)
    if _is_lm_trellis(tw):
        return tw

    n_groups_tot = int(tw.size) // (32 * r)
    if n_groups_tot <= 0:
        return _mark_lm_trellis(mx.array(tw))
    p = mx.array([n_groups_tot, 0, 0, 0], dtype=mx.uint32)
    grid_x = ((n_groups_tot + 3) // 4) * 128
    out = _get_lm_kernels()["transcode_v1_to_lm"](
        inputs=[tw, p],
        template=[("RATE_X2", r)],
        grid=(grid_x, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[tuple(int(d) for d in tw.shape)],
        output_dtypes=[mx.uint32],
    )[0]
    return _mark_lm_trellis(out)


def _prepare_module_trellis(mx: Any, trellis: Any, rate_x2: int, layout: str | None) -> tuple[Any, str]:
    """Prepare a module trellis tensor in requested layout (`'lane_major'` or `'canonical'`) without double-transcoding."""
    tw = trellis if trellis.dtype == mx.uint32 else trellis.astype(mx.uint32)
    target = _normalize_layout(layout)
    already_lm = _is_lm_trellis(tw)
    if target == "lane_major":
        return (tw, "lane_major") if already_lm else (transcode_to_lane_major(tw, rate_x2=rate_x2), "lane_major")
    if already_lm:
        raise ValueError("Cannot bind an already lane-major ('lane_major') trellis tensor with layout='canonical'")
    return tw, "canonical"
