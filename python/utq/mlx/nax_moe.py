# SPDX-License-Identifier: Apache-2.0
"""Apple Silicon M5+ Metal 4 NAX grouped MoE prefill dispatch (`BM=64, NSG=4, LD=68`).

Zero-wire FP16-operand / FP32-accumulate grouped MoE prefill for `MultiRate` (K=2..8), `DualRate` (K=2),
and generic lane-major `UTQMLXSwitchGLU` (K=1). Automatically falls back to MSL 3.2 kernels
on M1-M4 Macs or when `UTQ_MLX_NAX_MOE=0` / `UTQ_MLX_DISABLE_NAX=1`.
"""
from __future__ import annotations

import functools
from typing import Any

from .._core.env import env_bool
from .._native_mlx import load_mlx_shader
from ._state import _ParamsCache, _pkg
from .kernels import _get_kernels, _has_nax_metal4


def _nax_moe_enabled(mx: Any) -> bool:
    """Return True iff Metal 4 NAX grouped MoE prefill is supported and enabled."""
    return env_bool("UTQ_MLX_NAX_MOE", True) and _has_nax_metal4(mx)


@functools.lru_cache(maxsize=2)
def _multi_prefill_kernel(use_nax: bool) -> Any:
    """Both prefill paths consume the same flat banks, tile records and template slots."""
    mx, _ = _pkg()._require_mlx()
    header = load_mlx_shader("_UTQ_MLX_LM_NAX_HEADER" if use_nax else "_UTQ_MLX_LM_HEADER")
    return mx.fast.metal_kernel(
        name="utq_mlx_nax_mr_pre" if use_nax else "utq_mlx_mr_pre",
        input_names=[
            "x", "x_scale", "tok_order", "order", "tiles",
            "wg_flat", "wu_flat", "g_word_off", "u_word_off", "e_rate_cb",
            "gs_row", "us_row", "g_bias", "u_bias", "lut_all", "params",
        ],
        output_names=["out"],
        header=header + "\n" + load_mlx_shader("_UTQ_MLX_MULTI_RATE_HEADER"),
        source=load_mlx_shader("_UTQ_MLX_NAX_MULTI_PRE_SRC" if use_nax else "_UTQ_MLX_MULTI_PRE_SRC"),
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _nax_moe_header() -> str:
    return load_mlx_shader("_UTQ_MLX_LM_NAX_HEADER") + "\n" + load_mlx_shader("_UTQ_MLX_NAX_MOE_HEADER")


@functools.lru_cache(maxsize=1)
def _nax_dual_tile_kernel() -> Any:
    mx, _ = _pkg()._require_mlx()
    return mx.fast.metal_kernel(
        name="utq_nax_dual_tiles",
        input_names=["ids", "params"],
        output_names=["tiles"],
        source=load_mlx_shader("_UTQ_MLX_NAX_DUAL_TILES_SRC"),
    )


@functools.lru_cache(maxsize=1)
def _nax_dual_prefill_kernel() -> Any:
    mx, _ = _pkg()._require_mlx()
    return mx.fast.metal_kernel(
        name="utq_nax_dual_prefill",
        input_names=[
            "x", "scale", "order", "tiles", "params", "routes", "lut0", "lut1",
            "g0", "gs0", "u0", "us0", "g1", "gs1", "u1", "us1",
        ],
        output_names=["out"],
        header=_nax_moe_header(),
        source=load_mlx_shader("_UTQ_MLX_NAX_DUAL_PRE_SRC"),
    )


@functools.lru_cache(maxsize=1)
def _get_nax_moe_k1_kernels() -> dict[str, Any]:
    mx, _ = _pkg()._require_mlx()
    hdr = _nax_moe_header()
    return {
        "gu": mx.fast.metal_kernel(
            name="utq_mlx_nax_moe_gu",
            input_names=[
                "wg", "srg", "bg", "wu", "sru", "bu",
                "x_rot_f16", "x_scale", "tok_order", "tiles", "lut_f16", "params",
            ],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_NAX_MOE_GU_SRC"),
            ensure_row_contiguous=True,
        ),
        "dn": mx.fast.metal_kernel(
            name="utq_mlx_nax_moe_dn",
            input_names=[
                "words", "s_row", "bias",
                "x_rot_f16", "x_scale", "order", "tiles", "lut_f16", "params",
            ],
            output_names=["y"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_NAX_MOE_DN_SRC"),
            ensure_row_contiguous=True,
        ),
    }


def _can_use_nax_switch_glu_prefill(
    mx: Any,
    *,
    slots: int,
    out_dtype: Any,
    g_lm: bool,
    u_lm: bool,
    d_lm: bool,
    can_fuse_gu: bool,
    gpad_n: int,
    dpad_n: int,
) -> bool:
    return (
        g_lm
        and u_lm
        and d_lm
        and can_fuse_gu
        and slots >= 1024
        and out_dtype in (mx.bfloat16, mx.float16)
        and (gpad_n % 64) == 0
        and (dpad_n % 128) == 0
        and _nax_moe_enabled(mx)
    )


def _run_nax_switch_glu_prefill(
    mx: Any,
    *,
    x2d: Any,
    eids_u32: Any,
    indices_shape: tuple[int, ...],
    m_tot: int,
    top_k: int,
    slots: int,
    num_experts: int,
    orig_h_in: int,
    orig_i: int,
    orig_h_out: int,
    gn_rt: int,
    gr: int,
    gcid: int,
    gpad_n: int,
    gpad_k: int,
    gsu_pe: int,
    dn_rt: int,
    dr: int,
    dcid: int,
    dpad_n: int,
    dpad_k: int,
    dsu_pe: int,
    mode: int,
    lim_u32: int,
    lbeta_u32: int,
    gate_trellis: Any,
    gate_s_row: Any,
    gate_s_u: Any,
    up_trellis: Any,
    up_s_row: Any,
    down_trellis: Any,
    down_s_row: Any,
    down_s_u: Any,
    bg_f32: Any,
    bu_f32: Any,
    bd_f32: Any,
    has_gu_bias: int,
    has_dn_bias: int,
    lut_g: Any,
    lut_d: Any,
    out_dtype: Any,
    pcache: _ParamsCache,
) -> Any:
    """Execute generic single-rate lane-major MoE prefill via Metal 4 NAX (`BM=64`)."""
    kernels = _get_kernels()
    nax_k = _get_nax_moe_k1_kernels()
    bm = 64
    eids_clamped = mx.minimum(eids_u32, mx.array(num_experts, dtype=mx.uint32))
    order = mx.argsort(eids_clamped).astype(mx.uint32)
    sorted_idx = eids_clamped[order]
    tok_order = (order // top_k).astype(mx.uint32)

    max_tiles = min(slots, num_experts + 1 + (slots // bm))
    p_tiles = pcache.get_or_make(mx, ("mtiles64", slots, bm, max_tiles), [slots, bm, max_tiles, 0])
    tiles, _ = kernels["moe_build_tiles"](
        inputs=[sorted_idx, p_tiles],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(max_tiles, 4), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )

    if gsu_pe == 0:
        p_pg = pcache.get_or_make(mx, ("mprep", gpad_k, orig_h_in, m_tot, 0, num_experts),
                                  [gpad_k, orig_h_in, m_tot, 0, num_experts])
        xg_rot, xg_sc = kernels["moe_prep_norm"](
            inputs=[x2d, gate_s_u, tok_order, sorted_idx, p_pg],
            template=[("USE_TOK_MAP", 0), ("InT", x2d.dtype)],
            grid=(128, m_tot, 1), threadgroup=(128, 1, 1),
            output_shapes=[(m_tot, gpad_k), (m_tot,)], output_dtypes=[mx.float16, mx.float32],
        )
        xg_sorted = xg_rot[tok_order]
        g_use_tok = 1
    else:
        p_pg = pcache.get_or_make(mx, ("mprep", gpad_k, orig_h_in, slots, 1, num_experts),
                                  [gpad_k, orig_h_in, slots, 1, num_experts])
        xg_sorted, xg_sc = kernels["moe_prep_norm"](
            inputs=[x2d, gate_s_u, tok_order, sorted_idx, p_pg],
            template=[("USE_TOK_MAP", 1), ("InT", x2d.dtype)],
            grid=(128, slots, 1), threadgroup=(128, 1, 1),
            output_shapes=[(slots, gpad_k), (slots,)], output_dtypes=[mx.float16, mx.float32],
        )
        g_use_tok = 0

    p_gu = pcache.get_or_make(
        mx, ("nax_mgu", gn_rt, orig_i, gpad_n, gpad_k, max_tiles, num_experts, mode, lim_u32, lbeta_u32),
        [gn_rt, orig_i, gpad_n, gpad_k, max_tiles, num_experts, mode, lim_u32, lbeta_u32],
    )
    h_sorted = nax_k["gu"](
        inputs=[
            gate_trellis, gate_s_row, bg_f32, up_trellis, up_s_row, bu_f32,
            xg_sorted, xg_sc, tok_order, tiles, lut_g, p_gu,
        ],
        template=[
            ("CB_ID", gcid), ("RATE_X2", gr), ("USE_TOK_ORDER", g_use_tok),
            ("HAS_BIAS", has_gu_bias), ("OutT", out_dtype),
        ],
        grid=((gpad_n // 64) * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(slots, orig_i)],
        output_dtypes=[out_dtype],
    )[0]

    p_pd = pcache.get_or_make(mx, ("mprep", dpad_k, orig_i, slots, dsu_pe, num_experts),
                              [dpad_k, orig_i, slots, dsu_pe, num_experts])
    hd_rot, hd_sc = kernels["moe_prep_norm"](
        inputs=[h_sorted, down_s_u, tok_order, sorted_idx, p_pd],
        template=[("USE_TOK_MAP", 0), ("InT", h_sorted.dtype)],
        grid=(128, slots, 1), threadgroup=(128, 1, 1),
        output_shapes=[(slots, dpad_k), (slots,)], output_dtypes=[mx.float16, mx.float32],
    )
    p_dn = pcache.get_or_make(
        mx, ("nax_mdn", dn_rt, orig_h_out, dpad_n, dpad_k, max_tiles, num_experts),
        [dn_rt, orig_h_out, dpad_n, dpad_k, max_tiles, num_experts, 0],
    )
    y_flat = nax_k["dn"](
        inputs=[down_trellis, down_s_row, bd_f32, hd_rot, hd_sc, order, tiles, lut_d, p_dn],
        template=[
            ("CB_ID", dcid), ("RATE_X2", dr), ("SCATTER_ORDER", 1),
            ("HAS_BIAS", has_dn_bias), ("OutT", out_dtype),
        ],
        grid=((dpad_n // 128) * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(slots, orig_h_out)],
        output_dtypes=[out_dtype],
    )[0]
    return y_flat.reshape(*indices_shape, orig_h_out)
