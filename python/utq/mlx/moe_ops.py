# SPDX-License-Identifier: Apache-2.0
"""Native Metal 4D MoE SwitchGLU validation and fused decode/grouped-prefill execution."""
from __future__ import annotations

import math
from typing import Any

from ._state import (
    DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT,
    DEFAULT_PREFILL_THRESHOLD,
    _ParamsCache,
    _exact_fp32_enabled,
    _float_to_u32,
    _pkg,
)
from .kernels import _choose_moe_dec_sk_tg, _get_dummy_f32, _get_kernels, _get_lut_f16
from .layout import _get_lm_kernels, _resolve_trellis_layout, _valid_mlx_bpw_codebook
from .nax_moe import _can_use_nax_switch_glu_prefill, _run_nax_switch_glu_prefill


def _default_prefill_slots(experts: int) -> int:
    """Amortize sorting and 16-row tiles without delaying the 1,024-slot NAX path."""
    baseline = int(DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT * experts)
    return max(baseline, min(4 * experts, 1024)) if experts >= 64 else baseline


def _default_prefill_rows(experts: int, top_k: int) -> int:
    return max(DEFAULT_PREFILL_THRESHOLD, (_default_prefill_slots(experts) + top_k - 1) // top_k)


def _use_grouped_prefill(
    rows: int, slots: int, experts: int, threshold: int | None, min_slots: float,
) -> bool:
    if threshold is None and min_slots == DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT:
        return rows >= DEFAULT_PREFILL_THRESHOLD and slots >= _default_prefill_slots(experts)
    minimum = DEFAULT_PREFILL_THRESHOLD if threshold is None else max(2, int(threshold))
    return rows >= minimum and slots >= max(1.0, float(min_slots)) * experts


def _validate_moe_proj(
    label: str,
    trellis: Any,
    s_row: Any,
    s_u: Any,
    codebook_id: int,
    orig_shape: tuple[int, ...] | list[int] | None = None,
    bias: Any | None = None,
) -> tuple[int, int, int, int, int, int, int, int, int, int]:
    """Validate a 4D MoE `utq.v1` projection and return geometry tuple."""
    if trellis.ndim != 4:
        raise ValueError(f"{label}: expected 4D MoE trellis [E, N/32, K/8, 4*r], got {tuple(trellis.shape)}")
    num_e, n_rt, n_cb, nwords = (int(d) for d in trellis.shape)
    if num_e <= 0 or n_rt <= 0 or n_cb <= 0:
        raise ValueError(f"{label}: non-positive trellis dimensions {tuple(trellis.shape)}")
    if nwords % 4 != 0:
        raise ValueError(f"{label}: invalid trellis last dim {nwords} (must be 4 * bpw_x2)")
    rate_x2 = nwords // 4
    cid = int(codebook_id)
    if not _valid_mlx_bpw_codebook(rate_x2, cid):
        raise ValueError(f"{label}: invalid (bpw_x2={rate_x2}, codebook_id={cid}) pair")

    pad_n = n_rt * 32
    pad_k = n_cb * 8
    if pad_k % 128 != 0:
        raise ValueError(f"{label}: padded K={pad_k} must be a multiple of 128")

    if orig_shape is not None:
        if len(orig_shape) == 3:
            orig_e, orig_n, orig_k = int(orig_shape[0]), int(orig_shape[1]), int(orig_shape[2])
            if orig_e != num_e:
                raise ValueError(f"{label}: orig_shape[0]={orig_e} != E={num_e}")
        elif len(orig_shape) == 2:
            orig_n, orig_k = int(orig_shape[0]), int(orig_shape[1])
        else:
            raise ValueError(f"{label}: orig_shape must have length 2 or 3, got {orig_shape!r}")
    else:
        orig_n, orig_k = pad_n, pad_k
    if not (1 <= orig_n <= pad_n) or not (1 <= orig_k <= pad_k):
        raise ValueError(f"{label}: orig_shape={(orig_n, orig_k)} out of bounds for padded {(pad_n, pad_k)}")

    if int(s_row.ndim) != 2 or tuple(int(d) for d in s_row.shape) != (num_e, pad_n):
        raise ValueError(f"{label}: scales shape {tuple(s_row.shape)} != expected ({num_e}, {pad_n})")

    su_words = pad_k // 32
    if int(s_u.ndim) == 1 and int(s_u.shape[0]) == su_words:
        su_per_e = 0
    elif int(s_u.ndim) == 2 and tuple(int(d) for d in s_u.shape) == (num_e, su_words):
        su_per_e = 1
    else:
        raise ValueError(
            f"{label}: signs shape {tuple(s_u.shape)} != expected ({su_words},) or ({num_e}, {su_words})"
        )

    if bias is not None and (int(bias.ndim) != 2 or tuple(int(d) for d in bias.shape) != (num_e, orig_n)):
        raise ValueError(f"{label}: bias shape {tuple(bias.shape)} != expected ({num_e}, {orig_n})")

    return num_e, n_rt, n_cb, rate_x2, cid, pad_n, pad_k, orig_n, orig_k, su_per_e


def _validate_switch_glu_act(
    act_mode: int | None,
    swiglu_limit: float | None,
    linear_beta: float | None,
    activation: Any | None,
) -> tuple[int, float, float]:
    """Validate explicit `UTQMLXSwitchGLU` activation kwargs or custom callable."""
    if activation is not None:
        if not callable(activation):
            raise TypeError(f"UTQMLXSwitchGLU custom activation must be callable, got {type(activation).__name__}")
        return -1, 0.0, 0.0
    mode = 0 if act_mode is None else int(act_mode)
    if mode not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported act_mode={act_mode!r} (expected 0, 1, 2, or 3)")
    default_limit = 7.0 if mode == 2 else (1.0 if mode == 3 else 0.0)
    eff_limit = default_limit if swiglu_limit is None else float(swiglu_limit)
    eff_lbeta = 0.0 if linear_beta is None else float(linear_beta)
    if not math.isfinite(eff_limit) or not math.isfinite(eff_lbeta):
        raise ValueError(f"Non-finite activation parameters: swiglu_limit={eff_limit!r}, linear_beta={eff_lbeta!r}")
    if mode == 1 and eff_limit < 0.0:
        raise ValueError(f"Clamped SwiGLU (act_mode=1) requires swiglu_limit >= 0, got {eff_limit!r}")
    if mode == 2 and eff_limit <= 0.0:
        raise ValueError(f"GPT-OSS SwiGLU (act_mode=2) requires swiglu_limit > 0, got {eff_limit!r}")
    if mode == 3:
        if eff_limit <= 0.0:
            raise ValueError(f"SiTU activation (act_mode=3) requires beta (swiglu_limit) > 0, got {eff_limit!r}")
        if eff_lbeta < 0.0:
            raise ValueError(f"SiTU activation (act_mode=3) requires linear_beta >= 0, got {eff_lbeta!r}")
    return mode, eff_limit, eff_lbeta


def utq_mlx_switch_glu(
    x: Any,
    indices: Any,
    gate_trellis: Any,
    gate_s_row: Any,
    gate_s_u: Any,
    gate_codebook_id: int,
    up_trellis: Any,
    up_s_row: Any,
    up_s_u: Any,
    up_codebook_id: int,
    down_trellis: Any,
    down_s_row: Any,
    down_s_u: Any,
    down_codebook_id: int,
    *,
    gate_orig_shape: tuple[int, ...] | list[int] | None = None,
    up_orig_shape: tuple[int, ...] | list[int] | None = None,
    down_orig_shape: tuple[int, ...] | list[int] | None = None,
    gate_bias: Any | None = None,
    up_bias: Any | None = None,
    down_bias: Any | None = None,
    act_mode: int | None = 0,
    swiglu_limit: float | None = None,
    linear_beta: float | None = None,
    activation: Any | None = None,
    prefill_threshold: int | None = None,
    min_slots_per_expert: float = DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT,
    exact_fp32: bool | None = None,
    exact_rows: bool = False,
    strict_bounds: bool = False,
    layout: str | None = None,
    _params_cache: _ParamsCache | None = None,
    _validated_geom: tuple[Any, ...] | None = None,
) -> Any:
    """Execute a 4D `utq.v1` MoE SwitchGLU (`gate`, `up`, `act`, `down`) natively on Metal GPU."""
    mx, _ = _pkg()._require_mlx()
    if _validated_geom is not None:
        (
            num_experts, orig_h_in, orig_i, orig_h_out,
            gn_rt, gr, gcid, gpad_n, gpad_k, gsu_pe,
            un_rt, ur, ucid, upad_n, upad_k, usu_pe,
            dn_rt, dr, dcid, dpad_n, dpad_k, dsu_pe,
            mode, lim_u32, lbeta_u32,
        ) = _validated_geom
    else:
        mode, eff_limit, eff_lbeta = _validate_switch_glu_act(act_mode, swiglu_limit, linear_beta, activation)
        ge, gn_rt, _, gr, gcid, gpad_n, gpad_k, gorig_n, gorig_k, gsu_pe = _validate_moe_proj(
            "gate_proj", gate_trellis, gate_s_row, gate_s_u, gate_codebook_id, gate_orig_shape, gate_bias
        )
        ue, un_rt, _, ur, ucid, upad_n, upad_k, uorig_n, uorig_k, usu_pe = _validate_moe_proj(
            "up_proj", up_trellis, up_s_row, up_s_u, up_codebook_id, up_orig_shape, up_bias
        )
        de, dn_rt, _, dr, dcid, dpad_n, dpad_k, dorig_n, dorig_k, dsu_pe = _validate_moe_proj(
            "down_proj", down_trellis, down_s_row, down_s_u, down_codebook_id, down_orig_shape, down_bias
        )

        if not (ge == ue == de):
            raise ValueError(f"MoE expert count mismatch: gate={ge}, up={ue}, down={de}")
        if gorig_k != uorig_k:
            raise ValueError(f"MoE input dim mismatch: gate={gorig_k}, up={uorig_k}")
        if not (gorig_n == uorig_n == dorig_k):
            raise ValueError(f"MoE intermediate dim mismatch: gate={gorig_n}, up={uorig_n}, down_in={dorig_k}")

        num_experts = ge
        orig_h_in = gorig_k
        orig_i = gorig_n
        orig_h_out = dorig_n
        lim_u32 = _float_to_u32(eff_limit)
        lbeta_u32 = _float_to_u32(eff_lbeta)

    if x.ndim < 1 or int(x.shape[-1]) != orig_h_in:
        raise ValueError(f"UTQMLXSwitchGLU expected x last dim {orig_h_in}, got shape {tuple(x.shape)}")
    if indices.ndim < 1:
        raise ValueError(f"UTQMLXSwitchGLU expected indices.ndim >= 1, got shape {tuple(indices.shape)}")
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    if tuple(int(d) for d in indices.shape[:-1]) != lead_shape:
        raise ValueError(
            f"UTQMLXSwitchGLU leading shape mismatch: x={tuple(x.shape)}, indices={tuple(indices.shape)}"
        )
    top_k = int(indices.shape[-1])
    if top_k <= 0:
        raise ValueError(f"UTQMLXSwitchGLU requires top_k >= 1, got {top_k}")
    if indices.dtype in (mx.float16, mx.bfloat16, mx.float32):
        raise TypeError(f"UTQMLXSwitchGLU expects integer expert indices, got dtype={indices.dtype}")

    out_dtype = x.dtype
    if out_dtype not in (mx.float32, mx.float16, mx.bfloat16):
        x = x.astype(mx.float32)
        out_dtype = mx.float32

    x2d = x.reshape(-1, orig_h_in)
    m_tot = int(x2d.shape[0])
    if m_tot == 0:
        return mx.zeros((*indices.shape, orig_h_out), dtype=out_dtype)

    slots = m_tot * top_k
    flat_idx = indices.reshape(slots)
    if strict_bounds:
        if flat_idx.dtype in (mx.uint8, mx.uint16, mx.uint32, mx.uint64):
            oob = mx.any(flat_idx >= num_experts)
        else:
            oob = mx.any((flat_idx < 0) | (flat_idx >= num_experts))
        if bool(oob.item()):
            raise IndexError(f"UTQMLXSwitchGLU expert index out of range [0, {num_experts})")

    if flat_idx.dtype == mx.uint32:
        eids_u32 = flat_idx
    elif flat_idx.dtype in (mx.uint8, mx.uint16, mx.int8, mx.int16, mx.int32):
        eids_u32 = flat_idx.astype(mx.uint32)
    elif flat_idx.dtype == mx.uint64:
        eids_u32 = mx.where(flat_idx < num_experts, flat_idx.astype(mx.uint32), mx.array(num_experts, dtype=mx.uint32))
    else:
        eids_u32 = mx.where(
            (flat_idx >= 0) & (flat_idx < num_experts),
            flat_idx.astype(mx.uint32),
            mx.array(num_experts, dtype=mx.uint32),
        )

    kernels = _get_kernels()
    g_lm = _resolve_trellis_layout(gate_trellis, layout) == "lane_major"
    u_lm = _resolve_trellis_layout(up_trellis, layout) == "lane_major"
    d_lm = _resolve_trellis_layout(down_trellis, layout) == "lane_major"
    lm_kernels = _get_lm_kernels() if (g_lm or u_lm or d_lm) else kernels
    gk = lm_kernels if g_lm else kernels
    uk = lm_kernels if u_lm else kernels
    dk = lm_kernels if d_lm else kernels
    pcache = _params_cache if _params_cache is not None else _ParamsCache()
    dummy_f32 = _get_dummy_f32()
    lut_g = _get_lut_f16(gcid)
    lut_u = _get_lut_f16(ucid)
    lut_d = _get_lut_f16(dcid)

    eff_exact = _exact_fp32_enabled(exact_fp32)
    acc_half = 0 if (eff_exact or out_dtype == mx.float32) else 1
    mid_dtype = mx.float32 if (eff_exact or out_dtype == mx.float32) else out_dtype

    use_prefill = (
        not eff_exact and not exact_rows and out_dtype != mx.float32
        and _use_grouped_prefill(m_tot, slots, num_experts, prefill_threshold, min_slots_per_expert)
    )

    can_fuse_gu = (
        (activation is None)
        and (g_lm == u_lm)
        and (gcid == ucid)
        and (gr == ur)
        and (gpad_n == upad_n)
        and (gpad_k == upad_k)
        and (gate_s_u is up_s_u)
    )

    has_gu_bias = int((gate_bias is not None) or (up_bias is not None))
    if has_gu_bias:
        bg_f32 = (
            gate_bias if (gate_bias is not None and gate_bias.dtype == mx.float32)
            else (
                gate_bias.astype(mx.float32)
                if gate_bias is not None
                else mx.zeros((num_experts, orig_i), dtype=mx.float32)
            )
        )
        bu_f32 = (
            up_bias if (up_bias is not None and up_bias.dtype == mx.float32)
            else (
                up_bias.astype(mx.float32)
                if up_bias is not None
                else mx.zeros((num_experts, orig_i), dtype=mx.float32)
            )
        )
    else:
        bg_f32 = dummy_f32
        bu_f32 = dummy_f32

    has_dn_bias = int(down_bias is not None)
    bd_f32 = (
        down_bias if (down_bias is not None and down_bias.dtype == mx.float32)
        else (down_bias.astype(mx.float32) if down_bias is not None else dummy_f32)
    )

    def _run_act(g_arr: Any, u_arr: Any) -> Any:
        if activation is not None:
            return activation(u_arr, g_arr)
        n_tot = slots * orig_i
        p_act = pcache.get_or_make(mx, ("moe_act", n_tot, mode, lim_u32, lbeta_u32), [n_tot, mode, lim_u32, lbeta_u32])
        tg_x = 256
        grid_x = ((n_tot + tg_x - 1) // tg_x) * tg_x
        return kernels["moe_act"](
            inputs=[g_arr, u_arr, p_act],
            template=[("InT", g_arr.dtype), ("OutT", mid_dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(slots, orig_i)],
            output_dtypes=[mid_dtype],
        )[0]

    # Path 1: Fast Fused MoE Decode (or Exact FP32 / exact-rows singleton Split-K for any M)
    if not use_prefill:
        sk_slots = top_k if exact_rows else slots
        if can_fuse_gu:
            sk_gu = _choose_moe_dec_sk_tg(
                mx, gn_rt, sk_slots, gpad_k // 128, gr, fused_gu=True, exact_fp32=(acc_half == 0)
            )
            gu_vals = [
                gn_rt, orig_i, gpad_n, gpad_k, orig_h_in, top_k, slots, gsu_pe, num_experts, mode, lim_u32, lbeta_u32,
            ]
            p_gu = pcache.get_or_make(mx, ("mgu", *gu_vals), gu_vals)
            h_act = gk["moe_dec_gu_act"](
                inputs=[
                    x2d, eids_u32, gate_s_u, gate_trellis, gate_s_row,
                    up_trellis, up_s_row, bg_f32, bu_f32, lut_g, p_gu,
                ],
                template=[
                    ("CB_ID", gcid), ("RATE_X2", gr), ("SK_TG", sk_gu), ("ACC_HALF", acc_half),
                    ("HAS_BIAS", has_gu_bias), ("InT", out_dtype), ("OutT", mid_dtype),
                ],
                grid=(gn_rt * sk_gu * 32, slots, 1), threadgroup=(sk_gu * 32, 1, 1),
                output_shapes=[(slots, orig_i)], output_dtypes=[mid_dtype],
            )[0]
        else:
            sk_g = _choose_moe_dec_sk_tg(
                mx, gn_rt, sk_slots, gpad_k // 128, gr, fused_gu=False, exact_fp32=(acc_half == 0)
            )
            p_g = pcache.get_or_make(
                mx,
                ("mdp_g", gn_rt, orig_i, gpad_n, gpad_k, orig_h_in, top_k, slots, gsu_pe, num_experts),
                [gn_rt, orig_i, gpad_n, gpad_k, orig_h_in, top_k, slots, gsu_pe, num_experts],
            )
            gb_in = bg_f32 if gate_bias is not None else dummy_f32
            g_out = gk["moe_dec_proj"](
                inputs=[x2d, eids_u32, gate_s_u, gate_trellis, gate_s_row, gb_in, lut_g, p_g],
                template=[
                    ("CB_ID", gcid), ("RATE_X2", gr), ("SK_TG", sk_g), ("ACC_HALF", acc_half),
                    ("X_PER_SLOT", 0), ("HAS_BIAS", int(gate_bias is not None)),
                    ("InT", out_dtype), ("OutT", mid_dtype),
                ],
                grid=(gn_rt * sk_g * 32, slots, 1), threadgroup=(sk_g * 32, 1, 1),
                output_shapes=[(slots, orig_i)], output_dtypes=[mid_dtype],
            )[0]

            sk_u = _choose_moe_dec_sk_tg(
                mx, un_rt, sk_slots, upad_k // 128, ur, fused_gu=False, exact_fp32=(acc_half == 0)
            )
            p_u = pcache.get_or_make(
                mx,
                ("mdp_u", un_rt, orig_i, upad_n, upad_k, orig_h_in, top_k, slots, usu_pe, num_experts),
                [un_rt, orig_i, upad_n, upad_k, orig_h_in, top_k, slots, usu_pe, num_experts],
            )
            ub_in = bu_f32 if up_bias is not None else dummy_f32
            u_out = uk["moe_dec_proj"](
                inputs=[x2d, eids_u32, up_s_u, up_trellis, up_s_row, ub_in, lut_u, p_u],
                template=[
                    ("CB_ID", ucid), ("RATE_X2", ur), ("SK_TG", sk_u), ("ACC_HALF", acc_half),
                    ("X_PER_SLOT", 0), ("HAS_BIAS", int(up_bias is not None)),
                    ("InT", out_dtype), ("OutT", mid_dtype),
                ],
                grid=(un_rt * sk_u * 32, slots, 1), threadgroup=(sk_u * 32, 1, 1),
                output_shapes=[(slots, orig_i)], output_dtypes=[mid_dtype],
            )[0]
            h_act = _run_act(g_out, u_out)

        sk_d = _choose_moe_dec_sk_tg(
            mx, dn_rt, sk_slots, dpad_k // 128, dr, fused_gu=False, exact_fp32=(acc_half == 0)
        )
        p_d = pcache.get_or_make(
            mx,
            ("mdp_d", dn_rt, orig_h_out, dpad_n, dpad_k, orig_i, top_k, slots, dsu_pe, num_experts),
            [dn_rt, orig_h_out, dpad_n, dpad_k, orig_i, top_k, slots, dsu_pe, num_experts],
        )
        y_flat = dk["moe_dec_proj"](
            inputs=[h_act, eids_u32, down_s_u, down_trellis, down_s_row, bd_f32, lut_d, p_d],
            template=[
                ("CB_ID", dcid),
                ("RATE_X2", dr),
                ("SK_TG", sk_d),
                ("ACC_HALF", acc_half),
                ("X_PER_SLOT", 1),
                ("HAS_BIAS", has_dn_bias),
                ("InT", h_act.dtype),
                ("OutT", out_dtype),
            ],
            grid=(dn_rt * sk_d * 32, slots, 1),
            threadgroup=(sk_d * 32, 1, 1),
            output_shapes=[(slots, orig_h_out)],
            output_dtypes=[out_dtype],
        )[0]
        return y_flat.reshape(*indices.shape, orig_h_out)

    # Path 2: Roofline Grouped MoE Prefill (0 MiB DRAM weight buffer, 0 host syncs)
    if _can_use_nax_switch_glu_prefill(
        mx, slots=slots, out_dtype=out_dtype, g_lm=g_lm, u_lm=u_lm, d_lm=d_lm,
        can_fuse_gu=can_fuse_gu, gpad_n=gpad_n, dpad_n=dpad_n,
    ):
        return _run_nax_switch_glu_prefill(
            mx, x2d=x2d, eids_u32=eids_u32, indices_shape=tuple(int(d) for d in indices.shape),
            m_tot=m_tot, top_k=top_k, slots=slots, num_experts=num_experts, orig_h_in=orig_h_in,
            orig_i=orig_i, orig_h_out=orig_h_out, gn_rt=gn_rt, gr=gr, gcid=gcid, gpad_n=gpad_n,
            gpad_k=gpad_k, gsu_pe=gsu_pe, dn_rt=dn_rt, dr=dr, dcid=dcid, dpad_n=dpad_n,
            dpad_k=dpad_k, dsu_pe=dsu_pe, mode=mode, lim_u32=lim_u32, lbeta_u32=lbeta_u32,
            gate_trellis=gate_trellis, gate_s_row=gate_s_row, gate_s_u=gate_s_u,
            up_trellis=up_trellis, up_s_row=up_s_row, down_trellis=down_trellis,
            down_s_row=down_s_row, down_s_u=down_s_u, bg_f32=bg_f32, bu_f32=bu_f32, bd_f32=bd_f32,
            has_gu_bias=has_gu_bias, has_dn_bias=has_dn_bias, lut_g=lut_g, lut_d=lut_d,
            out_dtype=out_dtype, pcache=pcache,
        )
    bm = 16
    eids_clamped = mx.minimum(eids_u32, mx.array(num_experts, dtype=mx.uint32))
    order = mx.argsort(eids_clamped).astype(mx.uint32)
    sorted_idx = eids_clamped[order]
    inv_order = mx.argsort(order)
    tok_order = (order // top_k).astype(mx.uint32)

    max_tiles = min(slots, num_experts + 1 + (slots // bm))
    p_tiles = pcache.get_or_make(mx, ("mtiles", slots, bm, max_tiles), [slots, bm, max_tiles, 0])
    tiles, _ = kernels["moe_build_tiles"](
        inputs=[sorted_idx, p_tiles],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(max_tiles, 4), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )

    def _prep_norm(
        x_in: Any,
        su_arr: Any,
        pad_k: int,
        orig_k: int,
        su_per_e: int,
        *,
        use_tok_map: bool,
    ) -> tuple[Any, Any, int]:
        if su_per_e == 0 and use_tok_map:
            n_rows = m_tot
            tok_map_flag = 0
            use_tok_order_in_gemm = 1
        elif use_tok_map:
            n_rows = slots
            tok_map_flag = 1
            use_tok_order_in_gemm = 0
        else:
            n_rows = slots
            tok_map_flag = 0
            use_tok_order_in_gemm = 0
        p_pr = pcache.get_or_make(
            mx,
            ("mprep", pad_k, orig_k, n_rows, su_per_e, num_experts),
            [pad_k, orig_k, n_rows, su_per_e, num_experts],
        )
        xr_f16, x_sc = kernels["moe_prep_norm"](
            inputs=[x_in, su_arr, tok_order, sorted_idx, p_pr],
            template=[("USE_TOK_MAP", tok_map_flag), ("InT", x_in.dtype)],
            grid=(128, n_rows, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_rows, pad_k), (n_rows,)],
            output_dtypes=[mx.float16, mx.float32],
        )
        return xr_f16, x_sc, use_tok_order_in_gemm

    xg_rot, xg_sc, g_use_tok = _prep_norm(x2d, gate_s_u, gpad_k, orig_h_in, gsu_pe, use_tok_map=True)

    if can_fuse_gu:
        p_pgu = pcache.get_or_make(
            mx,
            ("mpgu", gn_rt, orig_i, gpad_n, gpad_k, max_tiles, num_experts, mode, lim_u32, lbeta_u32),
            [gn_rt, orig_i, gpad_n, gpad_k, max_tiles, num_experts, mode, lim_u32, lbeta_u32],
        )
        h_sorted = gk["moe_pre_gu_act"](
            inputs=[
                gate_trellis, gate_s_row, bg_f32,
                up_trellis, up_s_row, bu_f32,
                xg_rot, xg_sc, tok_order, tiles, lut_g, p_pgu,
            ],
            template=[
                ("CB_ID", gcid),
                ("RATE_X2", gr),
                ("USE_TOK_ORDER", g_use_tok),
                ("HAS_BIAS", has_gu_bias),
                ("OutT", out_dtype),
            ],
            grid=(gn_rt * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(slots, orig_i)],
            output_dtypes=[out_dtype],
        )[0]
    else:
        p_pg = pcache.get_or_make(
            mx,
            ("mpp_g", gn_rt, orig_i, gpad_n, gpad_k, max_tiles, num_experts),
            [gn_rt, orig_i, gpad_n, gpad_k, max_tiles, num_experts],
        )
        g_sorted = gk["moe_pre_proj"](
            inputs=[
                gate_trellis, gate_s_row, bg_f32 if gate_bias is not None else dummy_f32,
                xg_rot, xg_sc, tok_order, tiles, lut_g, p_pg,
            ],
            template=[
                ("CB_ID", gcid),
                ("RATE_X2", gr),
                ("USE_TOK_ORDER", g_use_tok),
                ("HAS_BIAS", int(gate_bias is not None)),
                ("OutT", out_dtype),
            ],
            grid=(gn_rt * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(slots, orig_i)],
            output_dtypes=[out_dtype],
        )[0]

        if up_s_u is gate_s_u and upad_k == gpad_k:
            xu_rot, xu_sc, u_use_tok = xg_rot, xg_sc, g_use_tok
        else:
            xu_rot, xu_sc, u_use_tok = _prep_norm(x2d, up_s_u, upad_k, orig_h_in, usu_pe, use_tok_map=True)

        p_pu = pcache.get_or_make(
            mx,
            ("mpp_u", un_rt, orig_i, upad_n, upad_k, max_tiles, num_experts),
            [un_rt, orig_i, upad_n, upad_k, max_tiles, num_experts],
        )
        u_sorted = uk["moe_pre_proj"](
            inputs=[
                up_trellis, up_s_row, bu_f32 if up_bias is not None else dummy_f32,
                xu_rot, xu_sc, tok_order, tiles, lut_u, p_pu,
            ],
            template=[
                ("CB_ID", ucid),
                ("RATE_X2", ur),
                ("USE_TOK_ORDER", u_use_tok),
                ("HAS_BIAS", int(up_bias is not None)),
                ("OutT", out_dtype),
            ],
            grid=(un_rt * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(slots, orig_i)],
            output_dtypes=[out_dtype],
        )[0]
        h_sorted = _run_act(g_sorted, u_sorted)

    hd_rot, hd_sc, d_use_tok = _prep_norm(h_sorted, down_s_u, dpad_k, orig_i, dsu_pe, use_tok_map=False)
    p_pd = pcache.get_or_make(
        mx,
        ("mpp_d", dn_rt, orig_h_out, dpad_n, dpad_k, max_tiles, num_experts),
        [dn_rt, orig_h_out, dpad_n, dpad_k, max_tiles, num_experts],
    )
    y_sorted = dk["moe_pre_proj"](
        inputs=[down_trellis, down_s_row, bd_f32, hd_rot, hd_sc, tok_order, tiles, lut_d, p_pd],
        template=[
            ("CB_ID", dcid),
            ("RATE_X2", dr),
            ("USE_TOK_ORDER", d_use_tok),
            ("HAS_BIAS", has_dn_bias),
            ("OutT", out_dtype),
        ],
        grid=(dn_rt * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(slots, orig_h_out)],
        output_dtypes=[out_dtype],
    )[0]

    y_flat = y_sorted[inv_order]
    return y_flat.reshape(*indices.shape, orig_h_out)
