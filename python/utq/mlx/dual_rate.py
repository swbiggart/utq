# SPDX-License-Identifier: Apache-2.0
"""Generalized K=2 DualRate MoE launch plans for single-device MLX inference (Qwen4, DeepSeek-V4.1, ...)."""
from __future__ import annotations

import functools
from typing import Any

from .._core.env import temporary_env
from .._native_mlx import load_mlx_shader
from ._state import _exact_fp32_enabled, _float_to_u32, _pkg
from .kernels import _choose_moe_dec_sk_tg, _get_kernels, _get_lut_f16
from .layout import _mark_lm_trellis, _valid_mlx_bpw_codebook, transcode_to_lane_major
from .nax_moe import _nax_dual_prefill_kernel, _nax_dual_tile_kernel, _nax_moe_enabled

# Supported K=2 (cb_id, bpw_x2) bank pairs covering Qwen4 and DeepSeek-V4.1 Beat 1 mixes.
_PAIRS = (
    ((0, 2), (0, 3)),
    ((0, 2), (0, 4)),
    ((0, 2), (0, 5)),
    ((0, 3), (0, 4)),
    ((0, 3), (0, 5)),
    ((0, 3), (0, 6)),
    ((0, 4), (0, 5)),
    ((0, 4), (0, 6)),
    ((0, 5), (0, 6)),
    ((0, 6), (0, 7)),
    ((0, 7), (2, 8)),
    ((2, 8), (2, 9)),
    ((2, 9), (2, 10)),
)
_SUPPORTED_GEOMS: dict[tuple[int, int, int], int] = {
    (256, 2048, 512): 8,    # Qwen4
    (384, 5120, 2304): 6,   # DeepSeek-V4.1
}
_VERIFIED_TEMPLATES: set[tuple[Any, ...]] = set()


def _valid_bank_pair(pair: tuple[tuple[int, int], tuple[int, int]]) -> bool:
    (c0, r0), (c1, r1) = pair
    if not (_valid_mlx_bpw_codebook(r0, c0) and _valid_mlx_bpw_codebook(r1, c1)):
        return False
    return pair in _PAIRS or (c0 == c1 and r0 == r1)


def build_dual_bank_storage(
    mx: Any,
    gn: dict[str, Any],
    un: dict[str, Any],
    dn: dict[str, Any],
    *,
    slice_fn: Any,
    shared_gu_su: bool,
    eff_layout: str,
    strict_bounds: bool,
    has_bias: bool,
    act_mode: int | None,
    activation: Any | None,
) -> tuple[dict[str, Any], list[tuple[Any, list[int], Any]]] | None:
    """Build zero-copy 2-bank GU and 2-bank DN lane-major storage + contiguous triplet slices.

    Returns `(dual_banks, triplet_specs)` when experts have `<= 2` distinct GU `(cb, rate)` pairs
    and `<= 2` distinct DN `(cb, rate)` pairs (with `gate == up` per expert and `len(triplets) >= 2`).
    Every triplet bucket is a zero-copy axis-0 slice of its GU and DN bank (1.00x GPU memory).
    """
    num_e = int(gn["E"])
    h, inter, h_out = int(gn["orig_k"]), int(gn["orig_n"]), int(dn["orig_n"])
    if (
        eff_layout != "lane_major"
        or strict_bounds
        or has_bias
        or activation is not None
        or act_mode not in (0, 1)
        or h != h_out
        or gn["pad_k"] != h
        or gn["pad_n"] != inter
        or dn["pad_k"] != inter
        or dn["pad_n"] != h
        or gn["su_per_e"]
        or un["su_per_e"]
        or dn["su_per_e"]
        or not shared_gu_su
        or num_e > 512
        or (h % 128) != 0
        or (inter % 128) != 0
    ):
        return None

    gu_set: set[tuple[int, int]] = set()
    dn_set: set[tuple[int, int]] = set()
    cells: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = {}
    for e in range(num_e):
        gs = (int(gn["cbs"][e]), int(gn["rates"][e]))
        us = (int(un["cbs"][e]), int(un["rates"][e]))
        ds = (int(dn["cbs"][e]), int(dn["rates"][e]))
        if gs != us:
            return None
        gu_set.add(gs)
        dn_set.add(ds)
        cells.setdefault((gs, ds), []).append(e)

    if len(cells) < 2 or len(gu_set) > 2 or len(dn_set) > 2:
        return None
    gu_pairs = sorted(gu_set)
    dn_pairs = sorted(dn_set)
    gu_pair_2 = (gu_pairs[0], gu_pairs[1] if len(gu_pairs) == 2 else gu_pairs[0])
    dn_pair_2 = (dn_pairs[0], dn_pairs[1] if len(dn_pairs) == 2 else dn_pairs[0])
    if not (_valid_bank_pair(gu_pair_2) and _valid_bank_pair(dn_pair_2)):
        return None

    gu_banks: list[tuple[Any, Any, Any, Any]] = []
    gu_slices: dict[tuple[int, int], tuple[int, int]] = {}
    routes_gu = [-1] * num_e
    gu_su = None
    for gi, gp in enumerate(gu_pairs):
        order: list[int] = []
        for di, dp in enumerate(dn_pairs):
            exps = cells.get((gp, dp), [])
            lo = len(order)
            order.extend(exps)
            gu_slices[(gi, di)] = (lo, len(order))
        gtw, gsr, gsu, _ = slice_fn(mx, gn, order, gp[1])
        utw, usr, _usu, _ = slice_fn(mx, un, order, gp[1])
        gtw = transcode_to_lane_major(gtw, rate_x2=gp[1])
        utw = transcode_to_lane_major(utw, rate_x2=gp[1])
        gsr = gsr if gsr.dtype == mx.float32 else gsr.astype(mx.float32)
        usr = usr if usr.dtype == mx.float32 else usr.astype(mx.float32)
        if gu_su is None:
            gu_su = gsu if gsu.dtype == mx.uint32 else gsu.astype(mx.uint32)
        mx.eval(gtw, gsr, utw, usr, gu_su)
        gu_banks.append((gtw, gsr, utw, usr))
        for local_i, global_e in enumerate(order):
            routes_gu[global_e] = (gi << 16) | local_i

    dn_banks: list[tuple[Any, Any]] = []
    dn_slices: dict[tuple[int, int], tuple[int, int]] = {}
    routes_dn = [-1] * num_e
    dn_su = None
    for di, dp in enumerate(dn_pairs):
        order = []
        for gi, gp in enumerate(gu_pairs):
            exps = cells.get((gp, dp), [])
            lo = len(order)
            order.extend(exps)
            dn_slices[(gi, di)] = (lo, len(order))
        dtw, dsr, dsu, _ = slice_fn(mx, dn, order, dp[1])
        dtw = transcode_to_lane_major(dtw, rate_x2=dp[1])
        dsr = dsr if dsr.dtype == mx.float32 else dsr.astype(mx.float32)
        if dn_su is None:
            dn_su = dsu if dsu.dtype == mx.uint32 else dsu.astype(mx.uint32)
        mx.eval(dtw, dsr, dn_su)
        dn_banks.append((dtw, dsr))
        for local_i, global_e in enumerate(order):
            routes_dn[global_e] = (di << 16) | local_i

    if -1 in routes_gu or -1 in routes_dn:
        raise ValueError("incomplete dual-bank expert partition")

    if len(gu_banks) == 1:
        gu_banks.append(gu_banks[0])
    if len(dn_banks) == 1:
        dn_banks.append(dn_banks[0])

    triplet_specs = []
    for gi, gp in enumerate(gu_pairs):
        gtw_b, gsr_b, utw_b, usr_b = gu_banks[gi]
        for di, dp in enumerate(dn_pairs):
            exps = cells.get((gp, dp), [])
            if not exps:
                continue
            glo, ghi = gu_slices[(gi, di)]
            dlo, dhi = dn_slices[(gi, di)]
            dtw_b, dsr_b = dn_banks[di]
            gtw_s = gtw_b if (glo == 0 and ghi == int(gtw_b.shape[0])) else _mark_lm_trellis(gtw_b[glo:ghi])
            utw_s = utw_b if (glo == 0 and ghi == int(utw_b.shape[0])) else _mark_lm_trellis(utw_b[glo:ghi])
            gsr_s = gsr_b if (glo == 0 and ghi == int(gsr_b.shape[0])) else gsr_b[glo:ghi]
            usr_s = usr_b if (glo == 0 and ghi == int(usr_b.shape[0])) else usr_b[glo:ghi]
            dtw_s = dtw_b if (dlo == 0 and dhi == int(dtw_b.shape[0])) else _mark_lm_trellis(dtw_b[dlo:dhi])
            dsr_s = dsr_b if (dlo == 0 and dhi == int(dsr_b.shape[0])) else dsr_b[dlo:dhi]
            sig = (gp, gp, dp)
            triplet_specs.append((sig, list(exps), (gtw_s, gsr_s, gu_su, utw_s, usr_s, gu_su, dtw_s, dsr_s, dn_su)))

    dual_banks = {
        "gu_banks": gu_banks,
        "dn_banks": dn_banks,
        "gu_pair": gu_pair_2,
        "dn_pair": dn_pair_2,
        "routes_gu": routes_gu,
        "routes_dn": routes_dn,
        "gu_su": gu_su,
        "dn_su": dn_su,
    }
    return dual_banks, triplet_specs


def _route_table(switch: Any) -> tuple[list[int], list[int], tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Validate every address calculation before passing pointers to Metal."""
    if switch.strict_bounds or switch._all_reduce_group is not None:
        raise ValueError("expected local inference buckets without strict_bounds")
    banks = getattr(switch, "_dual_banks", None)
    if banks is not None:
        if len(switch.buckets) < 2 or len(switch.buckets) > 4:
            raise ValueError("expected 2..4 local dual-bank buckets")
        gp, dp = banks["gu_pair"], banks["dn_pair"]
        if not (_valid_bank_pair(gp) and _valid_bank_pair(dp)):
            raise ValueError("unsupported dual-bank codebook pair")
        _validate_buckets_common(switch)
        return (
            list(banks["routes_gu"]),
            list(banks["routes_dn"]),
            (gp[0][0], gp[0][1], gp[1][0], gp[1][1]),
            (dp[0][0], dp[0][1], dp[1][0], dp[1][1]),
        )

    if len(switch.buckets) != 2:
        raise ValueError("expected two local inference buckets")
    a, b = switch.buckets
    gp = ((a.gate_codebook_id, a.gate_rate_x2), (b.gate_codebook_id, b.gate_rate_x2))
    dp = ((a.down_codebook_id, a.down_rate_x2), (b.down_codebook_id, b.down_rate_x2))
    if not (_valid_bank_pair(gp) and _valid_bank_pair(dp)):
        raise ValueError("unsupported codebook pair")
    num_e = int(switch.num_experts)
    _validate_buckets_common(switch)
    routes = [-1] * num_e
    for bank, sub in enumerate((a, b)):
        experts = switch._bucket_experts[bank]
        for local_id, expert in enumerate(experts):
            if not 0 <= expert < num_e or routes[expert] != -1:
                raise ValueError("invalid expert partition")
            routes[expert] = (bank << 16) | local_id
    if -1 in routes:
        raise ValueError("incomplete expert partition")
    return (
        routes,
        routes,
        (gp[0][0], gp[0][1], gp[1][0], gp[1][1]),
        (dp[0][0], dp[0][1], dp[1][0], dp[1][1]),
    )


def _validate_buckets_common(switch: Any) -> tuple[int, int, int, int, int, int]:
    """Validate unsharded, bias-free lane-major geometry shared across all buckets."""
    num_e = int(switch.num_experts)
    h, inter, h_out = int(switch.input_dims), int(switch.hidden_dims), int(switch.output_dims)
    if h != h_out or (num_e, h, inter) not in _SUPPORTED_GEOMS:
        raise ValueError(f"unsupported DualRate geometry E={num_e}, H={h}, I={inter}")
    a = switch.buckets[0]
    act_mode = a.act_mode
    if act_mode not in (0, 1):
        raise ValueError(f"unsupported DualRate act_mode={act_mode!r}")
    lim_u32 = _float_to_u32(float(a.swiglu_limit))
    if float(a.linear_beta) != 0.0:
        raise ValueError("DualRate requires linear_beta == 0")
    for sub, experts in zip(switch.buckets, switch._bucket_experts):
        gu = (inter // 32, sub.gate_rate_x2, sub.gate_codebook_id, inter, h, 0)
        dn = (h // 32, sub.down_rate_x2, sub.down_codebook_id, h, inter, 0)
        expected = (len(experts), h, inter, h, *gu, *gu, *dn, act_mode, lim_u32, 0)
        if (
            sub._layout != "lane_major"
            or sub._validated_geom != expected
            or sub._current_geom_sig() != sub._geom_sig
            or sub._custom_activation is not None
            or sub._all_reduce_group is not None
            or sub.strict_bounds
            or _exact_fp32_enabled(sub.exact_fp32)
            or sub.prefill_threshold is not None
            or sub.min_slots_per_expert != 2.0
            or any(key in sub for key in ("gate_bias", "up_bias", "down_bias"))
            or sub.gate_s_u is not sub.up_s_u
            or sub.gate_s_u is not a.gate_s_u
            or sub.down_s_u is not a.down_s_u
        ):
            raise ValueError("expected unsharded, bias-free lane-major experts with shared signs")
    return num_e, h, inter, _SUPPORTED_GEOMS[(num_e, h, inter)], act_mode, lim_u32


@functools.lru_cache(maxsize=4)
def _kernel(gate: bool, prefill: bool) -> Any:
    mx, _ = _pkg()._require_mlx()
    label = "gu" if gate else "dn"
    weights = ["g0", "gs0", "u0", "us0", "g1", "gs1", "u1", "us1"] if gate else ["d0", "ds0", "d1", "ds1"]
    if prefill:
        inputs = ["x_rot_f16", "x_scale", "tok_order", "tiles", "params"]
        source = _prefill_source(gate)
    else:
        inputs = ["x", "ids", "signs"]
        source = load_mlx_shader(f"_UTQ_MLX_DUAL_{label.upper()}_SRC")
    return mx.fast.metal_kernel(
        name=f"utq_dual_{label}_{'prefill' if prefill else 'decode'}",
        input_names=[*inputs, "routes", "lut0", "lut1", *weights],
        output_names=["out"],
        header=load_mlx_shader("_UTQ_MLX_LM_HEADER"),
        source=source,
    )


def _prefill_source(gate: bool) -> str:
    """Specialize the stock lane-major tile twice, sharing one threadgroup allocation."""
    op = "GU_ACT" if gate else "PROJ"
    body = load_mlx_shader(f"_UTQ_MLX_MOE_PRE_{op}_LM_SRC")
    scratch = f"threadgroup UtqMoePreSm<LUT_SZ, 16u, LD, LD, LDC, {2 if gate else 1}u> sm;"
    expert = "const uint e       = tiles[t_idx * 4u + 0u];"
    if body.count(scratch) != 1 or body.count(expert) != 1:
        raise ValueError("unexpected lane-major tile source")
    if body.count("OutT(NAN)") != 1:
        raise ValueError("unexpected invalid expert handling")
    exp_expr = "const uint e = global_id < uint(NUM_E) ? route & 0xFFFFu : uint(NUM_E);"
    body = body.replace(scratch, "").replace(expert, exp_expr)
    body = body.replace("OutT(NAN)", "OutT(0)")
    # The down tile scatters directly back to slot order, saving the inverse sort and gather.
    if not gate:
        dst = "y[ulong(m_start + r) * orig_N + n_col]"
        if body.count(dst) != 2:
            raise ValueError("unexpected down tile store")
        body = body.replace(dst, "out[ulong(tok_order[m_start + r]) * orig_N + n_col]")
    parts = [
        scratch.replace("LUT_SZ, 16u, LD, LD, LDC", "1024u, 16u, 36u, 36u, 36u"),
        "const uint global_id = tiles[threadgroup_position_in_grid.y * 4u];",
        "const uint route = global_id < uint(NUM_E) ? routes[global_id] : 0u;",
        "constexpr int HAS_BIAS = 0;",
    ]
    for bank in (0, 1):
        parts.append("if ((route >> 16u) == 0u) {" if bank == 0 else "else {")
        parts.append(f"constexpr int CB_ID = {'C0' if bank == 0 else 'C1'}, RATE_X2 = R{bank};")
        parts.append(f"const auto lut_f16 = lut{bank};")
        if gate:
            parts.append(f"const auto wg = g{bank}, wu = u{bank};")
            parts.append(f"const auto srg = gs{bank}, sru = us{bank}, bg = gs{bank}, bu = us{bank};")
        else:
            parts.append(f"const auto words = d{bank}; const auto s_row = ds{bank}, bias = ds{bank};")
        parts.extend((body, "}"))
    return "\n".join(parts)


@functools.lru_cache(maxsize=1)
def _tile_kernel() -> Any:
    mx, _ = _pkg()._require_mlx()
    return mx.fast.metal_kernel(
        name="utq_dual_tiles", input_names=["ids", "params"], output_names=["tiles"],
        source=load_mlx_shader("_UTQ_MLX_DUAL_TILES_SRC"),
    )


@functools.lru_cache(maxsize=1)
def _wide_kernel() -> Any:
    mx, _ = _pkg()._require_mlx()
    header = load_mlx_shader("_UTQ_MLX_LM_HEADER") + "\n" + load_mlx_shader("_UTQ_MLX_DUAL_PRE_HEADER")
    return mx.fast.metal_kernel(
        name="utq_dual_wide_mma",
        input_names=["x", "scale", "order", "tiles", "routes", "lut0", "lut1",
                     "g0", "gs0", "u0", "us0", "g1", "gs1", "u1", "us1"],
        output_names=["out"], header=header, source=load_mlx_shader("_UTQ_MLX_DUAL_PRE_SRC"),
    )


class DualRate:
    """One global expert permutation per stage (GU & DN). Plans are local to the loaded model."""

    def __init__(self, switch: Any):
        self.mx, _ = _pkg()._require_mlx()
        routes_gu, routes_dn, (gc0, gr0, gc1, gr1), (dc0, dr0, dc1, dr1) = _route_table(switch)
        self.num_e, self.h, self.i, self.top_k, self.act_mode, self.lim_u32 = _validate_buckets_common(switch)
        self.gu_tpl = [("C0", gc0), ("R0", gr0), ("C1", gc1), ("R1", gr1)]
        self.dn_tpl = [("C0", dc0), ("R0", dr0), ("C1", dc1), ("R1", dr1)]
        self.geom_tpl = [
            ("NUM_E", self.num_e), ("H", self.h), ("I", self.i),
            ("TOPK", self.top_k), ("ACT_MODE", self.act_mode), ("ACT_LIM_U32", self.lim_u32),
        ]
        self.template = [*self.gu_tpl, *self.dn_tpl, *self.geom_tpl]
        banks = getattr(switch, "_dual_banks", None)
        self._banks_ref = banks
        r_gu = self.mx.array(routes_gu, dtype=self.mx.uint32)
        r_dn = r_gu if routes_dn == routes_gu else self.mx.array(routes_dn, dtype=self.mx.uint32)
        if banks is not None:
            g0, gs0, u0, us0 = banks["gu_banks"][0]
            g1, gs1, u1, us1 = banks["gu_banks"][1]
            d0, ds0 = banks["dn_banks"][0]
            d1, ds1 = banks["dn_banks"][1]
            self.signs = (banks["gu_su"], banks["dn_su"])
        else:
            a, b = switch.buckets
            g0, gs0, u0, us0 = a.gate_trellis, a.gate_s_row, a.up_trellis, a.up_s_row
            g1, gs1, u1, us1 = b.gate_trellis, b.gate_s_row, b.up_trellis, b.up_s_row
            d0, ds0, d1, ds1 = a.down_trellis, a.down_s_row, b.down_trellis, b.down_s_row
            self.signs = (a.gate_s_u, a.down_s_u)
        self.gu = [r_gu, _get_lut_f16(gc0), _get_lut_f16(gc1), g0, gs0, u0, us0, g1, gs1, u1, us1]
        self.dn = [r_dn, _get_lut_f16(dc0), _get_lut_f16(dc1), d0, ds0, d1, ds1]
        self.geometry = tuple(sub._geom_sig for sub in switch.buckets)
        nax_large = _nax_moe_enabled(self.mx) and self.num_e >= 384
        self.minimum = 96 if nax_large else max(16, (self.num_e + self.top_k - 1) // self.top_k)
        self.wide_min = 96 if nax_large else 256
        self.decode = []
        for gate, tiles, blocks, (r0, r1), tpl in (
            (True, self.i // 32, self.h // 128, (gr0, gr1), self.gu_tpl),
            (False, self.h // 32, self.i // 128, (dr0, dr1), self.dn_tpl),
        ):
            sk = [_choose_moe_dec_sk_tg(self.mx, tiles, self.top_k, blocks, r, fused_gu=gate, exact_fp32=False)
                  for r in (r0, r1)]
            stage_tpl = [
                *tpl, ("SK", max(sk)), ("SK0", sk[0]), ("SK1", sk[1]),
                ("NUM_E", self.num_e), ("H", self.h), ("I", self.i), ("T", self.mx.bfloat16),
            ]
            if gate:
                stage_tpl.extend([("TOPK", self.top_k), ("ACT_MODE", self.act_mode), ("ACT_LIM_U32", self.lim_u32)])
            self.decode.append((_kernel(gate, False), max(sk), stage_tpl))
        self.pre = (_kernel(True, True), _kernel(False, True))

    def verify(self, switch: Any) -> None:
        """Verify decode banks and grouped prefill match the stock bucket path."""
        mx = self.mx
        use_nax = _nax_moe_enabled(mx)
        exps_all = switch._bucket_experts
        dec_ids: list[int] = []
        for k_i in range(self.top_k):
            grp = exps_all[k_i % len(exps_all)]
            dec_ids.append(grp[(k_i // len(exps_all)) % len(grp)])
        max_be = max(sub.num_experts for sub in switch.buckets)
        pre_rows = min(255, max(self.minimum, (2 * max_be + self.top_k - 1) // self.top_k))
        pre_ids = (mx.arange(pre_rows * self.top_k, dtype=mx.uint32) % self.num_e).reshape(1, pre_rows, self.top_k)
        dec_sent_u = mx.array([*dec_ids[:-1], self.num_e], dtype=mx.uint32).reshape(1, 1, self.top_k)
        dec_sent_s = mx.array([-1, *dec_ids[1:]], dtype=mx.int32).reshape(1, 1, self.top_k)
        cases = (
            (1, mx.array(dec_ids, dtype=mx.uint32).reshape(1, 1, self.top_k), False),
            (1, dec_sent_u, False),
            (1, dec_sent_s, False),
            (pre_rows, pre_ids, False),
            (257, mx.broadcast_to(mx.array(dec_ids, dtype=mx.uint32), (1, 257, self.top_k)), True),
            (257, (mx.arange(257 * self.top_k, dtype=mx.uint32) % (self.num_e + 1)).reshape(1, 257, self.top_k), True),
        )
        for rows, ids, vary in cases:
            x = mx.broadcast_to((mx.arange(self.h) % 31 - 15).astype(mx.bfloat16), (1, rows, self.h))
            if vary:
                x = x + (mx.arange(rows) % 7).astype(mx.bfloat16)[None, :, None]
            with temporary_env({"UTQ_MLX_NAX_MOE": "0"}):
                old = switch._call_buckets(x, ids)
            new = self.run(switch, x, ids)
            if rows >= self.wide_min and use_nax:
                # Metal 4 NAX matmul2d uses hardware 64-way FP32 FMA reduction (<=1-2 BF16 ULP tie).
                if not bool(mx.all(mx.isfinite(new)).item()):
                    raise ValueError("dual-rate NAX kernel produced non-finite output")
                sentinel = (ids >= self.num_e)[..., None]
                if bool(mx.any(sentinel).item()):
                    if bool(mx.any(mx.where(sentinel, new != 0, False)).item()):
                        raise ValueError("dual-rate NAX kernel produced non-zero sentinel output")
                o_f = old.astype(mx.float32)
                n_f = new.astype(mx.float32)
                diff = mx.abs(o_f - n_f)
                max_ref = max(float(mx.max(mx.abs(o_f)).item()), 1.0)
                rms_ref = max(float(mx.sqrt(mx.mean(o_f * o_f)).item()), 1e-3)
                rms_err = float(mx.sqrt(mx.mean(diff * diff)).item())
                scale_atol = max(2e-2, 5e-3 * max_ref)
                if not bool(mx.allclose(o_f, n_f, rtol=2e-2, atol=scale_atol).item()) or rms_err > 5e-3 * rms_ref:
                    raise ValueError("dual-rate NAX kernel disagrees with stock UTQ")
                continue
            if not mx.array_equal(old, new).item():
                raise ValueError("dual-rate kernel disagrees with stock UTQ")

    def verify_once(self, switch: Any) -> None:
        key = (tuple(self.template), _nax_moe_enabled(self.mx))
        if key in _VERIFIED_TEMPLATES:
            return
        self.verify(switch)
        _VERIFIED_TEMPLATES.add(key)

    def matches(self, switch: Any) -> bool:
        if (
            switch.strict_bounds
            or switch._all_reduce_group is not None
            or len(switch.buckets) != len(self.geometry)
            or getattr(switch, "_dual_banks", None) is not self._banks_ref
        ):
            return False
        for sub, signature in zip(switch.buckets, self.geometry):
            if (sub._current_geom_sig() != signature or sub._all_reduce_group is not None
                    or sub.strict_bounds or _exact_fp32_enabled(sub.exact_fp32)
                    or sub.prefill_threshold is not None or sub.min_slots_per_expert != 2.0
                    or "gate_bias" in sub or "up_bias" in sub or "down_bias" in sub):
                return False
        return True

    def run(self, original: Any, x: Any, indices: Any, *, exact_rows: bool = False) -> Any:
        mx = self.mx
        if (
            x.dtype != mx.bfloat16
            or indices.dtype not in (mx.uint32, mx.int32)
            or x.ndim != 3
            or x.shape[-1] != self.h
            or indices.shape != (*x.shape[:-1], self.top_k)
        ):
            return (
                original._call_buckets(x, indices, exact_rows=True)
                if exact_rows else original._call_buckets(x, indices)
            )
        ids = indices if indices.dtype == mx.uint32 else mx.where(
            indices >= 0, indices.astype(mx.uint32), mx.array(self.num_e, dtype=mx.uint32)
        )
        rows = x.size // self.h
        if rows >= self.minimum and not exact_rows:
            y = self._prefill(x, ids, rows)
        elif rows >= 1:
            slots = rows * self.top_k
            y = x
            for (kernel, sk, template), signs, inputs, n in zip(
                self.decode, self.signs, (self.gu, self.dn), (self.i, self.h)
            ):
                y = kernel(
                    inputs=[y, ids, signs, *inputs],
                    template=template,
                    grid=(n * sk, slots, 1), threadgroup=(32 * sk, 1, 1),
                    output_shapes=[(slots, n)], output_dtypes=[x.dtype],
                )[0]
        else:
            return (
                original._call_buckets(x, indices, exact_rows=True)
                if exact_rows else original._call_buckets(x, indices)
            )
        return y.reshape(*indices.shape, self.h)

    def _prefill(self, x: Any, indices: Any, rows: int) -> Any:
        mx = self.mx
        slots = rows * self.top_k
        # Collapse all out-of-range IDs to a single zero-producing sentinel tile range.
        ids = mx.minimum(indices.reshape(-1), mx.array(self.num_e, dtype=mx.uint32))
        order = mx.argsort(ids)
        sorted_ids = ids[order]
        wide = rows >= self.wide_min
        use_nax = wide and _nax_moe_enabled(mx)
        bm = 64 if use_nax else (32 if wide else 16)
        count = self.num_e + 1 + slots // bm
        tg_e = 256 if self.num_e <= 256 else 512
        kernels = _get_kernels()
        if use_nax:
            tiles = _nax_dual_tile_kernel()(
                inputs=[sorted_ids, mx.array([slots, count, self.num_e], dtype=mx.uint32)],
                grid=(tg_e, 1, 1), threadgroup=(tg_e, 1, 1),
                output_shapes=[(count, 4)], output_dtypes=[mx.uint32],
            )[0]
            nax_params = mx.array([count], dtype=mx.uint32)
        elif wide:
            tiles = _tile_kernel()(
                inputs=[sorted_ids, mx.array([slots, count, self.num_e], dtype=mx.uint32)],
                grid=(tg_e, 1, 1), threadgroup=(tg_e, 1, 1),
                output_shapes=[(count, 4)], output_dtypes=[mx.uint32],
            )[0]
        else:
            tiles, _ = kernels["moe_build_tiles"](
                inputs=[sorted_ids, mx.array([slots, bm, count, 0], dtype=mx.uint32)],
                grid=(1, 1, 1), threadgroup=(1, 1, 1),
                output_shapes=[(count, 4), (1,)], output_dtypes=[mx.uint32, mx.uint32],
            )
        y = x
        for i, (m, k, n, weights, stage_tpl) in enumerate((
            (rows, self.h, self.i, self.gu, self.gu_tpl),
            (slots, self.i, self.h, self.dn, self.dn_tpl),
        )):
            tokens = order if i or wide else order // self.top_k
            rot, scales = kernels["moe_prep_norm"](
                inputs=[y, self.signs[i], tokens, sorted_ids, mx.array([k, k, m, 0, self.num_e], dtype=mx.uint32)],
                template=[("USE_TOK_MAP", 0), ("InT", x.dtype)],
                grid=(128, m, 1), threadgroup=(128, 1, 1),
                output_shapes=[(m, k), (m,)], output_dtypes=[mx.float16, mx.float32],
            )
            if not wide:
                params = mx.array(
                    [n // 32, n, n, k, count, self.num_e, self.act_mode, self.lim_u32, 0],
                    dtype=mx.uint32,
                )
                y = self.pre[i](
                    inputs=[rot, scales, tokens, tiles, params, *weights],
                    template=[*stage_tpl, ("NUM_E", self.num_e), ("USE_TOK_ORDER", 1 - i), ("OutT", x.dtype)],
                    grid=(n * 4, count, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(slots, n)], output_dtypes=[x.dtype],
                )[0]
                continue
            if i:
                # Down uses a single matrix. Alias the unused up arguments in the shared kernel signature.
                weights = [*weights[:3], *weights[3:5], *weights[3:5], *weights[5:], *weights[5:]]
            wide_tpl = [*stage_tpl, *self.geom_tpl, ("GU", 1 - i)]
            if use_nax:
                x_in = rot[order // self.top_k] if not i else rot
                y = _nax_dual_prefill_kernel()(
                    inputs=[x_in, scales, order, tiles, nax_params, *weights],
                    template=wide_tpl,
                    grid=(n * (1 if i else 2), count, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(slots, n)], output_dtypes=[x.dtype],
                )[0]
                continue
            y = _wide_kernel()(
                inputs=[rot, scales, order, tiles, *weights],
                template=wide_tpl,
                grid=(n * (1 if i else 2), count, 1), threadgroup=(128, 1, 1),
                output_shapes=[(slots, n)], output_dtypes=[x.dtype],
            )[0]
        return y
