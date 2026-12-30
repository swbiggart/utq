# SPDX-License-Identifier: Apache-2.0
"""Generalized K=2 DualRate MoE launch plans for single-device MLX inference (Qwen4, DeepSeek-V4.1, ...)."""
from __future__ import annotations

import functools
from typing import Any

from .._core.env import temporary_env
from .._native_mlx import load_mlx_shader
from ._state import _exact_fp32_enabled, _float_to_u32, _pkg
from .kernels import _choose_moe_dec_sk_tg, _get_kernels, _get_lut_f16
from .dual_rate_storage import _PAIRS as _PAIRS, _valid_bank_pair, build_dual_bank_storage as build_dual_bank_storage
from .moe_ops import _default_prefill_rows
from .nax_moe import _nax_dual_prefill_kernel, _nax_dual_tile_kernel, _nax_moe_enabled

_DEFAULT_TOP_K: dict[tuple[int, int, int], int] = {
    (256, 2048, 512): 8,    # Qwen4
    (384, 5120, 2304): 6,   # DeepSeek-V4.1
}
_VERIFIED_TEMPLATES: set[tuple[Any, ...]] = set()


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


def _validate_buckets_common(switch: Any) -> tuple[int, int, int, int, int]:
    """Validate unsharded, bias-free lane-major geometry shared across all buckets."""
    num_e = int(switch.num_experts)
    h, inter, h_out = int(switch.input_dims), int(switch.hidden_dims), int(switch.output_dims)
    if h != h_out or not (2 <= num_e <= 512 and h > 0 and inter > 0 and h % 128 == inter % 128 == 0):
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
    return num_e, h, inter, act_mode, lim_u32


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

    def __init__(self, switch: Any, *, top_k: int | None = None):
        self.mx, _ = _pkg()._require_mlx()
        routes_gu, routes_dn, (gc0, gr0, gc1, gr1), (dc0, dr0, dc1, dr1) = _route_table(switch)
        self.num_e, self.h, self.i, self.act_mode, self.lim_u32 = _validate_buckets_common(switch)
        if top_k is None:
            top_k = getattr(switch, "top_k", _DEFAULT_TOP_K.get((self.num_e, self.h, self.i)))
        if top_k is None or not 1 <= top_k <= min(self.num_e, 32):
            raise ValueError(f"unsupported DualRate top_k={top_k}")
        self.top_k = top_k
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
        self.minimum = 96 if nax_large else _default_prefill_rows(self.num_e, self.top_k)
        self.wide_min = 96 if nax_large else 256
        if _DEFAULT_TOP_K.get((self.num_e, self.h, self.i)) != self.top_k:
            self.wide_min = max(self.wide_min, (1024 + self.top_k - 1) // self.top_k)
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
        pre_rows = max(self.minimum, _default_prefill_rows(max_be, self.top_k))
        pre_ids = (mx.arange(pre_rows * self.top_k, dtype=mx.uint32) % self.num_e).reshape(1, pre_rows, self.top_k)
        dec_sent_u = mx.array([*dec_ids[:-1], self.num_e], dtype=mx.uint32).reshape(1, 1, self.top_k)
        dec_sent_s = mx.array([-1, *dec_ids[1:]], dtype=mx.int32).reshape(1, 1, self.top_k)
        wide_rows = max(257, self.wide_min + 1, pre_rows)
        cases = (
            (1, mx.array(dec_ids, dtype=mx.uint32).reshape(1, 1, self.top_k), False),
            (1, dec_sent_u, False),
            (1, dec_sent_s, False),
            (pre_rows, pre_ids, False),
            (wide_rows, mx.broadcast_to(mx.array(dec_ids, dtype=mx.uint32), (1, wide_rows, self.top_k)), True),
            (wide_rows, (mx.arange(wide_rows * self.top_k, dtype=mx.uint32)
                         % (self.num_e + 1)).reshape(1, wide_rows, self.top_k), True),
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
