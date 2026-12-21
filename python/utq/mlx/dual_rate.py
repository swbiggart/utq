# SPDX-License-Identifier: Apache-2.0
"""Qwen4 K=2 launch plans for single-device MLX inference."""
from __future__ import annotations

import functools
from typing import Any

from .._core.env import temporary_env
from .._native_mlx import load_mlx_shader
from ._state import _exact_fp32_enabled, _pkg
from .kernels import _choose_moe_dec_sk_tg, _get_kernels, _get_lut_f16
from .nax_moe import _nax_dual_prefill_kernel, _nax_dual_tile_kernel, _nax_moe_enabled

_PAIRS = (
    ((0, 6), (0, 7)),
    ((0, 7), (2, 8)),
    ((2, 8), (2, 9)),
    ((2, 9), (2, 10)),
)
_VERIFIED_TEMPLATES: set[tuple[Any, ...]] = set()


def _route_table(switch: Any) -> tuple[list[int], tuple[int, int, int, int]]:
    """Validate every address calculation before passing pointers to Metal."""
    if switch.strict_bounds or switch._all_reduce_group is not None or len(switch.buckets) != 2:
        raise ValueError("expected two local inference buckets")
    a, b = switch.buckets
    pair = tuple((sub.gate_codebook_id, sub.gate_rate_x2) for sub in (a, b))
    if pair not in _PAIRS:
        raise ValueError("unsupported Qwen4 codebook pair")
    routes = [-1] * 256
    for bank, sub in enumerate((a, b)):
        cb, rate = pair[bank]
        experts = switch._bucket_experts[bank]
        gu = (16, rate, cb, 512, 2048, 0)
        dn = (64, rate, cb, 2048, 512, 0)
        expected = (len(experts), 2048, 512, 2048, *gu, *gu, *dn, 0, 0, 0)
        if (
            sub._layout != "lane_major" or sub._validated_geom != expected
            or sub._current_geom_sig() != sub._geom_sig or sub._custom_activation is not None
            or sub._all_reduce_group is not None or sub.strict_bounds or _exact_fp32_enabled(sub.exact_fp32)
            or sub.prefill_threshold is not None or sub.min_slots_per_expert != 2.0
            or any(key in sub for key in ("gate_bias", "up_bias", "down_bias"))
            or sub.gate_s_u is not sub.up_s_u
            or sub.gate_s_u is not a.gate_s_u or sub.down_s_u is not a.down_s_u
        ):
            raise ValueError("expected unsharded, bias-free Qwen4 experts with shared signs")
        for local_id, expert in enumerate(experts):
            if not 0 <= expert < 256 or routes[expert] != -1:
                raise ValueError("invalid expert partition")
            routes[expert] = (bank << 8) | local_id
    if -1 in routes:
        raise ValueError("incomplete expert partition")
    return routes, (pair[0][0], pair[0][1], pair[1][0], pair[1][1])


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
    body = body.replace(scratch, "").replace(expert, "const uint e = global_id < 256u ? route & 255u : 256u;")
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
        "const uint route = global_id < 256u ? routes[global_id] : 0u;",
        "constexpr int HAS_BIAS = 0;",
    ]
    for bank in (0, 1):
        parts.append("if (route < 256u) {" if bank == 0 else "else {")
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
    """One global expert permutation. Plans are local to the loaded model, never cross-request activations."""

    def __init__(self, switch: Any):
        self.mx, _ = _pkg()._require_mlx()
        routes, (c0, r0, c1, r1) = _route_table(switch)
        self.template = [("C0", c0), ("R0", r0), ("C1", c1), ("R1", r1)]
        a, b = switch.buckets
        common = [self.mx.array(routes, dtype=self.mx.uint32), _get_lut_f16(c0), _get_lut_f16(c1)]
        self.gu = [*common, a.gate_trellis, a.gate_s_row, a.up_trellis, a.up_s_row,
                   b.gate_trellis, b.gate_s_row, b.up_trellis, b.up_s_row]
        self.dn = [*common, a.down_trellis, a.down_s_row, b.down_trellis, b.down_s_row]
        self.signs = (a.gate_s_u, a.down_s_u)
        self.geometry = (a._geom_sig, b._geom_sig)
        self.minimum = max(16, (max(switch._bucket_sizes) + 3) // 4)
        self.decode = []
        for gate, tiles, blocks in ((True, 16, 16), (False, 64, 4)):
            sk = [_choose_moe_dec_sk_tg(self.mx, tiles, 8, blocks, r, fused_gu=gate, exact_fp32=False)
                  for r in (r0, r1)]
            template = [*self.template, ("SK", max(sk)), ("T", self.mx.bfloat16)]
            if gate:
                template.extend([("SK0", sk[0]), ("SK1", sk[1])])
            elif sk[0] != sk[1]:
                raise ValueError("unequal down Split-K")
            self.decode.append((_kernel(gate, False), max(sk), template))
        self.pre = (_kernel(True, True), _kernel(False, True))

    def verify(self, switch: Any) -> None:
        """Verify decode banks and grouped prefill match the stock bucket path."""
        mx = self.mx
        use_nax = _nax_moe_enabled(mx)
        b0, b1 = switch._bucket_experts[0], switch._bucket_experts[1]
        dec_ids = [b0[i % len(b0)] for i in range(4)] + [b1[i % len(b1)] for i in range(4)]
        cases = (
            (1, mx.array(dec_ids, dtype=mx.uint32).reshape(1, 1, 8), False),
            (64, (mx.arange(64 * 8, dtype=mx.uint32) % 256).reshape(1, 64, 8), False),
            (257, mx.broadcast_to(mx.array(dec_ids, dtype=mx.uint32), (1, 257, 8)), True),
            (257, (mx.arange(257 * 8, dtype=mx.uint32) % 257).reshape(1, 257, 8), True),
        )
        for rows, ids, vary in cases:
            x = mx.broadcast_to((mx.arange(2048) % 31 - 15).astype(mx.bfloat16), (1, rows, 2048))
            if vary:
                x = x + (mx.arange(rows) % 7).astype(mx.bfloat16)[None, :, None]
            with temporary_env({"UTQ_MLX_NAX_MOE": "0"}):
                old = switch._call_buckets(x, ids)
            new = self.run(switch, x, ids)
            if rows >= 256 and use_nax:
                # Metal 4 NAX matmul2d uses hardware 64-way FP32 FMA reduction (<=1-2 BF16 ULP tie).
                if not bool(mx.all(mx.isfinite(new)).item()):
                    raise ValueError("dual-rate NAX kernel produced non-finite output")
                sentinel = (ids >= 256)[..., None]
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
        if switch.strict_bounds or switch._all_reduce_group is not None or len(switch.buckets) != 2:
            return False
        for sub, signature in zip(switch.buckets, self.geometry):
            if (sub._current_geom_sig() != signature or sub._all_reduce_group is not None
                    or sub.strict_bounds or _exact_fp32_enabled(sub.exact_fp32)
                    or sub.prefill_threshold is not None or sub.min_slots_per_expert != 2.0
                    or "gate_bias" in sub or "up_bias" in sub or "down_bias" in sub):
                return False
        return True

    def run(self, original: Any, x: Any, indices: Any) -> Any:
        mx = self.mx
        if (x.dtype != mx.bfloat16 or indices.dtype != mx.uint32 or x.ndim != 3
                or x.shape[-1] != 2048 or indices.shape != (*x.shape[:-1], 8)):
            return original._call_buckets(x, indices)
        rows = x.size // 2048
        if rows >= self.minimum:
            y = self._prefill(x, indices, rows)
        elif 1 <= rows <= 8:
            slots = rows * 8
            y = x
            for (kernel, sk, template), signs, inputs, n in zip(
                self.decode, self.signs, (self.gu, self.dn), (512, 2048)
            ):
                y = kernel(
                    inputs=[y, indices, signs, *inputs],
                    template=template,
                    grid=(n * sk, slots, 1), threadgroup=(32 * sk, 1, 1),
                    output_shapes=[(slots, n)], output_dtypes=[x.dtype],
                )[0]
        else:
            return original._call_buckets(x, indices)
        return y.reshape(*indices.shape, 2048)

    def _prefill(self, x: Any, indices: Any, rows: int) -> Any:
        mx = self.mx
        slots = rows * 8
        # Collapse all out-of-range IDs to a single zero-producing sentinel tile range.
        ids = mx.minimum(indices.reshape(-1), mx.array(256, dtype=mx.uint32))
        order = mx.argsort(ids)
        sorted_ids = ids[order]
        wide = rows >= 256
        use_nax = wide and _nax_moe_enabled(mx)
        bm = 64 if use_nax else (32 if wide else 16)
        count = 257 + slots // bm
        kernels = _get_kernels()
        if use_nax:
            tiles = _nax_dual_tile_kernel()(
                inputs=[sorted_ids, mx.array([slots, count], dtype=mx.uint32)],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(count, 4)], output_dtypes=[mx.uint32],
            )[0]
            nax_params = mx.array([count], dtype=mx.uint32)
        elif wide:
            tiles = _tile_kernel()(
                inputs=[sorted_ids, mx.array([slots, count], dtype=mx.uint32)],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(count, 4)], output_dtypes=[mx.uint32],
            )[0]
        else:
            tiles, _ = kernels["moe_build_tiles"](
                inputs=[sorted_ids, mx.array([slots, bm, count, 0], dtype=mx.uint32)],
                grid=(1, 1, 1), threadgroup=(1, 1, 1),
                output_shapes=[(count, 4), (1,)], output_dtypes=[mx.uint32, mx.uint32],
            )
        y = x
        for i, (m, k, n, weights) in enumerate(((rows, 2048, 512, self.gu), (slots, 512, 2048, self.dn))):
            tokens = order if i or wide else order // 8
            rot, scales = kernels["moe_prep_norm"](
                inputs=[y, self.signs[i], tokens, sorted_ids, mx.array([k, k, m, 0, 256], dtype=mx.uint32)],
                template=[("USE_TOK_MAP", 0), ("InT", x.dtype)],
                grid=(128, m, 1), threadgroup=(128, 1, 1),
                output_shapes=[(m, k), (m,)], output_dtypes=[mx.float16, mx.float32],
            )
            if not wide:
                params = mx.array([n // 32, n, n, k, count, 256, 0, 0, 0], dtype=mx.uint32)
                y = self.pre[i](
                    inputs=[rot, scales, tokens, tiles, params, *weights],
                    template=[*self.template, ("USE_TOK_ORDER", 1 - i), ("OutT", x.dtype)],
                    grid=(n * 4, count, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(slots, n)], output_dtypes=[x.dtype],
                )[0]
                continue
            if i:
                # Down uses a single matrix. Alias the unused up arguments in the shared kernel signature.
                weights = [*weights[:3], *weights[3:5], *weights[3:5], *weights[5:], *weights[5:]]
            if use_nax:
                x_in = rot[order // 8] if not i else rot
                y = _nax_dual_prefill_kernel()(
                    inputs=[x_in, scales, order, tiles, nax_params, *weights],
                    template=[*self.template, ("GU", 1 - i)],
                    grid=(n * (1 if i else 2), count, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(slots, n)], output_dtypes=[x.dtype],
                )[0]
                continue
            y = _wide_kernel()(
                inputs=[rot, scales, order, tiles, *weights],
                template=[*self.template, ("GU", 1 - i)],
                grid=(n * (1 if i else 2), count, 1), threadgroup=(128, 1, 1),
                output_shapes=[(slots, n)], output_dtypes=[x.dtype],
            )[0]
        return y
