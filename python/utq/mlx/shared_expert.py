# SPDX-License-Identifier: Apache-2.0
"""Fused Qwen4 shared-expert + scalar gate + routed MoE combine plan for MLX decode/verify."""
from __future__ import annotations

import functools
from typing import Any

from .._native_mlx import load_mlx_shader
from ..pack import valid_bpw_codebook
from ._state import _exact_fp32_enabled, _pkg
from .kernels import _get_lut_f16, _is_ultra_apple_gpu
from .layout import _is_lm_trellis


@functools.lru_cache(maxsize=2)
def _shared_kernel(gate_up: bool) -> Any:
    mx, _ = _pkg()._require_mlx()
    hdr = load_mlx_shader("_UTQ_MLX_LM_HEADER")
    if gate_up:
        return mx.fast.metal_kernel(
            name="utq_mlx_shared_gu_act",
            input_names=["x", "signs", "wg", "srg", "wu", "sru", "lut_f16"],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_SHARED_GU_SRC"),
            ensure_row_contiguous=True,
        )
    return mx.fast.metal_kernel(
        name="utq_mlx_shared_dn_combine",
        input_names=["h", "signs", "wd", "srd", "x_orig", "gate_w", "routed", "scores", "lut_f16"],
        output_names=["out"],
        header=hdr,
        source=load_mlx_shader("_UTQ_MLX_SHARED_DN_COMBINE_SRC"),
        ensure_row_contiguous=True,
    )


def _linear_sig(lin: Any, in_f: int, out_f: int, mx: Any) -> tuple[int, int, int, int, int] | None:
    if (
        getattr(lin, "_layout", None) != "lane_major"
        or int(getattr(lin, "in_features", -1)) != in_f
        or int(getattr(lin, "out_features", -1)) != out_f
        or int(getattr(lin, "padded_in", -1)) != in_f
        or int(getattr(lin, "padded_out", -1)) != out_f
        or "bias" in lin
        or getattr(lin, "_all_reduce_group", None) is not None
        or getattr(lin, "_sharding_mode", None) is not None
        or _exact_fp32_enabled(getattr(lin, "exact_fp32", None))
    ):
        return None
    cb_id = int(getattr(lin, "codebook_id", -1))
    rate_x2 = int(getattr(lin, "rate_x2", -1))
    if not valid_bpw_codebook(rate_x2, cb_id):
        return None
    tr = getattr(lin, "trellis", None)
    sr = getattr(lin, "s_row", None)
    su = getattr(lin, "s_u", None)
    if tr is None or sr is None or su is None:
        return None
    if (
        getattr(tr, "dtype", None) != mx.uint32
        or tuple(int(d) for d in tr.shape) != (out_f // 32, in_f // 8, 4 * rate_x2)
        or not _is_lm_trellis(tr)
        or getattr(sr, "dtype", None) != mx.float32
        or tuple(int(d) for d in sr.shape) != (out_f,)
        or getattr(su, "dtype", None) != mx.uint32
        or tuple(int(d) for d in su.shape) != (in_f // 32,)
    ):
        return None
    return (cb_id, rate_x2, id(tr), id(sr), id(su))


class SharedExpertPlan:
    """2-kernel fused Qwen4 shared-expert + scalar gate + top-8 routed combine (`M=1..8`)."""

    def __init__(self, block: Any, linear_type: type, nn_linear: type) -> None:
        mx, _ = _pkg()._require_mlx()
        sh = getattr(block, "shared_expert", None)
        sg = getattr(block, "shared_expert_gate", None)
        if sh is None or sg is None or type(sg) is not nn_linear or "bias" in sg:
            raise ValueError("unsupported shared_expert or shared_expert_gate")
        gw = getattr(sg, "weight", None)
        if gw is None or tuple(int(d) for d in gw.shape) != (1, 2048) or gw.dtype != mx.bfloat16:
            raise ValueError("unsupported shared_expert_gate weight")
        gp, up, dp = (getattr(sh, k, None) for k in ("gate_proj", "up_proj", "down_proj"))
        if any(type(p) is not linear_type for p in (gp, up, dp)):
            raise ValueError("shared_expert projections must be UTQMLXLinear")
        gs = _linear_sig(gp, 2048, 512, mx)
        us = _linear_sig(up, 2048, 512, mx)
        ds = _linear_sig(dp, 512, 2048, mx)
        if gs is None or us is None or ds is None:
            raise ValueError("shared_expert projections incompatible with fused lane-major kernel")
        if gs[:2] != us[:2] or gp.s_u is not up.s_u:
            raise ValueError("shared_expert gate_proj and up_proj must share (cb, rate, signs)")

        self.mx = mx
        self.gu_cb, self.gu_r = gs[0], gs[1]
        self.dn_cb, self.dn_r = ds[0], ds[1]
        self.sk_gu = 16 if _is_ultra_apple_gpu(mx) else 8
        self.sk_dn = 4
        self.template = (self.gu_cb, self.gu_r, self.sk_gu, self.dn_cb, self.dn_r, self.sk_dn)
        self._sigs = (gs, us, ds, id(gw))
        self._gu_lut = _get_lut_f16(self.gu_cb)
        self._dn_lut = _get_lut_f16(self.dn_cb)
        self._k_gu = _shared_kernel(True)
        self._k_dn = _shared_kernel(False)

    @classmethod
    def try_create(cls, block: Any, linear_type: type, nn_linear: type) -> SharedExpertPlan | None:
        try:
            return cls(block, linear_type, nn_linear)
        except ValueError:
            return None

    def live_weights(self, block: Any) -> tuple[Any, ...]:
        """Return live shared-expert arrays so `mx.compile` tracks in-place mutations."""
        mx = self.mx
        sh = block["shared_expert"]
        gp, up, dp = sh["gate_proj"], sh["up_proj"], sh["down_proj"]
        # Copy the tiny 64-256 B sign vectors so same-shard `signs_alias` sharing with
        # `switch_mlp` never collides with `mx.compile` captured inputs.
        return (
            mx.array(gp.s_u), gp.trellis, gp.s_row, up.trellis, up.s_row,
            mx.array(dp.s_u), dp.trellis, dp.s_row, block["shared_expert_gate"].weight,
        )

    def matches(self, block: Any) -> bool:
        sh = block["shared_expert"]
        sg = block["shared_expert_gate"]
        gw = getattr(sg, "weight", None)
        if (
            gw is None
            or id(gw) != self._sigs[3]
            or "bias" in sg
            or tuple(int(d) for d in gw.shape) != (1, 2048)
            or gw.dtype != self.mx.bfloat16
        ):
            return False
        gp, up, dp = sh["gate_proj"], sh["up_proj"], sh["down_proj"]
        gs = _linear_sig(gp, 2048, 512, self.mx)
        us = _linear_sig(up, 2048, 512, self.mx)
        ds = _linear_sig(dp, 512, 2048, self.mx)
        return (gs, us, ds) == self._sigs[:3] and gp.s_u is up.s_u

    def run(self, x: Any, routed: Any, scores: Any, weights: tuple[Any, ...]) -> Any:
        mx = self.mx
        gu_su, g_tr, g_sr, u_tr, u_sr, dn_su, d_tr, d_sr, gate_w = weights
        rows = int(x.shape[1])
        h = self._k_gu(
            inputs=[x, gu_su, g_tr, g_sr, u_tr, u_sr, self._gu_lut],
            template=[("CB_ID", self.gu_cb), ("RATE_X2", self.gu_r), ("SK", self.sk_gu)],
            grid=(16 * self.sk_gu * 32, rows, 1),
            threadgroup=(self.sk_gu * 32, 1, 1),
            output_shapes=[(1, rows, 512)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return self._k_dn(
            inputs=[h, dn_su, d_tr, d_sr, x, gate_w, routed, scores, self._dn_lut],
            template=[("CB_ID", self.dn_cb), ("RATE_X2", self.dn_r), ("SK", self.sk_dn)],
            grid=(64 * self.sk_dn * 32, rows, 1),
            threadgroup=(self.sk_dn * 32, 1, 1),
            output_shapes=[(1, rows, 2048)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def verify(self, block: Any) -> None:
        """Verify accuracy vs stock path AND strict 0-ULP M=1 == M=8 row-invariance."""
        mx = self.mx
        scale = mx.array(0.0625, dtype=mx.bfloat16)
        x8 = ((mx.arange(8 * 2048) % 31 - 15).astype(mx.bfloat16) * scale).reshape(1, 8, 2048)
        r8 = ((mx.arange(8 * 8 * 2048) % 19 - 9).astype(mx.bfloat16) * scale).reshape(1, 8, 8, 2048)
        s8 = mx.full((1, 8, 8), 0.125, dtype=mx.bfloat16)
        w = self.live_weights(block)

        y_f8 = self.run(x8, r8, s8, w)
        y_f1_rows = mx.concatenate(
            [self.run(x8[:, i : i + 1], r8[:, i : i + 1], s8[:, i : i + 1], w) for i in range(8)],
            axis=1,
        )
        if not bool(mx.array_equal(y_f8, y_f1_rows).item()):
            raise ValueError("fused shared_expert violated 0-ULP M=1 == M=8 invariance")

        sh_ref = block.shared_expert(x8[:, :1])
        gt_ref = block.shared_expert_gate(x8[:, :1])
        y_ref1 = (r8[:, :1] * s8[:, :1, :, None]).sum(axis=-2) + mx.sigmoid(gt_ref) * sh_ref
        if not bool(mx.all(mx.isfinite(y_f8)).item()):
            raise ValueError("fused shared_expert produced non-finite output")
        ref_f32 = y_ref1.astype(mx.float32)
        got_f32 = y_f8[:, :1].astype(mx.float32)
        if not bool(mx.allclose(ref_f32, got_f32, rtol=2e-2, atol=2e-2).item()):
            raise ValueError("fused shared_expert disagrees with stock shared_expert + combine")
