# SPDX-License-Identifier: Apache-2.0
"""Fused shared-expert + scalar gate + routed MoE combine plan for MLX decode/verify."""
from __future__ import annotations

import functools
from typing import Any

from .._native_mlx import load_mlx_shader
from ._state import _exact_fp32_enabled, _pkg
from .kernels import _clamp_pow2_sk, _get_lut_f16, _is_ultra_apple_gpu
from .layout import _is_lm_trellis, _valid_mlx_bpw_codebook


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
    if not _valid_mlx_bpw_codebook(rate_x2, cb_id):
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


def _probe_matches(mx: Any, got: Any, ref: Any) -> bool:
    """Require finite probe outputs with at most 2% relative RMS error."""
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return False
    expected = ref.astype(mx.float32)
    diff = got.astype(mx.float32) - expected
    power = mx.mean(expected * expected)
    error = mx.mean(diff * diff)
    return bool((mx.isfinite(power) & mx.isfinite(error) & (error <= 0.02**2 * power)).item())


class SharedExpertPlan:
    """2-kernel fused shared-expert + scalar gate + top-k routed combine (`M=1..8`)."""

    def __init__(self, block: Any, linear_type: type, nn_linear: type) -> None:
        mx, _ = _pkg()._require_mlx()
        sh = getattr(block, "shared_expert", None)
        sg = getattr(block, "shared_expert_gate", None)
        if sh is None or sg is None or type(sg) is not nn_linear or "bias" in sg:
            raise ValueError("unsupported shared_expert or shared_expert_gate")
        gw = getattr(sg, "weight", None)
        if gw is None or len(gw.shape) != 2 or gw.shape[0] != 1 or gw.dtype != mx.bfloat16:
            raise ValueError("unsupported shared_expert_gate weight")
        gp, up, dp = (getattr(sh, k, None) for k in ("gate_proj", "up_proj", "down_proj"))
        if any(type(p) is not linear_type for p in (gp, up, dp)):
            raise ValueError("shared_expert projections must be UTQMLXLinear")
        self.h, self.i = int(gw.shape[1]), int(gp.out_features)
        self.top_k = int(getattr(block, "top_k", 8))
        if (self.h <= 0 or self.i <= 0 or self.h % 128 or self.i % 128 or not 1 <= self.top_k <= 32):
            raise ValueError("unsupported shared expert geometry")
        gs = _linear_sig(gp, self.h, self.i, mx)
        us = _linear_sig(up, self.h, self.i, mx)
        ds = _linear_sig(dp, self.i, self.h, mx)
        if gs is None or us is None or ds is None:
            raise ValueError("shared_expert projections incompatible with fused lane-major kernel")
        if gs[:2] != us[:2] or gp.s_u is not up.s_u:
            raise ValueError("shared_expert gate_proj and up_proj must share (cb, rate, signs)")

        self.mx = mx
        self.gu_cb, self.gu_r = gs[0], gs[1]
        self.dn_cb, self.dn_r = ds[0], ds[1]
        self.sk_gu = _clamp_pow2_sk(16 if _is_ultra_apple_gpu(mx) else 8, self.h // 128)
        self.sk_dn = _clamp_pow2_sk(4, self.i // 128)
        self.template = (
            self.h, self.i, self.top_k, self.gu_cb, self.gu_r, self.sk_gu, self.dn_cb, self.dn_r, self.sk_dn,
        )
        self.gu_tpl = [("CB_ID", self.gu_cb), ("RATE_X2", self.gu_r), ("SK", self.sk_gu), ("H", self.h), ("I", self.i)]
        self.dn_tpl = [
            ("CB_ID", self.dn_cb), ("RATE_X2", self.dn_r), ("SK", self.sk_dn),
            ("H", self.h), ("I", self.i), ("TOPK", self.top_k),
        ]
        self._sigs = (gs, us, ds, id(gw))
        self._gu_lut = _get_lut_f16(self.gu_cb)
        self._dn_lut = _get_lut_f16(self.dn_cb)
        self._k_gu = _shared_kernel(True)
        self._k_dn = _shared_kernel(False)

    @classmethod
    def try_create(cls, block: Any, linear_type: type, nn_linear: type) -> SharedExpertPlan | None:
        try:
            return cls(block, linear_type, nn_linear)
        except (AttributeError, TypeError, ValueError):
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
            or getattr(block, "top_k", 8) != self.top_k
            or id(gw) != self._sigs[3]
            or "bias" in sg
            or tuple(int(d) for d in gw.shape) != (1, self.h)
            or gw.dtype != self.mx.bfloat16
        ):
            return False
        gp, up, dp = sh["gate_proj"], sh["up_proj"], sh["down_proj"]
        gs = _linear_sig(gp, self.h, self.i, self.mx)
        us = _linear_sig(up, self.h, self.i, self.mx)
        ds = _linear_sig(dp, self.i, self.h, self.mx)
        return (gs, us, ds) == self._sigs[:3] and gp.s_u is up.s_u

    def run(self, x: Any, routed: Any, scores: Any, weights: tuple[Any, ...]) -> Any:
        mx = self.mx
        gu_su, g_tr, g_sr, u_tr, u_sr, dn_su, d_tr, d_sr, gate_w = weights
        if (x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != self.h or not 1 <= x.shape[1] <= 8
                or scores.shape != (*x.shape[:2], self.top_k) or routed.shape != (*scores.shape, self.h)
                or any(arr.dtype != mx.bfloat16 for arr in (x, routed, scores))):
            raise ValueError("unsupported shared expert inputs")
        rows = int(x.shape[1])
        h = self._k_gu(
            inputs=[x, gu_su, g_tr, g_sr, u_tr, u_sr, self._gu_lut],
            template=self.gu_tpl,
            grid=(self.i * self.sk_gu, rows, 1),
            threadgroup=(self.sk_gu * 32, 1, 1),
            output_shapes=[(1, rows, self.i)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return self._k_dn(
            inputs=[h, dn_su, d_tr, d_sr, x, gate_w, routed, scores, self._dn_lut],
            template=self.dn_tpl,
            grid=(self.h * self.sk_dn, rows, 1),
            threadgroup=(self.sk_dn * 32, 1, 1),
            output_shapes=[(1, rows, self.h)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def verify_shared(self, block: Any) -> None:
        """Check the shared term without a routed contribution masking activation errors."""
        mx = self.mx
        x = ((mx.arange(self.h) % 31 - 15) * 0.0625).astype(mx.bfloat16).reshape(1, 1, self.h)
        routed = mx.zeros((1, 1, self.top_k, self.h), dtype=mx.bfloat16)
        scores = mx.zeros((1, 1, self.top_k), dtype=mx.bfloat16)
        weights = self.live_weights(block)
        # Exercise the nonlinear part even for small projection scales.
        gate = block.shared_expert.gate_proj(x).astype(mx.float32)
        rms = mx.sqrt(mx.mean(gate * gate))
        normalized = (x / mx.maximum(rms, 1e-6)).astype(mx.bfloat16)
        # A saturated scalar gate could hide the activation on the rescaled input.
        neutral = (*weights[:-1], mx.zeros_like(weights[-1]))
        ref = mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)
        got = self.run(x, routed, scores, weights)
        isolated = self.run(normalized, routed, scores, neutral)
        if not (_probe_matches(mx, got, ref)
                and _probe_matches(mx, isolated, block.shared_expert(normalized) * 0.5)):
            raise ValueError("fused shared_expert disagrees with stock shared term")

    def verify(self, block: Any) -> None:
        """Verify accuracy vs stock path AND strict 0-ULP M=1 == M=8 row-invariance."""
        mx = self.mx
        self.verify_shared(block)
        scale = mx.array(0.0625, dtype=mx.bfloat16)
        x8 = ((mx.arange(8 * self.h) % 31 - 15).astype(mx.bfloat16) * scale).reshape(1, 8, self.h)
        r8 = (mx.arange(8 * self.top_k * self.h) % 19 - 9).astype(mx.bfloat16)
        r8 = (r8 * scale).reshape(1, 8, self.top_k, self.h)
        s8 = mx.full((1, 8, self.top_k), 1.0 / self.top_k, dtype=mx.bfloat16)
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
        if not _probe_matches(mx, y_f8[:, :1], y_ref1):
            raise ValueError("fused shared_expert disagrees with stock shared_expert + combine")


@functools.lru_cache(maxsize=None)
def _shared_block_type(base: type) -> type:
    class SharedBlock(base):
        def __call__(self, x: Any) -> Any:
            plan = self._utq_shared_plan
            if (self.training or getattr(self, "sharding_group", None) is not None
                    or x.shape != (1, 1, plan.h) or x.dtype != plan.mx.bfloat16
                    or not plan.matches(self)):
                return super().__call__(x)
            return _shared_decode(self, plan, x)

    return SharedBlock


def _shared_decode(block: Any, plan: SharedExpertPlan, x: Any) -> Any:
    """Preserve the upstream router and top-k ordering for each supported mlx-lm block."""
    mx = plan.mx
    probs = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = plan.top_k
    if hasattr(block, "norm_topk_prob"):
        ids = mx.argpartition(probs, kth=-k, axis=-1)[..., -k:]
    else:
        ids = mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k]
    ids = mx.stop_gradient(ids)
    scores = mx.take_along_axis(probs, ids, axis=-1)
    if getattr(block, "norm_topk_prob", False):
        scores = scores / scores.sum(axis=-1, keepdims=True)
    routed = block.switch_mlp(x, ids)
    if scores.dtype != mx.bfloat16 or routed.dtype != mx.bfloat16:
        shared = mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)
        return (routed * scores[..., None]).sum(axis=-2) + shared
    return plan.run(x, routed, scores, plan.live_weights(block))


def install_shared_experts(model: Any, linear_type: type, nn_linear: type) -> int:
    """Enable verified single-row shared experts on compatible standalone mlx-lm blocks."""
    from .._core.env import env_bool
    from ._state import _STANDALONE_FAST_PATHS

    if not _STANDALONE_FAST_PATHS.get() or not env_bool("UTQ_MLX_SHARED_FUSED", True):
        return 0
    layers = getattr(getattr(model, "model", model), "layers", ())
    verified = set()
    count = 0
    for layer in layers:
        block = getattr(layer, "mlp", None)
        base = type(block)
        if (base.__module__, base.__name__) not in (
            ("mlx_lm.models.qwen3_next", "Qwen3NextSparseMoeBlock"),
            ("mlx_lm.models.qwen2_moe", "Qwen2MoeSparseMoeBlock"),
        ):
            continue
        if (getattr(block, "sharding_group", None) is not None or block.training
                or not hasattr(block, "top_k") or not 1 <= block.top_k <= block.num_experts):
            continue
        plan = SharedExpertPlan.try_create(block, linear_type, nn_linear)
        if plan is None:
            continue
        key = (base, plan.template, getattr(block, "norm_topk_prob", False))
        try:
            if key not in verified:
                plan.verify(block)
                mx = plan.mx
                x = ((mx.arange(plan.h) % 31 - 15) * 0.0625).astype(mx.bfloat16).reshape(1, 1, plan.h)
                if not _probe_matches(mx, _shared_decode(block, plan, x), block(x)):
                    continue
                verified.add(key)
            else:
                plan.verify_shared(block)
            object.__setattr__(block, "_utq_shared_plan", plan)
            object.__setattr__(block, "__class__", _shared_block_type(base))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            continue
        count += 1
    return count
