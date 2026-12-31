# SPDX-License-Identifier: Apache-2.0
"""Parallel slot-grouped lane-major MultiRate decode for batched routed slots."""
from __future__ import annotations

import functools
from typing import Any

from .._native_mlx import load_mlx_shader
from ._state import _pkg
from .kernels import _choose_moe_dec_sk_tg
from .multi_rate_storage import MAX_MULTI_RATE_BUCKETS


def _slot_tpl(
    pairs: tuple[tuple[int, int], ...],
    sk_list: list[int] | None = None,
) -> list[tuple[str, int]]:
    """Build compile-time template bindings for up to 8 active `(cb, rate)` slots."""
    tpl: list[tuple[str, int]] = [("K_ACT", len(pairs))]
    if sk_list is not None:
        tpl.append(("SK_MAX", max(sk_list)))
    for i in range(MAX_MULTI_RATE_BUCKETS):
        cb_i, r_i = pairs[i] if i < len(pairs) else (0, 2)
        tpl.append((f"C{i}", cb_i))
        tpl.append((f"R{i}", r_i))
        if sk_list is not None:
            tpl.append((f"S{i}", sk_list[i] if i < len(pairs) else 1))
    return tpl


@functools.lru_cache(maxsize=1)
def _group_slots_kernel() -> Any:
    mx, _ = _pkg()._require_mlx()
    return mx.fast.metal_kernel(
        name="utq_mlx_mr_group_slots",
        input_names=["eids", "params"],
        output_names=["groups"],
        source=load_mlx_shader("_UTQ_MLX_MULTI_GROUP_SLOTS_SRC"),
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _group_kernel() -> Any:
    mx, _ = _pkg()._require_mlx()
    return mx.fast.metal_kernel(
        name="utq_mlx_mr_group",
        input_names=[
            "x", "groups", "eids", "s_u", "wg_flat", "wu_flat", "g_word_off", "u_word_off", "e_rate_cb",
            "gs_row", "us_row", "g_bias", "u_bias", "lut_all", "params",
        ],
        output_names=["out"],
        header="\n".join(load_mlx_shader(name) for name in (
            "_UTQ_MLX_LM_HEADER", "_UTQ_MLX_MULTI_RATE_HEADER", "_UTQ_MLX_MULTI_GROUP_HEADER",
        )),
        source=load_mlx_shader("_UTQ_MLX_MULTI_GROUP_SRC"),
        ensure_row_contiguous=True,
    )


def run_grouped_decode(
    plan: Any, switch: Any, x: Any, ids: Any, top_k: int, slots: int, *, exact_fp32: bool,
) -> Any:
    """Group once in parallel for all projections. Every leader writes back in original slot order."""
    mx = plan.mx
    eids_clamped = mx.minimum(ids, mx.array(plan.num_e, dtype=mx.uint32))
    p_grp = plan._pcache.get_or_make(mx, ("mr_grp_slots", slots, plan.num_e), [slots, plan.num_e])
    grid_grp = ((slots + 255) // 256) * 256
    groups = _group_slots_kernel()(
        inputs=[eids_clamped, p_grp],
        grid=(grid_grp, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(slots, 4)],
        output_dtypes=[mx.uint32],
    )[0]
    kernel = _group_kernel()

    def project(src: Any, role: str, *, fused: bool = False) -> Any:
        bank = getattr(plan, role)
        up = plan.up if fused else bank
        bias, has_bias = plan._opt_bias_f32(switch, role + "_bias")
        up_bias = plan._opt_bias_f32(switch, "up_bias")[0] if fused else bias
        n_rt, blocks = bank["pad_n"] // 32, bank["pad_k"] // 128
        # Preserve each bucket's split boundaries across singleton and multi-slot groups.
        splits = [
            _choose_moe_dec_sk_tg(mx, n_rt, slots, blocks, r, fused_gu=fused, exact_fp32=exact_fp32)
            for _, r in bank["pairs"]
        ]
        threads = max(splits) * 32
        dims = (plan.num_e, bank["pad_k"], bank["pad_n"], top_k, bank["orig_k"], bank["orig_n"])
        params = plan._pcache.get_or_make(mx, ("mr_group", *dims), list(dims))
        return kernel(
            inputs=[
                src, groups, eids_clamped, bank["s_u"], bank["w_flat"], up["w_flat"], bank["word_off"],
                up["word_off"], bank["rate_cb"], bank["s_row"], up["s_row"], bias, up_bias, plan._lut_all, params,
            ],
            template=[
                ("OutT", x.dtype), *_slot_tpl(bank["pairs"], splits),
                ("GU", int(fused)), ("ACC_HALF", int(not exact_fp32)), ("SU_PER_E", bank["su_per_e"]),
                ("X_PER_SLOT", int(role == "down")), ("HAS_BIAS", has_bias),
                ("ACT_MODE", int(plan.act_mode) if fused else 0),
                ("ACT_LIM_U32", plan.lim_u32 if fused else 0), ("ACT_BETA_U32", plan.beta_u32 if fused else 0),
            ],
            grid=(n_rt * threads, slots, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(slots, bank["orig_n"])],
            output_dtypes=[x.dtype],
        )[0]

    if plan.can_fuse_gu:
        hidden = project(x, "gate", fused=True)
    else:
        hidden = plan._apply_unfused_act(
            project(x, "gate"), project(x, "up"), slots, plan.gate["orig_n"], x.dtype,
        )
    return project(hidden, "down")
