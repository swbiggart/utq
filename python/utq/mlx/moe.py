# SPDX-License-Identifier: Apache-2.0
"""Drop-in `UTQMLXSwitchGLU(mlx.nn.Module)` MoE module and sharding handle."""
from __future__ import annotations

from typing import Any

from . import _state as _state_mod
from ._state import (
    DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT,
    _MoePlanBox,
    _ParamsCache,
    _exact_fp32_enabled,
    _float_to_u32,
    _moe_opt_bias,
    _moe_origs,
    _moe_tensors,
    _pkg,
)
from .kernels import _choose_moe_dec_sk_tg, _get_dummy_f32, _get_kernels, _get_lut_f16
from .layout import _get_lm_kernels, _prepare_module_trellis
from .moe_ops import _validate_moe_proj, _validate_switch_glu_act

_UTQ_MLX_SWITCH_GLU_CLS: type | None = None


class _UTQSwitchProjHandle:
    """Non-parameter projection proxy exposing `gate_proj`/`up_proj`/`down_proj` to `mlx-lm` `model.shard()`."""

    __slots__ = ("owner", "role")

    def __init__(self, owner: Any, role: str) -> None:
        self.owner = owner
        self.role = role

    @property
    def bias(self) -> Any:
        key = f"{self.role}_bias"
        if key not in self.owner:
            raise AttributeError(f"UTQMLXSwitchGLU.{self.role}_proj has no bias")
        return self.owner[key]

    @bias.setter
    def bias(self, value: Any) -> None:
        key = f"{self.role}_bias"
        if value is None:
            self.owner.pop(key, None)
        else:
            self.owner[key] = value


def _apply_moe_scores(
    mx: Any,
    y: Any,
    indices: Any,
    scores: Any | None,
    weighted_sum: bool,
) -> Any:
    """Optionally scale per-expert outputs by routing `scores` and/or reduce over `top_k` in FP32."""
    if scores is None and not weighted_sum:
        return y
    out_dtype = y.dtype
    yf = y.astype(mx.float32)
    if scores is not None:
        if tuple(int(d) for d in scores.shape) != tuple(int(d) for d in indices.shape):
            raise ValueError(f"MoE scores shape {tuple(scores.shape)} != indices shape {tuple(indices.shape)}")
        yf = yf * scores.astype(mx.float32)[..., None]
    if weighted_sum:
        yf = yf.sum(axis=-2)
    return yf.astype(out_dtype)


def _get_utq_mlx_switch_glu_cls() -> type:
    """Lazily construct and cache `UTQMLXSwitchGLU(mlx.nn.Module)`."""
    global _UTQ_MLX_SWITCH_GLU_CLS
    if _UTQ_MLX_SWITCH_GLU_CLS is not None:
        return _UTQ_MLX_SWITCH_GLU_CLS

    mx, nn = _pkg()._require_mlx()

    class UTQMLXSwitchGLU(nn.Module):
        """Drop-in `mlx_lm.models.switch_layers.SwitchGLU` executing `utq.v1` MoE layers natively on Metal."""

        def __init__(
            self,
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
            strict_bounds: bool = False,
            layout: str | None = None,
        ) -> None:
            super().__init__()
            mode, eff_limit, eff_lbeta = _validate_switch_glu_act(
                act_mode, swiglu_limit, linear_beta, activation
            )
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

            # Preserve signs_alias object identity when up_s_u is gate_s_u
            shared_gu_su = up_s_u is gate_s_u
            g_su = gate_s_u if gate_s_u.dtype == mx.uint32 else gate_s_u.astype(mx.uint32)
            u_su = g_su if shared_gu_su else (up_s_u if up_s_u.dtype == mx.uint32 else up_s_u.astype(mx.uint32))
            d_su = down_s_u if down_s_u.dtype == mx.uint32 else down_s_u.astype(mx.uint32)

            self.gate_trellis, eff_layout = _prepare_module_trellis(mx, gate_trellis, gr, layout)
            self.gate_s_row = gate_s_row if gate_s_row.dtype == mx.float32 else gate_s_row.astype(mx.float32)
            self.gate_s_u = g_su

            self.up_trellis, _ = _prepare_module_trellis(mx, up_trellis, ur, eff_layout)
            self.up_s_row = up_s_row if up_s_row.dtype == mx.float32 else up_s_row.astype(mx.float32)
            self.up_s_u = u_su

            self.down_trellis, _ = _prepare_module_trellis(mx, down_trellis, dr, eff_layout)
            self.down_s_row = down_s_row if down_s_row.dtype == mx.float32 else down_s_row.astype(mx.float32)
            self.down_s_u = d_su
            self._layout = eff_layout

            if gate_bias is not None:
                self.gate_bias = gate_bias
            if up_bias is not None:
                self.up_bias = up_bias
            if down_bias is not None:
                self.down_bias = down_bias

            self.num_experts = ge
            self.input_dims = gorig_k
            self.hidden_dims = gorig_n
            self.output_dims = dorig_n
            self.in_features = gorig_k
            self.intermediate_dims = gorig_n
            self.out_features = dorig_n

            self.gate_padded_out = gpad_n
            self.gate_padded_in = gpad_k
            self.up_padded_out = upad_n
            self.up_padded_in = upad_k
            self.down_padded_out = dpad_n
            self.down_padded_in = dpad_k

            self.gate_rate_x2 = gr
            self.up_rate_x2 = ur
            self.down_rate_x2 = dr
            self.gate_codebook_id = gcid
            self.up_codebook_id = ucid
            self.down_codebook_id = dcid

            self.act_mode = None if activation is not None else mode
            self.swiglu_limit = eff_limit
            self.linear_beta = eff_lbeta
            # Keep custom activation private (`_custom_activation`) so duck-typed
            # SwitchGLU dispatchers checking `(up_proj, gate_proj, down_proj, activation)`
            # (e.g. `mlx_vlm`'s batch-invariant Qwen3.5/Qwen4 decode verifier) delegate
            # to fused `UTQMLXSwitchGLU.__call__(x, indices)` instead of calling the
            # non-callable `_UTQSwitchProjHandle` sharding proxies.
            self._custom_activation = activation
            self.prefill_threshold = prefill_threshold
            self.min_slots_per_expert = float(min_slots_per_expert)
            self.exact_fp32 = exact_fp32
            self.strict_bounds = bool(strict_bounds)
            self._gate_orig = (ge, gorig_n, gorig_k)
            self._up_orig = (ue, uorig_n, uorig_k)
            self._down_orig = (de, dorig_n, dorig_k)
            self._all_reduce_group: Any | None = None
            self._params_cache = _ParamsCache()
            self._dec_box = _MoePlanBox()
            self._validated_geom: tuple[Any, ...] | None = (
                ge, gorig_k, gorig_n, dorig_n,
                gn_rt, gr, gcid, gpad_n, gpad_k, gsu_pe,
                un_rt, ur, ucid, upad_n, upad_k, usu_pe,
                dn_rt, dr, dcid, dpad_n, dpad_k, dsu_pe,
                mode, _float_to_u32(eff_limit), _float_to_u32(eff_lbeta),
            )
            self._geom_sig: tuple[Any, ...] | None = self._current_geom_sig()

        def _current_geom_sig(self) -> tuple[Any, ...]:
            gw, gsr, gsu, uw, usr, usu, dw, dsr, dsu = _moe_tensors(self)
            g_orig, u_orig, d_orig = _moe_origs(self)
            return (
                self._layout,
                g_orig, u_orig, d_orig,
                self.gate_padded_out, self.gate_padded_in,
                self.up_padded_out, self.up_padded_in,
                self.down_padded_out, self.down_padded_in,
                self.gate_rate_x2, self.up_rate_x2, self.down_rate_x2,
                self.gate_codebook_id, self.up_codebook_id, self.down_codebook_id,
                self.act_mode, self.swiglu_limit, self.linear_beta, self._custom_activation,
                id(gw), gw.shape, id(gsr), gsr.shape, id(gsu), gsu.shape,
                id(uw), uw.shape, id(usr), usr.shape, id(usu), usu.shape,
                id(dw), dw.shape, id(dsr), dsr.shape, id(dsu), dsu.shape,
            )

        @property
        def gate_proj(self) -> _UTQSwitchProjHandle:
            """Non-parameter handle allowing `mlx-lm` `model.shard()` to call `shard_inplace(m.gate_proj, ...)`."""
            return _UTQSwitchProjHandle(self, "gate")

        @property
        def up_proj(self) -> _UTQSwitchProjHandle:
            """Non-parameter handle allowing `mlx-lm` `model.shard()` to call `shard_inplace(m.up_proj, ...)`."""
            return _UTQSwitchProjHandle(self, "up")

        @property
        def down_proj(self) -> _UTQSwitchProjHandle:
            """Non-parameter handle allowing `mlx-lm` `model.shard()` to call `shard_inplace(m.down_proj, ...)`."""
            return _UTQSwitchProjHandle(self, "down")

        def _refresh_geom(self) -> bool:
            self._dec_box.clear()
            self._validated_geom = None
            self._geom_sig = None
            mode, eff_limit, eff_lbeta = _validate_switch_glu_act(
                self.act_mode, self.swiglu_limit, self.linear_beta, self._custom_activation
            )
            ge, gn_rt, _, gr, gcid, gpad_n, gpad_k, gorig_n, gorig_k, gsu_pe = _validate_moe_proj(
                "gate_proj", self.gate_trellis, self.gate_s_row, self.gate_s_u,
                self.gate_codebook_id, self._gate_orig, self["gate_bias"] if "gate_bias" in self else None,
            )
            ue, un_rt, _, ur, ucid, upad_n, upad_k, uorig_n, uorig_k, usu_pe = _validate_moe_proj(
                "up_proj", self.up_trellis, self.up_s_row, self.up_s_u,
                self.up_codebook_id, self._up_orig, self["up_bias"] if "up_bias" in self else None,
            )
            de, dn_rt, _, dr, dcid, dpad_n, dpad_k, dorig_n, dorig_k, dsu_pe = _validate_moe_proj(
                "down_proj", self.down_trellis, self.down_s_row, self.down_s_u,
                self.down_codebook_id, self._down_orig, self["down_bias"] if "down_bias" in self else None,
            )
            for lbl, live_r, live_pn, live_pk, mod_r, mod_pn, mod_pk in (
                ("gate_proj", gr, gpad_n, gpad_k, self.gate_rate_x2, self.gate_padded_out, self.gate_padded_in),
                ("up_proj", ur, upad_n, upad_k, self.up_rate_x2, self.up_padded_out, self.up_padded_in),
                ("down_proj", dr, dpad_n, dpad_k, self.down_rate_x2, self.down_padded_out, self.down_padded_in),
            ):
                if (live_r, live_pn, live_pk) != (int(mod_r), int(mod_pn), int(mod_pk)):
                    raise ValueError(
                        f"{lbl}: live trellis geometry (bpw_x2={live_r}, padded=({live_pn}, {live_pk})) "
                        f"inconsistent with module geometry (bpw_x2={mod_r}, padded=({mod_pn}, {mod_pk}))"
                    )
            if not (ge == ue == de and gorig_k == uorig_k and gorig_n == uorig_n == dorig_k):
                return False
            self.num_experts = ge
            self.input_dims = gorig_k
            self.hidden_dims = gorig_n
            self.output_dims = dorig_n
            self.in_features = gorig_k
            self.intermediate_dims = gorig_n
            self.out_features = dorig_n
            self._validated_geom = (
                ge, gorig_k, gorig_n, dorig_n,
                gn_rt, gr, gcid, gpad_n, gpad_k, gsu_pe,
                un_rt, ur, ucid, upad_n, upad_k, usu_pe,
                dn_rt, dr, dcid, dpad_n, dpad_k, dsu_pe,
                mode, _float_to_u32(eff_limit), _float_to_u32(eff_lbeta),
            )
            self._geom_sig = self._current_geom_sig()
            return True

        def shard_projection(
            self,
            role: str,
            sharding: str,
            *,
            segments: Any = 1,
            group: Any = None,
            all_reduce: bool = False,
            _from_shard_inplace: bool = False,
        ) -> None:
            """Shard one MoE projection (`gate`, `up`, or `down`) in-place with zero requantization."""
            from .tp import _resolve_dist_group, _slice_utq_tensors

            if role not in ("gate", "up", "down"):
                raise ValueError(f"UTQMLXSwitchGLU.shard_projection: invalid role={role!r}")
            if sharding not in ("all-to-sharded", "sharded-to-all"):
                raise ValueError(
                    f"UTQMLXSwitchGLU.{role}_proj: unsupported sharding={sharding!r} "
                    "(expected 'all-to-sharded' or 'sharded-to-all')"
                )
            grp = _resolve_dist_group(group, mx)
            tp_world = int(grp.size())
            rank = int(grp.rank())
            if tp_world <= 1:
                return

            trellis = getattr(self, f"{role}_trellis")
            s_row = getattr(self, f"{role}_s_row")
            s_u = getattr(self, f"{role}_s_u")
            e_cnt, orig_n, orig_k = getattr(self, f"_{role}_orig")
            pad_n = getattr(self, f"{role}_padded_out")
            pad_k = getattr(self, f"{role}_padded_in")
            bias_key = f"{role}_bias"
            cur_bias = self[bias_key] if bias_key in self else None

            do_all_reduce = bool(all_reduce) and (role == "down") and (sharding == "sharded-to-all")
            bias_mode = "keep" if (do_all_reduce or _from_shard_inplace) else "rank0"

            (
                new_tw,
                new_sr,
                new_su,
                new_bias,
                new_orig_n,
                new_orig_k,
                new_pad_n,
                new_pad_k,
            ) = _slice_utq_tensors(
                mx,
                trellis,
                s_row,
                s_u,
                orig_n,
                orig_k,
                pad_n,
                pad_k,
                cur_bias,
                sharding,
                segments,
                tp_world,
                rank,
                is_moe=True,
                bias_on_sharded_to_all=bias_mode,
                label=f"UTQMLXSwitchGLU.{role}_proj",
            )

            setattr(self, f"{role}_trellis", new_tw)
            setattr(self, f"{role}_s_row", new_sr)
            setattr(self, f"{role}_s_u", new_su)
            setattr(self, f"{role}_padded_out", new_pad_n)
            setattr(self, f"{role}_padded_in", new_pad_k)
            setattr(self, f"_{role}_orig", (e_cnt, new_orig_n, new_orig_k))
            if new_bias is None:
                self.pop(bias_key, None)
            else:
                self[bias_key] = new_bias
            if role == "down":
                self._all_reduce_group = grp if do_all_reduce else None
            self._params_cache = _ParamsCache()
            self._refresh_geom()

        def shard(self, group: Any = None, *, all_reduce: bool = False) -> Any:
            """Shard `gate_proj`/`up_proj` column-parallel and `down_proj` row-parallel in-place."""
            from .tp import _resolve_dist_group, _resolve_shard_slices

            grp = _resolve_dist_group(group, mx)
            tp_world = int(grp.size())
            rank = int(grp.rank())
            if tp_world <= 1:
                return self

            _resolve_shard_slices(
                self._gate_orig[1],
                self.gate_padded_out,
                1,
                tp_world,
                rank,
                align=32,
                label="UTQMLXSwitchGLU.gate_proj (all-to-sharded)",
            )
            _resolve_shard_slices(
                self._up_orig[1],
                self.up_padded_out,
                1,
                tp_world,
                rank,
                align=32,
                label="UTQMLXSwitchGLU.up_proj (all-to-sharded)",
            )
            _resolve_shard_slices(
                self._down_orig[2],
                self.down_padded_in,
                1,
                tp_world,
                rank,
                align=128,
                label="UTQMLXSwitchGLU.down_proj (sharded-to-all)",
            )

            self.shard_projection("gate", "all-to-sharded", group=grp)
            self.shard_projection("up", "all-to-sharded", group=grp)
            self.shard_projection("down", "sharded-to-all", group=grp, all_reduce=all_reduce)
            return self

        def _extra_repr(self) -> str:
            has_bias = ("gate_bias" in self) or ("up_bias" in self) or ("down_bias" in self)
            act_s = (
                type(self._custom_activation).__name__
                if self._custom_activation is not None
                else f"mode={self.act_mode}"
            )
            return (
                f"E={self.num_experts}, in={self.input_dims}, hidden={self.hidden_dims}, "
                f"out={self.output_dims}, rates=({self.gate_rate_x2 / 2:.1f},{self.up_rate_x2 / 2:.1f},"
                f"{self.down_rate_x2 / 2:.1f})bpw, cbs=({self.gate_codebook_id},{self.up_codebook_id},"
                f"{self.down_codebook_id}), act={act_s}, bias={has_bias}"
            )

        def _launch_c1_plan(
            self, plan: tuple[Any, ...], x: Any, indices: Any, top_k: int, h_in: int,
            gw: Any, gsr: Any, gsu: Any, uw: Any, usr: Any, dw: Any, dsr: Any, dsu: Any,
        ) -> Any:
            (
                k_gu, k_dn, lut_g, lut_d, dum, p_gu, p_dn, tpl_gu, tpl_dn,
                g_gu, tg_gu, g_dn, tg_dn, osh_gu, osh_dn, odt, orig_h_out,
            ) = plan
            flat_i = indices.reshape(top_k)
            eids = flat_i if flat_i.dtype == mx.uint32 else flat_i.astype(mx.uint32)
            h_act = k_gu(
                inputs=[x.reshape(1, h_in), eids, gsu, gw, gsr, uw, usr, dum, dum, lut_g, p_gu],
                template=tpl_gu, grid=g_gu, threadgroup=tg_gu, output_shapes=osh_gu, output_dtypes=odt,
            )[0]
            y2d = k_dn(
                inputs=[h_act, eids, dsu, dw, dsr, dum, lut_d, p_dn],
                template=tpl_dn, grid=g_dn, threadgroup=tg_dn, output_shapes=osh_dn, output_dtypes=odt,
            )[0]
            return y2d.reshape(*indices.shape, orig_h_out)

        def _can_c1_fast(self, x: Any, indices: Any, vg: tuple[Any, ...] | None) -> bool:
            return (
                vg is not None
                and self._all_reduce_group is None
                and self._custom_activation is None
                and not self.strict_bounds
                and x.ndim >= 1
                and x.shape[-1] == vg[1]
                and x.size == vg[1]
                and indices.ndim >= 1
                and x.shape[:-1] == indices.shape[:-1]
                and x.dtype in (mx.bfloat16, mx.float16)
                and indices.dtype in (mx.uint32, mx.int32, mx.uint16, mx.int16, mx.uint8, mx.int8)
                and _moe_opt_bias(self, "gate_bias") is None
                and _moe_opt_bias(self, "up_bias") is None
                and _moe_opt_bias(self, "down_bias") is None
                and not _exact_fp32_enabled(self.exact_fp32)
            )

        def __call__(
            self,
            x: Any,
            indices: Any,
            scores: Any | None = None,
            *,
            weighted_sum: bool = False,
            exact_rows: bool = False,
        ) -> Any:
            pkg = _pkg()
            box = self._dec_box
            vg = self._validated_geom
            # Zero-allocation C=1 fused MoE decode fast-path (verifies all live refs/shapes/metadata in flat slots)
            if self._can_c1_fast(x, indices, vg):
                assert vg is not None
                top_k = indices.shape[-1]
                if top_k > 0:
                    gw, gsr, gsu, uw, usr, usu, dw, dsr, dsu = _moe_tensors(self)
                    if (
                        gsu is usu
                        and box.matches_moe(
                            self, x.dtype, top_k, pkg._IS_ULTRA_GPU, gw, gsr, gsu, uw, usr, usu, dw, dsr, dsu
                        )
                    ):
                        assert box.plan is not None
                        y = self._launch_c1_plan(
                            box.plan, x, indices, top_k, vg[1], gw, gsr, gsu, uw, usr, dw, dsr, dsu
                        )
                        return _apply_moe_scores(mx, y, indices, scores, weighted_sum)

            cur_sig = self._current_geom_sig()
            if cur_sig != self._geom_sig:
                self._refresh_geom()
            vg = self._validated_geom
            if (
                self._can_c1_fast(x, indices, vg)
                and vg is not None
                and vg[5] == vg[11]
                and vg[6] == vg[12]
                and vg[7] == vg[13]
                and vg[8] == vg[14]
            ):
                top_k = int(indices.shape[-1])
                if top_k > 0:
                    gw, gsr, gsu, uw, usr, usu, dw, dsr, dsu = _moe_tensors(self)
                    if gsu is usu:
                        xdt = x.dtype
                        lay = self._layout
                        (
                            num_e, orig_h_in, orig_i, orig_h_out,
                            gn_rt, gr, gcid, gpad_n, gpad_k, gsu_pe,
                            _, _, _, _, _, _,
                            dn_rt, dr, dcid, dpad_n, dpad_k, dsu_pe,
                            mode, lim_u32, lbeta_u32,
                        ) = vg
                        ks = _get_lm_kernels() if lay == "lane_major" else _get_kernels()
                        sk_gu = _choose_moe_dec_sk_tg(
                            mx, gn_rt, top_k, gpad_k // 128, gr, fused_gu=True, exact_fp32=False
                        )
                        sk_d = _choose_moe_dec_sk_tg(
                            mx, dn_rt, top_k, dpad_k // 128, dr, fused_gu=False, exact_fp32=False
                        )
                        gu_vals = [
                            gn_rt, orig_i, gpad_n, gpad_k, orig_h_in, top_k, top_k,
                            gsu_pe, num_e, mode, lim_u32, lbeta_u32,
                        ]
                        p_gu = self._params_cache.get_or_make(mx, ("mgu", *gu_vals), gu_vals)
                        p_dn = self._params_cache.get_or_make(
                            mx, ("mdp_d", dn_rt, orig_h_out, dpad_n, dpad_k, orig_i, top_k, top_k, dsu_pe, num_e),
                            [dn_rt, orig_h_out, dpad_n, dpad_k, orig_i, top_k, top_k, dsu_pe, num_e],
                        )
                        plan = (
                            ks["moe_dec_gu_act"], ks["moe_dec_proj"],
                            _get_lut_f16(gcid), _get_lut_f16(dcid), _get_dummy_f32(), p_gu, p_dn,
                            [("CB_ID", gcid), ("RATE_X2", gr), ("SK_TG", sk_gu), ("ACC_HALF", 1),
                             ("HAS_BIAS", 0), ("InT", xdt), ("OutT", xdt)],
                            [("CB_ID", dcid), ("RATE_X2", dr), ("SK_TG", sk_d), ("ACC_HALF", 1),
                             ("X_PER_SLOT", 1), ("HAS_BIAS", 0), ("InT", xdt), ("OutT", xdt)],
                            (gn_rt * sk_gu * 32, top_k, 1), (sk_gu * 32, 1, 1),
                            (dn_rt * sk_d * 32, top_k, 1), (sk_d * 32, 1, 1),
                            [(top_k, orig_i)], [(top_k, orig_h_out)], [xdt], orig_h_out,
                        )
                        box.store_moe(
                            plan, self, xdt, top_k, pkg._IS_ULTRA_GPU, gw, gsr, gsu, uw, usr, usu, dw, dsr, dsu
                        )
                        y = self._launch_c1_plan(
                            plan, x, indices, top_k, orig_h_in, gw, gsr, gsu, uw, usr, dw, dsr, dsu
                        )
                        return _apply_moe_scores(mx, y, indices, scores, weighted_sum)

            down_bias = None if self._all_reduce_group is not None else (
                self["down_bias"] if "down_bias" in self else None
            )
            y = pkg.utq_mlx_switch_glu(
                x, indices,
                self.gate_trellis, self.gate_s_row, self.gate_s_u, self.gate_codebook_id,
                self.up_trellis, self.up_s_row, self.up_s_u, self.up_codebook_id,
                self.down_trellis, self.down_s_row, self.down_s_u, self.down_codebook_id,
                gate_orig_shape=self._gate_orig, up_orig_shape=self._up_orig, down_orig_shape=self._down_orig,
                gate_bias=self["gate_bias"] if "gate_bias" in self else None,
                up_bias=self["up_bias"] if "up_bias" in self else None, down_bias=down_bias,
                act_mode=self.act_mode, swiglu_limit=self.swiglu_limit, linear_beta=self.linear_beta,
                activation=self._custom_activation, prefill_threshold=self.prefill_threshold,
                min_slots_per_expert=self.min_slots_per_expert, exact_fp32=self.exact_fp32,
                exact_rows=bool(exact_rows or getattr(self, "_exact_rows", False)),
                strict_bounds=self.strict_bounds, layout=self._layout,
                _params_cache=self._params_cache, _validated_geom=self._validated_geom,
            )
            if self._all_reduce_group is not None:
                y = mx.distributed.all_sum(y, group=self._all_reduce_group)
                if "down_bias" in self:
                    db = self["down_bias"]
                    db_cast = db if db.dtype == y.dtype else db.astype(y.dtype)
                    safe_idx = mx.clip(indices.astype(mx.int32), 0, self.num_experts - 1)
                    y = y + mx.take(db_cast, safe_idx, axis=0)
            return _apply_moe_scores(mx, y, indices, scores, weighted_sum)

    UTQMLXSwitchGLU.__module__ = "utq.mlx"
    UTQMLXSwitchGLU.__qualname__ = "UTQMLXSwitchGLU"
    _UTQ_MLX_SWITCH_GLU_CLS = UTQMLXSwitchGLU
    _state_mod._RAW_MOE_META = _state_mod._capture_raw_meta(UTQMLXSwitchGLU)
    return UTQMLXSwitchGLU
