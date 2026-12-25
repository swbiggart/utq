# SPDX-License-Identifier: Apache-2.0
"""Per-expert mixed-bpw (`utq.v1` + `per_expert_bpw`) MoE SwitchGLU for Apple Silicon MLX.

Buckets experts at load time by their exact `(gate, up, down)` `(codebook_id, bpw_x2)`
triplet signature. Compatible pairs share a Metal launch for each projection stage.
Other cases delegate each bucket to `UTQMLXSwitchGLU`.
"""
from __future__ import annotations

from typing import Any

from .._core.env import env_bool
from ._state import DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT, _STANDALONE_FAST_PATHS, _pkg
from .layout import _get_default_mlx_layout, _valid_mlx_bpw_codebook
from .moe import _UTQSwitchProjHandle, _apply_moe_scores, _get_utq_mlx_switch_glu_cls
from .moe_ops import _validate_switch_glu_act

_UTQ_MLX_PER_EXPERT_CLS: type | None = None


class _UTQPerExpertProjHandle(_UTQSwitchProjHandle):
    """Projection proxy exposing `.bias` on `UTQMLXPerExpertSwitchGLU` and syncing bucket slices."""

    __slots__ = ()

    @property
    def bias(self) -> Any:
        key = f"{self.role}_bias"
        if key not in self.owner:
            raise AttributeError(f"UTQMLXPerExpertSwitchGLU.{self.role}_proj has no bias")
        return self.owner[key]

    @bias.setter
    def bias(self, value: Any) -> None:
        mx, _nn = _pkg()._require_mlx()
        key = f"{self.role}_bias"
        if value is None:
            self.owner.pop(key, None)
            for sub in self.owner.buckets:
                sub.pop(key, None)
        else:
            self.owner[key] = value
            if not (self.role == "down" and self.owner._all_reduce_group is not None):
                for sub, exps in zip(self.owner.buckets, self.owner._bucket_experts):
                    sub[key] = mx.take(value, mx.array(exps, dtype=mx.int32), axis=0)


def _to_int_list(arr: Any) -> list[int]:
    if hasattr(arr, "tolist"):
        vals = arr.tolist()
    else:
        vals = list(arr)
    return [int(v) for v in vals]


def _normalize_proj_spec(
    mx: Any,
    label: str,
    spec: dict[str, Any],
    bias: Any | None,
) -> dict[str, Any]:
    """Normalize a uniform or ragged (`trellis_flat`) MoE projection into per-expert metadata."""
    s_row = spec["s_row"]
    s_u = spec["s_u"]
    orig_shape = spec.get("orig_shape")
    if int(s_row.ndim) != 2:
        raise ValueError(f"{label}: scales must be 2D [E, pad_N], got {tuple(s_row.shape)}")
    num_e, pad_n = int(s_row.shape[0]), int(s_row.shape[1])
    if num_e <= 0 or pad_n <= 0 or (pad_n % 32) != 0:
        raise ValueError(f"{label}: invalid scales shape {(num_e, pad_n)}")
    if int(s_u.ndim) == 1:
        pad_k = int(s_u.shape[0]) * 32
        su_per_e = False
    elif int(s_u.ndim) == 2 and int(s_u.shape[0]) == num_e:
        pad_k = int(s_u.shape[1]) * 32
        su_per_e = True
    else:
        raise ValueError(f"{label}: invalid signs shape {tuple(s_u.shape)} for E={num_e}")
    if pad_k <= 0 or (pad_k % 128) != 0:
        raise ValueError(f"{label}: padded K={pad_k} must be a positive multiple of 128")

    n_rt = pad_n // 32
    n_cb = pad_k // 8
    tiles_per_e = n_rt * n_cb

    if orig_shape is not None:
        if len(orig_shape) == 3:
            if int(orig_shape[0]) != num_e:
                raise ValueError(f"{label}: orig_shape[0]={orig_shape[0]} != E={num_e}")
            orig_n, orig_k = int(orig_shape[1]), int(orig_shape[2])
        elif len(orig_shape) == 2:
            orig_n, orig_k = int(orig_shape[0]), int(orig_shape[1])
        else:
            raise ValueError(f"{label}: invalid orig_shape={orig_shape!r}")
    else:
        orig_n, orig_k = pad_n, pad_k
    if not (1 <= orig_n <= pad_n) or not (1 <= orig_k <= pad_k):
        raise ValueError(f"{label}: orig_shape={(orig_n, orig_k)} out of padded {(pad_n, pad_k)}")

    if bias is not None and (int(bias.ndim) != 2 or tuple(int(d) for d in bias.shape) != (num_e, orig_n)):
        raise ValueError(f"{label}: bias shape {tuple(bias.shape)} != ({num_e}, {orig_n})")

    is_ragged = bool(spec.get("per_expert")) or ("trellis_flat" in spec)
    if is_ragged:
        tf = spec["trellis_flat"]
        if int(tf.ndim) != 1:
            raise ValueError(f"{label}: trellis_flat must be 1D U32, got {tuple(tf.shape)}")
        rates = _to_int_list(spec["expert_bpw_x2"])
        cbs = _to_int_list(spec["expert_codebook_id"])
        if len(rates) != num_e or len(cbs) != num_e:
            raise ValueError(f"{label}: expert_bpw_x2/expert_codebook_id length mismatch vs E={num_e}")
        word_offs: list[int] = []
        off = 0
        for e in range(num_e):
            r, cb = rates[e], cbs[e]
            if not _valid_mlx_bpw_codebook(r, cb):
                raise ValueError(f"{label}: expert {e} has invalid (bpw_x2={r}, cb_id={cb})")
            word_offs.append(off)
            off += tiles_per_e * 4 * r
        if off != int(tf.shape[0]):
            raise ValueError(
                f"{label}: trellis_flat length {int(tf.shape[0])} != expected {off} from expert_bpw_x2"
            )
        return {
            "is_ragged": True,
            "trellis_flat": tf if tf.dtype == mx.uint32 else tf.astype(mx.uint32),
            "word_offs": word_offs,
            "s_row": s_row,
            "s_u": s_u,
            "su_per_e": su_per_e,
            "rates": rates,
            "cbs": cbs,
            "E": num_e,
            "n_rt": n_rt,
            "n_cb": n_cb,
            "pad_n": pad_n,
            "pad_k": pad_k,
            "orig_n": orig_n,
            "orig_k": orig_k,
            "bias": bias,
        }

    tw = spec["trellis"]
    if int(tw.ndim) != 4:
        raise ValueError(f"{label}: expected 4D trellis, got {tuple(tw.shape)}")
    e_tw, rt_tw, cb_tw, nw_tw = (int(d) for d in tw.shape)
    if (e_tw, rt_tw, cb_tw) != (num_e, n_rt, n_cb) or (nw_tw % 4) != 0:
        raise ValueError(f"{label}: trellis shape {tuple(tw.shape)} inconsistent with scales/signs")
    r_uni = nw_tw // 4
    cb_uni = int(spec["cb_id"])
    if not _valid_mlx_bpw_codebook(r_uni, cb_uni):
        raise ValueError(f"{label}: invalid uniform (bpw_x2={r_uni}, cb_id={cb_uni})")
    return {
        "is_ragged": False,
        "trellis": tw if tw.dtype == mx.uint32 else tw.astype(mx.uint32),
        "s_row": s_row,
        "s_u": s_u,
        "su_per_e": su_per_e,
        "rates": [r_uni] * num_e,
        "cbs": [cb_uni] * num_e,
        "E": num_e,
        "n_rt": n_rt,
        "n_cb": n_cb,
        "pad_n": pad_n,
        "pad_k": pad_k,
        "orig_n": orig_n,
        "orig_k": orig_k,
        "bias": bias,
    }


def _slice_bucket_proj(
    mx: Any,
    norm: dict[str, Any],
    experts: list[int],
    rate_x2: int,
) -> tuple[Any, Any, Any, Any | None]:
    idx_arr = mx.array(experts, dtype=mx.int32)
    n_rt, n_cb, nw = norm["n_rt"], norm["n_cb"], 4 * rate_x2
    if norm["is_ragged"]:
        tf = norm["trellis_flat"]
        word_offs = norm["word_offs"]
        exp_words = n_rt * n_cb * nw
        slices = [tf[word_offs[e] : word_offs[e] + exp_words].reshape(1, n_rt, n_cb, nw) for e in experts]
        tw_b = slices[0] if len(slices) == 1 else mx.concatenate(slices, axis=0)
    else:
        tw_b = mx.take(norm["trellis"], idx_arr, axis=0)
    sr_b = mx.take(norm["s_row"], idx_arr, axis=0)
    su_b = mx.take(norm["s_u"], idx_arr, axis=0) if norm["su_per_e"] else norm["s_u"]
    b_b = mx.take(norm["bias"], idx_arr, axis=0) if norm["bias"] is not None else None
    return tw_b, sr_b, su_b, b_b


def _get_utq_mlx_per_expert_switch_glu_cls() -> type:
    """Lazily construct and cache `UTQMLXPerExpertSwitchGLU(mlx.nn.Module)`."""
    global _UTQ_MLX_PER_EXPERT_CLS
    if _UTQ_MLX_PER_EXPERT_CLS is not None:
        return _UTQ_MLX_PER_EXPERT_CLS

    mx, nn = _pkg()._require_mlx()
    utq_switch_glu_cls = _get_utq_mlx_switch_glu_cls()

    class UTQMLXPerExpertSwitchGLU(nn.Module):
        """Drop-in MLX SwitchGLU supporting per-expert mixed `(cb_id, bpw_x2)` buckets."""

        def __init__(
            self,
            gate_spec: dict[str, Any],
            up_spec: dict[str, Any],
            down_spec: dict[str, Any],
            *,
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
            _validate_switch_glu_act(act_mode, swiglu_limit, linear_beta, activation)
            gn = _normalize_proj_spec(mx, "gate_proj", gate_spec, gate_bias)
            un = _normalize_proj_spec(mx, "up_proj", up_spec, up_bias)
            dn = _normalize_proj_spec(mx, "down_proj", down_spec, down_bias)
            if not (gn["E"] == un["E"] == dn["E"]):
                raise ValueError(f"MoE expert count mismatch: gate={gn['E']}, up={un['E']}, down={dn['E']}")
            if gn["orig_k"] != un["orig_k"]:
                raise ValueError(f"MoE input dim mismatch: gate={gn['orig_k']}, up={un['orig_k']}")
            if not (gn["orig_n"] == un["orig_n"] == dn["orig_k"]):
                raise ValueError(
                    f"MoE intermediate dim mismatch: gate={gn['orig_n']}, up={un['orig_n']}, down_in={dn['orig_k']}"
                )

            num_e = gn["E"]
            self.num_experts = num_e
            self.input_dims = gn["orig_k"]
            self.hidden_dims = gn["orig_n"]
            self.output_dims = dn["orig_n"]
            self.in_features = gn["orig_k"]
            self.intermediate_dims = gn["orig_n"]
            self.out_features = dn["orig_n"]
            self.strict_bounds = bool(strict_bounds)
            self._all_reduce_group: Any | None = None
            if gate_bias is not None:
                self["gate_bias"] = gate_bias
            if up_bias is not None:
                self["up_bias"] = up_bias
            if down_bias is not None:
                self["down_bias"] = down_bias

            eff_layout = _get_default_mlx_layout() if layout is None else layout
            shared_gu_su = up_spec["s_u"] is gate_spec["s_u"]
            from .dual_rate import _SUPPORTED_GEOMS
            from .multi_rate import build_per_expert_storage, multi_rate_enabled

            geom_ok = (num_e, gn["orig_k"], gn["orig_n"]) in _SUPPORTED_GEOMS
            want_dual_storage = _STANDALONE_FAST_PATHS.get() and env_bool("UTQ_MLX_DUAL_RATE", True) and geom_ok
            has_any_bias = (gate_bias is not None) or (up_bias is not None) or (down_bias is not None)
            dual_banks, multi_banks, bucket_items = build_per_expert_storage(
                mx, gn, un, dn,
                slice_fn=_slice_bucket_proj,
                shared_gu_su=shared_gu_su,
                eff_layout=eff_layout,
                strict_bounds=self.strict_bounds,
                has_bias=has_any_bias,
                act_mode=act_mode,
                activation=activation,
                allow_dual_bank=want_dual_storage,
            )
            object.__setattr__(self, "_dual_banks", dual_banks)
            object.__setattr__(self, "_multi_banks", multi_banks)

            buckets, bucket_luts, bucket_sizes, bucket_sigs, bucket_experts = [], [], [], [], []
            for sig, experts, (gtw, gsr, gsu, utw, usr, usu, dtw, dsr, dsu), (gb, ub, db) in bucket_items:
                (gc, _gr), (uc, _ur), (dc, _dr) = sig
                eb = len(experts)
                sub = utq_switch_glu_cls(
                    gtw, gsr, gsu, gc, utw, usr, usu, uc, dtw, dsr, dsu, dc,
                    gate_orig_shape=(eb, gn["orig_n"], gn["orig_k"]),
                    up_orig_shape=(eb, un["orig_n"], un["orig_k"]),
                    down_orig_shape=(eb, dn["orig_n"], dn["orig_k"]),
                    gate_bias=gb, up_bias=ub, down_bias=db,
                    act_mode=act_mode, swiglu_limit=swiglu_limit, linear_beta=linear_beta,
                    activation=activation, prefill_threshold=prefill_threshold,
                    min_slots_per_expert=min_slots_per_expert, exact_fp32=exact_fp32,
                    strict_bounds=False, layout=eff_layout,
                )
                lut = [eb] * (num_e + 1)
                for local_i, global_e in enumerate(experts):
                    lut[global_e] = local_i
                buckets.append(sub)
                bucket_luts.append(mx.array(lut, dtype=mx.uint32))
                bucket_sizes.append(eb)
                bucket_sigs.append(sig)
                bucket_experts.append(experts)

            self.buckets = buckets
            self._bucket_luts = bucket_luts
            self._bucket_sizes = bucket_sizes
            self._bucket_sigs = bucket_sigs
            self._bucket_experts = bucket_experts

            self._dual_rate = None
            geom_ok = (num_e, self.input_dims, self.hidden_dims) in _SUPPORTED_GEOMS
            self._try_dual_rate = (
                _STANDALONE_FAST_PATHS.get() and env_bool("UTQ_MLX_DUAL_RATE", True)
                and geom_ok and (getattr(self, "_dual_banks", None) is not None or len(buckets) == 2)
                and not self.strict_bounds and eff_layout == "lane_major"
            )
            self._multi_rate = None
            has_mr_src = (
                getattr(self, "_multi_banks", None) is not None
                or getattr(self, "_dual_banks", None) is not None
            )
            self._try_multi_rate = (
                _STANDALONE_FAST_PATHS.get() and multi_rate_enabled()
                and has_mr_src and len(buckets) >= 2
                and not self.strict_bounds and eff_layout == "lane_major"
            )

        @property
        def gate_proj(self) -> _UTQPerExpertProjHandle:
            return _UTQPerExpertProjHandle(self, "gate")

        @property
        def up_proj(self) -> _UTQPerExpertProjHandle:
            return _UTQPerExpertProjHandle(self, "up")

        @property
        def down_proj(self) -> _UTQPerExpertProjHandle:
            return _UTQPerExpertProjHandle(self, "down")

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
            from .tp import _resolve_dist_group

            grp = _resolve_dist_group(group, mx)
            if int(grp.size()) <= 1:
                return
            self._dual_rate = None
            self._try_dual_rate = False
            object.__setattr__(self, "_dual_banks", None)
            self._multi_rate = None
            self._try_multi_rate = False
            object.__setattr__(self, "_multi_banks", None)
            do_all_reduce = bool(all_reduce) and (role == "down") and (sharding == "sharded-to-all")
            for sub in self.buckets:
                sub.shard_projection(
                    role,
                    sharding,
                    segments=segments,
                    group=grp,
                    all_reduce=False,
                    _from_shard_inplace=_from_shard_inplace or do_all_reduce,
                )
                if do_all_reduce and "down_bias" in sub:
                    sub.pop("down_bias", None)
            if role == "down":
                self._all_reduce_group = grp if do_all_reduce else None
            self.hidden_dims = self.buckets[0].hidden_dims
            self.intermediate_dims = self.buckets[0].intermediate_dims
            self.output_dims = self.buckets[0].output_dims
            self.out_features = self.buckets[0].out_features

        def shard(self, group: Any = None, *, all_reduce: bool = False) -> Any:
            self.shard_projection("gate", "all-to-sharded", group=group)
            self.shard_projection("up", "all-to-sharded", group=group)
            self.shard_projection("down", "sharded-to-all", group=group, all_reduce=all_reduce)
            return self

        def _extra_repr(self) -> str:
            return (
                f"E={self.num_experts}, in={self.input_dims}, hidden={self.hidden_dims}, "
                f"out={self.output_dims}, buckets={len(self.buckets)}"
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
            eff_exact = bool(exact_rows or getattr(self, "_exact_rows", False))
            if self._try_dual_rate and x.dtype == mx.bfloat16 and indices.dtype in (mx.uint32, mx.int32):
                if self._dual_rate is None:
                    from .dual_rate import DualRate

                    try:
                        plan = DualRate(self)
                        plan.verify_once(self)
                        self._dual_rate = plan
                    except (ValueError, RuntimeError):
                        self._try_dual_rate = False
                plan = self._dual_rate
                if plan is not None:
                    if plan.matches(self):
                        out = plan.run(self, x, indices, exact_rows=eff_exact)
                        return _apply_moe_scores(mx, out, indices, scores, weighted_sum)
                    # A changed projection, bias or sharding layout must never use cached pointers.
                    self._dual_rate = None
                    self._try_dual_rate = False
            if self._try_multi_rate:
                from .multi_rate import dispatch_multi_rate

                mr_out = dispatch_multi_rate(self, x, indices, exact_rows=eff_exact)
                if mr_out is not None:
                    return _apply_moe_scores(mx, mr_out, indices, scores, weighted_sum)
            out = self._call_buckets(x, indices, exact_rows=eff_exact)
            return _apply_moe_scores(mx, out, indices, scores, weighted_sum)

        def _call_buckets(self, x: Any, indices: Any, *, exact_rows: bool = False) -> Any:
            if indices.dtype in (mx.float16, mx.bfloat16, mx.float32):
                raise TypeError(f"UTQMLXPerExpertSwitchGLU expects integer indices, got {indices.dtype}")
            if self.strict_bounds:
                if indices.dtype in (mx.uint8, mx.uint16, mx.uint32, mx.uint64):
                    oob = mx.any(indices >= self.num_experts)
                else:
                    oob = mx.any((indices < 0) | (indices >= self.num_experts))
                if bool(oob.item()):
                    raise IndexError(f"UTQMLXPerExpertSwitchGLU index out of range [0, {self.num_experts})")

            out_dtype = x.dtype if x.dtype in (mx.float32, mx.float16, mx.bfloat16) else mx.float32
            if indices.dtype in (mx.uint8, mx.uint16, mx.uint32, mx.uint64):
                valid = indices < self.num_experts
            else:
                valid = (indices >= 0) & (indices < self.num_experts)
            safe_idx = mx.where(valid, indices.astype(mx.uint32), mx.array(self.num_experts, dtype=mx.uint32))

            y = mx.zeros((*indices.shape, self.output_dims), dtype=out_dtype)
            for sub, lut, eb in zip(self.buckets, self._bucket_luts, self._bucket_sizes):
                local_idx = mx.take(lut, safe_idx, axis=0)
                y_b = sub(x, local_idx, exact_rows=exact_rows)
                in_b = (local_idx < eb)[..., None]
                y = mx.where(in_b, y_b, y)

            if self._all_reduce_group is not None:
                y = mx.distributed.all_sum(y, group=self._all_reduce_group)
                if "down_bias" in self:
                    db = self["down_bias"]
                    db_cast = db if db.dtype == y.dtype else db.astype(y.dtype)
                    c_idx = mx.clip(indices.astype(mx.int32), 0, self.num_experts - 1)
                    y = mx.where(valid[..., None], y + mx.take(db_cast, c_idx, axis=0), y)
            return y

    UTQMLXPerExpertSwitchGLU.__module__ = "utq.mlx"
    UTQMLXPerExpertSwitchGLU.__qualname__ = "UTQMLXPerExpertSwitchGLU"
    _UTQ_MLX_PER_EXPERT_CLS = UTQMLXPerExpertSwitchGLU
    return UTQMLXPerExpertSwitchGLU


def _bind_per_expert_moe_triplet(
    mx: Any,
    model: Any,
    parent_pfx: str,
    mod_path: str,
    grp_state: dict[str, dict[str, Any]],
    sanitized_passthrough: dict[str, Any],
    loaded_param_keys: set[str],
) -> None:
    """Bind a v2 per-expert (`trellis_flat`) MoE triplet into an MLX model skeleton."""
    from mlx.utils import tree_flatten

    from .skeleton import _get_mlx_submodule, _infer_switch_glu_activation, _set_mlx_submodule

    target_mod = _get_mlx_submodule(model, mod_path)
    g_st, u_st, d_st = grp_state["gate"], grp_state["up"], grp_state["down"]
    exp_gate = tuple(int(d) for d in target_mod.gate_proj.weight.shape)
    exp_up = tuple(int(d) for d in target_mod.up_proj.weight.shape)
    exp_down = tuple(int(d) for d in target_mod.down_proj.weight.shape)

    g_bias = sanitized_passthrough.pop(f"{mod_path}.gate_proj.bias", None)
    u_bias = sanitized_passthrough.pop(f"{mod_path}.up_proj.bias", None)
    d_bias = sanitized_passthrough.pop(f"{mod_path}.down_proj.bias", None)
    for b_name, sub_proj, b_val in (
        ("gate_proj.bias", target_mod.gate_proj, g_bias),
        ("up_proj.bias", target_mod.up_proj, u_bias),
        ("down_proj.bias", target_mod.down_proj, d_bias),
    ):
        if ("bias" in sub_proj) and b_val is None:
            raise ValueError(
                f"UTQ MoE {parent_pfx!r} ({mod_path}): model skeleton requires {b_name}, "
                "but checkpoint passthrough shards do not contain it"
            )

    act_mode, sw_lim, lin_beta, custom_act = _infer_switch_glu_activation(target_mod)
    pe_cls = _get_utq_mlx_per_expert_switch_glu_cls()
    moe_mod = pe_cls(
        g_st, u_st, d_st, gate_bias=g_bias, up_bias=u_bias, down_bias=d_bias,
        act_mode=act_mode, swiglu_limit=sw_lim, linear_beta=lin_beta, activation=custom_act,
    )
    got_gate = (moe_mod.num_experts, moe_mod.hidden_dims, moe_mod.input_dims)
    got_up = (moe_mod.num_experts, moe_mod.hidden_dims, moe_mod.input_dims)
    got_down = (moe_mod.num_experts, moe_mod.output_dims, moe_mod.hidden_dims)
    if got_gate != exp_gate or got_up != exp_up or got_down != exp_down:
        raise ValueError(
            f"UTQ per-expert MoE {parent_pfx!r} ({mod_path}) shapes "
            f"(gate={got_gate}, up={got_up}, down={got_down}) != "
            f"model skeleton (gate={exp_gate}, up={exp_up}, down={exp_down})"
        )
    _set_mlx_submodule(model, mod_path, moe_mod)
    for k, v in tree_flatten(moe_mod.parameters()):
        loaded_param_keys.add(f"{mod_path}.{k}")
        mx.eval(v)
    mx.eval(*moe_mod._bucket_luts)


def _bind_completed_moe_triplet(
    mx: Any,
    model: Any,
    parent_pfx: str,
    mod_path: str,
    grp_state: dict[str, dict[str, Any]],
    utq_switch_glu_cls: type,
    sanitized_passthrough: dict[str, Any],
    loaded_param_keys: set[str],
) -> None:
    """Bind a uniform (`trellis`) MoE triplet into an MLX model skeleton."""
    from .skeleton import _get_mlx_submodule, _infer_switch_glu_activation, _set_mlx_submodule

    target_mod = _get_mlx_submodule(model, mod_path)
    g_st, u_st, d_st = grp_state["gate"], grp_state["up"], grp_state["down"]
    exp_gate = tuple(int(d) for d in target_mod.gate_proj.weight.shape)
    exp_up = tuple(int(d) for d in target_mod.up_proj.weight.shape)
    exp_down = tuple(int(d) for d in target_mod.down_proj.weight.shape)
    g_bias = sanitized_passthrough.pop(f"{mod_path}.gate_proj.bias", None)
    u_bias = sanitized_passthrough.pop(f"{mod_path}.up_proj.bias", None)
    d_bias = sanitized_passthrough.pop(f"{mod_path}.down_proj.bias", None)
    for b_name, sub_proj, b_val in (
        ("gate_proj.bias", target_mod.gate_proj, g_bias),
        ("up_proj.bias", target_mod.up_proj, u_bias),
        ("down_proj.bias", target_mod.down_proj, d_bias),
    ):
        if ("bias" in sub_proj) and b_val is None:
            raise ValueError(
                f"UTQ MoE {parent_pfx!r} ({mod_path}): model skeleton requires {b_name}, "
                "but checkpoint passthrough shards do not contain it"
            )
    act_mode, sw_lim, lin_beta, custom_act = _infer_switch_glu_activation(target_mod)
    moe_mod = utq_switch_glu_cls(
        g_st["trellis"], g_st["s_row"], g_st["s_u"], g_st["cb_id"],
        u_st["trellis"], u_st["s_row"], u_st["s_u"], u_st["cb_id"],
        d_st["trellis"], d_st["s_row"], d_st["s_u"], d_st["cb_id"],
        gate_orig_shape=g_st["orig_shape"], up_orig_shape=u_st["orig_shape"], down_orig_shape=d_st["orig_shape"],
        gate_bias=g_bias, up_bias=u_bias, down_bias=d_bias,
        act_mode=act_mode, swiglu_limit=sw_lim, linear_beta=lin_beta, activation=custom_act,
    )
    got_gate = (moe_mod.num_experts, moe_mod.hidden_dims, moe_mod.input_dims)
    got_up = (moe_mod.num_experts, moe_mod.hidden_dims, moe_mod.input_dims)
    got_down = (moe_mod.num_experts, moe_mod.output_dims, moe_mod.hidden_dims)
    if got_gate != exp_gate or got_up != exp_up or got_down != exp_down:
        raise ValueError(
            f"UTQ MoE {parent_pfx!r} ({mod_path}) shapes "
            f"(gate={got_gate}, up={got_up}, down={got_down}) != "
            f"model skeleton (gate={exp_gate}, up={exp_up}, down={exp_down})"
        )
    _set_mlx_submodule(model, mod_path, moe_mod)
    for k_suf in (
        "gate_trellis", "gate_s_row", "gate_s_u",
        "up_trellis", "up_s_row", "up_s_u",
        "down_trellis", "down_s_row", "down_s_u",
    ):
        loaded_param_keys.add(f"{mod_path}.{k_suf}")
    for b_suf, b_val in (("gate_bias", g_bias), ("up_bias", u_bias), ("down_bias", d_bias)):
        if b_val is not None:
            loaded_param_keys.add(f"{mod_path}.{b_suf}")
            mx.eval(b_val)
    mx.eval(
        moe_mod.gate_trellis, moe_mod.gate_s_row, moe_mod.gate_s_u,
        moe_mod.up_trellis, moe_mod.up_s_row, moe_mod.up_s_u,
        moe_mod.down_trellis, moe_mod.down_s_row, moe_mod.down_s_u,
    )
