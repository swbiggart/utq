# SPDX-License-Identifier: Apache-2.0
"""Fused N-rate (K=2..8 active (cb, rate) buckets) single-launch ragged MoE dispatch for MLX."""
from __future__ import annotations

import functools
from operator import is_, itemgetter
from typing import Any

from .._core.env import env_bool
from .._native_mlx import _parse_metal_sections, load_mlx_shader, locate_mlx_shader_dir
from ._state import (
    DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT,
    _ParamsCache,
    _exact_fp32_enabled,
    _float_to_u32,
    _moe_raw_attr_ok,
    _pkg,
)
from .kernels import _choose_moe_dec_sk_tg, _get_dummy_f32, _get_kernels, _get_lut_f16_packed
from .moe_ops import _use_grouped_prefill
from .multi_rate_decode import _slot_tpl, run_grouped_decode
from .multi_rate_storage import (
    MAX_MULTI_RATE_BUCKETS,
    banks_from_dual_banks,
    build_multi_rate_storage,
    build_per_expert_storage,
)
from .nax_moe import _multi_prefill_kernel, _nax_dual_tile_kernel, _nax_moe_enabled

__all__ = [
    "MAX_MULTI_RATE_BUCKETS",
    "MultiRate",
    "build_multi_rate_storage",
    "build_per_expert_storage",
    "dispatch_multi_rate",
    "multi_rate_enabled",
]


@functools.lru_cache(maxsize=1)
def _load_mr_file_sections() -> dict[str, str]:
    path = locate_mlx_shader_dir() / "multi_rate.metal"
    return _parse_metal_sections(path.read_text(encoding="utf-8"), "multi_rate.metal")


def _load_mr_shader(name: str) -> str:
    """Load a `multi_rate.metal` section via registry or direct sibling fallback."""
    try:
        return load_mlx_shader(name)
    except KeyError:
        return _load_mr_file_sections()[name]


@functools.lru_cache(maxsize=1)
def _get_mr_kernels() -> dict[str, Any]:
    """Lazily compile/cache fused N-rate ragged lane-major Metal kernels."""
    mx, _ = _pkg()._require_mlx()
    hdr = load_mlx_shader("_UTQ_MLX_LM_HEADER") + "\n" + _load_mr_shader("_UTQ_MLX_MULTI_RATE_HEADER")
    return {
        "dec_gu": mx.fast.metal_kernel(
            name="utq_mlx_mr_dec_gu_act",
            input_names=[
                "x", "expert_ids", "s_u", "wg_flat", "wu_flat",
                "g_word_off", "u_word_off", "e_rate_cb",
                "gs_row", "us_row", "g_bias", "u_bias", "lut_all", "params",
            ],
            output_names=["out"],
            header=hdr,
            source=_load_mr_shader("_UTQ_MLX_MULTI_DEC_GU_ACT_SRC"),
            ensure_row_contiguous=True,
        ),
        "dec_proj": mx.fast.metal_kernel(
            name="utq_mlx_mr_dec_proj",
            input_names=[
                "x", "expert_ids", "s_u", "w_flat",
                "w_word_off", "e_rate_cb", "s_row", "bias", "lut_all", "params",
            ],
            output_names=["out"],
            header=hdr,
            source=_load_mr_shader("_UTQ_MLX_MULTI_DEC_PROJ_SRC"),
            ensure_row_contiguous=True,
        ),
        "pre": _multi_prefill_kernel(False),
    }


def multi_rate_enabled() -> bool:
    """Return True iff fused N-rate single-launch dispatch is enabled via env."""
    return env_bool("UTQ_MLX_MULTI_RATE", True)


_VERIFIED_MR_TEMPLATES: set[tuple[Any, ...]] = set()


def dispatch_multi_rate(switch: Any, x: Any, indices: Any, *, exact_rows: bool = False) -> Any | None:
    """Lazily initialize, self-verify once, and execute a fused `MultiRate` plan, returning `None` on fallback."""
    if getattr(switch, "_multi_rate", None) is None:
        try:
            plan = MultiRate(switch)
            plan.verify_once(switch)
            switch._multi_rate = plan
        except (ValueError, RuntimeError):
            switch._try_multi_rate = False
            return None
    plan = switch._multi_rate
    if plan is not None:
        if plan.matches(switch):
            return plan.run(switch, x, indices, exact_rows=exact_rows)
        switch._multi_rate = None
        switch._try_multi_rate = False
    return None


class _Bindings:
    """Keep strong references and compare by identity, including direct Module item assignments."""

    __slots__ = ("read", "values")

    def __init__(self, mapping: dict[str, Any]):
        self.read = itemgetter(*mapping)
        self.values = tuple(mapping.values())

    def matches(self, mapping: dict[str, Any]) -> bool:
        return len(mapping) == len(self.values) and all(map(is_, self.read(mapping), self.values))


class MultiRate:
    """Single-launch fused N-rate (`K = 2..8`) ragged lane-major MoE execution plan."""

    def __init__(self, switch: Any):
        self.mx, _ = _pkg()._require_mlx()
        banks = getattr(switch, "_multi_banks", None)
        if banks is None:
            banks = banks_from_dual_banks(self.mx, switch)
            if banks is not None:
                object.__setattr__(switch, "_multi_banks", banks)
        if banks is None or switch.strict_bounds or switch._all_reduce_group is not None:
            raise ValueError("MultiRate requires unsharded lane-major flat multi-rate storage without strict_bounds")
        if len(switch.buckets) < 2:
            raise ValueError("MultiRate requires at least 2 distinct rate buckets")
        sub0 = switch.buckets[0]
        self._banks_ref = banks
        # MLX stores tensor bindings and shape tuples in the module dict, scalars in vars().
        # Validate once before taking snapshots so a stale signature cannot become the new baseline.
        self._buckets = []
        for sub in switch.buckets:
            if sub._current_geom_sig() != sub._geom_sig or sub._all_reduce_group is not None or sub.strict_bounds:
                raise ValueError("MultiRate requires unchanged local bucket geometry")
            self._buckets.append((sub, sub._geom_sig, _Bindings(sub), _Bindings(vars(sub))))
        self._bank_bindings = [(b, _Bindings(b)) for b in (banks, banks["gate"], banks["up"], banks["down"])]
        self._bias_flags = tuple((k in switch) for k in ("gate_bias", "up_bias", "down_bias"))
        self._switch_biases = tuple(
            switch[k] if k in switch else None for k in ("gate_bias", "up_bias", "down_bias")
        )
        self.num_e = int(banks["E"])
        self.gate = banks["gate"]
        self.up = banks["up"]
        self.down = banks["down"]
        self.act_mode = sub0.act_mode
        self.lim_u32 = _float_to_u32(float(sub0.swiglu_limit))
        self.beta_u32 = _float_to_u32(float(sub0.linear_beta))
        self.custom_activation = sub0._custom_activation
        self.can_fuse_gu = (
            bool(banks["gu_same_rcb"])
            and bool(banks["shared_gu_su"])
            and (self._bias_flags[0] == self._bias_flags[1])
            and self.custom_activation is None
            and self.act_mode in (0, 1, 2, 3)
        )
        self.prefill_threshold = sub0.prefill_threshold
        self.min_slots_per_expert = float(
            sub0.min_slots_per_expert
            if sub0.min_slots_per_expert is not None
            else DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT
        )
        self.exact_fp32_opt = sub0.exact_fp32
        self._lut_all = _get_lut_f16_packed()
        self._dummy_bias = _get_dummy_f32()
        self._pcache = _ParamsCache()
        self._decode_specs: dict[tuple[Any, ...], tuple[Any, dict[str, Any]]] = {}

    def verify_once(self, switch: Any) -> None:
        key = (
            tuple(self.gate["pairs"]), tuple(self.up["pairs"]), tuple(self.down["pairs"]),
            self.can_fuse_gu, self._bias_flags, int(self.gate["su_per_e"]),
            int(self.up["su_per_e"]), int(self.down["su_per_e"]),
            int(self.act_mode), self.lim_u32, self.beta_u32,
        )
        if key in _VERIFIED_MR_TEMPLATES:
            return
        mx = self.mx
        h = int(self.gate["orig_k"])
        exps_all = switch._bucket_experts
        k_top = min(self.num_e, max(len(switch.buckets), 2))
        dec_ids: list[int] = [
            int(exps_all[i % len(exps_all)][(i // len(exps_all)) % len(exps_all[i % len(exps_all)])])
            for i in range(k_top)
        ]
        base_x = ((mx.arange(h) % 31) - 15).astype(mx.bfloat16) * mx.array(0.0625, dtype=mx.bfloat16)
        x_1 = mx.broadcast_to(base_x, (1, 1, h))
        x_4 = base_x[None, None, :] + (
            (mx.arange(4) % 7).astype(mx.bfloat16) * mx.array(0.03125, dtype=mx.bfloat16)
        )[None, :, None]
        cases = (
            (x_1, mx.array(dec_ids, dtype=mx.uint32).reshape(1, 1, k_top)),
            (x_1, mx.array([*dec_ids[:-1], self.num_e], dtype=mx.uint32).reshape(1, 1, k_top)),
            (x_1, mx.array([-1, *dec_ids[1:]], dtype=mx.int32).reshape(1, 1, k_top)),
            (x_4, (mx.arange(4 * k_top, dtype=mx.uint32) % (self.num_e + 1)).reshape(1, 4, k_top)),
        )
        for x_t, idx_t in cases:
            got = self.run(switch, x_t, idx_t, exact_rows=True)
            ref = switch._call_buckets(x_t, idx_t, exact_rows=True)
            mx.eval(got, ref)
            if not bool(mx.all(mx.isfinite(got)).item()):
                raise RuntimeError("MultiRate verify_once produced non-finite output")
            sent = ((idx_t < 0) | (idx_t >= self.num_e))[..., None]
            if bool(mx.any(sent).item()) and bool(mx.any(mx.where(sent, got != 0, False)).item()):
                raise RuntimeError("MultiRate verify_once produced non-zero output for out-of-range sentinel")
            o_f, n_f = ref.astype(mx.float32), got.astype(mx.float32)
            diff = mx.abs(o_f - n_f)
            max_ref = max(float(mx.max(mx.abs(o_f)).item()), 1.0)
            rms_ref = max(float(mx.sqrt(mx.mean(o_f * o_f)).item()), 1e-3)
            rms_err = float(mx.sqrt(mx.mean(diff * diff)).item())
            scale_atol = max(2e-2, 5e-3 * max_ref)
            if not bool(mx.allclose(o_f, n_f, rtol=2e-2, atol=scale_atol).item()) or rms_err > 5e-3 * rms_ref:
                raise RuntimeError(
                    f"MultiRate verify_once mismatch: max_abs={float(mx.max(diff).item()):.6g} rms_err={rms_err:.6g}"
                )
        _VERIFIED_MR_TEMPLATES.add(key)

    def matches(self, switch: Any) -> bool:
        buckets = switch.buckets
        if (switch.strict_bounds or switch._all_reduce_group is not None
                or getattr(switch, "_multi_banks", None) is not self._banks_ref
                or len(buckets) != len(self._buckets)
                or ("gate_bias" in switch, "up_bias" in switch, "down_bias" in switch) != self._bias_flags
                or not all(
                    map(
                        is_,
                        (switch[k] if k in switch else None for k in ("gate_bias", "up_bias", "down_bias")),
                        self._switch_biases,
                    )
                )):
            return False
        try:
            for sub, (original, signature, tensors, attrs) in zip(buckets, self._buckets):
                if sub is not original or not tensors.matches(sub) or not attrs.matches(vars(sub)):
                    return False
                # Custom attribute access may return tensors outside the module dictionary.
                if not _moe_raw_attr_ok(sub) and sub._current_geom_sig() != signature:
                    return False
            for bank, bindings in self._bank_bindings:
                if not bindings.matches(bank):
                    return False
        except KeyError:  # A removed binding can be replaced with an unrelated key of the same size.
            return False
        return True

    def _opt_bias_f32(self, switch: Any, key: str) -> tuple[Any, int]:
        if key not in switch:
            return self._dummy_bias, 0
        b = switch[key]
        return (b if b.dtype == self.mx.float32 else b.astype(self.mx.float32)), 1

    def run(self, switch: Any, x: Any, indices: Any, *, exact_rows: bool = False) -> Any:
        mx = self.mx
        if indices.dtype in (mx.float16, mx.bfloat16, mx.float32):
            raise TypeError(f"UTQMLXPerExpertSwitchGLU expects integer indices, got {indices.dtype}")
        orig_h = self.gate["orig_k"]
        orig_h_out = self.down["orig_n"]
        if (
            x.ndim < 2
            or int(x.shape[-1]) != orig_h
            or tuple(indices.shape[:-1]) != tuple(x.shape[:-1])
            or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        ):
            return (
                switch._call_buckets(x, indices, exact_rows=True)
                if exact_rows else switch._call_buckets(x, indices)
            )
        top_k = int(indices.shape[-1])
        rows = int(x.size) // orig_h
        if rows == 0 or top_k == 0:
            return mx.zeros((*indices.shape, orig_h_out), dtype=x.dtype)
        slots = rows * top_k
        eids_flat = indices.reshape(-1)
        if eids_flat.dtype in (mx.uint64, mx.int64):
            # Clamp before narrowing so a large invalid ID cannot wrap to a valid expert.
            eids_flat = mx.minimum(eids_flat, mx.array(self.num_e, dtype=eids_flat.dtype))
        if eids_flat.dtype in (mx.uint8, mx.uint16, mx.uint32, mx.uint64):
            eids_u32 = eids_flat.astype(mx.uint32)
        else:
            eids_u32 = mx.where(eids_flat >= 0, eids_flat.astype(mx.uint32), mx.array(self.num_e, dtype=mx.uint32))

        eff_fp32 = _exact_fp32_enabled(self.exact_fp32_opt) or (x.dtype == mx.float32)
        prefill_size = _use_grouped_prefill(rows, slots, self.num_e, self.prefill_threshold, self.min_slots_per_expert)
        x2d = x.reshape(rows, orig_h)
        if prefill_size and not exact_rows and not eff_fp32:
            y = self._run_prefill(switch, x2d, eids_u32, rows, top_k, slots)
        elif rows >= 2 and not prefill_size and env_bool("UTQ_MLX_MOE_GROUP_DECODE", True):
            y = run_grouped_decode(self, switch, x2d, eids_u32, top_k, slots, exact_fp32=eff_fp32)
        else:
            y = self._run_decode(switch, x2d, eids_u32, top_k, slots, exact_fp32=eff_fp32)
        return y.reshape(*indices.shape, orig_h_out)

    def _decode_spec(
        self, role: str, top_k: int, slots: int, exact_fp32: bool, in_dtype: Any, out_dtype: Any, has_bias: int,
    ) -> tuple[Any, dict[str, Any]]:
        # Equal slot counts can have different token strides. Cache only static launch data.
        key = (role, top_k, slots, exact_fp32, in_dtype, out_dtype, has_bias)
        cached = self._decode_specs.get(key)
        if cached is not None:
            return cached
        fused = role == "gate" and self.can_fuse_gu
        bank = getattr(self, role)
        n_rt, blocks = bank["pad_n"] // 32, bank["pad_k"] // 128
        splits = [
            _choose_moe_dec_sk_tg(self.mx, n_rt, slots, blocks, r, fused_gu=fused, exact_fp32=exact_fp32)
            for _, r in bank["pairs"]
        ]
        threads = max(splits) * 32
        template = [
            ("InT", in_dtype), ("OutT", out_dtype), *_slot_tpl(bank["pairs"], splits),
            ("ACC_HALF", int(not exact_fp32)), ("HAS_BIAS", has_bias), ("SU_PER_E", bank["su_per_e"]),
        ]
        if fused:
            template.extend([
                ("ACT_MODE", int(self.act_mode)), ("ACT_LIM_U32", self.lim_u32), ("ACT_BETA_U32", self.beta_u32),
            ])
        else:
            template.append(("X_PER_SLOT", int(role == "down")))
        dims = [self.num_e, bank["pad_k"], bank["pad_n"], top_k, slots, bank["orig_k"], bank["orig_n"]]
        spec = self.mx.array(dims, dtype=self.mx.uint32), dict(
            template=template, grid=(n_rt * threads, slots, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(slots, bank["orig_n"])], output_dtypes=[out_dtype],
        )
        if len(self._decode_specs) < 32:
            self._decode_specs[key] = spec
        return spec

    def _run_decode(
        self, switch: Any, x2d: Any, eids_u32: Any, top_k: int, slots: int, *, exact_fp32: bool,
    ) -> Any:
        mrk = _get_mr_kernels()
        out_dtype = x2d.dtype
        g, u = self.gate, self.up

        def project(role: str, src: Any) -> Any:
            bank = getattr(self, role)
            bias, has_bias = self._opt_bias_f32(switch, role + "_bias")
            params, launch = self._decode_spec(role, top_k, slots, exact_fp32, src.dtype, out_dtype, has_bias)
            return mrk["dec_proj"](
                inputs=[
                    src, eids_u32, bank["s_u"], bank["w_flat"], bank["word_off"], bank["rate_cb"],
                    bank["s_row"], bias, self._lut_all, params,
                ],
                **launch,
            )[0]

        if self.can_fuse_gu:
            gb, has_gb = self._opt_bias_f32(switch, "gate_bias")
            ub, _ = self._opt_bias_f32(switch, "up_bias")
            params, launch = self._decode_spec("gate", top_k, slots, exact_fp32, x2d.dtype, out_dtype, has_gb)
            h = mrk["dec_gu"](
                inputs=[
                    x2d, eids_u32, g["s_u"], g["w_flat"], u["w_flat"],
                    g["word_off"], u["word_off"], g["rate_cb"],
                    g["s_row"], u["s_row"], gb, ub, self._lut_all, params,
                ],
                **launch,
            )[0]
        else:
            h = self._apply_unfused_act(project("gate", x2d), project("up", x2d), slots, g["orig_n"], out_dtype)
        return project("down", h)

    def _apply_unfused_act(self, g_out: Any, u_out: Any, slots: int, orig_i: int, out_dtype: Any) -> Any:
        if self.custom_activation is not None:
            h = self.custom_activation(u_out, g_out)
            return h if h.dtype == out_dtype else h.astype(out_dtype)
        n_el = slots * orig_i
        p_act = self._pcache.get_or_make(
            self.mx, ("mr_act", n_el, int(self.act_mode), self.lim_u32, self.beta_u32),
            [n_el, int(self.act_mode), self.lim_u32, self.beta_u32],
        )
        return _get_kernels()["moe_act"](
            inputs=[g_out, u_out, p_act],
            template=[("InT", out_dtype), ("OutT", out_dtype)],
            grid=(((n_el + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(slots, orig_i)],
            output_dtypes=[out_dtype],
        )[0]

    def _build_tiles(self, sorted_idx: Any, slots: int, bm: int, max_tiles: int) -> Any:
        mx = self.mx
        if bm == 64 and self.num_e <= 512:
            tg_e = 256 if self.num_e <= 256 else 512
            params = self._pcache.get_or_make(mx, ("mr_nax_tiles", slots, max_tiles), [slots, max_tiles, self.num_e])
            return _nax_dual_tile_kernel()(
                inputs=[sorted_idx, params],
                grid=(tg_e, 1, 1), threadgroup=(tg_e, 1, 1),
                output_shapes=[(max_tiles, 4)], output_dtypes=[mx.uint32],
            )[0]
        params = self._pcache.get_or_make(mx, ("mr_tiles", slots, bm, max_tiles), [slots, bm, max_tiles, 0])
        return _get_kernels()["moe_build_tiles"](
            inputs=[sorted_idx, params],
            grid=(1, 1, 1), threadgroup=(1, 1, 1),
            output_shapes=[(max_tiles, 4), (1,)], output_dtypes=[mx.uint32, mx.uint32],
        )[0]

    def _run_prefill(
        self,
        switch: Any,
        x2d: Any,
        eids_u32: Any,
        rows: int,
        top_k: int,
        slots: int,
    ) -> Any:
        mx = self.mx
        kernels = _get_kernels()
        mrk = _get_mr_kernels()
        out_dtype = x2d.dtype
        g, u, d = self.gate, self.up, self.down
        gb, has_gb = self._opt_bias_f32(switch, "gate_bias")
        ub, has_ub = self._opt_bias_f32(switch, "up_bias")
        db, has_db = self._opt_bias_f32(switch, "down_bias")

        eids_clamped = mx.minimum(eids_u32, mx.array(self.num_e, dtype=mx.uint32))
        order = mx.argsort(eids_clamped).astype(mx.uint32)
        sorted_idx = eids_clamped[order]
        tok_order = (order // top_k).astype(mx.uint32)

        # Crossover measured on M5 Ultra for Qwen4 MultiRate (0.76x at 1024, 0.97x at 3072, 1.04x at 4096, 1.47x at 8192).
        use_nax = (
            slots >= 4096
            and g["pad_n"] % (64 if self.can_fuse_gu else 128) == 0
            and u["pad_n"] % (64 if self.can_fuse_gu else 128) == 0
            and d["pad_n"] % 128 == 0
            and _nax_moe_enabled(mx)
        )
        if use_nax:
            mrk = {"pre": _multi_prefill_kernel(True)}
        bm = 64 if use_nax else 32
        # At most one partial tile per expert plus the clamped sentinel range.
        max_tiles = min(slots, self.num_e + 1 + slots // bm)
        tiles = self._build_tiles(sorted_idx, slots, bm, max_tiles)

        def _prep(x_in: Any, proj: dict[str, Any], *, use_tok_map: bool) -> tuple[Any, Any, int]:
            su_pe = proj["su_per_e"]
            if su_pe == 0 and use_tok_map:
                n_rows, tok_flag, use_tok = rows, 0, 1
            elif use_tok_map:
                n_rows, tok_flag, use_tok = slots, 1, 0
            else:
                n_rows, tok_flag, use_tok = slots, 0, 0
            p_pr = self._pcache.get_or_make(
                mx, ("mr_prep", proj["pad_k"], proj["orig_k"], n_rows, su_pe, self.num_e),
                [proj["pad_k"], proj["orig_k"], n_rows, su_pe, self.num_e],
            )
            xr, xsc = kernels["moe_prep_norm"](
                inputs=[x_in, proj["s_u"], tok_order, sorted_idx, p_pr],
                template=[("USE_TOK_MAP", tok_flag), ("InT", x_in.dtype)],
                grid=(128, n_rows, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(n_rows, proj["pad_k"]), (n_rows,)],
                output_dtypes=[mx.float16, mx.float32],
            )
            if use_nax and use_tok:
                xr = xr[tok_order]
            return xr, xsc, use_tok

        xg_rot, xg_sc, g_use_tok = _prep(x2d, g, use_tok_map=True)
        if self.can_fuse_gu:
            bn = 64
            gx_tiles = (g["pad_n"] + bn - 1) // bn
            p_gu = self._pcache.get_or_make(
                mx, ("mr_pgu", self.num_e, g["pad_k"], g["pad_n"], g["orig_n"], max_tiles),
                [self.num_e, g["pad_k"], g["pad_n"], g["orig_n"], max_tiles],
            )
            h_sorted = mrk["pre"](
                inputs=[
                    xg_rot, xg_sc, tok_order, order, tiles,
                    g["w_flat"], u["w_flat"], g["word_off"], u["word_off"], g["rate_cb"],
                    g["s_row"], u["s_row"], gb, ub, self._lut_all, p_gu,
                ],
                template=[
                    ("OutT", out_dtype), ("GU", 1), *_slot_tpl(g["pairs"]),
                    ("USE_TOK_ORDER", g_use_tok), ("HAS_BIAS", has_gb), ("OUT_SCATTER", 0),
                    ("ACT_MODE", int(self.act_mode)), ("ACT_LIM_U32", self.lim_u32), ("ACT_BETA_U32", self.beta_u32),
                ],
                grid=(gx_tiles * 128, max_tiles, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(slots, g["orig_n"])],
                output_dtypes=[out_dtype],
            )[0]
        else:
            xu_rot, xu_sc, u_use_tok = (xg_rot, xg_sc, g_use_tok) if self._banks_ref["shared_gu_su"] else _prep(
                x2d, u, use_tok_map=True
            )
            g_sorted = self._pre_single(
                mrk, g, xg_rot, xg_sc, tok_order, order, tiles, max_tiles, gb, has_gb, g_use_tok, 0, out_dtype
            )
            u_sorted = self._pre_single(
                mrk, u, xu_rot, xu_sc, tok_order, order, tiles, max_tiles, ub, has_ub, u_use_tok, 0, out_dtype
            )
            h_sorted = self._apply_unfused_act(g_sorted, u_sorted, slots, g["orig_n"], out_dtype)

        xd_rot, xd_sc, d_use_tok = _prep(h_sorted, d, use_tok_map=False)
        return self._pre_single(
            mrk, d, xd_rot, xd_sc, tok_order, order, tiles, max_tiles, db, has_db, d_use_tok, 1, out_dtype
        )

    def _pre_single(
        self,
        mrk: dict[str, Any],
        proj: dict[str, Any],
        xr: Any,
        xsc: Any,
        tok_order: Any,
        order: Any,
        tiles: Any,
        max_tiles: int,
        bias_arr: Any,
        has_bias: int,
        use_tok_order: int,
        out_scatter: int,
        out_dtype: Any,
    ) -> Any:
        mx = self.mx
        bn = 128
        nx_tiles = (proj["pad_n"] + bn - 1) // bn
        p_pr = self._pcache.get_or_make(
            mx, ("mr_pp", self.num_e, proj["pad_k"], proj["pad_n"], proj["orig_n"], max_tiles),
            [self.num_e, proj["pad_k"], proj["pad_n"], proj["orig_n"], max_tiles],
        )
        return mrk["pre"](
            inputs=[
                xr, xsc, tok_order, order, tiles,
                proj["w_flat"], proj["w_flat"], proj["word_off"], proj["word_off"], proj["rate_cb"],
                proj["s_row"], proj["s_row"], bias_arr, bias_arr, self._lut_all, p_pr,
            ],
            template=[
                ("OutT", out_dtype), ("GU", 0), *_slot_tpl(proj["pairs"]),
                ("USE_TOK_ORDER", use_tok_order), ("HAS_BIAS", has_bias), ("OUT_SCATTER", out_scatter),
                ("ACT_MODE", 0), ("ACT_LIM_U32", 0), ("ACT_BETA_U32", 0),
            ],
            grid=(nx_tiles * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(int(order.shape[0]), proj["orig_n"])],
            output_dtypes=[out_dtype],
        )[0]
