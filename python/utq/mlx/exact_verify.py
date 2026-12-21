# SPDX-License-Identifier: Apache-2.0
"""Single-pass 0-ULP batch-invariant small-M exact-verify kernels for `UTQMLXLinear`."""
from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from .._native_mlx import load_mlx_shader
from . import linear as _mlx_linear_mod
from ._state import _FusedPlanBox, _LinearPlanBox, _exact_fp32_enabled, _lin_opt_bias, _lin_tensors, _pkg
from .kernels import _choose_c1_geometry, _get_lut_f16
from .siblings import _prepare_fused_siblings_miss

_EXACT_KERNELS: dict[str, Any] = {}
_LM_EXACT_KERNELS: dict[str, Any] = {}


def _prefill_aware_model(base: type, exact_rows: ContextVar[bool]) -> type:
    """Keep prompt chunk arithmetic unchanged while making direct verifier calls row-exact."""
    class UTQLanguageModel(base):
        def __call__(self, *args, **kwargs):
            # mlx-vlm passes n_to_process for prompt chunks. oMLX uses skip_logits.
            if not kwargs.get("skip_logits") and not kwargs.get("n_to_process"):
                return super().__call__(*args, **kwargs)
            token = exact_rows.set(False)
            try:
                return super().__call__(*args, **kwargs)
            finally:
                exact_rows.reset(token)

    return UTQLanguageModel


def _preserve_qwen4_prefill(model: Any) -> None:
    from ._state import _STANDALONE_FAST_PATHS

    lm = getattr(model, "language_model", None)
    if (not _STANDALONE_FAST_PATHS.get() or type(lm).__module__ != "mlx_vlm.models.qwen4_exp.language"
            or type(lm).__name__ != "LanguageModel"):
        return
    try:
        import mlx_vlm
    except ImportError:
        return
    if getattr(mlx_vlm, "__version__", None) != "0.8.5":
        return
    exact_rows = ContextVar("utq_exact_rows", default=True)
    linears = [m for _, m in lm.named_modules() if type(m) is _mlx_linear_mod._UTQ_MLX_LINEAR_CLS]
    if linears:
        from .qwen4 import add_dflash_capture

        local_cls = _prefill_aware_model(type(lm), exact_rows)
        add_dflash_capture(local_cls)
        lm.__class__ = local_cls
        for linear in linears:
            linear._exact_rows = exact_rows


def _get_exact_kernels(is_lm: bool) -> dict[str, Any]:
    """Lazily compile/cache 0-ULP batch-invariant small-M exact-verify Metal kernels."""
    cache = _LM_EXACT_KERNELS if is_lm else _EXACT_KERNELS
    if not cache:
        mx, _ = _pkg()._require_mlx()
        hdr = load_mlx_shader("_UTQ_MLX_EXACT_LM_HEADER" if is_lm else "_UTQ_MLX_EXACT_CAN_HEADER")
        sfx = "_lm" if is_lm else ""
        sh_sfx = "_LM_SRC" if is_lm else "_SRC"
        specs: tuple[tuple[str, str, list[str], list[str], str], ...] = (
            (
                "dec_exact_1",
                f"utq_mlx_dec_exact_1{sfx}",
                ["x", "s_u", "w0", "sr0", "lut_f16", "params"],
                ["y0"],
                f"_UTQ_MLX_DEC_EXACT_1{sh_sfx}",
            ),
            (
                "dec_exact_2",
                f"utq_mlx_dec_exact_2{sfx}",
                ["x", "s_u", "w0", "sr0", "w1", "sr1", "lut_f16", "params"],
                ["y0", "y1"],
                f"_UTQ_MLX_DEC_EXACT_2{sh_sfx}",
            ),
            (
                "dec_exact_3",
                f"utq_mlx_dec_exact_3{sfx}",
                ["x", "s_u", "w0", "sr0", "w1", "sr1", "w2", "sr2", "lut_f16", "params"],
                ["y0", "y1", "y2"],
                f"_UTQ_MLX_DEC_EXACT_3{sh_sfx}",
            ),
        )
        for key, kname, ins, outs, shader_name in specs:
            cache[key] = mx.fast.metal_kernel(
                name=kname,
                input_names=ins,
                output_names=outs,
                header=hdr,
                source=load_mlx_shader(shader_name),
                ensure_row_contiguous=True,
            )
    return cache


def _choose_exact_btok(m_tot: int) -> int:
    """Choose power-of-2 token-tile width `B_TOK in {2, 4}` for `1 < m_tot <= 16`."""
    return 2 if m_tot <= 2 else 4


def _singleton_eval_linear(mx: Any, linear: Any, x: Any) -> Any:
    """Fallback token-by-token evaluation via `dec_c1_1` for non-standard dtypes/shapes."""
    b, t = int(x.shape[0]), int(x.shape[1])
    if b == 1:
        return mx.concatenate([linear(mx.contiguous(x[:, i : i + 1, :])) for i in range(t)], axis=1)
    rows = [
        mx.concatenate([linear(mx.contiguous(x[r : r + 1, i : i + 1, :])) for i in range(t)], axis=1)
        for r in range(b)
    ]
    return mx.concatenate(rows, axis=0)


def _uses_builtin_utq_linear_call(linear: Any) -> bool:
    """Return True only when `linear` uses the unmodified `UTQMLXLinear.__call__`."""
    cls = _mlx_linear_mod._UTQ_MLX_LINEAR_CLS
    orig_call = _mlx_linear_mod._ORIG_UTQ_LINEAR_CALL
    if cls is None or orig_call is None or not isinstance(linear, cls):
        return False
    if type(linear).__call__ is not orig_call:
        return False
    return "__call__" not in getattr(linear, "__dict__", {})


def _run_exact_linear_single(mx: Any, linear: Any, x: Any) -> Any:
    """Execute one `UTQMLXLinear` across `M` tokens in a single 0-ULP batched Metal dispatch."""
    if not _uses_builtin_utq_linear_call(linear):
        return _singleton_eval_linear(mx, linear, x)
    in_k = int(linear.in_features)
    if in_k <= 0 or int(x.shape[-1]) != in_k:
        return linear(x)
    xdt = x.dtype
    if xdt not in (mx.bfloat16, mx.float16, mx.float32):
        return _singleton_eval_linear(mx, linear, x)

    x2d = x.reshape(-1, in_k)
    m_tot = int(x2d.shape[0])
    if m_tot <= 1:
        return linear(x)

    b_tok = _choose_exact_btok(m_tot)
    acc_half = 0 if _exact_fp32_enabled(linear.exact_fp32) else 1
    lay = getattr(linear, "_layout", "canonical")
    tw, sr, su = _lin_tensors(linear)
    ultra = _pkg()._IS_ULTRA_GPU
    out_f = linear.out_features
    cb = linear.codebook_id
    r_x2 = linear.rate_x2
    pad_in = linear.padded_in
    pad_out = linear.padded_out

    boxes: dict[int, _LinearPlanBox] | None = getattr(linear, "_exact_boxes", None)
    if boxes is None:
        boxes = {}
        linear._exact_boxes = boxes
    box = boxes.get(m_tot)
    if box is None:
        if len(boxes) >= 32:
            boxes.clear()
        box = _LinearPlanBox()
        boxes[m_tot] = box

    if not box.matches_linear(
        tw, sr, su, m_tot, b_tok, xdt, lay, acc_half, cb, r_x2, out_f, in_k, pad_in, pad_out, ultra
    ):
        n_rt, live_pad_k, live_rate = linear._validate_live_tensors()
        sk_tg, nr = _choose_c1_geometry(n_rt, live_pad_k // 128, live_rate)
        if nr != 1:
            return _singleton_eval_linear(mx, linear, x)
        n_mblocks = (m_tot + b_tok - 1) // b_tok
        p_ex = linear._params_cache.get_or_make(
            mx,
            ("ex1", n_rt, out_f, live_pad_k, in_k, m_tot),
            [n_rt, out_f, live_pad_k, in_k, m_tot, 0],
        )
        kern = _get_exact_kernels(lay == "lane_major")["dec_exact_1"]
        box.store_linear(
            (
                kern,
                _get_lut_f16(cb),
                p_ex,
                [
                    ("CB_ID", cb),
                    ("RATE_X2", live_rate),
                    ("SK_TG", sk_tg),
                    ("B_TOK", b_tok),
                    ("ACC_HALF", acc_half),
                    ("InT", xdt),
                    ("OutT", xdt),
                ],
                (n_rt * sk_tg * 32, n_mblocks, 1),
                (sk_tg * 32, 1, 1),
                [(m_tot, out_f)],
                [xdt],
            ),
            tw, sr, su, m_tot, b_tok, xdt, lay, acc_half, cb, r_x2, out_f, in_k, pad_in, pad_out, ultra,
        )

    assert box.plan is not None
    kern, lut_f16, p_ex, tpl, grid, tg, osh, odt = box.plan
    y2d = kern(
        inputs=[x2d, su, tw, sr, lut_f16, p_ex],
        template=tpl,
        grid=grid,
        threadgroup=tg,
        output_shapes=osh,
        output_dtypes=odt,
    )[0]
    if linear._all_reduce_group is not None:
        y2d = mx.distributed.all_sum(y2d, group=linear._all_reduce_group)
    bias = _lin_opt_bias(linear)
    if bias is not None:
        b = bias if bias.dtype == xdt else bias.astype(xdt)
        y2d = y2d + b
    return y2d.reshape(*x.shape[:-1], out_f)


def _run_exact_fused_siblings(
    mx: Any,
    x2d: Any,
    out_dtype: Any,
    group: Any,
    *,
    acc_half: int,
) -> tuple[Any, ...] | None:
    """Execute a 2-way or 3-way `_FusedSiblingGroup` across `M` tokens in one 0-ULP Metal dispatch."""
    members = group.members
    m0 = members[0]
    m1 = members[1]
    is_two = len(members) == 2
    m_tot = int(x2d.shape[0])
    if m_tot == 0:
        return tuple(mx.zeros((0, int(m.out_features)), dtype=out_dtype) for m in members)
    tot_pad_n = m0.padded_out + m1.padded_out + (0 if is_two else members[2].padded_out)
    b_tok = 2 if (m_tot <= 2 or (m_tot <= 4 and tot_pad_n >= 8192)) else _choose_exact_btok(m_tot)
    ultra = _pkg()._IS_ULTRA_GPU
    boxes = group._exact_boxes
    box = boxes.get(m_tot)
    if box is None:
        if len(boxes) >= 32:
            boxes.clear()
        box = _FusedPlanBox()
        boxes[m_tot] = box

    if box.matches_fused(members, m_tot, b_tok, out_dtype, acc_half, ultra):
        assert box.plan is not None
        kern, lut_f16, p, tpl, grid, tg, oshapes, odtypes = box.plan
        tw0, sr0, su0 = _lin_tensors(m0)
        tw1, sr1, _ = _lin_tensors(m1)
        if is_two:
            return tuple(
                kern(
                    inputs=[x2d, su0, tw0, sr0, tw1, sr1, lut_f16, p],
                    template=tpl,
                    grid=grid,
                    threadgroup=tg,
                    output_shapes=oshapes,
                    output_dtypes=odtypes,
                )
            )
        tw2, sr2, _ = _lin_tensors(members[2])
        return tuple(
            kern(
                inputs=[x2d, su0, tw0, sr0, tw1, sr1, tw2, sr2, lut_f16, p],
                template=tpl,
                grid=grid,
                threadgroup=tg,
                output_shapes=oshapes,
                output_dtypes=odtypes,
            )
        )

    lay0, cid, rate_x2, pad_k, orig_k, lut_f16, n_rts, orig_ns, sk_tg, nr, tensors = (
        _prepare_fused_siblings_miss(members)
    )
    if nr != 1:
        return None
    n_mblocks = (m_tot + b_tok - 1) // b_tok
    total_tgs = sum(n_rts)
    tpl = [
        ("CB_ID", cid),
        ("RATE_X2", rate_x2),
        ("SK_TG", sk_tg),
        ("B_TOK", b_tok),
        ("ACC_HALF", int(acc_half)),
        ("InT", out_dtype),
        ("OutT", out_dtype),
    ]
    grid = (total_tgs * sk_tg * 32, n_mblocks, 1)
    tg = (sk_tg * 32, 1, 1)
    kernels = _get_exact_kernels(lay0 == "lane_major")

    if is_two:
        p = group.params_cache.get_or_make(
            mx,
            ("ex2", n_rts[0], orig_ns[0], n_rts[1], orig_ns[1], n_rts[0], pad_k, orig_k, m_tot),
            [n_rts[0], orig_ns[0], n_rts[1], orig_ns[1], n_rts[0], pad_k, orig_k, m_tot],
        )
        kern = kernels["dec_exact_2"]
        oshapes = [(m_tot, orig_ns[0]), (m_tot, orig_ns[1])]
        odtypes = [out_dtype, out_dtype]
        box.store_fused(
            (kern, lut_f16, p, tpl, grid, tg, oshapes, odtypes),
            members, m_tot, b_tok, out_dtype, acc_half, ultra,
        )
        return tuple(
            kern(
                inputs=[x2d, *tensors, lut_f16, p],
                template=tpl,
                grid=grid,
                threadgroup=tg,
                output_shapes=oshapes,
                output_dtypes=odtypes,
            )
        )

    ntg01 = n_rts[0] + n_rts[1]
    ex3_key = (
        "ex3",
        n_rts[0],
        orig_ns[0],
        n_rts[1],
        orig_ns[1],
        n_rts[2],
        orig_ns[2],
        n_rts[0],
        ntg01,
        pad_k,
        orig_k,
        m_tot,
    )
    p = group.params_cache.get_or_make(
        mx,
        ex3_key,
        [n_rts[0], orig_ns[0], n_rts[1], orig_ns[1], n_rts[2], orig_ns[2], n_rts[0], ntg01, pad_k, orig_k, m_tot, 0],
    )
    kern = kernels["dec_exact_3"]
    oshapes = [(m_tot, orig_ns[0]), (m_tot, orig_ns[1]), (m_tot, orig_ns[2])]
    odtypes = [out_dtype, out_dtype, out_dtype]
    box.store_fused(
        (kern, lut_f16, p, tpl, grid, tg, oshapes, odtypes),
        members, m_tot, b_tok, out_dtype, acc_half, ultra,
    )
    return tuple(
        kern(
            inputs=[x2d, *tensors, lut_f16, p],
            template=tpl,
            grid=grid,
            threadgroup=tg,
            output_shapes=oshapes,
            output_dtypes=odtypes,
        )
    )


def _apply_bias_and_reshape(y2d: Any, linear: Any, lead_shape: tuple[int, ...], xdt: Any) -> Any:
    bias = _lin_opt_bias(linear)
    if bias is not None:
        b = bias if bias.dtype == xdt else bias.astype(xdt)
        y2d = y2d + b
    return y2d.reshape(*lead_shape, linear.out_features)


def utq_exact_verify_linear(mx: Any, linear: Any, x: Any) -> Any:
    """Evaluate `UTQMLXLinear(x)` for small `M` with 0-ULP parity to `dec_c1_1`."""
    fg = getattr(linear, "_fused_group", None)
    if fg is not None:
        fg.clear()
    return _run_exact_linear_single(mx, linear, x)


def utq_exact_verify_linears(mx: Any, utq_linears: list[Any], x: Any) -> list[Any]:
    """Evaluate sibling `UTQMLXLinear` projections in single-pass 0-ULP fused Metal dispatches."""
    xdt = x.dtype
    lead = tuple(int(d) for d in x.shape[:-1])
    group_cache: dict[int, tuple[Any, ...]] = {}
    outs: list[Any] = []
    for lin in utq_linears:
        fg = getattr(lin, "_fused_group", None)
        if (
            fg is not None
            and _uses_builtin_utq_linear_call(lin)
            and all(_uses_builtin_utq_linear_call(m) for m in fg.members)
            and getattr(lin, "_all_reduce_group", None) is None
            and int(x.shape[-1]) == int(lin.in_features)
            and xdt in (mx.bfloat16, mx.float16, mx.float32)
            and fg.can_fuse(lin)
        ):
            gid = id(fg)
            fused_outs = group_cache.get(gid)
            if fused_outs is None:
                acc_half = 0 if _exact_fp32_enabled(lin.exact_fp32) else 1
                x2d = x.reshape(-1, int(lin.in_features))
                res = _run_exact_fused_siblings(mx, x2d, xdt, fg, acc_half=acc_half)
                if res is None:
                    outs.append(_singleton_eval_linear(mx, lin, x))
                    continue
                group_cache[gid] = res
                fused_outs = res
            outs.append(_apply_bias_and_reshape(fused_outs[lin._fused_idx], lin, lead, xdt))
        else:
            outs.append(_run_exact_linear_single(mx, lin, x))
    return outs


__all__ = [
    "utq_exact_verify_linear",
    "utq_exact_verify_linears",
]
