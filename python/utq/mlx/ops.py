# SPDX-License-Identifier: Apache-2.0
"""Core functional MLX Metal operations: `utq_mlx_linear` and `dequantize_utq_mlx`."""
from __future__ import annotations

from typing import Any

from ..pack import valid_bpw_codebook
from ._state import (
    DEFAULT_PREFILL_MAX_DEQUANT_BYTES,
    DEFAULT_PREFILL_STREAM_CHUNK_BYTES,
    DEFAULT_PREFILL_THRESHOLD,
    _ParamsCache,
    _env_flag,
    _exact_fp32_enabled,
    _pkg,
)
from .kernels import (
    _choose_batch_sk_tg,
    _choose_c1_geometry,
    _get_kernels,
    _get_lut_f16,
    _has_nax_metal4,
)
from .layout import _get_lm_kernels, _resolve_trellis_layout
from .nax import _run_linear_nax
from .siblings import _SharedRotGroup


def utq_mlx_linear(
    x: Any,
    trellis: Any,
    s_row: Any,
    s_u: Any,
    codebook_id: int,
    *,
    orig_shape: tuple[int, int] | list[int] | None = None,
    bias: Any | None = None,
    chunk_m: int = 64,
    split_k: int | None = None,
    prefill_threshold: int | None = None,
    max_dequant_bytes: int | None = None,
    stream_giant: bool | None = None,
    exact_fp32: bool | None = None,
    layout: str | None = None,
    _params_cache: _ParamsCache | dict[tuple[Any, ...], Any] | None = None,
    _rot_group: _SharedRotGroup | None = None,
    _rot_key: Any = None,
) -> Any:
    """Execute a `utq.v1` dense linear projection `x @ W^T (+ bias)` via `mx.fast.metal_kernel`.

    Dispatches fused Split-K decode (`M == 1`), Metal 4 NAX W8A16 / B128F INT8 GEMM on M5+
    (or MSL 3.2 lazy N-tiled dequant + `mx.matmul` fallback), and honors `orig_shape` trimming
    plus optional `exact_fp32=True` IEEE-754 accumulation.
    """
    pkg = _pkg()
    mx, _ = pkg._require_mlx()
    if trellis.ndim != 3:
        raise ValueError(f"Expected 3D dense trellis [N/32, K/8, 4*r], got {tuple(trellis.shape)}")
    n_rt, n_cb, nwords = (int(d) for d in trellis.shape)
    if nwords % 4 != 0:
        raise ValueError(f"Invalid trellis last dim {nwords} (must be 4 * bpw_x2)")
    rate_x2 = nwords // 4
    cid = int(codebook_id)
    if not valid_bpw_codebook(rate_x2, cid):
        raise ValueError(f"Invalid (bpw_x2={rate_x2}, codebook_id={cid}) pair")

    pad_n = n_rt * 32
    pad_k = n_cb * 8
    if pad_k % 128 != 0:
        raise ValueError(f"Padded K={pad_k} must be a multiple of 128")
    if orig_shape is not None:
        orig_n, orig_k = int(orig_shape[0]), int(orig_shape[1])
    else:
        orig_n, orig_k = pad_n, pad_k
    if not (1 <= orig_n <= pad_n) or not (1 <= orig_k <= pad_k):
        raise ValueError(f"orig_shape={(orig_n, orig_k)} out of bounds for padded {(pad_n, pad_k)}")

    in_dim = int(x.shape[-1])
    if in_dim != orig_k:
        raise ValueError(f"UTQMLXLinear expected last dim {orig_k}, got {in_dim}")
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    out_dtype = x.dtype
    if out_dtype not in (mx.float32, mx.float16, mx.bfloat16):
        x = x.astype(mx.float32)
        out_dtype = mx.float32

    x2d = x.reshape(-1, orig_k)
    m_tot = int(x2d.shape[0])
    if m_tot == 0:
        return mx.zeros((*lead_shape, orig_n), dtype=out_dtype)

    kernels = _get_kernels()
    is_lm = _resolve_trellis_layout(trellis, layout) == "lane_major"
    w_kernels = _get_lm_kernels() if is_lm else kernels
    lut_f16 = _get_lut_f16(cid)
    n_blk128 = pad_k // 128

    if isinstance(_params_cache, _ParamsCache):
        pcache = _params_cache
    else:
        pcache = _ParamsCache()
        if isinstance(_params_cache, dict):
            pcache._d = _params_cache

    eff_prefill_thr = (
        max(2, int(prefill_threshold)) if prefill_threshold is not None else DEFAULT_PREFILL_THRESHOLD
    )
    eff_max_deq_bytes = (
        max(1024 * 1024, int(max_dequant_bytes))
        if max_dequant_bytes is not None
        else DEFAULT_PREFILL_MAX_DEQUANT_BYTES
    )
    eff_exact = _exact_fp32_enabled(exact_fp32)
    acc_half = 0 if eff_exact else 1

    def _compute_x_rot(xc: Any, rot_dtype: Any) -> Any:
        cm = int(xc.shape[0])
        p_prep = pcache.get_or_make(mx, ("prep", pad_k, orig_k, cm), [pad_k, orig_k, cm, 0])
        grid_y = (cm + 3) // 4
        return kernels["prep"](
            inputs=[xc, s_u, p_prep],
            template=[("InT", out_dtype), ("RotT", rot_dtype)],
            grid=(n_blk128 * 128, grid_y, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(cm, pad_k)],
            output_dtypes=[rot_dtype],
        )[0]

    def _compute_x_rot_f16_norm(xc: Any) -> tuple[Any, Any]:
        x_rot_f32 = _compute_x_rot(xc, mx.float32)
        amax = mx.max(mx.abs(x_rot_f32), axis=-1, keepdims=True)
        k_guard = max(1.0, pad_k / 16384.0)
        x_scale = amax * k_guard
        safe_scale = mx.where(x_scale > 0, x_scale, mx.array(1.0, dtype=mx.float32))
        x_rot_f16 = (x_rot_f32 / safe_scale).astype(mx.float16)
        return x_rot_f16, x_scale

    # Path 1: Roofline C=1 fused decode (in-register s_u+FWHT-128, TG Split-K, 1 dispatch)
    if m_tot == 1 and (split_k is None or int(split_k) <= 1):
        sk_tg, nr = _choose_c1_geometry(n_rt, n_blk128, rate_x2)
        ntg = (n_rt + nr - 1) // nr
        p_c1 = pcache.get_or_make(mx, ("c1_1", n_rt, orig_n, pad_k, orig_k), [n_rt, orig_n, pad_k, orig_k])
        y2d = w_kernels["dec_c1_1"](
            inputs=[x2d, s_u, trellis, s_row, lut_f16, p_c1],
            template=[
                ("CB_ID", cid),
                ("RATE_X2", rate_x2),
                ("SK_TG", sk_tg),
                ("NR", nr),
                ("ACC_HALF", acc_half),
                ("InT", out_dtype),
                ("OutT", out_dtype),
            ],
            grid=(ntg * sk_tg * 32, 1, 1),
            threadgroup=(sk_tg * 32, 1, 1),
            output_shapes=[(1, orig_n)],
            output_dtypes=[out_dtype],
        )[0]

    # Path 2a: Apple Silicon M5+ Metal 4 NAX 3-Regime Fast Path (M >= 2, BF16/FP16, not exact_fp32)
    elif (
        split_k is None
        and out_dtype != mx.float32
        and not eff_exact
        and _has_nax_metal4(mx)
        and (prefill_threshold is None or m_tot >= eff_prefill_thr)
    ):
        y2d = _run_linear_nax(
            mx,
            x2d,
            trellis,
            s_row,
            s_u,
            cid,
            rate_x2,
            m_tot,
            orig_n,
            orig_k,
            pad_k,
            n_blk128,
            out_dtype,
            pcache,
            _compute_x_rot,
            eff_max_deq_bytes,
            stream_giant,
            _rot_group,
            _rot_key,
            is_lm=is_lm,
        )

    # Path 2b: MSL 3.2 Roofline Prefill fallback (M >= prefill_threshold, non-NAX Macs / UTQ_MLX_DISABLE_NAX=1)
    elif split_k is None and m_tot >= eff_prefill_thr and out_dtype != mx.float32 and not eff_exact:
        x_scale: Any = None
        if out_dtype == mx.bfloat16:
            if _rot_group is not None and _rot_key is not None:
                x_rot = _rot_group.get_or_compute(_rot_key, mx.bfloat16, lambda: _compute_x_rot(x2d, mx.bfloat16))
            else:
                x_rot = _compute_x_rot(x2d, mx.bfloat16)
            scale_srow = 1
        else:
            if _rot_group is not None and _rot_key is not None:
                x_rot, x_scale = _rot_group.get_or_compute(
                    _rot_key, (mx.float16, "norm"), lambda: _compute_x_rot_f16_norm(x2d)
                )
            else:
                x_rot, x_scale = _compute_x_rot_f16_norm(x2d)
            scale_srow = 0

        bytes_per_elem = 2
        row_tile_bytes = 32 * pad_k * bytes_per_elem
        used_rt = (orig_n + 31) // 32
        total_deq_bytes = used_rt * row_tile_bytes
        if total_deq_bytes <= eff_max_deq_bytes:
            max_rt_chunk = used_rt
            n_chunks = 1
        else:
            stream_cap = min(eff_max_deq_bytes, DEFAULT_PREFILL_STREAM_CHUNK_BYTES)
            max_rt_chunk = max(1, stream_cap // row_tile_bytes)
            n_chunks = (used_rt + max_rt_chunk - 1) // max_rt_chunk
        eff_stream_giant = (
            bool(stream_giant) if stream_giant is not None else _env_flag("UTQ_MLX_STREAM_LARGE_PROJECTIONS")
        )
        do_stream_giant = eff_stream_giant and n_chunks >= 4

        y_tiles: list[Any] = []
        for rt0 in range(0, used_rt, max_rt_chunk):
            rt_cnt = min(max_rt_chunk, used_rt - rt0)
            row0 = rt0 * 32
            out_rows = min(rt_cnt * 32, orig_n - row0)
            p_dq = pcache.get_or_make(
                mx, ("deq_q", rt0, rt_cnt, pad_k, orig_n), [rt0, rt_cnt, pad_k, orig_n]
            )
            w_q = w_kernels["dequant_q"](
                inputs=[trellis, s_row, lut_f16, p_dq],
                template=[
                    ("CB_ID", cid),
                    ("RATE_X2", rate_x2),
                    ("SCALE_SROW", scale_srow),
                    ("OutT", out_dtype),
                ],
                grid=(rt_cnt * 64, pad_k // 64, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(out_rows, pad_k)],
                output_dtypes=[out_dtype],
            )[0]
            y_t = mx.matmul(x_rot, w_q.T)
            if scale_srow == 0:
                sr_t = s_row[row0 : row0 + out_rows]
                y_t = ((y_t.astype(mx.float32) * x_scale) * sr_t).astype(out_dtype)
            y_tiles.append(y_t)
            if do_stream_giant and len(y_tiles) >= 2:
                pkg._try_eval_stream_tile(mx, y_tiles[-2], async_mode=False)
        if do_stream_giant and len(y_tiles) >= 1:
            pkg._try_eval_stream_tile(mx, y_tiles[-1], async_mode=False)
        y2d = y_tiles[0] if len(y_tiles) == 1 else mx.concatenate(y_tiles, axis=-1)

    # Path 3: Small-M batched decode (2 <= M < prefill_threshold) or explicit split_k > 1
    else:
        n_kunits = (pad_k // 64) if is_lm else (pad_k // 32)
        k_dec = w_kernels["dec_batch"]
        k_red = kernels["red"]

        def _run_batch_chunk(xc_rot: Any) -> Any:
            cm = int(xc_rot.shape[0])
            b_tok = 1 if cm == 1 else (2 if cm <= 2 else (4 if cm <= 4 else 8))
            n_mblocks = (cm + b_tok - 1) // b_tok
            if split_k is not None:
                grid_sk = max(1, min(int(split_k), n_kunits))
                sk_tg = 1 if grid_sk > 1 else _choose_batch_sk_tg(n_rt, n_kunits, n_mblocks)
            else:
                grid_sk = 1
                sk_tg = _choose_batch_sk_tg(n_rt, n_kunits, n_mblocks)

            p_dec = pcache.get_or_make(
                mx, ("decb", pad_n, pad_k, cm, orig_n, grid_sk), [pad_n, pad_k, cm, orig_n, grid_sk]
            )
            if grid_sk == 1:
                return k_dec(
                    inputs=[trellis, s_row, xc_rot, lut_f16, p_dec],
                    template=[
                        ("CB_ID", cid),
                        ("RATE_X2", rate_x2),
                        ("B_TOK", b_tok),
                        ("SK_TG", sk_tg),
                        ("OutT", out_dtype),
                    ],
                    grid=(n_rt * sk_tg * 32, n_mblocks, 1),
                    threadgroup=(sk_tg * 32, 1, 1),
                    output_shapes=[(cm, orig_n)],
                    output_dtypes=[out_dtype],
                )[0]
            partial = k_dec(
                inputs=[trellis, s_row, xc_rot, lut_f16, p_dec],
                template=[
                    ("CB_ID", cid),
                    ("RATE_X2", rate_x2),
                    ("B_TOK", b_tok),
                    ("SK_TG", sk_tg),
                    ("OutT", mx.float32),
                ],
                grid=(n_rt * sk_tg * 32, n_mblocks, grid_sk),
                threadgroup=(sk_tg * 32, 1, 1),
                output_shapes=[(grid_sk, cm, orig_n)],
                output_dtypes=[mx.float32],
            )[0]
            p_red = pcache.get_or_make(mx, ("red", orig_n, cm, grid_sk), [orig_n, cm, grid_sk, 0])
            tg_x = 32 if orig_n <= 32 else min(256, ((orig_n + 31) // 32) * 32)
            grid_x = ((orig_n + tg_x - 1) // tg_x) * tg_x
            return k_red(
                inputs=[partial, s_row, p_red],
                template=[("OutT", out_dtype)],
                grid=(grid_x, cm, 1),
                threadgroup=(tg_x, 1, 1),
                output_shapes=[(cm, orig_n)],
                output_dtypes=[out_dtype],
            )[0]

        eff_chunk = max(8, int(chunk_m))
        if m_tot <= eff_chunk:
            if _rot_group is not None and _rot_key is not None:
                x_rot_f32 = _rot_group.get_or_compute(
                    _rot_key, mx.float32, lambda: _compute_x_rot(x2d, mx.float32)
                )
            else:
                x_rot_f32 = _compute_x_rot(x2d, mx.float32)
            y2d = _run_batch_chunk(x_rot_f32)
        else:
            parts = [
                _run_batch_chunk(_compute_x_rot(x2d[i : min(i + eff_chunk, m_tot)], mx.float32))
                for i in range(0, m_tot, eff_chunk)
            ]
            y2d = mx.concatenate(parts, axis=0)

    if bias is not None:
        b = bias if bias.dtype == out_dtype else bias.astype(out_dtype)
        y2d = y2d + b
    return y2d.reshape(*lead_shape, orig_n)


def dequantize_utq_mlx(
    trellis: Any,
    s_row: Any,
    s_u: Any,
    codebook_id: int,
    *,
    orig_shape: list[int] | tuple[int, ...] | None = None,
    out_dtype: Any = None,
    chunk_rt: int = 256,
    layout: str | None = None,
) -> Any:
    """Dequantize a 3D dense/embedding or 4D MoE `utq.v1` tensor to original space on Metal GPU."""
    pkg = _pkg()
    mx, _ = pkg._require_mlx()
    dt = out_dtype if out_dtype is not None else mx.float32
    cid = int(codebook_id)
    eff_layout = _resolve_trellis_layout(trellis, layout)

    if trellis.ndim == 4:
        e_all, n_rt, n_cb, _ = (int(d) for d in trellis.shape)
        e_lim = int(orig_shape[0]) if orig_shape is not None else e_all
        sub_orig = (int(orig_shape[1]), int(orig_shape[2])) if orig_shape is not None else (n_rt * 32, n_cb * 8)
        per_expert_su = s_u.ndim == 2
        outs = []
        for e in range(e_lim):
            su_e = s_u[e] if per_expert_su else s_u
            outs.append(
                pkg.dequantize_utq_mlx(
                    trellis[e],
                    s_row[e],
                    su_e,
                    codebook_id=cid,
                    orig_shape=sub_orig,
                    out_dtype=dt,
                    chunk_rt=chunk_rt,
                    layout=eff_layout,
                )
            )
        return mx.stack(outs, axis=0)

    if trellis.ndim != 3:
        raise ValueError(f"Expected 3D or 4D trellis tensor, got {tuple(trellis.shape)}")

    n_rt, n_cb, nwords = (int(d) for d in trellis.shape)
    if nwords % 4 != 0:
        raise ValueError(f"Invalid trellis last dim {nwords}")
    rate_x2 = nwords // 4
    if not valid_bpw_codebook(rate_x2, cid):
        raise ValueError(f"Invalid (bpw_x2={rate_x2}, codebook_id={cid}) pair")

    pad_n = n_rt * 32
    pad_k = n_cb * 8
    if pad_k % 128 != 0:
        raise ValueError(f"Padded K={pad_k} must be a multiple of 128")
    if orig_shape is not None:
        orig_n, orig_k = int(orig_shape[0]), int(orig_shape[1])
    else:
        orig_n, orig_k = pad_n, pad_k
    if not (1 <= orig_n <= pad_n) or not (1 <= orig_k <= pad_k):
        raise ValueError(f"orig_shape={(orig_n, orig_k)} out of bounds for padded {(pad_n, pad_k)}")

    k_deq = (_get_lm_kernels() if eff_layout == "lane_major" else _get_kernels())["dequant"]
    lut_f16 = _get_lut_f16(cid)
    n_blk128 = pad_k // 128
    used_rt = (orig_n + 31) // 32
    step_rt = max(1, int(chunk_rt))

    chunks = []
    for rt0 in range(0, used_rt, step_rt):
        rt_cnt = min(step_rt, used_rt - rt0)
        row_start = rt0 * 32
        out_rows = min(rt_cnt * 32, orig_n - row_start)
        params = mx.array([rt0, rt_cnt, pad_k, orig_n, orig_k, 0], dtype=mx.uint32)
        chunk = k_deq(
            inputs=[trellis, s_row, s_u, lut_f16, params],
            template=[("CB_ID", cid), ("RATE_X2", rate_x2), ("OutT", dt)],
            grid=(rt_cnt * 128, n_blk128, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(out_rows, orig_k)],
            output_dtypes=[dt],
        )[0]
        chunks.append(chunk)
    return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
