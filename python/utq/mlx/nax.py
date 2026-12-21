# SPDX-License-Identifier: Apache-2.0
"""Apple Silicon M5+ Metal 4 NAX 3-regime prefill dispatch for dense `utq.v1` linear projections."""
from __future__ import annotations

from typing import Any, Callable

from ._state import DEFAULT_PREFILL_STREAM_CHUNK_BYTES, _ParamsCache, _env_flag, _pkg
from .kernels import _get_lut_i8, _get_nax_kernels
from .layout import _get_lm_nax_kernels
from .siblings import _SharedRotGroup


def _run_linear_nax(
    mx: Any,
    x2d: Any,
    trellis: Any,
    s_row: Any,
    s_u: Any,
    cid: int,
    rate_x2: int,
    m_tot: int,
    orig_n: int,
    orig_k: int,
    pad_k: int,
    n_blk128: int,
    out_dtype: Any,
    pcache: _ParamsCache,
    compute_x_rot: Callable[[Any, Any], Any],
    eff_max_deq_bytes: int,
    stream_giant: bool | None,
    rot_group: _SharedRotGroup | None,
    rot_key: Any,
    *,
    is_lm: bool = False,
) -> Any:
    """Execute the 3-regime Apple M5+ Metal 4 NAX dense prefill path (`M >= 2`, BF16/FP16)."""
    nax_kernels = _get_nax_kernels()
    w_nax = _get_lm_nax_kernels() if is_lm else nax_kernels
    lut_i8 = _get_lut_i8(cid)
    used_rt = (orig_n + 31) // 32

    def _compute_qx_sx(xc: Any) -> tuple[Any, Any]:
        cm = int(xc.shape[0])
        p_pi8 = pcache.get_or_make(mx, ("nax_pi8", pad_k, orig_k, cm), [pad_k, orig_k, cm, 0])
        outs_i8 = nax_kernels["prep_i8"](
            inputs=[xc, s_u, p_pi8],
            template=[("InT", out_dtype)],
            grid=(n_blk128 * 128, (cm + 3) // 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(cm, pad_k), (n_blk128, cm)],
            output_dtypes=[mx.int8, mx.float32],
        )
        return outs_i8[0], outs_i8[1]

    if m_tot <= 32:
        # Regime 1: Fused 1-SG Split-K W8A16 NAX (`bfloat x int8 -> float`, overflow-proof for FP16/BF16)
        if rot_group is not None and rot_key is not None:
            x_rot = rot_group.get_or_compute(
                rot_key, (out_dtype, "nax_bf16"), lambda: compute_x_rot(x2d, mx.bfloat16)
            )
        else:
            x_rot = compute_x_rot(x2d, mx.bfloat16)
        bm = 16
        ks_tg = 4
        tm = (m_tot + bm - 1) // bm
        p_w8 = pcache.get_or_make(
            mx, ("nax_w8", m_tot, orig_n, pad_k, used_rt), [m_tot, orig_n, pad_k, used_rt]
        )
        return w_nax["w8a16_sk"](
            inputs=[trellis, s_row, x_rot, lut_i8, p_w8],
            template=[
                ("CB_ID", cid),
                ("RATE_X2", rate_x2),
                ("BM", bm),
                ("KS_TG", ks_tg),
                ("OutT", out_dtype),
            ],
            grid=(used_rt * ks_tg * 32, tm, 1),
            threadgroup=(ks_tg * 32, 1, 1),
            output_shapes=[(m_tot, orig_n)],
            output_dtypes=[out_dtype],
        )[0]

    if rot_group is not None and rot_key is not None:
        q_x, s_x = rot_group.get_or_compute(
            rot_key, (out_dtype, "nax_i8"), lambda: _compute_qx_sx(x2d)
        )
    else:
        q_x, s_x = _compute_qx_sx(x2d)

    if m_tot < 256:
        # Regime 2: Fused single-launch B128F/RF INT8 NAX (BM=64, BN=64, NSG=8, 0 MiB transient)
        bm, bn, nsg = 64, 64, 8
        tm = (m_tot + bm - 1) // bm
        tn = (orig_n + bn - 1) // bn
        p_fi8 = pcache.get_or_make(
            mx, ("nax_fi8", m_tot, orig_n, pad_k, used_rt), [m_tot, orig_n, pad_k, used_rt]
        )
        return w_nax["fused_i8"](
            inputs=[trellis, s_row, q_x, s_x, lut_i8, p_fi8],
            template=[
                ("CB_ID", cid),
                ("RATE_X2", rate_x2),
                ("BM", bm),
                ("NSG", nsg),
                ("SWZ", 3),
                ("OutT", out_dtype),
            ],
            grid=(tm * tn * nsg * 32, 1, 1),
            threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(m_tot, orig_n)],
            output_dtypes=[out_dtype],
        )[0]

    # Regime 3: Two-stage dequant_i8 (1 B/weight, bounded N-chunks) + zero-spill single-c0 nax_b128
    row_tile_bytes = 32 * pad_k  # 1 byte/weight for int8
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

    pkg = _pkg()
    y_tiles: list[Any] = []
    for rt0 in range(0, used_rt, max_rt_chunk):
        rt_cnt = min(max_rt_chunk, used_rt - rt0)
        row0 = rt0 * 32
        out_rows = min(rt_cnt * 32, orig_n - row0)
        p_dq = pcache.get_or_make(
            mx, ("nax_dqi8", rt0, rt_cnt, pad_k, orig_n), [rt0, rt_cnt, pad_k, orig_n]
        )
        w_i8 = w_nax["dequant_i8"](
            inputs=[trellis, lut_i8, p_dq],
            template=[("CB_ID", cid), ("RATE_X2", rate_x2)],
            grid=(rt_cnt * 128, n_blk128, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(out_rows, pad_k)],
            output_dtypes=[mx.int8],
        )[0]
        tm128 = (m_tot + 127) // 128
        tn128 = (out_rows + 127) // 128
        if tm128 * tn128 >= 64:
            bm, bn, nsg = 128, 128, 8
        else:
            bm, bn, nsg = 64, 64, 8
        tm = (m_tot + bm - 1) // bm
        tn = (out_rows + bn - 1) // bn
        p_gm = pcache.get_or_make(
            mx, ("nax_gm", m_tot, out_rows, pad_k, row0), [m_tot, out_rows, pad_k, row0]
        )
        y_t = nax_kernels["nax_b128"](
            inputs=[q_x, s_x, w_i8, s_row, p_gm],
            template=[
                ("BM", bm),
                ("BN", bn),
                ("NSG", nsg),
                ("SWZ", 3),
                ("ORDER2D", 1),
                ("OutT", out_dtype),
            ],
            grid=(tm * tn * nsg * 32, 1, 1),
            threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(m_tot, out_rows)],
            output_dtypes=[out_dtype],
        )[0]
        y_tiles.append(y_t)
        if do_stream_giant and len(y_tiles) >= 2:
            pkg._try_eval_stream_tile(mx, y_tiles[-2], async_mode=False)
    if do_stream_giant and len(y_tiles) >= 1:
        pkg._try_eval_stream_tile(mx, y_tiles[-1], async_mode=False)
    return y_tiles[0] if len(y_tiles) == 1 else mx.concatenate(y_tiles, axis=-1)
