# SPDX-License-Identifier: Apache-2.0
"""utq.encode.math_ops — GPU-Vectorized Orthonormal H128, Rademacher signs, Block-8 LDLQ & Quantization."""
from __future__ import annotations

import array
import math
import sys
import threading
from dataclasses import dataclass
from typing import Any

from .._core.env import env_bool
from ..pack import CB_SPECS, UTQ_SCALE_FACTOR, build_signed_i8_lut, verify_lut_hashes
from ._expert import expert_factors
from ._determinism import (
    deterministic_encode_context,
    fixed_order_mean,
    fixed_order_sum,
    resolve_encoder_cb_and_scale,
)

_CHOLESKY_WARMED: set[str] = set()
_CHOLESKY_LOCK = threading.Lock()


def _ensure_linalg_warm(device: Any) -> None:
    """Serialize first cuSOLVER/linalg call per CUDA device to avoid PyTorch lazy-wrapper races."""
    import torch

    dkey = str(device)
    if dkey in _CHOLESKY_WARMED or not dkey.startswith("cuda"):
        return
    with _CHOLESKY_LOCK:
        if dkey in _CHOLESKY_WARMED:
            return
        eye = torch.eye(8, dtype=torch.float64, device=device)
        c_w, _ = torch.linalg.cholesky_ex(eye)
        _ = torch.linalg.solve_triangular(c_w, eye, upper=False, left=False)
        del eye, c_w
        _CHOLESKY_WARMED.add(dkey)


HAD128_INV = 1.0 / math.sqrt(128.0)


def pad_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def make_hadamard_128(device: Any, dtype: Any = None) -> Any:
    """Build exact orthonormal 128x128 Sylvester Hadamard matrix matching CUDA/Metal FWHT-128."""
    import torch

    H = torch.tensor([[1.0]], dtype=torch.float64, device="cpu")
    for _ in range(7):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H * HAD128_INV
    return H.to(dtype=dtype or torch.float32, device=device)


def apply_su_h128_lastdim(x: Any, su_f32: Any, H128: Any, *, deterministic: bool = False) -> Any:
    """Apply `x -> (x * su_f32) @ blkdiag(H128)` along last dimension `K` (multiple of 128)."""
    import torch

    orig_shape = x.shape
    K = orig_shape[-1]
    if K % 128 != 0:
        raise ValueError(f"K={K} must be multiple of 128")
    with deterministic_encode_context(deterministic):
        xs = (x * su_f32).reshape(-1, K // 128, 128)
        xr = torch.matmul(xs, H128.to(dtype=xs.dtype))
        return xr.reshape(orig_shape)


def rotate_hessian_su_h128(H: Any, su_f32: Any, H128: Any, *, deterministic: bool = False) -> Any:
    """Transform Hessian `H [..., K, K]` -> `H_rot = (S H128)^T H (S H128)` in FP64."""
    import torch

    K = H.shape[-1]
    if K % 128 != 0:
        raise ValueError(f"K={K} must be multiple of 128")
    with deterministic_encode_context(deterministic):
        nb = K // 128
        h64 = H.to(torch.float64)
        s64 = su_f32.to(torch.float64)
        h64 = h64 * s64.unsqueeze(-1) * s64.unsqueeze(-2)
        h128_64 = H128.to(torch.float64)
        lead = h64.shape[:-2]
        blk = h64.reshape(*lead, nb, 128, nb, 128)
        blk = torch.einsum("ab,...nbcd->...nacd", h128_64, blk)
        blk = torch.einsum("...abnc,cd->...abnd", blk, h128_64)
        out = blk.reshape(*lead, K, K)
        return 0.5 * (out + out.transpose(-1, -2))


def compute_heff_shrinkage(
    H_raw: Any, hits: Any, shrink_alpha: float = 200.0, *, deterministic: bool = False,
    chunk_experts: int = 1, inplace: bool = False,
) -> Any:
    """Pool once in the original reduction order, then shrink independent expert slices in FP64."""
    import torch

    E, K, _ = H_raw.shape
    with deterministic_encode_context(deterministic):
        h64 = H_raw.to(torch.float64)
        hits64 = hits.to(device=h64.device, dtype=torch.float64)
        tot_hits = fixed_order_sum(hits64) if deterministic else float(hits64.sum().item())
        h_sum = fixed_order_sum(h64, dim=0) if deterministic else h64.sum(dim=0)
        prior = shrink_alpha * (h_sum / max(tot_hits, 1.0))
        denom = (hits64 + shrink_alpha).clamp_min(1.0).view(E, 1, 1)
        # Only callers owning the raw accumulator may recycle its storage.
        H_eff = h64 if inplace or h64 is not H_raw else torch.empty_like(h64)
        if chunk_experts <= 0:
            raise ValueError("chunk_experts must be positive")
        for start in range(0, E, chunk_experts):
            sl = slice(start, start + chunk_experts)
            part = (h64[sl] + prior) / denom[sl]
            torch.add(part, part.transpose(-1, -2), out=H_eff[sl])
            H_eff[sl].mul_(0.5)
            del part
        diag = H_eff.diagonal(dim1=-2, dim2=-1)
        tr_mean = fixed_order_mean(diag, dim=-1) if deterministic else diag.mean(dim=-1)
        dead = tr_mean <= 0.0
        if bool(dead.any().item()):
            H_eff[dead] = torch.eye(K, dtype=torch.float64, device=h64.device)
        return H_eff


def compute_ldlq_factor_fp64(
    H_rot: Any, damp: float = 1e-3, block_size: int = 8, *, deterministic: bool = False
) -> Any:
    """Compute exact block-B (or scalar B=1) reverse-column LDLQ feedback `L_ldlq [..., K, K]` in FP32.

    Given `H_rot = C @ C^T` (lower-triangular Cholesky):
      - `block_size == 1`: scalar `L_unit = C @ diag(C)^-1`, `L_ldlq = tril(L_unit - I, -1)`
      - `block_size == 8`: exact QuIP# block-8 LDL `L_blk = C @ blkdiag(C_bb)^-1`
        matching our 8-column joint Viterbi tile update in `utq_trellis_enc.cu`.
    """
    import torch

    _ensure_linalg_warm(H_rot.device)
    K = H_rot.shape[-1]
    if block_size not in (1, 8) or (K % block_size != 0):
        raise ValueError(f"block_size={block_size} invalid for K={K}")

    with deterministic_encode_context(deterministic):
        H64 = 0.5 * (H_rot.to(torch.float64) + H_rot.to(torch.float64).transpose(-1, -2))
        h_diag = H64.diagonal(dim1=-2, dim2=-1)
        diag_raw = fixed_order_mean(h_diag, dim=-1, keepdim=True) if deterministic else h_diag.mean(dim=-1, keepdim=True)
        diag_mean = diag_raw.clamp_min(1e-12)

        C = None
        used_scale = 1.0
        for scale in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0):
            d_amt = damp * scale
            H_d = H64.clone()
            H_d.diagonal(dim1=-2, dim2=-1).add_(d_amt * diag_mean)
            C_try, info = torch.linalg.cholesky_ex(H_d)
            del H_d
            if int(info.max().item()) == 0:
                C = C_try
                used_scale = scale
                break
            del C_try
        del H64
        if C is None:
            raise RuntimeError("Cholesky factorization failed even at 1000x damping")
        if used_scale > 1.0:
            print(
                f"utq: note: Cholesky damping escalated to {used_scale:.0f}x (damp={damp * used_scale:.2e}, K={K})",
                file=sys.stderr,
                flush=True,
            )

        if block_size == 1:
            d_diag = C.diagonal(dim1=-2, dim2=-1).unsqueeze(-2).clamp_min(1e-12)
            C.div_(d_diag)
            C.diagonal(dim1=-2, dim2=-1).sub_(1.0)
            L_ldlq = C.tril_(diagonal=-1).to(torch.float32).contiguous()
            del C
            return L_ldlq

        # Exact block-8 LDL: solve X_b @ C_bb = C[:, 8b:8b+8] for all blocks b in parallel.
        n_blk = K // block_size
        lead = C.shape[:-2]
        C_cols = C.reshape(*lead, K, n_blk, block_size).transpose(-3, -2).contiguous()
        C_grid = C.reshape(*lead, n_blk, block_size, n_blk, block_size)
        C_bb = C_grid.diagonal(dim1=-4, dim2=-2).movedim(-1, -3).contiguous()
        del C_grid, C
        L_cols = torch.linalg.solve_triangular(C_bb, C_cols, upper=False, left=False)
        del C_bb, C_cols
        L_blk = L_cols.transpose(-3, -2).reshape(*lead, K, K).contiguous()
        del L_cols

        row_blk = torch.arange(K, device=L_blk.device) // block_size
        not_strict_lower_blk = row_blk.unsqueeze(1) <= row_blk.unsqueeze(0)
        L_blk.masked_fill_(not_strict_lower_blk, 0.0)
        del not_strict_lower_blk
        L_ldlq = L_blk.to(torch.float32).contiguous()
        del L_blk
        return L_ldlq


def make_rademacher_su(K: int, seed: int, device: Any) -> Any:
    """Deterministic +/-1.0 FP32 Rademacher sign vector `[K]` on GPU."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    bits = torch.randint(0, 2, (K,), generator=g, dtype=torch.int8)
    su = torch.where(bits == 1, -1.0, 1.0).to(dtype=torch.float32, device=device)
    return su.contiguous()


def build_pos_lut_gpu(cb_id: int, cb_scale: float, device: Any) -> tuple[Any, float]:
    """Return GPU FP32 positive magnitude LUT `[half]` scaled by `cb_scale / rms(m_i8)` and `rms`."""
    import torch

    raw, rms = build_signed_i8_lut(cb_id)
    _, half, _ = CB_SPECS[cb_id]
    signed = array.array("b")
    signed.frombytes(raw)
    pos = [float(signed[j]) * (cb_scale / rms) for j in range(half)]
    return torch.tensor(pos, dtype=torch.float32, device=device).contiguous(), rms


@dataclass(frozen=True)
class PrecomputedRotation:
    """Precomputed `(H128, H_rot, d_L)` reused across bitrates without recomputing Cholesky/LDLQ."""

    H128: Any
    H_rot: Any | None
    d_L: Any | None


@dataclass
class QuantizedTensorResult:
    trellis_i32: Any     # CPU int32 tensor (raw U32 bits) [E, N/32, K/8, 4*bpw_x2] or [N/32, K/8, 4*bpw_x2]
    s_row_eff_f32: Any   # CPU float32 tensor [E, N] or [N] (2^-7 folded!)
    su_i32: Any          # CPU int32 tensor (raw U32 bits) [K/32]
    orig_shape: list[int]
    padded_shape: list[int]
    rate_x2: int
    cb_id: int
    snr_db: float
    h_err_pct: float
    tb_closed: int
    tb_fallback: int
    Wq_orig: Any | None = None
    expert_h_err: list[float] | None = None


def _quantize_block_exact(
    *,
    enc: Any,
    w_rot: Any,
    expert_h_err: list[float] | None = None,
    valid_rows: int,
    pad_N: int,
    su_dev: Any,
    H128: Any,
    d_L: Any | None,
    shared_H: bool,
    H_rot: Any | None,
    H_rot_is_per_expert: bool,
    d_lut_pos: Any,
    cid: int,
    rate_x2: int,
    warm_steps: int,
    srow_fold: float,
    orig_K: int,
    return_wq: bool,
    dev: Any,
    row_swt_blk: Any | None = None,
    scale_refit: bool | None = None,
    deterministic: bool = False,
) -> tuple[Any, Any, int, int, float, float, float, float, Any | None]:
    """Run exact float-order RMS normalize -> Viterbi LDLQ -> optional FP64 s* scale refit -> metrics."""
    import torch

    msq = fixed_order_mean(w_rot * w_rot, dim=-1, keepdim=True) if deterministic else torch.mean(w_rot * w_rot, dim=-1, keepdim=True)
    row_rms = torch.sqrt(msq.clamp_min(1e-16))
    if pad_N != valid_rows:
        row_rms[:, valid_rows:, :] = 1.0
    w_unit = (w_rot / row_rms).contiguous()
    if pad_N != valid_rows:
        w_unit[:, valid_rows:, :] = 0.0

    if row_swt_blk is not None:
        d_Wq_unit, d_words, closed, fb = enc.quantize_device_ldlq(
            w_unit, d_L, shared_H, d_lut_pos, cid, rate_x2,
            warm_steps=warm_steps, collect_stats=True, row_swt=row_swt_blk,
        )
    else:
        d_Wq_unit, d_words, closed, fb = enc.quantize_device_ldlq(
            w_unit, d_L, shared_H, d_lut_pos, cid, rate_x2, warm_steps=warm_steps, collect_stats=True
        )

    eff_scale = row_rms
    do_refit = env_bool("UTQ_SCALE_REFIT", True) if scale_refit is None else bool(scale_refit)
    use_cpu_f64 = deterministic or getattr(dev, "type", "") == "mps"
    if do_refit and H_rot is not None:
        rdev = "cpu" if use_cpu_f64 else dev
        u64 = d_Wq_unit[:, :valid_rows, :].to(device=rdev, dtype=torch.float64)
        w64 = w_rot[:, :valid_rows, :].to(device=rdev, dtype=torch.float64)
        h64 = H_rot if (not use_cpu_f64 and H_rot.device == dev and H_rot.dtype == torch.float64) else H_rot.to(device=rdev, dtype=torch.float64)
        fb_s = row_rms[:, :valid_rows, 0].to(device=rdev, dtype=torch.float64)
        uh = torch.bmm(u64, h64) if H_rot_is_per_expert else (u64 @ h64)
        num, den = (uh * w64).sum(dim=-1), (uh * u64).sum(dim=-1)
        u_norm2, w_norm2, w_u = (u64 * u64).sum(dim=-1), (w64 * w64).sum(dim=-1), (w64 * u64).sum(dim=-1)
        h_diag_mean = h64.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(0.0)
        den_floor = 1e-8 * u_norm2 * h_diag_mean + 1e-24
        s_try = num / den.clamp_min(1e-24)
        alpha = s_try / fb_s.clamp_min(1e-12)
        mse_orig = (w_norm2 - 2.0 * fb_s * w_u + (fb_s * fb_s) * u_norm2).clamp_min(1e-24)
        mse_opt = (w_norm2 - 2.0 * s_try * w_u + (s_try * s_try) * u_norm2).clamp_min(0.0)
        valid = (den > den_floor) & (num > 0.0) & torch.isfinite(s_try) & (alpha >= 0.5) & (alpha <= 2.0) & (mse_opt <= 1.5 * mse_orig)
        s_opt_f32 = torch.where(valid, s_try, fb_s).to(dtype=torch.float32).to(device=dev)
        folded = s_opt_f32 * srow_fold
        ok_f32 = torch.isfinite(s_opt_f32) & (s_opt_f32 > 0.0) & torch.isfinite(folded) & (folded > 0.0)
        eff_scale = row_rms.clone()
        eff_scale[:, :valid_rows, 0] = torch.where(ok_f32, s_opt_f32, row_rms[:, :valid_rows, 0])
        if h64 is not H_rot:
            del h64
        del u64, w64, uh, num, den, u_norm2, w_norm2, w_u, h_diag_mean, den_floor
        del s_try, alpha, mse_orig, mse_opt, valid, fb_s, s_opt_f32, folded, ok_f32

    s_row_eff = eff_scale.squeeze(-1) * srow_fold
    if pad_N != valid_rows:
        s_row_eff[:, valid_rows:] = 0.0

    words_cpu = d_words.cpu()
    srow_cpu = s_row_eff.cpu()

    w_rec_rot = d_Wq_unit * eff_scale
    if use_cpu_f64:
        diff_rot = (w_rot[:, :valid_rows, :] - w_rec_rot[:, :valid_rows, :]).to(device="cpu").to(torch.float64)
        w_ref_rot = w_rot[:, :valid_rows, :].to(device="cpu").to(torch.float64)
    else:
        diff_rot = (w_rot[:, :valid_rows, :] - w_rec_rot[:, :valid_rows, :]).to(torch.float64)
        w_ref_rot = w_rot[:, :valid_rows, :].to(torch.float64)
    sse = float((diff_rot * diff_rot).sum().item())
    ssw = float((w_ref_rot * w_ref_rot).sum().item())

    herr_num = 0.0
    herr_den = 0.0
    if H_rot is not None:
        if use_cpu_f64:
            h_eval = H_rot.to(device="cpu").to(torch.float64)
        elif H_rot.device == dev and H_rot.dtype == torch.float64:
            h_eval = H_rot
        else:
            h_eval = H_rot.to(device=dev, dtype=torch.float64)
        # Reduce the existing quadratic forms over rows and columns only.
        # Transfer two scalars per expert together, without a second decode or GEMM.
        num = ((diff_rot @ h_eval) * diff_rot).sum(dim=(-2, -1))
        den = ((w_ref_rot @ h_eval) * w_ref_rot).sum(dim=(-2, -1))
        nums, dens = torch.stack((num, den)).tolist()
        herr_num, herr_den = sum(nums), sum(dens)
        if expert_h_err is not None:
            expert_h_err.extend(max(0.0, n / max(d, 1e-12)) for n, d in zip(nums, dens))
        if h_eval is not H_rot:
            del h_eval

    wq_cpu = None
    if return_wq:
        w_rec_orig = apply_su_h128_lastdim(w_rec_rot, torch.ones_like(su_dev), H128, deterministic=deterministic) * su_dev
        wq_cpu = w_rec_orig[:, :valid_rows, :orig_K].cpu()
        del w_rec_orig

    del w_rot, row_rms, w_unit, d_Wq_unit, d_words, s_row_eff, w_rec_rot, diff_rot, w_ref_rot
    return words_cpu, srow_cpu, closed, fb, sse, ssw, herr_num, herr_den, wq_cpu


def quantize_weight_utq(
    enc: Any,
    W: Any,
    H: Any | None,
    su_f32: Any,
    rate_x2: int,
    cb_id: int | None = None,
    cb_scale: float | None = None,
    damp: float = 1e-3,
    block_ldl: int = 8,
    shared_H: bool = True,
    chunk_experts: int = 32,
    warm_steps: int = 64,
    return_wq: bool = False,
    *,
    row_chunk: int | None = None,
    precomputed: PrecomputedRotation | None = None,
    row_swt: Any | None = None,
    scale_refit: bool | None = None,
    deterministic: bool = False,
) -> QuantizedTensorResult:
    """Quantize a Dense `[N, K]` or MoE `[E, N, K]` weight tensor to frozen `utq.v1` on GPU.

    Optional `row_chunk` (positive multiple of 32) chunks large 2D matrices along rows while staying
    bit-exact with single-shot encoding. Optional `precomputed` reuses `(H128, H_rot, d_L)` across
    multiple tiers of a dense or expert group. Optional `row_swt` supplies unit-space
    per-row Viterbi sqrt-weights (`[N]` or `[E, N]`); `None` preserves exact unweighted encoding.
    """
    import torch

    verify_lut_hashes()
    is_dense = W.ndim == 2
    W3 = W.unsqueeze(0) if is_dense else W
    if W3.ndim != 3:
        raise ValueError(f"Expected 2D or 3D weight, got {tuple(W.shape)}")
    if row_chunk is not None and (row_chunk <= 0 or (row_chunk % 32) != 0):
        raise ValueError(f"row_chunk must be a positive multiple of 32, got {row_chunk}")

    enc_dev = getattr(enc, "torch_device", None)
    dev = torch.device(enc_dev) if enc_dev is not None else torch.device(f"cuda:{enc.device_id}")
    E, orig_N, orig_K = int(W3.shape[0]), int(W3.shape[1]), int(W3.shape[2])
    pad_N = pad_up(orig_N, 32)
    pad_K = pad_up(orig_K, 128)

    row_swt_3d: Any | None = None
    if row_swt is not None:
        rs = row_swt.unsqueeze(0) if row_swt.ndim == 1 else row_swt
        if rs.ndim != 2 or int(rs.shape[0]) != E or int(rs.shape[1]) not in (orig_N, pad_N):
            raise ValueError(f"Expected row_swt shape ({E}, {orig_N}) or ({E}, {pad_N}), got {tuple(row_swt.shape)}")
        if not bool(torch.isfinite(rs).all().item()) or bool((rs < 0.0).any().item()):
            raise ValueError("row_swt must contain finite non-negative values")
        if bool((rs[:, :orig_N] <= 0.0).any().item()):
            raise ValueError("row_swt valid rows (0..orig_N-1) must be strictly positive (> 0.0)")
        row_swt_3d = rs.detach()

    cid, sc = resolve_encoder_cb_and_scale(rate_x2, cb_id, cb_scale)
    with deterministic_encode_context(deterministic):
        d_lut_pos, lut_rms = build_pos_lut_gpu(cid, sc, dev)
        srow_fold = float((sc / lut_rms) * UTQ_SCALE_FACTOR)

        H128 = precomputed.H128 if precomputed is not None else make_hadamard_128(dev, dtype=torch.float32)
        su_dev = su_f32.to(device=dev, dtype=torch.float32).contiguous()
        if su_dev.shape != (pad_K,):
            raise ValueError(f"Expected su_f32 shape ({pad_K},), got {tuple(su_dev.shape)}")

        d_L_shared = None
        H_rot_shared = None
        if precomputed is not None:
            d_L_shared = precomputed.d_L
            H_rot_shared = precomputed.H_rot
            shared_H = H_rot_shared is None or H_rot_shared.ndim == 2
        elif H is not None and shared_H:
            H_pad = H.to(device=dev, dtype=torch.float64)
            if pad_K != orig_K:
                hd = H_pad.diagonal(dim1=-2, dim2=-1)
                dm = fixed_order_mean(hd, dim=-1) if deterministic else hd.mean()
                dmean = float(dm.clamp_min(1e-12).item())
                H_full = torch.eye(pad_K, dtype=torch.float64, device=dev) * dmean
                H_full[:orig_K, :orig_K] = H_pad
                H_pad = H_full
            H_rot_shared = rotate_hessian_su_h128(H_pad, su_dev, H128, deterministic=deterministic)
            del H_pad
            d_L_shared = compute_ldlq_factor_fp64(H_rot_shared, damp=damp, block_size=block_ldl, deterministic=deterministic)

        nwords = 4 * rate_x2
        words_cpu = torch.empty((E, pad_N // 32, pad_K // 8, nwords), dtype=torch.int32)
        srow_cpu = torch.zeros((E, pad_N), dtype=torch.float32)
        Wq_out_cpu = torch.empty((E, orig_N, orig_K), dtype=torch.float32) if return_wq else None

        sse_tot = ssw_tot = herr_num = herr_den = 0.0
        tot_closed = tot_fb = 0
        expert_h_err = [] if not is_dense and (H is not None or H_rot_shared is not None) else None

        if is_dense and row_chunk is not None and orig_N > row_chunk:
            for r0 in range(0, orig_N, row_chunk):
                r1 = min(r0 + row_chunk, orig_N)
                valid_rows = r1 - r0
                chunk_pad_N = pad_up(valid_rows, 32)
                rt0 = r0 // 32
                rt1 = rt0 + (chunk_pad_N // 32)

                w_blk = W[r0:r1].to(device=dev, dtype=torch.float32)
                if chunk_pad_N != valid_rows or pad_K != orig_K:
                    w_pad = torch.zeros((1, chunk_pad_N, pad_K), dtype=torch.float32, device=dev)
                    w_pad[0, :valid_rows, :orig_K] = w_blk
                else:
                    w_pad = w_blk.unsqueeze(0)
                del w_blk

                w_rot = apply_su_h128_lastdim(w_pad, su_dev, H128, deterministic=deterministic)
                del w_pad

                swt_blk = None
                if row_swt_3d is not None:
                    swt_blk = torch.zeros((1, chunk_pad_N), dtype=torch.float32, device=dev)
                    swt_blk[0, :valid_rows] = row_swt_3d[0, r0:r1].to(device=dev, dtype=torch.float32)

                w_out, sr_out, closed, fb, sse, ssw, hn, hd, wq_blk = _quantize_block_exact(
                    enc=enc, w_rot=w_rot, valid_rows=valid_rows, pad_N=chunk_pad_N,
                    su_dev=su_dev, H128=H128, d_L=d_L_shared, shared_H=True,
                    H_rot=H_rot_shared, H_rot_is_per_expert=False, d_lut_pos=d_lut_pos,
                    cid=cid, rate_x2=rate_x2, warm_steps=warm_steps, srow_fold=srow_fold,
                    orig_K=orig_K, return_wq=return_wq, dev=dev, row_swt_blk=swt_blk,
                    scale_refit=scale_refit, deterministic=deterministic,
                )
                del w_rot, swt_blk
                words_cpu[0, rt0:rt1].copy_(w_out[0])
                srow_cpu[0, r0 : r0 + chunk_pad_N].copy_(sr_out[0])
                if return_wq and Wq_out_cpu is not None and wq_blk is not None:
                    Wq_out_cpu[0, r0:r1].copy_(wq_blk[0])
                tot_closed += closed
                tot_fb += fb
                sse_tot += sse
                ssw_tot += ssw
                herr_num += hn
                herr_den += hd
        else:
            step = E if chunk_experts <= 0 else int(chunk_experts)
            has_stream_chunk = hasattr(W3, "load_chunk")
            for e0 in range(0, E, step):
                e1 = min(e0 + step, E)
                ec = e1 - e0
                w_host = W3.load_chunk(e0, e1) if has_stream_chunk else W3[e0:e1]
                w_blk = w_host.to(device=dev, dtype=torch.float32)
                del w_host
                if pad_N != orig_N or pad_K != orig_K:
                    w_pad = torch.zeros((ec, pad_N, pad_K), dtype=torch.float32, device=dev)
                    w_pad[:, :orig_N, :orig_K] = w_blk
                else:
                    w_pad = w_blk
                del w_blk

                d_L_chunk = d_L_shared
                h_rot_chunk = None
                if not shared_H and precomputed is not None:
                    h_rot_chunk = H_rot_shared[e0:e1].to(dev)
                    d_L_chunk = d_L_shared[e0:e1].to(dev)
                elif H is not None and not shared_H:
                    h_rot_chunk, d_L_chunk = expert_factors(
                        H[e0:e1], su_dev, H128, damp, block_ldl, deterministic=deterministic,
                    )

                w_rot = apply_su_h128_lastdim(w_pad, su_dev, H128, deterministic=deterministic)
                del w_pad

                swt_blk = None
                if row_swt_3d is not None:
                    swt_blk = torch.zeros((ec, pad_N), dtype=torch.float32, device=dev)
                    swt_blk[:, :orig_N] = row_swt_3d[e0:e1, :orig_N].to(device=dev, dtype=torch.float32)

                use_per_exp = h_rot_chunk is not None
                w_out, sr_out, closed, fb, sse, ssw, hn, hd, wq_blk = _quantize_block_exact(
                    enc=enc, w_rot=w_rot, valid_rows=orig_N, pad_N=pad_N,
                    su_dev=su_dev, H128=H128, d_L=d_L_chunk, shared_H=shared_H,
                    H_rot=h_rot_chunk if use_per_exp else H_rot_shared,
                    H_rot_is_per_expert=use_per_exp, expert_h_err=expert_h_err, d_lut_pos=d_lut_pos,
                    cid=cid, rate_x2=rate_x2, warm_steps=warm_steps, srow_fold=srow_fold,
                    orig_K=orig_K, return_wq=return_wq, dev=dev, row_swt_blk=swt_blk,
                    scale_refit=scale_refit, deterministic=deterministic,
                )
                del w_rot, swt_blk
                words_cpu[e0:e1].copy_(w_out)
                srow_cpu[e0:e1].copy_(sr_out)
                if return_wq and Wq_out_cpu is not None and wq_blk is not None:
                    Wq_out_cpu[e0:e1].copy_(wq_blk)
                tot_closed += closed
                tot_fb += fb
                sse_tot += sse
                ssw_tot += ssw
                herr_num += hn
                herr_den += hd

                if h_rot_chunk is not None:
                    del h_rot_chunk
                if not shared_H and d_L_chunk is not None:
                    del d_L_chunk

        su_u32_cpu = enc.pack_su_device(su_dev).cpu()
        if precomputed is None:
            if H_rot_shared is not None:
                del H_rot_shared
            if d_L_shared is not None:
                del d_L_shared

    snr_db = 10.0 * math.log10(max(ssw_tot, 1e-30) / max(sse_tot, 1e-30))
    h_err_pct = 100.0 * (herr_num / max(herr_den, 1e-30)) if herr_den > 0.0 else 0.0

    if is_dense:
        words_cpu = words_cpu.squeeze(0)
        srow_cpu = srow_cpu.squeeze(0)
        if Wq_out_cpu is not None:
            Wq_out_cpu = Wq_out_cpu.squeeze(0)

    return QuantizedTensorResult(
        trellis_i32=words_cpu, s_row_eff_f32=srow_cpu, su_i32=su_u32_cpu,
        orig_shape=[orig_N, orig_K] if is_dense else [E, orig_N, orig_K],
        padded_shape=[pad_N, pad_K] if is_dense else [E, pad_N, pad_K],
        rate_x2=rate_x2, cb_id=cid, snr_db=snr_db, h_err_pct=h_err_pct,
        tb_closed=tot_closed, tb_fallback=tot_fb, Wq_orig=Wq_out_cpu, expert_h_err=expert_h_err,
    )
