# SPDX-License-Identifier: Apache-2.0
"""IEEE-754 FP64 QEP target solver and exact cross-Gram / Gram-free scale-refit math."""
from __future__ import annotations

import math
from typing import Any

_CHOLESKY_SCALES: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0)


def _solve_device_for_fp64(dev: Any) -> Any:
    import torch

    return torch.device("cpu") if getattr(dev, "type", "") == "mps" else dev


def _to_solve_f64(t: Any, solve_dev: Any) -> Any:
    import torch

    if getattr(t.device, "type", "") == "mps":
        return t.to(device=solve_dev).to(dtype=torch.float64)
    return t.to(device=solve_dev, dtype=torch.float64)


def _as_solve_f64(val: Any, solve_dev: Any) -> Any:
    import torch

    if torch.is_tensor(val):
        return _to_solve_f64(val.detach(), solve_dev)
    return torch.as_tensor(val, dtype=torch.float64, device=solve_dev).detach()


def _assert_finite(t: Any, label: str) -> None:
    import torch

    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{label} contains non-finite values")


def _hit_shrink_weight(hits: Any | None, n0: float, *, batch_size: int, device: Any) -> Any | None:
    import torch

    if hits is None:
        return None
    h_vec = _as_solve_f64(hits, device).reshape(-1)
    if int(h_vec.numel()) == 1 and batch_size > 1:
        h_vec = h_vec.expand(batch_size)
    if int(h_vec.numel()) != batch_size:
        raise ValueError(f"hits length {int(h_vec.numel())} does not match batch size {batch_size}")
    _assert_finite(h_vec, "hits")
    if float(n0) > 0.0:
        return torch.where(h_vec > 0.0, h_vec / (h_vec + float(n0)), torch.zeros_like(h_vec))
    return torch.where(h_vec > 0.0, torch.ones_like(h_vec), torch.zeros_like(h_vec))


def _check_gram_broadcast(
    w3: Any,
    h_in: Any,
    c_in: Any,
) -> tuple[int, int, int, bool, bool]:
    e_dim, n_rows, k_dim = (int(d) for d in w3.shape)
    if h_in.ndim not in (2, 3) or c_in.ndim not in (2, 3):
        raise ValueError(f"Expected 2D/3D H_tilde and C, got H={tuple(h_in.shape)}, C={tuple(c_in.shape)}")
    h_shared = h_in.ndim == 2 or (int(h_in.shape[0]) == 1 and e_dim > 1)
    c_shared = c_in.ndim == 2 or (int(c_in.shape[0]) == 1 and e_dim > 1)
    h_e = 1 if h_in.ndim == 2 else int(h_in.shape[0])
    c_e = 1 if c_in.ndim == 2 else int(c_in.shape[0])
    if (
        (not h_shared and h_e != e_dim)
        or (not c_shared and c_e != e_dim)
        or tuple(int(d) for d in h_in.shape[-2:]) != (k_dim, k_dim)
        or tuple(int(d) for d in c_in.shape[-2:]) != (k_dim, k_dim)
    ):
        raise ValueError(f"Shape mismatch: W={tuple(w3.shape)}, H_tilde={tuple(h_in.shape)}, C={tuple(c_in.shape)}")
    return e_dim, n_rows, k_dim, h_shared, c_shared


def _select_gram_chunk(mat: Any, e0: int, e1: int, *, solve_dev: Any, is_shared: bool) -> Any:
    if is_shared:
        base = mat.unsqueeze(0) if mat.ndim == 2 else mat[:1]
        return _to_solve_f64(base, solve_dev).expand(e1 - e0, -1, -1)
    return _to_solve_f64(mat[e0:e1], solve_dev)


def solve_cholesky_per_expert_fp64(h_sym: Any, *, lambda_rel: float = 0.05) -> tuple[Any, Any]:
    """Factor batched FP64 `[B, K, K]` matrices with per-expert damping retry (escalating failed slices only)."""
    import torch

    with torch.no_grad():
        if h_sym.ndim != 3 or h_sym.shape[-1] != h_sym.shape[-2]:
            raise ValueError(f"Expected 3D square h_sym [B, K, K], got {tuple(h_sym.shape)}")
        b_dim, k_dim, _ = (int(d) for d in h_sym.shape)
        diag_mean = h_sym.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(1e-12)

        h_damped = h_sym.clone()
        h_damped.diagonal(dim1=-2, dim2=-1).add_(float(lambda_rel) * _CHOLESKY_SCALES[0] * diag_mean)
        chol, info = torch.linalg.cholesky_ex(h_damped)
        del h_damped

        eff_scales = torch.ones((b_dim,), dtype=torch.float64, device=h_sym.device)
        failed = info != 0
        for scale in _CHOLESKY_SCALES[1:]:
            if not bool(failed.any().item()):
                break
            fail_idx = torch.nonzero(failed, as_tuple=False).reshape(-1)
            h_sub = h_sym.index_select(0, fail_idx).clone()
            h_sub.diagonal(dim1=-2, dim2=-1).add_(float(lambda_rel) * scale * diag_mean.index_select(0, fail_idx))
            cand, sub_info = torch.linalg.cholesky_ex(h_sub)
            del h_sub
            ok_mask = sub_info == 0
            if bool(ok_mask.any().item()):
                ok_global = fail_idx[ok_mask]
                chol[ok_global] = cand[ok_mask]
                eff_scales[ok_global] = float(scale)
                failed[ok_global] = False
            del cand, sub_info

        if bool(failed.any().item()):
            n_bad = int(failed.sum().item())
            raise RuntimeError(
                f"QEP Cholesky solve failed for {n_bad}/{b_dim} slice(s) at 1000x damping "
                f"(lambda_rel={lambda_rel}, K={k_dim})"
            )
        return chol, eff_scales


def _finalize_scale_beta(
    beta_safe: Any, *, hits: Any | None, scale_shrink_n0: float, clip_min: float, clip_max: float,
    out_device: Any, squeeze_batch: bool, out_dtype: Any = None,
) -> tuple[Any, float, float, float]:
    import torch

    with torch.no_grad():
        b_size = int(beta_safe.shape[0])
        sw = _hit_shrink_weight(hits, scale_shrink_n0, batch_size=b_size, device=beta_safe.device)
        beta_shrunk = 1.0 + sw.view(b_size, 1) * (beta_safe - 1.0) if sw is not None else beta_safe
        lo, hi = float(clip_min), float(clip_max)
        clipped = (beta_shrunk < lo) | (beta_shrunk > hi)
        beta_clamped = beta_shrunk.clamp(min=lo, max=hi)
        clip_rate = float(clipped.to(torch.float64).mean().item()) if beta_clamped.numel() > 0 else 0.0
        b_min = float(beta_clamped.min().item()) if beta_clamped.numel() > 0 else 1.0
        b_max = float(beta_clamped.max().item()) if beta_clamped.numel() > 0 else 1.0
        out = beta_clamped.detach().to(device=out_device, dtype=out_dtype or torch.float32)
        return (out.squeeze(0) if squeeze_batch else out).contiguous(), clip_rate, b_min, b_max


def _buffers_overlap(a: Any, b: Any) -> bool:
    if int(a.numel()) == 0 or int(b.numel()) == 0 or a.device != b.device:
        return False
    sa, sb = a.untyped_storage(), b.untyped_storage()
    pa, pb = int(sa.data_ptr()), int(sb.data_ptr())
    if pa == 0 or pb == 0:
        return False
    if getattr(a.device, "type", "") == "mps" and pa != pb:
        return False
    ea, eb = int(a.element_size()), int(b.element_size())
    oa, ob = int(a.storage_offset()), int(b.storage_offset())
    lo_a = pa + (oa + sum((int(sz) - 1) * int(st) for sz, st in zip(a.shape, a.stride()) if int(st) < 0)) * ea
    hi_a = pa + (oa + sum((int(sz) - 1) * int(st) for sz, st in zip(a.shape, a.stride()) if int(st) > 0) + 1) * ea
    lo_b = pb + (ob + sum((int(sz) - 1) * int(st) for sz, st in zip(b.shape, b.stride()) if int(st) < 0)) * eb
    hi_b = pb + (ob + sum((int(sz) - 1) * int(st) for sz, st in zip(b.shape, b.stride()) if int(st) > 0) + 1) * eb
    return lo_a < hi_b and lo_b < hi_a


def normalize_and_shrink_gram_and_cross(
    H_raw: Any, C_raw: Any, hits: Any, *,
    shrink_alpha: float = 200.0, shrink_c_to_pool: bool = True, chunk_experts: int = 32, in_place: bool = False,
) -> tuple[Any, Any]:
    """Normalize and shrink raw FP64 `(H_raw, C_raw)` for dense `[K, K]` or MoE `[E, K, K]`."""
    import torch

    with torch.no_grad():
        h_in, c_in = H_raw.detach(), C_raw.detach()
        if h_in.shape != c_in.shape:
            raise ValueError(f"H_raw shape {tuple(h_in.shape)} != C_raw shape {tuple(c_in.shape)}")
        if h_in.ndim not in (2, 3) or h_in.shape[-1] != h_in.shape[-2]:
            raise ValueError(f"Expected square 2D or 3D Gram tensor, got {tuple(h_in.shape)}")
        if in_place and _buffers_overlap(h_in, c_in):
            raise ValueError("in_place=True requires non-overlapping H_raw and C_raw buffers")

        solve_dev = _solve_device_for_fp64(h_in.device)
        k_dim = int(h_in.shape[-1])
        if h_in.ndim == 2:
            if in_place and (
                h_in.dtype != torch.float64 or c_in.dtype != torch.float64
                or h_in.device != solve_dev or c_in.device != solve_dev
            ):
                raise ValueError(
                    "in_place=True requires float64 H_raw and C_raw already resident on the solve device"
                )
            h64 = h_in if in_place else _to_solve_f64(h_in, solve_dev)
            c64 = c_in if in_place else _to_solve_f64(c_in, solve_dev)
            _assert_finite(h64, "H_raw")
            _assert_finite(c64, "C_raw")
            hits_t = _as_solve_f64(hits, solve_dev).reshape(-1)
            _assert_finite(hits_t, "hits")
            if bool((hits_t < 0.0).any().item()):
                raise ValueError("hits must be >= 0")
            denom = max(float(hits_t.sum().item()), 1.0)
            h_tmp = h64 / denom
            h_sym = 0.5 * (h_tmp + h_tmp.transpose(-1, -2))
            if float(h_sym.diagonal().mean().item()) <= 0.0:
                h_sym = torch.eye(k_dim, dtype=torch.float64, device=solve_dev)
            c_div = c64 / denom
            if in_place:
                h_in.copy_(h_sym)
                c_in.copy_(c_div)
                return h_in, c_in
            return h_sym, c_div

        e_dim = int(h_in.shape[0])
        hits64 = _as_solve_f64(hits, solve_dev).reshape(-1)
        if int(hits64.numel()) != e_dim:
            raise ValueError(f"hits length {int(hits64.numel())} != E={e_dim}")
        _assert_finite(hits64, "hits")
        if bool((hits64 < 0.0).any().item()):
            raise ValueError("hits must be >= 0")
        tot_hits = max(float(hits64.sum().item()), 1.0)
        sa = float(shrink_alpha)
        step = e_dim if chunk_experts <= 0 else max(1, int(chunk_experts))
        if in_place and (
            h_in.dtype != torch.float64 or c_in.dtype != torch.float64
            or h_in.device != solve_dev or c_in.device != solve_dev
        ):
            raise ValueError(
                "in_place=True requires float64 H_raw and C_raw already resident on the solve device"
            )

        h_pool = torch.zeros((k_dim, k_dim), dtype=torch.float64, device=solve_dev)
        c_pool = torch.zeros((k_dim, k_dim), dtype=torch.float64, device=solve_dev) if shrink_c_to_pool else None
        for e0 in range(0, e_dim, step):
            e1 = min(e0 + step, e_dim)
            hc = _to_solve_f64(h_in[e0:e1], solve_dev)
            _assert_finite(hc, "H_raw")
            h_pool.add_(hc.sum(dim=0))
            del hc
            if c_pool is not None:
                cc = _to_solve_f64(c_in[e0:e1], solve_dev)
                _assert_finite(cc, "C_raw")
                c_pool.add_(cc.sum(dim=0))
                del cc
        h_pool.div_(tot_hits)
        if c_pool is not None:
            c_pool.div_(tot_hits)

        eye_k = torch.eye(k_dim, dtype=torch.float64, device=solve_dev)
        if in_place:
            h_eff, c_eff = h_in, c_in
        else:
            h_eff = torch.empty((e_dim, k_dim, k_dim), dtype=torch.float64, device=solve_dev)
            c_eff = torch.empty((e_dim, k_dim, k_dim), dtype=torch.float64, device=solve_dev)
        for e0 in range(0, e_dim, step):
            e1 = min(e0 + step, e_dim)
            denom = (hits64[e0:e1] + sa).clamp_min(1.0).view(e1 - e0, 1, 1)
            he_c = (_to_solve_f64(h_in[e0:e1], solve_dev) + sa * h_pool.unsqueeze(0)) / denom
            he_c = 0.5 * (he_c + he_c.transpose(-1, -2))
            dead = he_c.diagonal(dim1=-2, dim2=-1).mean(dim=-1) <= 0.0
            if bool(dead.any().item()):
                he_c[dead] = eye_k
            cc = _to_solve_f64(c_in[e0:e1], solve_dev)
            if not shrink_c_to_pool:
                _assert_finite(cc, "C_raw")
                ce_c = cc / denom
            else:
                assert c_pool is not None
                ce_c = (cc + sa * c_pool.unsqueeze(0)) / denom
            h_eff[e0:e1].copy_(he_c)
            c_eff[e0:e1].copy_(ce_c)
            del he_c, ce_c, dead, cc, denom
        return h_eff, c_eff


def compute_qep_target(
    W: Any, H_tilde: Any, C: Any, *, alpha: float, lambda_rel: float = 0.05, hits: Any | None = None,
    n0: float = 0.0, out_dtype: Any = None, chunk_experts: int = 32, return_damping_stats: bool = False,
    solve_device: Any | None = None, max_step_rel: float | None = None, scale_n0_with_k: bool = False,
) -> Any:
    """Compute exact FP64 QEP target `W_qep = W + gate * alpha * W @ C @ (H_tilde + lam * I)^-1`."""
    import torch

    if max_step_rel is not None and (
        isinstance(max_step_rel, bool) or not math.isfinite(float(max_step_rel)) or float(max_step_rel) <= 0.0
    ):
        raise ValueError(f"max_step_rel must be finite and > 0 (or None), got {max_step_rel!r}")
    with torch.no_grad():
        w_in, h_in, c_in = W.detach(), H_tilde.detach(), C.detach()
        if w_in.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D W, got shape {tuple(w_in.shape)}")
        is_2d = w_in.ndim == 2
        w3 = w_in.unsqueeze(0) if is_2d else w_in
        e_dim, n_rows, k_dim, h_shared, c_shared = _check_gram_broadcast(w3, h_in, c_in)
        eff_n0 = max(float(n0), 8.0 * float(k_dim)) if (scale_n0_with_k and float(n0) > 0.0) else float(n0)

        out_dev = w_in.device
        raw_solve_dev = (
            torch.device(solve_device)
            if solve_device is not None
            else (h_in.device if getattr(h_in.device, "type", "") == "cuda" else out_dev)
        )
        solve_dev = _solve_device_for_fp64(raw_solve_dev)
        tgt_dtype = out_dtype if out_dtype is not None else torch.float32
        alpha_f = float(alpha)
        if not math.isfinite(alpha_f) or alpha_f < 0.0:
            raise ValueError(f"alpha must be finite and >= 0, got {alpha!r}")

        hits_all: Any | None = None
        if hits is not None:
            hits_all = _as_solve_f64(hits, solve_dev).reshape(-1)
            if int(hits_all.numel()) == 1 and e_dim > 1:
                hits_all = hits_all.expand(e_dim)
            if int(hits_all.numel()) != e_dim:
                raise ValueError(f"hits length {int(hits_all.numel())} does not match E={e_dim}")
            _assert_finite(hits_all, "hits")

        step = e_dim if chunk_experts <= 0 else max(1, int(chunk_experts))
        h_nsq, c_nsq, s_nsq, w_nsq, step_rel_max = 0.0, 0.0, 0.0, 0.0, 0.0
        damping_max, damping_sum = 1.0, 0.0
        w_out3 = torch.empty((e_dim, n_rows, k_dim), dtype=tgt_dtype, device=out_dev)

        for e0 in range(0, e_dim, step):
            e1 = min(e0 + step, e_dim)
            ec = e1 - e0
            w_c = _to_solve_f64(w3[e0:e1], solve_dev)
            h_c = _select_gram_chunk(h_in, e0, e1, solve_dev=solve_dev, is_shared=h_shared)
            c_c = _select_gram_chunk(c_in, e0, e1, solve_dev=solve_dev, is_shared=c_shared)
            _assert_finite(w_c, "W")
            _assert_finite(h_c, "H_tilde")
            _assert_finite(c_c, "C")
            h_nsq += float((h_c * h_c).sum().item())
            c_nsq += float((c_c * c_c).sum().item())
            w_nsq += float((w_c * w_c).sum().item())

            if alpha_f == 0.0:
                w_out3[e0:e1] = w3[e0:e1].to(device=out_dev, dtype=tgt_dtype)
                damping_sum += float(ec)
                del w_c, h_c, c_c
                continue

            chol, eff_sc = solve_cholesky_per_expert_fp64(0.5 * (h_c + h_c.transpose(-1, -2)), lambda_rel=lambda_rel)
            damping_max = max(damping_max, float(eff_sc.max().item()))
            damping_sum += float(eff_sc.sum().item())
            rhs = torch.matmul(c_c.transpose(-1, -2), w_c.transpose(-1, -2))
            delta_w = torch.cholesky_solve(rhs, chol, upper=False).transpose(-1, -2)
            del h_c, c_c, chol, eff_sc, rhs

            if hits_all is not None:
                h_slice = hits_all[e0:e1]
                active_mask = (h_slice > 0.0).view(ec, 1, 1)
                gate = _hit_shrink_weight(h_slice, eff_n0, batch_size=ec, device=solve_dev)
                assert gate is not None
                step_c = (gate.view(ec, 1, 1) * alpha_f) * torch.where(active_mask, delta_w, torch.zeros_like(delta_w))
            else:
                active_mask = None
                step_c = alpha_f * delta_w
            w_norm = torch.linalg.vector_norm(w_c.reshape(ec, -1), dim=-1)
            s_norm = torch.linalg.vector_norm(step_c.reshape(ec, -1), dim=-1)
            if max_step_rel is not None:
                cap = ((float(max_step_rel) * w_norm) / s_norm.clamp_min(1e-12)).clamp(max=1.0)
                step_c = step_c * cap.view(ec, 1, 1)
                s_norm = torch.linalg.vector_norm(step_c.reshape(ec, -1), dim=-1)
            w_new = torch.where(active_mask, w_c + step_c, w_c) if active_mask is not None else (w_c + step_c)
            per_e = torch.where(w_norm > 1e-12, s_norm / w_norm.clamp_min(1e-12), torch.zeros_like(w_norm))
            step_rel_max = max(step_rel_max, float(per_e.max().item()))
            s_nsq += float((step_c * step_c).sum().item())
            w_out3[e0:e1] = w_new.to(device=out_dev, dtype=tgt_dtype)
            del w_c, delta_w, step_c, w_new, w_norm, s_norm, per_e

        c_over_h = math.sqrt(c_nsq) / max(math.sqrt(h_nsq), 1e-12)
        step_rel = 0.0 if alpha_f == 0.0 else (math.sqrt(s_nsq) / max(math.sqrt(w_nsq), 1e-12))
        w_out = (w_out3.squeeze(0) if is_2d else w_out3).contiguous()
        if return_damping_stats:
            return w_out, step_rel, c_over_h, {
                "max_damping_scale": damping_max,
                "mean_damping_scale": damping_sum / max(e_dim, 1),
                "qep_step_rel_max": step_rel_max,
            }
        return w_out, step_rel, c_over_h


def compute_cross_gram_scale_beta(
    W_ref: Any, W_q: Any, H_tilde: Any, C: Any | None, *, hits: Any | None = None,
    scale_shrink_n0: float = 50.0, clip_min: float = 0.5, clip_max: float = 2.0,
    out_dtype: Any = None, chunk_experts: int = 32, solve_device: Any | None = None,
    max_mse_ratio: float | None = None, return_reject_rate: bool = False,
) -> tuple[Any, ...]:
    """Compute exact row scale multiplier `beta_i` minimizing `||X w_ref_i^T - beta_i X_tilde w_q_i^T||_2^2`.

    When `return_reject_rate=True`, the returned rejection fraction includes all invalid rows
    (non-finite, non-positive, floor-rejected, clipped, or `max_mse_ratio`-rejected) before hit shrinkage.
    """
    import torch

    if max_mse_ratio is not None and (
        isinstance(max_mse_ratio, bool)
        or not math.isfinite(float(max_mse_ratio))
        or float(max_mse_ratio) < 1.0
    ):
        raise ValueError(f"max_mse_ratio must be finite and >= 1.0, got {max_mse_ratio!r}")

    with torch.no_grad():
        wr_in, wq_in = W_ref.detach(), W_q.detach()
        h_in = H_tilde.detach()
        c_in = C.detach() if C is not None else None
        if wr_in.shape != wq_in.shape or wr_in.ndim not in (2, 3):
            raise ValueError(
                f"Expected matching 2D/3D weights, got W_ref={tuple(wr_in.shape)}, W_q={tuple(wq_in.shape)}"
            )
        is_2d = wr_in.ndim == 2
        out_dev = wq_in.device
        raw_solve_dev = (
            torch.device(solve_device)
            if solve_device is not None
            else (h_in.device if getattr(h_in.device, "type", "") == "cuda" else out_dev)
        )
        solve_dev = _solve_device_for_fp64(raw_solve_dev)
        wr3 = wr_in.unsqueeze(0) if is_2d else wr_in
        wq3 = wq_in.unsqueeze(0) if is_2d else wq_in
        e_dim, n_rows, _k_dim, h_shared, c_shared = _check_gram_broadcast(
            wr3, h_in, h_in if c_in is None else c_in
        )

        step = e_dim if chunk_experts <= 0 else max(1, int(chunk_experts))
        beta_safe = torch.empty((e_dim, n_rows), dtype=torch.float64, device=solve_dev)
        rej_cnt = 0
        for e0 in range(0, e_dim, step):
            e1 = min(e0 + step, e_dim)
            wr_c = _to_solve_f64(wr3[e0:e1], solve_dev)
            wq_c = _to_solve_f64(wq3[e0:e1], solve_dev)
            h_c = _select_gram_chunk(h_in, e0, e1, solve_dev=solve_dev, is_shared=h_shared)
            if c_in is None:
                c_c = None
                g_mat = h_c
            else:
                c_c = _select_gram_chunk(c_in, e0, e1, solve_dev=solve_dev, is_shared=c_shared)
                g_mat = h_c + c_c.transpose(-1, -2)
            num = (torch.bmm(wq_c, g_mat) * wr_c).sum(dim=-1)
            den = (torch.bmm(wq_c, h_c) * wq_c).sum(dim=-1)
            wq_norm2 = (wq_c * wq_c).sum(dim=-1)
            h_diag_mean = h_c.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(0.0)
            den_floor = 1e-8 * wq_norm2 * h_diag_mean + 1e-24
            beta_raw = num / den.clamp_min(1e-24)
            valid = (den > den_floor) & (num > 0.0) & torch.isfinite(beta_raw) & (beta_raw > 0.0)
            if max_mse_ratio is not None:
                diff_c = wr_c - wq_c
                mse_orig = (diff_c * diff_c).sum(dim=-1).clamp_min(1e-24)
                diff_wq = (diff_c * wq_c).sum(dim=-1)
                db = beta_raw - 1.0
                mse_opt = (mse_orig - 2.0 * db * diff_wq + (db * db) * wq_norm2).clamp_min(0.0)
                valid = (
                    valid & (beta_raw >= float(clip_min)) & (beta_raw <= float(clip_max))
                    & (mse_opt <= float(max_mse_ratio) * mse_orig)
                )
                del diff_c, mse_orig, diff_wq, db, mse_opt
            if return_reject_rate:
                rej_cnt += int((~valid).sum().item())
            beta_safe[e0:e1] = torch.where(valid, beta_raw, torch.ones_like(beta_raw))
            del wr_c, wq_c, h_c, c_c, g_mat, num, den, wq_norm2, h_diag_mean, den_floor, beta_raw, valid

        beta_out, cr, b_min, b_max = _finalize_scale_beta(
            beta_safe, hits=hits, scale_shrink_n0=scale_shrink_n0,
            clip_min=clip_min, clip_max=clip_max, out_device=out_dev, squeeze_batch=is_2d, out_dtype=out_dtype,
        )
        if return_reject_rate:
            tot = max(e_dim * n_rows, 1)
            return beta_out, cr, b_min, b_max, float(rej_cnt) / float(tot)
        return beta_out, cr, b_min, b_max


def compute_gram_free_scale_beta(
    a_num: Any,
    b_den: Any,
    *,
    weight_norm2: Any | None = None,
    mean_diag_h: Any | None = None,
    hits: Any | None = None,
    scale_shrink_n0: float = 50.0,
    clip_min: float = 0.5,
    clip_max: float = 2.0,
    out_dtype: Any = None,
) -> tuple[Any, float, float, float]:
    """Compute exact Gram-free row scale multiplier `beta_i = sum_t(y_q * y_ref) / sum_t(y_q^2)` in FP64."""
    import torch

    with torch.no_grad():
        a_in, b_in = a_num.detach(), b_den.detach()
        if a_in.shape != b_in.shape or a_in.ndim not in (1, 2):
            raise ValueError(
                f"Expected matching 1D/2D reductions, got a_num={tuple(a_in.shape)}, b_den={tuple(b_in.shape)}"
            )
        if (weight_norm2 is None) != (mean_diag_h is None):
            raise ValueError("weight_norm2 and mean_diag_h must either both be provided or both be None")
        is_1d = a_in.ndim == 1
        out_dev = a_in.device
        solve_dev = _solve_device_for_fp64(out_dev)
        an = _to_solve_f64(a_in.unsqueeze(0) if is_1d else a_in, solve_dev)
        bd = _to_solve_f64(b_in.unsqueeze(0) if is_1d else b_in, solve_dev)
        b_size, n_rows = int(an.shape[0]), int(an.shape[1])

        if weight_norm2 is not None and mean_diag_h is not None:
            wn_raw = _as_solve_f64(weight_norm2, solve_dev)
            wn2 = wn_raw.unsqueeze(0) if (is_1d and wn_raw.ndim == 1) else wn_raw
            if tuple(int(d) for d in wn2.shape) != (b_size, n_rows):
                raise ValueError(f"weight_norm2 shape {tuple(wn2.shape)} != expected {(b_size, n_rows)}")
            md_raw = _as_solve_f64(mean_diag_h, solve_dev).reshape(-1)
            if int(md_raw.numel()) == 1 and b_size > 1:
                md_raw = md_raw.expand(b_size)
            if int(md_raw.numel()) != b_size:
                raise ValueError(f"mean_diag_h length {int(md_raw.numel())} != batch size {b_size}")
            den_floor: Any = 1e-8 * wn2.clamp_min(0.0) * md_raw.clamp_min(0.0).view(b_size, 1) + 1e-24
        else:
            den_floor = 1e-24

        beta_raw = an / bd.clamp_min(1e-24)
        valid = (
            (bd > den_floor) & (an > 0.0) & torch.isfinite(an)
            & torch.isfinite(bd) & torch.isfinite(beta_raw) & (beta_raw > 0.0)
        )
        beta_safe = torch.where(valid, beta_raw, torch.ones_like(beta_raw))
        return _finalize_scale_beta(
            beta_safe, hits=hits, scale_shrink_n0=scale_shrink_n0,
            clip_min=clip_min, clip_max=clip_max, out_device=out_dev, squeeze_batch=is_1d, out_dtype=out_dtype,
        )


def apply_scale_beta_to_result(res: Any, beta: Any) -> Any:
    """Multiply valid rows (`:orig_N`) of `res.s_row_eff_f32` (and `res.Wq_orig` if present) by `beta`."""
    import torch

    with torch.no_grad():
        orig_shape = [int(d) for d in res.orig_shape]
        if len(orig_shape) not in (2, 3):
            raise ValueError(f"Unsupported orig_shape={orig_shape}")
        orig_n = orig_shape[-2]
        expected_beta_shape = (orig_n,) if len(orig_shape) == 2 else (orig_shape[0], orig_n)
        b_f32 = torch.as_tensor(beta, dtype=torch.float32, device=res.s_row_eff_f32.device).detach()
        if tuple(int(d) for d in b_f32.shape) != expected_beta_shape:
            raise ValueError(f"beta shape {tuple(b_f32.shape)} != expected {expected_beta_shape}")
        if not bool(torch.isfinite(b_f32).all().item()) or bool((b_f32 <= 0.0).any().item()):
            raise ValueError("beta must contain strictly positive finite values")

        new_scales = res.s_row_eff_f32.detach().clone()
        if len(orig_shape) == 2:
            new_scales[:orig_n].mul_(b_f32)
            if int(new_scales.shape[0]) > orig_n:
                new_scales[orig_n:].zero_()
        else:
            new_scales[:, :orig_n].mul_(b_f32)
            if int(new_scales.shape[1]) > orig_n:
                new_scales[:, orig_n:].zero_()
        res.s_row_eff_f32 = new_scales
        if res.Wq_orig is not None:
            res.Wq_orig = (
                res.Wq_orig.detach() * b_f32.to(device=res.Wq_orig.device, dtype=res.Wq_orig.dtype).unsqueeze(-1)
            ).contiguous()
        res.snr_db, res.h_err_pct = math.nan, math.nan
        return res


def compute_post_act_up_beta(
    act_clean: Any, act_quant: Any, *, moe_act_mode: int = 0, hits: Any | None = None,
    scale_shrink_n0: float = 0.0, clip_min: float = 0.5, clip_max: float = 2.0, out_dtype: Any = None,
) -> tuple[Any, float, float, float]:
    """Compute post-activation `up_proj` scale `beta` reducing ONLY `dim=-2` (`[T, I]->[I]`, `[E, T, I]->[E, I]`)."""
    import torch

    with torch.no_grad():
        if int(moe_act_mode) != 0:
            raise ValueError(
                f"post_act_up_refit requires plain unclamped SwiGLU (moe_act_mode == 0), got {moe_act_mode}"
            )
        ac_in, aq_in = act_clean.detach(), act_quant.detach()
        if ac_in.shape != aq_in.shape or ac_in.ndim not in (2, 3):
            raise ValueError(
                f"Expected matching 2D [T, I] or 3D [E, T, I] activations, got clean={tuple(ac_in.shape)}, "
                f"quant={tuple(aq_in.shape)}"
            )
        solve_dev = _solve_device_for_fp64(aq_in.device)
        ac, aq = _to_solve_f64(ac_in, solve_dev), _to_solve_f64(aq_in, solve_dev)
        beta, clip_rate, b_min, b_max = compute_gram_free_scale_beta(
            (aq * ac).sum(dim=-2), (aq * aq).sum(dim=-2), hits=hits,
            scale_shrink_n0=scale_shrink_n0, clip_min=clip_min, clip_max=clip_max, out_dtype=out_dtype,
        )
        return beta.to(device=aq_in.device), clip_rate, b_min, b_max


__all__ = [
    "apply_scale_beta_to_result",
    "compute_cross_gram_scale_beta",
    "compute_gram_free_scale_beta",
    "compute_post_act_up_beta",
    "compute_qep_target",
    "normalize_and_shrink_gram_and_cross",
    "solve_cholesky_per_expert_fp64",
]
