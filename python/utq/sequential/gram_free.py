# SPDX-License-Identifier: Apache-2.0
"""On-device Gram-free row-scale and post-activation up-row accumulators (`utq.sequential`)."""
from __future__ import annotations

from typing import Any, Sequence

from utq.calibrate.discovery import _apply_moe_activation_torch


def _resolve_compute_device(compute_device: Any | None, *tensors: Any) -> Any:
    import torch

    if compute_device is not None:
        return torch.device(compute_device)
    for t in tensors:
        dev = getattr(t, "device", None)
        if dev is not None and getattr(dev, "type", "") == "cuda":
            return dev
    for t in tensors:
        dev = getattr(t, "device", None)
        if dev is not None and getattr(dev, "type", "") != "meta":
            return dev
    return torch.device("cpu")


def _accum_device_for(compute_dev: Any) -> Any:
    import torch

    return torch.device("cpu") if getattr(compute_dev, "type", "") == "mps" else compute_dev


def _to_acc_f64(t: Any, adev: Any) -> Any:
    import torch

    if getattr(t.device, "type", "") == "mps":
        return t.to(device=adev).to(dtype=torch.float64)
    return t.to(device=adev, dtype=torch.float64)


def compute_weight_row_norm2(W_q: Any) -> Any:
    """Return FP64 squared L2 norm per weight row (`[N]` for 2D or `[E, N]` for 3D)."""
    import torch

    with torch.no_grad():
        w = W_q.detach()
        if w.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D W_q, got {tuple(w.shape)}")
        dev = _accum_device_for(w.device)
        w64 = _to_acc_f64(w, dev)
        return (w64 * w64).sum(dim=-1).to(device="cpu").contiguous()


def group_student_moe_tokens(
    x_clean: Any,
    x_quant: Any,
    student_top_k_idx: Any,
    num_experts: int,
    hidden_dim: int,
    *,
    compute_device: Any | None = None,
) -> tuple[Any, Any, list[int]]:
    """Stage paired `(x_clean[t], x_quant[t])` on `compute_device` and sort by student-selected expert."""
    import torch

    with torch.no_grad():
        cdev = _resolve_compute_device(compute_device, x_quant, x_clean)
        xc = x_clean.detach().reshape(-1, hidden_dim).to(device=cdev)
        xq = x_quant.detach().reshape(-1, hidden_dim).to(device=cdev)
        if xc.shape != xq.shape:
            raise ValueError(f"MoE doc shape mismatch: clean={tuple(xc.shape)} vs quant={tuple(xq.shape)}")
        s_idx_raw = student_top_k_idx.detach()
        if s_idx_raw.is_floating_point() or s_idx_raw.is_complex() or s_idx_raw.dtype == torch.bool:
            raise ValueError(f"student_top_k_idx must have integer dtype, got {s_idx_raw.dtype}")
        s_idx = s_idx_raw.reshape(-1, int(s_idx_raw.shape[-1])).to(device=cdev)
        if int(xq.shape[0]) != int(s_idx.shape[0]):
            raise ValueError(f"MoE token/routing row mismatch: x={int(xq.shape[0])} vs idx={int(s_idx.shape[0])}")
        if int(xq.shape[0]) == 0:
            return xc.float(), xq.float(), [0] * num_experts

        flat_e = s_idx.reshape(-1).to(dtype=torch.int64)
        valid = (flat_e >= 0) & (flat_e < num_experts)
        if not bool(valid.all().item()):
            raise ValueError(
                f"student_top_k_idx contains out-of-range expert index outside [0, {num_experts})"
            )
        order = torch.argsort(flat_e, stable=True)
        tok_sorted = order // int(s_idx.shape[-1])
        cnt_src = flat_e.cpu() if getattr(flat_e.device, "type", "") == "mps" else flat_e
        counts = torch.bincount(cnt_src, minlength=num_experts).cpu().tolist()
        tot_valid = int(sum(counts))
        if tot_valid <= 0:
            return xc[:0].float(), xq[:0].float(), counts
        tv = tok_sorted[:tot_valid]
        xq_s = xq.index_select(0, tv).float()
        xc_s = xc.index_select(0, tv).float()
        return xc_s, xq_s, counts


def _validate_scale_refit_mode(scale_refit_mode: str) -> str:
    mode = str(scale_refit_mode)
    if mode not in ("cross_gram", "ref_h"):
        raise ValueError(
            f"Unsupported scale_refit_mode={scale_refit_mode!r} (expected 'cross_gram' or 'ref_h')"
        )
    return mode


def accumulate_gram_free_linear_scales(
    paired_x_docs: Sequence[tuple[Any, Any]],
    W_ref: Any,
    W_q: Any,
    *,
    compute_device: Any | None = None,
    return_energy: bool = False,
    scale_refit_mode: str = "cross_gram",
) -> Any:
    """Accumulate FP64 `(a_num, b_den, n_tokens[, x_energy])` on `compute_device` with zero Gram matrices."""
    import torch

    refit_mode = _validate_scale_refit_mode(scale_refit_mode)
    with torch.no_grad():
        wr_in, wq_in = W_ref.detach(), W_q.detach()
        if wr_in.ndim != 2 or wr_in.shape != wq_in.shape:
            raise ValueError(f"Expected matching 2D weights, got W_ref={tuple(wr_in.shape)}, W_q={tuple(wq_in.shape)}")
        n_rows, k_dim = int(wr_in.shape[0]), int(wr_in.shape[1])
        cdev = _resolve_compute_device(compute_device, wq_in, wr_in)
        adev = _accum_device_for(cdev)

        w_ref_t = wr_in.to(device=cdev, dtype=torch.float32).T.contiguous()
        w_q_t = wq_in.to(device=cdev, dtype=torch.float32).T.contiguous()
        a_num = torch.zeros((n_rows,), dtype=torch.float64, device=adev)
        b_den = torch.zeros((n_rows,), dtype=torch.float64, device=adev)
        x_energy = torch.zeros((), dtype=torch.float64, device=adev)
        n_tok = 0
        inv_k = 1.0 / float(max(k_dim, 1))

        for xc_raw, xq_raw in paired_x_docs:
            xc = xc_raw.detach().reshape(-1, k_dim).to(device=cdev, dtype=torch.float32)
            xq = xq_raw.detach().reshape(-1, k_dim).to(device=cdev, dtype=torch.float32)
            if xc.shape != xq.shape:
                raise ValueError(f"Linear doc shape mismatch: clean={tuple(xc.shape)} vs quant={tuple(xq.shape)}")
            if int(xq.shape[0]) == 0:
                continue
            y_ref = torch.matmul(xq if refit_mode == "ref_h" else xc, w_ref_t)
            y_q = torch.matmul(xq, w_q_t)
            a_num.add_(_to_acc_f64(y_q * y_ref, adev).sum(dim=0))
            b_den.add_(_to_acc_f64(y_q * y_q, adev).sum(dim=0))
            x_energy.add_(_to_acc_f64(xq * xq, adev).sum() * inv_k)
            n_tok += int(xq.shape[0])
            del xc, xq, y_ref, y_q

        a_out = a_num.to(device="cpu").contiguous()
        b_out = b_den.to(device="cpu").contiguous()
        if return_energy:
            return a_out, b_out, n_tok, float(x_energy.item())
        return a_out, b_out, n_tok


def accumulate_gram_free_moe_scales(
    paired_moe_docs: Sequence[tuple[Any, Any, Any]],
    W_ref: Any,
    W_q: Any,
    *,
    role: str = "gate",
    W_gate_clean: Any | None = None,
    W_up_clean: Any | None = None,
    W_gate_quant: Any | None = None,
    W_up_quant: Any | None = None,
    moe_act_mode: int = 0,
    moe_swiglu_limit: float = 0.0,
    moe_linear_beta: float = 0.0,
    compute_device: Any | None = None,
    return_energy: bool = False,
    scale_refit_mode: str = "cross_gram",
) -> Any:
    """Accumulate FP64 `(a_num, b_den, hits[, x_energy])` on `compute_device` with zero `[E, K, K]` Gram allocation."""
    import torch

    refit_mode = _validate_scale_refit_mode(scale_refit_mode)
    with torch.no_grad():
        if role not in ("gate", "up", "down"):
            raise ValueError(f"Unsupported MoE role={role!r} (expected 'gate', 'up', or 'down')")
        if role == "down" and (
            W_gate_clean is None or W_up_clean is None or W_gate_quant is None or W_up_quant is None
        ):
            raise ValueError("role='down' requires W_gate_clean, W_up_clean, W_gate_quant, and W_up_quant")

        wr_in, wq_in = W_ref.detach(), W_q.detach()
        if wr_in.ndim != 3 or wr_in.shape != wq_in.shape:
            raise ValueError(f"Expected matching 3D weights, got W_ref={tuple(wr_in.shape)}, W_q={tuple(wq_in.shape)}")
        e_dim, n_rows, k_in = (int(d) for d in wr_in.shape)
        cdev = _resolve_compute_device(compute_device, wq_in, wr_in)
        adev = _accum_device_for(cdev)

        w_ref_dev = wr_in.to(device=cdev, dtype=torch.float32)
        w_q_dev = wq_in.to(device=cdev, dtype=torch.float32)
        wgc = W_gate_clean.detach().to(device=cdev, dtype=torch.float32) if role == "down" else None
        wuc = W_up_clean.detach().to(device=cdev, dtype=torch.float32) if role == "down" else None
        wgq = W_gate_quant.detach().to(device=cdev, dtype=torch.float32) if role == "down" else None
        wuq = W_up_quant.detach().to(device=cdev, dtype=torch.float32) if role == "down" else None

        a_num = torch.zeros((e_dim, n_rows), dtype=torch.float64, device=adev)
        b_den = torch.zeros((e_dim, n_rows), dtype=torch.float64, device=adev)
        x_energy = torch.zeros((e_dim,), dtype=torch.float64, device=adev)
        hits = torch.zeros((e_dim,), dtype=torch.float64, device="cpu")
        inv_k = 1.0 / float(max(k_in, 1))

        for xc_raw, xq_raw, s_idx_raw in paired_moe_docs:
            h_dim = int(xc_raw.shape[-1])
            xc_s, xq_s, counts = group_student_moe_tokens(
                xc_raw, xq_raw, s_idx_raw, e_dim, h_dim, compute_device=cdev
            )
            off = 0
            for e_i, cnt in enumerate(counts):
                if cnt <= 0:
                    continue
                xq_e, xc_e = xq_s[off : off + cnt], xc_s[off : off + cnt]
                off += cnt
                hits[e_i] += float(cnt)
                x_ref_e = xq_e if refit_mode == "ref_h" else xc_e
                if role == "down":
                    assert wgc is not None and wuc is not None and wgq is not None and wuq is not None
                    in_q = _apply_moe_activation_torch(
                        torch.matmul(xq_e, wgq[e_i].T),
                        torch.matmul(xq_e, wuq[e_i].T),
                        moe_act_mode,
                        moe_swiglu_limit,
                        moe_linear_beta,
                    )
                    if refit_mode == "ref_h":
                        in_c = in_q
                    else:
                        in_c = _apply_moe_activation_torch(
                            torch.matmul(xc_e, wgc[e_i].T),
                            torch.matmul(xc_e, wuc[e_i].T),
                            moe_act_mode,
                            moe_swiglu_limit,
                            moe_linear_beta,
                        )
                else:
                    in_c, in_q = x_ref_e, xq_e
                y_ref = torch.matmul(in_c, w_ref_dev[e_i].T)
                y_q = torch.matmul(in_q, w_q_dev[e_i].T)
                a_num[e_i].add_(_to_acc_f64(y_q * y_ref, adev).sum(dim=0))
                b_den[e_i].add_(_to_acc_f64(y_q * y_q, adev).sum(dim=0))
                x_energy[e_i].add_(_to_acc_f64(in_q * in_q, adev).sum() * inv_k)
            del xc_s, xq_s

        a_out = a_num.to(device="cpu").contiguous()
        b_out = b_den.to(device="cpu").contiguous()
        if return_energy:
            return a_out, b_out, hits, x_energy.to(device="cpu").contiguous()
        return a_out, b_out, hits


def accumulate_gram_free_post_act_up_scales(
    paired_moe_docs: Sequence[tuple[Any, Any, Any]],
    W_gate_clean: Any,
    W_up_clean: Any,
    W_gate_quant: Any,
    W_up_quant: Any,
    *,
    moe_act_mode: int = 0,
    compute_device: Any | None = None,
    scale_refit_mode: str = "cross_gram",
) -> tuple[Any, Any, Any]:
    """Accumulate per-expert FP64 post-activation `(a_up, b_up, hits)` for plain unclamped SwiGLU (`act_mode == 0`)."""
    import torch

    refit_mode = _validate_scale_refit_mode(scale_refit_mode)
    with torch.no_grad():
        if int(moe_act_mode) != 0:
            raise ValueError(
                f"accumulate_gram_free_post_act_up_scales requires moe_act_mode == 0, got {moe_act_mode}"
            )
        wgc_in, wuc_in = W_gate_clean.detach(), W_up_clean.detach()
        wgq_in, wuq_in = W_gate_quant.detach(), W_up_quant.detach()
        if wgc_in.ndim != 3 or not (wgc_in.shape == wuc_in.shape == wgq_in.shape == wuq_in.shape):
            raise ValueError(
                f"Expected matching 3D gate/up weights, got {tuple(wgc_in.shape)}, {tuple(wuc_in.shape)}, "
                f"{tuple(wgq_in.shape)}, {tuple(wuq_in.shape)}"
            )
        e_dim, i_dim, _ = (int(d) for d in wgc_in.shape)
        cdev = _resolve_compute_device(compute_device, wuq_in, wgq_in, wgc_in)
        adev = _accum_device_for(cdev)

        wgc = wgc_in.to(device=cdev, dtype=torch.float32)
        wuc = wuc_in.to(device=cdev, dtype=torch.float32)
        wgq = wgq_in.to(device=cdev, dtype=torch.float32)
        wuq = wuq_in.to(device=cdev, dtype=torch.float32)

        a_up = torch.zeros((e_dim, i_dim), dtype=torch.float64, device=adev)
        b_up = torch.zeros((e_dim, i_dim), dtype=torch.float64, device=adev)
        hits = torch.zeros((e_dim,), dtype=torch.float64, device="cpu")

        for xc_raw, xq_raw, s_idx_raw in paired_moe_docs:
            h_dim = int(xc_raw.shape[-1])
            xc_s, xq_s, counts = group_student_moe_tokens(
                xc_raw, xq_raw, s_idx_raw, e_dim, h_dim, compute_device=cdev
            )
            off = 0
            for e_i, cnt in enumerate(counts):
                if cnt <= 0:
                    continue
                xq_e, xc_e = xq_s[off : off + cnt], xc_s[off : off + cnt]
                off += cnt
                hits[e_i] += float(cnt)
                x_ref_e = xq_e if refit_mode == "ref_h" else xc_e
                act_c = _apply_moe_activation_torch(
                    torch.matmul(x_ref_e, wgc[e_i].T), torch.matmul(x_ref_e, wuc[e_i].T), 0, 0.0, 0.0
                )
                act_q = _apply_moe_activation_torch(
                    torch.matmul(xq_e, wgq[e_i].T), torch.matmul(xq_e, wuq[e_i].T), 0, 0.0, 0.0
                )
                a_up[e_i].add_(_to_acc_f64(act_q * act_c, adev).sum(dim=0))
                b_up[e_i].add_(_to_acc_f64(act_q * act_q, adev).sum(dim=0))
            del xc_s, xq_s

        return a_up.to(device="cpu").contiguous(), b_up.to(device="cpu").contiguous(), hits


__all__ = [
    "accumulate_gram_free_linear_scales",
    "accumulate_gram_free_moe_scales",
    "accumulate_gram_free_post_act_up_scales",
    "compute_weight_row_norm2",
    "group_student_moe_tokens",
]
