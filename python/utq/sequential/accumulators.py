# SPDX-License-Identifier: Apache-2.0
"""Dual-stream FP32->FP64 cross-Gram accumulators, VRAM budget selector, and routing diagnostics."""
from __future__ import annotations

from typing import Any, Sequence

from utq.calibrate.discovery import _MoeLayerSpec, _apply_moe_activation_torch
from .gram_free import group_student_moe_tokens


def select_dual_moe_accum_device(
    layer_mod: Any,
    mspec: _MoeLayerSpec,
    free_vram_by_dev: dict[int, int] | None = None,
    *,
    vram_reserve_bytes: int = 6 * (1024**3),
    chunk_experts: int = 32,
    staged_phases: bool = False,
    in_place_normalize: bool = False,
) -> Any:
    """Keep dual FP64 MoE accumulators `(H, C)` on CUDA when VRAM fits accumulators + norm outputs + chunk temps."""
    import torch

    dev = torch.device("cpu")
    params_fn = getattr(layer_mod, "parameters", None)
    if callable(params_fn):
        for p in params_fn():
            if getattr(p.device, "type", "") != "meta":
                dev = p.device
                break
    if getattr(dev, "type", "") != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")

    gid = int(dev.index if dev.index is not None else torch.cuda.current_device())
    cache = free_vram_by_dev if free_vram_by_dev is not None else {}
    if gid not in cache:
        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info(gid)
        cache[gid] = int(free_b)

    e_dim, k_gu, k_dn = int(mspec.num_experts), int(mspec.hidden_dim), int(mspec.intermediate_dim)
    if staged_phases:
        accum_bytes = 2 * e_dim * max(k_gu * k_gu, k_dn * k_dn) * 8 + e_dim * 8
    else:
        accum_bytes = 2 * e_dim * (k_gu * k_gu + k_dn * k_dn) * 8 + e_dim * 8
    chunk_e = e_dim if int(chunk_experts) <= 0 else min(e_dim, int(chunk_experts))
    k_max = max(k_gu, k_dn)
    norm_output_bytes = 0 if in_place_normalize else (2 * e_dim * k_max * k_max * 8)
    solver_temp_bytes = 4 * chunk_e * k_max * k_max * 8
    need_bytes = accum_bytes + norm_output_bytes + solver_temp_bytes
    if cache[gid] >= need_bytes + int(vram_reserve_bytes):
        cache[gid] -= need_bytes
        return torch.device("cuda", gid)
    return torch.device("cpu")


def _to_acc_f64(mat: Any, acc_dev: Any) -> Any:
    import torch

    if getattr(mat.device, "type", "") == "mps":
        return mat.to(device="cpu").to(dtype=torch.float64)
    return mat.to(dtype=torch.float64) if mat.device == acc_dev else mat.to(device=acc_dev).to(dtype=torch.float64)


def compute_routing_diagnostics(
    clean_top_k_idx: Any,
    clean_top_k_weights: Any | None,
    student_top_k_idx: Any,
    student_top_k_weights: Any | None,
    *,
    num_experts: int | None = None,
) -> dict[str, float]:
    """Compute exact token-level teacher-vs-student routing divergence diagnostics."""
    import torch

    with torch.no_grad():
        c_idx = clean_top_k_idx.detach().to(device="cpu", dtype=torch.int64).reshape(-1, int(clean_top_k_idx.shape[-1]))
        s_idx = (
            student_top_k_idx.detach()
            .to(device="cpu", dtype=torch.int64)
            .reshape(-1, int(student_top_k_idx.shape[-1]))
        )
        if c_idx.shape != s_idx.shape:
            raise ValueError(
                f"Routing index shape mismatch: clean={tuple(c_idx.shape)} vs student={tuple(s_idx.shape)}"
            )
        n_tok, top_k = int(c_idx.shape[0]), int(c_idx.shape[1])
        if n_tok == 0 or top_k == 0:
            return {
                "routing_flip_rate": 0.0,
                "slot_disagreement_rate": 0.0,
                "token_route_change_rate": 0.0,
                "top8_overlap_mean": 1.0,
                "routing_weight_l1_drift": 0.0,
                "missing_teacher_mass": 0.0,
            }

        matched_c = (c_idx.unsqueeze(2) == s_idx.unsqueeze(1)).any(dim=-1)
        matched_s = (s_idx.unsqueeze(2) == c_idx.unsqueeze(1)).any(dim=-1)
        overlap_mean = float(matched_c.to(torch.float64).mean().item())
        slot_disagreement = float(1.0 - overlap_mean)
        token_unchanged = matched_c.all(dim=-1) & matched_s.all(dim=-1)
        token_route_change = float((~token_unchanged).to(torch.float64).mean().item())

        l1_drift, missing_mass = 0.0, 0.0
        if clean_top_k_weights is not None and student_top_k_weights is not None:
            cpu_dev = torch.device("cpu")
            cw = _to_acc_f64(clean_top_k_weights.detach(), cpu_dev).reshape(n_tok, top_k)
            sw = _to_acc_f64(student_top_k_weights.detach(), cpu_dev).reshape(n_tok, top_k)
            missing_mass = float((cw * (~matched_c).to(torch.float64)).sum(dim=-1).mean().item())
            max_e = max(int(c_idx.max().item()), int(s_idx.max().item())) + 1
            e_max = int(num_experts) if num_experts is not None else int(max_e)
            p_c = torch.zeros((n_tok, e_max), dtype=torch.float64)
            p_s = torch.zeros((n_tok, e_max), dtype=torch.float64)
            c_ok = (c_idx >= 0) & (c_idx < e_max)
            s_ok = (s_idx >= 0) & (s_idx < e_max)
            p_c.scatter_add_(1, c_idx.clamp(0, e_max - 1), torch.where(c_ok, cw, torch.zeros_like(cw)))
            p_s.scatter_add_(1, s_idx.clamp(0, e_max - 1), torch.where(s_ok, sw, torch.zeros_like(sw)))
            l1_drift = float((p_c - p_s).abs().sum(dim=-1).mean().item())

        return {
            "routing_flip_rate": slot_disagreement,
            "slot_disagreement_rate": slot_disagreement,
            "token_route_change_rate": token_route_change,
            "top8_overlap_mean": overlap_mean,
            "routing_weight_l1_drift": l1_drift,
            "missing_teacher_mass": missing_mass,
        }


class DenseDualGramAccumulator:
    """FP32 matmul -> FP64 add dual `(H_tilde, C)` accumulator for dense/hybrid linear groups."""

    def __init__(self, in_dim: int, *, device: Any = "cpu", compute_device: Any | None = None) -> None:
        import torch

        dev = torch.device(device)
        acc_dev = torch.device("cpu") if dev.type == "mps" else dev
        self.in_dim = int(in_dim)
        self.accum_device = acc_dev
        self.compute_device = torch.device(compute_device) if compute_device is not None else dev
        self.H_raw = torch.zeros((self.in_dim, self.in_dim), dtype=torch.float64, device=acc_dev)
        self.C_raw = torch.zeros((self.in_dim, self.in_dim), dtype=torch.float64, device=acc_dev)
        self.n_tokens: int = 0

    def update(self, x_clean: Any, x_quant: Any) -> None:
        import torch

        with torch.no_grad():
            cdev = self.compute_device if self.compute_device.type != "cpu" else x_quant.device
            xc = x_clean.detach().reshape(-1, self.in_dim).to(device=cdev, dtype=torch.float32)
            xq = x_quant.detach().reshape(-1, self.in_dim).to(device=cdev, dtype=torch.float32)
            if xc.shape != xq.shape:
                raise ValueError(
                    f"Dense paired input shape mismatch: clean={tuple(xc.shape)} vs quant={tuple(xq.shape)}"
                )
            n_tok = int(xq.shape[0])
            if n_tok == 0:
                return
            d_f = xc - xq
            self.H_raw.add_(_to_acc_f64(torch.matmul(xq.T, xq), self.accum_device))
            self.C_raw.add_(_to_acc_f64(torch.matmul(d_f.T, xq), self.accum_device))
            self.n_tokens += n_tok


def _validate_routing_weights(
    s_wt_raw: Any | None, s_idx_shape: tuple[int, ...], *, weight_by_routing: bool
) -> Any | None:
    """Strictly validate student routing weights whenever `weight_by_routing=True`."""
    if not weight_by_routing:
        return None
    if s_wt_raw is None:
        raise ValueError("weight_by_routing=True requires non-None student_top_k_weights")
    wt = s_wt_raw.detach()
    if not wt.is_floating_point() or wt.is_complex():
        raise ValueError(f"student_top_k_weights must be floating-point, got {wt.dtype}")
    if wt.reshape(-1).shape != (s_idx_shape[0] * s_idx_shape[1],):
        raise ValueError(f"student_top_k_weights shape {tuple(wt.shape)} mismatches idx shape {s_idx_shape}")
    import torch

    if wt.numel() > 0 and not bool(torch.isfinite(wt).all().item()):
        raise ValueError("student_top_k_weights contains non-finite values")
    return wt


def _sort_routing_indices(
    s_idx_raw: Any, num_experts: int, xq_numel: int, hidden_dim: int, cdev: Any
) -> tuple[Any, list[int], int, tuple[int, int]]:
    import torch

    s_det = s_idx_raw.detach()
    if s_det.is_floating_point() or s_det.is_complex() or s_det.dtype == torch.bool:
        raise ValueError(f"student_top_k_idx must have integer dtype, got {s_det.dtype}")
    s_2d = s_det.reshape(-1, int(s_det.shape[-1]))
    top_k = int(s_2d.shape[-1])
    n_tok = int(s_2d.shape[0])
    if xq_numel // max(hidden_dim, 1) != n_tok:
        raise ValueError(f"MoE token/routing row mismatch: idx={n_tok}")
    flat_e = s_2d.reshape(-1).to(device=cdev, dtype=torch.int64)
    if flat_e.numel() > 0:
        if not bool(((flat_e >= 0) & (flat_e < num_experts)).all().item()):
            raise ValueError(f"student_top_k_idx outside [0, {num_experts})")
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e, minlength=num_experts).cpu().tolist()
        ord_dt = torch.int32 if int(flat_e.numel()) < (1 << 31) else torch.int64
        ord_cpu = order.to(device="cpu", dtype=ord_dt)
    else:
        ord_cpu = torch.empty((0,), dtype=torch.int32)
        counts = [0] * num_experts
    offs = [0]
    for c in counts:
        offs.append(offs[-1] + int(c))
    return ord_cpu, offs, top_k, (n_tok, top_k)


class MoeDualGramAccumulator:
    """Counterfactual student-routed MoE dual `(H_gu, C_gu, H_dn, C_dn, hits)` FP32->FP64 accumulator."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        *,
        accum_device: Any = "cpu",
        compute_device: Any | None = None,
        allocate_down: bool = True,
        weight_by_routing: bool = False,
    ) -> None:
        import torch

        dev = torch.device(accum_device)
        acc_dev = torch.device("cpu") if dev.type == "mps" else dev
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.accum_device = acc_dev
        self.compute_device = torch.device(compute_device) if compute_device is not None else dev
        self.weight_by_routing = bool(weight_by_routing)

        e, h, i = self.num_experts, self.hidden_dim, self.intermediate_dim
        self.H_gu: Any = torch.zeros((e, h, h), dtype=torch.float64, device=acc_dev)
        self.C_gu: Any = torch.zeros((e, h, h), dtype=torch.float64, device=acc_dev)
        self.H_dn: Any = torch.zeros((e, i, i), dtype=torch.float64, device=acc_dev) if allocate_down else None
        self.C_dn: Any = torch.zeros((e, i, i), dtype=torch.float64, device=acc_dev) if allocate_down else None
        self.hits = torch.zeros((e,), dtype=torch.float64, device="cpu")
        self._diag_tokens: int = 0
        self._diag_sums: dict[str, float] = {
            "routing_flip_rate": 0.0,
            "slot_disagreement_rate": 0.0,
            "token_route_change_rate": 0.0,
            "top8_overlap_mean": 0.0,
            "routing_weight_l1_drift": 0.0,
            "missing_teacher_mass": 0.0,
        }

    def release_gate_up(self) -> None:
        """Release `H_gu`/`C_gu` accumulators before allocating `down` accumulators to bound VRAM."""
        self.H_gu = None
        self.C_gu = None

    def ensure_down_buffers(self) -> None:
        """Lazily allocate `(H_dn, C_dn)` on `accum_device` if deferred via `allocate_down=False`."""
        import torch

        if self.H_dn is None:
            self.H_dn = torch.zeros(
                (self.num_experts, self.intermediate_dim, self.intermediate_dim),
                dtype=torch.float64,
                device=self.accum_device,
            )
        if self.C_dn is None:
            self.C_dn = torch.zeros(
                (self.num_experts, self.intermediate_dim, self.intermediate_dim),
                dtype=torch.float64,
                device=self.accum_device,
            )

    def accumulate_gate_up_doc(
        self,
        x_clean: Any,
        x_quant: Any,
        student_top_k_idx: Any,
        *,
        clean_top_k_idx: Any | None = None,
        clean_top_k_weights: Any | None = None,
        student_top_k_weights: Any | None = None,
    ) -> None:
        """Accumulate counterfactual student-routed `(H_gu, C_gu, hits)` for one doc on `compute_device`."""
        import torch

        with torch.no_grad():
            if self.H_gu is None or self.C_gu is None:
                raise RuntimeError("H_gu/C_gu were already released via release_gate_up()")
            s_2d = student_top_k_idx.detach().reshape(-1, int(student_top_k_idx.shape[-1]))
            wt_ok = _validate_routing_weights(
                student_top_k_weights, (int(s_2d.shape[0]), int(s_2d.shape[1])), weight_by_routing=self.weight_by_routing
            )
            n_tok = int(x_quant.numel()) // max(self.hidden_dim, 1)
            if clean_top_k_idx is not None and n_tok > 0:
                d_diag = compute_routing_diagnostics(
                    clean_top_k_idx, clean_top_k_weights, student_top_k_idx, student_top_k_weights,
                    num_experts=self.num_experts,
                )
                for key, val in d_diag.items():
                    self._diag_sums[key] += float(val) * n_tok
                self._diag_tokens += n_tok
            xc_s, xq_s, counts = group_student_moe_tokens(
                x_clean, x_quant, student_top_k_idx, self.num_experts, self.hidden_dim, compute_device=self.compute_device
            )
            w_sorted = None
            if wt_ok is not None:
                ord_d = torch.argsort(s_2d.reshape(-1).to(device=self.compute_device, dtype=torch.int64), stable=True)
                w_sorted = wt_ok.reshape(-1).to(device=self.compute_device, dtype=torch.float32).index_select(0, ord_d)
            off = 0
            for e_i, cnt in enumerate(counts):
                if cnt <= 0:
                    continue
                xq_e, xc_e = xq_s[off : off + cnt], xc_s[off : off + cnt]
                d_e = xc_e - xq_e
                if w_sorted is not None:
                    w_e = w_sorted[off : off + cnt].unsqueeze(-1)
                    xq_w, d_w = xq_e * w_e, d_e * w_e
                    self.H_gu[e_i].add_(_to_acc_f64(torch.matmul(xq_w.T, xq_w), self.accum_device))
                    self.C_gu[e_i].add_(_to_acc_f64(torch.matmul(d_w.T, xq_w), self.accum_device))
                    self.hits[e_i] += float((w_e * w_e).sum().item())
                else:
                    self.H_gu[e_i].add_(_to_acc_f64(torch.matmul(xq_e.T, xq_e), self.accum_device))
                    self.C_gu[e_i].add_(_to_acc_f64(torch.matmul(d_e.T, xq_e), self.accum_device))
                    self.hits[e_i] += float(cnt)
                off += cnt

    def accumulate_gate_up_docs(self, paired_moe_docs: Sequence[tuple[Any, ...]], *, chunk_experts: int = 32) -> None:
        """Accumulate `(H_gu, C_gu, hits)` across docs with bounded-RAM single-pass routing index."""
        import torch

        with torch.no_grad():
            if self.H_gu is None or self.C_gu is None:
                raise RuntimeError("H_gu/C_gu were already released via release_gate_up()")
            if self.accum_device == self.compute_device or getattr(self.compute_device, "type", "") == "mps":
                for item in paired_moe_docs:
                    if len(item) == 3:
                        self.accumulate_gate_up_doc(item[0], item[1], item[2])
                    elif len(item) == 6:
                        self.accumulate_gate_up_doc(
                            item[0], item[1], item[2],
                            clean_top_k_idx=item[3], clean_top_k_weights=item[4], student_top_k_weights=item[5],
                        )
                    else:
                        raise ValueError(f"Expected 3-tuple or 6-tuple MoE doc item, got len={len(item)}")
                return
            cdev = self.compute_device
            routing_meta: list[tuple[Any, list[int], int]] = []
            for item in paired_moe_docs:
                s_wt_raw = None
                if len(item) == 3:
                    xc_raw, xq_raw, s_idx_raw = item
                    c_idx_raw = c_wt_raw = None
                elif len(item) == 6:
                    xc_raw, xq_raw, s_idx_raw, c_idx_raw, c_wt_raw, s_wt_raw = item
                else:
                    raise ValueError(f"Expected 3-tuple or 6-tuple MoE doc item, got len={len(item)}")
                ord_cpu, offs, top_k, s_shape = _sort_routing_indices(
                    s_idx_raw, self.num_experts, int(xq_raw.numel()), self.hidden_dim, cdev
                )
                _validate_routing_weights(s_wt_raw, s_shape, weight_by_routing=self.weight_by_routing)
                n_tok = int(xq_raw.numel()) // max(self.hidden_dim, 1)
                if c_idx_raw is not None and n_tok > 0:
                    d_diag = compute_routing_diagnostics(
                        c_idx_raw, c_wt_raw, s_idx_raw, s_wt_raw, num_experts=self.num_experts
                    )
                    for key, val in d_diag.items():
                        self._diag_sums[key] += float(val) * n_tok
                    self._diag_tokens += n_tok
                routing_meta.append((ord_cpu, offs, top_k))
            step = self.num_experts if chunk_experts <= 0 else max(1, int(chunk_experts))
            h_dim = self.hidden_dim
            hits_acc = torch.zeros((self.num_experts,), dtype=torch.float64, device="cpu")
            for e0 in range(0, self.num_experts, step):
                e1 = min(e0 + step, self.num_experts)
                h_buf = torch.zeros((e1 - e0, h_dim, h_dim), dtype=torch.float64, device=cdev)
                c_buf = torch.zeros((e1 - e0, h_dim, h_dim), dtype=torch.float64, device=cdev)
                for item, (ord_cpu, offs, top_k) in zip(paired_moe_docs, routing_meta):
                    a0, a1 = offs[e0], offs[e1]
                    if a1 <= a0:
                        continue
                    xc_raw, xq_raw = item[0], item[1]
                    s_wt_raw = item[5] if (self.weight_by_routing and len(item) == 6) else None
                    pos_c = ord_cpu[a0:a1].to(device=cdev, dtype=torch.int64)
                    tok_c = pos_c // top_k
                    xc_d = xc_raw.detach().reshape(-1, h_dim).to(device=cdev)
                    xq_d = xq_raw.detach().reshape(-1, h_dim).to(device=cdev)
                    if xc_d.shape != xq_d.shape:
                        raise ValueError(f"MoE doc shape mismatch: clean={tuple(xc_d.shape)} vs quant={tuple(xq_d.shape)}")
                    xc_sub, xq_sub = xc_d.index_select(0, tok_c).float(), xq_d.index_select(0, tok_c).float()
                    w_sub = (
                        s_wt_raw.detach().reshape(-1).to(device=cdev, dtype=torch.float32).index_select(0, pos_c).unsqueeze(-1)
                        if s_wt_raw is not None
                        else None
                    )
                    for e_i in range(e0, e1):
                        s0, s1 = offs[e_i] - a0, offs[e_i + 1] - a0
                        if s1 <= s0:
                            continue
                        xq_e, xc_e = xq_sub[s0:s1], xc_sub[s0:s1]
                        d_e = xc_e - xq_e
                        if w_sub is not None:
                            w_e = w_sub[s0:s1]
                            xq_w, d_w = xq_e * w_e, d_e * w_e
                            h_buf[e_i - e0].add_(torch.matmul(xq_w.T, xq_w).to(dtype=torch.float64))
                            c_buf[e_i - e0].add_(torch.matmul(d_w.T, xq_w).to(dtype=torch.float64))
                            hits_acc[e_i] += float((w_e * w_e).sum().item())
                        else:
                            h_buf[e_i - e0].add_(torch.matmul(xq_e.T, xq_e).to(dtype=torch.float64))
                            c_buf[e_i - e0].add_(torch.matmul(d_e.T, xq_e).to(dtype=torch.float64))
                            hits_acc[e_i] += float(s1 - s0)
                    del pos_c, tok_c, xc_d, xq_d, xc_sub, xq_sub, w_sub
                self.H_gu[e0:e1].add_(h_buf.to(device=self.accum_device))
                self.C_gu[e0:e1].add_(c_buf.to(device=self.accum_device))
                del h_buf, c_buf
            self.hits.add_(hits_acc)

    def accumulate_down_doc(
        self, x_clean: Any, x_quant: Any, student_top_k_idx: Any, W_gate_clean: Any, W_up_clean: Any,
        W_gate_quant: Any, W_up_quant: Any, *, moe_act_mode: int = 0, moe_swiglu_limit: float = 0.0,
        moe_linear_beta: float = 0.0, student_top_k_weights: Any | None = None,
    ) -> None:
        """Accumulate fresh counterfactual `(H_dn, C_dn)` for one doc on `compute_device`."""
        item: tuple[Any, ...] = (
            (x_clean, x_quant, student_top_k_idx, student_top_k_weights)
            if student_top_k_weights is not None
            else (x_clean, x_quant, student_top_k_idx)
        )
        self.accumulate_down_docs(
            [item], W_gate_clean, W_up_clean, W_gate_quant, W_up_quant,
            moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
        )

    def accumulate_down_docs(
        self, paired_moe_docs: Sequence[tuple[Any, ...]], W_gate_clean: Any, W_up_clean: Any,
        W_gate_quant: Any, W_up_quant: Any, *, moe_act_mode: int = 0, moe_swiglu_limit: float = 0.0,
        moe_linear_beta: float = 0.0, chunk_experts: int = 32,
    ) -> None:
        """Stage expert gate/up weights ONCE on `compute_device` and flush `(H_dn, C_dn)` by chunk."""
        import torch

        with torch.no_grad():
            self.ensure_down_buffers()
            assert self.H_dn is not None and self.C_dn is not None
            cdev = self.compute_device
            wgc = W_gate_clean.detach().to(device=cdev, dtype=torch.float32)
            wuc = W_up_clean.detach().to(device=cdev, dtype=torch.float32)
            wgq = W_gate_quant.detach().to(device=cdev, dtype=torch.float32)
            wuq = W_up_quant.detach().to(device=cdev, dtype=torch.float32)
            cross_dev = self.accum_device != cdev and getattr(cdev, "type", "") != "mps"

            def _accum_pair(h_dst: Any, c_dst: Any, e_i: int, xc_e: Any, xq_e: Any, w_e: Any | None) -> None:
                a_c = _apply_moe_activation_torch(
                    torch.matmul(xc_e, wgc[e_i].T), torch.matmul(xc_e, wuc[e_i].T),
                    moe_act_mode, moe_swiglu_limit, moe_linear_beta,
                )
                a_q = _apply_moe_activation_torch(
                    torch.matmul(xq_e, wgq[e_i].T), torch.matmul(xq_e, wuq[e_i].T),
                    moe_act_mode, moe_swiglu_limit, moe_linear_beta,
                )
                d_dn = a_c - a_q
                if w_e is not None:
                    a_q, d_dn = a_q * w_e, d_dn * w_e
                h_dst.add_(_to_acc_f64(torch.matmul(a_q.T, a_q), h_dst.device))
                c_dst.add_(_to_acc_f64(torch.matmul(d_dn.T, a_q), c_dst.device))

            if not cross_dev:
                for item in paired_moe_docs:
                    if len(item) not in (3, 4):
                        raise ValueError(f"Expected 3-tuple or 4-tuple down doc item, got len={len(item)}")
                    xc_raw, xq_raw, s_idx_raw = item[0], item[1], item[2]
                    s_2d = s_idx_raw.detach().reshape(-1, int(s_idx_raw.shape[-1]))
                    wt_ok = _validate_routing_weights(
                        item[3] if len(item) == 4 else None,
                        (int(s_2d.shape[0]), int(s_2d.shape[1])),
                        weight_by_routing=self.weight_by_routing,
                    )
                    xc_s, xq_s, counts = group_student_moe_tokens(
                        xc_raw, xq_raw, s_idx_raw, self.num_experts, self.hidden_dim, compute_device=cdev
                    )
                    w_sorted = (
                        wt_ok.reshape(-1)
                        .to(device=cdev, dtype=torch.float32)
                        .index_select(0, torch.argsort(s_2d.reshape(-1).to(device=cdev, dtype=torch.int64), stable=True))
                        .unsqueeze(-1)
                        if wt_ok is not None
                        else None
                    )
                    off = 0
                    for e_i, cnt in enumerate(counts):
                        if cnt <= 0:
                            continue
                        _accum_pair(
                            self.H_dn[e_i], self.C_dn[e_i], e_i,
                            xc_s[off : off + cnt], xq_s[off : off + cnt],
                            w_sorted[off : off + cnt] if w_sorted is not None else None,
                        )
                        off += cnt
                    del xc_s, xq_s, counts, w_sorted
                return

            routing_meta: list[tuple[Any, list[int], int]] = []
            for item in paired_moe_docs:
                if len(item) not in (3, 4):
                    raise ValueError(f"Expected 3-tuple or 4-tuple down doc item, got len={len(item)}")
                ord_cpu, offs, top_k, s_shape = _sort_routing_indices(
                    item[2], self.num_experts, int(item[1].numel()), self.hidden_dim, cdev
                )
                _validate_routing_weights(item[3] if len(item) == 4 else None, s_shape, weight_by_routing=self.weight_by_routing)
                routing_meta.append((ord_cpu, offs, top_k))
            step = self.num_experts if chunk_experts <= 0 else max(1, int(chunk_experts))
            i_dim = self.intermediate_dim
            for e0 in range(0, self.num_experts, step):
                e1 = min(e0 + step, self.num_experts)
                h_buf = torch.zeros((e1 - e0, i_dim, i_dim), dtype=torch.float64, device=cdev)
                c_buf = torch.zeros((e1 - e0, i_dim, i_dim), dtype=torch.float64, device=cdev)
                for item, (ord_cpu, offs, top_k) in zip(paired_moe_docs, routing_meta):
                    a0, a1 = offs[e0], offs[e1]
                    if a1 <= a0:
                        continue
                    pos_c = ord_cpu[a0:a1].to(device=cdev, dtype=torch.int64)
                    tok_c = pos_c // top_k
                    xc_sub = item[0].detach().reshape(-1, self.hidden_dim).to(device=cdev).index_select(0, tok_c).float()
                    xq_sub = item[1].detach().reshape(-1, self.hidden_dim).to(device=cdev).index_select(0, tok_c).float()
                    w_sub = (
                        item[3].detach().reshape(-1).to(device=cdev, dtype=torch.float32).index_select(0, pos_c).unsqueeze(-1)
                        if (self.weight_by_routing and len(item) == 4)
                        else None
                    )
                    for e_i in range(e0, e1):
                        s0, s1 = offs[e_i] - a0, offs[e_i + 1] - a0
                        if s1 > s0:
                            _accum_pair(
                                h_buf[e_i - e0], c_buf[e_i - e0], e_i,
                                xc_sub[s0:s1], xq_sub[s0:s1],
                                w_sub[s0:s1] if w_sub is not None else None,
                            )
                    del pos_c, tok_c, xc_sub, xq_sub, w_sub
                self.H_dn[e0:e1].add_(h_buf.to(device=self.accum_device))
                self.C_dn[e0:e1].add_(c_buf.to(device=self.accum_device))
                del h_buf, c_buf

    def routing_summary(self) -> dict[str, float]:
        if self._diag_tokens <= 0:
            return {
                "routing_flip_rate": 0.0,
                "slot_disagreement_rate": 0.0,
                "token_route_change_rate": 0.0,
                "top8_overlap_mean": 1.0,
                "routing_weight_l1_drift": 0.0,
                "missing_teacher_mass": 0.0,
            }
        inv = 1.0 / float(self._diag_tokens)
        return {k: v * inv for k, v in self._diag_sums.items()}


__all__ = [
    "DenseDualGramAccumulator",
    "MoeDualGramAccumulator",
    "compute_routing_diagnostics",
    "select_dual_moe_accum_device",
]
