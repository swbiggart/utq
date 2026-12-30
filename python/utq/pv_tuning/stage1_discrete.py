# SPDX-License-Identifier: Apache-2.0
"""Stage-1 discrete Viterbi projection, batched `top_experts`, and layer-error-weighted budgeting."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any

from ._row_scale import is_row_scaled_linear
from .config import Stage1Config


@dataclass(frozen=True)
class DiscreteProjectionRequest:
    """Payload passed to a pluggable discrete `utq.v1` trellis projector."""

    layer_idx: int
    target_name: str
    full_prefix: str
    w_target: Any
    w_current: Any
    expert_idx: int | None = None
    role: str = "dense"
    rate_x2: int | None = None
    codebook_id: int | None = None
    su_f32: Any | None = None
    hessian_diag: Any | None = None


@dataclass(frozen=True)
class DiscreteProjectionResult:
    """Result returned by a pluggable discrete `utq.v1` trellis projector."""

    w_quant: Any
    trellis_u32: Any | None = None
    scales_f32: Any | None = None
    signs_u32: Any | None = None
    rate_x2: int | None = None
    codebook_id: int | None = None
    qres: Any | None = None


DiscreteProjector = Callable[[DiscreteProjectionRequest], DiscreteProjectionResult]
BatchedDiscreteProjector = Callable[[Sequence[DiscreteProjectionRequest]], list[DiscreteProjectionResult]]


@dataclass
class DiscreteAcceptanceEvent:
    """Audit record for one attempted discrete PV projection / expert update."""

    cycle: int
    target: str
    expert_idx: int | None
    val_loss_before: float
    val_loss_after: float
    delta: float
    accepted: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CACHED_ENCODERS: dict[tuple[str, int], Any] = {}


def _resolve_encoder(device: str, encoder: Any | None) -> tuple[Any, Any]:
    import torch

    dev = torch.device(device)
    if encoder is not None:
        return dev, encoder
    dev_idx = int(dev.index or 0)
    cache_key = (dev.type, dev_idx)
    if cache_key in _CACHED_ENCODERS:
        return dev, _CACHED_ENCODERS[cache_key]
    if dev.type == "cuda" and torch.cuda.is_available():
        from ..encode import UtqCudaEncoder

        enc = UtqCudaEncoder(device_id=dev_idx)
        _CACHED_ENCODERS[cache_key] = enc
        return dev, enc
    if dev.type == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        from ..encode.metal import UtqMetalEncoder

        enc = UtqMetalEncoder(device_id=dev_idx)
        _CACHED_ENCODERS[cache_key] = enc
        return dev, enc
    raise RuntimeError(
        "default_utq_discrete_projector requires CUDA/Metal or an explicit `discrete_projector` callback "
        f"(got device={device!r})."
    )


def _reduce_hessian_diag_to_matrix(hessian_diag: Any | None, *, k_dim: int, device: Any, target_name: str) -> Any | None:
    """Reduce 1D `[K]` or 2D `[M, K]` second-moment tensor to normalized column-wise `[K, K]` diag H."""
    import torch

    if hessian_diag is None:
        return None
    hd = hessian_diag.detach().to(device=device, dtype=torch.float32)
    if hd.ndim == 2:
        hd = hd.mean(dim=0)
    elif hd.ndim != 1:
        raise ValueError(f"hessian_diag must be 1D [K] or 2D [M, K], got shape {tuple(hd.shape)}")
    if int(hd.shape[0]) != k_dim:
        raise ValueError(f"hessian_diag length {int(hd.shape[0])} != weight K dimension {k_dim} for {target_name!r}")
    hd = hd.clamp_min(1e-8)
    return torch.diag(hd / hd.mean().clamp_min(1e-12))


def default_utq_discrete_projector(
    req: DiscreteProjectionRequest, *, device: str = "cuda", encoder: Any | None = None
) -> DiscreteProjectionResult:
    """Default `utq.v1` Viterbi trellis projector using native CUDA/Metal `Utq*Encoder`."""
    import torch

    from ..encode import math_ops
    from ..pack import default_codebook_for_bpw_x2

    dev, enc = _resolve_encoder(device, encoder)
    w = req.w_target.detach().to(device=dev, dtype=torch.float32)
    k_dim = int(w.shape[-1])
    rate_x2 = int(req.rate_x2) if req.rate_x2 is not None else 6
    cb_id = int(req.codebook_id) if req.codebook_id is not None else default_codebook_for_bpw_x2(rate_x2)
    su_f32 = (
        req.su_f32.detach().to(device=dev, dtype=torch.float32)
        if req.su_f32 is not None else torch.ones((k_dim,), dtype=torch.float32, device=dev)
    )
    h_mat = _reduce_hessian_diag_to_matrix(req.hessian_diag, k_dim=k_dim, device=dev, target_name=req.target_name)
    qres = math_ops.quantize_weight_utq(
        enc=enc, W=w, H=h_mat, su_f32=su_f32, rate_x2=rate_x2, cb_id=cb_id, return_wq=True, scale_refit=True
    )
    if qres.Wq_orig is None:
        raise RuntimeError(f"quantize_weight_utq returned Wq_orig=None for {req.target_name!r}")
    return DiscreteProjectionResult(
        w_quant=qres.Wq_orig.detach().to(device=req.w_target.device, dtype=req.w_target.dtype),
        trellis_u32=qres.trellis_i32, scales_f32=qres.s_row_eff_f32, signs_u32=qres.su_i32,
        rate_x2=int(qres.rate_x2), codebook_id=int(qres.cb_id), qres=qres,
    )


def default_utq_batched_discrete_projector(
    reqs: Sequence[DiscreteProjectionRequest], *, device: str = "cuda", encoder: Any | None = None
) -> list[DiscreteProjectionResult]:
    """Batch compatible expert projections into one GPU Viterbi call per `(rate_x2, cb_id, shape)` bucket."""
    if not reqs:
        return []
    if len(reqs) == 1:
        return [default_utq_discrete_projector(reqs[0], device=device, encoder=encoder)]

    import torch

    from ..encode import math_ops
    from ..pack import default_codebook_for_bpw_x2

    dev, enc = _resolve_encoder(device, encoder)
    results: list[DiscreteProjectionResult | None] = [None] * len(reqs)
    buckets: dict[tuple[int, int, tuple[int, ...], bool], list[int]] = {}
    for i, req in enumerate(reqs):
        rx2 = int(req.rate_x2) if req.rate_x2 is not None else 6
        cid = int(req.codebook_id) if req.codebook_id is not None else default_codebook_for_bpw_x2(rx2)
        buckets.setdefault((rx2, cid, tuple(int(d) for d in req.w_target.shape), req.hessian_diag is not None), []).append(i)

    for (rx2, cid, _sh, has_h), idxs in buckets.items():
        if len(idxs) == 1:
            results[idxs[0]] = default_utq_discrete_projector(reqs[idxs[0]], device=str(dev), encoder=enc)
            continue
        w_stack = torch.stack([reqs[i].w_target.detach().to(device=dev, dtype=torch.float32) for i in idxs], dim=0)
        k_dim = int(w_stack.shape[-1])
        first_su = reqs[idxs[0]].su_f32
        su_f32 = (
            first_su.detach().to(device=dev, dtype=torch.float32)
            if first_su is not None else torch.ones((k_dim,), dtype=torch.float32, device=dev)
        )
        h_stack = (
            torch.stack([
                _reduce_hessian_diag_to_matrix(reqs[i].hessian_diag, k_dim=k_dim, device=dev, target_name=reqs[i].target_name)
                for i in idxs
            ], dim=0)
            if has_h else None
        )
        qres_b = math_ops.quantize_weight_utq(
            enc=enc, W=w_stack, H=h_stack, su_f32=su_f32, rate_x2=rx2, cb_id=cid,
            shared_H=False, return_wq=True, scale_refit=True,
        )
        if qres_b.Wq_orig is None:
            raise RuntimeError("Batched quantize_weight_utq returned Wq_orig=None")
        for b_pos, orig_i in enumerate(idxs):
            req = reqs[orig_i]
            tr_i = qres_b.trellis_i32[b_pos].contiguous()
            sc_i = qres_b.s_row_eff_f32[b_pos].contiguous()
            su_i = qres_b.su_i32[b_pos].contiguous() if getattr(qres_b.su_i32, "ndim", 1) > 1 else qres_b.su_i32
            wq_i = qres_b.Wq_orig[b_pos].detach().to(device=req.w_target.device, dtype=req.w_target.dtype)
            qres_i = SimpleNamespace(
                trellis_i32=tr_i, s_row_eff_f32=sc_i, su_i32=su_i,
                rate_x2=int(qres_b.rate_x2), cb_id=int(qres_b.cb_id),
                orig_shape=tuple(int(d) for d in req.w_target.shape),
                padded_shape=(int(tr_i.shape[0]) * 32, int(tr_i.shape[1]) * 8), Wq_orig=wq_i,
            )
            results[orig_i] = DiscreteProjectionResult(
                w_quant=wq_i, trellis_u32=tr_i, scales_f32=sc_i, signs_u32=su_i,
                rate_x2=int(qres_b.rate_x2), codebook_id=int(qres_b.cb_id), qres=qres_i,
            )
    return [r for r in results if r is not None]


def allocate_layer_error_weighted_expert_budgets(
    layer_mse_by_idx: Mapping[int, float], *, base_top_k: int, total_experts: int, min_k: int = 1
) -> dict[int, int]:
    """Allocate discrete `top_experts` Viterbi budgets proportional to pre-Stage-1 layer validation MSE."""
    if not layer_mse_by_idx or total_experts <= 0:
        return {}
    lids = sorted(int(k) for k in layer_mse_by_idx)
    eff_base = min(max(1, int(base_top_k)), int(total_experts))
    lo, hi = min(max(0, int(min_k)), eff_base), int(total_experts)
    total_budget = eff_base * len(lids)
    mses = {lid: max(0.0, float(layer_mse_by_idx[lid])) for lid in lids}
    mse_sum = sum(mses.values())
    if mse_sum <= 1e-18:
        return {lid: eff_base for lid in lids}

    budgets = {lid: max(lo, min(hi, int(round(total_budget * (mses[lid] / mse_sum))))) for lid in lids}
    ranked_hi = sorted(lids, key=lambda lid: (-mses[lid], lid))
    ranked_lo = sorted(lids, key=lambda lid: (mses[lid], lid))
    diff = total_budget - sum(budgets.values())
    while diff > 0:
        progressed = False
        for lid in ranked_hi:
            if diff > 0 and budgets[lid] < hi:
                budgets[lid] += 1
                diff -= 1
                progressed = True
        if not progressed:
            break
    while diff < 0:
        progressed = False
        for lid in ranked_lo:
            if diff < 0 and budgets[lid] > lo:
                budgets[lid] -= 1
                diff += 1
                progressed = True
        if not progressed:
            break
    return budgets


def preconditioned_discrete_target(
    key: str, w_q: Any, g_w: Any, *, v_second_moment: dict[str, Any], pv_step_counter: dict[str, int],
    beta2: float, eps: float, discrete_eta: float,
) -> Any:
    """Compute RMS-scaled Adam-preconditioned discrete PV target `W_q - eta * rms(W_q) * g / (sqrt(v_hat) + eps)`."""
    import torch

    step = pv_step_counter.get(key, 0) + 1
    pv_step_counter[key] = step
    g_f32 = g_w.detach().float().cpu()
    if key not in v_second_moment:
        v_second_moment[key] = (1.0 - beta2) * (g_f32 * g_f32)
    else:
        v_second_moment[key].mul_(beta2).addcmul_(g_f32, g_f32, value=(1.0 - beta2))
    v_hat = v_second_moment[key] / (1.0 - (beta2**step))
    precond_g = g_f32 / (torch.sqrt(v_hat) + eps)
    w_q_f32 = w_q.detach().float().cpu()
    w_rms = float(w_q_f32.pow(2).mean().sqrt().clamp_min(1e-6).item())
    return (w_q_f32 - float(discrete_eta) * w_rms * precond_g).to(dtype=w_q.dtype)


def select_discrete_experts(
    *, mspec: Any | None, tracked_projs: Sequence[Any], accum_grads: Mapping[str, Any],
    expert_energy: Mapping[int, float], config: Stage1Config, top_k_override: int | None = None,
) -> list[int]:
    """Select expert indices for discrete Viterbi projection (`dense_shared`, `top_experts`, or `all`)."""
    if mspec is None or config.discrete_scope == "dense_shared":
        return []
    if config.discrete_scope == "all":
        return list(range(mspec.num_experts))
    scores: dict[int, float] = {e: 0.0 for e in range(mspec.num_experts)}
    if config.expert_rank_metric == "activation_energy" and expert_energy:
        for e in range(mspec.num_experts):
            scores[e] = float(expert_energy.get(e, 0.0))
    else:
        for tp in tracked_projs:
            g = accum_grads.get(tp.target_name)
            if g is None:
                continue
            if tp.role in ("moe_stacked_gu", "moe_stacked_down"):
                n_e = min(mspec.num_experts, int(g.shape[0]))
                for e, nv in enumerate(g[:n_e].reshape(n_e, -1).norm(dim=-1).detach().cpu().tolist()):
                    scores[e] += float(nv)
            elif tp.expert_idx is not None:
                scores[tp.expert_idx] += float(g.norm().item())
    k_budget = int(top_k_override) if top_k_override is not None else int(config.top_k_experts)
    ranked = sorted(range(mspec.num_experts), key=lambda e: (-scores[e], e))
    return ranked[: min(max(1, k_budget), mspec.num_experts)]


def _read_base_and_scale(tp: Any, expert_idx: int | None, row_slice: slice | None) -> tuple[Any, Any, Any]:
    import torch

    with torch.no_grad():
        if is_row_scaled_linear(tp.module):
            bp = tp.module.weight
            return bp, bp.detach().clone(), tp.pmod.scale_mult.detach().clone()
        bp = getattr(tp.module.parametrizations, tp.attr).original
        if expert_idx is not None and bp.ndim == 3:
            rs = row_slice if row_slice is not None else slice(None)
            return bp, bp[expert_idx, rs, :].detach().clone(), tp.pmod.scale_mult[expert_idx, rs, :].detach().clone()
        return bp, bp.detach().clone(), tp.pmod.scale_mult.detach().clone()


def _write_base_and_scale(
    tp: Any, base_param: Any, expert_idx: int | None, row_slice: slice | None, w_val: Any, sc_val: Any | float
) -> None:
    import torch

    with torch.no_grad():
        if expert_idx is not None and base_param.ndim == 3:
            rs = row_slice if row_slice is not None else slice(None)
            base_param[expert_idx, rs, :].copy_(w_val)
            if isinstance(sc_val, float):
                tp.pmod.scale_mult[expert_idx, rs, :].fill_(sc_val)
            else:
                tp.pmod.scale_mult[expert_idx, rs, :].copy_(sc_val)
        else:
            base_param.copy_(w_val)
            if isinstance(sc_val, float):
                tp.pmod.scale_mult.fill_(sc_val)
            else:
                tp.pmod.scale_mult.copy_(sc_val)


def _collect_cycle_spec_groups(
    tracked_projs: Sequence[Any], targets: Any, accum_grads: Mapping[str, Any],
    sel_experts: Sequence[int], layer_pfx: str,
) -> list[list[dict[str, Any]]]:
    sel_set, mspec, groups = set(sel_experts), targets.moe_spec, []
    for tp in tracked_projs:
        g = accum_grads.get(tp.target_name)
        if g is None:
            continue
        if tp.role in ("dense", "shared_expert"):
            groups.append([{"tp": tp, "row_slice": None, "expert_idx": None, "sub_label": tp.target_name, "sub_prefix": tp.full_prefix, "role": tp.role, "grad_slice": g}])
        elif tp.role == "moe_stacked_gu" and sel_set and mspec is not None:
            inter, rel_exp = tp.inter_dim, mspec.experts_pfx[len(layer_pfx) + 1 :]
            groups.append([{"tp": tp, "row_slice": slice(0, inter), "expert_idx": e, "sub_label": f"{rel_exp}.{mspec.proj_names[0]}[{e}]", "sub_prefix": f"{mspec.experts_pfx}.{mspec.proj_names[0]}", "role": "moe_gate", "grad_slice": g[e, :inter, :]} for e in sel_experts])
            groups.append([{"tp": tp, "row_slice": slice(inter, 2 * inter), "expert_idx": e, "sub_label": f"{rel_exp}.{mspec.proj_names[1]}[{e}]", "sub_prefix": f"{mspec.experts_pfx}.{mspec.proj_names[1]}", "role": "moe_up", "grad_slice": g[e, inter:, :]} for e in sel_experts])
        elif tp.role == "moe_stacked_down" and sel_set and mspec is not None:
            rel_exp = mspec.experts_pfx[len(layer_pfx) + 1 :]
            groups.append([{"tp": tp, "row_slice": None, "expert_idx": e, "sub_label": f"{rel_exp}.{mspec.proj_names[2]}[{e}]", "sub_prefix": f"{mspec.experts_pfx}.{mspec.proj_names[2]}", "role": "moe_down", "grad_slice": g[e]} for e in sel_experts])
        elif tp.expert_idx is not None and tp.expert_idx in sel_set:
            groups.append([{"tp": tp, "row_slice": None, "expert_idx": tp.expert_idx, "sub_label": tp.target_name, "sub_prefix": tp.full_prefix, "role": tp.role, "grad_slice": g}])
    return groups


def attempt_discrete_updates_for_cycle(
    *, cycle: int, layer_idx: int, layer_pfx: str, tracked_projs: Sequence[Any], targets: Any,
    accum_grads: Mapping[str, Any], sel_experts: Sequence[int], config: Stage1Config, device: Any,
    current_val_loss: float, eval_val_fn: Callable[[], Any],
    lookup_proj_meta: Callable[[str], Mapping[str, Any]], resolve_proj_su_f32: Callable[[str, Mapping[str, Any]], Any],
    v_second_moment: dict[str, Any], pv_step_counter: dict[str, int],
    discrete_projector: DiscreteProjector | None, batched_discrete_projector: BatchedDiscreteProjector | None,
    discrete_events: list[dict[str, Any]], discrete_payloads: dict[str, DiscreteProjectionResult],
    max_rkl: float | None = None,
) -> tuple[float, int, int, int]:
    """Run all discrete projections for one PV cycle with batched expert Viterbi and monotonic rollback."""
    import torch

    attempted = accepted = rejected = 0
    for grp in _collect_cycle_spec_groups(tracked_projs, targets, accum_grads, sel_experts, layer_pfx):
        if not grp:
            continue
        prepared: list[tuple[dict[str, Any], Any, Any, Any, DiscreteProjectionRequest]] = []
        for sp in grp:
            e_idx, rs = sp["expert_idx"], sp["row_slice"]
            base_param, old_base, old_sc = _read_base_and_scale(sp["tp"], e_idx, rs)
            w_q = (old_base.float() * old_sc.float()).to(dtype=old_base.dtype)
            w_target = preconditioned_discrete_target(
                sp["sub_label"], w_q, sp["grad_slice"], v_second_moment=v_second_moment,
                pv_step_counter=pv_step_counter, beta2=float(config.precond_beta2),
                eps=float(config.precond_eps), discrete_eta=float(config.discrete_eta),
            ).to(device=device)
            pmeta = lookup_proj_meta(sp["sub_prefix"])
            rate_x2, cb_id = pmeta.get("rate_x2"), pmeta.get("codebook_id")
            if e_idx is not None:
                exp_rates, exp_cbs = pmeta.get("expert_bpw_x2"), pmeta.get("expert_codebook_id")
                if exp_rates is not None and e_idx < len(exp_rates):
                    rate_x2 = int(exp_rates[e_idx])
                if exp_cbs is not None and e_idx < len(exp_cbs):
                    cb_id = int(exp_cbs[e_idx])
            req = DiscreteProjectionRequest(
                layer_idx=layer_idx, target_name=sp["sub_label"], full_prefix=sp["sub_prefix"],
                w_target=w_target, w_current=w_q.to(device=device), expert_idx=e_idx, role=sp["role"],
                rate_x2=rate_x2, codebook_id=cb_id, su_f32=resolve_proj_su_f32(sp["sub_prefix"], pmeta),
                hessian_diag=v_second_moment.get(sp["sub_label"]),
            )
            prepared.append((sp, base_param, old_base, old_sc, req))

        reqs = [item[4] for item in prepared]
        if batched_discrete_projector is not None:
            proj_results = list(batched_discrete_projector(reqs))
        elif discrete_projector is not None:
            proj_results = [discrete_projector(r) for r in reqs]
        else:
            proj_results = default_utq_batched_discrete_projector(reqs, device=str(device))

        for (sp, base_param, old_base, old_sc, _req), res in zip(prepared, proj_results):
            attempted += 1
            val_before = current_val_loss
            cand_w = res.w_quant.detach().to(device=base_param.device, dtype=base_param.dtype)
            if tuple(cand_w.shape) != tuple(old_base.shape) or not bool(torch.isfinite(cand_w).all().item()):
                rejected += 1
                bad_r = f"shape_mismatch:{tuple(cand_w.shape)}!={tuple(old_base.shape)}" if tuple(cand_w.shape) != tuple(old_base.shape) else "non_finite_projection"
                discrete_events.append(DiscreteAcceptanceEvent(cycle, sp["sub_label"], sp["expert_idx"], val_before, float("nan"), float("nan"), False, bad_r).to_dict())
                continue
            _write_base_and_scale(sp["tp"], base_param, sp["expert_idx"], sp["row_slice"], cand_w, 1.0)
            eval_res = eval_val_fn()
            if isinstance(eval_res, tuple) and len(eval_res) == 2:
                val_after, rkl_after = float(eval_res[0]), float(eval_res[1])
            else:
                val_after, rkl_after = float(eval_res), None
            rkl_ok = True if (max_rkl is None or rkl_after is None) else (math.isfinite(rkl_after) and rkl_after <= float(max_rkl))
            is_acc = bool(math.isfinite(val_after) and val_after < val_before and rkl_ok)
            if is_acc:
                current_val_loss, accepted = val_after, accepted + 1
                discrete_payloads[sp["sub_prefix"] if sp["expert_idx"] is None else f"{sp['sub_prefix']}[{sp['expert_idx']}]"] = res
                reason = "improved"
            else:
                _write_base_and_scale(sp["tp"], base_param, sp["expert_idx"], sp["row_slice"], old_base, old_sc)
                rejected += 1
                if not math.isfinite(val_after):
                    reason = "non_finite_val_loss"
                elif not rkl_ok:
                    reason = "rkl_regression_rollback"
                else:
                    reason = "non_improving_rollback"
            discrete_events.append(
                DiscreteAcceptanceEvent(
                    cycle, sp["sub_label"], sp["expert_idx"], val_before, val_after,
                    (val_after - val_before) if math.isfinite(val_after) else float("nan"), is_acc, reason,
                ).to_dict()
            )
    return current_val_loss, attempted, accepted, rejected


__all__ = [
    "BatchedDiscreteProjector",
    "DiscreteAcceptanceEvent",
    "DiscreteProjectionRequest",
    "DiscreteProjectionResult",
    "DiscreteProjector",
    "allocate_layer_error_weighted_expert_budgets",
    "attempt_discrete_updates_for_cycle",
    "default_utq_batched_discrete_projector",
    "default_utq_discrete_projector",
    "preconditioned_discrete_target",
    "select_discrete_experts",
]
