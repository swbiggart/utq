# SPDX-License-Identifier: Apache-2.0
"""Hybrid Stage-1 block-wise PV-Tuning (output-side row scaling, micro-batched AdamW, discrete PV)."""
from __future__ import annotations

import gc
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..calibrate.discovery import _find_decoder_layers
from ..calibrate.stream import (
    _extract_cpu_only_suffixes,
    _maybe_empty_cuda_cache,
    _move_module_respecting_cpu_only,
    _move_optional_module,
)
from ._row_scale import _detach_all_row_scale_parametrizations, is_row_scaled_linear
from ._seq_compat import (
    DualStreamDocState,
    capture_dual_stream_docs,
    clamp_micro_batch_for_vram,
    compute_stream_bytes_cpu,
    detect_fast_gdn_kernels,
    discover_sequential_layer_targets,
    get_peak_rss_gib,
    restore_layer_weights_inplace,
    swap_layer_weights_inplace,
)
from ._stage1_cache import build_prepared_stage1_chunks, live_vram_headroom_gib, resolve_stage1_chunk_cache_budgets
from .config import Stage1Config, apply_deterministic_mode
from .stage1_discrete import (
    BatchedDiscreteProjector,
    DiscreteProjectionResult,
    DiscreteProjector,
    allocate_layer_error_weighted_expert_budgets,
    attempt_discrete_updates_for_cycle,
    select_discrete_experts,
)
from .stage1_helpers import (
    advance_layer_stream,
    apply_stage1_updates_to_weight_map,
    call_layer_with_doc,
    capture_teacher_targets,
    discover_norm_and_router_params,
    discover_stage1_projections,
    eval_layer_subset,
    find_layer_router,
    group_batchable_chunks,
    lookup_proj_meta,
    split_train_val_indices,
)

# Backward-compatible private helper aliases used by stage2 and unit tests.
_call_layer_with_doc = call_layer_with_doc
_discover_norm_and_router_params = discover_norm_and_router_params
_discover_stage1_projections = discover_stage1_projections


@dataclass
class Stage1LayerResult:
    """Per-layer diagnostics and updated parameters emitted by Stage-1 block PV."""

    layer_idx: int
    train_loss_before: float
    train_loss_after: float
    val_loss_before: float
    val_loss_after: float
    routing_kl_before: float
    routing_kl_after: float
    discrete_attempted: int
    discrete_accepted: int
    discrete_rejected: int
    selected_experts: list[int] = field(default_factory=list)
    discrete_events: list[dict[str, Any]] = field(default_factory=list)
    scale_multipliers: dict[str, Any] = field(default_factory=dict)
    discrete_payloads: dict[str, DiscreteProjectionResult] = field(default_factory=dict)
    aux_param_updates: dict[str, Any] = field(default_factory=dict)
    effective_micro_batch_size: int = 1
    expert_budget_used: int = 0
    elapsed_s: float = 0.0
    peak_rss_gib: float = 0.0
    stream_bytes_cpu: int = 0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "train_loss_before": self.train_loss_before,
            "train_loss_after": self.train_loss_after,
            "val_loss_before": self.val_loss_before,
            "val_loss_after": self.val_loss_after,
            "routing_kl_before": self.routing_kl_before,
            "routing_kl_after": self.routing_kl_after,
            "discrete_attempted": self.discrete_attempted,
            "discrete_accepted": self.discrete_accepted,
            "discrete_rejected": self.discrete_rejected,
            "selected_experts": list(self.selected_experts),
            "discrete_events": list(self.discrete_events),
            "effective_micro_batch_size": self.effective_micro_batch_size,
            "expert_budget_used": self.expert_budget_used,
            "elapsed_s": self.elapsed_s,
            "peak_rss_gib": self.peak_rss_gib,
            "stream_bytes_cpu": self.stream_bytes_cpu,
        }


@dataclass
class Stage1Result:
    """Aggregate Stage-1 block-wise PV-Tuning result across all tuned layers."""

    layers: list[Stage1LayerResult]
    elapsed_s: float
    peak_rss_gib: float
    fast_gdn_kernels: dict[str, bool] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "layers_completed": len(self.layers),
            "total_discrete_attempted": sum(lr.discrete_attempted for lr in self.layers),
            "total_discrete_accepted": sum(lr.discrete_accepted for lr in self.layers),
            "total_discrete_rejected": sum(lr.discrete_rejected for lr in self.layers),
            "fast_gdn_kernels": dict(self.fast_gdn_kernels),
            "elapsed_s": self.elapsed_s,
            "peak_rss_gib": self.peak_rss_gib,
            "layers": [lr.to_summary_dict() for lr in self.layers],
        }


def _resolve_eval_micro_batch(req_mb: int, eff_mb: int, dev: Any, ceiling_gib: float) -> int:
    avail_gib = None if int(req_mb) < 4 else live_vram_headroom_gib(dev, ceiling_gib)
    if avail_gib is None:
        return eff_mb
    target = 16 if avail_gib >= 40.0 else (8 if avail_gib >= 20.0 else eff_mb)
    return clamp_micro_batch_for_vram(max(eff_mb, target), target_vram_ceiling_gib=ceiling_gib, device=dev)


def optimize_layer_block_pv(
    *,
    layer_idx: int,
    layer_pfx: str,
    layer_mod: Any,
    docs: Sequence[DualStreamDocState],
    config: Stage1Config,
    device: Any = "cpu",
    initial_student_weights: Mapping[str, Any] | None = None,
    teacher_layer_mod: Any | None = None,
    discrete_projector: DiscreteProjector | None = None,
    batched_discrete_projector: BatchedDiscreteProjector | None = None,
    proj_meta_by_prefix: Mapping[str, Mapping[str, Any]] | None = None,
    expert_budget_override: int | None = None,
    quiet_log: bool = False,
) -> Stage1LayerResult:
    """Run Hybrid Stage-1 block-wise PV optimization on a single decoder layer."""
    import torch

    t0 = time.time()
    dev = torch.device(device)
    apply_deterministic_mode(config.seed + int(layer_idx), deterministic=config.deterministic)
    train_idx, val_idx = split_train_val_indices(len(docs), config.val_fraction)
    eff_mb = clamp_micro_batch_for_vram(
        config.micro_batch_size, target_vram_ceiling_gib=config.target_vram_ceiling_gib, device=dev
    )
    eval_mb = _resolve_eval_micro_batch(config.micro_batch_size, eff_mb, dev, config.target_vram_ceiling_gib)
    proj_meta = proj_meta_by_prefix or {}
    resolved_su_cache: dict[Any, Any] = {}

    def _resolve_proj_su_f32(prefix: str, pmeta: Mapping[str, Any]) -> Any:
        raw_su = pmeta.get("su_f32")
        if raw_su is None or not callable(raw_su):
            return raw_su
        sk = (str(pmeta.get("shard_path")), str(pmeta.get("signs_key"))) if pmeta.get("shard_path") else prefix
        if sk not in resolved_su_cache:
            resolved_su_cache[sk] = raw_su()
        return resolved_su_cache[sk]

    t_layer = teacher_layer_mod if teacher_layer_mod is not None else layer_mod
    teacher_outputs_cpu, teacher_router_logits_cpu = capture_teacher_targets(t_layer, docs, layer_idx, dev, batch_size=eval_mb)

    saved_teacher_snaps: dict[str, Any] | None = None
    if initial_student_weights is not None:
        saved_teacher_snaps = swap_layer_weights_inplace(layer_mod, initial_student_weights, layer_pfx=layer_pfx)

    orig_req_grad = {name: p.requires_grad for name, p in layer_mod.named_parameters()}
    for p in layer_mod.parameters():
        p.requires_grad_(False)

    allowed_prefixes = set(proj_meta.keys()) if proj_meta else None
    targets, tracked_projs = discover_stage1_projections(
        layer_mod, layer_pfx, device=dev, allowed_prefixes=allowed_prefixes
    )
    aux_params = discover_norm_and_router_params(
        layer_mod, optimize_norms=config.optimize_norms, optimize_router=config.optimize_router
    )
    saved_aux_snaps = (
        {k: p.detach().cpu().clone() for k, p in aux_params.items()}
        if saved_teacher_snaps is not None
        else None
    )
    for p in aux_params.values():
        p.requires_grad_(True)
    for tp in tracked_projs:
        tp.pmod.scale_mult.requires_grad_(bool(config.optimize_scales))

    s_router_info = find_layer_router(layer_mod)

    def _is_router_key(key: str) -> bool:
        low = key.lower()
        return "router" in low or "shared_expert_gate" in low or low.endswith((".gate.weight", ".gate.bias"))

    train_mb_boost, val_cache_bytes, train_cache_bytes = resolve_stage1_chunk_cache_budgets(dev, config.target_vram_ceiling_gib)
    train_mb = eff_mb if int(config.micro_batch_size) < 4 else clamp_micro_batch_for_vram(
        max(eff_mb, train_mb_boost), target_vram_ceiling_gib=config.target_vram_ceiling_gib, device=dev
    )
    val_chunks = group_batchable_chunks(docs, val_idx, layer_idx, eval_mb)
    train_chunks = group_batchable_chunks(docs, train_idx, layer_idx, train_mb)
    prepared_map: dict[Any, Any] = {}

    try:
        prepared_map.update(build_prepared_stage1_chunks(
            docs, val_chunks, layer_idx, teacher_outputs_cpu, teacher_router_logits_cpu, dev, max_gpu_bytes=val_cache_bytes,
        ))
        prepared_map.update(build_prepared_stage1_chunks(
            docs, train_chunks, layer_idx, teacher_outputs_cpu, teacher_router_logits_cpu, dev, max_gpu_bytes=train_cache_bytes,
        ))
        def _eval_sub(indices: Sequence[int], *, with_grad: bool = False) -> tuple[Any, float]:
            return eval_layer_subset(
                layer_mod=layer_mod, layer_idx=layer_idx, docs=docs, indices=indices,
                teacher_outputs_cpu=teacher_outputs_cpu, teacher_router_logits_cpu=teacher_router_logits_cpu,
                s_router_info=s_router_info, routing_kl_weight=config.routing_kl_weight,
                device=dev, with_grad=with_grad, prepared_chunk=prepared_map.get(tuple(indices)),
            )

        def _eval_scalar(indices: Sequence[int]) -> tuple[float, float]:
            loss_sum, rkl_sum, n_tot = 0.0, 0.0, 0
            chs = val_chunks if indices is val_idx else (train_chunks if indices is train_idx else group_batchable_chunks(docs, indices, layer_idx, eval_mb))
            for ch in chs:
                lt, rk = _eval_sub(ch, with_grad=False)
                loss_sum += float(lt.item()) * len(ch)
                rkl_sum += float(rk) * len(ch)
                n_tot += len(ch)
            return loss_sum / float(max(1, n_tot)), rkl_sum / float(max(1, n_tot))

        def _snapshot_cont() -> tuple[dict[str, Any], dict[str, Any]]:
            return (
                {tp.target_name: tp.pmod.scale_mult.detach().cpu().clone() for tp in tracked_projs},
                {k: p.detach().cpu().clone() for k, p in aux_params.items()},
            )

        def _restore_cont(snap: tuple[dict[str, Any], dict[str, Any]]) -> None:
            sc_snap, aux_snap = snap
            with torch.no_grad():
                for tp in tracked_projs:
                    if tp.target_name in sc_snap:
                        tp.pmod.scale_mult.copy_(sc_snap[tp.target_name].to(device=dev))
                for k, p in aux_params.items():
                    if k in aux_snap:
                        p.copy_(aux_snap[k].to(device=dev, dtype=p.dtype))

        train_loss_before, _ = _eval_scalar(train_idx)
        val_loss_before, rkl_before = _eval_scalar(val_idx)
        current_val_loss = val_loss_before
        v_second_moment: dict[str, Any] = {}
        pv_step_counter: dict[str, int] = {}
        discrete_events: list[dict[str, Any]] = []
        discrete_payloads: dict[str, DiscreteProjectionResult] = {}
        disc_att = disc_acc = disc_rej = 0
        selected_experts_final: list[int] = []
        init_cont_ref: dict[int, Any] = {}
        if config.optimize_scales:
            for tp in tracked_projs:
                init_cont_ref[id(tp.pmod.scale_mult)] = tp.pmod.scale_mult.detach().float().clone()
        for p in aux_params.values():
            init_cont_ref[id(p)] = p.detach().float().clone()
        rkl_ceil = max(rkl_before * float(config.max_rkl_regression_ratio), rkl_before + 1e-4)

        def _run_continuous_adamw(n_steps: int) -> None:
            nonlocal current_val_loss
            sc_params = [tp.pmod.scale_mult for tp in tracked_projs] if config.optimize_scales else []
            rt_params = [p for k, p in aux_params.items() if _is_router_key(k)]
            rt_ids = {id(p) for p in rt_params}
            nm_params = [p for p in aux_params.values() if id(p) not in rt_ids]
            cont_params: list[Any] = sc_params + nm_params + rt_params
            if not cont_params or n_steps <= 0:
                return
            groups = [
                g for g in (
                    {"params": sc_params, "lr": float(config.lr_continuous)},
                    {"params": nm_params, "lr": float(config.lr_continuous)},
                    {"params": rt_params, "lr": float(config.router_lr)},
                ) if g["params"]
            ]
            aw = float(config.anchor_weight)
            best_snap, best_val = _snapshot_cont(), current_val_loss
            opt = torch.optim.AdamW(groups, weight_decay=float(config.weight_decay))
            n_tr = float(len(train_idx))
            for _step in range(n_steps):
                opt.zero_grad(set_to_none=True)
                for ch in train_chunks:
                    loss_ch, _ = _eval_sub(ch, with_grad=True)
                    lval = float(loss_ch.detach().item())
                    if not math.isfinite(lval):
                        _restore_cont(best_snap)
                        raise ValueError(f"Non-finite Stage-1 continuous loss on layer {layer_idx}: {lval!r}")
                    (loss_ch * (float(len(ch)) / n_tr)).backward()
                if aw > 0.0:
                    anc = sum(((p.float() - init_cont_ref[id(p)].to(device=p.device)).pow(2).sum() for p in cont_params))
                    (aw * anc).backward()
                for p in cont_params:
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        _restore_cont(best_snap)
                        raise ValueError(f"Non-finite Stage-1 gradient on layer {layer_idx}")
                torch.nn.utils.clip_grad_norm_(cont_params, float(config.max_grad_norm))
                opt.step()
                with torch.no_grad():
                    for tp in tracked_projs:
                        tp.pmod.scale_mult.clamp_(min=float(config.scale_clip_min), max=float(config.scale_clip_max))
                val_now, rkl_now = _eval_scalar(val_idx)
                if math.isfinite(val_now) and val_now < best_val and rkl_now <= rkl_ceil:
                    best_val, best_snap = val_now, _snapshot_cont()
            _restore_cont(best_snap)
            current_val_loss = best_val

        def _compute_w_eff_grads_and_energy() -> tuple[dict[str, Any], dict[int, float]]:
            accum_grads: dict[str, Any] = {}
            expert_energy: dict[int, float] = {}
            mspec, e_hook = targets.moe_spec, None
            if mspec is not None and config.expert_rank_metric == "activation_energy" and mspec.layout == "stacked":
                if callable(getattr(mspec.experts_mod, "register_forward_pre_hook", None)):
                    def _energy_cb(_m: Any, inp: Any) -> None:
                        with torch.no_grad():
                            if len(inp) >= 2 and torch.is_tensor(inp[0]) and torch.is_tensor(inp[1]):
                                x2 = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                                idx2 = inp[1].detach().reshape(-1, inp[1].shape[-1])
                                tok_en = (x2 * x2).sum(dim=-1)
                                for k_i in range(idx2.shape[-1]):
                                    for e_id in range(mspec.num_experts):
                                        mask = idx2[:, k_i] == e_id
                                        if bool(mask.any().item()):
                                            expert_energy[e_id] = expert_energy.get(e_id, 0.0) + float(tok_en[mask].sum().item())

                    e_hook = mspec.experts_mod.register_forward_pre_hook(_energy_cb)
            for tp in tracked_projs:
                tp.pmod.enable_grad_capture()
            try:
                n_tr, g_dev = float(len(train_idx)), (dev if train_cache_bytes > 0 else "cpu")
                for ch in train_chunks:
                    loss_ch, _ = _eval_sub(ch, with_grad=True)
                    (loss_ch * (float(len(ch)) / n_tr)).backward()
                    for tp in tracked_projs:
                        if is_row_scaled_linear(tp.module):
                            for g_t in tp.pmod.captured_w_eff_grads:
                                g_f32 = g_t.detach().to(device=g_dev, dtype=torch.float32)
                                accum_grads[tp.target_name] = g_f32.clone() if tp.target_name not in accum_grads else accum_grads[tp.target_name].add_(g_f32)
                            tp.pmod.captured_w_eff_grads.clear()
                        else:
                            for w_t in tp.pmod.captured_w_effs:
                                if w_t.grad is not None:
                                    g_f32 = w_t.grad.detach().to(device=g_dev, dtype=torch.float32)
                                    accum_grads[tp.target_name] = g_f32.clone() if tp.target_name not in accum_grads else accum_grads[tp.target_name].add_(g_f32)
                            tp.pmod.captured_w_effs.clear()
                    layer_mod.zero_grad(set_to_none=True)
            finally:
                for tp in tracked_projs:
                    tp.pmod.disable_grad_capture()
                if e_hook is not None:
                    e_hook.remove()
            return accum_grads, expert_energy
        _run_continuous_adamw(config.continuous_steps)
        for cycle in range(config.pv_cycles):
            accum_grads, expert_energy = _compute_w_eff_grads_and_energy()
            sel_experts = select_discrete_experts(
                mspec=targets.moe_spec, tracked_projs=tracked_projs, accum_grads=accum_grads,
                expert_energy=expert_energy, config=config, top_k_override=expert_budget_override,
            )
            selected_experts_final = list(sel_experts)
            current_val_loss, c_att, c_acc, c_rej = attempt_discrete_updates_for_cycle(
                cycle=cycle, layer_idx=layer_idx, layer_pfx=layer_pfx,
                tracked_projs=tracked_projs, targets=targets, accum_grads=accum_grads,
                sel_experts=sel_experts, config=config, device=dev,
                current_val_loss=current_val_loss, eval_val_fn=lambda: _eval_scalar(val_idx),
                lookup_proj_meta=lambda p: lookup_proj_meta(proj_meta, p), resolve_proj_su_f32=_resolve_proj_su_f32,
                v_second_moment=v_second_moment, pv_step_counter=pv_step_counter,
                discrete_projector=discrete_projector, batched_discrete_projector=batched_discrete_projector,
                discrete_events=discrete_events, discrete_payloads=discrete_payloads,
                max_rkl=rkl_ceil,
            )
            disc_att += c_att
            disc_acc += c_acc
            disc_rej += c_rej
            accum_grads.clear()
            _run_continuous_adamw(config.continuous_steps)

        train_loss_after, _ = _eval_scalar(train_idx)
        val_loss_after, rkl_after = _eval_scalar(val_idx)

        scale_multipliers: dict[str, Any] = {}
        for tp in tracked_projs:
            sc = tp.pmod.scale_mult.detach().float().cpu().squeeze(-1).contiguous()
            if tp.role == "moe_stacked_gu" and targets.moe_spec is not None:
                mspec, inter = targets.moe_spec, tp.inter_dim
                scale_multipliers[f"{mspec.experts_pfx}.{mspec.proj_names[0]}"] = sc[:, :inter].contiguous()
                scale_multipliers[f"{mspec.experts_pfx}.{mspec.proj_names[1]}"] = sc[:, inter:].contiguous()
            elif tp.role == "moe_stacked_down" and targets.moe_spec is not None:
                scale_multipliers[f"{targets.moe_spec.experts_pfx}.{targets.moe_spec.proj_names[2]}"] = sc.contiguous()
            else:
                scale_multipliers[tp.full_prefix] = sc.contiguous()
        aux_updates = {f"{layer_pfx}.{k}": p.detach().cpu().clone() for k, p in aux_params.items()}
    finally:
        prepared_map.clear()
        _detach_all_row_scale_parametrizations(layer_mod, leave_parametrized=(saved_teacher_snaps is None))
        if saved_teacher_snaps is not None:
            restore_layer_weights_inplace(layer_mod, saved_teacher_snaps)
        if saved_aux_snaps is not None:
            with torch.no_grad():
                for k, p in aux_params.items():
                    if k in saved_aux_snaps:
                        p.copy_(saved_aux_snaps[k].to(device=p.device, dtype=p.dtype))
        for name, p in layer_mod.named_parameters():
            if name in orig_req_grad:
                p.requires_grad_(orig_req_grad[name])

    elapsed_layer = round(time.time() - t0, 4)
    if not quiet_log:
        print(
            f"[pv-stage1] L{int(layer_idx):02d} val {val_loss_before:.6f}->{val_loss_after:.6f} "
            f"rkl {rkl_before:.4f}->{rkl_after:.4f} disc {disc_acc}/{disc_att} mb={train_mb} ({elapsed_layer:.1f}s)",
            file=sys.stderr, flush=True,
        )
    return Stage1LayerResult(
        layer_idx=int(layer_idx), train_loss_before=train_loss_before, train_loss_after=train_loss_after,
        val_loss_before=val_loss_before, val_loss_after=val_loss_after,
        routing_kl_before=rkl_before, routing_kl_after=rkl_after,
        discrete_attempted=disc_att, discrete_accepted=disc_acc, discrete_rejected=disc_rej,
        selected_experts=selected_experts_final, discrete_events=discrete_events,
        scale_multipliers=scale_multipliers, discrete_payloads=discrete_payloads,
        aux_param_updates=aux_updates, effective_micro_batch_size=train_mb,
        expert_budget_used=len(selected_experts_final), elapsed_s=elapsed_layer,
        peak_rss_gib=get_peak_rss_gib(), stream_bytes_cpu=compute_stream_bytes_cpu(docs),
    )


def run_stage1_block_pv(
    *,
    teacher_model: Any,
    student_model: Any | None = None,
    cal_docs: Sequence[Any],
    config: Stage1Config,
    device: str = "cpu",
    max_layers: int | None = None,
    student_weights_by_layer: Mapping[int, Mapping[str, Any]] | Callable[[int, Any], Mapping[str, Any]] | None = None,
    discrete_projector: DiscreteProjector | None = None,
    batched_discrete_projector: BatchedDiscreteProjector | None = None,
    before_layer: Callable[[int, Any], None] | None = None,
    after_layer: Callable[[int, Any, Stage1LayerResult], None] | None = None,
    evict_layer: Callable[[int, Any], None] | None = None,
    proj_meta_by_layer: Mapping[int, Mapping[str, Mapping[str, Any]]] | Callable[[int], Mapping[str, Mapping[str, Any]] | None] | None = None,
    layer_mse_hints: Mapping[int, float] | None = None,
    tui: Any | None = None,
) -> Stage1Result:
    """Stream decoder layers one-by-one running Hybrid Stage-1 block PV."""
    import torch

    t0 = time.time()
    dev = torch.device(device)
    gdn_info = detect_fast_gdn_kernels() if config.use_fast_gdn_kernels else {"causal_conv1d": False, "fla": False}
    layer_pfx, t_layers = _find_decoder_layers(teacher_model)
    n_total = len(t_layers)
    if n_total == 0:
        return Stage1Result(layers=[], elapsed_s=0.0, peak_rss_gib=get_peak_rss_gib(), fast_gdn_kernels=gdn_info)

    s_layers = None
    if student_model is not None:
        _s_pfx, s_layers = _find_decoder_layers(student_model)
        if len(s_layers) != n_total:
            raise ValueError(f"Teacher layers ({n_total}) != student layers ({len(s_layers)})")

    last_lid = (n_total - 1) if max_layers is None else min(n_total - 1, int(max_layers) - 1)
    cpu_only_suffixes = _extract_cpu_only_suffixes(teacher_model)
    docs = capture_dual_stream_docs(
        model=teacher_model, layers_mod=t_layers, layer_pfx=layer_pfx,
        max_stream_lid=last_lid, cal_docs=list(cal_docs),
    )
    ple_seen: set[tuple[int, int]] = set()
    ple_tensors = []
    for doc in docs:
        for lc in (doc.layer_calls or {}).values():
            ref = (getattr(lc, "kwargs", None) or {}).get("ple_input_ids")
            if ref is not None and hasattr(ref, "tid") and (k := (id(doc.tensor_pool), ref.tid)) not in ple_seen:
                ple_seen.add(k)
                if (t_p := doc.tensor_pool.get(ref.tid)) is not None:
                    ple_tensors.append(t_p)
    if ple_tensors:
        warmed_ids: set[int] = set()
        for sub in teacher_model.modules():
            if id(sub) not in warmed_ids and callable(warm_fn := getattr(sub, "warm_id_cache", None)):
                warmed_ids.add(id(sub))
                try:
                    warm_fn(ple_tensors)
                except (IndexError, ValueError):
                    pass

    expert_budgets: dict[int, int] = {}
    if config.layer_error_weighted_experts and layer_mse_hints and config.discrete_scope == "top_experts":
        first_mspec = discover_sequential_layer_targets(t_layers[0], f"{layer_pfx}.0").moe_spec
        if first_mspec is not None:
            expert_budgets = allocate_layer_error_weighted_expert_budgets(
                layer_mse_hints, base_top_k=config.top_k_experts, total_experts=first_mspec.num_experts
            )

    layer_results: list[Stage1LayerResult] = []
    try:
        for lid in range(last_lid + 1):
            t_mod, s_mod = t_layers[lid], (s_layers[lid] if s_layers is not None else t_layers[lid])
            full_pfx = f"{layer_pfx}.{lid}"
            if tui is not None:
                tui.layer_start(lid, stage_key="stage1")
            try:
                if before_layer is not None:
                    before_layer(lid, t_mod)
                _move_module_respecting_cpu_only(t_mod, dev, cpu_only_suffixes, prefix=full_pfx)
                if s_mod is not t_mod:
                    _move_module_respecting_cpu_only(s_mod, dev, cpu_only_suffixes, prefix=full_pfx)

                init_w = (
                    student_weights_by_layer(lid, s_mod) if callable(student_weights_by_layer)
                    else (student_weights_by_layer.get(lid) if student_weights_by_layer is not None else None)
                )
                lmeta = (
                    proj_meta_by_layer(lid) if callable(proj_meta_by_layer)
                    else (proj_meta_by_layer or {}).get(lid)
                )
                lres = optimize_layer_block_pv(
                    layer_idx=lid, layer_pfx=full_pfx, layer_mod=s_mod, docs=docs, config=config, device=dev,
                    initial_student_weights=init_w if s_mod is t_mod else None,
                    teacher_layer_mod=t_mod if s_mod is not t_mod else None,
                    discrete_projector=discrete_projector, batched_discrete_projector=batched_discrete_projector,
                    proj_meta_by_prefix=lmeta, expert_budget_override=expert_budgets.get(lid),
                    quiet_log=(tui is not None),
                )

                adv_mb = _resolve_eval_micro_batch(
                    config.micro_batch_size,
                    clamp_micro_batch_for_vram(config.micro_batch_size, target_vram_ceiling_gib=config.target_vram_ceiling_gib, device=dev),
                    dev, config.target_vram_ceiling_gib,
                )
                advance_layer_stream(t_mod, docs, lid, dev, attr="clean_hidden_cpu", batch_size=adv_mb, pop_call=False)
                if s_mod is not t_mod:
                    advance_layer_stream(s_mod, docs, lid, dev, attr="quant_hidden_cpu", batch_size=adv_mb, pop_call=True)
                elif init_w is not None:
                    sw_updated = apply_stage1_updates_to_weight_map(init_w, lres, full_pfx)
                    snaps = swap_layer_weights_inplace(s_mod, sw_updated, layer_pfx=full_pfx)
                    try:
                        advance_layer_stream(s_mod, docs, lid, dev, attr="quant_hidden_cpu", batch_size=adv_mb, pop_call=True)
                    finally:
                        restore_layer_weights_inplace(s_mod, snaps)
                else:
                    for doc in docs:
                        doc.quant_hidden_cpu = doc.clean_hidden_cpu
                        doc.layer_calls.pop(lid, None)

                layer_results.append(lres)
                if tui is not None:
                    acc_pct = (100.0 * lres.discrete_accepted / lres.discrete_attempted) if lres.discrete_attempted else 0.0
                    tui.layer_done(
                        lid, elapsed_s=lres.elapsed_s, stage_key="stage1",
                        detail=f"val {lres.val_loss_before:.4f}->{lres.val_loss_after:.4f} disc {acc_pct:.0f}%",
                    )
                if after_layer is not None:
                    after_layer(lid, s_mod, lres)
            finally:
                _move_optional_module(t_mod, "cpu")
                if s_mod is not t_mod:
                    _move_optional_module(s_mod, "cpu")
                if evict_layer is not None:
                    evict_layer(lid, t_mod)
                _maybe_empty_cuda_cache(dev)
            gc.collect()
    finally:
        docs.clear()
        gc.collect()
        _maybe_empty_cuda_cache(dev)

    return Stage1Result(
        layers=layer_results, elapsed_s=round(time.time() - t0, 4),
        peak_rss_gib=get_peak_rss_gib(), fast_gdn_kernels=gdn_info,
    )


__all__ = [
    "Stage1LayerResult", "Stage1Result", "_call_layer_with_doc", "_discover_norm_and_router_params",
    "_discover_stage1_projections", "optimize_layer_block_pv", "run_stage1_block_pv",
]
