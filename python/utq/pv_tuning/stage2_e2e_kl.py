# SPDX-License-Identifier: Apache-2.0
"""Hybrid Stage-2 end-to-end gradient-checkpointed logit KL polish for `utq.v1`."""
from __future__ import annotations

import math
import pathlib
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ..calibrate.discovery import _find_decoder_layers
from ..calibrate.stream import _extract_cpu_only_suffixes, _move_module_respecting_cpu_only
from ._row_scale import (
    _attach_row_scale_parametrization,
    _detach_all_row_scale_parametrizations,
    clamp_log_scale_bounds,
    wrap_linear_output_row_scale,
)
from ._seq_compat import clamp_micro_batch_for_vram
from .compressed_ops import DequantFn, is_compressed_linear
from .config import Stage2Config, apply_deterministic_mode
from .stage1_helpers import discover_norm_and_router_params, discover_stage1_projections
from .stage2_runtime import (
    CachedTopKLogits,
    NonFiniteTrainingError,
    _materialize_frozen_buffer_on_device,
    _materialize_frozen_param_on_device,
    _try_collate_chunk,
    bind_compressed_dense_linears,
    cache_teacher_topk_logits,
    compute_cached_topk_kl_loss,
    compute_exact_kl_loss,
    forward_model_logits,
    move_non_layer_modules,
    stage2_layer_runtime,
)

TeacherLogitsFn = Callable[[int, Any, bool], Any]


@dataclass
class Stage2StepMetric:
    step: int
    train_kl: float
    val_kl: float | None = None
    is_best: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Stage2Result:
    """Result and best monotonic continuous parameter state from Stage-2 E2E KL polish."""

    initial_val_kl: float
    best_val_kl: float
    final_val_kl: float
    improved: bool
    best_step: int
    steps_completed: int
    trainable_param_count: int
    grad_checkpointing_enabled: bool
    peak_vram_gib: float
    target_vram_ceiling_gib: float
    offload_frozen_layers: bool = False
    compressed_resident_active: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)
    updated_scale_multipliers: dict[str, Any] = field(default_factory=dict)
    updated_aux_params: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "initial_val_kl": self.initial_val_kl,
            "best_val_kl": self.best_val_kl,
            "final_val_kl": self.final_val_kl,
            "improved": self.improved,
            "best_step": self.best_step,
            "steps_completed": self.steps_completed,
            "trainable_param_count": self.trainable_param_count,
            "grad_checkpointing_enabled": self.grad_checkpointing_enabled,
            "offload_frozen_layers": self.offload_frozen_layers,
            "compressed_resident_active": self.compressed_resident_active,
            "peak_vram_gib": self.peak_vram_gib,
            "target_vram_ceiling_gib": self.target_vram_ceiling_gib,
            "history": list(self.history),
            "elapsed_s": self.elapsed_s,
        }


def _collect_stage2_trainable_params(
    student_model: Any,
    config: Stage2Config,
    *,
    device: Any,
    max_layers: int | None = None,
    proj_meta_by_layer: Mapping[int, Mapping[str, Any]] | None = None,
    compressed_checkpoint_dir: pathlib.Path | None = None,
    dequant_fn: DequantFn | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[Any], set[str]]:
    """Freeze weights and activate ONLY lightweight continuous Stage-2 params (`scale_mult`, norms, router)."""
    layer_pfx, layers_mod = _find_decoder_layers(student_model)
    n_use = len(layers_mod) if max_layers is None else min(len(layers_mod), int(max_layers))

    for p in student_model.parameters():
        p.requires_grad_(False)

    scale_params: dict[str, Any] = {}
    log_scale_keys: set[str] = set()
    aux_params: dict[str, Any] = {}

    if config.compressed_resident and compressed_checkpoint_dir is not None and config.optimize_scales:
        bound = bind_compressed_dense_linears(
            student_model, compressed_checkpoint_dir, device=device, max_layers=max_layers, dequant_fn=dequant_fn
        )
        for k, p in bound.items():
            p.requires_grad_(True)
            scale_params[k] = p
            log_scale_keys.add(k)

    for lid in range(n_use):
        lmod = layers_mod[lid]
        full_pfx = f"{layer_pfx}.{lid}"
        # Collect any already-installed `UTQCompressedLinear` modules first.
        for rel_m, sub in lmod.named_modules():
            if is_compressed_linear(sub) and config.optimize_scales:
                key = f"{full_pfx}.{rel_m}" if rel_m else full_pfx
                sub.log_scale_mult.requires_grad_(True)
                scale_params[key] = sub.log_scale_mult
                log_scale_keys.add(key)

        if config.optimize_scales:
            lmeta = proj_meta_by_layer.get(lid) if proj_meta_by_layer is not None else None
            allowed = set(lmeta.keys()) if lmeta else None
            targets, tracked = discover_stage1_projections(lmod, full_pfx, device=device, allowed_prefixes=allowed)
            for tp in tracked:
                if tp.full_prefix in scale_params:
                    continue
                tp.pmod.scale_mult.requires_grad_(True)
                if tp.role == "moe_stacked_down" and targets.moe_spec is not None:
                    scale_params[f"{targets.moe_spec.experts_pfx}.{targets.moe_spec.proj_names[2]}"] = tp.pmod.scale_mult
                else:
                    scale_params[tp.full_prefix] = tp.pmod.scale_mult

        for rel_k, p in discover_norm_and_router_params(
            lmod, optimize_norms=config.optimize_norms, optimize_router=config.optimize_router
        ).items():
            p.requires_grad_(True)
            aux_params[f"{full_pfx}.{rel_k}"] = p

    if config.optimize_norms:
        for pname, p in student_model.named_parameters():
            if ".parametrizations." in pname or pname in aux_params or pname.endswith((".scale_mult", ".log_scale_mult")):
                continue
            if "norm" in pname.lower() and p.ndim == 1 and not pname.startswith(f"{layer_pfx}."):
                p.requires_grad_(True)
                aux_params[pname] = p

    if config.optimize_embed_head_scales:
        head_mod = getattr(student_model, "lm_head", None)
        if head_mod is not None and hasattr(head_mod, "weight"):
            if "lm_head" in student_model._modules and getattr(head_mod.weight, "ndim", 0) == 2:
                wrapped_h = wrap_linear_output_row_scale(student_model, "lm_head", device=device, use_log_scale=False)
                wrapped_h.scale_mult.requires_grad_(True)
                scale_params["lm_head"] = wrapped_h.scale_mult
            else:
                pmod = _attach_row_scale_parametrization(head_mod, "weight", device=device)
                pmod.scale_mult.requires_grad_(True)
                scale_params["lm_head"] = pmod.scale_mult
        get_emb = getattr(student_model, "get_input_embeddings", None)
        if callable(get_emb):
            emb_mod = get_emb()
            if emb_mod is not None and hasattr(emb_mod, "weight"):
                pmod = _attach_row_scale_parametrization(emb_mod, "weight", device=device)
                pmod.scale_mult.requires_grad_(True)
                scale_params["embed_tokens"] = pmod.scale_mult

    trainable: list[Any] = []
    seen_ids: set[int] = set()
    for p in (*scale_params.values(), *aux_params.values()):
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            trainable.append(p)
    return scale_params, aux_params, trainable, log_scale_keys


def _iter_micro_batches(
    batches: Sequence[Any],
    cached_topk: Sequence[CachedTopKLogits] | None,
    start: int,
    micro_batch_size: int,
) -> list[tuple[Any, int, CachedTopKLogits | None, int]]:
    """Collate matching-shape docs or fall back to single-doc items for mixed sequence lengths."""
    n = len(batches)
    idxs = [(start + i) % n for i in range(micro_batch_size)]
    chosen = [batches[i] for i in idxs]
    collated = _try_collate_chunk(chosen)
    if collated is not None:
        mb, sizes = collated
        ct = _cached_topk_slice(cached_topk, start, micro_batch_size) if cached_topk is not None else None
        return [(mb, idxs[0], ct, max(1, sum(sizes)))]
    return [
        (batches[i], i, (cached_topk[i] if cached_topk is not None else None), 1)
        for i in idxs
    ]


def _cached_topk_slice(cached_list: Sequence[CachedTopKLogits], start: int, micro_batch_size: int) -> CachedTopKLogits:
    import torch

    n = len(cached_list)
    chosen = [cached_list[(start + i) % n] for i in range(micro_batch_size)]
    if len(chosen) == 1:
        return chosen[0]
    vocab, top_k = int(chosen[0].vocab_size), int(chosen[0].top_k)
    for item in chosen[1:]:
        if int(item.vocab_size) != vocab or int(item.top_k) != top_k:
            raise ValueError(f"Incompatible CachedTopKLogits in micro-batch: {(item.vocab_size, item.top_k)} != {(vocab, top_k)}")
    return CachedTopKLogits(
        torch.cat([c.top_vals_fp16 for c in chosen], dim=0).contiguous(),
        torch.cat([c.top_idx_int32 for c in chosen], dim=0).contiguous(),
        vocab, top_k,
    )


def run_stage2_e2e_kl(
    *,
    student_model: Any,
    train_batches: Sequence[Any],
    val_batches: Sequence[Any],
    config: Stage2Config,
    teacher_model: Any | None = None,
    teacher_logits_fn: TeacherLogitsFn | None = None,
    cached_train_topk: Sequence[CachedTopKLogits] | None = None,
    cached_val_topk: Sequence[CachedTopKLogits] | None = None,
    device: str = "cpu",
    max_layers: int | None = None,
    leave_parametrized_baked: bool = True,
    proj_meta_by_layer: Mapping[int, Mapping[str, Any]] | None = None,
    compressed_checkpoint_dir: str | pathlib.Path | None = None,
    dequant_fn: DequantFn | None = None,
    tui: Any | None = None,
) -> Stage2Result:
    """Run Hybrid Stage-2 full-model gradient-checkpointed E2E logit KL polish."""
    import torch

    if not train_batches:
        raise ValueError("train_batches must be non-empty for Stage-2 E2E KL polish.")
    if not val_batches:
        raise ValueError("val_batches must be non-empty for Stage-2 monotonic checkpoint selection.")
    has_cached = cached_train_topk is not None or cached_val_topk is not None
    if cached_train_topk is not None and len(cached_train_topk) != len(train_batches):
        raise ValueError(f"cached_train_topk length ({len(cached_train_topk)}) != train_batches length ({len(train_batches)}).")
    if cached_val_topk is not None and len(cached_val_topk) != len(val_batches):
        raise ValueError(f"cached_val_topk length ({len(cached_val_topk)}) != val_batches length ({len(val_batches)}).")
    if teacher_model is None and teacher_logits_fn is None and (cached_train_topk is None or cached_val_topk is None):
        raise ValueError("Stage-2 requires `teacher_model`, `teacher_logits_fn`, or both `cached_train_topk` and `cached_val_topk`.")
    if has_cached and (cached_train_topk is None) != (cached_val_topk is None):
        raise ValueError("Specify both `cached_train_topk` and `cached_val_topk`, or neither.")

    t0 = time.time()
    dev = torch.device(device)
    apply_deterministic_mode(config.seed, deterministic=config.deterministic)
    eff_mb = min(
        len(train_batches),
        clamp_micro_batch_for_vram(config.micro_batch_size, target_vram_ceiling_gib=config.target_vram_ceiling_gib, device=dev),
    )

    cpu_only_suffixes = _extract_cpu_only_suffixes(student_model)
    layer_pfx, layers_mod = _find_decoder_layers(student_model)
    if not config.offload_frozen_layers:
        _move_module_respecting_cpu_only(student_model, dev, cpu_only_suffixes)
    if teacher_model is not None:
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    ckpt_p = pathlib.Path(compressed_checkpoint_dir) if compressed_checkpoint_dir is not None else None
    scale_params, aux_params, trainable, log_scale_keys = _collect_stage2_trainable_params(
        student_model, config, device=dev, max_layers=max_layers,
        proj_meta_by_layer=proj_meta_by_layer, compressed_checkpoint_dir=ckpt_p, dequant_fn=dequant_fn,
    )
    if not trainable:
        raise ValueError("Stage-2 discovered 0 trainable continuous parameters.")
    trainable_count = sum(int(p.numel()) for p in trainable)
    trainable_ids = {id(p) for p in trainable}
    compressed_active = bool(log_scale_keys)

    layer_mod_ids = {id(layers_mod)} | {id(sub) for lm in layers_mod for sub in lm.modules()}
    non_layer_buf_ids = {
        id(b) for sub in student_model.modules() if id(sub) not in layer_mod_ids
        for b in sub._buffers.values() if b is not None
    }
    if config.offload_frozen_layers:
        move_non_layer_modules(student_model, layers_mod, dev, cpu_only_suffixes)
        with torch.no_grad():
            for p in trainable:
                if p.device != dev:
                    p.data = p.data.to(device=dev)

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    def _get_teacher_logits(batch_idx: int, batch: Any, *, is_val: bool) -> Any:
        if teacher_logits_fn is not None:
            return teacher_logits_fn(batch_idx, batch, is_val)
        assert teacher_model is not None
        with torch.no_grad():
            return forward_model_logits(teacher_model, batch, next(teacher_model.parameters()).device)

    def _snap() -> tuple[dict[str, Any], dict[str, Any]]:
        return (
            {k: p.detach().cpu().clone() for k, p in scale_params.items()},
            {k: p.detach().cpu().clone() for k, p in aux_params.items()},
        )

    def _restore(sn: tuple[dict[str, Any], dict[str, Any]]) -> None:
        with torch.no_grad():
            for k, p in scale_params.items():
                if k in sn[0]:
                    p.copy_(sn[0][k].to(device=p.device, dtype=p.dtype))
            for k, p in aux_params.items():
                if k in sn[1]:
                    p.copy_(sn[1][k].to(device=p.device, dtype=p.dtype))

    def _eval_val_kl() -> float:
        was_tr = student_model.training
        student_model.eval()
        total_kl = 0.0
        total_w = 0
        val_step = eff_mb if cached_val_topk is not None else 1
        try:
            with torch.no_grad():
                for v_start in range(0, len(val_batches), val_step):
                    val_mb = min(val_step, len(val_batches) - v_start)
                    items = _iter_micro_batches(val_batches, cached_val_topk, v_start, val_mb)
                    for mb, v_idx, mb_topk, item_w in items:
                        s_logits = forward_model_logits(student_model, mb, dev)
                        if mb_topk is not None:
                            kl = compute_cached_topk_kl_loss(s_logits, mb_topk, temperature=config.temperature)
                        else:
                            kl = compute_exact_kl_loss(
                                s_logits, _get_teacher_logits(v_idx, mb, is_val=True),
                                temperature=config.temperature, top_k_logits=config.top_k_logits,
                            )
                        total_kl += float(kl.item()) * float(item_w)
                        total_w += int(item_w)
        finally:
            if was_tr:
                student_model.train()
        mean_kl = total_kl / float(max(1, total_w))
        if not math.isfinite(mean_kl):
            raise NonFiniteTrainingError(f"Non-finite validation KL: {mean_kl!r}")
        return mean_kl

    def _lr_mult(step_i: int) -> float:
        tot = max(1, int(config.steps))
        warm = int(round(tot * float(config.warmup_fraction)))
        if warm > 0 and step_i <= warm:
            return float(step_i) / float(warm)
        prog = float(step_i - warm) / float(max(1, tot - warm))
        cos_v = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        lo = float(config.min_lr_ratio)
        return lo + (1.0 - lo) * cos_v

    seen_g: set[int] = set()
    g_scales: list[Any] = []
    g_aux: list[Any] = []
    g_router: list[Any] = []
    for k, p in scale_params.items():
        if id(p) in seen_g:
            continue
        seen_g.add(id(p))
        (g_aux if k in ("embed_tokens", "lm_head") else g_scales).append(p)
    for k, p in aux_params.items():
        if id(p) in seen_g:
            continue
        seen_g.add(id(p))
        low_k = k.lower()
        is_rt = "router" in low_k or "shared_expert_gate" in low_k or low_k.endswith((".gate.weight", ".gate.bias"))
        (g_router if is_rt else g_aux).append(p)
    param_groups = [
        {"params": ps, "lr": base_lr, "base_lr": base_lr}
        for ps, base_lr in (
            (g_scales, float(config.lr)),
            (g_aux, float(config.aux_lr)),
            (g_router, float(config.router_lr)),
        ) if ps
    ]
    init_anchors = {id(p): p.detach().float().clone() for p in trainable}
    anc_w = float(config.anchor_weight)
    opt = torch.optim.AdamW(param_groups, weight_decay=float(config.weight_decay))
    cursor, steps_completed, history = 0, 0, []
    try:
        with stage2_layer_runtime(
            layers_mod, layer_pfx=layer_pfx, trainable_ids=trainable_ids, non_layer_buf_ids=non_layer_buf_ids,
            cpu_only_suffixes=cpu_only_suffixes, device=dev,
            use_grad_checkpointing=bool(config.use_grad_checkpointing),
            offload_frozen_layers=bool(config.offload_frozen_layers),
        ):
            initial_val_kl = _eval_val_kl()
            best_val_kl, best_step, best_state = initial_val_kl, 0, _snap()
            if tui is not None:
                tui.update_stage("stage2", done=0, total=int(config.steps), detail=f"val_kl={initial_val_kl:.4f}")
            else:
                vram0 = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if (dev.type == "cuda" and torch.cuda.is_available()) else 0.0
                print(f"[pv-stage2] step 0/{int(config.steps)} val_kl={initial_val_kl:.6f} best={best_val_kl:.6f} peak_vram={vram0:.2f}GiB", file=sys.stderr, flush=True)

            student_model.train()
            for step in range(1, int(config.steps) + 1):
                lm = _lr_mult(step)
                for pg in opt.param_groups:
                    pg["lr"] = pg["base_lr"] * lm
                prev_state = _snap()
                opt.zero_grad(set_to_none=True)
                accum_kl = 0.0
                try:
                    for _acc in range(int(config.grad_accum_steps)):
                        b_start = cursor
                        items = _iter_micro_batches(train_batches, cached_train_topk, b_start, eff_mb)
                        cursor += eff_mb
                        w_tot = float(max(1, sum(it[3] for it in items)))
                        for mb, b_idx, mb_topk, item_w in items:
                            s_logits = forward_model_logits(student_model, mb, dev)
                            if mb_topk is not None:
                                kl = compute_cached_topk_kl_loss(s_logits, mb_topk, temperature=config.temperature)
                            else:
                                kl = compute_exact_kl_loss(
                                    s_logits, _get_teacher_logits(b_idx, mb, is_val=False),
                                    temperature=config.temperature, top_k_logits=config.top_k_logits,
                                )
                            scale_w = float(item_w) / w_tot
                            accum_kl += float(kl.detach().item()) * scale_w
                            (kl * (scale_w / float(config.grad_accum_steps))).backward()
                    if anc_w > 0.0:
                        anc_loss = sum(
                            ((p.float() - init_anchors[id(p)].to(device=p.device)).pow(2).sum() for p in trainable)
                        )
                        (anc_w * anc_loss).backward()

                    for p in trainable:
                        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                            raise NonFiniteTrainingError(f"Non-finite gradient detected at Stage-2 step {step}.")
                    torch.nn.utils.clip_grad_norm_(trainable, float(config.max_grad_norm))
                    opt.step()
                    with torch.no_grad():
                        for k, p in scale_params.items():
                            if not bool(torch.isfinite(p).all().item()):
                                raise NonFiniteTrainingError(f"Non-finite scale parameter at Stage-2 step {step}.")
                            if k in log_scale_keys:
                                clamp_log_scale_bounds(p, scale_min=config.scale_clip_min, scale_max=config.scale_clip_max)
                            else:
                                p.clamp_(min=float(config.scale_clip_min), max=float(config.scale_clip_max))
                        for p in aux_params.values():
                            if not bool(torch.isfinite(p).all().item()):
                                raise NonFiniteTrainingError(f"Non-finite aux parameter at Stage-2 step {step}.")
                except NonFiniteTrainingError:
                    _restore(best_state)
                    raise
                except Exception:
                    _restore(prev_state)
                    raise

                steps_completed = step
                mean_tr = accum_kl / float(config.grad_accum_steps)
                val_kl: float | None = None
                is_best = False
                if (step % int(config.eval_every) == 0) or (step == int(config.steps)):
                    try:
                        val_kl = _eval_val_kl()
                    except NonFiniteTrainingError:
                        _restore(best_state)
                        raise
                    if val_kl < best_val_kl:
                        best_val_kl, best_step, best_state, is_best = val_kl, step, _snap(), True
                    if tui is not None:
                        tui.update_stage("stage2", done=step, total=int(config.steps), detail=f"kl {initial_val_kl:.4f}->{best_val_kl:.4f}")
                    else:
                        cv = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if (dev.type == "cuda" and torch.cuda.is_available()) else 0.0
                        print(f"[pv-stage2] step {step}/{int(config.steps)} train_kl={mean_tr:.6f} val_kl={val_kl:.6f} best={best_val_kl:.6f} peak_vram={cv:.2f}GiB", file=sys.stderr, flush=True)
                history.append(Stage2StepMetric(step, mean_tr, val_kl, is_best).to_dict())

            _restore(best_state)
            final_val_kl = _eval_val_kl()
            updated_scales = {
                k: (torch.exp(v.detach().float().cpu()) if k in log_scale_keys else v.detach().float().cpu().squeeze(-1)).contiguous()
                for k, v in best_state[0].items()
            }
            updated_aux = {k: v.detach().cpu().clone() for k, v in best_state[1].items()}
    finally:
        student_model.eval()
        _detach_all_row_scale_parametrizations(student_model, leave_parametrized=bool(leave_parametrized_baked))
        for p in student_model.parameters():
            p.requires_grad_(False)

    peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if (dev.type == "cuda" and torch.cuda.is_available()) else 0.0
    return Stage2Result(
        initial_val_kl=initial_val_kl, best_val_kl=best_val_kl, final_val_kl=final_val_kl,
        improved=bool(best_val_kl < initial_val_kl), best_step=best_step, steps_completed=steps_completed,
        trainable_param_count=trainable_count, grad_checkpointing_enabled=bool(config.use_grad_checkpointing),
        peak_vram_gib=round(peak_vram, 4), target_vram_ceiling_gib=float(config.target_vram_ceiling_gib),
        offload_frozen_layers=bool(config.offload_frozen_layers), compressed_resident_active=compressed_active,
        history=history, updated_scale_multipliers=updated_scales, updated_aux_params=updated_aux,
        elapsed_s=round(time.time() - t0, 4),
    )


__all__ = [
    "CachedTopKLogits",
    "NonFiniteTrainingError",
    "Stage2Result",
    "Stage2StepMetric",
    "TeacherLogitsFn",
    "_materialize_frozen_buffer_on_device",
    "_materialize_frozen_param_on_device",
    "cache_teacher_topk_logits",
    "compute_cached_topk_kl_loss",
    "compute_exact_kl_loss",
    "run_stage2_e2e_kl",
]
