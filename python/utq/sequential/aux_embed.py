# SPDX-License-Identifier: Apache-2.0
"""Post-decoder `embed`/`lm_head` capture, quantization, and finalize helpers for `utq.sequential`."""
from __future__ import annotations

import pathlib
import time
from typing import Any, Mapping

from .._core.discovery import discover_layer_prefix
from .._core.shard import format_seed_hex
from .._core.target_coverage import has_source, selected_targets, source_headers
from ..calibrate.post_layer import _locate_post_layer_modules, apply_post_layer_modules
from ..pack import finalize_utq_dir


def capture_lm_head_from_final_stream(
    *,
    model: Any,
    final_clean_tensors: list[Any],
    device: Any,
    lm_head_mod: Any,
    lm_head_acc: Any,
    layer_pfx: str | None = None,
) -> None:
    """Capture `lm_head` Hessian/Fisher by running post-layer mixer/norm + `lm_head` on cached clean hidden states."""
    import torch

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    post_mods = _locate_post_layer_modules(model, layer_pfx=layer_pfx)
    all_mods = [*post_mods, lm_head_mod]
    prev_devs = [next((p.device for p in m.parameters()), None) for m in all_mods]
    target_dtype = next((p.dtype for m in all_mods for p in m.parameters() if p.is_floating_point()), None)
    try:
        for mod, pdev in zip(all_mods, prev_devs):
            if pdev != dev:
                mod.to(dev)
        lm_w = getattr(lm_head_mod, "weight", None)
        exp_in = int(lm_w.shape[1]) if (lm_w is not None and lm_w.ndim == 2) else None
        with torch.no_grad():
            for h_raw in final_clean_tensors:
                h = h_raw.to(dev, non_blocking=False) if getattr(h_raw, "device", None) != dev else h_raw
                if target_dtype is not None and h.is_floating_point() and h.dtype != target_dtype:
                    h = h.to(dtype=target_dtype)
                h = apply_post_layer_modules(h, post_mods)
                if exp_in is not None and int(h.shape[-1]) != exp_in:
                    raise ValueError(
                        f"Post-layer output width {int(h.shape[-1])} does not match lm_head input width {exp_in} "
                        f"(layer_pfx={layer_pfx!r}, post_mods={[type(m).__name__ for m in post_mods]})"
                    )
                logits = lm_head_mod(h)
                lm_head_acc.update(h, logits=logits)
    finally:
        for mod, pdev in zip(all_mods, prev_devs):
            if pdev is not None and pdev != dev:
                mod.to(pdev)
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_sequential_aux_embed_head(
    *,
    cfg: Any,
    model: Any,
    cal_docs: list[Any],
    device: Any,
    target_rate_specs: Mapping[str, Any],
    primary_gid: int,
    enc: Any | None,
    enc_dev_kind: str,
    model_fp: str,
    enc_tag: str,
    final_clean_tensors: list[Any] | None = None,
    layer_pfx: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Capture optional `lm_head` Hessian/Fisher and quantize `embed`/`lm_head` shards after decoder layers."""
    specs = dict(target_rate_specs)
    need_embed = any(getattr(tr, "embed_rx2", None) is not None for tr in specs.values())
    need_lm = any(getattr(tr, "lm_head_rx2", None) is not None for tr in specs.values())
    cap_hess = bool(getattr(cfg, "capture_lm_head_hessian", False))
    cap_fish = bool(getattr(cfg, "capture_lm_head_fisher", False))
    if not (need_embed or need_lm or cap_hess or cap_fish):
        return {}

    from ..calibrate.hessians import (
        LmHeadHessianAccumulator,
        discover_lm_head,
        log_lm_head_skip,
        save_lm_head_fisher,
        save_lm_head_hessian,
    )
    from ..calibrate.hybrid import capture_lm_head_only, quantize_calibrated_lm_heads

    lm_head_acc: LmHeadHessianAccumulator | None = None
    if (need_lm or cap_hess or cap_fish) and getattr(cfg, "lm_head_hessian", None) is None:
        lm_pfx, lm_mod, lm_reason = discover_lm_head(model, getattr(cfg, "model_dir", None))
        if lm_mod is not None:
            want_fisher = bool(
                cap_fish
                or (
                    need_lm
                    and not getattr(cfg, "no_lm_head_fisher", False)
                    and getattr(cfg, "lm_head_fisher", None) is None
                )
            )
            lm_head_acc = LmHeadHessianAccumulator(lm_pfx or "lm_head", capture_fisher=want_fisher)
            if final_clean_tensors:
                capture_lm_head_from_final_stream(
                    model=model,
                    final_clean_tensors=final_clean_tensors,
                    device=device,
                    lm_head_mod=lm_mod,
                    lm_head_acc=lm_head_acc,
                    layer_pfx=layer_pfx,
                )
                final_clean_tensors.clear()
            else:
                capture_lm_head_only(
                    model=model,
                    cal_docs=cal_docs,
                    device=device,
                    lm_head_mod=lm_mod,
                    lm_head_acc=lm_head_acc,
                )
            save_h_dir = getattr(cfg, "save_hessians_dir", None)
            if save_h_dir is not None:
                save_p = pathlib.Path(save_h_dir)
                save_p.mkdir(parents=True, exist_ok=True)
                h_lm, n_toks, h_dim = lm_head_acc.finalize()
                save_lm_head_hessian(
                    save_p, h_lm, prefix=lm_head_acc.prefix, n_tokens=n_toks, hidden_size=h_dim
                )
                f_res = lm_head_acc.finalize_fisher()
                if f_res is not None:
                    f_lm, f_toks, v_dim = f_res
                    save_lm_head_fisher(
                        save_p, f_lm, prefix=lm_head_acc.prefix, n_tokens=f_toks, vocab_size=v_dim
                    )
        else:
            log_lm_head_skip(lm_pfx, lm_reason)

    backend = "metal" if str(enc_dev_kind).strip().lower() in ("mps", "metal") else "cuda"
    so_path = getattr(enc, "so_path", None) if enc is not None else None
    metal_dylib = getattr(enc, "dylib_path", None) if enc is not None else None
    metal_shader = getattr(enc, "shader_path", None) if enc is not None else None
    return quantize_calibrated_lm_heads(
        cfg=cfg,
        target_rate_specs=specs,
        lm_head_acc=lm_head_acc,
        primary_gid=primary_gid,
        so_path=so_path,
        model_fp=model_fp,
        enc_tag=enc_tag,
        backend=backend,
        encoder=enc,
        metal_dylib=metal_dylib,
        metal_shader=metal_shader,
    )


def finalize_sequential_targets(
    *,
    cfg: Any,
    apply_int8_aux_in_student: bool,
    deterministic: bool,
    eff_seed: int,
    layer_ids: list[int],
    layer_results_by_target: Mapping[str, dict[int, dict[str, Any]]],
    copied_meta_map: Mapping[str, list[str]],
    plan_by_target: Mapping[str, dict[str, Any] | None],
    aux_by_target: Mapping[str, dict[str, Any]],
    t_start: float,
) -> dict[str, Any]:
    """Finalize (or summarize unfinalized) sequential calibration targets with aux metadata."""
    summaries: dict[str, Any] = {}
    elapsed_tot = time.time() - t_start
    headers = source_headers(cfg.model_dir) if cfg.finalize and has_source(cfg.model_dir) else {}
    has_decoder = bool(discover_layer_prefix(headers)[1])
    for rspec, out_dir in cfg.out_dirs.items():
        layer_results = layer_results_by_target[rspec]
        aux_res = aux_by_target.get(rspec)
        if cfg.finalize:
            extra: dict[str, Any] = {
                "mode": "sequential",
                "deterministic": deterministic,
                "apply_int8_aux_in_student": bool(apply_int8_aux_in_student),
                "block_ldl": cfg.block_ldl,
                "damp": cfg.damp,
                "shrink_alpha": cfg.shrink_alpha,
                "warm_steps": cfg.warm_steps,
                "seed": format_seed_hex(eff_seed),
                "rate_spec": rspec,
                "encoded_layers": len(layer_results),
                "copied_metadata": copied_meta_map[rspec],
            }
            if aux_res:
                extra["embed_lm_head"] = aux_res
            plan = plan_by_target.get(rspec)
            if has_decoder:
                scope = cfg.scope if cfg.scope != "auto" else ((plan or {}).get("scope") or "auto")
                rows = selected_targets(cfg.model_dir, scope, layer_ids, cfg.exclude_proj,
                                        mode="sequential", headers=headers)
                expected = {lid: [t.prefix for t in group] for lid, group in rows.items()}
            else:
                # In-memory decoder with only auxiliary tensors on disk.
                expected = {lid: [t["prefix"] for t in res["targets"]] for lid, res in layer_results.items()}
            summaries[rspec] = finalize_utq_dir(
                out_dir,
                model_dir=cfg.model_dir,
                extra_config=extra,
                plan=plan, expected_prefixes=expected,
                expected_layers=layer_ids,
                layer_results_override=layer_results,
                elapsed_s=elapsed_tot,
                require_license=cfg.require_license,
            )
        else:
            unfin: dict[str, Any] = {
                "format": "utq.v1",
                "finalized": False,
                "mode": "sequential",
                "deterministic": deterministic,
                "apply_int8_aux_in_student": bool(apply_int8_aux_in_student),
                "out_dir": str(out_dir),
                "encoded_layers": len(layer_results),
                "total_elapsed_s": round(elapsed_tot, 2),
            }
            if aux_res:
                unfin["embed_lm_head"] = aux_res
            summaries[rspec] = unfin
    return summaries


__all__ = [
    "capture_lm_head_from_final_stream",
    "finalize_sequential_targets",
    "run_sequential_aux_embed_head",
]
