# SPDX-License-Identifier: Apache-2.0
"""Single-target and multi-target `utq.plan.v1` memory-budget planners."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

from .._core.geometry import srow_bytes, su_bytes, trellis_bytes
from ..pack import UTQ_ALIGN, UTQ_EMBED_LEAF_NAMES, default_codebook_for_bpw_x2, valid_bpw_codebook
from .discovery import (
    _logical_nk,
    _scale_companions,
    _unpack_hdr_entry,
    analyze_checkpoint_geometry,
    read_checkpoint_tensor_headers,
)
from .sensitivity import _match_proj_pin, load_sensitivity, parse_pins, resolve_distortion_curve
from .solver import _solve_units
from .types import GIB, AllocUnit, _tensor_nbytes, bpw_to_bpw_x2
from .vram_budget import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_MAX_MODEL_LEN,
    compute_vram_budget,
    finalize_memory_budget,
)

_AUX_EMBED_CANDIDATES: tuple[str, ...] = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "transformer.wte.weight",
    "gpt_neox.embed_in.weight",
    "model.tok_embeddings.weight",
    "tok_embeddings.weight",
    "embed_tokens.weight",
    "embed.weight",
)
_AUX_LM_HEAD_CANDIDATES: tuple[str, ...] = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.lm_head.weight",
    "output.weight",
    "embed_out.weight",
    "head.weight",
)
_AUX_SKIP_TOKENS: tuple[str, ...] = ("visual.", ".visual.", "vision_", "mtp.", ".mtp.", "audio.", "speech.")


def _find_aux_header_key(headers: dict[str, tuple[Any, ...]], role: str) -> str | None:
    cands = _AUX_EMBED_CANDIDATES if role == "embed" else _AUX_LM_HEAD_CANDIDATES
    for k in cands:
        if k in headers:
            return k
    if role == "embed":
        hits = [
            k
            for k in sorted(headers)
            if k.endswith(".weight")
            and not any(tok in k for tok in _AUX_SKIP_TOKENS)
            and k[: -len(".weight")].rsplit(".", 1)[-1] in UTQ_EMBED_LEAF_NAMES
        ]
        if len(hits) == 1:
            return hits[0]
    return None


def _compute_aux_quant_adjustment(
    headers: dict[str, tuple[Any, ...]],
    offloaded_names: list[str],
    *,
    embed_bpw: float | str | None,
    lm_head_bpw: float | str | None,
) -> tuple[int, dict[str, Any]]:
    """Compute exact `utq.v1` resident byte delta when `embed_tokens` and/or `lm_head` are quantized."""
    off_set = set(offloaded_names)
    delta_bytes = 0
    details: dict[str, Any] = {}
    for role, raw_bpw, flag in (
        ("embed", embed_bpw, "--embed-bpw"),
        ("lm_head", lm_head_bpw, "--lm-head-bpw"),
    ):
        if raw_bpw is None:
            continue
        rx2 = bpw_to_bpw_x2(raw_bpw)
        key = _find_aux_header_key(headers, role)
        if key is None:
            raise ValueError(
                f"Cannot apply {flag}: no separate {role}.weight tensor found in checkpoint headers"
            )
        if key in off_set:
            raise ValueError(f"Cannot combine {flag} with --offload-pattern matching {key!r}")
        dt, sh, explicit_nb = _unpack_hdr_entry(headers[key])
        if len(sh) != 2 or sh[0] <= 0 or sh[1] <= 0:
            raise ValueError(f"Expected 2D [V, D] tensor for {key!r}, got shape {sh}")
        comps = _scale_companions(key, headers)
        n_rows, k_cols = _logical_nk(dt, sh, has_scale=bool(comps))
        orig_nb = _tensor_nbytes(dt, sh, explicit_nb)
        for ck in comps:
            if ck not in off_set:
                cdt, csh, cnb = _unpack_hdr_entry(headers[ck])
                orig_nb += _tensor_nbytes(cdt, csh, cnb)
        utq_nb = trellis_bytes(1, n_rows, k_cols, rx2) + srow_bytes(1, n_rows) + su_bytes(k_cols) + UTQ_ALIGN
        delta_bytes += utq_nb - orig_nb
        details[role] = {
            "key": key,
            "shape": [int(n_rows), int(k_cols)],
            "bpw_x2": rx2,
            "bpw": round(0.5 * rx2, 1),
            "orig_bytes": orig_nb,
            "utq_bytes": utq_nb,
            "saved_bytes": orig_nb - utq_nb,
        }
    return delta_bytes, details


def _format_rate_spec(layer_rates: dict[int, int]) -> str:
    """Compress `{0: 4, 1: 4, 2: 5, ...}` into compact canonical range spec (`0-1:2.0,2:2.5,...`)."""
    if not layer_rates:
        return ""
    lids = sorted(layer_rates.keys())
    segs: list[str] = []
    start = lids[0]
    prev = lids[0]
    cur_r = layer_rates[start]
    for lid in lids[1:]:
        r = layer_rates[lid]
        if lid == prev + 1 and r == cur_r:
            prev = lid
        else:
            segs.append(f"{start}-{prev}:{0.5 * cur_r:.1f}" if prev > start else f"{start}:{0.5 * cur_r:.1f}")
            start = prev = lid
            cur_r = r
    segs.append(f"{start}-{prev}:{0.5 * cur_r:.1f}" if prev > start else f"{start}:{0.5 * cur_r:.1f}")
    return ",".join(segs)


def plan_allocation_from_headers(
    headers: dict[str, tuple[Any, ...]],
    model_dir_name: str,
    *,
    target_gib: float | None = None,
    target_bpw: float | None = None,
    device_memory_gib: float | None = None,
    max_model_len: int | None = None,
    tensor_parallel_size: int = 1,
    kv_cache_dtype: str = "fp8",
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    reserve_gib: float | None = None,
    kv_gib: float = 0.0,
    fixed_overhead_gib: float = 0.0,
    scope: str = "auto",
    granularity: str = "layer",
    min_bpw: float = 2.0,
    max_bpw: float = 6.0,
    sensitivity: str | pathlib.Path | dict[str, Any] | list[Any] = "uniform",
    sensitivity_combine: str = "max",
    gamma: float | None = None,
    distortion_curve: str = "power",
    pin_spec: str | None = None,
    offload_patterns: list[str] | None = None,
    min_predicted_gain_pct: float = 5.0,
    cb_id_override: int | None = None,
    embed_bpw: float | str | None = None,
    lm_head_bpw: float | str | None = None,
    exclude_proj: Any = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute optimal `utq.plan.v1` allocation from safetensors headers."""
    n_modes = sum(x is not None for x in (target_gib, target_bpw, device_memory_gib))
    if n_modes != 1:
        raise ValueError("Specify exactly one of --target-gib, --target-bpw, or --device-memory-gib")
    if target_gib is not None and (not math.isfinite(float(target_gib)) or float(target_gib) <= 0.0):
        raise ValueError(f"--target-gib must be a finite positive number, got {target_gib!r}")
    if target_bpw is not None and (not math.isfinite(float(target_bpw)) or float(target_bpw) <= 0.0):
        raise ValueError(f"--target-bpw must be a finite positive number, got {target_bpw!r}")
    if not math.isfinite(float(kv_gib)) or float(kv_gib) < 0.0:
        raise ValueError(f"--kv-gib must be a finite non-negative number, got {kv_gib!r}")
    if device_memory_gib is not None and (float(kv_gib) > 0.0 or float(fixed_overhead_gib) > 0.0):
        raise ValueError(
            "Cannot combine --device-memory-gib with non-zero --kv-gib or --fixed-overhead-gib; "
            "use --max-model-len, --kv-cache-dtype, and --reserve-gib instead"
        )
    if not math.isfinite(float(min_predicted_gain_pct)) or float(min_predicted_gain_pct) < 0.0:
        raise ValueError(
            f"--min-predicted-gain must be a finite non-negative number, got {min_predicted_gain_pct!r}"
        )
    if granularity not in ("layer", "projection"):
        raise ValueError(f"Unsupported granularity={granularity!r} (expected 'layer' or 'projection')")

    min_rx2 = bpw_to_bpw_x2(min_bpw)
    max_rx2 = bpw_to_bpw_x2(max_bpw)
    if min_rx2 > max_rx2:
        raise ValueError(f"min_bpw={min_bpw} > max_bpw={max_bpw}")

    geom = analyze_checkpoint_geometry(
        headers, model_dir_name, scope=scope, offload_patterns=offload_patterns,
        config=config, exclude_proj=exclude_proj,
    )
    src_name, sens_gamma, lsens, psens = load_sensitivity(sensitivity, combine=sensitivity_combine)
    is_uniform_sens = src_name == "uniform" and not lsens and not psens
    if gamma is not None and distortion_curve == "empirical":
        raise ValueError("Cannot combine explicit --gamma with --distortion-curve empirical")
    eff_gamma = float(gamma) if gamma is not None else (sens_gamma if sens_gamma is not None else 0.53)
    if not (0.0 < eff_gamma < 1.0):
        raise ValueError(f"decay gamma must lie in (0, 1), got {eff_gamma}")
    curve_map = (
        resolve_distortion_curve(distortion_curve, gamma=eff_gamma, min_rx2=min_rx2)
        if distortion_curve != "power"
        else None
    )

    layer_pins, proj_pins = parse_pins(pin_spec, geom.layer_ids)
    if granularity == "layer" and proj_pins:
        raise ValueError("Projection-level --pin requires --granularity projection")

    units: list[AllocUnit] = []
    shard_align_total = len(geom.layer_ids) * UTQ_ALIGN
    su_total_bytes = 0
    matched_proj_pins: set[str] = set()
    missing_sens_units: list[str] = []

    for lid in geom.layer_ids:
        projs = geom.layer_projections[lid]
        seen_su: set[str] = set()
        layer_su_bytes = 0
        for p in projs:
            if p.su_group not in seen_su:
                seen_su.add(p.su_group)
                layer_su_bytes += p.su_bytes()
        su_total_bytes += layer_su_bytes

        if granularity == "layer":
            layer_params = sum(p.n_params for p in projs)
            if is_uniform_sens:
                s_val = float(layer_params)
            elif lid in lsens:
                s_val = lsens[lid]
            else:
                p_vals = [psens[p.prefix] for p in projs if p.prefix in psens]
                if len(p_vals) == len(projs):
                    s_val = sum(p_vals)
                else:
                    missing_sens_units.append(f"L{lid}")
                    s_val = 1.0
            base_ov = sum(p.srow_bytes() for p in projs) + layer_su_bytes + UTQ_ALIGN
            units.append(
                AllocUnit(
                    unit_id=f"L{lid:03d}",
                    layer_idx=lid,
                    projections=projs,
                    base_overhead_bytes=base_ov,
                    sensitivity=max(float(s_val), 1e-12),
                    pinned_rx2=layer_pins.get(lid),
                )
            )
        else:
            seen_su_u: set[str] = set()
            layer_tot_params = sum(p.n_params for p in projs)
            for idx_p, p in enumerate(projs):
                if is_uniform_sens:
                    s_val = float(p.n_params)
                elif p.prefix in psens:
                    s_val = psens[p.prefix]
                elif f"L{lid}.{p.short_name}" in psens:
                    s_val = psens[f"L{lid}.{p.short_name}"]
                elif lid in lsens:
                    s_val = lsens[lid] * (float(p.n_params) / max(float(layer_tot_params), 1.0))
                else:
                    missing_sens_units.append(p.prefix)
                    s_val = 1.0
                ov = p.srow_bytes()
                if p.su_group not in seen_su_u:
                    seen_su_u.add(p.su_group)
                    ov += p.su_bytes()
                if idx_p == 0:
                    ov += UTQ_ALIGN
                units.append(
                    AllocUnit(
                        unit_id=p.prefix,
                        layer_idx=lid,
                        projections=[p],
                        base_overhead_bytes=ov,
                        sensitivity=max(float(s_val), 1e-12),
                        pinned_rx2=_match_proj_pin(p, layer_pins, proj_pins, matched_proj_pins),
                    )
                )

    if missing_sens_units:
        raise ValueError(
            f"Incomplete sensitivity source {src_name!r}: missing {len(missing_sens_units)} "
            f"unit(s): {missing_sens_units[:10]}"
        )
    unmatched_pins = sorted(set(proj_pins.keys()) - matched_proj_pins)
    if unmatched_pins:
        raise ValueError(f"Unmatched --pin pattern(s) matched 0 projections: {unmatched_pins}")

    mem_budget: dict[str, Any] | None = None
    if device_memory_gib is not None:
        mem_budget = compute_vram_budget(
            float(device_memory_gib),
            config=config,
            max_model_len=DEFAULT_MAX_MODEL_LEN if max_model_len is None else int(max_model_len),
            tensor_parallel_size=int(tensor_parallel_size),
            kv_cache_dtype=str(kv_cache_dtype),
            gpu_memory_utilization=float(gpu_memory_utilization),
            reserve_gib=reserve_gib,
        )
        kv_bytes = int(mem_budget["kv_cache_bytes"])
        extra_fixed_bytes = int(mem_budget["runtime_overhead_bytes"])
        kv_gib = kv_bytes / GIB
        fixed_overhead_gib = extra_fixed_bytes / GIB
    else:
        kv_bytes = int(round(kv_gib * GIB))
        extra_fixed_bytes = int(round(fixed_overhead_gib * GIB))
    aux_delta_bytes, aux_details = _compute_aux_quant_adjustment(
        headers, geom.offloaded_names, embed_bpw=embed_bpw, lm_head_bpw=lm_head_bpw
    )
    fixed_res_total = geom.fixed_resident_bytes + extra_fixed_bytes + aux_delta_bytes
    base_non_trellis_quant = sum(u.base_overhead_bytes for u in units)
    total_quant_params = sum(u.n_params for u in units)

    if mem_budget is not None:
        budget_mode = "device_memory_gib"
        safe_w_bytes = int(mem_budget["safe_weight_budget_bytes"])
        max_res_bytes = safe_w_bytes + kv_bytes + extra_fixed_bytes
        budget_quant_bytes = safe_w_bytes - (geom.fixed_resident_bytes + aux_delta_bytes)
        if budget_quant_bytes <= 0:
            raise ValueError(
                f"Infeasible --device-memory-gib={float(device_memory_gib):.3f}: unquantized fixed weights "
                f"({(geom.fixed_resident_bytes + aux_delta_bytes) / GIB:.3f} GiB) already exceed safe weight budget "
                f"({safe_w_bytes / GIB:.3f} GiB after KV {kv_bytes / GIB:.3f} GiB "
                f"+ runtime {extra_fixed_bytes / GIB:.3f} GiB)"
            )
    elif target_gib is not None:
        budget_mode = "target_gib"
        max_res_bytes = int(round(target_gib * GIB))
        budget_quant_bytes = max_res_bytes - fixed_res_total - kv_bytes
        if budget_quant_bytes <= 0:
            raise ValueError(
                f"Infeasible --target-gib={target_gib:.3f}: fixed resident weights ({fixed_res_total / GIB:.3f} GiB) + "
                f"KV reserve ({kv_bytes / GIB:.3f} GiB) already exceed target budget"
            )
    else:
        assert target_bpw is not None
        budget_mode = "target_bpw"
        if target_bpw < min_bpw - 1e-9 or target_bpw > max_bpw + 1e-9:
            raise ValueError(f"--target-bpw={target_bpw} outside [{min_bpw}, {max_bpw}]")
        total_step_bytes = sum(u.step_bytes for u in units)
        target_trellis_bytes = int(math.floor(target_bpw * 2.0 * total_step_bytes + 1e-6))
        budget_quant_bytes = base_non_trellis_quant + target_trellis_bytes
        max_res_bytes = fixed_res_total + kv_bytes + budget_quant_bytes

    rates, opt_loss = _solve_units(units, budget_quant_bytes, min_rx2, max_rx2, eff_gamma, distortion_curve=curve_map)
    for u, r in zip(units, rates):
        u.rx2 = r
        if cb_id_override is not None and not valid_bpw_codebook(r, int(cb_id_override)):
            raise ValueError(
                f"Invalid --codebook-id={cb_id_override} for allocated bpw {0.5 * r:.1f} on {u.unit_id} "
                "(cb=0 requires 1.0..3.5 bpw; cb=1/2 require 4.0..6.0 bpw)"
            )

    quant_bytes = sum(u.total_bytes() for u in units)
    total_res_bytes = fixed_res_total + kv_bytes + quant_bytes
    headroom_bytes = max_res_bytes - total_res_bytes
    weighted_rx2 = sum(u.rx2 * u.n_params for u in units) / max(float(total_quant_params), 1.0)
    avg_bpw = 0.5 * weighted_rx2

    if is_uniform_sens:
        pred_gain_pct = 0.0
    else:
        unif_sens = [float(u.n_params) for u in units]
        unif_rates, _ = _solve_units(
            units,
            budget_quant_bytes,
            min_rx2,
            max_rx2,
            eff_gamma,
            sens_override=unif_sens,
            distortion_curve=curve_map,
        )
        unif_true_loss = sum(
            u.sensitivity * (curve_map[r] if curve_map is not None else (eff_gamma ** (r - 5)))
            for u, r in zip(units, unif_rates)
        )
        pred_gain_pct = 100.0 * (1.0 - (opt_loss / max(unif_true_loss, 1e-30)))
    recommendation = (
        "mixed_recommended" if pred_gain_pct >= min_predicted_gain_pct else "uniform_sufficient"
    )

    layers_out: dict[str, Any] = {}
    layer_rates_summary: dict[int, int] = {}
    requires_per_proj = False

    by_layer: dict[int, list[AllocUnit]] = {}
    for u in units:
        by_layer.setdefault(u.layer_idx, []).append(u)

    for lid in geom.layer_ids:
        l_units = by_layer[lid]
        l_bytes = sum(u.total_bytes() for u in l_units)
        l_sens = sum(u.sensitivity for u in l_units)
        if granularity == "layer":
            u = l_units[0]
            cid = default_codebook_for_bpw_x2(u.rx2) if cb_id_override is None else int(cb_id_override)
            layer_rates_summary[lid] = u.rx2
            layers_out[str(lid)] = {
                "bpw_x2": u.rx2,
                "bpw": round(0.5 * u.rx2, 1),
                "codebook_id": cid,
                "bytes": l_bytes,
                "sensitivity": round(l_sens, 8),
                "pinned": u.pinned_rx2 is not None,
            }
        else:
            proj_map: dict[str, Any] = {}
            distinct_r = set()
            for u in l_units:
                p = u.projections[0]
                cid = default_codebook_for_bpw_x2(u.rx2) if cb_id_override is None else int(cb_id_override)
                distinct_r.add(u.rx2)
                proj_map[p.prefix] = {
                    "short_name": p.short_name,
                    "bpw_x2": u.rx2,
                    "bpw": round(0.5 * u.rx2, 1),
                    "codebook_id": cid,
                    "bytes": u.total_bytes(),
                    "sensitivity": round(u.sensitivity, 8),
                    "pinned": u.pinned_rx2 is not None,
                }
            if len(distinct_r) > 1:
                requires_per_proj = True
            rep_rx2 = min(distinct_r)
            rep_cid = default_codebook_for_bpw_x2(rep_rx2) if cb_id_override is None else int(cb_id_override)
            layer_rates_summary[lid] = rep_rx2
            layers_out[str(lid)] = {
                "bpw_x2": rep_rx2,
                "bpw": round(0.5 * rep_rx2, 1),
                "codebook_id": rep_cid,
                "mixed_projections": len(distinct_r) > 1,
                "bytes": l_bytes,
                "sensitivity": round(l_sens, 8),
                "projections": proj_map,
            }

    weights_bytes = fixed_res_total - extra_fixed_bytes + quant_bytes
    checkpoint_bytes = weights_bytes + geom.offloaded_bytes
    final_mem_budget = finalize_memory_budget(mem_budget, weights_bytes) if mem_budget is not None else None
    eff_target_gib = (
        round(max_res_bytes / GIB, 4)
        if final_mem_budget is not None
        else (round(target_gib, 4) if target_gib is not None else None)
    )
    out_plan: dict[str, Any] = {
        "schema_version": "utq.plan.v1",
        "model_dir_name": geom.model_dir_name,
        "layer_prefix": geom.layer_prefix,
        "scope": scope,
        "granularity": granularity,
        "requires_per_proj_runtime": requires_per_proj,
        "budget_mode": budget_mode,
        "target_gib": eff_target_gib,
        "target_bpw": round(target_bpw, 4) if target_bpw is not None else None,
        "kv_reserve_gib": round(kv_gib, 4),
        "fixed_overhead_gib": round(fixed_overhead_gib, 4),
        "weights_gib": round(weights_bytes / GIB, 4),
        "checkpoint_gib": round(checkpoint_bytes / GIB, 4),
        "estimated_resident_gib": round(total_res_bytes / GIB, 4),
        "headroom_gib": round(headroom_bytes / GIB, 4),
        "min_bpw": round(0.5 * min_rx2, 1),
        "max_bpw": round(0.5 * max_rx2, 1),
        "budget_breakdown_bytes": {
            "fixed_resident_bytes": fixed_res_total,
            "offloaded_bytes": geom.offloaded_bytes,
            "kv_reserve_bytes": kv_bytes,
            "quantized_bytes": quant_bytes,
            "shard_align_overhead_bytes": shard_align_total,
            "unique_sign_bytes": su_total_bytes,
            "total_resident_bytes": total_res_bytes,
            "budget_limit_bytes": max_res_bytes,
            "headroom_bytes": headroom_bytes,
        },
        "avg_quant_bpw": round(avg_bpw, 4),
        "sensitivity_source": src_name,
        "decay_gamma": round(eff_gamma, 6),
        "predicted_kl_reduction_vs_uniform_pct": round(pred_gain_pct, 2),
        "recommendation": recommendation,
        "rate_spec": _format_rate_spec(layer_rates_summary) if not requires_per_proj else "per-projection",
        "layers": layers_out,
    }
    if distortion_curve != "power":
        out_plan["distortion_curve"] = distortion_curve
    if aux_details:
        out_plan["aux_quant_adjustments"] = aux_details
    if final_mem_budget is not None:
        out_plan["memory_budget"] = final_mem_budget
    return out_plan


def _read_dir_config_json(mdir: pathlib.Path) -> dict[str, Any] | None:
    from .._core.paths import assert_contained_file

    cfg_p = assert_contained_file(mdir, "config.json", "plan_allocation")
    if cfg_p is None:
        return None
    try:
        parsed = json.loads(cfg_p.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def plan_allocation(model_dir: str | pathlib.Path, **kwargs: Any) -> dict[str, Any]:
    """Read safetensors headers from `model_dir` and compute optimal `utq.plan.v1` allocation."""
    mdir = pathlib.Path(model_dir)
    headers = read_checkpoint_tensor_headers(mdir)
    kwargs.setdefault("config", _read_dir_config_json(mdir))
    return plan_allocation_from_headers(headers, model_dir_name=mdir.name, **kwargs)


def plan_multi_target(
    model_dir: str | pathlib.Path,
    targets: list[float],
    *,
    mode: str = "target_gib",
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve strictly KL-optimal plans across multiple budgets and report natural `--shard-pool` reuse."""
    mdir = pathlib.Path(model_dir)
    headers = read_checkpoint_tensor_headers(mdir)
    kwargs.setdefault("config", _read_dir_config_json(mdir))
    return plan_multi_target_from_headers(headers, mdir.name, targets, mode=mode, **kwargs)


def plan_multi_target_from_headers(
    headers: dict[str, tuple[Any, ...]],
    model_dir_name: str,
    targets: list[float],
    *,
    mode: str = "target_gib",
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute multi-target strictly KL-optimal plans and exact natural shard-pool overlap."""
    if not targets:
        raise ValueError("--targets must contain at least one target")
    plans: dict[str, dict[str, Any]] = {}
    unique_shards: set[tuple[str, str]] = set()
    total_shards = 0
    for t in targets:
        tf = float(t)
        if not math.isfinite(tf) or tf <= 0.0:
            raise ValueError(f"Each target in --targets must be finite and positive, got {t!r}")
        kw = dict(kwargs)
        if mode == "target_gib":
            kw["target_gib"] = tf
            kw["target_bpw"] = None
            key = f"{tf:g}GiB"
        else:
            kw["target_bpw"] = tf
            kw["target_gib"] = None
            key = f"{tf:g}bpw"
        if key in plans:
            raise ValueError(f"Duplicate target {key!r} in --targets")
        p = plan_allocation_from_headers(headers, model_dir_name=model_dir_name, **kw)
        plans[key] = p
        for lid, linfo in p["layers"].items():
            total_shards += 1
            if "projections" in linfo:
                sig = json.dumps(
                    {pk: (pv["bpw_x2"], pv["codebook_id"]) for pk, pv in sorted(linfo["projections"].items())},
                    separators=(",", ":"),
                )
            else:
                sig = f"{linfo['bpw_x2']}:{linfo['codebook_id']}"
            unique_shards.add((lid, sig))
    saved = total_shards - len(unique_shards)
    return {
        "schema_version": "utq.plan.multi.v1",
        "model_dir_name": model_dir_name,
        "mode": mode,
        "targets": list(plans.keys()),
        "shard_pool_summary": {
            "total_layer_shards_across_targets": total_shards,
            "unique_shards_to_encode": len(unique_shards),
            "reused_shards": saved,
            "encode_savings_pct": round(100.0 * saved / max(total_shards, 1), 2),
        },
        "plans": plans,
    }


__all__ = [
    "_format_rate_spec",
    "plan_allocation",
    "plan_allocation_from_headers",
    "plan_multi_target",
    "plan_multi_target_from_headers",
]
