# SPDX-License-Identifier: Apache-2.0
"""Opt-in CPU planning policies over the existing header-only allocator."""
from __future__ import annotations

from fractions import Fraction
from typing import Any

from ..allocate import (
    CheckpointGeometry,
    _match_proj_pin,
    analyze_checkpoint_geometry,
    load_sensitivity,
    parse_pins,
    plan_allocation_from_headers,
    plan_multi_target_from_headers,
)
from ._active_bytes import active_bytes, read_manifest, routing_fraction, runtime_headers
from .plan_replay import plan_inputs


def _profile_sensitivity(geom: CheckpointGeometry, config: dict, profile: str, options: dict) -> dict:
    """Weight the allocator's marginal distortion gain per resident byte."""
    source, gamma, layers, projections = load_sensitivity(
        options["sensitivity"], combine=options["sensitivity_combine"],
    )
    uniform = source == "uniform" and not layers and not projections
    by_layer = options["granularity"] == "layer"
    routed = routing_fraction(config)
    boundary = {geom.layer_ids[0], geom.layer_ids[-1]}
    scores = {}
    for lid, rows in geom.layer_projections.items():
        total = sum(p.n_params for p in rows)
        for p in rows:
            if uniform:
                base = p.n_params
            elif lid in layers and by_layer:
                base = layers[lid] * p.n_params / total
            elif p.prefix in projections:
                base = projections[p.prefix]
            elif not by_layer and f"L{lid}.{p.short_name}" in projections:
                base = projections[f"L{lid}.{p.short_name}"]
            elif lid in layers:
                base = layers[lid] * p.n_params / total
            else:
                raise ValueError(f"Incomplete sensitivity source {source!r}: missing {p.prefix}")
            # A dense or shared projection runs every token. Give it a quality
            # prior, then price incremental active traffic for balanced plans.
            dense = p.kind == "dense"
            importance = (3.0 if dense else 1.0) * (1.5 if lid in boundary else 1.0)
            cost = 1.0
            if profile == "balanced" and routed is not None:
                cost += 2.0 * (1.0 if dense else float(routed))
            scores[p.prefix] = base * importance / cost
    return {"source": f"{profile}({source})", "gamma": gamma, "projections": scores}


def _padded_target(geom: CheckpointGeometry, pins: tuple[dict, dict], options: dict, target: float) -> float:
    """Translate a logical bpw cap into a safe padded trellis budget.

    The allocator prices a half-bit step using padded dimensions. Start at the
    pinned minimum and charge the least padded free weights first. No allocation
    of that many bytes can buy more logical bits, even for heterogeneous shapes.
    """
    low, high = options["min_bpw"], options["max_bpw"]
    if not low <= target <= high:
        return target  # Leave range errors to the allocator.
    params = steps = minimum = logical = 0
    upgrades = []
    for rows in geom.layer_projections.values():
        for p in rows:
            pin = _match_proj_pin(p, *pins, set())
            rate = pin if pin is not None else round(2 * low)
            params += p.n_params
            steps += p.step_bytes()
            minimum += rate * p.step_bytes()
            logical += rate * p.n_params
            if pin is None:
                upgrades.append((Fraction(p.step_bytes(), p.n_params), p.n_params * (round(2 * high) - rate)))
    remaining = 2 * Fraction(str(target)) * params - logical
    if remaining < 0:
        raise ValueError("Infeasible --target-bpw with the selected --min-bpw and --pin constraints")
    if not upgrades or remaining >= sum(n for _, n in upgrades):
        return target
    budget = minimum
    for cost, n in sorted(upgrades):
        budget += cost * min(remaining, n)
        remaining -= n
        if remaining <= 0:
            break
    return min(target, float(budget / (2 * steps)))


def _restore_user_pins(plan: dict, geom: CheckpointGeometry, pins: tuple[dict, dict]) -> None:
    """Only operator-specified pins are constraints when a saved speed plan is reused."""
    layers, projections = pins
    for lid, rows in geom.layer_projections.items():
        layer = plan["layers"][str(lid)]
        if "projections" in layer:
            for p in rows:
                layer["projections"][p.prefix]["pinned"] = _match_proj_pin(p, layers, projections, set()) is not None
        else:
            layer["pinned"] = lid in layers


def plan_checkpoint(model: str, *, profile: str | None, targets=None, mode=None, **options: Any) -> dict:
    """Read headers once for allocation and for the modeled decode footprint."""
    root, name, headers, config, identity = plan_inputs(str(model))
    geom = analyze_checkpoint_geometry(
        headers, name, scope=options["scope"], offload_patterns=options["offload_patterns"],
        config=config, exclude_proj=options["exclude_proj"],
    )
    try:
        manifest = read_manifest(root, headers) or {}
    except (OSError, ValueError, RecursionError):
        # Only profiles depend on promotion metadata for allocation.
        if profile:
            raise
        manifest = None
    uniform = str(options["sensitivity"]).strip().lower() == "uniform"
    budget_headers = runtime_headers(headers, manifest, geom) if profile else headers
    if profile:
        pins = parse_pins(options["pin_spec"], geom.layer_ids)
        low, high = options["min_bpw"], options["max_bpw"]
        if any(not low <= rate / 2 <= high for group in pins for rate in group.values()):
            raise ValueError("--pin must be within --min-bpw and --max-bpw for --plan-profile")
        if profile == "speed":
            # Every half-bit increment increases active bytes. A floor per layer
            # leaves explicit projection pins and the original budget checks intact.
            floors = [f"{lid}:{low}" for lid in geom.layer_ids if lid not in pins[0]]
            options["pin_spec"] = ",".join([*floors, options["pin_spec"] or ""])
        else:
            options["sensitivity"] = _profile_sensitivity(geom, config or {}, profile, options)

    bpw_targets = None
    if profile and (mode == "target_bpw" or options.get("target_bpw") is not None):
        bpw_targets = targets if targets is not None else [options["target_bpw"]]
        padded = [_padded_target(geom, pins, options, value) for value in bpw_targets]
        if targets is None:
            options["target_bpw"] = padded[0]
        else:
            targets = padded

    if targets is None:
        result = plan_allocation_from_headers(budget_headers, name, config=config, **options)
        plans = [result]
    else:
        result = plan_multi_target_from_headers(budget_headers, name, targets, mode=mode, config=config, **options)
        plans = list(result["plans"].values())
    if bpw_targets:
        for plan, requested in zip(plans, bpw_targets):
            plan["target_bpw"] = round(requested, 4)
        if targets is not None:
            result["targets"] = [f"{value:g}bpw" for value in bpw_targets]
            result["plans"] = dict(zip(result["targets"], plans))
    result.update(identity)
    if profile:
        result["experimental_profile"] = profile
    for plan in plans:
        plan.update(identity)
        if profile:
            plan["experimental_profile"] = profile
            if uniform:
                # Profile priors alone cannot support a KL estimate or a precision recommendation.
                del plan["predicted_kl_reduction_vs_uniform_pct"], plan["recommendation"]
            if profile == "speed":
                _restore_user_pins(plan, geom, pins)
        plan.update(active_bytes(headers, config or {}, manifest, plan=plan, geometry=geom))
        if manifest is None:
            plan["active_bytes_breakdown"]["notes"].append(
                "Ignored unreadable, malformed or stale utq_config.json. Counts use checkpoint headers."
            )
    return result
