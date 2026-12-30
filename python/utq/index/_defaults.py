# SPDX-License-Identifier: Apache-2.0
"""Shared policy for exact expert and joint allocation."""

from __future__ import annotations

import math
from typing import Any

from ..pack import decode_u32_b64
from ._exact_dp import extract_layer_traffic_fp64

MAX_K = 3
RARE_PRIOR = 0.10
TRAFFIC_POWER = 0.7
ROLES = ("gate_proj", "up_proj", "down_proj")
ROLE_WEIGHTS = (0.28, 0.32, 0.40)


def protected_count(value: int | str, n_layers: int) -> int:
    if value == "auto":
        return max(1, round(0.15 * n_layers))
    if not str(value).isdigit():
        raise ValueError("--protect-early-layers expects auto or a nonnegative integer")
    return int(value)


def normalized_weights(weights: dict[str, float] | None) -> list[float]:
    if weights is None:
        return list(ROLE_WEIGHTS)
    if set(weights) != set(ROLES):
        raise ValueError("--role-weights requires three weights for gate, up and down")
    raw = [float(weights[r]) for r in ROLES]
    total = sum(raw)
    if not math.isfinite(total) or any(w <= 0 for w in raw):
        raise ValueError("--role-weights must be positive finite values")
    return [w / total for w in raw]


def parse_weights(raw: str) -> dict[str, float]:
    values = [float(v) for v in raw.split(",")]
    if len(values) != 3:
        raise ValueError("--role-weights requires three comma-separated values")
    weights = dict(zip(ROLES, values))
    normalized_weights(weights)
    return weights


def planner_options(args: Any) -> dict[str, Any]:
    def value(key, default):
        v = getattr(args, key, None)
        return default if v is None else v

    return dict(
        max_k=value("max_k", MAX_K),
        rare_prior=value("rare_prior", RARE_PRIOR),
        traffic_power=value("traffic_power", TRAFFIC_POWER),
        role_weights=value("role_weights", None),
        protect_early_layers=value("protect_early_layers", "auto"),
    )


def layer_traffic(
    index: dict,
    experts: dict[str, int],
    source_keys: list[str],
    blend: dict[str, float],
    profile: dict | None,
    prior: float,
    power: float,
) -> dict[str, list[float]]:
    """Use captured counts when no explicit router or matching domain profile is available."""
    if not math.isfinite(power) or power < 0:
        raise ValueError("--traffic-power must be finite and nonnegative")
    if profile is None and set(blend) == {"general"} and "general" not in (index.get("domain_profiles") or {}):
        layers = {}
        for key, count in experts.items():
            for source in source_keys:
                entry = index["source_stats"][source]
                projections = entry.get("layers", entry)[key]["projections"]
                raw = next((v["expert_hits_u32_b64"] for v in projections.values() if "expert_hits_u32_b64" in v), None)
                if raw is None:
                    continue
                hits = decode_u32_b64(raw, expected_len=count)
                peak = max(hits)
                if peak:
                    layers[key] = dict(num_experts=count, routing_weight_sq_sum_f64=[(h / peak) ** power for h in hits])
                    break
        profile = {"layers": layers}
    return {k: extract_layer_traffic_fp64(k, n, index, blend, profile, prior) for k, n in experts.items()}
