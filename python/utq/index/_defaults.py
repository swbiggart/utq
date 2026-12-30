# SPDX-License-Identifier: Apache-2.0
"""Shared policy for exact expert and joint allocation."""

from __future__ import annotations

import json
import math
from pathlib import Path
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
        sensitivity_file=value("sensitivity_file", None),
        sensitivity_blend=value("sensitivity_blend", None),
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
    *,
    sensitivity_file: str | Path | None = None,
    sensitivity_blend: float | None = None,
) -> dict[str, list[float]]:
    """Use captured counts when no explicit router or matching domain profile is available."""
    if not math.isfinite(power) or power < 0:
        raise ValueError("--traffic-power must be finite and nonnegative")
    default = profile is None and set(blend) == {"general"} and "general" not in (index.get("domain_profiles") or {})
    if sensitivity_file is None and sensitivity_blend is not None:
        raise ValueError("--sensitivity-blend requires --sensitivity-file")
    if default:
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
    shares = {k: extract_layer_traffic_fp64(k, n, index, blend, profile, prior) for k, n in experts.items()}

    if sensitivity_file is None:
        return shares
    amount = 1.0 if sensitivity_blend is None else sensitivity_blend
    if not 0 <= amount <= 1:
        raise ValueError("--sensitivity-blend must be in [0, 1]")
    table = json.loads(Path(sensitivity_file).expanduser().read_text(encoding="utf-8"))
    if not isinstance(table, dict) or not isinstance(table.get("includes_traffic"), bool):
        raise ValueError("--sensitivity-file requires a boolean includes_traffic")
    if table["includes_traffic"] and (power != 0 or not default):
        raise ValueError("Sensitivity includes traffic. Use --traffic-power 0 without router or domain profiles")
    rows = table.get("layers")
    if not isinstance(rows, dict) or set(rows) != set(experts):
        raise ValueError("--sensitivity-file must cover exactly the routed layers")
    for key, count in experts.items():
        row = rows[key]
        if not isinstance(row, list) or len(row) != count or any(
            type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in row
        ):
            raise ValueError(f"Expected {count} finite nonnegative sensitivities for layer {key}")
        total = sum(row)
        if not math.isfinite(total) or total <= 0:
            raise ValueError(f"Invalid total sensitivity for layer {key}")
        shares[key] = [w * (1 - amount + amount * (v / total) * count) for w, v in zip(shares[key], row)]
    return shares
