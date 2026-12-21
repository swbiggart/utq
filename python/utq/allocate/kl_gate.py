# SPDX-License-Identifier: Apache-2.0
"""KL Go/No-Go gate and `utq.index.v1` selectable base-component builder (stdlib-only)."""
from __future__ import annotations

import math
from typing import Any

KL_GATE_STOP_FLOOR: float = 0.010
KL_GATE_TOP1_STOP_FLOOR: float = 98.5
KL_GATE_DOMAIN_OVERRIDE: float = 0.015
KL_GATE_MIN_ABS_GAIN: float = 0.002
KL_GATE_MIN_REL_GAIN: float = 0.15

_KNOWN_BASE_COMPONENTS: frozenset[str] = frozenset({"dense", "per_layer_embed", "drafter"})


def _check_finite_nonneg(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def evaluate_kl_gate(
    uniform_kl: float,
    candidate_kl: float,
    *,
    uniform_top1: float | None = None,
    max_domain_kl: float | None = None,
    unlocks_fit_or_kv: bool = False,
    throughput_ratio: float | None = None,
    max_throughput_tax: float = 0.15,
) -> dict[str, Any]:
    """Evaluate the KL Go/No-Go gate before launching mixed-precision or eval sweeps.

    Rules:
      - STOP if uniform baseline is already near-lossless (`uniform_kl < 0.010` nats and
        `uniform_top1 >= 98.5%`) with no failing domain (`max_domain_kl < 0.015`) and no fit/KV win.
      - STOP if the candidate does not improve KL (unless `unlocks_fit_or_kv=True`) or imposes an
        unjustified throughput tax (`throughput_ratio < 1.0 - max_throughput_tax`).
      - GO when `uniform_kl >= 0.010` (or `max_domain_kl >= 0.015`) and the candidate cuts
        `>= 0.002` nats absolute AND `>= 15%` relative, OR when `unlocks_fit_or_kv=True` without
        unacceptable regression.
    """
    u_kl = _check_finite_nonneg("uniform_kl", uniform_kl)
    c_kl = _check_finite_nonneg("candidate_kl", candidate_kl)
    if uniform_top1 is not None:
        t1 = float(uniform_top1)
        if not math.isfinite(t1) or t1 < 0.0 or t1 > 100.0:
            raise ValueError(f"uniform_top1 must be in [0, 100], got {uniform_top1!r}")
    else:
        t1 = None
    d_kl = _check_finite_nonneg("max_domain_kl", max_domain_kl) if max_domain_kl is not None else None
    if throughput_ratio is not None:
        tr = float(throughput_ratio)
        if not math.isfinite(tr) or tr <= 0.0:
            raise ValueError(f"throughput_ratio must be finite and > 0, got {throughput_ratio!r}")
    else:
        tr = None
    tax = _check_finite_nonneg("max_throughput_tax", max_throughput_tax)

    abs_gain = u_kl - c_kl
    rel_gain = (abs_gain / u_kl) if u_kl > 0.0 else 0.0
    domain_override = d_kl is not None and d_kl >= KL_GATE_DOMAIN_OVERRIDE
    near_lossless = (
        u_kl < KL_GATE_STOP_FLOOR
        and (t1 is None or t1 >= KL_GATE_TOP1_STOP_FLOOR)
        and not domain_override
    )

    decision = "STOP"
    reason = "insufficient_kl_headroom"
    if near_lossless and not unlocks_fit_or_kv:
        decision = "STOP"
        reason = "uniform_already_near_lossless"
    elif tr is not None and tr < (1.0 - tax) and not unlocks_fit_or_kv:
        decision = "STOP"
        reason = "unjustified_throughput_tax"
    elif unlocks_fit_or_kv and (abs_gain >= 0.0 or c_kl < KL_GATE_STOP_FLOOR):
        decision = "GO"
        reason = "unlocks_fit_or_kv"
    elif abs_gain <= 0.0:
        decision = "STOP"
        reason = "no_kl_improvement"
    elif (
        (u_kl >= KL_GATE_STOP_FLOOR or domain_override)
        and abs_gain >= KL_GATE_MIN_ABS_GAIN
        and rel_gain >= KL_GATE_MIN_REL_GAIN
    ):
        decision = "GO"
        reason = "meets_domain_override_kl_threshold" if domain_override else "meets_kl_threshold"

    return {
        "decision": decision,
        "proceed": decision == "GO",
        "reason": reason,
        "uniform_kl": round(u_kl, 6),
        "candidate_kl": round(c_kl, 6),
        "abs_kl_gain": round(abs_gain, 6),
        "rel_kl_gain": round(rel_gain, 6),
        "uniform_top1": t1,
        "max_domain_kl": d_kl,
        "unlocks_fit_or_kv": bool(unlocks_fit_or_kv),
        "throughput_ratio": tr,
    }


_GIB_BYTES: float = float(1 << 30)


def build_component_variants(
    components: dict[str, dict[str, dict[str, Any]]],
    *,
    defaults: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate and normalize a `utq.index.v1` `base_components` block (`dense`, `per_layer_embed`, `drafter`).

    Output matches `validate_index_doc`:
      `{comp_name: {"default_variant": str, "variants": {vname: {"resident_gib": float, "bytes": int, ...}}}}`
    """
    if not isinstance(components, dict) or not components:
        raise ValueError("components must be a non-empty mapping")
    default_map = dict(defaults or {})
    out: dict[str, dict[str, Any]] = {}
    for comp_name, variants in sorted(components.items()):
        cname = str(comp_name).strip()
        if not cname or cname not in _KNOWN_BASE_COMPONENTS:
            raise ValueError(
                f"Unsupported base component {comp_name!r}; expected one of {sorted(_KNOWN_BASE_COMPONENTS)}"
            )
        if not isinstance(variants, dict) or not variants:
            raise ValueError(f"Component {cname!r} must declare at least one variant")
        norm_variants: dict[str, dict[str, Any]] = {}
        for vname, raw_v in sorted(variants.items()):
            vn = str(vname).strip()
            if not vn or not isinstance(raw_v, dict):
                raise ValueError(f"Invalid variant {vname!r} under component {cname!r}")
            nbytes = raw_v.get("bytes")
            if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
                raise ValueError(f"{cname}.{vn}: bytes must be a non-negative integer, got {nbytes!r}")
            kl_delta = float(raw_v.get("kl_delta", 0.0))
            if not math.isfinite(kl_delta):
                raise ValueError(f"{cname}.{vn}: kl_delta must be finite, got {kl_delta!r}")
            res_gib = (
                float(raw_v["resident_gib"])
                if "resident_gib" in raw_v and raw_v["resident_gib"] is not None
                else round(float(nbytes) / _GIB_BYTES, 4)
            )
            if not math.isfinite(res_gib) or res_gib < 0.0:
                raise ValueError(f"{cname}.{vn}: resident_gib must be finite and >= 0, got {res_gib!r}")
            entry: dict[str, Any] = {
                "resident_gib": round(res_gib, 4),
                "bytes": int(nbytes),
                "kl_delta": round(kl_delta, 6),
            }
            for opt_str in ("dtype", "repo", "revision", "path", "notes"):
                val = raw_v.get(opt_str)
                if val is not None:
                    s = str(val).strip()
                    if s:
                        entry[opt_str] = s
            if "files" in raw_v and raw_v["files"] is not None:
                if not isinstance(raw_v["files"], list) or not all(
                    isinstance(f, str) and f.strip() for f in raw_v["files"]
                ):
                    raise ValueError(f"{cname}.{vn}: files must be a list of non-empty strings")
                entry["files"] = [str(f).strip() for f in raw_v["files"]]
            norm_variants[vn] = entry
        dflt = default_map.get(cname) or ("bf16" if "bf16" in norm_variants else next(iter(norm_variants)))
        if dflt not in norm_variants:
            raise ValueError(f"Default variant {dflt!r} for component {cname!r} not in {sorted(norm_variants)}")
        out[cname] = {
            "default_variant": dflt,
            "variants": norm_variants,
        }
    return out


__all__ = [
    "KL_GATE_DOMAIN_OVERRIDE",
    "KL_GATE_MIN_ABS_GAIN",
    "KL_GATE_MIN_REL_GAIN",
    "KL_GATE_STOP_FLOOR",
    "KL_GATE_TOP1_STOP_FLOOR",
    "build_component_variants",
    "evaluate_kl_gate",
]
