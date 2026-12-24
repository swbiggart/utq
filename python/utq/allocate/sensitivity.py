# SPDX-License-Identifier: Apache-2.0
"""Pin specification parsing and JSON/JSONL sensitivity loading for `utq.allocate`."""
from __future__ import annotations

import json
import math
import pathlib
import re
from typing import Any

from .types import ProjectionSpec, bpw_to_bpw_x2

# Measured UTQ relative KL distortion curve indexed by bpw_x2 (2..12 = 1.0..6.0 bpw), normalized to 1.0 at 2.5 bpw.
# Matches the empirically measured ~2.88 dB / +0.5 bpw slope (gamma ~= 0.515) at >= 2.5 bpw and steeper sub-2.5 bpw
# feedback curvature while remaining strictly convex (strictly decreasing marginal step gains) for exact greedy solving.
EMPIRICAL_DISTORTION_CURVE: dict[int, float] = {
    2: 10.5000,
    3: 4.6000,
    4: 2.1000,
    5: 1.0000,
    6: 0.5150,
    7: 0.2652,
    8: 0.1366,
    9: 0.0703,
    10: 0.0362,
    11: 0.0186,
    12: 0.0096,
}


def resolve_distortion_curve(
    distortion_curve: str = "power",
    *,
    gamma: float = 0.53,
    ref_rx2: int = 5,
    custom_curve: dict[int, float] | None = None,
    min_rx2: int = 3,
) -> dict[int, float]:
    """Resolve `{bpw_x2: relative_loss}` curve (`power`, `empirical`, or validated custom curve)."""
    if custom_curve is not None:
        out: dict[int, float] = {}
        for k, v in custom_curve.items():
            rk = int(k)
            fv = float(v)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"Invalid distortion_curve entry {k!r}: {v!r} (must be finite positive)")
            out[rk] = fv
        req_lo = max(2, int(min_rx2))
        missing = [r for r in range(req_lo, 13) if r not in out]
        if missing:
            raise ValueError(f"custom_curve must cover all bpw_x2 {req_lo}..12 (missing: {missing})")
        ks = sorted(out.keys())
        for a, b in zip(ks, ks[1:]):
            if out[b] >= out[a]:
                raise ValueError(f"distortion_curve must be strictly decreasing with bpw (got {a}:{out[a]} -> {b}:{out[b]})")
        for r in range(req_lo, 11):
            if r not in out or (r + 1) not in out or (r + 2) not in out:
                continue
            d0 = out[r] - out[r + 1]
            d1 = out[r + 1] - out[r + 2]
            if d1 >= d0:
                raise ValueError(
                    f"distortion_curve must be strictly convex "
                    f"(marginal gain at {r}->{r + 1} is {d0:.6g} <= {r + 1}->{r + 2} {d1:.6g})"
                )
        return out
    if distortion_curve == "power":
        return {r: float(gamma) ** (r - ref_rx2) for r in range(2, 13)}
    if distortion_curve == "empirical":
        return dict(EMPIRICAL_DISTORTION_CURVE)
    raise ValueError(f"Unsupported distortion_curve={distortion_curve!r} (expected 'power' or 'empirical')")


def parse_pins(pin_spec: str | None, layer_ids: list[int]) -> tuple[dict[int, int], dict[str, int]]:
    """Parse `--pin` into `(layer_pins, proj_pins)`.

    Supports:
      - Layer ranges: `0-2:4.5,39:3.5`
      - Projection patterns: `L24.down_proj:3.5`, `*.down_proj:3.5`, `*.mlp.down_proj:3.5`, or full tensor prefix
    """
    layer_pins: dict[int, int] = {}
    proj_pins: dict[str, int] = {}
    if not pin_spec or not pin_spec.strip():
        return layer_pins, proj_pins
    valid_set = set(layer_ids)
    for seg in pin_spec.split(","):
        seg = seg.strip()
        if not seg:
            continue
        if ":" not in seg:
            raise ValueError(f"Invalid pin segment {seg!r}; expected TARGET:BPW")
        lhs, rstr = seg.rsplit(":", 1)
        lhs = lhs.strip()
        rx2 = bpw_to_bpw_x2(rstr)
        if re.fullmatch(r"\d+-\d+", lhs):
            lo_s, hi_s = lhs.split("-", 1)
            lo_i, hi_i = int(lo_s), int(hi_s)
            if lo_i > hi_i:
                raise ValueError(f"Invalid inverted pin range {lhs!r}")
            for lid in range(lo_i, hi_i + 1):
                if lid not in valid_set:
                    raise ValueError(f"Pin layer {lid} not present in quantizable checkpoint layers")
                layer_pins[lid] = rx2
        elif lhs.isdigit():
            lid = int(lhs)
            if lid not in valid_set:
                raise ValueError(f"Pin layer {lid} not present in quantizable checkpoint layers")
            layer_pins[lid] = rx2
        else:
            proj_pins[lhs] = rx2
    return layer_pins, proj_pins


def _validate_sens_value(val: float, key: Any) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite sensitivity value {val!r} for {key!r}")
    if f < 0.0:
        raise ValueError(f"Negative sensitivity value {f} for {key!r} (expected >= 0)")
    return max(f, 1e-12)


def _load_single_sensitivity(
    spec: str | pathlib.Path | dict[str, Any],
) -> tuple[str, float | None, dict[int, float], dict[str, float]]:
    """Load one sensitivity source -> `(source_name, gamma_opt, layer_sens, proj_sens)`."""
    if isinstance(spec, dict):
        obj = spec
        src = str(obj.get("source", "dict"))
        gamma = float(obj["gamma"]) if "gamma" in obj and obj["gamma"] is not None else None
        lsens = {int(k): _validate_sens_value(v, k) for k, v in (obj.get("layers") or {}).items()}
        psens = {str(k): _validate_sens_value(v, k) for k, v in (obj.get("projections") or {}).items()}
        return src, gamma, lsens, psens

    s = str(spec).strip()
    if s.lower() == "uniform":
        return "uniform", None, {}, {}

    if s.startswith("file:"):
        s = s[5:]
    p = pathlib.Path(s)
    if not p.is_file():
        raise FileNotFoundError(f"Sensitivity file not found: {p}")

    if p.suffix.lower() == ".jsonl":
        lsens_acc: dict[int, list[float]] = {}
        psens_acc: dict[str, list[float]] = {}
        modes_seen: set[str] = set()
        with open(p, "r", encoding="utf-8") as f:
            for lno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                for mk in ("mode", "kind", "sweep"):
                    if mk in rec and rec[mk] is not None and str(rec[mk]).strip():
                        modes_seen.add(str(rec[mk]).strip().lower())
                val = None
                for vk in ("sensitivity", "dkl_core", "dkl", "kl_delta", "kl", "loss_delta", "score"):
                    if vk in rec and rec[vk] is not None:
                        val = float(rec[vk])
                        if not math.isfinite(val):
                            raise ValueError(f"{p}:{lno}: non-finite sensitivity {val!r}")
                        break
                if val is None:
                    continue
                if "projection" in rec or "prefix" in rec:
                    pk = str(rec.get("prefix") or rec["projection"])
                    psens_acc.setdefault(pk, []).append(val)
                elif "layer" in rec or "layer_idx" in rec:
                    lid = int(rec.get("layer") if "layer" in rec else rec["layer_idx"])
                    lsens_acc.setdefault(lid, []).append(val)
        if len(modes_seen) > 1:
            raise ValueError(
                f"{p}: mixed sensitivity sweep modes {sorted(modes_seen)} in one JSONL "
                "(do not combine LOO(+) and promote-one(-) logs)"
            )
        for label, acc in (("layer", lsens_acc), ("projection", psens_acc)):
            pos_keys = sum(1 for vs in acc.values() if max(vs) > 1e-3)
            neg_keys = sum(1 for vs in acc.values() if min(vs) < -1e-3)
            if pos_keys >= 2 and neg_keys >= 2:
                raise ValueError(
                    f"{p}: mixed large positive ({pos_keys} {label}s) and negative ({neg_keys} {label}s) "
                    "deltas in one JSONL (do not combine LOO(+) and promote-one(-) logs)"
                )
        lsens = {k: max(abs(sum(vs) / len(vs)), 1e-12) for k, vs in lsens_acc.items()}
        psens = {k: max(abs(sum(vs) / len(vs)), 1e-12) for k, vs in psens_acc.items()}
        return f"jsonl:{p.name}", None, lsens, psens

    obj = json.loads(p.read_text(encoding="utf-8"))
    src = str(obj.get("source", f"file:{p.name}"))
    gamma = float(obj["gamma"]) if "gamma" in obj and obj["gamma"] is not None else None
    lsens = {int(k): _validate_sens_value(v, k) for k, v in (obj.get("layers") or {}).items()}
    psens = {str(k): _validate_sens_value(v, k) for k, v in (obj.get("projections") or {}).items()}
    return src, gamma, lsens, psens


def _combine_sens_maps(maps: list[dict[Any, float]], combine: str) -> dict[Any, float]:
    """Normalize each domain map over shared keys (when non-empty) and combine (`max` or `mean`)."""
    non_empty = [m for m in maps if m]
    if not non_empty:
        return {}
    shared = set.intersection(*(set(m.keys()) for m in non_empty))
    normed: list[dict[Any, float]] = []
    for m in non_empty:
        ref_vals = [m[k] for k in shared] if shared else list(m.values())
        mean_v = max(sum(ref_vals) / float(len(ref_vals)), 1e-12)
        normed.append({k: v / mean_v for k, v in m.items()})
    all_keys = {k for m in normed for k in m}
    merged: dict[Any, float] = {}
    for k in all_keys:
        vals = [m[k] for m in normed if k in m]
        merged[k] = max(vals) if combine == "max" else (sum(vals) / float(len(vals)))
    return merged


def load_sensitivity(
    spec: str | pathlib.Path | dict[str, Any] | list[Any] | tuple[Any, ...],
    *,
    combine: str = "max",
) -> tuple[str, float | None, dict[int, float], dict[str, float]]:
    """Load one or more sensitivity sources -> `(source_name, gamma_opt, layer_sens, proj_sens)`.

    Accepts `"uniform"`, an in-memory dict, a single `.json`/`.jsonl` file, OR a comma-separated
    list / sequence of multi-domain sensitivity files combined after per-domain mean normalization
    via `combine="max"` (minimax domain protection) or `"mean"`.
    """
    if combine not in ("max", "mean"):
        raise ValueError(f"Unsupported sensitivity combine={combine!r} (expected 'max' or 'mean')")

    items: list[Any] | None = None
    if isinstance(spec, (list, tuple)):
        items = list(spec)
    elif isinstance(spec, str) and "," in spec:
        raw_s = spec.strip()
        cand_s = raw_s[5:] if raw_s.startswith("file:") else raw_s
        if not pathlib.Path(cand_s).is_file():
            parts = [part.strip() for part in raw_s.split(",") if part.strip()]
            if len(parts) >= 2:
                items = parts

    if items is None:
        return _load_single_sensitivity(spec)  # type: ignore[arg-type]
    if not items:
        return "uniform", None, {}, {}
    if len(items) == 1:
        return _load_single_sensitivity(items[0])

    loaded = [_load_single_sensitivity(it) for it in items]
    srcs = [r[0] for r in loaded]
    gammas = [r[1] for r in loaded if r[1] is not None]
    gamma_out = gammas[0] if len(set(gammas)) == 1 else None
    merged_l = _combine_sens_maps([r[2] for r in loaded], combine)
    merged_p = _combine_sens_maps([r[3] for r in loaded], combine)
    return f"multi({combine}):{'+'.join(srcs)}", gamma_out, merged_l, merged_p


def _match_proj_pin(
    proj: ProjectionSpec,
    layer_pins: dict[int, int],
    proj_pins: dict[str, int],
    matched_keys: set[str],
) -> int | None:
    if proj.prefix in proj_pins:
        matched_keys.add(proj.prefix)
        return proj_pins[proj.prefix]
    leaf = proj.short_name.rsplit(".", 1)[-1]
    for pat_k in (
        f"L{proj.layer_idx}.{proj.short_name}",
        f"L{proj.layer_idx}.{leaf}",
        f"*.{proj.short_name}",
        f"*.{leaf}",
    ):
        if pat_k in proj_pins:
            matched_keys.add(pat_k)
            return proj_pins[pat_k]
    if proj.layer_idx in layer_pins:
        return layer_pins[proj.layer_idx]
    return None


__all__ = [
    "EMPIRICAL_DISTORTION_CURVE",
    "_match_proj_pin",
    "_validate_sens_value",
    "load_sensitivity",
    "parse_pins",
    "resolve_distortion_curve",
]
