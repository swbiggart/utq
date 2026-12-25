# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib UTQ Index mixed-bpw & per-expert knapsack planner emitting `<200 KB` `utq.recipe.v1`."""
from __future__ import annotations

import heapq
import math
import pathlib
from typing import Any

from .._core.paths import read_safetensors_header
from ..pack.index_schemas import budget_component_warnings, check_source_stats_coverage
from ..pack import (
    UTQ_RECIPE_SCHEMA,
    canonical_json_sha256,
    decode_f16_b64,
    encode_u8_b64,
    validate_index_doc,
    validate_recipe_doc,
    validate_router_profile_doc,
)

_GIB = float(1 << 30)
_SHARD_HEADER_PAD_BYTES = 16384
_PROJ_ANALYTIC_WEIGHT: dict[str, float] = {
    "down_proj": 1.45, "w2": 1.45, "gate_proj": 1.0, "w1": 1.0, "up_proj": 1.0, "w3": 1.0,
}


def parse_domain_blend(spec: str | None) -> dict[str, float]:
    """Parse `'general'` or weighted blend `'0.6:tool_calling,0.4:code'` into normalized weights."""
    if not spec or not spec.strip():
        return {"general": 1.0}
    raw = spec.strip()
    if ":" not in raw and "," not in raw:
        return {raw: 1.0}
    weights: dict[str, float] = {}
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            w_s, name = tok.split(":", 1)
            w = float(w_s.strip())
            dname = name.strip()
        else:
            w = 1.0
            dname = tok
        if not dname or not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"Invalid domain blend token {tok!r} in {spec!r}")
        weights[dname] = weights.get(dname, 0.0) + w
    if not weights:
        raise ValueError(f"Empty domain blend specification: {spec!r}")
    tot = sum(weights.values())
    return {k: v / tot for k, v in weights.items()}


def _resolve_base_components(
    index_doc: dict[str, Any],
    component_overrides: dict[str, str] | None,
) -> tuple[dict[str, dict[str, Any]], int]:
    selected: dict[str, dict[str, Any]] = {}
    base_comps = index_doc.get("base_components") or {}
    overrides = dict(component_overrides or {})
    unknown = sorted(set(overrides) - set(base_comps))
    if unknown:
        raise ValueError(
            f"Unknown --budget-component name(s) {unknown!r} (available: {sorted(base_comps)})"
        )
    tot_bytes = 0
    for cname, cspec in sorted(base_comps.items()):
        variants = cspec["variants"]
        vname = overrides.get(cname) or cspec.get("default_variant") or next(iter(sorted(variants)))
        if vname not in variants:
            raise ValueError(
                f"Unknown variant {vname!r} for component {cname!r} (available: {sorted(variants)})"
            )
        vspec = dict(variants[vname])
        rb = vspec.get("resident_bytes")
        ok_rb = isinstance(rb, int) and not isinstance(rb, bool) and rb >= 0
        tot_bytes += rb if ok_rb else int(round(float(vspec.get("resident_gib", 0.0)) * _GIB))
        selected[cname] = {"variant": vname, **vspec}
    return selected, tot_bytes


def _layer_priority(lidx: int, n_layers: int, protect_early: int) -> float:
    if lidx < protect_early:
        return 1.35
    if lidx == n_layers - 1:
        return 1.20
    return 1.0


def _compute_expert_weights(
    lkey: str,
    e_dim: int,
    index_doc: dict[str, Any],
    domain_blend: dict[str, float],
    router_profile: dict[str, Any] | None,
    rare_expert_prior: float,
) -> list[float]:
    """Blend domain router profiles with rare-expert floor shrinkage so safety experts never starve."""
    prior = max(0.0, min(1.0, float(rare_expert_prior)))
    uniform = 1.0 / float(e_dim)
    accum = [0.0] * e_dim
    used_weight = 0.0

    if router_profile is not None:
        rlay = (router_profile.get("layers") or {}).get(lkey)
        if rlay is not None:
            r_edim = int(rlay.get("num_experts", 0))
            if r_edim != e_dim:
                raise ValueError(
                    f"Layer {lkey}: router_profile num_experts={r_edim} does not match source num_experts={e_dim}"
                )
            g2 = decode_f16_b64(rlay["routing_weight_sq_share_f16_b64"], expected_len=e_dim)
            s = sum(g2)
            if s > 0.0:
                accum = [v / s for v in g2]
                used_weight = 1.0

    if used_weight == 0.0:
        dprofs = index_doc.get("domain_profiles") or {}
        for dname, dw in domain_blend.items():
            dprof = dprofs.get(dname)
            if not isinstance(dprof, dict):
                continue
            rlay = (dprof.get("layers") or {}).get(lkey)
            if rlay is None or "routing_weight_sq_share_f16_b64" not in rlay:
                continue
            r_edim = int(rlay.get("num_experts", 0))
            if r_edim != e_dim:
                raise ValueError(
                    f"Layer {lkey}: domain_profiles[{dname!r}] num_experts={r_edim} != source num_experts={e_dim}"
                )
            g2 = decode_f16_b64(rlay["routing_weight_sq_share_f16_b64"], expected_len=e_dim)
            s = sum(g2)
            if s > 0.0:
                for e in range(e_dim):
                    accum[e] += dw * (g2[e] / s)
                used_weight += dw

    if used_weight <= 0.0:
        return [uniform] * e_dim
    return [(1.0 - prior) * (accum[e] / used_weight) + prior * uniform for e in range(e_dim)]


def _best_upgrade_step(
    u: dict[str, Any],
    cur: int,
    max_db: int | None = None,
) -> tuple[float, int] | None:
    """Find best strictly-positive byte upgrade `nxt > cur` maximizing marginal loss drop per byte."""
    b_cur = int(u["bytes"][cur])
    l_cur = float(u["loss"][cur])
    best_ratio = 0.0
    best_nxt: int | None = None
    for nxt in range(cur + 1, len(u["bytes"])):
        db = int(u["bytes"][nxt]) - b_cur
        dg = l_cur - float(u["loss"][nxt])
        if db <= 0 or dg <= 0.0:
            continue
        if max_db is not None and db > max_db:
            continue
        ratio = dg / float(db)
        if ratio > best_ratio:
            best_ratio = ratio
            best_nxt = nxt
    return (best_ratio, best_nxt) if best_nxt is not None else None


def _greedy_upgrade_knapsack(
    units: list[dict[str, Any]],
    budget_bytes: int,
) -> tuple[list[int], int]:
    """Upgrade-only greedy marginal-value/byte allocator handling equal-cost and multi-tier jumps."""
    chosen = [0] * len(units)
    used_bytes = sum(int(u["bytes"][0]) for u in units)

    # First take any zero/negative byte-cost strictly better tiers (e.g., same-bpw better codebook)
    for idx, u in enumerate(units):
        cur = 0
        for nxt in range(1, len(u["bytes"])):
            db = int(u["bytes"][nxt]) - int(u["bytes"][cur])
            dg = float(u["loss"][cur]) - float(u["loss"][nxt])
            if db <= 0 and dg > 0.0:
                used_bytes += db
                cur = nxt
        chosen[idx] = cur

    if used_bytes > budget_bytes:
        raise ValueError(
            f"Target MoE budget ({budget_bytes / _GIB:.2f} GiB) is below the lowest source tier "
            f"({used_bytes / _GIB:.2f} GiB). Increase --target-gib or select a smaller base component variant."
        )

    heap: list[tuple[float, int, int, int]] = []
    for idx, u in enumerate(units):
        step = _best_upgrade_step(u, chosen[idx])
        if step is not None:
            ratio, nxt = step
            heapq.heappush(heap, (-ratio, idx, chosen[idx], nxt))

    while heap:
        _neg_ratio, idx, cur_snap, nxt = heapq.heappop(heap)
        if chosen[idx] != cur_snap:
            continue
        u = units[idx]
        db = int(u["bytes"][nxt]) - int(u["bytes"][cur_snap])
        rem = budget_bytes - used_bytes
        if db <= rem:
            chosen[idx] = nxt
            used_bytes += db
            step = _best_upgrade_step(u, nxt)
            if step is not None:
                ratio, nxt2 = step
                heapq.heappush(heap, (-ratio, idx, nxt, nxt2))
        else:
            # Target step didn't fit; check if a smaller positive upgrade fits within remaining bytes
            fit_step = _best_upgrade_step(u, cur_snap, max_db=rem)
            if fit_step is not None:
                ratio, fit_nxt = fit_step
                heapq.heappush(heap, (-ratio, idx, cur_snap, fit_nxt))
    return chosen, used_bytes


def _derived_source_author(d: dict[str, Any]) -> str:
    if str(d.get("source_kind", "hf")) == "hf":
        return str(d["repo_id"]).split("/", 1)[0]
    raw = str(d.get("author") or "local").strip()
    return raw or "local"


def _infer_stats_free_roles(source: dict[str, Any], lkey: str) -> list[str]:
    """Discover projection roles from recorded shard metadata or local shard header when stats are absent."""
    sinfo = (source.get("shards") or {}).get(lkey)
    if isinstance(sinfo, dict) and isinstance(sinfo.get("projection_roles"), list) and sinfo["projection_roles"]:
        return sorted(str(r) for r in sinfo["projection_roles"])
    if str(source.get("source_kind")) == "local":
        ldir = source.get("local_dir")
        if isinstance(ldir, str) and isinstance(sinfo, dict) and sinfo.get("filename"):
            sp = pathlib.Path(ldir) / str(sinfo["filename"])
            if sp.is_file():
                try:
                    hdr, _, _ = read_safetensors_header(sp)
                    roles = sorted(
                        k.removesuffix(".trellis").rsplit(".", 1)[-1]
                        for k, v in hdr.items()
                        if k != "__metadata__"
                        and isinstance(v, dict)
                        and k.endswith(".trellis")
                        and len(v.get("shape", ())) == 4
                    )
                    if roles:
                        return roles
                except Exception:
                    pass
    return ["gate_proj", "up_proj", "down_proj"]


def _proj_param_count(pinfo: dict[str, Any], *, per_expert: bool = False) -> float:
    """Return parameter count weight for a stats projection entry (per expert or whole projection)."""
    sh = pinfo.get("shape")
    if isinstance(sh, list) and len(sh) == 3 and all(int(d) > 0 for d in sh):
        return float(int(sh[1]) * int(sh[2])) if per_expert else float(int(sh[0]) * int(sh[1]) * int(sh[2]))
    tbe = int(pinfo.get("trellis_bytes_per_expert", 0))
    rx2 = max(1, int(pinfo.get("bpw_x2", 4)))
    ne = max(1, int(pinfo.get("num_experts", 1)))
    if tbe > 0:
        one_exp = (float(tbe) * 16.0) / float(rx2)
        return one_exp if per_expert else one_exp * float(ne)
    return 1.0 if per_expert else float(ne)


def _resolve_index_metric_source(index_doc: dict[str, Any], sources: list[dict[str, Any]], has_full_stats: bool) -> str:
    if not has_full_stats:
        return "analytic_fallback"
    found: set[str] = set()
    top = index_doc.get("stats_metric_source")
    if isinstance(top, str) and top.strip():
        found.add(top.strip())
    for d in sources:
        ms = d.get("metric_source")
        if isinstance(ms, str) and ms.strip():
            found.add(ms.strip())
    if len(found) > 1:
        raise ValueError(f"Refusing to mix incompatible stats metric_source families: {sorted(found)}")
    if len(found) == 1:
        return next(iter(found))
    # Never claim empirical measurements when provenance is unspecified.
    return "scale_energy_proxy"


def plan_source_mix(
    index_doc: dict[str, Any],
    *,
    target_gib: float,
    granularity: str = "layer",
    domain: str = "general",
    router_profile: dict[str, Any] | None = None,
    components: dict[str, str] | None = None,
    min_rate_x2: int | None = None,
    max_rate_x2: int | None = None,
    kv_gib: float = 0.0,
    fixed_overhead_gib: float = 0.0,
    protect_early_layers: int = 3,
    rare_expert_prior: float = 0.15,
    allow_cross_author: bool = False,
    allow_local: bool = True,
    moe_only_overhead: bool = False,
) -> dict[str, Any]:
    """Plan an optimal multi-tier or per-expert checkpoint mix and emit a validated `utq.recipe.v1`."""
    validate_index_doc(index_doc, allow_local=allow_local)
    if router_profile is not None:
        validate_router_profile_doc(router_profile)
    if granularity not in ("layer", "projection", "expert"):
        raise ValueError(f"Unsupported granularity={granularity!r} (expected 'layer', 'projection', or 'expert')")
    if not math.isfinite(float(target_gib)) or float(target_gib) <= 0.0:
        raise ValueError(f"target_gib must be positive and finite, got {target_gib!r}")
    if not math.isfinite(float(kv_gib)) or float(kv_gib) < 0.0:
        raise ValueError(f"kv_gib must be finite and >= 0, got {kv_gib!r}")
    if not math.isfinite(float(fixed_overhead_gib)) or float(fixed_overhead_gib) < 0.0:
        raise ValueError(f"fixed_overhead_gib must be finite and >= 0, got {fixed_overhead_gib!r}")
    sources_all = list(index_doc["sources"])
    authors = {_derived_source_author(d) for d in sources_all}
    if len(authors) > 1 and not allow_cross_author:
        raise ValueError(
            f"Refusing to plan across multiple source authors ({sorted(authors)}) without allow_cross_author=True"
        )

    sources = sorted(
        [
            d for d in sources_all
            if (min_rate_x2 is None or int(d["bpw_x2"]) >= int(min_rate_x2))
            and (max_rate_x2 is None or int(d["bpw_x2"]) <= int(max_rate_x2))
        ],
        key=lambda d: (int(d["bpw_x2"]), int(d["codebook_id"])),
    )
    if not sources:
        raise ValueError("No source checkpoints remain after applying --min-bpw / --max-bpw filters")

    layer_sets = [set(d["shards"].keys()) for d in sources]
    if any(ls != layer_sets[0] for ls in layer_sets[1:]):
        raise ValueError("Refusing to plan across source checkpoints with mismatched layer shard sets")
    common_layers = sorted(layer_sets[0], key=lambda x: int(x) if x.isdigit() else 0)
    if not common_layers:
        raise ValueError("Source checkpoints contain zero layer shards")
    n_layers = len(common_layers)

    source_keys = [str(d.get("key") or f"r{d['bpw_x2']}_cb{d['codebook_id']}") for d in sources]
    source_stats = index_doc.get("source_stats") or {}
    has_full_stats, stats_gap = check_source_stats_coverage(source_stats, source_keys, common_layers, sources=sources)
    metric_source = _resolve_index_metric_source(index_doc, sources, has_full_stats)

    if granularity == "expert" and not has_full_stats:
        raise ValueError(
            f"granularity='expert' requires complete per-expert source stats (`utq_stats.json`: {stats_gap}). "
            "Use --granularity layer or --granularity projection for analytic fallback, "
            "or run `utq index stats` on every source first."
        )

    selected_components, comp_bytes = _resolve_base_components(index_doc, components)
    req_target_gib, req_kv_gib, req_fixed_gib = float(target_gib), float(kv_gib), float(fixed_overhead_gib)
    req_target_bytes, kv_bytes = int(round(req_target_gib * _GIB)), int(round(req_kv_gib * _GIB))
    fixed_ov_bytes = int(round(req_fixed_gib * _GIB))
    weights_budget_bytes = req_target_bytes - kv_bytes - fixed_ov_bytes
    if weights_budget_bytes <= 0:
        raise ValueError(
            f"Reserved kv_gib ({req_kv_gib:.2f} GiB) + fixed_overhead_gib ({req_fixed_gib:.2f} GiB) "
            f">= target_gib ({req_target_gib:.2f} GiB)"
        )
    moe_budget_bytes = weights_budget_bytes - comp_bytes
    if moe_budget_bytes <= 0:
        raise ValueError(
            f"Selected base components ({comp_bytes / _GIB:.2f} GiB) + reserves "
            f"({req_kv_gib + req_fixed_gib:.2f} GiB) >= target_gib={req_target_gib:.2f} GiB"
        )
    weights_budget_gib = weights_budget_bytes / _GIB

    domain_blend = parse_domain_blend(domain)
    if router_profile is None:
        dprofs = index_doc.get("domain_profiles") or {}
        missing_domains = sorted(d for d in domain_blend if d != "general" and d not in dprofs)
        if missing_domains:
            raise ValueError(
                f"Unknown --domain profile(s) {missing_domains!r} not in UTQ Index "
                f"(available: {sorted(dprofs) or ['general']}; pass --router-profile for custom domains)"
            )

    recipe_sources: dict[str, dict[str, Any]] = {}
    for sk, d in zip(source_keys, sources):
        entry: dict[str, Any] = {
            "source_kind": d["source_kind"],
            "author": _derived_source_author(d),
            "bpw_x2": int(d["bpw_x2"]),
            "codebook_id": int(d["codebook_id"]),
            "shards": d["shards"],
        }
        if d["source_kind"] == "hf":
            entry["repo_id"] = d["repo_id"]
            entry["revision"] = d["revision"]
        else:
            entry["local_dir"] = d["local_dir"]
        recipe_sources[sk] = entry

    layers_recipe: dict[str, dict[str, Any]] = {}
    total_weighted_rx2 = 0.0
    total_param_weight = 0.0
    fixed_shard_overhead = 0

    if granularity == "layer":
        units: list[dict[str, Any]] = []
        for li_pos, lkey in enumerate(common_layers):
            lidx = int(lkey) if lkey.isdigit() else li_pos
            lpri = _layer_priority(lidx, n_layers, protect_early_layers)
            b_vec = [int(d["shards"][lkey]["size_bytes"]) for d in sources]
            l_vec: list[float] = []
            layer_params = 0.0
            for si, (sk, d) in enumerate(zip(source_keys, sources)):
                if has_full_stats and lkey in source_stats[sk]:
                    projs = source_stats[sk][lkey]["projections"]
                    err_sum = 0.0
                    if si == 0:
                        layer_params = sum(_proj_param_count(pi, per_expert=False) for pi in projs.values())
                    for role, pinfo in projs.items():
                        e_dim = int(pinfo["num_experts"])
                        ew = _compute_expert_weights(
                            lkey, e_dim, index_doc, domain_blend, router_profile, rare_expert_prior
                        )
                        herr = decode_f16_b64(pinfo["h_err_f16_b64"], expected_len=e_dim)
                        pw = _PROJ_ANALYTIC_WEIGHT.get(role, 1.0)
                        err_sum += pw * sum(ew[e] * herr[e] for e in range(e_dim))
                    l_vec.append(lpri * err_sum)
                else:
                    if si == 0:
                        layer_params = float(b_vec[0]) * 16.0 / max(1.0, float(int(d["bpw_x2"])))
                    l_vec.append(lpri * (2.0 ** (-0.5 * int(d["bpw_x2"]))))
            units.append({"lkey": lkey, "bytes": b_vec, "loss": l_vec, "params": max(1.0, layer_params)})
        chosen, used_bytes = _greedy_upgrade_knapsack(units, moe_budget_bytes)
        for u, ci in zip(units, chosen):
            layers_recipe[u["lkey"]] = {"mode": "whole_layer", "source": source_keys[ci]}
            p_wt = float(u["params"])
            total_weighted_rx2 += float(sources[ci]["bpw_x2"]) * p_wt
            total_param_weight += p_wt

    elif granularity == "projection":
        units = []
        for li_pos, lkey in enumerate(common_layers):
            lidx = int(lkey) if lkey.isdigit() else li_pos
            lpri = _layer_priority(lidx, n_layers, protect_early_layers)
            if has_full_stats and lkey in source_stats[source_keys[0]]:
                roles = sorted(source_stats[source_keys[0]][lkey]["projections"].keys())
                min_trellis_sum = sum(
                    int(source_stats[source_keys[0]][lkey]["projections"][r]["trellis_bytes_per_expert"])
                    * int(source_stats[source_keys[0]][lkey]["projections"][r]["num_experts"])
                    for r in roles
                )
                fixed_shard_overhead += max(
                    _SHARD_HEADER_PAD_BYTES,
                    int(sources[0]["shards"][lkey]["size_bytes"]) - min_trellis_sum,
                )
            else:
                roles = _infer_stats_free_roles(sources[0], lkey)
            for role in roles:
                pw = _PROJ_ANALYTIC_WEIGHT.get(role, 1.0)
                b_vec = []
                l_vec = []
                proj_params = 0.0
                for si, (sk, d) in enumerate(zip(source_keys, sources)):
                    if has_full_stats and lkey in source_stats[sk] and role in source_stats[sk][lkey]["projections"]:
                        pinfo = source_stats[sk][lkey]["projections"][role]
                        e_dim = int(pinfo["num_experts"])
                        if si == 0:
                            proj_params = _proj_param_count(pinfo, per_expert=False)
                        b_vec.append(int(pinfo["trellis_bytes_per_expert"]) * e_dim)
                        ew = _compute_expert_weights(
                            lkey, e_dim, index_doc, domain_blend, router_profile, rare_expert_prior
                        )
                        herr = decode_f16_b64(pinfo["h_err_f16_b64"], expected_len=e_dim)
                        l_vec.append(lpri * pw * sum(ew[e] * herr[e] for e in range(e_dim)))
                    else:
                        b_est = int(d["shards"][lkey]["size_bytes"]) // max(1, len(roles))
                        if si == 0:
                            proj_params = float(b_est) * 16.0 / max(1.0, float(int(d["bpw_x2"])))
                        b_vec.append(b_est)
                        l_vec.append(lpri * pw * (2.0 ** (-0.5 * int(d["bpw_x2"]))))
                units.append({"lkey": lkey, "role": role, "bytes": b_vec, "loss": l_vec, "params": max(1.0, proj_params)})
        chosen, trellis_used = _greedy_upgrade_knapsack(units, moe_budget_bytes - fixed_shard_overhead)
        used_bytes = trellis_used + fixed_shard_overhead
        by_layer: dict[str, dict[str, str]] = {}
        for u, ci in zip(units, chosen):
            by_layer.setdefault(u["lkey"], {})[u["role"]] = source_keys[ci]
            p_wt = float(u["params"])
            total_weighted_rx2 += float(sources[ci]["bpw_x2"]) * p_wt
            total_param_weight += p_wt
        for lkey in common_layers:
            pmap = by_layer[lkey]
            uniq = set(pmap.values())
            if len(uniq) == 1:
                layers_recipe[lkey] = {"mode": "whole_layer", "source": next(iter(uniq))}
            else:
                layers_recipe[lkey] = {"mode": "per_projection", "projections": pmap}

    else:  # granularity == "expert"
        units = []
        layer_meta: dict[str, tuple[int, list[str]]] = {}
        for li_pos, lkey in enumerate(common_layers):
            lidx = int(lkey) if lkey.isdigit() else li_pos
            lpri = _layer_priority(lidx, n_layers, protect_early_layers)
            p0 = source_stats[source_keys[0]][lkey]["projections"]
            roles = sorted(p0.keys())
            e_dim = int(p0[roles[0]]["num_experts"])
            layer_meta[lkey] = (e_dim, roles)
            min_trellis_sum = sum(
                int(p0[r]["trellis_bytes_per_expert"]) * int(p0[r]["num_experts"]) for r in roles
            )
            if moe_only_overhead:
                scales_b = sum(int(p0[r]["shape"][0]) * int(p0[r]["shape"][1]) * 4 for r in roles)
                signs_b = sum((int(p0[r]["shape"][2]) // 32) * 4 for r in roles)
                fixed_shard_overhead += scales_b + signs_b + (2 * e_dim * len(roles))
            else:
                fixed_shard_overhead += max(
                    _SHARD_HEADER_PAD_BYTES, int(sources[0]["shards"][lkey]["size_bytes"]) - min_trellis_sum
                ) + (2 * e_dim * len(roles))
            ew = _compute_expert_weights(lkey, e_dim, index_doc, domain_blend, router_profile, rare_expert_prior)
            for role in roles:
                pw = _PROJ_ANALYTIC_WEIGHT.get(role, 1.0)
                exp_params = max(1.0, _proj_param_count(p0[role], per_expert=True))
                herr_by_s = [
                    decode_f16_b64(source_stats[sk][lkey]["projections"][role]["h_err_f16_b64"], expected_len=e_dim)
                    for sk in source_keys
                ]
                eb_by_s = [int(source_stats[sk][lkey]["projections"][role]["trellis_bytes_per_expert"]) for sk in source_keys]
                for e in range(e_dim):
                    units.append({
                        "lkey": lkey, "role": role, "e": e, "bytes": eb_by_s, "params": exp_params,
                        "loss": [lpri * pw * ew[e] * herr_by_s[si][e] for si in range(len(sources))],
                    })
        chosen, trellis_used = _greedy_upgrade_knapsack(units, moe_budget_bytes - fixed_shard_overhead)
        used_bytes = trellis_used + fixed_shard_overhead
        grid: dict[tuple[str, str], list[int]] = {
            (lk, role): [0] * layer_meta[lk][0] for lk in common_layers for role in layer_meta[lk][1]
        }
        for u, ci in zip(units, chosen):
            grid[(u["lkey"], u["role"])][u["e"]] = ci
            p_wt = float(u["params"])
            total_weighted_rx2 += float(sources[ci]["bpw_x2"]) * p_wt
            total_param_weight += p_wt
        for lkey in common_layers:
            e_dim, roles = layer_meta[lkey]
            proj_out: dict[str, Any] = {}
            all_same_source: set[str] = set()
            has_ragged = False
            for role in roles:
                cis = grid[(lkey, role)]
                if len(set(cis)) == 1:
                    proj_out[role] = sk = source_keys[cis[0]]
                    all_same_source.add(sk)
                else:
                    has_ragged = True
                    proj_out[role] = {
                        "expert_bpw_x2_b64": encode_u8_b64([int(sources[c]["bpw_x2"]) for c in cis]),
                        "expert_codebook_id_b64": encode_u8_b64([int(sources[c]["codebook_id"]) for c in cis]),
                    }
            layers_recipe[lkey] = (
                {"mode": "whole_layer", "source": next(iter(all_same_source))}
                if not has_ragged and len(all_same_source) == 1
                else (
                    {"mode": "per_expert", "num_experts": e_dim, "projections": proj_out}
                    if has_ragged else {"mode": "per_projection", "projections": proj_out}
                )
            )
    used_total_bytes = int(used_bytes) + comp_bytes + kv_bytes + fixed_ov_bytes
    if used_total_bytes > req_target_bytes:
        raise ValueError(f"Exact byte cap violated: used={used_total_bytes} > target={req_target_bytes}")
    avg_quant_bpw = 0.5 * (total_weighted_rx2 / max(1.0, total_param_weight))
    moe_gib, comp_gib = used_bytes / _GIB, comp_bytes / _GIB
    weights_gib, est_resident_gib = moe_gib + comp_gib, moe_gib + comp_gib + req_kv_gib + req_fixed_gib
    recipe: dict[str, Any] = {
        "schema_version": UTQ_RECIPE_SCHEMA, "base_model": str(index_doc["base_model"]),
        "compat_fingerprint": str(index_doc["compat_fingerprint"]),
        "author": next(iter(authors)) if len(authors) == 1 else "multi-author",
        "granularity": granularity, "metric_source": metric_source, "domain_blend": domain_blend,
        "target_gib": round(req_target_gib, 4), "weights_budget_gib": round(weights_budget_gib, 4),
        "kv_reserve_gib": round(req_kv_gib, 4), "fixed_overhead_gib": round(req_fixed_gib, 4),
        "estimated_moe_gib": round(moe_gib, 4), "estimated_components_gib": round(comp_gib, 4),
        "estimated_total_bytes": used_total_bytes, "weights_gib": round(weights_gib, 4),
        "estimated_resident_gib": round(est_resident_gib, 4),
        "headroom_gib": round(req_target_gib - est_resident_gib, 4), "avg_quant_bpw": round(avg_quant_bpw, 4),
        "selected_components": selected_components, "sources": recipe_sources, "layers": layers_recipe,
    }
    for k in ("base_manifest_sha256", "base_revision"):
        if index_doc.get(k):
            recipe[k] = str(index_doc[k])
    if (cw := budget_component_warnings(recipe)):
        recipe["warnings"] = cw
    validate_recipe_doc(recipe, allow_local=allow_local)
    recipe["recipe_sha256"] = canonical_json_sha256(recipe)
    return recipe
