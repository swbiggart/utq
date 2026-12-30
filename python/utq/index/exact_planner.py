# SPDX-License-Identifier: Apache-2.0
"""Byte-capped fused gate/up planner with role-normalized per-expert losses."""
from __future__ import annotations

import itertools
import pathlib
from typing import Any, Sequence

from ..allocate.mix_planner import (
    _derived_source_author, _layer_priority, _proj_param_count,
    _resolve_base_components, _resolve_index_metric_source, parse_domain_blend,
)
from ..pack import (
    UTQ_RECIPE_SCHEMA, canonical_json_sha256, encode_u8_b64,
    validate_router_profile_doc,
)
from ._rate_compat import validate_index_doc_compat as validate_index_doc, validate_recipe_doc_compat as validate_recipe_doc
from ..pack.index_schemas import budget_component_warnings, check_source_stats_coverage
from ._exact_budget import (
    classify_roles as _classify_roles,
    compute_effective_gcd,
    compute_layer_shard_overheads,
    recipe_can_fuse_gu_status as _recipe_can_fuse_gu_status,
    resolve_component_bytes,
    resolve_dense_carrier_overheads,
    split_extra_ov,
    validate_exact_budget as _validate_exact_budget,
    validate_requested_domains,
)
from . import _defaults
from ._exact_dp import (
    _INF, _TIE_TOL, combine_layers_exact_bytes, compute_role_marginals,
    isotonic_nonincreasing, isotonic_nonincreasing_by_rate,
    load_imputed_isotonic_h_err, reconstruct_k2, solve_layer_subset_dp, solve_layer_subset_k2_masked,
)
from ._exact_lagrangian import solve_lagrangian
from ._helpers import _HEX64_RX
from ._local_base import LocalCheckpointInfo, inspect_local_checkpoint, validate_local_config_matches_sources
from ._local_reuse import load_expert_hash_sidecar
from ._reuse_bias import run_minimize_diff_pass

_GIB = float(1 << 30)


def verify_recipe_can_fuse_gu(recipe: dict[str, Any]) -> bool:
    """Assert `can_fuse_gu` (rate/codebook equality + shared gate/up signs) on every layer."""
    ok, reason = _recipe_can_fuse_gu_status(recipe)
    if not ok:
        raise ValueError(reason or "can_fuse_gu check failed")
    return True


def plan_exact_per_expert_mix(
    index_doc: dict[str, Any],
    *,
    target_bytes: int | None = None,
    target_gib: float | None = None,
    fixed_non_routed_bytes: int = 0,
    tie_mode: str = "gu",
    max_k: int = _defaults.MAX_K,
    domain: str = "general",
    router_profile: dict[str, Any] | None = None,
    components: dict[str, str] | None = None,
    min_rate_x2: int | None = None,
    max_rate_x2: int | None = None,
    kv_gib: float = 0.0,
    fixed_overhead_gib: float = 0.0,
    rare_prior: float = _defaults.RARE_PRIOR,
    traffic_power: float = _defaults.TRAFFIC_POWER,
    sensitivity_file: str | pathlib.Path | None = None,
    sensitivity_blend: float | None = None,
    protect_early_layers: int | str = "auto",
    role_weights: dict[str, float] | None = None,
    min_hits: int = 200,
    allowed_subsets: Sequence[Sequence[tuple[int, int]]] | None = None,
    allow_cross_author: bool = False,
    allow_local: bool = True,
    include_ragged_u8_overhead: bool = True,
    moe_only_overhead: bool = False,
    _resident_overheads: dict[str, int] | None = None,
    dense_carrier_dir: str | pathlib.Path | None = None,
    require_complete_budget: bool = False,
    local_checkpoint_dir: str | pathlib.Path | None = None,
    minimize_diff: bool = False,
    expert_hashes_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Plan a fused gate/up mix with exact byte accounting and a per-layer tier limit."""
    validate_index_doc(index_doc, allow_local=allow_local)
    if router_profile is not None:
        validate_router_profile_doc(router_profile)
    if tie_mode not in ("gu", "gud"):
        raise ValueError(f"tie_mode must be 'gu' or 'gud', got {tie_mode!r}")
    if max_k not in (1, 2, 3):
        raise ValueError(f"max_k must be 1, 2, or 3, got {max_k!r}")
    if minimize_diff and local_checkpoint_dir is None:
        raise ValueError("minimize_diff requires local_checkpoint_dir")
    if local_checkpoint_dir is not None and dense_carrier_dir is not None:
        raise ValueError("Cannot combine local_checkpoint_dir with dense_carrier_dir")
    pinned_eh_sha = index_doc.get("expert_hashes_sha256")
    if pinned_eh_sha is not None and (not isinstance(pinned_eh_sha, str) or not _HEX64_RX.fullmatch(pinned_eh_sha)):
        raise ValueError(
            f"utq_index.expert_hashes_sha256 must be a lowercase 64-hex SHA-256 string, got {pinned_eh_sha!r}"
        )
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None = None
    if expert_hashes_path is not None:
        if not pinned_eh_sha:
            raise ValueError("Refusing unpinned --expert-hashes: index is missing expert_hashes_sha256")
        expert_hashes = load_expert_hash_sidecar(expert_hashes_path, expected_sha256=pinned_eh_sha)
    req_target_bytes, req_target_gib = _validate_exact_budget(
        target_bytes, target_gib, fixed_non_routed_bytes, kv_gib, fixed_overhead_gib
    )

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
    bpw_x2s = [int(d["bpw_x2"]) for d in sources]
    cb_ids = [int(d["codebook_id"]) for d in sources]
    source_stats = index_doc.get("source_stats") or {}
    has_full_stats, stats_gap = check_source_stats_coverage(source_stats, source_keys, common_layers, sources=sources)
    if not has_full_stats:
        raise ValueError(f"Exact per-expert DP planning requires complete source_stats coverage ({stats_gap})")
    metric_source = _resolve_index_metric_source(index_doc, sources, has_full_stats=True)

    selected_components, _ = _resolve_base_components(index_doc, components)
    domain_blend = parse_domain_blend(domain)
    validate_requested_domains(index_doc, domain_blend, common_layers, router_profile)
    comp_bytes = resolve_component_bytes(selected_components)
    comp_gib = comp_bytes / _GIB
    has_base_budget = bool(selected_components) or int(fixed_non_routed_bytes) > 0
    if require_complete_budget and not has_base_budget:
        raise ValueError(
            "Index declares no base_components and fixed_non_routed_bytes=0; refusing to promise a total checkpoint cap."
        )
    budget_scope = "total_resident" if has_base_budget else "routed_shards_only"
    kv_bytes = int(round(float(kv_gib) * _GIB))
    fixed_ov_bytes = int(round(float(fixed_overhead_gib) * _GIB))

    roles_by_layer: dict[str, tuple[str, str, str]] = {}
    e_by_layer: dict[str, int] = {}
    step_bytes_lr: dict[str, tuple[int, int, int]] = {}
    scale_bytes_lr: dict[str, tuple[int, int, int]] = {}
    param_per_er: dict[str, tuple[float, float, float]] = {}

    def _layer_projs(sk: str, lk: str) -> dict[str, Any]:
        ent = source_stats[sk]
        lay_map = ent["layers"] if ("layers" in ent and lk not in ent) else ent
        return lay_map[lk]["projections"]

    for lkey in common_layers:
        p0 = _layer_projs(source_keys[0], lkey)
        roles = _classify_roles(list(p0.keys()))
        roles_by_layer[lkey] = roles
        e_dim = int(p0[roles[0]]["num_experts"])
        e_by_layer[lkey] = e_dim
        s_steps: list[int] = []
        s_scales: list[int] = []
        p_cnts: list[float] = []
        for role in roles:
            tbe0 = int(p0[role]["trellis_bytes_per_expert"])
            if tbe0 <= 0 or tbe0 % bpw_x2s[0] != 0:
                raise ValueError(f"Layer {lkey} {role}: invalid trellis_bytes_per_expert={tbe0} for bpw_x2={bpw_x2s[0]}")
            unit_b = tbe0 // bpw_x2s[0]
            for ti, sk in enumerate(source_keys):
                tbe_t = int(_layer_projs(sk, lkey)[role]["trellis_bytes_per_expert"])
                if tbe_t != unit_b * bpw_x2s[ti]:
                    raise ValueError(
                        f"Layer {lkey} {role}: source {sk!r} trellis_bytes_per_expert={tbe_t} != {unit_b * bpw_x2s[ti]}"
                    )
            s_steps.append(unit_b)
            sh_r = p0[role].get("shape") or [e_dim, 0, 0]
            s_scales.append(int(sh_r[1]) * 4 if len(sh_r) >= 2 else 0)
            p_cnts.append(_proj_param_count(p0[role], per_expert=True))
        step_bytes_lr[lkey] = (s_steps[0], s_steps[1], s_steps[2])
        scale_bytes_lr[lkey] = (s_scales[0], s_scales[1], s_scales[2])
        param_per_er[lkey] = (p_cnts[0], p_cnts[1], p_cnts[2])

    local_info: LocalCheckpointInfo | None = None
    if local_checkpoint_dir is not None:
        idx_base_sha = index_doc.get("base_manifest_sha256")
        local_info = inspect_local_checkpoint(
            local_checkpoint_dir,
            expected_compat_fp=str(index_doc["compat_fingerprint"]),
            expected_overlay_base_sha=str(idx_base_sha) if idx_base_sha else None,
            expected_layers=set(common_layers),
            verify_hashes=True,
            require_base_sha=True,
        )
        validate_local_config_matches_sources(local_info, {sk: d for sk, d in zip(source_keys, sources)})

    carrier_ov = resolve_dense_carrier_overheads(
        dense_carrier_dir, common_layers, sources, source_stats, source_keys, roles_by_layer,
        layer_paths_by_layer=local_info.routed_layer_shards if local_info is not None else None,
    )
    shard_ov_by_tier, base_ov, ov_extra = compute_layer_shard_overheads(
        sources=sources, common_layers=common_layers, e_by_layer=e_by_layer, step_bytes_lr=step_bytes_lr,
        bpw_x2s=bpw_x2s, roles_by_layer=roles_by_layer, layer_projs_fn=_layer_projs,
        source_keys=source_keys, moe_only_overhead=moe_only_overhead,
        carrier_ov_by_layer=_resident_overheads or carrier_ov,
    )

    protect_early_layers = _defaults.protected_count(protect_early_layers, n_layers)
    traffic = _defaults.layer_traffic(
        index_doc, e_by_layer, source_keys, domain_blend, router_profile, rare_prior, traffic_power,
        sensitivity_file=sensitivity_file, sensitivity_blend=sensitivity_blend,
    )
    h_star, imputed_curves = load_imputed_isotonic_h_err(
        source_stats, source_keys, common_layers, roles_by_layer, e_by_layer, bpw_x2s=bpw_x2s, min_hits=min_hits
    )
    marginals = compute_role_marginals(h_star, traffic, common_layers, bpw_x2s)

    rw_norm = _defaults.normalized_weights(role_weights)

    all_steps = [
        (sg + su + sd) if tie_mode == "gud" else step
        for sg, su, sd in step_bytes_lr.values()
        for step in ((sg + su + sd,) if tie_mode == "gud" else (sg + su, sd))
    ]
    unit_gcd, max_rem_sum, exact_rem_mode = compute_effective_gcd(all_steps, ov_extra, common_layers)

    base_rx2 = bpw_x2s[0]
    min_trellis_bytes = sum(e_by_layer[lk] * sum(step_bytes_lr[lk]) * base_rx2 for lk in common_layers)
    fixed_total_bytes = fixed_non_routed_bytes + comp_bytes + kv_bytes + fixed_ov_bytes + sum(base_ov.values())
    delta_bytes = req_target_bytes - fixed_total_bytes - min_trellis_bytes
    if delta_bytes < 0:
        raise ValueError(
            f"Budget infeasible: target_bytes={req_target_bytes} < minimum required "
            f"{fixed_total_bytes + min_trellis_bytes} bytes"
        )
    global_cap_units = delta_bytes // unit_gcd
    r_max_total = (
        sum(6 * e_by_layer[lk] for lk in common_layers) if (max_k > 1 and include_ragged_u8_overhead) else 0
    ) + (max_rem_sum if exact_rem_mode else 0)
    large_dp = n_layers * global_cap_units * max(1, r_max_total) > 5_000_000

    n_tiers = len(sources)
    pair_to_idx = {(bpw_x2s[ti], cb_ids[ti]): ti for ti in range(n_tiers)}
    if allowed_subsets is not None:
        cand_subsets: list[tuple[int, ...]] = []
        for sub in allowed_subsets:
            idxs = tuple(sorted({pair_to_idx[(int(r), int(c))] for r, c in sub}))
            if 1 <= len(idxs) <= max_k and idxs not in cand_subsets:
                cand_subsets.append(idxs)
        if not cand_subsets:
            raise ValueError("allowed_subsets produced zero valid candidate tier subsets")
    else:
        cand_subsets = [
            sub
            for k_sz in range(1, min(max_k, n_tiers) + 1)
            for sub in itertools.combinations(range(n_tiers), k_sz)
        ]

    layer_unit_mults: list[list[int]] = []
    base_unit_losses: list[list[list[float]]] = []

    for l_idx, lkey in enumerate(common_layers):
        e_dim = e_by_layer[lkey]
        sg, su, sd = step_bytes_lr[lkey]
        prio = _layer_priority(l_idx, n_layers, protect_early_layers) if protect_early_layers > 0 else 1.0
        p_l, h_l = traffic[lkey], h_star[lkey]
        u_mults: list[int] = []
        u_losses: list[list[float]] = []
        if tie_mode == "gud":
            m_gud = (sg + su + sd) // unit_gcd
            for e in range(e_dim):
                u_mults.append(m_gud)
                u_losses.append([
                    prio * p_l[e] * sum(h_l[e][ri][ti] * (rw_norm[ri] / marginals[ri]) for ri in range(3))
                    for ti in range(n_tiers)
                ])
        else:
            m_gu, m_dn = (sg + su) // unit_gcd, sd // unit_gcd
            for e in range(e_dim):
                u_mults.append(m_gu)
                u_losses.append([
                    prio * p_l[e] * (
                        h_l[e][0][ti] * (rw_norm[0] / marginals[0]) + h_l[e][1][ti] * (rw_norm[1] / marginals[1])
                    )
                    for ti in range(n_tiers)
                ])
            for e in range(e_dim):
                u_mults.append(m_dn)
                u_losses.append([prio * p_l[e] * h_l[e][2][ti] * (rw_norm[2] / marginals[2]) for ti in range(n_tiers)])
        layer_unit_mults.append(u_mults)
        base_unit_losses.append(u_losses)

    def _bt_dp(mults: list[int], losses: list[list[float]], sub_t: tuple[int, ...], deltas: list[int], target_j: int) -> list[int]:
        _, bps = solve_layer_subset_dp(mults, losses, deltas, target_j, record_backptr=True)
        assert bps is not None
        out_t = [sub_t[0]] * len(mults)
        rem_j = target_j
        for i in range(len(mults) - 1, -1, -1):
            ti_loc = bps[i][rem_j]
            out_t[i] = sub_t[ti_loc]
            rem_j -= mults[i] * deltas[ti_loc]
        return out_t

    def _solve(losses_by_layer: list[list[list[float]]]) -> tuple[list[list[int]], list[int]]:
        if large_dp:
            return solve_lagrangian(
                losses_by_layer, layer_unit_mults, unit_gcd, bpw_x2s, [ov_extra[k] for k in common_layers],
                cand_subsets, delta_bytes, tie_mode, include_ragged_u8_overhead,
            )
        l_states: list[list[list[tuple[int, float, int, int]]]] = []
        l_meta: list[list[list[tuple[tuple[int, ...], tuple[int, int] | None, int, int, int]]]] = []
        for l_idx, lkey in enumerate(common_layers):
            e_dim = e_by_layer[lkey]
            r_unit_l = (2 * e_dim) if include_ragged_u8_overhead else 0
            u_mults, u_losses = layer_unit_mults[l_idx], losses_by_layer[l_idx]
            tot_mult = sum(u_mults)
            max_ov_j = max((split_extra_ov(v, unit_gcd, exact_rem_mode)[0] for v in ov_extra[lkey]), default=0)
            max_j_l = min(global_cap_units, tot_mult * (bpw_x2s[-1] - base_rx2) + max_ov_j)
            best_at: list[dict[tuple[int, int], tuple[Any, ...]]] = [{} for _ in range(max_j_l + 1)]

            def _offer(
                mk: int, j_tr: int, val: float, k_b: int, sb: tuple[int, ...], uv: tuple[int, int] | None, extra_b: int
            ) -> None:
                q_ov, rem_ov = split_extra_ov(extra_b, unit_gcd, exact_rem_mode)
                j = j_tr + q_ov
                if j > max_j_l:
                    return
                key = (mk, rem_ov)
                prev = best_at[j].get(key)
                if prev is None or val < prev[0] - _TIE_TOL or (abs(val - prev[0]) <= _TIE_TOL and k_b < prev[1]):
                    best_at[j][key] = (val, k_b, sb, uv, extra_b, q_ov)

            for sub in cand_subsets:
                k_sz = len(sub)
                j_off = tot_mult * (bpw_x2s[sub[0]] - base_rx2)
                sub_ov = max(ov_extra[lkey][t] for t in sub)
                q_sub, _ = split_extra_ov(sub_ov, unit_gcd, exact_rem_mode)
                if j_off + q_sub > max_j_l:
                    continue
                rem_j = max_j_l - j_off - q_sub
                if k_sz == 1:
                    _offer(0, j_off, sum(ul[sub[0]] for ul in u_losses), 1, sub, None, ov_extra[lkey][sub[0]])
                elif k_sz == 2:
                    d_step = bpw_x2s[sub[1]] - bpw_x2s[sub[0]]
                    sub_l = [[ul[sub[0]], ul[sub[1]]] for ul in u_losses]
                    if d_step == 0:
                        if tie_mode == "gud":
                            _offer(3, j_off, sum(min(x[0], x[1]) for x in sub_l), 2, sub, (-2, -2), sub_ov)
                        else:
                            sg_l, sd_l = sub_l[:e_dim], sub_l[e_dim:]
                            g0, g1, gm = sum(x[0] for x in sg_l), sum(x[1] for x in sg_l), sum(min(x) for x in sg_l)
                            d0, d1, dm = sum(x[0] for x in sd_l), sum(x[1] for x in sd_l), sum(min(x) for x in sd_l)
                            for gi, gv, mg in ((0, g0, 0), (1, g1, 0), (-2, gm, 2)):
                                for di, dv, md in ((0, d0, 0), (1, d1, 0), (-2, dm, 1)):
                                    if (gi, di) in ((0, 0), (1, 1)):
                                        continue
                                    _offer(mg | md, j_off, gv + dv, 2, sub, (gi, di), sub_ov)
                    else:
                        sub_dp, sub_uv = solve_layer_subset_k2_masked(u_mults, sub_l, d_step, rem_j, tie_mode=tie_mode)
                        for mk in range(4):
                            for dj, v in enumerate(sub_dp[mk]):
                                if v >= 1e200:
                                    continue
                                uv_c = sub_uv[mk][dj]
                                if mk == 0 and (tie_mode == "gud" or uv_c in ((0, 0), (e_dim, e_dim))):
                                    continue
                                _offer(mk, j_off + dj, v, 2, sub, uv_c, sub_ov)
                else:
                    deltas = [bpw_x2s[t] - bpw_x2s[sub[0]] for t in sub]
                    sub_l = [[ul[t] for t in sub] for ul in u_losses]
                    if tie_mode == "gud":
                        sub_dp, _ = solve_layer_subset_dp(u_mults, sub_l, deltas, rem_j, record_backptr=False)
                        for dj, v in enumerate(sub_dp):
                            if v < 1e200:
                                _offer(3, j_off + dj, v, k_sz, sub, None, sub_ov)
                    else:
                        um_g, um_d, sl_g, sl_d = u_mults[:e_dim], u_mults[e_dim:], sub_l[:e_dim], sub_l[e_dim:]
                        gu_dp, _ = solve_layer_subset_dp(um_g, sl_g, deltas, rem_j, record_backptr=False)
                        dn_dp, _ = solve_layer_subset_dp(um_d, sl_d, deltas, rem_j, record_backptr=False)
                        m_gt, m_dt = sum(um_g), sum(um_d)
                        g_unif = [(m_gt * deltas[ti], sum(x[ti] for x in sl_g), -1 - ti) for ti in range(k_sz)]
                        d_unif = [(m_dt * deltas[ti], sum(x[ti] for x in sl_d), -1 - ti) for ti in range(k_sz)]
                        g_rag = [(jg, v, jg) for jg, v in enumerate(gu_dp) if v < 1e200]
                        d_rag = [(jd, v, jd) for jd, v in enumerate(dn_dp) if v < 1e200]
                        for g_opts, mg in ((g_unif, 0), (g_rag, 2)):
                            for d_opts, md in ((d_unif, 0), (d_rag, 1)):
                                mk = mg | md
                                for jg, gv, gsel in g_opts:
                                    if jg > rem_j:
                                        continue
                                    for jd, dv, dsel in d_opts:
                                        if mk == 0 and gsel < 0 and gsel == dsel:
                                            continue
                                        if (dj := jg + jd) <= rem_j:
                                            _offer(mk, j_off + dj, gv + dv, k_sz, sub, (gsel, dsel), sub_ov)

            st_l: list[list[tuple[int, float, int, int]]] = []
            meta_l: list[list[tuple[tuple[int, ...], tuple[int, int] | None, int, int, int]]] = []
            for j in range(max_j_l + 1):
                opts_j: list[tuple[int, float, int, int]] = []
                meta_j: list[tuple[tuple[int, ...], tuple[int, int] | None, int, int, int]] = []
                min_v, min_b = _INF, 10**9
                for (mk, rem_ov), (v, bk, sb, uv_c, extra_b, q_ov) in sorted(
                    best_at[j].items(), key=lambda kv: (kv[0][0] * r_unit_l + kv[0][1], kv[0][0], kv[0][1])
                ):
                    if v < min_v - _TIE_TOL or (abs(v - min_v) <= _TIE_TOL and bk < min_b):
                        sid = len(meta_j)
                        opts_j.append((mk * r_unit_l + rem_ov, v, bk, sid))
                        meta_j.append((sb, uv_c, mk, extra_b, q_ov))
                        min_v, min_b = v, bk
                st_l.append(opts_j)
                meta_l.append(meta_j)
            l_states.append(st_l)
            l_meta.append(meta_l)

        chosen_jm, _, _ = combine_layers_exact_bytes(l_states, delta_bytes, unit_gcd, r_max_total)
        unit_tiers: list[list[int]] = []
        extra_bs: list[int] = []
        for l_idx, lkey in enumerate(common_layers):
            jl, sid = chosen_jm[l_idx]
            sub, uv, _, extra_b, q_ov = l_meta[l_idx][jl][sid]
            u_mults, u_losses = layer_unit_mults[l_idx], losses_by_layer[l_idx]
            e_dim = e_by_layer[lkey]
            j_off = sum(u_mults) * (bpw_x2s[sub[0]] - base_rx2)
            if len(sub) == 1:
                unit_t = [sub[0]] * len(u_mults)
            elif len(sub) == 2:
                assert uv is not None
                s0, s1 = sub[0], sub[1]
                if bpw_x2s[s1] == bpw_x2s[s0]:
                    if tie_mode == "gud":
                        unit_t = [s0 if ul[s0] <= ul[s1] else s1 for ul in u_losses]
                    else:
                        gm, dm = uv
                        ug, ud = u_losses[:e_dim], u_losses[e_dim:]
                        g_part = [sub[gm]] * e_dim if gm >= 0 else [s0 if ul[s0] <= ul[s1] else s1 for ul in ug]
                        d_part = [sub[dm]] * e_dim if dm >= 0 else [s0 if ul[s0] <= ul[s1] else s1 for ul in ud]
                        unit_t = g_part + d_part
                else:
                    sub2 = [[ul[s0], ul[s1]] for ul in u_losses]
                    unit_t = reconstruct_k2(sub2, (s0, s1), uv, tie_mode=tie_mode)
            else:
                deltas = [bpw_x2s[t] - bpw_x2s[sub[0]] for t in sub]
                sub_l = [[ul[t] for t in sub] for ul in u_losses]
                if tie_mode == "gud" or uv is None:
                    unit_t = _bt_dp(u_mults, sub_l, sub, deltas, jl - q_ov - j_off)
                else:
                    gs, ds = uv
                    um_g, um_d, sl_g, sl_d = u_mults[:e_dim], u_mults[e_dim:], sub_l[:e_dim], sub_l[e_dim:]
                    g_part = [sub[-1 - gs]] * e_dim if gs < 0 else _bt_dp(um_g, sl_g, sub, deltas, gs)
                    d_part = [sub[-1 - ds]] * e_dim if ds < 0 else _bt_dp(um_d, sl_d, sub, deltas, ds)
                    unit_t = g_part + d_part
            unit_tiers.append(unit_t)
            extra_bs.append(extra_b)
        return unit_tiers, extra_bs

    chosen_unit_tiers, chosen_extra_bs = _solve(base_unit_losses)
    minimize_diff_meta: dict[str, Any] | None = None
    if minimize_diff and local_info is not None:
        chosen_unit_tiers, chosen_extra_bs, minimize_diff_meta = run_minimize_diff_pass(
            local_info=local_info, common_layers=common_layers, roles_by_layer=roles_by_layer,
            e_by_layer=e_by_layer, step_bytes_lr=step_bytes_lr, scale_bytes_lr=scale_bytes_lr,
            bpw_x2s=bpw_x2s, codebook_ids=cb_ids, sources_map={sk: d for sk, d in zip(source_keys, sources)},
            tie_mode=tie_mode, base_unit_losses=base_unit_losses,
            base_unit_tiers=chosen_unit_tiers, base_extra_bs=chosen_extra_bs,
            solve_fn=_solve, expert_hashes=expert_hashes,
        )

    layers_recipe: dict[str, Any] = {}
    used_trellis_bytes = used_ragged_bytes = used_shard_ov_bytes = 0
    total_weighted_rx2 = total_param_weight = 0.0
    max_layer_buckets = 1

    for l_idx, lkey in enumerate(common_layers):
        unit_t = chosen_unit_tiers[l_idx]
        extra_b = chosen_extra_bs[l_idx]
        e_dim = e_by_layer[lkey]
        g_role, u_role, d_role = roles_by_layer[lkey]
        sg, su, sd = step_bytes_lr[lkey]
        pg, pu, pd = param_per_er[lkey]

        g_ts = u_ts = unit_t if tie_mode == "gud" else unit_t[:e_dim]
        d_ts = unit_t if tie_mode == "gud" else unit_t[e_dim:]
        role_ts = {g_role: g_ts, u_role: u_ts, d_role: d_ts}
        role_steps = {g_role: sg, u_role: su, d_role: sd}
        role_params = {g_role: pg, u_role: pu, d_role: pd}
        distinct_triplets = {
            ((bpw_x2s[g_ts[e]], cb_ids[g_ts[e]]), (bpw_x2s[u_ts[e]], cb_ids[u_ts[e]]), (bpw_x2s[d_ts[e]], cb_ids[d_ts[e]]))
            for e in range(e_dim)
        }
        max_layer_buckets = max(max_layer_buckets, len(distinct_triplets))

        proj_out: dict[str, Any] = {}
        all_same_src: set[str] = set()
        has_ragged = False
        for role in (g_role, u_role, d_role):
            ts = role_ts[role]
            used_trellis_bytes += sum(role_steps[role] * bpw_x2s[t] for t in ts)
            total_weighted_rx2 += sum(float(bpw_x2s[t]) * role_params[role] for t in ts)
            total_param_weight += float(e_dim) * role_params[role]
            if len(set(ts)) == 1:
                sk = source_keys[ts[0]]
                proj_out[role] = sk
                all_same_src.add(sk)
            else:
                has_ragged = True
                used_ragged_bytes += 2 * e_dim
                proj_out[role] = {
                    "expert_bpw_x2_b64": encode_u8_b64([bpw_x2s[t] for t in ts]),
                    "expert_codebook_id_b64": encode_u8_b64([cb_ids[t] for t in ts]),
                }
        if not has_ragged and len(all_same_src) == 1:
            sk_wl = next(iter(all_same_src))
            layers_recipe[lkey] = {"mode": "whole_layer", "source": sk_wl}
            used_shard_ov_bytes += shard_ov_by_tier[lkey][source_keys.index(sk_wl)]
        elif not has_ragged:
            layers_recipe[lkey] = {"mode": "per_projection", "projections": proj_out}
            used_shard_ov_bytes += base_ov[lkey] + extra_b
        else:
            layers_recipe[lkey] = {"mode": "per_expert", "num_experts": e_dim, "projections": proj_out}
            used_shard_ov_bytes += base_ov[lkey] + extra_b

    recipe_sources = {
        sk: {
            ("repo_id" if k == "repo" else k): v for k, v in d.items()
            if k in ("source_kind", "repo_id", "repo", "author", "revision", "local_dir", "bpw_x2", "codebook_id", "shards")
        }
        for sk, d in zip(source_keys, sources)
    }
    used_moe_bytes = used_trellis_bytes + used_shard_ov_bytes + (used_ragged_bytes if include_ragged_u8_overhead else 0)
    used_total_bytes = fixed_non_routed_bytes + comp_bytes + kv_bytes + fixed_ov_bytes + used_moe_bytes
    if used_total_bytes > req_target_bytes:
        raise RuntimeError(f"Exact byte cap violated: used={used_total_bytes} > target={req_target_bytes}")

    avg_quant_bpw = 0.5 * (total_weighted_rx2 / max(1.0, total_param_weight))
    moe_gib = used_moe_bytes / _GIB
    weights_gib = moe_gib + comp_gib + (fixed_non_routed_bytes / _GIB)
    est_resident_gib = weights_gib + float(kv_gib) + float(fixed_overhead_gib)
    recipe: dict[str, Any] = {
        "schema_version": UTQ_RECIPE_SCHEMA, "base_model": str(index_doc["base_model"]),
        "compat_fingerprint": str(index_doc["compat_fingerprint"]),
        "author": next(iter(authors)) if len(authors) == 1 else "multi-author",
        "granularity": "expert", "planner": "lagrangian" if large_dp else "exact_dp", "budget_scope": budget_scope,
        "tie_mode": tie_mode, "max_k": max_k,
        "rare_prior": round(float(rare_prior), 6), "can_fuse_gu": False, "max_layer_buckets": max_layer_buckets,
        "imputed_curves": imputed_curves, "role_marginals": [round(m, 8) for m in marginals],
        "metric_source": metric_source, "domain_blend": domain_blend,
        "target_bytes": req_target_bytes, "fixed_non_routed_bytes": int(fixed_non_routed_bytes),
        "estimated_moe_bytes": int(used_moe_bytes), "estimated_total_bytes": int(used_total_bytes),
        "target_gib": round(req_target_gib, 4),
        "weights_budget_gib": round(max(0.0, req_target_gib - float(kv_gib) - float(fixed_overhead_gib)), 4),
        "kv_reserve_gib": round(float(kv_gib), 4), "fixed_overhead_gib": round(float(fixed_overhead_gib), 4),
        "estimated_moe_gib": round(moe_gib, 4), "estimated_components_gib": round(comp_gib, 4),
        "weights_gib": round(weights_gib, 4), "estimated_resident_gib": round(est_resident_gib, 4),
        "headroom_gib": round(req_target_gib - est_resident_gib, 4), "avg_quant_bpw": round(avg_quant_bpw, 4),
        "selected_components": selected_components, "sources": recipe_sources, "layers": layers_recipe,
    }
    for k in ("base_manifest_sha256", "base_revision", "expert_hashes_sha256"):
        if index_doc.get(k):
            recipe[k] = str(index_doc[k])
    if minimize_diff_meta is not None:
        recipe["minimize_diff"] = minimize_diff_meta
    warnings_out = [] if local_checkpoint_dir is not None else list(budget_component_warnings(recipe))
    if budget_scope == "routed_shards_only":
        warnings_out.append(
            "Index declares no base_components and fixed_non_routed_bytes=0; "
            "budget caps layer shard bytes only (excludes lm_head, passthrough, vision, MTP, and PLE)."
        )
    if warnings_out:
        recipe["warnings"] = warnings_out
    can_fuse_ok, _ = _recipe_can_fuse_gu_status(recipe)
    recipe["can_fuse_gu"] = bool(can_fuse_ok)
    validate_recipe_doc(recipe, allow_local=allow_local)
    recipe["recipe_sha256"] = canonical_json_sha256(recipe)
    return recipe


__all__ = [
    "isotonic_nonincreasing",
    "isotonic_nonincreasing_by_rate",
    "plan_exact_per_expert_mix",
    "verify_recipe_can_fuse_gu",
]
