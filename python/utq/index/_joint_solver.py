# SPDX-License-Identifier: Apache-2.0
"""Joint byte-exact knapsack across dense layers, `embed_tokens`, `lm_head`, and per-expert MoE rates."""
from __future__ import annotations

import itertools
import pathlib
from typing import Any, Callable, Sequence

from ..allocate.mix_planner import (
    _derived_source_author,
    _layer_priority,
    _proj_param_count,
    _resolve_base_components,
    _resolve_index_metric_source,
    parse_domain_blend,
)
from ..pack import validate_router_profile_doc
from ..pack.index_schemas import check_source_stats_coverage
from ._exact_budget import (
    classify_roles,
    compute_effective_gcd,
    resolve_component_bytes,
    split_extra_ov,
    validate_exact_budget,
    validate_requested_domains,
)
from . import _defaults
from ._exact_dp import (
    _INF,
    _TIE_TOL,
    combine_layers_dp,
    combine_layers_exact_bytes,
    compute_role_marginals,
    load_imputed_isotonic_h_err,
    solve_layer_subset_dp,
    solve_layer_subset_k2_masked,
)
from ._exact_lagrangian import solve_lagrangian_joint_aux
from ._joint_donors import (
    AuxDonorSpec,
    DenseDonorSpec,
    assemble_joint_recipe,
    calibrate_herr_scale,
    discover_aux_donors,
    discover_dense_donors,
    pareto_aux_pairs,
    resolve_joint_donor_pool,
)
from ._rate_compat import validate_index_doc_compat

_GIB = float(1 << 30)


def _solve_layer_moe_by_j(
    u_mults: list[int],
    u_losses: list[list[float]],
    bpw_x2s: Sequence[int],
    base_rx2: int,
    cand_subsets: Sequence[tuple[int, ...]],
    max_j_l: int,
    e_dim: int,
    tie_mode: str,
) -> list[dict[int, tuple[float, int, tuple[int, ...], tuple[int, int] | None]]]:
    """Compute optimal per-layer MoE `(val, k_sz, sub, uv)` keyed by `(j_moe, mask)`."""
    tot_mult = sum(u_mults)
    by_j: list[dict[int, tuple[float, int, tuple[int, ...], tuple[int, int] | None]]] = [{} for _ in range(max_j_l + 1)]

    def _put(mk: int, j_tr: int, val: float, k_b: int, sb: tuple[int, ...], uv: tuple[int, int] | None) -> None:
        if j_tr > max_j_l:
            return
        prev = by_j[j_tr].get(mk)
        if prev is None or val < prev[0] - _TIE_TOL or (abs(val - prev[0]) <= _TIE_TOL and k_b < prev[1]):
            by_j[j_tr][mk] = (val, k_b, sb, uv)

    for sub in cand_subsets:
        k_sz = len(sub)
        j_off = tot_mult * (bpw_x2s[sub[0]] - base_rx2)
        if j_off > max_j_l:
            continue
        rem_j = max_j_l - j_off
        if k_sz == 1:
            _put(0, j_off, sum(ul[sub[0]] for ul in u_losses), 1, sub, None)
        elif k_sz == 2:
            d_step = bpw_x2s[sub[1]] - bpw_x2s[sub[0]]
            sub_l = [[ul[sub[0]], ul[sub[1]]] for ul in u_losses]
            if d_step == 0:
                if tie_mode == "gud":
                    _put(3, j_off, sum(min(x[0], x[1]) for x in sub_l), 2, sub, (-2, -2))
                else:
                    sg_l, sd_l = sub_l[:e_dim], sub_l[e_dim:]
                    og = ((0, sum(x[0] for x in sg_l), 0), (1, sum(x[1] for x in sg_l), 0), (-2, sum(min(x) for x in sg_l), 2))
                    od = ((0, sum(x[0] for x in sd_l), 0), (1, sum(x[1] for x in sd_l), 0), (-2, sum(min(x) for x in sd_l), 1))
                    for gi, gv, mg in og:
                        for di, dv, md in od:
                            if (gi, di) not in ((0, 0), (1, 1)):
                                _put(mg | md, j_off, gv + dv, 2, sub, (gi, di))
            else:
                sub_dp, sub_uv = solve_layer_subset_k2_masked(u_mults, sub_l, d_step, rem_j, tie_mode=tie_mode)
                for mk in range(4):
                    for dj, v in enumerate(sub_dp[mk]):
                        if v < 1e200 and not (mk == 0 and (tie_mode == "gud" or sub_uv[mk][dj] in ((0, 0), (e_dim, e_dim)))):
                            _put(mk, j_off + dj, v, 2, sub, sub_uv[mk][dj])
        else:
            deltas = [bpw_x2s[t] - bpw_x2s[sub[0]] for t in sub]
            sub_l = [[ul[t] for t in sub] for ul in u_losses]
            if tie_mode == "gud":
                sub_dp, _ = solve_layer_subset_dp(u_mults, sub_l, deltas, rem_j, record_backptr=False)
                for dj, v in enumerate(sub_dp):
                    if v < 1e200:
                        _put(3, j_off + dj, v, k_sz, sub, None)
            else:
                um_g, um_d, sl_g, sl_d = u_mults[:e_dim], u_mults[e_dim:], sub_l[:e_dim], sub_l[e_dim:]
                gu_dp, _ = solve_layer_subset_dp(um_g, sl_g, deltas, rem_j, record_backptr=False)
                dn_dp, _ = solve_layer_subset_dp(um_d, sl_d, deltas, rem_j, record_backptr=False)
                g_u = [(sum(um_g) * deltas[ti], sum(x[ti] for x in sl_g), -1 - ti) for ti in range(k_sz)]
                d_u = [(sum(um_d) * deltas[ti], sum(x[ti] for x in sl_d), -1 - ti) for ti in range(k_sz)]
                # Use the vectorized min-plus kernel for the two ragged groups.
                # Only the three uniform choices need separate metadata masks.
                both, _, back = combine_layers_dp([gu_dp, dn_dp], [[0] * (rem_j + 1)] * 2, rem_j)
                for j, loss in enumerate(both):
                    if loss < 1e200:
                        jd = back[1][j]
                        _put(3, j_off + j, loss, k_sz, sub, (j - jd, jd))
                for jg, gv, gs in g_u:
                    for jd, dv, ds in d_u:
                        if gs != ds:
                            _put(0, j_off + jg + jd, gv + dv, k_sz, sub, (gs, ds))
                    for jd, dv in enumerate(dn_dp[:max(0, rem_j - jg + 1)]):
                        if dv < 1e200:
                            _put(1, j_off + jg + jd, gv + dv, k_sz, sub, (gs, jd))
                for jd, dv, ds in d_u:
                    for jg, gv in enumerate(gu_dp[:max(0, rem_j - jd + 1)]):
                        if gv < 1e200:
                            _put(2, j_off + jg + jd, gv + dv, k_sz, sub, (jg, ds))
    return by_j


def _build_joint_layer_tables(
    common_layers: Sequence[str],
    e_by_layer: dict[str, int],
    layer_unit_mults: list[list[int]],
    layer_unit_losses: list[list[list[float]]],
    bpw_x2s: Sequence[int],
    tset: tuple[int, ...],
    csubs: Sequence[tuple[int, ...]],
    dense_extra: dict[str, list[int]],
    dense_losses: dict[str, list[float]],
    max_cap_u: int,
    unit_gcd: int,
    exact_rem_mode: bool,
    include_ragged_u8_overhead: bool,
    tie_mode: str,
) -> tuple[list[list[list[tuple[int, float, int, int]]]], list[list[list[tuple[int, tuple[int, ...], tuple[int, int] | None, int]]]], int]:
    base_rx2 = bpw_x2s[tset[0]]
    l_states: list[list[list[tuple[int, float, int, int]]]] = []
    l_meta: list[list[list[tuple[int, tuple[int, ...], tuple[int, int] | None, int]]]] = []
    for l_idx, lk in enumerate(common_layers):
        e_dim = e_by_layer[lk]
        r_unit_l = (2 * e_dim) if include_ragged_u8_overhead else 0
        u_m, u_l = layer_unit_mults[l_idx], layer_unit_losses[l_idx]
        max_ov_j = max((split_extra_ov(v, unit_gcd, exact_rem_mode)[0] for v in dense_extra[lk]), default=0)
        max_j_l = min(max_cap_u, sum(u_m) * (bpw_x2s[tset[-1]] - base_rx2) + max_ov_j)
        moe_by_j = _solve_layer_moe_by_j(u_m, u_l, bpw_x2s, base_rx2, csubs, max_j_l, e_dim, tie_mode)
        best_at: list[dict[int, tuple[Any, ...]]] = [{} for _ in range(max_j_l + 1)]
        for di, d_ex in enumerate(dense_extra[lk]):
            q_d, rem_d = split_extra_ov(d_ex, unit_gcd, exact_rem_mode)
            d_loss = dense_losses[lk][di]
            for jm, mk_map in enumerate(moe_by_j):
                jt = jm + q_d
                if jt > max_j_l:
                    break
                for mk, (vm, kb, sub, uv) in mk_map.items():
                    rem_t = mk * r_unit_l + rem_d
                    vt = vm + d_loss
                    prev = best_at[jt].get(rem_t)
                    if prev is None or vt < prev[0] - _TIE_TOL or (abs(vt - prev[0]) <= _TIE_TOL and kb < prev[1]):
                        best_at[jt][rem_t] = (vt, kb, di, sub, uv, jm)
        st_l, mt_l = [], []
        for j in range(max_j_l + 1):
            oj, mj, min_v, min_b = [], [], _INF, 10**9
            for rem_t in sorted(best_at[j]):
                vt, kb, di, sub, uv, jm = best_at[j][rem_t]
                if vt < min_v - _TIE_TOL or (abs(vt - min_v) <= _TIE_TOL and kb < min_b):
                    oj.append((rem_t, vt, kb, len(mj)))
                    mj.append((di, sub, uv, jm))
                    min_v, min_b = vt, kb
            st_l.append(oj)
            mt_l.append(mj)
        l_states.append(st_l)
        l_meta.append(mt_l)
    r_max_tot = sum(max((opt[0] for opts in st_l for opt in opts), default=0) for st_l in l_states)
    return l_states, l_meta, r_max_tot


def plan_joint_mix(
    index_doc: dict[str, Any],
    *,
    target_bytes: int | None = None,
    target_gib: float | None = None,
    dense_donors: Sequence[DenseDonorSpec | str | pathlib.Path] | None = None,
    embed_donors: Sequence[AuxDonorSpec | str | pathlib.Path] | None = None,
    lm_head_donors: Sequence[AuxDonorSpec | str | pathlib.Path] | None = None,
    auto_discover_donors: bool = False,
    fixed_non_routed_bytes: int = 0,
    tie_mode: str = "gu",
    max_k: int = _defaults.MAX_K,
    max_rates: int | None = None,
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
    dense_weight: float = 1.0,
    embed_weight: float | None = None,
    lm_head_weight: float | None = None,
    allow_cross_author: bool = False,
    allow_local: bool = True,
    include_ragged_u8_overhead: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Jointly solve per-layer dense + `embed_tokens` + `lm_head` + per-expert MoE under exact byte cap."""
    validate_index_doc_compat(index_doc, allow_local=allow_local)
    if router_profile is not None:
        validate_router_profile_doc(router_profile)
    if tie_mode not in ("gu", "gud"):
        raise ValueError(f"tie_mode must be 'gu' or 'gud', got {tie_mode!r}")
    if max_k not in (1, 2, 3):
        raise ValueError(f"max_k must be 1, 2, or 3, got {max_k!r}")
    if max_rates is not None and (isinstance(max_rates, bool) or int(max_rates) < 1):
        raise ValueError(f"max_rates must be a positive integer, got {max_rates!r}")
    req_target_bytes, req_target_gib = validate_exact_budget(
        target_bytes, target_gib, fixed_non_routed_bytes, kv_gib, fixed_overhead_gib
    )
    sources_all = list(index_doc["sources"])
    authors = {_derived_source_author(d) for d in sources_all}
    if len(authors) > 1 and not allow_cross_author:
        raise ValueError(f"Refusing cross-author planning ({sorted(authors)}) without allow_cross_author=True")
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
    n_layers = len(common_layers)
    source_keys = [str(d.get("key") or f"r{d['bpw_x2']}_cb{d['codebook_id']}") for d in sources]
    bpw_x2s = [int(d["bpw_x2"]) for d in sources]
    cb_ids = [int(d["codebook_id"]) for d in sources]
    source_stats = index_doc.get("source_stats") or {}
    has_stats, gap = check_source_stats_coverage(source_stats, source_keys, common_layers, sources=sources)
    if not has_stats:
        raise ValueError(f"Joint exact planning requires complete source_stats coverage ({gap})")
    metric_source = _resolve_index_metric_source(index_doc, sources, has_full_stats=True)

    selected_components, _ = _resolve_base_components(index_doc, components)
    domain_blend = parse_domain_blend(domain)
    validate_requested_domains(index_doc, domain_blend, common_layers, router_profile)
    comp_bytes = resolve_component_bytes(selected_components)
    kv_bytes, fixed_ov_bytes = int(round(float(kv_gib) * _GIB)), int(round(float(fixed_overhead_gib) * _GIB))

    def _lprojs(sk: str, lk: str) -> dict[str, Any]:
        ent = source_stats[sk]
        lm = ent["layers"] if ("layers" in ent and lk not in ent) else ent
        return lm[lk]["projections"]

    roles_by_layer, e_by_layer, step_bytes_lr, param_per_er = {}, {}, {}, {}
    for lk in common_layers:
        p0 = _lprojs(source_keys[0], lk)
        roles = classify_roles(list(p0.keys()))
        roles_by_layer[lk], e_by_layer[lk] = roles, int(p0[roles[0]]["num_experts"])
        s_steps, p_cnts = [], []
        for r in roles:
            tbe0 = int(p0[r]["trellis_bytes_per_expert"])
            if tbe0 <= 0 or tbe0 % bpw_x2s[0] != 0:
                raise ValueError(f"Layer {lk} {r}: invalid trellis_bytes_per_expert={tbe0} for bpw_x2={bpw_x2s[0]}")
            ub = tbe0 // bpw_x2s[0]
            for ti, sk in enumerate(source_keys):
                if int(_lprojs(sk, lk)[r]["trellis_bytes_per_expert"]) != ub * bpw_x2s[ti]:
                    raise ValueError(f"Layer {lk} {r}: source {sk!r} trellis_bytes_per_expert mismatch")
            s_steps.append(ub)
            p_cnts.append(_proj_param_count(p0[r], per_expert=True))
        step_bytes_lr[lk] = (s_steps[0], s_steps[1], s_steps[2])
        param_per_er[lk] = (p_cnts[0], p_cnts[1], p_cnts[2])

    protect_early_layers = _defaults.protected_count(protect_early_layers, n_layers)
    traffic = _defaults.layer_traffic(
        index_doc, e_by_layer, source_keys, domain_blend, router_profile, rare_prior, traffic_power,
        sensitivity_file=sensitivity_file, sensitivity_blend=sensitivity_blend,
    )
    h_star, imputed_curves = load_imputed_isotonic_h_err(source_stats, source_keys, common_layers, roles_by_layer, e_by_layer, bpw_x2s=bpw_x2s, min_hits=min_hits)
    marginals = compute_role_marginals(h_star, traffic, common_layers, bpw_x2s)
    geo_m = (marginals[0] * marginals[1] * marginals[2]) ** (1.0 / 3.0)
    weights = _defaults.normalized_weights(role_weights)
    role_scale = [w * (geo_m / marginals[i]) for i, w in enumerate(weights)]
    scale_h = calibrate_herr_scale(h_star, bpw_x2s)

    resolved_dense, has_explicit_dense, dense_losses, embed_opts, lm_opts = resolve_joint_donor_pool(
        dense_donors=dense_donors, embed_donors=embed_donors, lm_head_donors=lm_head_donors,
        auto_discover_donors=auto_discover_donors, common_layers=common_layers, sources=sources,
        source_stats=source_stats, source_keys=source_keys, bpw_x2s=bpw_x2s, cb_ids=cb_ids,
        roles_by_layer=roles_by_layer, e_by_layer=e_by_layer, step_bytes_lr=step_bytes_lr,
        lprojs_fn=_lprojs, scale_h=scale_h, dense_weight=dense_weight,
        embed_weight=embed_weight, lm_head_weight=lm_head_weight,
    )

    min_dense = {lk: min(d.layer_bytes[lk] for d in resolved_dense) for lk in common_layers}
    dense_extra = {lk: [d.layer_bytes[lk] - min_dense[lk] for d in resolved_dense] for lk in common_layers}
    all_steps = [
        (sg + su + sd) if tie_mode == "gud" else st
        for sg, su, sd in step_bytes_lr.values()
        for st in ((sg + su + sd,) if tie_mode == "gud" else (sg + su, sd))
    ]
    unit_gcd, max_rem_sum, exact_rem_mode = compute_effective_gcd(all_steps, dense_extra, common_layers)
    fixed_base = fixed_non_routed_bytes + comp_bytes + kv_bytes + fixed_ov_bytes + sum(min_dense.values())
    min_tr_global = sum(e_by_layer[lk] * sum(step_bytes_lr[lk]) * bpw_x2s[0] for lk in common_layers)
    aux_pairs = pareto_aux_pairs(embed_opts, lm_opts, req_target_bytes - fixed_base - min_tr_global)
    if not aux_pairs:
        raise ValueError(
            f"Joint budget infeasible: target_bytes={req_target_bytes} < minimum required "
            f"{fixed_base + min_tr_global + min(x[1] for x in embed_opts) + min(x[1] for x in lm_opts)} bytes"
        )

    layer_unit_mults, layer_unit_losses = [], []
    for l_idx, lk in enumerate(common_layers):
        e_dim = e_by_layer[lk]
        sg, su, sd = step_bytes_lr[lk]
        prio = _layer_priority(l_idx, n_layers, protect_early_layers) if protect_early_layers > 0 else 1.0
        p_l, h_l = traffic[lk], h_star[lk]
        if tie_mode == "gud":
            layer_unit_mults.append([(sg + su + sd) // unit_gcd] * e_dim)
            layer_unit_losses.append([[prio * p_l[e] * sum(h_l[e][ri][ti] * role_scale[ri] for ri in range(3)) for ti in range(len(sources))] for e in range(e_dim)])
        else:
            layer_unit_mults.append([(sg + su) // unit_gcd] * e_dim + [sd // unit_gcd] * e_dim)
            gu_l = [[prio * p_l[e] * (h_l[e][0][ti] * role_scale[0] + h_l[e][1][ti] * role_scale[1]) for ti in range(len(sources))] for e in range(e_dim)]
            dn_l = [[prio * p_l[e] * h_l[e][2][ti] * role_scale[2] for ti in range(len(sources))] for e in range(e_dim)]
            layer_unit_losses.append(gu_l + dn_l)

    n_tiers = len(sources)
    tier_sets = (
        [tuple(range(n_tiers))] if (max_rates is None or int(max_rates) >= n_tiers)
        else list(itertools.combinations(range(n_tiers), int(max_rates)))
    )
    cand_total, cand_done, best_sol, min_aux_b = len(tier_sets) * len(aux_pairs), 0, None, aux_pairs[0][2]

    r_max = max_rem_sum if exact_rem_mode else 0
    if max_k > 1 and include_ragged_u8_overhead:
        r_max += 6 * sum(e_by_layer.values())
    dense_items = [list(zip(dense_extra[lk], dense_losses[lk])) for lk in common_layers]
    aux_item = [(cost - min_aux_b, loss) for _, _, cost, loss in aux_pairs]
    for tset in tier_sets:
        base_rx2 = bpw_x2s[tset[0]]
        min_tr_t = sum(e_by_layer[lk] * sum(step_bytes_lr[lk]) * base_rx2 for lk in common_layers)
        max_delta = req_target_bytes - fixed_base - min_aux_b - min_tr_t
        if max_delta < 0:
            cand_done += len(aux_pairs)
            continue
        csubs = [s for k_sz in range(1, min(max_k, len(tset)) + 1) for s in itertools.combinations(tset, k_sz)]
        cap_units = max_delta // unit_gcd
        if n_layers * cap_units * max(1, r_max) > 5_000_000:
            assignments, picks, aux_idx = solve_lagrangian_joint_aux(
                layer_unit_losses, layer_unit_mults, unit_gcd, bpw_x2s, csubs, max_delta,
                tie_mode, include_ragged_u8_overhead, dense_items, aux_item,
            )
            tot_loss = aux_item[aux_idx][1] + sum(item[t][1] for item, t in zip(dense_items, picks))
            tot_loss += sum(row[t] for rows, ts in zip(layer_unit_losses, assignments) for row, t in zip(rows, ts))
            lay_bk = sum(len(set(ts)) for ts in assignments)
            chosen_jm, l_meta = [], []
            direct = list(zip(picks, assignments))
        else:
            l_states, l_meta, r_max_tot = _build_joint_layer_tables(
                common_layers, e_by_layer, layer_unit_mults, layer_unit_losses, bpw_x2s, tset, csubs,
                dense_extra, dense_losses, cap_units, unit_gcd, exact_rem_mode,
                include_ragged_u8_overhead, tie_mode,
            )
            # Treat the auxiliary pair as one last layer. Its exact remainder
            # participates in the same byte cap as ragged metadata and donors.
            aux_states = []
            max_aux_rem = 0
            for i, (cost, loss) in enumerate(aux_item):
                if cost > max_delta:
                    break
                j, rem = divmod(cost, unit_gcd)
                while len(aux_states) <= j:
                    aux_states.append([])
                aux_states[j].append((rem, loss, 0, i))
                max_aux_rem = max(max_aux_rem, rem)
            l_states.append(aux_states)
            chosen_jm, tot_loss, lay_bk = combine_layers_exact_bytes(
                l_states, max_delta, unit_gcd, r_max_tot + max_aux_rem,
            )
            _, aux_idx = chosen_jm.pop()
            direct = None
        if (best_sol is None or tot_loss < best_sol[0] - _TIE_TOL
                or (abs(tot_loss - best_sol[0]) <= _TIE_TOL and lay_bk < best_sol[1])):
            best_sol = (tot_loss, lay_bk, (base_rx2, chosen_jm, l_meta, *aux_pairs[aux_idx][:2], direct))
        for e_d, h_d, _, _ in aux_pairs:
            cand_done += 1
            if on_progress is not None:
                elbl = f"{0.5 * e_d.bpw_x2:.1f}" if e_d else "-"
                hlbl = f"{0.5 * h_d.bpw_x2:.1f}" if h_d else "-"
                on_progress(cand_done, cand_total, f"emb={elbl} lm={hlbl}")

    if best_sol is None:
        raise ValueError(f"Joint exact DP found no feasible assignment under target_bytes={req_target_bytes}")
    _, _, (best_base_rx2, chosen_jm, best_meta, chosen_e, chosen_h, direct) = best_sol
    return assemble_joint_recipe(
        index_doc=index_doc, authors=authors, common_layers=common_layers, sources=sources, source_keys=source_keys,
        bpw_x2s=bpw_x2s, cb_ids=cb_ids, roles_by_layer=roles_by_layer, e_by_layer=e_by_layer,
        step_bytes_lr=step_bytes_lr, param_per_er=param_per_er, layer_unit_mults=layer_unit_mults,
        layer_unit_losses=layer_unit_losses, resolved_dense=resolved_dense, has_explicit_dense=has_explicit_dense,
        best_base_rx2=best_base_rx2, chosen_jm=chosen_jm, best_meta=best_meta, direct=direct,
        chosen_e=chosen_e, chosen_h=chosen_h,
        selected_components=selected_components, comp_bytes=comp_bytes, fixed_non_routed_bytes=fixed_non_routed_bytes,
        kv_gib=kv_gib, fixed_overhead_gib=fixed_overhead_gib, req_target_bytes=req_target_bytes,
        req_target_gib=req_target_gib, tie_mode=tie_mode, max_k=max_k, max_rates=max_rates, rare_prior=rare_prior,
        imputed_curves=imputed_curves, marginals=marginals, metric_source=metric_source, domain_blend=domain_blend,
        include_ragged_u8_overhead=include_ragged_u8_overhead, allow_local=allow_local, cand_done=cand_done,
    )


__all__ = ["AuxDonorSpec", "DenseDonorSpec", "discover_aux_donors", "discover_dense_donors", "plan_joint_mix"]
