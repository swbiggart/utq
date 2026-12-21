# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib exact isotonic regression, role normalization, and 1D min-plus DP kernels."""
from __future__ import annotations

import math
import statistics
from typing import Any, Sequence

from ..pack import decode_f16_b64, decode_u32_b64
from ._exact_budget import combine_layers_dp_numpy

_INF = 1e300
_TIE_TOL = 1e-12


def isotonic_nonincreasing(values: Sequence[float]) -> list[float]:
    """Exact equal-weight Pool-Adjacent-Violators (PAVA) nonincreasing regression."""
    blocks: list[list[float]] = []
    for v in values:
        blocks.append([-float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]
    out: list[float] = []
    for s, c in blocks:
        val = -(s / c)
        out.extend([val] * int(c))
    return out


def isotonic_nonincreasing_by_rate(values: Sequence[float], bpw_x2s: Sequence[int]) -> list[float]:
    """L2-exact nonincreasing projection across strictly increasing `bpw_x2` levels only.

    Equal-`bpw_x2` codebooks are never ordered against each other, preserving genuine per-expert
    codebook preferences while enforcing `bpw_x2[i] < bpw_x2[j] => out[i] >= out[j]`.
    """
    n = len(values)
    if n <= 1:
        return [float(v) for v in values]
    if len(set(bpw_x2s)) == n and all(bpw_x2s[i] < bpw_x2s[i + 1] for i in range(n - 1)):
        return isotonic_nonincreasing(values)
    constraints = [(i, j) for i in range(n) for j in range(n) if bpw_x2s[i] < bpw_x2s[j]]
    if not constraints:
        return [float(v) for v in values]
    x = [float(v) for v in values]
    inc = [(0.0, 0.0)] * len(constraints)
    for _ in range(128):
        max_delta = 0.0
        for ci, (i, j) in enumerate(constraints):
            ai = x[i] - inc[ci][0]
            aj = x[j] - inc[ci][1]
            if ai < aj:
                mid = 0.5 * (ai + aj)
                ni, nj = mid, mid
            else:
                ni, nj = ai, aj
            d = max(abs(ni - x[i]), abs(nj - x[j]))
            if d > max_delta:
                max_delta = d
            inc[ci] = (ni - ai, nj - aj)
            x[i], x[j] = ni, nj
        if max_delta <= 1e-13:
            break
    return x


def extract_layer_traffic_fp64(
    lkey: str,
    e_dim: int,
    index_doc: dict[str, Any],
    domain_blend: dict[str, float],
    router_profile: dict[str, Any] | None,
    rare_prior: float,
) -> list[float]:
    """Compute FP64 per-expert routing weight share with optional uniform rare-expert shrinkage."""
    if not math.isfinite(rare_prior) or not (0.0 <= rare_prior <= 1.0):
        raise ValueError(f"rare_prior must be finite in [0.0, 1.0], got {rare_prior!r}")
    uniform = 1.0 / float(e_dim)
    accum = [0.0] * e_dim
    used_w = 0.0

    def _decode_layer_vec(rlay: dict[str, Any], ctx: str) -> list[float]:
        r_edim = int(rlay.get("num_experts", 0))
        if r_edim != e_dim:
            raise ValueError(f"Layer {lkey}: {ctx} num_experts={r_edim} != source num_experts={e_dim}")
        raw_f64 = rlay.get("routing_weight_sq_sum_f64")
        if isinstance(raw_f64, list) and len(raw_f64) == e_dim:
            vec = [float(x) for x in raw_f64]
            if any((not math.isfinite(x)) or x < 0.0 for x in vec):
                raise ValueError(f"Layer {lkey}: {ctx} has non-finite or negative routing_weight_sq_sum_f64")
            return vec
        return [float(x) for x in decode_f16_b64(rlay["routing_weight_sq_share_f16_b64"], expected_len=e_dim)]

    if router_profile is not None:
        rlay = (router_profile.get("layers") or {}).get(lkey)
        if rlay is not None:
            vec = _decode_layer_vec(rlay, "router_profile")
            s = sum(vec)
            if s > 0.0:
                accum = [v / s for v in vec]
                used_w = 1.0

    if used_w == 0.0:
        dprofs = index_doc.get("domain_profiles") or {}
        avail = sorted(dprofs.keys()) if isinstance(dprofs, dict) else []
        for dname, dw in domain_blend.items():
            dprof = dprofs.get(dname) if isinstance(dprofs, dict) else None
            if not isinstance(dprof, dict):
                if dname == "general":
                    accum = [accum[e] + dw * uniform for e in range(e_dim)]
                    used_w += dw
                    continue
                raise ValueError(
                    f"Requested --domain profile {dname!r} not found in utq_index.domain_profiles (available: {avail})"
                )
            rlay = (dprof.get("layers") or {}).get(lkey)
            if not isinstance(rlay, dict):
                raise ValueError(f"Layer {lkey}: domain_profiles[{dname!r}] missing layer entry (available: {avail})")
            vec = _decode_layer_vec(rlay, f"domain_profiles[{dname!r}]")
            s = sum(vec)
            if s <= 0.0:
                raise ValueError(f"Layer {lkey}: domain_profiles[{dname!r}] has zero routing weight sum")
            accum = [accum[e] + dw * (vec[e] / s) for e in range(e_dim)]
            used_w += dw

    if used_w > 0.0:
        p_raw = [v / used_w for v in accum]
        s_raw = sum(p_raw)
        p_raw = [v / s_raw for v in p_raw] if s_raw > 0.0 else [uniform] * e_dim
    else:
        p_raw = [uniform] * e_dim
    return [(1.0 - rare_prior) * p_raw[e] + rare_prior * uniform for e in range(e_dim)]


def load_imputed_isotonic_h_err(
    source_stats: dict[str, Any],
    source_keys: list[str],
    common_layers: list[str],
    roles_by_layer: dict[str, tuple[str, str, str]],
    e_by_layer: dict[str, int],
    *,
    bpw_x2s: Sequence[int] | None = None,
    min_hits: int = 200,
) -> tuple[dict[str, list[list[list[float]]]], int]:
    """Load `h_err[lkey][e][ri][ti]`, impute invalid/low-hit curves by median, then PAVA-smooth."""
    n_tiers = len(source_keys)
    raw: dict[str, list[list[list[float]]]] = {}
    valid: dict[str, list[list[bool]]] = {}
    for lkey in common_layers:
        e_dim = e_by_layer[lkey]
        roles = roles_by_layer[lkey]
        l_raw = [[[0.0] * n_tiers for _ in range(3)] for _ in range(e_dim)]
        l_hits_ok = [[True] * 3 for _ in range(e_dim)]
        for ti, sk in enumerate(source_keys):
            s_ent = source_stats[sk]
            s_layers = s_ent["layers"] if ("layers" in s_ent and lkey not in s_ent) else s_ent
            projs = s_layers[lkey]["projections"]
            for ri, role in enumerate(roles):
                pinfo = projs[role]
                vals = decode_f16_b64(pinfo["h_err_f16_b64"], expected_len=e_dim)
                for e in range(e_dim):
                    l_raw[e][ri][ti] = float(vals[e])
                if ti == 0 and "expert_hits_u32_b64" in pinfo and min_hits > 0:
                    hits = decode_u32_b64(pinfo["expert_hits_u32_b64"], expected_len=e_dim)
                    if any(h >= min_hits for h in hits):
                        for e in range(e_dim):
                            if hits[e] < min_hits:
                                l_hits_ok[e][ri] = False
        raw[lkey] = l_raw
        valid[lkey] = [
            [
                l_hits_ok[e][ri] and all(math.isfinite(x) and x > 0.0 for x in l_raw[e][ri])
                for ri in range(3)
            ]
            for e in range(e_dim)
        ]

    global_med: list[list[float]] = []
    for ri in range(3):
        cols: list[list[float]] = [[] for _ in range(n_tiers)]
        for lkey in common_layers:
            for e in range(e_by_layer[lkey]):
                if valid[lkey][e][ri]:
                    for ti in range(n_tiers):
                        cols[ti].append(raw[lkey][e][ri][ti])
        if not cols[0]:
            for lkey in common_layers:
                for e in range(e_by_layer[lkey]):
                    if all(math.isfinite(x) and x > 0.0 for x in raw[lkey][e][ri]):
                        for ti in range(n_tiers):
                            cols[ti].append(raw[lkey][e][ri][ti])
        if not cols[0]:
            raise ValueError(f"Role index {ri} has zero finite positive h_err curves across all layers")
        global_med.append([float(statistics.median(c)) for c in cols])

    imputed = 0
    h_star: dict[str, list[list[list[float]]]] = {}
    for lkey in common_layers:
        e_dim = e_by_layer[lkey]
        l_out = [[[0.0] * n_tiers for _ in range(3)] for _ in range(e_dim)]
        for ri in range(3):
            v_exps = [e for e in range(e_dim) if valid[lkey][e][ri]]
            layer_med = (
                [float(statistics.median(raw[lkey][e][ri][ti] for e in v_exps)) for ti in range(n_tiers)]
                if v_exps else global_med[ri]
            )
            for e in range(e_dim):
                curve = raw[lkey][e][ri] if valid[lkey][e][ri] else layer_med
                if not valid[lkey][e][ri]:
                    imputed += 1
                l_out[e][ri] = (
                    isotonic_nonincreasing_by_rate(curve, bpw_x2s)
                    if bpw_x2s is not None
                    else isotonic_nonincreasing(curve)
                )
        h_star[lkey] = l_out
    return h_star, imputed


def compute_role_marginals(
    h_star: dict[str, list[list[list[float]]]],
    traffic: dict[str, list[float]],
    common_layers: list[str],
    bpw_x2s: list[int],
) -> list[float]:
    """Compute global per-role marginal error reduction per +0.5 bpw step (neutralizes down_proj hoarding)."""
    n_tiers = len(bpw_x2s)
    if n_tiers <= 1:
        return [1.0, 1.0, 1.0]
    step_pairs = [
        (ti, ti + 1, bpw_x2s[ti + 1] - bpw_x2s[ti])
        for ti in range(n_tiers - 1)
        if bpw_x2s[ti + 1] > bpw_x2s[ti]
    ]
    if not step_pairs:
        return [1.0, 1.0, 1.0]
    marginals: list[float] = []
    for ri in range(3):
        acc = 0.0
        cnt = 0
        for lkey in common_layers:
            p_l = traffic[lkey]
            h_l = h_star[lkey]
            for ti, tj, db in step_pairs:
                s = 0.0
                for e, pe in enumerate(p_l):
                    s += pe * (h_l[e][ri][ti] - h_l[e][ri][tj]) / float(db)
                acc += s
                cnt += 1
        m_r = acc / float(max(1, cnt))
        if not math.isfinite(m_r) or m_r <= 0.0:
            raise ValueError(
                f"Non-positive or non-finite global role marginal m_r={m_r!r} for role index {ri}; "
                "source stats must decrease with higher bpw."
            )
        marginals.append(m_r)
    return marginals


def reconstruct_k2(
    unit_losses: list[list[float]],
    tier_pair: tuple[int, int],
    uv: tuple[int, int],
    *,
    tie_mode: str,
) -> list[int]:
    """Deterministically reconstruct unit tier choices from optimal `(u, v)` counts."""
    t0, t1 = tier_pair
    u, v = uv
    n_units = len(unit_losses)
    out = [t0] * n_units
    if tie_mode == "gud":
        gains = sorted((unit_losses[i][1] - unit_losses[i][0], i) for i in range(n_units))
        for k in range(u):
            out[gains[k][1]] = t1
        return out
    e_dim = n_units // 2
    g_gains = sorted((unit_losses[i][1] - unit_losses[i][0], i) for i in range(e_dim))
    d_gains = sorted((unit_losses[e_dim + i][1] - unit_losses[e_dim + i][0], i) for i in range(e_dim))
    for k in range(u):
        out[g_gains[k][1]] = t1
    for k in range(v):
        out[e_dim + d_gains[k][1]] = t1
    return out


def solve_layer_subset_dp(
    unit_mults: list[int],
    unit_losses: list[list[float]],
    deltas: list[int],
    max_j: int,
    *,
    record_backptr: bool = False,
) -> tuple[list[float], list[bytearray] | None]:
    """Exact 1D min-plus DP for general `|S| >= 2` subsets (NumPy fast path with stdlib fallback)."""
    n_units = len(unit_mults)
    n_t = len(deltas)
    width = max_j + 1
    try:
        import numpy as np

        cur = np.full(width, _INF, dtype=np.float64)
        cur[0] = 0.0
        cur_max = 0
        bps: list[bytearray] | None = [] if record_backptr else None
        for i in range(n_units):
            m = unit_mults[i]
            nxt_max = min(max_j, cur_max + m * deltas[-1])
            nxt = np.full(nxt_max + 1, _INF, dtype=np.float64)
            bp_arr = np.zeros(nxt_max + 1, dtype=np.uint8) if record_backptr else None
            li = unit_losses[i]
            for ti in range(n_t):
                shift = m * deltas[ti]
                lim = min(cur_max, max_j - shift)
                if lim < 0:
                    continue
                cand = cur[: lim + 1] + li[ti]
                dst = nxt[shift : shift + lim + 1]
                mask = cand < dst
                dst[mask] = cand[mask]
                if bp_arr is not None:
                    bp_arr[shift : shift + lim + 1][mask] = ti
            cur[: nxt_max + 1] = nxt
            if nxt_max + 1 < width:
                cur[nxt_max + 1 :] = _INF
            cur_max = nxt_max
            if bps is not None and bp_arr is not None:
                bps.append(bytearray(bp_arr.tobytes()))
        return cur.tolist(), bps
    except ImportError:
        pass

    cur_py = [_INF] * width
    cur_py[0] = 0.0
    cur_max = 0
    bps_py: list[bytearray] | None = [] if record_backptr else None
    for i in range(n_units):
        m = unit_mults[i]
        nxt_max = min(max_j, cur_max + m * deltas[-1])
        nxt_py = [_INF] * (nxt_max + 1)
        bp_row = bytearray(nxt_max + 1) if record_backptr else None
        li = unit_losses[i]
        for ti in range(n_t):
            shift = m * deltas[ti]
            lt = li[ti]
            lim = min(cur_max, max_j - shift)
            for j in range(lim + 1):
                v = cur_py[j] + lt
                nj = j + shift
                if v < nxt_py[nj]:
                    nxt_py[nj] = v
                    if bp_row is not None:
                        bp_row[nj] = ti
        cur_py[: nxt_max + 1] = nxt_py
        for j in range(nxt_max + 1, width):
            cur_py[j] = _INF
        cur_max = nxt_max
        if bps_py is not None and bp_row is not None:
            bps_py.append(bp_row)
    return cur_py, bps_py


def solve_layer_subset_k2_masked(
    unit_mults: list[int],
    unit_losses: list[list[float]],
    delta_step: int,
    max_j: int,
    *,
    tie_mode: str,
) -> tuple[list[list[float]], list[list[tuple[int, int]]]]:
    """Exact optimal curve per `(mask, j)` where `mask in {0,1,2,3}` tracks ragged `(gu, down)` bits."""
    n_units = len(unit_mults)
    base_loss = sum(ul[0] for ul in unit_losses)
    dp = [[_INF] * (max_j + 1) for _ in range(4)]
    choice: list[list[tuple[int, int]]] = [[(-1, -1)] * (max_j + 1) for _ in range(4)]

    if tie_mode == "gud":
        step = unit_mults[0] * delta_step
        gains = sorted((unit_losses[i][1] - unit_losses[i][0], i) for i in range(n_units))
        cur = base_loss
        dp[0][0] = cur
        choice[0][0] = (0, 0)
        for u in range(1, n_units + 1):
            cur += gains[u - 1][0]
            j = u * step
            if j > max_j:
                break
            m = 0 if u == n_units else 3
            if cur < dp[m][j] - _TIE_TOL:
                dp[m][j] = cur
                choice[m][j] = (u, 0)
        return dp, choice

    e_dim = n_units // 2
    step_gu = unit_mults[0] * delta_step
    step_dn = unit_mults[e_dim] * delta_step
    g_gains = sorted((unit_losses[i][1] - unit_losses[i][0], i) for i in range(e_dim))
    d_gains = sorted((unit_losses[e_dim + i][1] - unit_losses[e_dim + i][0], i) for i in range(e_dim))
    g_pref = [0.0] * (e_dim + 1)
    for u in range(1, e_dim + 1):
        g_pref[u] = g_pref[u - 1] + g_gains[u - 1][0]
    d_pref = [0.0] * (e_dim + 1)
    for v in range(1, e_dim + 1):
        d_pref[v] = d_pref[v - 1] + d_gains[v - 1][0]

    for u in range(e_dim + 1):
        jg = u * step_gu
        if jg > max_j:
            break
        mg = 2 if (0 < u < e_dim) else 0
        gv = base_loss + g_pref[u]
        max_v = min(e_dim, (max_j - jg) // step_dn)
        for v in range(max_v + 1):
            j = jg + v * step_dn
            m = mg | (1 if (0 < v < e_dim) else 0)
            cand = gv + d_pref[v]
            if cand < dp[m][j] - _TIE_TOL:
                dp[m][j] = cand
                choice[m][j] = (u, v)
    return dp, choice


def combine_layers_exact_bytes(
    layer_states: list[list[list[tuple[int, float, int, int]]]],
    delta_bytes: int,
    unit_gcd: int,
    r_max: int,
) -> tuple[list[tuple[int, int]], float, int]:
    """Exact global multi-layer DP enforcing `sum(j_l)*unit_gcd + sum(r_l) <= delta_bytes`.

    `layer_states[l][j]` lists Pareto-undominated `(r_bytes, loss, buckets, mask)` options at layer `l`, unit `j`.
    Returns `(chosen_[(j_l, mask_l)], best_loss, best_buckets)`.
    """
    n_layers = len(layer_states)
    g_max = delta_bytes // unit_gcd
    g_safe = (delta_bytes - r_max) // unit_gcd

    best_val, best_bk, best_r_tot = _INF, 10**9, 10**18
    best_plan: list[tuple[int, int]] | None = None

    # Case 1: g <= g_safe (any ragged metadata cost fits unconditionally).
    if g_safe >= 0:
        curves: list[list[float]] = []
        buckets: list[list[int]] = []
        best_masks: list[list[tuple[int, int]]] = []
        for l_idx in range(n_layers):
            st_l = layer_states[l_idx]
            lim_l = min(len(st_l) - 1, g_safe)
            c_l = [_INF] * (lim_l + 1)
            b_l = [10**9] * (lim_l + 1)
            m_l = [(0, 0)] * (lim_l + 1)
            for j in range(lim_l + 1):
                for rb, lv, bk, mk in st_l[j]:
                    if lv < c_l[j] - _TIE_TOL or (abs(lv - c_l[j]) <= _TIE_TOL and bk < b_l[j]):
                        c_l[j], b_l[j], m_l[j] = lv, bk, (mk, rb)
            curves.append(c_l)
            buckets.append(b_l)
            best_masks.append(m_l)
        f_dp, f_bk, g_bp = combine_layers_dp(curves, buckets, g_safe)
        bg = -1
        for g, v in enumerate(f_dp):
            if v < 1e200 and (v < best_val - _TIE_TOL or (abs(v - best_val) <= _TIE_TOL and f_bk[g] < best_bk)):
                best_val, best_bk, bg = v, f_bk[g], g
        if bg >= 0:
            plan1: list[tuple[int, int]] = [(0, 0)] * n_layers
            rem, r_sum = bg, 0
            for l_idx in range(n_layers - 1, -1, -1):
                jl = g_bp[l_idx][rem]
                mk, rb = best_masks[l_idx][jl]
                plan1[l_idx] = (jl, mk)
                r_sum += rb
                rem -= jl
            best_plan, best_r_tot = plan1, r_sum

    # Case 2: g_safe < g <= g_max (exact ragged metadata byte tracking with r_so_far <= r_hi).
    if g_max > g_safe and r_max > 0:
        r_hi = delta_bytes - (g_safe + 1) * unit_gcd
        max_j_each = [max((j for j, opts in enumerate(st_l) if opts), default=0) for st_l in layer_states]
        suf_max = [0] * (n_layers + 1)
        for l_idx in range(n_layers - 1, -1, -1):
            suf_max[l_idx] = suf_max[l_idx + 1] + max_j_each[l_idx]

        cur_map: dict[int, list[tuple[int, float, int]]] = {0: [(0, 0.0, 0)]}
        bp2: list[dict[tuple[int, int], tuple[int, int, int, int]]] = []
        for l_idx in range(n_layers):
            st_l = layer_states[l_idx]
            valid_opts = [(j, opts) for j, opts in enumerate(st_l) if opts]
            nxt_raw: dict[int, dict[int, tuple[float, int, tuple[int, int, int, int]]]] = {}
            rem_suf = suf_max[l_idx + 1]
            for g, pareto_g in cur_map.items():
                for jl, opts in valid_opts:
                    ng = g + jl
                    if ng > g_max or ng + rem_suf <= g_safe:
                        continue
                    slot = nxt_raw.get(ng)
                    for r0, v0, b0 in pareto_g:
                        for rb, vl, bk, mk in opts:
                            nr = r0 + rb
                            if nr > r_hi:
                                continue
                            nv = v0 + vl
                            nb = b0 + bk
                            if slot is None:
                                slot = {}
                                nxt_raw[ng] = slot
                            prev = slot.get(nr)
                            if prev is None or nv < prev[0] - _TIE_TOL or (abs(nv - prev[0]) <= _TIE_TOL and nb < prev[1]):
                                slot[nr] = (nv, nb, (g, r0, jl, mk))
            cur_map = {}
            bp_l: dict[tuple[int, int], tuple[int, int, int, int]] = {}
            for ng, rdict in nxt_raw.items():
                pruned: list[tuple[int, float, int]] = []
                min_v, min_b = _INF, 10**9
                for nr in sorted(rdict):
                    nv, nb, binfo = rdict[nr]
                    if nv < min_v - _TIE_TOL or (abs(nv - min_v) <= _TIE_TOL and nb < min_b):
                        pruned.append((nr, nv, nb))
                        bp_l[(ng, nr)] = binfo
                        min_v, min_b = nv, nb
                if pruned:
                    cur_map[ng] = pruned
            bp2.append(bp_l)

        best2_key: tuple[int, int] | None = None
        for g, plist in cur_map.items():
            if g <= g_safe:
                continue
            r_cap = delta_bytes - g * unit_gcd
            for nr, nv, nb in plist:
                if nr > r_cap:
                    continue
                better = (
                    nv < best_val - _TIE_TOL
                    or (abs(nv - best_val) <= _TIE_TOL and (nb < best_bk or (nb == best_bk and nr < best_r_tot)))
                )
                if better:
                    best_val, best_bk, best_r_tot = nv, nb, nr
                    best2_key = (g, nr)
        if best2_key is not None:
            plan2: list[tuple[int, int]] = [(0, 0)] * n_layers
            cg, cr = best2_key
            for l_idx in range(n_layers - 1, -1, -1):
                pg, pr, jl, mk = bp2[l_idx][(cg, cr)]
                plan2[l_idx] = (jl, mk)
                cg, cr = pg, pr
            best_plan = plan2

    if best_plan is None:
        raise ValueError("Exact DP found no feasible assignment under the byte budget")
    return best_plan, best_val, best_bk


def combine_layers_dp(
    layer_curves: list[list[float]],
    layer_buckets: list[list[int]],
    global_cap: int,
) -> tuple[list[float], list[int], list[list[int]]]:
    """Combine per-layer optimal curves across all layers under exact integer budget `global_cap`."""
    if (np_res := combine_layers_dp_numpy(layer_curves, layer_buckets, global_cap, inf=_INF, tie_tol=_TIE_TOL)) is not None:
        return np_res
    n_layers, width = len(layer_curves), global_cap + 1
    cur, cur_b = [_INF] * width, [10**9] * width
    cur[0], cur_b[0], cur_max, backptr = 0.0, 0, 0, []
    for l_idx in range(n_layers):
        cl, bl = layer_curves[l_idx], layer_buckets[l_idx]
        valid_js = [jl for jl, v in enumerate(cl) if v < 1e200]
        if not valid_js:
            raise ValueError(f"Layer index {l_idx} has no feasible states under the budget cap")
        nxt_max = min(global_cap, cur_max + valid_js[-1])
        nxt, nxt_b, bp = [_INF] * (nxt_max + 1), [10**9] * (nxt_max + 1), [-1] * (nxt_max + 1)
        for jl in valid_js:
            vl, k_l, lim = cl[jl], bl[jl], min(cur_max, global_cap - jl)
            for g in range(lim + 1):
                if (cg := cur[g]) >= 1e200:
                    continue
                ng, cand, cb = g + jl, cg + vl, cur_b[g] + k_l
                cur_best = nxt[ng]
                if cand < cur_best - _TIE_TOL or (abs(cand - cur_best) <= _TIE_TOL and cb < nxt_b[ng]):
                    nxt[ng], nxt_b[ng], bp[ng] = cand, cb, jl
        cur[: nxt_max + 1], cur_b[: nxt_max + 1] = nxt, nxt_b
        for j in range(nxt_max + 1, width):
            cur[j], cur_b[j] = _INF, 10**9
        cur_max = nxt_max
        backptr.append(bp)
    return cur, cur_b, backptr
