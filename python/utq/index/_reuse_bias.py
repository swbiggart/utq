# SPDX-License-Identifier: Apache-2.0
"""Opt-in bounded sticky-expert preference (`--minimize-diff`) for exact per-expert DP planning."""
from __future__ import annotations

from typing import Any, Sequence

from ._local_base import LocalCheckpointInfo
from ._local_reuse import expert_payload_sha256, read_local_projection_layouts

MINIMIZE_DIFF_LOSS_BUDGET_FRAC = 0.005


def extract_local_tier_preferences(
    local_info: LocalCheckpointInfo,
    common_layers: Sequence[str],
    roles_by_layer: dict[str, tuple[str, str, str]],
    sources: dict[str, dict[str, Any]],
    *,
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None = None,
) -> dict[str, dict[str, tuple[tuple[int, int] | None, ...]]]:
    """Extract verified reusable `(bpw_x2, codebook_id)` per `(layer, role, expert)` from `local_info`.

    Only experts that pass cryptographic reuse verification (uniform SHA match or sidecar digest match)
    are marked preferred so `--minimize-diff` never biases toward unproven experts that must still be fetched.
    """
    prefs: dict[str, dict[str, tuple[tuple[int, int] | None, ...]]] = {}
    for lkey in common_layers:
        sp = local_info.routed_layer_shards.get(lkey)
        if sp is None:
            continue
        lsha = local_info.routed_layer_shas[lkey]
        _, _, layouts, _ = read_local_projection_layouts(sp, lkey)

        sha_matched_pair: tuple[int, int] | None = None
        for sspec in sources.values():
            sinfo = (sspec.get("shards") or {}).get(lkey)
            if isinstance(sinfo, dict) and str(sinfo.get("sha256") or "").lower() == lsha:
                sha_matched_pair = (int(sspec["bpw_x2"]), int(sspec["codebook_id"]))
                break

        src_sha_by_pair: dict[tuple[int, int], str] = {}
        for sspec in sources.values():
            sinfo = (sspec.get("shards") or {}).get(lkey)
            if isinstance(sinfo, dict) and sinfo.get("sha256"):
                src_sha_by_pair[(int(sspec["bpw_x2"]), int(sspec["codebook_id"]))] = str(sinfo["sha256"]).lower()

        role_map: dict[str, tuple[tuple[int, int] | None, ...]] = {}
        with sp.open("rb") as lf:
            for role in roles_by_layer[lkey]:
                matched_lay = next(
                    (lay for pfx, lay in layouts.items() if pfx.endswith(f".{role}") or pfx == role),
                    None,
                )
                if matched_lay is None:
                    continue
                sr_len = matched_lay.n_dim * 4
                pairs_out: list[tuple[int, int] | None] = []
                for e in range(matched_lay.num_experts):
                    pair = (matched_lay.rates[e], matched_lay.codebooks[e])
                    if sha_matched_pair == pair:
                        pairs_out.append(pair)
                    elif expert_hashes is not None:
                        src_sha = src_sha_by_pair.get(pair)
                        exp_dig = (
                            expert_hashes.get((src_sha, matched_lay.proj_prefix, e, pair[0], pair[1]))
                            if src_sha
                            else None
                        )
                        if exp_dig is not None:
                            tw_off = matched_lay.trellis_base + matched_lay.trellis_offsets[e]
                            tw_len = matched_lay.trellis_offsets[e + 1] - matched_lay.trellis_offsets[e]
                            sr_off = matched_lay.scales_base + e * sr_len
                            lf.seek(tw_off)
                            tw_b = lf.read(tw_len)
                            lf.seek(sr_off)
                            sr_b = lf.read(sr_len)
                            act_dig = expert_payload_sha256(
                                lkey, matched_lay.proj_prefix, e, pair[0], pair[1],
                                tw_b, sr_b, matched_lay.signs_bytes,
                            )
                            pairs_out.append(pair if act_dig == exp_dig else None)
                        else:
                            pairs_out.append(None)
                    else:
                        pairs_out.append(None)
                role_map[role] = tuple(pairs_out)
        prefs[lkey] = role_map
    return prefs


def compute_unit_delta_bytes(
    common_layers: Sequence[str],
    roles_by_layer: dict[str, tuple[str, str, str]],
    e_by_layer: dict[str, int],
    step_bytes_lr: dict[str, tuple[int, int, int]],
    scale_bytes_lr: dict[str, tuple[int, int, int]],
    bpw_x2s: Sequence[int],
    codebook_ids: Sequence[int],
    local_prefs: dict[str, dict[str, tuple[tuple[int, int] | None, ...]]],
    *,
    tie_mode: str,
) -> tuple[list[list[list[int]]], int]:
    """Compute per-unit per-tier delta transfer bytes `D(u, t)` and total `Bmax` normalization."""
    n_tiers = len(bpw_x2s)
    max_rx2 = max(bpw_x2s)
    all_deltas: list[list[list[int]]] = []
    bmax = 0

    for lkey in common_layers:
        e_dim = e_by_layer[lkey]
        roles = roles_by_layer[lkey]
        steps = step_bytes_lr[lkey]
        scales = scale_bytes_lr[lkey]
        lprefs = local_prefs.get(lkey, {})
        role_prefs = [lprefs.get(r) for r in roles]

        def _role_delta(ri: int, e: int, ti: int) -> int:
            pref = role_prefs[ri][e] if role_prefs[ri] is not None else None
            if pref == (int(bpw_x2s[ti]), int(codebook_ids[ti])):
                return 0
            return int(steps[ri]) * int(bpw_x2s[ti]) + int(scales[ri])

        u_deltas: list[list[int]] = []
        if tie_mode == "gud":
            unit_max = sum(int(steps[ri]) * int(max_rx2) + int(scales[ri]) for ri in range(3))
            bmax += e_dim * unit_max
            for e in range(e_dim):
                u_deltas.append([sum(_role_delta(ri, e, ti) for ri in range(3)) for ti in range(n_tiers)])
        else:
            gu_max = sum(int(steps[ri]) * int(max_rx2) + int(scales[ri]) for ri in (0, 1))
            dn_max = int(steps[2]) * int(max_rx2) + int(scales[2])
            bmax += e_dim * (gu_max + dn_max)
            for e in range(e_dim):
                u_deltas.append([_role_delta(0, e, ti) + _role_delta(1, e, ti) for ti in range(n_tiers)])
            for e in range(e_dim):
                u_deltas.append([_role_delta(2, e, ti) for ti in range(n_tiers)])
        all_deltas.append(u_deltas)

    return all_deltas, max(1, bmax)


def build_biased_unit_losses(
    base_losses: list[list[list[float]]],
    unit_deltas: list[list[list[int]]],
    *,
    bmax: int,
    lam: float,
) -> list[list[list[float]]]:
    """Return `L'(u, t) = L(u, t) + lam * D(u, t) / Bmax`."""
    scale = float(lam) / float(max(1, bmax))
    return [
        [
            [ul[ti] + scale * float(ud[ti]) for ti in range(len(ul))]
            for ul, ud in zip(l_losses, l_deltas)
        ]
        for l_losses, l_deltas in zip(base_losses, unit_deltas)
    ]


def evaluate_solution_loss_and_delta(
    unit_tiers_by_layer: list[list[int]],
    base_losses: list[list[list[float]]],
    unit_deltas: list[list[list[int]]],
) -> tuple[float, int]:
    """Evaluate original predicted objective loss and total predicted delta bytes for a tier assignment."""
    tot_loss = 0.0
    tot_delta = 0
    for u_tiers, l_losses, l_deltas in zip(unit_tiers_by_layer, base_losses, unit_deltas):
        for ti, ul, ud in zip(u_tiers, l_losses, l_deltas):
            tot_loss += ul[ti]
            tot_delta += ud[ti]
    return tot_loss, tot_delta


def run_minimize_diff_pass(
    *,
    local_info: LocalCheckpointInfo,
    common_layers: Sequence[str],
    roles_by_layer: dict[str, tuple[str, str, str]],
    e_by_layer: dict[str, int],
    step_bytes_lr: dict[str, tuple[int, int, int]],
    scale_bytes_lr: dict[str, tuple[int, int, int]],
    bpw_x2s: Sequence[int],
    codebook_ids: Sequence[int],
    sources_map: dict[str, dict[str, Any]],
    tie_mode: str,
    base_unit_losses: list[list[list[float]]],
    base_unit_tiers: list[list[int]],
    base_extra_bs: list[int],
    solve_fn: Any,
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None = None,
) -> tuple[list[list[int]], list[int], dict[str, Any]]:
    """Run bounded pass-2 sticky-expert DP (`<= 0.5%` predicted loss budget) and return chosen solution + stats."""
    local_prefs = extract_local_tier_preferences(
        local_info, common_layers, roles_by_layer, sources_map, expert_hashes=expert_hashes
    )
    u_deltas, bmax = compute_unit_delta_bytes(
        common_layers, roles_by_layer, e_by_layer, step_bytes_lr, scale_bytes_lr,
        bpw_x2s, codebook_ids, local_prefs, tie_mode=tie_mode,
    )
    base_loss, base_delta = evaluate_solution_loss_and_delta(base_unit_tiers, base_unit_losses, u_deltas)
    lam = (MINIMIZE_DIFF_LOSS_BUDGET_FRAC * base_loss) if base_loss > 0.0 else 1e-9
    chosen_tiers, chosen_extra = base_unit_tiers, base_extra_bs
    sel_loss, sel_delta = base_loss, base_delta
    used_biased = False
    if base_delta > 0:
        biased_losses = build_biased_unit_losses(base_unit_losses, u_deltas, bmax=bmax, lam=lam)
        cand_tiers, cand_extra = solve_fn(biased_losses)
        cand_loss, cand_delta = evaluate_solution_loss_and_delta(cand_tiers, base_unit_losses, u_deltas)
        if base_loss > 0.0:
            within_budget = cand_loss <= base_loss * (1.0 + MINIMIZE_DIFF_LOSS_BUDGET_FRAC)
        else:
            within_budget = cand_loss == 0.0
        if cand_delta < base_delta and within_budget:
            chosen_tiers, chosen_extra = cand_tiers, cand_extra
            sel_loss, sel_delta = cand_loss, cand_delta
            used_biased = True
    overhead_frac = round((sel_loss - base_loss) / base_loss, 6) if base_loss > 0.0 else 0.0
    meta = {
        "enabled": True,
        "accepted": used_biased,
        "loss_budget_frac": MINIMIZE_DIFF_LOSS_BUDGET_FRAC,
        "base_delta_bytes": int(base_delta),
        "selected_delta_bytes": int(sel_delta),
        "saved_delta_bytes": int(base_delta - sel_delta),
        "loss_overhead_frac": overhead_frac,
    }
    return chosen_tiers, chosen_extra, meta
