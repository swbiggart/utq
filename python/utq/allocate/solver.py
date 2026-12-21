# SPDX-License-Identifier: Apache-2.0
"""Greedy marginal-gain-per-byte allocator with bounded local-swap refinement."""
from __future__ import annotations

import heapq

from .types import GIB, AllocUnit


def _solve_units(
    units: list[AllocUnit],
    budget_quant_bytes: int,
    min_rx2: int,
    max_rx2: int,
    gamma: float,
    ref_rx2: int = 5,
    sens_override: list[float] | None = None,
    distortion_curve: dict[int, float] | None = None,
) -> tuple[list[int], float]:
    """Greedy marginal-gain-per-byte allocation with bounded local-swap refinement."""
    n = len(units)
    sens = sens_override if sens_override is not None else [u.sensitivity for u in units]
    rates = [u.pinned_rx2 if u.pinned_rx2 is not None else min_rx2 for u in units]
    used = sum(units[i].bytes_at(rates[i]) for i in range(n))
    if used > budget_quant_bytes:
        shortfall = used - budget_quant_bytes
        raise ValueError(
            f"Infeasible budget: minimum quantized bytes at min_bpw={0.5 * min_rx2:.1f} (with pins) is "
            f"{used / GIB:.3f} GiB, exceeding available quantized budget {budget_quant_bytes / GIB:.3f} GiB "
            f"by {shortfall / GIB:.3f} GiB"
        )

    def unit_loss(i: int, r: int) -> float:
        if distortion_curve is not None:
            return sens[i] * distortion_curve[r]
        return sens[i] * (gamma ** (r - ref_rx2))

    def step_gain(i: int, r: int) -> float:
        return unit_loss(i, r) - unit_loss(i, r + 1)

    def greedy_fill(cur_rates: list[int], cur_used: int, exclude: set[int] | None = None) -> tuple[list[int], int]:
        r_out = list(cur_rates)
        u_out = cur_used
        excl = exclude or set()
        hp: list[tuple[float, int, int]] = []
        for idx, unit in enumerate(units):
            if idx not in excl and unit.pinned_rx2 is None and r_out[idx] < max_rx2 and unit.step_bytes > 0:
                g_per_b = step_gain(idx, r_out[idx]) / float(unit.step_bytes)
                heapq.heappush(hp, (-g_per_b, idx, r_out[idx]))
        while hp:
            _, idx, r_snap = heapq.heappop(hp)
            if r_out[idx] != r_snap:
                continue
            sb = units[idx].step_bytes
            if u_out + sb <= budget_quant_bytes:
                r_out[idx] += 1
                u_out += sb
                if r_out[idx] < max_rx2:
                    g_per_b = step_gain(idx, r_out[idx]) / float(sb)
                    heapq.heappush(hp, (-g_per_b, idx, r_out[idx]))
        return r_out, u_out

    # 1. Greedy marginal-gain-per-byte pass via max-heap
    min_rates = list(rates)
    min_used = used
    rates, used = greedy_fill(rates, used)

    # 2. Multi-step heterogeneous boundary polish (skipped when all step_bytes are equal — already exact!)
    step_sizes = {u.step_bytes for u in units if u.pinned_rx2 is None}
    if len(step_sizes) > 1:
        cur_loss = sum(unit_loss(i, rates[i]) for i in range(n))

        min_step = min(step_sizes)
        large_cands = [
            i for i, u in enumerate(units)
            if u.pinned_rx2 is None and u.step_bytes > min_step
        ]
        if len(large_cands) > 24:
            large_cands.sort(key=lambda i: units[i].sensitivity / float(units[i].step_bytes), reverse=True)
            large_cands = large_cands[:24]
        for j in large_cands:
            sb_j = units[j].step_bytes
            for r_lock in range(min_rx2 + 1, max_rx2 + 1):
                extra = (r_lock - min_rx2) * sb_j
                if min_used + extra > budget_quant_bytes:
                    break
                r_try = list(min_rates)
                r_try[j] = r_lock
                r_try, u_try = greedy_fill(r_try, min_used + extra, exclude={j})
                r_try, u_try = greedy_fill(r_try, u_try)
                l_try = sum(unit_loss(ii, r_try[ii]) for ii in range(n))
                if l_try < cur_loss - 1e-15:
                    rates, used, cur_loss = r_try, u_try, l_try
        for _ in range(200):
            best_loss = cur_loss - 1e-15
            best_state: tuple[list[int], int] | None = None

            demote_cands = []
            for i, u in enumerate(units):
                if u.pinned_rx2 is None and rates[i] > min_rx2:
                    loss_add = unit_loss(i, rates[i] - 1) - unit_loss(i, rates[i])
                    demote_cands.append((loss_add / float(u.step_bytes), i))
            demote_cands.sort()
            demote_ids = [i for _, i in demote_cands[:16]]
            promo_ids = [j for j, u in enumerate(units) if u.pinned_rx2 is None and rates[j] < max_rx2]
            if not demote_ids or not promo_ids:
                break

            for d in demote_ids:
                max_k = rates[d] - min_rx2
                for k in range(1, max_k + 1):
                    r_base = list(rates)
                    r_base[d] -= k
                    u_base = used - k * units[d].step_bytes
                    for j in promo_ids:
                        if j == d or u_base + units[j].step_bytes > budget_quant_bytes:
                            continue
                        r_try = list(r_base)
                        r_try[j] += 1
                        r_try, u_try = greedy_fill(r_try, u_base + units[j].step_bytes, exclude={d})
                        l_try = sum(unit_loss(ii, r_try[ii]) for ii in range(n))
                        if l_try < best_loss:
                            best_loss = l_try
                            best_state = (r_try, u_try)

            for j in promo_ids:
                sb_j = units[j].step_bytes
                need = (used + sb_j) - budget_quant_bytes
                if need <= 0:
                    continue
                r_try = list(rates)
                u_try = used
                freed = 0
                demoted_set: set[int] = set()
                while freed < need:
                    pick = None
                    for i, u in enumerate(units):
                        if i != j and u.pinned_rx2 is None and r_try[i] > min_rx2:
                            marg = (unit_loss(i, r_try[i] - 1) - unit_loss(i, r_try[i])) / float(u.step_bytes)
                            if pick is None or marg < pick[0]:
                                pick = (marg, i)
                    if pick is None:
                        break
                    _, d_i = pick
                    r_try[d_i] -= 1
                    u_try -= units[d_i].step_bytes
                    freed += units[d_i].step_bytes
                    demoted_set.add(d_i)
                if freed >= need:
                    r_try[j] += 1
                    u_try += sb_j
                    r_try, u_try = greedy_fill(r_try, u_try, exclude=demoted_set)
                    l_try = sum(unit_loss(ii, r_try[ii]) for ii in range(n))
                    if l_try < best_loss:
                        best_loss = l_try
                        best_state = (r_try, u_try)

            if best_state is None:
                break
            rates, used = best_state
            cur_loss = best_loss

    total_loss = sum(unit_loss(i, rates[i]) for i in range(n))
    return rates, total_loss


__all__ = ["_solve_units"]
