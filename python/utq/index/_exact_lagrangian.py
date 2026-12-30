# SPDX-License-Identifier: Apache-2.0
"""Large per-expert budgets: solve the Lagrangian by price, then spend residual integer bytes.

Each price query minimizes loss + price * bytes exactly over the allowed tier
sets. The discrete budget can fall between two solutions. Greedy completion
preserves the byte cap but does not promise the global optimum of the small DP.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from itertools import combinations
from typing import NamedTuple


class _Curve(NamedTuple):
    # Ordered upgrades on the lower convex envelope of each expert's choices.
    prices: list[float]
    events: list[tuple[int, int]]
    initial: list[int]
    costs: list[int]
    losses: list[float]
    uniform: list[tuple[int, float, int]]

    def pick(self, price: float) -> tuple[int, float, int]:
        # Negative prices sort upgrades from highest to lowest gain per byte.
        pos = bisect_left(self.prices, -price)
        cost, loss = self.costs[pos], self.losses[pos]
        score = loss + price * cost
        for size, error, tier in self.uniform:
            value = error + price * size
            if value < score or (value == score and size <= cost):
                cost, loss, pos, score = size, error, -1 - tier, value
        return cost, loss, pos

    def expand(self, pos: int) -> list[int]:
        if pos < 0:
            return [-1 - pos] * len(self.initial)
        out = self.initial.copy()
        for i, tier in self.events[:pos]:
            out[i] = tier
        return out


def _curve(
    rows: list[list[float]], tiers: tuple[int, ...], sizes: list[int], metadata: int
) -> _Curve:
    """Precompute all price breakpoints for one tied projection group."""
    uniform = [(len(rows) * sizes[t], sum(row[t] for row in rows), t) for t in tiers]
    if len(tiers) == 1:
        size, error, tier = uniform[0]
        return _Curve([], [], [tier] * len(rows), [size], [error], [])
    initial = []
    upgrades = []
    for i, row in enumerate(rows):
        # At equal byte cost retain only the best codebook for this expert.
        hull: list[int] = []
        for t in tiers:
            if hull and sizes[t] == sizes[hull[-1]]:
                if row[t] >= row[hull[-1]]:
                    continue
                hull.pop()
            if hull and row[t] >= row[hull[-1]]:
                continue
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (row[a] - row[b]) * (sizes[t] - sizes[b]) > (row[b] - row[t]) * (sizes[b] - sizes[a]):
                    break
                hull.pop()
            hull.append(t)
        initial.append(hull[0])
        for a, b in zip(hull, hull[1:]):
            dc = sizes[b] - sizes[a]
            dl = row[b] - row[a]
            upgrades.append((dl / dc, i, b, dc, dl))

    # The unconstrained minimum plus a ragged fee competes with every uniform
    # choice, which avoids charging metadata when all experts agree.
    costs = [sum(sizes[t] for t in initial) + metadata]
    losses = [sum(row[t] for row, t in zip(rows, initial))]
    prices, events = [], []
    for price, i, t, dc, dl in sorted(upgrades):
        prices.append(price)
        events.append((i, t))
        costs.append(costs[-1] + dc)
        losses.append(losses[-1] + dl)
    return _Curve(prices, events, initial, costs, losses, uniform)


class _Choice(NamedTuple):
    cost: int
    loss: float
    parts: list[tuple[_Curve, int]]

    def expand(self) -> list[int]:
        return [t for curve, pos in self.parts for t in curve.expand(pos)]


class _Layer:
    def __init__(
        self, rows: list[list[float]], steps: list[int], rates: list[int], extra: list[int],
        subsets: list[tuple[int, ...]], tied: bool, ragged: bool,
    ) -> None:
        self.rows = rows
        self.extra = extra
        self.n = len(rows) if tied else len(rows) // 2
        per_role = 2 * self.n if ragged else 0
        self.fees = [3 * per_role] if tied else [2 * per_role, per_role]
        self.sizes = [[steps[g * self.n] * (r - rates[0]) for r in rates] for g in range(len(self.fees))]
        self.options = []
        for sub in subsets:
            curves = [
                _curve(rows[g * self.n:(g + 1) * self.n], sub, self.sizes[g], fee)
                for g, fee in enumerate(self.fees)
            ]
            self.options.append((max(extra[t] for t in sub), curves))

    def pick(self, price: float) -> _Choice:
        best = None
        for overhead, curves in self.options:
            cost, loss = overhead, 0.0
            parts = []
            for curve in curves:
                size, error, pos = curve.pick(price)
                cost += size
                loss += error
                parts.append((curve, pos))
            key = (loss + price * cost, cost)
            if best is None or key < best:
                best = key
                choice = _Choice(cost, loss, parts)
        return choice


def _top_off(
    layers: list[_Layer], choices: list[_Choice], above: list[_Choice],
    slack: int, allowed: set[tuple[int, ...]],
) -> list[list[int]]:
    """Take affordable whole-layer jumps, then individual upgrades with exact metadata changes."""
    jumps = []
    for i, (cur, alt) in enumerate(zip(choices, above)):
        delta = alt.cost - cur.cost
        gain = cur.loss - alt.loss
        if gain > 0 and 0 < delta <= slack:
            jumps.append((-gain / delta, i, delta))
    for _, i, delta in sorted(jumps):
        if delta <= slack:
            choices[i] = above[i]
            slack -= delta

    out = [choice.expand() for choice in choices]
    if not slack:
        return out
    tiers = sorted(s[0] for s in allowed if len(s) == 1)
    if all(len(s) == 1 for s in allowed):
        # A single-tier layer is indivisible, including at skipped price points.
        offers = []
        for i, (layer, cur) in enumerate(zip(layers, choices)):
            for t in tiers:
                cost = layer.extra[t] + layer.n * sum(sizes[t] for sizes in layer.sizes)
                gain = cur.loss - sum(row[t] for row in layer.rows)
                if gain > 0 and 0 < cost - cur.cost <= slack:
                    offers.append((-gain / (cost - cur.cost), i, t, cost - cur.cost))
        taken = set()
        for _, i, t, delta in sorted(offers):
            if i not in taken and delta <= slack:
                out[i] = [t] * len(out[i])
                slack -= delta
                taken.add(i)
        return out

    counts = []
    upgrades = []
    for i, (layer, ts) in enumerate(zip(layers, out)):
        counts.append([Counter(ts[j:j + layer.n]) for j in range(0, len(ts), layer.n)])
        for j, (row, old) in enumerate(zip(layer.rows, ts)):
            sizes = layer.sizes[j // layer.n]
            for t in tiers:
                gain = row[old] - row[t]
                if gain > 0 and sizes[t] >= sizes[old]:
                    upgrades.append((-gain / max(1, sizes[t] - sizes[old]), i, j, t))

    for _, i, j, t in sorted(upgrades):
        layer, ts, groups = layers[i], out[i], counts[i]
        old = ts[j]
        if layer.rows[j][old] <= layer.rows[j][t]:
            continue
        g = j // layer.n
        group = groups[g]
        before = set().union(*groups)
        after = before | {t}
        if sum(c[old] for c in groups) == 1:
            after.remove(old)
        if tuple(sorted(after)) not in allowed:
            continue
        new_count = len(group) + int(t not in group) - int(group[old] == 1)
        delta = layer.sizes[g][t] - layer.sizes[g][old]
        delta += layer.fees[g] * (int(new_count > 1) - int(len(group) > 1))
        delta += max(layer.extra[x] for x in after) - max(layer.extra[x] for x in before)
        if delta <= slack:
            slack -= delta
            ts[j] = t
            group[t] += 1
            group[old] -= 1
            if not group[old]:
                del group[old]
            if not slack:
                break
    return out


def solve_lagrangian(
    losses: list[list[list[float]]], mults: list[list[int]], unit: int, rates: list[int],
    extras: list[list[int]], subsets: list[tuple[int, ...]], cap: int, tie_mode: str, ragged: bool,
) -> tuple[list[list[int]], list[int]]:
    """Solve using integer byte deltas from the planner's minimum trellis and shard sizes."""
    # Include proper subsets so unused tiers never inflate the shard overhead.
    allowed = {s for sub in subsets for k in range(1, len(sub) + 1) for s in combinations(sub, k)}
    ordered = sorted(allowed, key=lambda s: (len(s), s))
    layers = [
        _Layer(rows, [m * unit for m in ms], rates, extra, ordered, tie_mode == "gud", ragged)
        for rows, ms, extra in zip(losses, mults, extras)
    ]

    def solve(price: float) -> tuple[int, list[_Choice]]:
        choices = [layer.pick(price) for layer in layers]
        return sum(c.cost for c in choices), choices

    used, above = solve(0.0)
    if used <= cap:
        ts = [c.expand() for c in above]
    else:
        singletons = [s[0] for s in ordered if len(s) == 1]
        minimum = sum(
            min(layer.extra[t] + layer.n * sum(s[t] for s in layer.sizes) for t in singletons)
            for layer in layers
        )
        if minimum > cap:
            raise ValueError("Budget infeasible for allowed tier subsets and shard overheads")
        low, high = 0.0, 1.0 / unit
        used, feasible = solve(high)
        while used > cap:
            low, high, above = high, high * 2, feasible
            used, feasible = solve(high)
        for _ in range(48):
            if used == cap:
                break
            mid = (low + high) * 0.5
            size, trial = solve(mid)
            if size > cap:
                low, above = mid, trial
            else:
                high, used, feasible = mid, size, trial
        ts = _top_off(layers, feasible, above, cap - used, allowed)
    return ts, [max(extra[t] for t in set(row)) for row, extra in zip(ts, extras)]
