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
from typing import NamedTuple, Sequence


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
    item_index: int = -1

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
        self.options = [self._option(sub) for sub in subsets]

    def _option(self, sub: tuple[int, ...]) -> tuple[int, list[_Curve]]:
        curves = [
            _curve(self.rows[g * self.n:(g + 1) * self.n], sub, self.sizes[g], fee)
            for g, fee in enumerate(self.fees)
        ]
        return max(self.extra[t] for t in sub), curves

    def pick(self, price: float) -> _Choice:
        return self._pick(price, self.options)

    @staticmethod
    def _pick(price: float, options: list[tuple[int, list[_Curve]]]) -> _Choice:
        best = None
        for overhead, curves in options:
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


class _JointLayer(_Layer):
    """Dense costs are independent of expert tiers. Build only the curves needed at each price."""

    def __init__(self, rows, steps, rates, tiers, k, tied, ragged):
        # The cap is relative to the minimum permitted tier, even with max_rates.
        local_rates = [max(r, rates[tiers[0]]) for r in rates]
        super().__init__(rows, steps, local_rates, [0] * len(rates), [tiers], tied, ragged)
        self.k = k
        self.subsets = list(combinations(tiers, k))
        self.cache = {}
        self.arrays = None

    def pick(self, price: float) -> _Choice:
        # The unrestricted optimum often already satisfies the layer tier limit.
        choice = super().pick(price)
        if len(set(choice.expand())) <= self.k:
            return choice
        try:
            import numpy as np
        except ImportError:
            # Without NumPy, build the constrained curves once for subsequent queries.
            self.options = [self._option(sub) for sub in self.subsets]
            return super().pick(price)

        # Each smaller subset is covered by a size-k superset. Compare the
        # ragged and uniform minima separately for each tied projection group.
        if self.arrays is None:
            self.arrays = (np.asarray(self.rows).T, np.asarray(self.subsets).T, np.asarray(self.sizes))
        rows, indices, sizes = self.arrays
        scores = np.zeros(len(self.subsets))
        for g, fee in enumerate(self.fees):
            values = rows[:, g * self.n:(g + 1) * self.n] + price * sizes[g, :, None]
            minima = values[indices[0]]
            for ids in indices[1:]:
                np.minimum(minima, values[ids], out=minima)
            uniform = values.sum(axis=1)[indices].min(axis=0)
            scores += np.minimum(minima.sum(axis=1) + price * fee, uniform)
        sub = self.subsets[int(scores.argmin())]
        if sub not in self.cache:
            self.cache[sub] = self._option(sub)
        return self._pick(price, [self.cache[sub]])


def _top_off(
    layers: list[_Layer], choices: list[_Choice], above: list[_Choice],
    slack: int, allowed: set[tuple[int, ...]], items: list[list[_Choice]],
) -> list[list[int]]:
    """Take affordable whole-layer jumps, then individual upgrades with exact metadata changes."""
    jumps = []
    for i, cur in enumerate(choices):
        # Include affordable donor choices skipped by a discrete price jump.
        alternatives = [above[i]] if i < len(layers) else items[i - len(layers)]
        for alt in alternatives:
            delta, gain = alt.cost - cur.cost, cur.loss - alt.loss
            if gain > 0 and 0 < delta <= slack:
                jumps.append((-gain / delta, i, delta, alt))
    taken = set()
    for _, i, delta, alt in sorted(jumps):
        if i not in taken and delta <= slack:
            taken.add(i)
            choices[i] = alt
            slack -= delta

    out = [choice.expand() for choice in choices[:len(layers)]]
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
    ts, _ = solve_lagrangian_items(losses, mults, unit, rates, extras, subsets, cap, tie_mode, ragged)
    return ts, [max(extra[t] for t in set(row)) for row, extra in zip(ts, extras)]


def _build_lagrangian_layers(
    losses: list[list[list[float]]], mults: list[list[int]], unit: int, rates: list[int],
    extras: list[list[int]] | None, subsets: list[tuple[int, ...]], tie_mode: str, ragged: bool,
) -> tuple[list[_Layer], set[tuple[int, ...]], list[int]]:
    # Include proper subsets so unused tiers never inflate the shard overhead.
    allowed = {s for sub in subsets for k in range(1, len(sub) + 1) for s in combinations(sub, k)}
    ordered = sorted(allowed, key=lambda s: (len(s), s))
    singletons = [s[0] for s in ordered if len(s) == 1]
    layers: list[_Layer] = []
    for i, (rows, ms) in enumerate(zip(losses, mults)):
        steps = [m * unit for m in ms]
        if extras is None:
            layers.append(_JointLayer(rows, steps, rates, tuple(singletons), len(ordered[-1]),
                                      tie_mode == "gud", ragged))
        else:
            layers.append(_Layer(rows, steps, rates, extras[i], ordered, tie_mode == "gud", ragged))
    return layers, allowed, singletons


def _min_layer_cost(layers: list[_Layer], singletons: list[int]) -> int:
    return sum(
        min(layer.extra[t] + layer.n * sum(s[t] for s in layer.sizes) for t in singletons)
        for layer in layers
    )


def _solve_fixed_cap(
    layers: list[_Layer], options: list[list[_Choice]], allowed: set[tuple[int, ...]],
    singletons: list[int], cap: int, unit: int,
) -> tuple[list[list[int]], list[_Choice]]:
    def solve(price: float) -> tuple[int, list[_Choice]]:
        choices = [layer.pick(price) for layer in layers]
        choices.extend(min(opts, key=lambda c: (c.loss + price * c.cost, c.cost)) for opts in options)
        return sum(c.cost for c in choices), choices

    used, above = solve(0.0)
    if used <= cap:
        return [c.expand() for c in above[:len(layers)]], above
    minimum = _min_layer_cost(layers, singletons) + sum(min(c.cost for c in opts) for opts in options)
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
    ts = _top_off(layers, feasible, above, cap - used, allowed, options)
    return ts, feasible


def solve_lagrangian_items(
    losses: list[list[list[float]]], mults: list[list[int]], unit: int, rates: list[int],
    extras: list[list[int]] | None, subsets: list[tuple[int, ...]], cap: int, tie_mode: str, ragged: bool,
    items: Sequence[list[tuple[int, float]]] = (),
) -> tuple[list[list[int]], list[int]]:
    """Return expert assignments and independent (bytes, loss) item selections.

    With independent donors (extras=None), subsets cover all combinations up to k.
    """
    layers, allowed, singletons = _build_lagrangian_layers(
        losses, mults, unit, rates, extras, subsets, tie_mode, ragged,
    )
    options = [[_Choice(cost, loss, [], t) for t, (cost, loss) in enumerate(item)] for item in items]
    ts, feasible = _solve_fixed_cap(layers, options, allowed, singletons, cap, unit)
    return ts, [c.item_index for c in feasible[len(layers):]]


def solve_lagrangian_joint_aux(
    losses: list[list[list[float]]], mults: list[list[int]], unit: int, rates: list[int],
    subsets: list[tuple[int, ...]], cap: int, tie_mode: str, ragged: bool,
    dense_items: Sequence[list[tuple[int, float]]], aux_item: Sequence[tuple[int, float]],
) -> tuple[list[list[int]], list[int], int]:
    """Solve joint dense/MoE/aux selection by fixing feasible aux pairs over shared layer curves."""
    layers, allowed, singletons = _build_lagrangian_layers(
        losses, mults, unit, rates, None, subsets, tie_mode, ragged,
    )
    dense_options = [[_Choice(cost, loss, [], t) for t, (cost, loss) in enumerate(item)] for item in dense_items]
    min_core = _min_layer_cost(layers, singletons) + sum(min(c.cost for c in opts) for opts in dense_options)
    feasible_aux = sorted(
        ((i, cost, loss) for i, (cost, loss) in enumerate(aux_item) if cost + min_core <= cap),
        key=lambda row: (row[1], row[2], row[0]),
    )
    if not feasible_aux:
        raise ValueError("Budget infeasible for allowed tier subsets and shard overheads")

    best: tuple[float, int, int, list[list[int]], list[int]] | None = None
    if len(feasible_aux) <= 24:
        candidates = feasible_aux
    else:
        aux_opts = [_Choice(cost, loss, [], i) for i, cost, loss in feasible_aux]
        joint_ts, joint_choices = _solve_fixed_cap(
            layers, [*dense_options, aux_opts], allowed, singletons, cap, unit,
        )
        anchor_idx = joint_choices[-1].item_index
        anchor_pos = next(pos for pos, (i, _, _) in enumerate(feasible_aux) if i == anchor_idx)
        lo, hi = max(0, anchor_pos - 4), min(len(feasible_aux), anchor_pos + 5)
        idxs = sorted({0, len(feasible_aux) - 1, *range(lo, hi)})
        candidates = [feasible_aux[pos] for pos in idxs]
        j_picks = [c.item_index for c in joint_choices[len(layers):-1]]
        j_loss = aux_item[anchor_idx][1] + sum(item[p][1] for item, p in zip(dense_items, j_picks))
        j_loss += sum(row[t] for rows, ts_l in zip(losses, joint_ts) for row, t in zip(rows, ts_l))
        best = (j_loss, sum(len(set(ts_l)) for ts_l in joint_ts), anchor_idx, joint_ts, j_picks)

    for aux_idx, aux_cost, aux_loss in candidates:
        ts, choices = _solve_fixed_cap(layers, dense_options, allowed, singletons, cap - aux_cost, unit)
        picks = [c.item_index for c in choices[len(layers):]]
        tot_loss = aux_loss + sum(item[p][1] for item, p in zip(dense_items, picks))
        tot_loss += sum(row[t] for rows, ts_l in zip(losses, ts) for row, t in zip(rows, ts_l))
        lay_bk = sum(len(set(ts_l)) for ts_l in ts)
        if (
            best is None
            or tot_loss < best[0] - 1e-12
            or (abs(tot_loss - best[0]) <= 1e-12 and (lay_bk, aux_idx) < (best[1], best[2]))
        ):
            best = (tot_loss, lay_bk, aux_idx, ts, picks)
    assert best is not None
    return best[3], best[4], best[2]
