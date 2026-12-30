# SPDX-License-Identifier: Apache-2.0
"""Deterministic carrier selection and paired, domain-balanced coordinate search."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, variance
from typing import Callable

from . import _defaults


def schedule(n_layers: int) -> tuple[dict, dict[str, list[dict]]]:
    weights = dict(zip(_defaults.ROLES, _defaults.ROLE_WEIGHTS))
    early = _defaults.protected_count("auto", n_layers)
    initial = dict(tie_mode="gu", role_weights=weights, traffic_power=_defaults.TRAFFIC_POWER,
                   rare_prior=_defaults.RARE_PRIOR, protect_early_layers=early, max_k=_defaults.MAX_K)
    if not n_layers:
        return {}, {}
    return initial, {
        "roles": [
            dict(tie_mode="gud", role_weights=weights),
            dict(tie_mode="gu", role_weights=_defaults.parse_weights("0.30,0.34,0.36")),
            dict(tie_mode="gu", role_weights=weights),
            dict(tie_mode="gu", role_weights=_defaults.parse_weights("0.26,0.30,0.44")),
        ],
        "traffic": [dict(traffic_power=p, rare_prior=r) for p, r in ((0.5, .05), (.7, .1), (.85, .15), (1., .2))],
        "protection": [dict(protect_early_layers=n) for n in sorted({0, early // 2, early, min(early + 2, n_layers)})],
        "tiers": [dict(max_k=k) for k in (2, 3)],
    }


def summarize(per_doc: dict[str, float], domains: dict[str, str]) -> dict:
    if not per_doc or per_doc.keys() != domains.keys() or not all(map(math.isfinite, per_doc.values())):
        raise ValueError("Missing or non-finite validation KL scores")
    grouped: dict[str, list[float]] = {}
    for key, score in per_doc.items():
        grouped.setdefault(domains[key], []).append(score)
    by_domain = {k: mean(v) for k, v in sorted(grouped.items())}
    return dict(macro_kl=mean(by_domain.values()), by_domain=by_domain, per_doc=per_doc, doc_domains=domains)


def paired_macro_delta_and_se(candidate: dict, incumbent: dict) -> tuple[float, float]:
    """Give every domain equal weight and pair documents before estimating variance."""
    domains = incumbent["doc_domains"]
    if not domains or candidate["doc_domains"] != domains or any(
        r["per_doc"].keys() != domains.keys() for r in (candidate, incumbent)
    ):
        raise ValueError("Paired comparisons require identical documents and domains")
    groups: dict[str, list[float]] = {}
    for doc, domain in sorted(domains.items()):
        groups.setdefault(domain, []).append(candidate["per_doc"][doc] - incumbent["per_doc"][doc])
    delta = mean(mean(v) for v in groups.values())
    se = math.sqrt(sum(variance(v) / len(v) for v in groups.values() if len(v) > 1)) / len(groups)
    return delta, se


def _scored_on(group: tuple[int, ...]) -> dict:
    row = {"scored_gpu": group[0]}
    if len(group) > 1:
        row["scored_gpus"] = list(group)
    return row


def search(
    carriers: list[dict], n_layers: int, evaluate: Callable, *,
    gpus: tuple[int, ...] | tuple[tuple[int, ...], ...],
    min_delta_nats: float, se_mult: float,
) -> tuple[dict, list[dict]]:
    """Each GPU group owns a serial queue. Reduce results in candidate order, independent of timing."""
    groups = tuple((g,) if isinstance(g, int) else g for g in gpus)

    def score(carrier, params, group):
        return evaluate(carrier, params, group[0] if len(group) == 1 else group)

    initial, steps = schedule(n_layers)
    history = []

    def batch(stage, candidates, incumbent=None):
        todo = [
            (j, carrier, params)
            for j, (carrier, params) in enumerate(candidates)
            if incumbent is None or params != incumbent["params"]
        ]
        if not todo:
            return []
        queues = [[] for _ in groups]
        results: list[dict | None] = [None] * len(candidates)
        for pos, (j, carrier, params) in enumerate(todo):
            queues[pos % len(groups)].append((j, carrier, params))

        def run(slot):
            group = groups[slot]
            for j, carrier, params in queues[slot]:
                result = score(carrier, params, group)
                results[j] = dict(result, stage=stage, tag=f"{stage}_{j:03d}", carrier=carrier, params=params,
                                  duplicate=False, **_scored_on(group))

        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            list(pool.map(run, range(len(groups))))
        emitted = [r for r in results if r is not None]
        history.extend(emitted)
        return sorted((r for r in emitted if r["ok"]), key=lambda r: (r["macro_kl"], r["vram_gib"], r["tag"]))

    feasible = batch("carriers", [(c, initial) for c in carriers])
    if not feasible:
        raise ValueError("No feasible candidate: " + "; ".join(r["reason"] for r in history))
    best = feasible[0]
    if len(groups) > 1:
        slot = next(i for i, group in enumerate(groups) if group[0] == best["scored_gpu"])
        other = groups[(slot + 1) % len(groups)]
        check = score(best["carrier"], best["params"], other)
        if not check["ok"] or abs(check["macro_kl"] - best["macro_kl"]) > 1e-6:
            raise RuntimeError("Cross-GPU incumbent failed the KL determinism check")
        history.append(dict(check, stage="determinism", tag="determinism_000", carrier=best["carrier"],
                            params=best["params"], duplicate=True, accepted=False, **_scored_on(other)))
    for stage, variants in steps.items():
        rows = batch(stage, [(best["carrier"], {**best["params"], **v}) for v in variants], best)
        incumbent = best
        for row in rows:
            delta, se = paired_macro_delta_and_se(row, incumbent)
            row.update(delta_vs_inc=delta, paired_se=se,
                       accepted=best is incumbent and delta < -max(min_delta_nats, se_mult * se))
            if row["accepted"]:
                best = row
    return best, history
