# SPDX-License-Identifier: Apache-2.0
"""Deterministic paired-document bootstrap, arm CIs, sign test, and `compare_reports` (stdlib-only)."""
from __future__ import annotations

import datetime as dt
import math
import random
from typing import Any

from .constants import (
    DEFAULT_BOOTSTRAP,
    DEFAULT_MIN_DOCS,
    DEFAULT_SEED,
    SCHEMA_COMPARE,
    _METRIC_SPECS,
)


def _quantile_sorted(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _median_list(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return _quantile_sorted(sorted(vals), 0.5)


def exact_binomial_sign_test_p(wins_a: int, wins_b: int) -> float:
    """Exact two-sided binomial sign-test p-value (H0: p=0.5) computed safely in log space."""
    n = int(wins_a) + int(wins_b)
    if n <= 0:
        return 1.0
    k = min(int(wins_a), int(wins_b))
    log2 = math.log(2.0)
    lgamma_n1 = math.lgamma(n + 1)
    log_terms: list[float] = []
    for i in range(k + 1):
        log_p = lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2
        log_terms.append(log_p)
    m = max(log_terms)
    tail = math.exp(m) * math.fsum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def bootstrap_arm_ci(
    doc_stats: list[dict[str, Any]],
    *,
    metric_sum_key: str = "sum_kl",
    denom_key: str = "tokens",
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Deterministic document-level token-weighted ratio bootstrap 95% CI (pure Python stdlib)."""
    if not doc_stats:
        raise ValueError("doc_stats must be non-empty.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1.")

    denoms = [int(d[denom_key]) for d in doc_stats]
    sums = [float(d[metric_sum_key]) for d in doc_stats]
    n_docs = len(doc_stats)
    tot_denom = sum(denoms)
    point = (math.fsum(sums) / tot_denom) if tot_denom > 0 else 0.0
    doc_means = [s / dn for s, dn in zip(sums, denoms) if dn > 0]
    median_doc = _median_list(doc_means)

    rng = random.Random(seed)
    randrange = rng.randrange
    b_list: list[float] = []
    for _ in range(n_bootstrap):
        sd = 0
        ss = 0.0
        for _j in range(n_docs):
            i = randrange(n_docs)
            sd += denoms[i]
            ss += sums[i]
        b_list.append((ss / sd) if sd > 0 else 0.0)

    b_list.sort()
    mean_b = math.fsum(b_list) / n_bootstrap
    var_b = math.fsum((x - mean_b) ** 2 for x in b_list) / max(n_bootstrap - 1, 1)
    se = math.sqrt(max(var_b, 0.0))
    ci_lo = _quantile_sorted(b_list, 0.025)
    ci_hi = _quantile_sorted(b_list, 0.975)

    return {
        "n_docs": n_docs,
        "scored_tokens": tot_denom,
        "point": point,
        "median_doc": median_doc,
        "bootstrap_se": se,
        "ci95": [ci_lo, ci_hi],
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def paired_doc_bootstrap(
    arm_a_docs: list[dict[str, Any]],
    arm_b_docs: list[dict[str, Any]],
    *,
    metric_sum_key: str = "sum_kl",
    denom_key: str = "tokens",
    lower_is_better: bool = True,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    min_docs: int = DEFAULT_MIN_DOCS,
) -> dict[str, Any]:
    """Deterministic paired-document bootstrap comparing `arm_a - arm_b` on matched `doc_id`s.

    Pure Python 3.9+ stdlib so results are bit-for-bit identical with or without NumPy/Torch.
    Fails closed on duplicate `doc_id`s, mismatched `doc_id` sets, or mismatched per-doc
    denominators. Returns verdict `"INSUFFICIENT_DOCUMENTS"` whenever `n_paired_docs < min_docs`.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1.")
    if int(min_docs) < 1:
        raise ValueError("min_docs must be >= 1.")
    min_docs_i = int(min_docs)

    map_a: dict[str, dict[str, Any]] = {}
    for d in arm_a_docs:
        did = str(d["doc_id"])
        if did in map_a:
            raise ValueError(f"Duplicate doc_id {did!r} in arm_a.")
        map_a[did] = d

    map_b: dict[str, dict[str, Any]] = {}
    for d in arm_b_docs:
        did = str(d["doc_id"])
        if did in map_b:
            raise ValueError(f"Duplicate doc_id {did!r} in arm_b.")
        map_b[did] = d

    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)
        raise ValueError(
            f"Mismatched doc_id sets between arm_a ({len(keys_a)} docs) and arm_b ({len(keys_b)} docs): "
            f"only_in_arm_a={only_a[:5]} ({len(only_a)}), only_in_arm_b={only_b[:5]} ({len(only_b)})."
        )
    shared = sorted(keys_a)
    if not shared:
        raise ValueError("No documents present in arm_a / arm_b.")

    denoms: list[int] = []
    sums_a: list[float] = []
    sums_b: list[float] = []
    doc_a_means: list[float] = []
    doc_b_means: list[float] = []
    doc_deltas: list[float] = []
    wins_a = 0
    wins_b = 0

    for did in shared:
        da = map_a[did]
        db = map_b[did]
        ta = int(da[denom_key])
        tb = int(db[denom_key])
        if ta != tb:
            raise ValueError(f"{denom_key} mismatch on {did}: arm_a={ta} vs arm_b={tb}")
        sa = float(da[metric_sum_key])
        sb = float(db[metric_sum_key])
        denoms.append(ta)
        sums_a.append(sa)
        sums_b.append(sb)
        if ta > 0:
            ma = sa / ta
            mb = sb / ta
            doc_a_means.append(ma)
            doc_b_means.append(mb)
            doc_deltas.append(ma - mb)
            if lower_is_better:
                if ma < mb:
                    wins_a += 1
                elif mb < ma:
                    wins_b += 1
            else:
                if ma > mb:
                    wins_a += 1
                elif mb > ma:
                    wins_b += 1

    n_docs = len(shared)
    tot_denom = sum(denoms)
    mean_a = (math.fsum(sums_a) / tot_denom) if tot_denom > 0 else 0.0
    mean_b = (math.fsum(sums_b) / tot_denom) if tot_denom > 0 else 0.0
    delta = mean_a - mean_b

    diffs = [sa - sb for sa, sb in zip(sums_a, sums_b)]
    rng = random.Random(seed)
    randrange = rng.randrange
    d_list: list[float] = []
    n_le = 0
    n_ge = 0
    for _ in range(n_bootstrap):
        sd = 0
        sdiff = 0.0
        for _j in range(n_docs):
            i = randrange(n_docs)
            sd += denoms[i]
            sdiff += diffs[i]
        val = (sdiff / sd) if sd > 0 else 0.0
        d_list.append(val)
        if val <= 0.0:
            n_le += 1
        if val >= 0.0:
            n_ge += 1

    d_list.sort()
    mean_d = math.fsum(d_list) / n_bootstrap
    var_d = math.fsum((x - mean_d) ** 2 for x in d_list) / max(n_bootstrap - 1, 1)
    se = math.sqrt(max(var_d, 0.0))
    ci_lo = _quantile_sorted(d_list, 0.025)
    ci_hi = _quantile_sorted(d_list, 0.975)

    if se > 0.0:
        z_score = delta / se
    elif delta == 0.0:
        z_score = 0.0
    else:
        z_score = math.copysign(float("inf"), delta)

    p_normal = math.erfc(abs(z_score) / math.sqrt(2.0)) if math.isfinite(z_score) else 0.0
    p_boot = min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (n_bootstrap + 1.0))

    ci_excludes_zero = (ci_lo > 0.0) or (ci_hi < 0.0)
    if n_docs < min_docs_i:
        status = "INSUFFICIENT_DOCUMENTS"
    elif ci_excludes_zero and p_boot < 0.01:
        status = "SIGNIFICANT_SEPARATION"
    elif ci_excludes_zero and p_boot < 0.05:
        status = "MARGINAL_SEPARATION"
    else:
        status = "STATISTICAL_TIE"

    winner = "NONE" if status == "INSUFFICIENT_DOCUMENTS" else "TIE"
    if status in ("SIGNIFICANT_SEPARATION", "MARGINAL_SEPARATION"):
        if lower_is_better:
            winner = "arm_a" if delta < 0.0 else "arm_b"
        else:
            winner = "arm_a" if delta > 0.0 else "arm_b"

    n_scored_docs = len(doc_deltas)
    ties = max(n_scored_docs - wins_a - wins_b, 0)
    sign_p = exact_binomial_sign_test_p(wins_a, wins_b)

    return {
        "metric_sum_key": metric_sum_key,
        "denom_key": denom_key,
        "lower_is_better": lower_is_better,
        "n_paired_docs": n_docs,
        "min_docs": min_docs_i,
        "scored_tokens": tot_denom,
        "arm_a_mean": mean_a,
        "arm_b_mean": mean_b,
        "delta_a_minus_b": delta,
        "arm_a_median_doc": _median_list(doc_a_means),
        "arm_b_median_doc": _median_list(doc_b_means),
        "median_doc_delta_a_minus_b": _median_list(doc_deltas),
        "ratio_a_over_b": (mean_a / mean_b) if mean_b > 0.0 else None,
        "ratio_b_over_a": (mean_b / mean_a) if mean_a > 0.0 else None,
        "paired_se": se,
        "ci95": [ci_lo, ci_hi],
        "z_score": z_score if math.isfinite(z_score) else None,
        "p_value_bootstrap": p_boot,
        "p_value_normal": p_normal,
        "status": status,
        "winner": winner,
        "arm_a_doc_wins": wins_a,
        "arm_b_doc_wins": wins_b,
        "doc_ties": ties,
        "arm_a_doc_win_pct": (100.0 * wins_a / n_scored_docs) if n_scored_docs else 0.0,
        "arm_b_doc_win_pct": (100.0 * wins_b / n_scored_docs) if n_scored_docs else 0.0,
        "sign_test_p_value": sign_p,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def _extract_tracks(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize single-track or multi-track eval report into `{track_name: track_obj}`."""
    if report.get("schema_version") == "utq.eval_summary.v1" or report.get("doc_stats_omitted"):
        raise ValueError(
            "Input is a compact utq.eval_summary.v1 stdout summary without per-document 'doc_stats'; "
            "re-run 'utq eval --output-json <file>' to produce a full utq.eval_report.v1 report for 'utq compare'."
        )
    if isinstance(report.get("tracks"), dict) and report["tracks"]:
        return {str(k): v for k, v in report["tracks"].items() if isinstance(v, dict)}
    if isinstance(report.get("doc_stats"), list):
        tname = str(report.get("track") or "default")
        return {tname: report}
    raise ValueError(
        "Report JSON is missing per-document 'doc_stats' (or 'tracks' dict) required for paired comparison; "
        "produce full reports with 'utq eval --output-json <file>'."
    )


def _docs_have_keys(docs: list[dict[str, Any]], keys: tuple[str, ...]) -> bool:
    return bool(docs) and all(all(k in d for k in keys) for d in docs)


def _report_vision(report: dict, *, check_identity: bool) -> dict:
    identity = report.get("evaluation_identity")
    bound = identity.get("vision_quantization") if isinstance(identity, dict) else None
    vision = report.get("vision_quantization")
    if vision is None:
        vision = bound
    if check_identity and bound is not None and vision != bound:
        raise ValueError("Contradictory vision_quantization and evaluation_identity")
    if vision is None:
        return {"vision_quantized": False}  # Earlier reports predate visual quantization.
    if not isinstance(vision, dict) or not isinstance(vision.get("vision_quantized"), bool):
        raise ValueError("Invalid vision_quantization in evaluation report")
    if check_identity:
        scope = "text_only_vision_untested" if vision["vision_quantized"] else "text_only"
        for source in (report, identity, vision):
            if isinstance(source, dict) and source.get("eval_scope", scope) != scope:
                raise ValueError("Contradictory eval_scope and vision_quantization")
    return vision


def compare_reports(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    *,
    metric: str = "forward_kl",
    track: str | None = None,
    by_domain: bool = True,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    min_docs: int = DEFAULT_MIN_DOCS,
    allow_panel_mismatch: bool = False,
    allow_teacher_mismatch: bool = False,
    allow_vision_mismatch: bool = False,
) -> dict[str, Any]:
    """Compare two `utq.eval_report.v1` JSON reports with deterministic paired-document bootstrap."""
    if metric not in _METRIC_SPECS:
        raise ValueError(f"Unsupported metric {metric!r}; choose from {sorted(_METRIC_SPECS)}")
    if int(min_docs) < 1:
        raise ValueError("min_docs must be >= 1.")
    min_docs_i = int(min_docs)

    tracks_a = _extract_tracks(report_a)
    tracks_b = _extract_tracks(report_b)

    if track is not None:
        if track not in tracks_a or track not in tracks_b:
            raise ValueError(
                f"Track {track!r} not present in both reports "
                f"(arm_a={sorted(tracks_a)}, arm_b={sorted(tracks_b)})."
            )
        selected_tracks = [track]
    else:
        shared_tracks = [t for t in tracks_a if t in tracks_b]
        if not shared_tracks:
            if len(tracks_a) == 1 and len(tracks_b) == 1:
                selected_tracks = [next(iter(tracks_a))]
                tracks_b = {selected_tracks[0]: next(iter(tracks_b.values()))}
            else:
                raise ValueError(
                    f"No shared tracks between arm_a ({sorted(tracks_a)}) and arm_b ({sorted(tracks_b)})."
                )
        else:
            selected_tracks = shared_tracks

    arm_a_name = str(report_a.get("arm_name") or "arm_a")
    arm_b_name = str(report_b.get("arm_name") or "arm_b")
    spec = _METRIC_SPECS[metric]

    va, vb = (_report_vision(r, check_identity=not allow_teacher_mismatch) for r in (report_a, report_b))
    keys = ("vision_tensor_count", "vision_params", "vision_bpw_x2_set", "vision_avg_bpw")
    mismatch = va["vision_quantized"] != vb["vision_quantized"] or (
        va["vision_quantized"] and any(va.get(k) != vb.get(k) for k in keys)
    )
    if mismatch and not (allow_vision_mismatch or allow_teacher_mismatch):
        raise ValueError(
            "Vision quantization differs. Text-only KL/PPL does not evaluate quantized vision weights, "
            "and the footprints are not directly comparable. Pass --allow-vision-mismatch to compare anyway."
        )
    if not allow_teacher_mismatch:
        from ._identity import validate_eval_identity_compat

        validate_eval_identity_compat(report_a, report_b, selected_tracks, tracks_a, tracks_b)

    track_results: dict[str, Any] = {}
    for tname in selected_tracks:
        ta = tracks_a[tname]
        tb = tracks_b[tname]
        sha_a = str(ta.get("panel_sha256") or "").strip()
        sha_b = str(tb.get("panel_sha256") or "").strip()
        if not allow_panel_mismatch:
            if not sha_a or not sha_b:
                raise ValueError(
                    f"Refusing to compare track {tname!r}: panel_sha256 is required on both reports "
                    f"(arm_a={sha_a or None!r}, arm_b={sha_b or None!r}; pass --allow-panel-mismatch to override)."
                )
            if sha_a != sha_b:
                raise ValueError(
                    f"Refusing to compare track {tname!r} with mismatched panel_sha256: {sha_a} != {sha_b} "
                    "(pass --allow-panel-mismatch to override)."
                )

        if not isinstance(ta.get("doc_stats"), list) or not isinstance(tb.get("doc_stats"), list):
            raise ValueError(
                f"Track {tname!r} is missing per-document 'doc_stats' required for paired comparison; "
                "re-run 'utq eval --output-json <file>' instead of redirecting compact '--json' stdout."
            )
        docs_a = list(ta["doc_stats"])
        docs_b = list(tb["doc_stats"])

        primary = paired_doc_bootstrap(
            docs_a,
            docs_b,
            metric_sum_key=spec["sum_key"],
            denom_key=spec["denom_key"],
            lower_is_better=bool(spec["lower_is_better"]),
            n_bootstrap=n_bootstrap,
            seed=seed,
            min_docs=min_docs_i,
        )
        ci_a = bootstrap_arm_ci(
            docs_a,
            metric_sum_key=spec["sum_key"],
            denom_key=spec["denom_key"],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        ci_b = bootstrap_arm_ci(
            docs_b,
            metric_sum_key=spec["sum_key"],
            denom_key=spec["denom_key"],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

        secondary: dict[str, Any] = {}
        for mname, mspec in _METRIC_SPECS.items():
            if mname == metric:
                continue
            req_keys = (mspec["sum_key"], mspec["denom_key"])
            if _docs_have_keys(docs_a, req_keys) and _docs_have_keys(docs_b, req_keys):
                secondary[mname] = paired_doc_bootstrap(
                    docs_a,
                    docs_b,
                    metric_sum_key=mspec["sum_key"],
                    denom_key=mspec["denom_key"],
                    lower_is_better=bool(mspec["lower_is_better"]),
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                    min_docs=min_docs_i,
                )

        domain_results: dict[str, Any] = {}
        if by_domain:
            doms_a = {str(d.get("domain", "default")) for d in docs_a}
            doms_b = {str(d.get("domain", "default")) for d in docs_b}
            if doms_a != doms_b:
                raise ValueError(
                    f"Mismatched domain sets in track {tname!r}: arm_a={sorted(doms_a)} vs arm_b={sorted(doms_b)}."
                )
            shared_doms = sorted(doms_a)
            if len(shared_doms) > 1:
                for dom in shared_doms:
                    da_dom = [d for d in docs_a if str(d.get("domain", "default")) == dom]
                    db_dom = [d for d in docs_b if str(d.get("domain", "default")) == dom]
                    domain_results[dom] = paired_doc_bootstrap(
                        da_dom,
                        db_dom,
                        metric_sum_key=spec["sum_key"],
                        denom_key=spec["denom_key"],
                        lower_is_better=bool(spec["lower_is_better"]),
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        min_docs=min_docs_i,
                    )

        sum_a = ta.get("summary") or {}
        sum_b = tb.get("summary") or {}
        fp_a = report_a.get("footprint") or ta.get("footprint") or {}
        fp_b = report_b.get("footprint") or tb.get("footprint") or {}

        track_results[tname] = {
            "track": tname,
            "panel_sha256": sha_a or sha_b or None,
            "metric": metric,
            "metric_label": spec["label"],
            "arm_a": {
                "arm_name": arm_a_name,
                "engine_kind": report_a.get("engine_kind") or ta.get("engine_kind"),
                "disk_total_gib": fp_a.get("disk_total_gib"),
                "peak_vram_gib": fp_a.get("peak_vram_gib"),
                "mean": ci_a["point"],
                "median_doc": ci_a["median_doc"],
                "ci95": ci_a["ci95"],
                "bootstrap_se": ci_a["bootstrap_se"],
                "top1_pct": sum_a.get("top1_pct"),
                "confident_flip_pct": sum_a.get("confident_flip_pct"),
                "student_ppl": sum_a.get("student_ppl"),
                "delta_ppl": sum_a.get("delta_ppl"),
                "neg_kl_token_count": sum_a.get("neg_kl_token_count"),
            },
            "arm_b": {
                "arm_name": arm_b_name,
                "engine_kind": report_b.get("engine_kind") or tb.get("engine_kind"),
                "disk_total_gib": fp_b.get("disk_total_gib"),
                "peak_vram_gib": fp_b.get("peak_vram_gib"),
                "mean": ci_b["point"],
                "median_doc": ci_b["median_doc"],
                "ci95": ci_b["ci95"],
                "bootstrap_se": ci_b["bootstrap_se"],
                "top1_pct": sum_b.get("top1_pct"),
                "confident_flip_pct": sum_b.get("confident_flip_pct"),
                "student_ppl": sum_b.get("student_ppl"),
                "delta_ppl": sum_b.get("delta_ppl"),
                "neg_kl_token_count": sum_b.get("neg_kl_token_count"),
            },
            "paired": primary,
            "secondary_metrics": secondary,
            "by_domain": domain_results,
        }

    out: dict[str, Any] = {
        "schema": SCHEMA_COMPARE,
        "vision_quantization": {"arm_a": va, "arm_b": vb, "mismatch": mismatch},
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm_a_name": arm_a_name,
        "arm_b_name": arm_b_name,
        "metric": metric,
        "min_docs": min_docs_i,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "tracks": track_results,
    }
    if len(selected_tracks) == 1:
        sole = track_results[selected_tracks[0]]
        out["track"] = selected_tracks[0]
        out["panel_sha256"] = sole["panel_sha256"]
        out["arm_a"] = sole["arm_a"]
        out["arm_b"] = sole["arm_b"]
        out["paired"] = sole["paired"]
        out["secondary_metrics"] = sole["secondary_metrics"]
        out["by_domain"] = sole["by_domain"]
    return out


__all__ = [
    "_docs_have_keys",
    "_extract_tracks",
    "_median_list",
    "_quantile_sorted",
    "bootstrap_arm_ci",
    "compare_reports",
    "exact_binomial_sign_test_p",
    "paired_doc_bootstrap",
]
