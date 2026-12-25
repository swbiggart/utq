# SPDX-License-Identifier: Apache-2.0
"""Fail-closed 3-way anti-overfitting PV-Tuning promotion gate (`fast_core` + blind `xood` + `wt2`)."""
from __future__ import annotations

import json
import math
import pathlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import PVGateConfig

_GATE_REL_EPS = 1e-12


@dataclass
class SplitGateResult:
    """Per-split baseline vs candidate comparison telemetry."""

    split: str
    metric: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    rel_improvement: float | None
    min_rel_improvement: float
    passed: bool
    reason: str | None = None
    by_domain_deltas: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PVGateReport:
    """Structured fail-closed report produced by `evaluate_pv_gate`."""

    passed: bool
    decision: str
    corpus_manifest_ok: bool
    zero_overlap_verified: bool
    corpus_sha256: str | None
    min_rel_improvement: float
    required_eval_splits: tuple[str, ...]
    splits: dict[str, dict[str, Any]]
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "cmd": "evaluate-pv-gate",
            "passed": self.passed,
            "decision": self.decision,
            "corpus_manifest_ok": self.corpus_manifest_ok,
            "zero_overlap_verified": self.zero_overlap_verified,
            "corpus_sha256": self.corpus_sha256,
            "min_rel_improvement": self.min_rel_improvement,
            "required_eval_splits": list(self.required_eval_splits),
            "splits": self.splits,
            "reasons": list(self.reasons),
        }


PvGateReport = PVGateReport


def _load_json_doc(src: str | pathlib.Path | Mapping[str, Any], *, label: str) -> Mapping[str, Any]:
    if isinstance(src, Mapping):
        return src
    p = pathlib.Path(src)
    if not p.is_file():
        raise FileNotFoundError(f"{label} file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} JSON root must be an object, got {type(raw).__name__}")
    return raw


def _validate_finite_metric(name: str, value: Any, *, require_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__} ({value!r})")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (non-NaN, non-Inf), got {value!r}")
    if require_positive and v <= 0.0:
        raise ValueError(f"{name} must be strictly positive (> 0), got {v!r}")
    if not require_positive and v < 0.0:
        raise ValueError(f"{name} must be non-negative (>= 0), got {v!r}")
    return v


def _extract_eval_kl_domains_and_key(
    doc: Mapping[str, Any], *, split_name: str, ple_mode: str | None = None
) -> tuple[str, float, dict[str, float], str]:
    """Extract `(metric_name, scalar_value, by_domain_kl, source_key)` without cross-track fallback."""
    if not isinstance(doc, Mapping):
        raise ValueError(f"Eval JSON for {split_name!r} must be an object")

    def _extract_by_domain(container: Mapping[str, Any]) -> dict[str, float]:
        bd = container.get("by_domain")
        if not isinstance(bd, Mapping):
            return {}
        out: dict[str, float] = {}
        for dk, dv in bd.items():
            if isinstance(dv, Mapping):
                for mk in ("mean_kl", "kl", "forward_kl", "kl_mean"):
                    if mk in dv and dv[mk] is not None:
                        out[str(dk)] = _validate_finite_metric(f"{split_name}.by_domain[{dk!r}].{mk}", dv[mk])
                        break
            elif isinstance(dv, (int, float)) and not isinstance(dv, bool):
                out[str(dk)] = _validate_finite_metric(f"{split_name}.by_domain[{dk!r}]", dv)
        return out

    def _pick(m: Mapping[str, Any], *, allow_ppl: bool) -> tuple[str, float] | None:
        for k in ("mean_kl", "kl", "forward_kl", "kl_mean"):
            if k in m and m[k] is not None:
                return "mean_kl", _validate_finite_metric(f"{split_name}.{k}", m[k])
        if allow_ppl:
            for k in ("student_ppl", "wt2_ppl", "wikitext2_ppl", "ppl", "wt2"):
                if k in m and m[k] is not None:
                    return "ppl", _validate_finite_metric(f"{split_name}.{k}", m[k], require_positive=True)
        return None

    low_split = split_name.lower()
    is_wt2 = low_split in ("wt2", "dec20_wt2", "wikitext2")
    tracks = doc.get("tracks")
    if isinstance(tracks, Mapping) and tracks:
        aliases: list[str] = [split_name]
        if is_wt2:
            aliases.extend(a for a in ("wt2", "dec20_wt2", "wikitext2") if a not in aliases)
        elif low_split in ("dec20_panel", "panel"):
            aliases.extend(a for a in ("dec20_panel", "panel") if a not in aliases)
        for tk in aliases:
            tr = tracks.get(tk)
            if not isinstance(tr, Mapping):
                continue
            if (r1 := _pick(tr, allow_ppl=is_wt2)) is not None:
                return r1[0], r1[1], _extract_by_domain(tr), f"tracks:{tk}"
            if isinstance(tr.get("summary"), Mapping) and (r2 := _pick(tr["summary"], allow_ppl=is_wt2)) is not None:
                return r2[0], r2[1], _extract_by_domain(tr["summary"]), f"tracks:{tk}"
        if not is_wt2 and set(tracks.keys()) == {"panel"} and isinstance(tracks.get("panel"), Mapping):
            tr_p = tracks["panel"]
            if (r1 := _pick(tr_p, allow_ppl=False)) is not None:
                return r1[0], r1[1], _extract_by_domain(tr_p), "tracks:panel"
            if isinstance(tr_p.get("summary"), Mapping) and (r2 := _pick(tr_p["summary"], allow_ppl=False)) is not None:
                return r2[0], r2[1], _extract_by_domain(tr_p["summary"]), "tracks:panel"
        raise ValueError(f"Split {split_name!r} missing from eval tracks={sorted(tracks.keys())}")

    modes = doc.get("modes")
    if isinstance(modes, Mapping) and modes:
        if ple_mode:
            if ple_mode not in modes:
                raise ValueError(f"Requested ple_mode={ple_mode!r} missing from eval modes={sorted(modes.keys())}")
            order = [ple_mode]
        else:
            order = [m for m in ("deployed_nf4_ple", "bf16ple_control") if m in modes]
            if not order and len(modes) == 1:
                order = [str(next(iter(modes.keys())))]
        for mk in order:
            sub = modes.get(mk)
            if not isinstance(sub, Mapping):
                continue
            if (r1 := _pick(sub, allow_ppl=is_wt2)) is not None:
                return r1[0], r1[1], _extract_by_domain(sub), f"modes:{mk}"
            if isinstance(sub.get("summary"), Mapping) and (r2 := _pick(sub["summary"], allow_ppl=is_wt2)) is not None:
                return r2[0], r2[1], _extract_by_domain(sub["summary"]), f"modes:{mk}"
        raise ValueError(f"Could not extract matching mode metric for split={split_name!r} from modes={sorted(modes.keys())}")

    if (direct := _pick(doc, allow_ppl=is_wt2)) is not None:
        return direct[0], direct[1], _extract_by_domain(doc), "direct"
    if isinstance(doc.get("summary"), Mapping):
        if (res := _pick(doc["summary"], allow_ppl=is_wt2)) is not None:
            return res[0], res[1], _extract_by_domain(doc["summary"]), "summary"

    raise ValueError(f"Could not extract finite metric for split={split_name!r} from eval keys={sorted(doc.keys())}")


def extract_eval_kl_and_domains(
    doc: Mapping[str, Any], *, split_name: str, ple_mode: str | None = None
) -> tuple[str, float, dict[str, float]]:
    """Extract `(metric_name, scalar_value, by_domain_kl)` from flat, summary, modes, or tracks eval JSON."""
    metric, val, dom, _key = _extract_eval_kl_domains_and_key(doc, split_name=split_name, ple_mode=ple_mode)
    return metric, val, dom


def _validate_corpus_manifest(
    corpus_manifest: str | pathlib.Path | Mapping[str, Any] | None,
    cfg: PVGateConfig,
    *,
    splits_to_verify: list[str] | tuple[str, ...] | None = None,
) -> tuple[bool, bool, str | None, dict[str, set[str]], list[str]]:
    reasons: list[str] = []
    eval_panel_shas: dict[str, set[str]] = {}
    if corpus_manifest is None:
        return (
            False,
            False,
            None,
            eval_panel_shas,
            ["Missing corpus provenance manifest (zero_overlap verification is mandatory)."],
        )
    try:
        doc = _load_json_doc(corpus_manifest, label="corpus_manifest")
    except Exception as exc:
        return False, False, None, eval_panel_shas, [f"Failed to load corpus provenance manifest: {exc}"]

    zero_ov = doc.get("zero_overlap")
    zero_ov_ok = zero_ov is True
    if cfg.require_zero_overlap and not zero_ov_ok:
        reasons.append(f"Corpus manifest zero_overlap must be strict boolean True, got {zero_ov!r}")

    audit = doc.get("post_write_audit")
    if not isinstance(audit, Mapping):
        reasons.append("Corpus manifest missing required 'post_write_audit' object.")
    else:
        if audit.get("passed") is not True:
            reasons.append(f"Corpus manifest post_write_audit.passed is not True: {audit.get('passed')!r}")
        v_cnt = audit.get("violations_count")
        if isinstance(v_cnt, bool) or not isinstance(v_cnt, int) or v_cnt != 0:
            reasons.append(f"Corpus manifest post_write_audit reports missing/non-zero violations: {v_cnt!r}")

    corp_sha = doc.get("corpus_sha256")
    corp_sha_s = str(corp_sha).strip().lower() if isinstance(corp_sha, str) and corp_sha.strip() else None
    if corp_sha_s is None or len(corp_sha_s) != 64 or any(c not in "0123456789abcdef" for c in corp_sha_s):
        reasons.append(f"Corpus manifest corpus_sha256 must be a 64-hex SHA-256 string, got {corp_sha!r}")
    elif cfg.expected_corpus_sha256 is not None:
        exp_sha = cfg.expected_corpus_sha256.strip().lower()
        if corp_sha_s != exp_sha:
            reasons.append(f"Corpus manifest corpus_sha256={corp_sha_s!r} disagrees with expected {exp_sha!r}")

    eval_meta = doc.get("eval_splits")
    seen_manifest_digests: dict[str, str] = {}
    if not isinstance(eval_meta, Mapping):
        reasons.append("Corpus manifest missing 'eval_splits' provenance map.")
    else:
        for req_s in (splits_to_verify if splits_to_verify is not None else cfg.required_eval_splits):
            s_entry = eval_meta.get(req_s)
            if not isinstance(s_entry, Mapping):
                reasons.append(f"Corpus manifest eval_splits missing required split {req_s!r}")
            else:
                dc = s_entry.get("doc_count")
                if isinstance(dc, bool) or not isinstance(dc, int) or dc <= 0:
                    reasons.append(f"Corpus manifest eval_splits[{req_s!r}].doc_count must be > 0, got {dc!r}")
                digests: set[str] = set()
                for dk in ("resolved_panel_sha256", "panel_sha256", "sha256"):
                    dv = s_entry.get(dk)
                    if _is_hex_digest(dv, min_len=64, max_len=64):
                        dv_norm = str(dv).strip().lower()
                        prev_s = seen_manifest_digests.get(dv_norm)
                        if prev_s is not None and prev_s != req_s:
                            reasons.append(
                                f"Duplicate eval panel digest {dv_norm!r} shared across splits {prev_s!r} and {req_s!r}"
                            )
                        else:
                            seen_manifest_digests[dv_norm] = req_s
                        digests.add(dv_norm)
                if digests:
                    eval_panel_shas[req_s] = digests

    return len(reasons) == 0, zero_ov_ok, corp_sha_s, eval_panel_shas, reasons


def _is_hex_digest(val: Any, *, min_len: int = 64, max_len: int = 64) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip().lower()
    return min_len <= len(s) <= max_len and all(c in "0123456789abcdef" for c in s)


def _extract_panel_sha(doc: Mapping[str, Any], src_key: str) -> str | None:
    if src_key.startswith("tracks:"):
        tk = src_key.split(":", 1)[1]
        tr = (doc.get("tracks") or {}).get(tk)
        if isinstance(tr, Mapping) and isinstance(tr.get("panel_sha256"), str) and tr["panel_sha256"].strip():
            return tr["panel_sha256"].strip().lower()
    if src_key.startswith("modes:"):
        mk = src_key.split(":", 1)[1]
        sub = (doc.get("modes") or {}).get(mk)
        if isinstance(sub, Mapping) and isinstance(sub.get("panel_sha256"), str) and sub["panel_sha256"].strip():
            return sub["panel_sha256"].strip().lower()
    raw = doc.get("panel_sha256")
    return raw.strip().lower() if isinstance(raw, str) and raw.strip() else None


def _validate_candidate_manifest(cman: Mapping[str, Any], corp_sha: str | None) -> list[str]:
    errs: list[str] = []
    if cman.get("schema_version") != "utq.pv_tuning.v1":
        errs.append(
            f"Candidate manifest schema_version must be 'utq.pv_tuning.v1', got {cman.get('schema_version')!r}"
        )
    if cman.get("mode") not in ("stage1", "stage2", "run"):
        errs.append(f"Candidate manifest mode must be 'stage1', 'stage2', or 'run', got {cman.get('mode')!r}")
    eng_hash = cman.get("pv_engine_source_hash")
    if not _is_hex_digest(eng_hash, min_len=12, max_len=64):
        errs.append(f"Candidate manifest 'pv_engine_source_hash' must be a 12-64 hex digest, got {eng_hash!r}")
    lshas = cman.get("emitted_layer_shas")
    if not isinstance(lshas, Mapping) or not lshas:
        errs.append("Candidate manifest 'emitted_layer_shas' must be a non-empty mapping.")
    else:
        for lk, lv in lshas.items():
            if not str(lk).isdigit() or not _is_hex_digest(lv, min_len=64, max_len=64):
                errs.append(
                    f"Candidate manifest emitted_layer_shas[{lk!r}] must map layer index to 64-hex SHA-256, got {lv!r}"
                )
    c_sha_raw = cman.get("corpus_sha256")
    c_sha = str(c_sha_raw).strip().lower() if isinstance(c_sha_raw, str) and c_sha_raw.strip() else None
    if c_sha is None or not _is_hex_digest(c_sha, min_len=64, max_len=64):
        errs.append(f"Candidate manifest corpus_sha256 must be a 64-hex SHA-256 string, got {c_sha_raw!r}")
    elif corp_sha is None or c_sha != corp_sha:
        errs.append(f"Candidate manifest corpus_sha256={c_sha!r} disagrees with corpus manifest {corp_sha!r}")
    return errs


def evaluate_pv_gate(
    *,
    corpus_manifest: str | pathlib.Path | Mapping[str, Any] | None,
    baseline_evals: Mapping[str, str | pathlib.Path | Mapping[str, Any]],
    candidate_evals: Mapping[str, str | pathlib.Path | Mapping[str, Any]],
    config: PVGateConfig | None = None,
    candidate_manifest: str | pathlib.Path | Mapping[str, Any] | None = None,
    tui: Any | None = None,
) -> PVGateReport:
    """Evaluate the fail-closed 3-way anti-overfitting PV-Tuning promotion gate."""
    cfg = config if config is not None else PVGateConfig()
    reasons: list[str] = []
    all_splits = sorted(set(baseline_evals.keys()) | set(candidate_evals.keys()) | set(cfg.required_eval_splits))
    manifest_ok, zero_ov_ok, corp_sha, eval_panel_shas, m_reasons = _validate_corpus_manifest(
        corpus_manifest, cfg, splits_to_verify=all_splits
    )
    reasons.extend(m_reasons)
    require_bound = bool(cfg.require_candidate_manifest)
    if candidate_manifest is None:
        if require_bound:
            reasons.append(
                "Missing required candidate_manifest binding corpus_sha256 (pass --allow-unbound to opt out)."
            )
            manifest_ok = False
    else:
        try:
            cman = _load_json_doc(candidate_manifest, label="candidate_manifest")
            c_errs = _validate_candidate_manifest(cman, corp_sha)
            if c_errs:
                reasons.extend(c_errs)
                manifest_ok = False
        except Exception as exc:
            reasons.append(f"Failed to load candidate manifest: {exc}")
            manifest_ok = False

    split_results: dict[str, dict[str, Any]] = {}
    all_splits_ok = True
    seen_panel_shas: dict[str, str] = {}
    seen_flat_paths: dict[tuple[str, str], str] = {}
    seen_flat_pairs: dict[str, str] = {}

    for sname in all_splits:
        in_base, in_cand = sname in baseline_evals, sname in candidate_evals
        if not in_base or not in_cand:
            which = (
                "baseline and candidate"
                if (not in_base and not in_cand)
                else ("baseline" if not in_base else "candidate")
            )
            msg = f"Split {sname!r} missing from {which}"
            reasons.append(msg)
            split_results[sname] = SplitGateResult(
                sname, "mean_kl", None, None, None, None, cfg.min_rel_improvement, False, msg
            ).to_dict()
            all_splits_ok = False
            continue
        try:
            b_src_obj, c_src_obj = baseline_evals[sname], candidate_evals[sname]
            b_doc = _load_json_doc(b_src_obj, label=f"baseline[{sname}]")
            c_doc = _load_json_doc(c_src_obj, label=f"candidate[{sname}]")
            b_metric, b_val, b_dom, b_src = _extract_eval_kl_domains_and_key(
                b_doc, split_name=sname, ple_mode=cfg.ple_mode
            )
            c_metric, c_val, c_dom, c_src = _extract_eval_kl_domains_and_key(
                c_doc, split_name=sname, ple_mode=cfg.ple_mode
            )
            if b_src != c_src:
                raise ValueError(f"Track/mode mismatch on {sname!r}: baseline={b_src!r} vs candidate={c_src!r}")
            if b_metric != c_metric:
                raise ValueError(f"Metric mismatch on {sname!r}: baseline={b_metric!r} vs candidate={c_metric!r}")
            b_psha = _extract_panel_sha(b_doc, b_src)
            c_psha = _extract_panel_sha(c_doc, c_src)
            if (b_psha is None) != (c_psha is None):
                raise ValueError(
                    f"One-sided panel_sha256 on {sname!r}: baseline={b_psha!r} vs candidate={c_psha!r}"
                )
            if b_psha is not None:
                if not _is_hex_digest(b_psha, min_len=64, max_len=64) or not _is_hex_digest(
                    c_psha, min_len=64, max_len=64
                ):
                    raise ValueError(f"Invalid panel_sha256 on {sname!r}: {b_psha!r} / {c_psha!r}")
                if b_psha != c_psha:
                    raise ValueError(
                        f"panel_sha256 mismatch on {sname!r}: baseline={b_psha!r} vs candidate={c_psha!r}"
                    )
                exp_shas = eval_panel_shas.get(sname, set())
                if exp_shas and b_psha not in exp_shas:
                    raise ValueError(
                        f"panel_sha256 {b_psha!r} on {sname!r} disagrees with scrubbed corpus_manifest "
                        f"eval_splits[{sname!r}] digests {sorted(exp_shas)}"
                    )
                for chk_sha in {b_psha, *exp_shas}:
                    prev_split = seen_panel_shas.get(chk_sha)
                    if prev_split is not None and prev_split != sname:
                        raise ValueError(
                            f"Duplicate panel_sha256 {chk_sha!r} reused across splits "
                            f"{prev_split!r} and {sname!r}"
                        )
                    seen_panel_shas[chk_sha] = sname
            else:
                if require_bound:
                    raise ValueError(
                        f"Missing required panel_sha256 binding on {sname!r} (pass --allow-unbound to opt out)"
                    )
                if b_src in ("direct", "summary"):
                    for side, raw_obj in (("baseline", b_src_obj), ("candidate", c_src_obj)):
                        if isinstance(raw_obj, (str, pathlib.Path)):
                            rp = str(pathlib.Path(raw_obj).expanduser().resolve())
                            if (side, rp) in seen_flat_paths:
                                raise ValueError(
                                    f"Repeated {side} flat report {rp!r} reused across splits "
                                    f"{seen_flat_paths[(side, rp)]!r} and {sname!r}"
                                )
                            seen_flat_paths[(side, rp)] = sname
                    pair_sig = json.dumps({"b": b_doc, "c": c_doc}, sort_keys=True, default=str)
                    if pair_sig in seen_flat_pairs:
                        raise ValueError(
                            f"Repeated identical flat report reused across splits "
                            f"{seen_flat_pairs[pair_sig]!r} and {sname!r}"
                        )
                    seen_flat_pairs[pair_sig] = sname
            if require_bound and not eval_panel_shas.get(sname):
                raise ValueError(
                    f"Corpus manifest eval_splits[{sname!r}] missing panel sha256/resolved_panel_sha256 "
                    "(pass --allow-unbound to opt out)"
                )
            b_val = _validate_finite_metric(f"baseline[{sname}].{b_metric}", b_val, require_positive=True)
            c_val = _validate_finite_metric(f"candidate[{sname}].{c_metric}", c_val, require_positive=False)
        except Exception as exc:
            msg = f"Split {sname!r} invalid or non-finite eval metric: {exc}"
            reasons.append(msg)
            split_results[sname] = SplitGateResult(sname, "mean_kl", None, None, None, None, cfg.min_rel_improvement, False, msg).to_dict()
            all_splits_ok = False
            continue

        delta, rel_imp = c_val - b_val, (b_val - c_val) / b_val
        strict_better = c_val < b_val
        clears_floor = (rel_imp + _GATE_REL_EPS) >= cfg.min_rel_improvement
        s_passed = bool(strict_better and clears_floor)
        s_reason: str | None = None
        if not strict_better:
            s_reason = f"Split {sname!r} did not strictly improve: candidate={c_val:.6f} >= baseline={b_val:.6f} (delta={delta:+.6f})"
            reasons.append(s_reason)
            all_splits_ok = False
        elif not clears_floor:
            s_reason = f"Split {sname!r} rel_improvement={rel_imp:.6f} < min_rel_improvement={cfg.min_rel_improvement:.6f}"
            reasons.append(s_reason)
            all_splits_ok = False
        dom_deltas = {dk: c_dom[dk] - b_dom[dk] for dk in sorted(set(b_dom) & set(c_dom))}
        split_results[sname] = SplitGateResult(
            sname, b_metric, b_val, c_val, delta, rel_imp, cfg.min_rel_improvement, s_passed, s_reason, dom_deltas
        ).to_dict()

    passed = bool(manifest_ok and all_splits_ok and len(reasons) == 0)
    decision = "PROMOTE" if passed else "REJECT"
    if tui is not None:
        tui.finish_stage("gate", ok=passed, detail=f"{decision} ({len(all_splits)} splits)")
    return PVGateReport(
        passed=passed, decision=decision, corpus_manifest_ok=manifest_ok, zero_overlap_verified=zero_ov_ok,
        corpus_sha256=corp_sha, min_rel_improvement=cfg.min_rel_improvement,
        required_eval_splits=cfg.required_eval_splits, splits=split_results, reasons=reasons,
    )


__all__ = [
    "PVGateReport",
    "PvGateReport",
    "SplitGateResult",
    "evaluate_pv_gate",
    "extract_eval_kl_and_domains",
]
