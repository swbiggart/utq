# SPDX-License-Identifier: Apache-2.0
"""Evaluation identity & PLE precision compatibility guards for `utq compare` (stdlib-only)."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SHARED_META_KEYS = ("teacher", "teacher_revision", "fp32_lm_head", "enable_thinking", "add_bos")
_PLE_KEYS = ("active_ple_dtype", "source_ple_encoding", "runtime_ple_dtype")


def _check_identity_digest(arm: str, eid: dict[str, Any]) -> None:
    if not eid:
        raise ValueError(f"Report {arm!r} has empty evaluation_identity (pass --allow-teacher-mismatch to override).")
    digest = eid.get("identity_sha256")
    if not isinstance(digest, str) or not _HEX64_RE.match(digest):
        raise ValueError(
            f"Report {arm!r} has missing or malformed evaluation_identity.identity_sha256: {digest!r} "
            "(pass --allow-teacher-mismatch to override)."
        )
    body = {k: v for k, v in eid.items() if k != "identity_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    expected = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError(
            f"Report {arm!r} has tampered evaluation_identity.identity_sha256: {digest} != {expected} "
            "(pass --allow-teacher-mismatch to override)."
        )


def _extract_consistent(
    arm: str,
    rep: dict[str, Any],
    meta: dict[str, Any],
    eid: dict[str, Any] | None,
    key: str,
    *,
    as_str: bool = False,
) -> tuple[bool, Any]:
    sources: list[tuple[str, Any]] = []
    if key in rep:
        sources.append(("top", rep[key]))
    if key in meta:
        sources.append(("metadata", meta[key]))
    if eid is not None and key in eid:
        sources.append(("evaluation_identity", eid[key]))
    if not sources:
        return (False, None)
    norm_vals = {None if v is None else (str(v) if as_str else v) for _, v in sources}
    if len(norm_vals) > 1:
        detail = ", ".join(f"{loc}={val!r}" for loc, val in sources)
        raise ValueError(
            f"Report {arm!r} has contradictory {key} values ({detail}; "
            "pass --allow-teacher-mismatch to override)."
        )
    return (True, sources[0][1])


def _inspect_single_report(
    rep: dict[str, Any],
    selected_tracks: list[str],
    rep_tracks: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any], bool]:
    arm = str(rep.get("arm_name") or rep.get("model") or "report")
    meta_raw = rep.get("metadata")
    meta = meta_raw if isinstance(meta_raw, dict) else {}

    eid: dict[str, Any] | None = None
    has_eid = "evaluation_identity" in rep
    if has_eid:
        raw_eid = rep.get("evaluation_identity")
        if not isinstance(raw_eid, dict):
            raise ValueError(
                f"Report {arm!r} has malformed evaluation_identity (expected non-empty dict, got "
                f"{type(raw_eid).__name__}; pass --allow-teacher-mismatch to override)."
            )
        _check_identity_digest(arm, raw_eid)
        eid = raw_eid

        transforms = eid.get("teacher_logit_postproc", {})
        if not isinstance(transforms, dict) or any(not isinstance(v, dict) for v in transforms.values()):
            raise ValueError(f"Report {arm!r} has malformed teacher_logit_postproc.")
        if meta.get("teacher_logit_postproc", transforms) != transforms:
            raise ValueError(f"Report {arm!r} has contradictory teacher_logit_postproc.")

        p_by_track = eid.get("panel_sha256_by_track")
        if not isinstance(p_by_track, dict):
            raise ValueError(
                f"Report {arm!r} has missing or malformed evaluation_identity.panel_sha256_by_track "
                "(pass --allow-teacher-mismatch to override)."
            )
        for tk in selected_tracks:
            actual_sha = str((rep_tracks.get(tk) or {}).get("panel_sha256") or "").strip()
            id_sha = str(p_by_track.get(tk) or "").strip()
            if actual_sha and id_sha != actual_sha:
                raise ValueError(
                    f"Report {arm!r} has contradictory evaluation_identity.panel_sha256_by_track[{tk!r}]: "
                    f"{id_sha!r} != {actual_sha!r} (pass --allow-teacher-mismatch to override)."
                )

    meta_vals: dict[str, Any] = {}
    for mkey in _SHARED_META_KEYS:
        _, meta_vals[mkey] = _extract_consistent(arm, {}, meta, eid, mkey, as_str=False)

    ple_vals: dict[str, Any] = {}
    has_ple_signal = has_eid or ("ple_control" in rep) or ("ple_control" in meta)
    for pkey in _PLE_KEYS:
        present, val = _extract_consistent(arm, rep, meta, eid, pkey, as_str=True)
        ple_vals[pkey] = val
        if present:
            has_ple_signal = True

    return eid, meta_vals, ple_vals, has_ple_signal


def validate_eval_identity_compat(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    selected_tracks: list[str],
    tracks_a: dict[str, dict[str, Any]],
    tracks_b: dict[str, dict[str, Any]],
) -> None:
    """Enforce complete, consistent teacher/panel/PLE identity across two compared reports."""
    ea, ma, pa, sig_a = _inspect_single_report(report_a, selected_tracks, tracks_a)
    eb, mb, pb, sig_b = _inspect_single_report(report_b, selected_tracks, tracks_b)

    for mkey in _SHARED_META_KEYS:
        va, vb = ma[mkey], mb[mkey]
        if va is not None and vb is not None and va != vb:
            raise ValueError(
                f"Refusing to compare reports with mismatched metadata.{mkey}: {va!r} != {vb!r} "
                "(pass --allow-teacher-mismatch to override)."
            )
        if ea is not None and eb is not None and (va is None) != (vb is None):
            raise ValueError(
                f"Refusing to compare reports with incomplete evaluation_identity.{mkey} "
                f"(arm_a={va!r}, arm_b={vb!r}; pass --allow-teacher-mismatch to override)."
            )

    if not (sig_a or sig_b):
        return

    for pkey in _PLE_KEYS:
        va, vb = pa[pkey], pb[pkey]
        if va is not None and vb is not None and str(va) != str(vb):
            raise ValueError(
                f"Refusing to compare reports with mismatched {pkey}: {va!r} != {vb!r} "
                "(pass --allow-teacher-mismatch to override)."
            )
        if (va is None) != (vb is None):
            raise ValueError(
                f"Refusing to compare reports with incomplete {pkey} (arm_a={va!r}, arm_b={vb!r}; "
                "pass --allow-teacher-mismatch to override)."
            )

    if not str(pa["active_ple_dtype"] or "").strip() or not str(pb["active_ple_dtype"] or "").strip():
        raise ValueError(
            f"Refusing to compare reports with incomplete active_ple_dtype "
            f"(arm_a={pa['active_ple_dtype']!r}, arm_b={pb['active_ple_dtype']!r}; "
            "pass --allow-teacher-mismatch to override)."
        )

    if (ea is None) != (eb is None):
        raise ValueError(
            "Refusing to compare reports where only one provides evaluation_identity "
            "(pass --allow-teacher-mismatch to override)."
        )

    if ea is not None and eb is not None:
        ha = ea.get("teacher_lm_head_sha256")
        hb = eb.get("teacher_lm_head_sha256")
        if not isinstance(ha, dict) or not isinstance(hb, dict):
            raise ValueError(
                "Refusing to compare reports with missing or malformed teacher_lm_head_sha256 "
                "(pass --allow-teacher-mismatch to override)."
            )
        for tk in selected_tracks:
            if ea.get("teacher_logit_postproc", {}).get(tk) != eb.get("teacher_logit_postproc", {}).get(tk):
                raise ValueError(
                    f"Refusing to compare track {tk!r} with mismatched teacher_logit_postproc "
                    "(pass --allow-teacher-mismatch to override)."
                )
            va = str(ha.get(tk) or "").strip()
            vb = str(hb.get(tk) or "").strip()
            if not va or not vb:
                raise ValueError(
                    f"Refusing to compare track {tk!r} with missing teacher_lm_head_sha256 "
                    f"(arm_a={va or None!r}, arm_b={vb or None!r}; pass --allow-teacher-mismatch to override)."
                )
            if va != vb:
                raise ValueError(
                    f"Refusing to compare track {tk!r} with mismatched teacher_lm_head_sha256: "
                    f"{va} != {vb} (pass --allow-teacher-mismatch to override)."
                )


__all__ = ["validate_eval_identity_compat"]
