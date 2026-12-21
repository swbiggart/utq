# SPDX-License-Identifier: Apache-2.0
"""Strict SPDX license classification for `utq.card` (stdlib-only)."""
from __future__ import annotations

import pathlib

from .._core.paths import validate_safe_rel_path


def _safe_contained_file(mdir: pathlib.Path, rel_name: str, ctx: str) -> pathlib.Path | None:
    """Return contained path (allowing HF Hub snapshot blobs) iff regular file inside `mdir`, else `None`."""
    errs: list[str] = []
    safe = validate_safe_rel_path(mdir, rel_name, ctx, errs)
    if errs or safe is None or not safe.is_file():
        return None
    return safe


def _find_license_files(mdir: pathlib.Path) -> list[pathlib.Path]:
    """Return all contained top-level `*LICENSE*` files in deterministic sorted order."""
    if not mdir.is_dir():
        return []
    found: list[pathlib.Path] = []
    for cand in sorted(mdir.iterdir()):
        if "LICENSE" not in cand.name.upper():
            continue
        safe = _safe_contained_file(mdir, cand.name, "card.license")
        if safe is not None:
            found.append(safe)
    return found


def _classify_single_license_text(raw_text: str) -> str:
    """Strictly classify canonical SPDX license headers; return `'other'` on any doubt."""
    head_block = raw_text[:8192]
    low_block = head_block.lower()
    # Reject custom licenses with restrictive overlays or custom preambles
    for red_flag in (
        "non-commercial",
        "noncommercial",
        "proprietary",
        "additional restrictions",
        "custom license",
        "acceptable use policy",
    ):
        if red_flag in low_block:
            return "other"

    non_empty = [
        ln.strip().strip("#*=-_ \t").lower()
        for ln in head_block.splitlines()
        if ln.strip().strip("#*=-_ \t")
    ]
    if not non_empty:
        return "other"

    top3 = non_empty[:3]
    top1 = non_empty[0]

    # Canonical Apache 2.0: must begin with "Apache License" header and Version 2.0 at top of file
    if (
        top1 == "apache license"
        or top1.startswith("apache license, version 2.0")
        or top1.startswith("apache license version 2.0")
    ) and any("version 2.0" in ln for ln in top3):
        return "apache-2.0"

    # Canonical MIT: begins with MIT License header or Copyright line directly followed by MIT grant
    mit_grant = "permission is hereby granted, free of charge, to any person obtaining a copy"
    if mit_grant in low_block[:2048] and "apache license" not in low_block and "all rights reserved" not in low_block:
        if top1 in ("mit license", "the mit license", "the mit license (mit)") or top1.startswith("copyright "):
            return "mit"

    # Canonical BSD 3-Clause: begins with BSD 3-Clause header or Copyright line + canonical clauses
    bsd_grant = "redistribution and use in source and binary forms, with or without modification, are permitted"
    if (
        bsd_grant in low_block[:2048]
        and "neither the name of" in low_block[:4096]
        and "apache license" not in low_block
    ):
        if top1.startswith("bsd 3-clause") or top1.startswith("copyright "):
            return "bsd-3-clause"

    return "other"


def _detect_license_spdx(mdir: pathlib.Path) -> str:
    """Strict SPDX detection across ALL `*LICENSE*` files; requires every file to match and agree."""
    lic_files = _find_license_files(mdir)
    if not lic_files:
        return "other"
    detected: set[str] = set()
    for cand in lic_files:
        try:
            text = cand.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return "other"
        spdx = _classify_single_license_text(text)
        if spdx == "other":
            return "other"
        detected.add(spdx)
    if len(detected) == 1:
        return next(iter(detected))
    return "other"


__all__ = [
    "_classify_single_license_text",
    "_detect_license_spdx",
    "_find_license_files",
]
