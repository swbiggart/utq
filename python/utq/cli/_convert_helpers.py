# SPDX-License-Identifier: Apache-2.0
"""Helper functions for `utq convert` validation, path safety, routing, and plan summaries."""
from __future__ import annotations

import json
import os
import pathlib
import platform
import stat
import sys
import unicodedata
from typing import Any

from .._cli_util import CliUsageError
from .._core.paths import _check_raw_dotdot_symlinks, _walk_check_no_symlinks, assert_safe_output_file

_PLAN_SUMMARY_KEYS = (
    "avg_quant_bpw",
    "estimated_resident_gib",
    "weights_gib",
    "checkpoint_gib",
    "headroom_gib",
    "rate_spec",
    "scope",
    "budget_mode",
    "target_gib",
    "target_bpw",
)


def _same_existing(x: pathlib.Path, y: pathlib.Path) -> bool:
    try:
        return x.exists() and y.exists() and os.path.samefile(x, y)
    except OSError:
        return False


def _deepest_existing_ancestor(p: pathlib.Path) -> tuple[pathlib.Path, tuple[str, ...]]:
    cur = p
    tail: list[str] = []
    while not cur.exists() and cur != cur.parent:
        tail.append(cur.name)
        cur = cur.parent
    return cur, tuple(reversed(tail))


def _is_case_insensitive_dir(d: pathlib.Path) -> bool:
    cur = d
    while True:
        name = cur.name
        if name and name.lower() != name.upper():
            swapped = cur.with_name(name.swapcase())
            return _same_existing(cur, swapped)
        if cur == cur.parent:
            return sys.platform in ("darwin", "win32")
        cur = cur.parent


def _norm_missing_part(part: str, *, case_insensitive: bool) -> str:
    s = unicodedata.normalize("NFD", part) if sys.platform == "darwin" else part
    return s.casefold() if case_insensitive else s


def _validate_existing_progress_file(prog_p: pathlib.Path | None) -> None:
    """Reject existing symlinks, non-regular files, and multiply linked hard links for `--progress-jsonl`."""
    if prog_p is None:
        return
    p = prog_p.expanduser()
    ctx = "utq convert(--progress-jsonl)"
    try:
        _check_raw_dotdot_symlinks(p, ctx)
        _walk_check_no_symlinks(
            pathlib.Path(os.path.abspath(str(p))).parent, ctx, allow_macos_os_root=True
        )
        if p.parent.is_dir():
            assert_safe_output_file(p, ctx)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    try:
        st = os.stat(p)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(st.st_mode):
        raise CliUsageError(f"--progress-jsonl must be a regular file: {prog_p}")
    if st.st_nlink > 1:
        raise CliUsageError(f"--progress-jsonl refuses multiply linked file (st_nlink={st.st_nlink}): {prog_p}")


def _paths_overlap(a: pathlib.Path, b: pathlib.Path) -> bool:
    ra, rb = a.expanduser().resolve(), b.expanduser().resolve()
    if ra == rb or ra in rb.parents or rb in ra.parents:
        return True
    for anc in (ra, *ra.parents):
        if _same_existing(anc, rb):
            return True
    for anc in (rb, *rb.parents):
        if _same_existing(anc, ra):
            return True
    ea, ta = _deepest_existing_ancestor(ra)
    eb, tb = _deepest_existing_ancestor(rb)
    if _same_existing(ea, eb):
        ci = _is_case_insensitive_dir(ea)
        if ci or sys.platform == "darwin":
            ca = tuple(_norm_missing_part(part, case_insensitive=ci) for part in ta)
            cb = tuple(_norm_missing_part(part, case_insensitive=ci) for part in tb)
            if (
                ca == cb
                or (len(ca) < len(cb) and cb[: len(ca)] == ca)
                or (len(cb) < len(ca) and ca[: len(cb)] == cb)
            ):
                return True
    return False


def _assert_writable_disjoint(
    writable: list[tuple[str, pathlib.Path | None]],
    readonly: list[tuple[str, pathlib.Path | None]],
) -> None:
    """Refuse overlaps between any two writable paths or any writable and read-only input path."""
    w_items = [(lbl, p) for lbl, p in writable if p is not None]
    r_items = [(lbl, p) for lbl, p in readonly if p is not None]
    for i, (la, pa) in enumerate(w_items):
        for lb, pb in w_items[i + 1 :]:
            if _paths_overlap(pa, pb):
                raise CliUsageError(f"Refusing overlapping paths: {la}='{pa}' overlaps {lb}='{pb}'")
        for lb, pb in r_items:
            if _paths_overlap(pa, pb):
                raise CliUsageError(f"Refusing overlapping paths: {la}='{pa}' overlaps {lb}='{pb}'")


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _select_execution_route(
    *,
    hessian_dir: pathlib.Path | None,
    allow_rtn: bool,
    save_hessians_dir: pathlib.Path | None,
    mode: str,
    device_raw: str | None,
    gpus: list[int] | None,
    plan_aux: tuple[str | None, str | None],
    apple_silicon: bool | None = None,
) -> tuple[str, str]:
    """Return `(route, cal_device_kind)` where route is `'pre_captured'`, `'inline'`, or `'two_step'`."""
    if hessian_dir is not None or allow_rtn:
        return "pre_captured", "none"
    dlow = str(device_raw or "auto").strip().lower()
    is_arm_mac = _is_apple_silicon() if apple_silicon is None else bool(apple_silicon)
    on_mps = dlow in ("mps", "mps:0", "metal") or (dlow == "auto" and not gpus and is_arm_mac)
    if mode == "sequential":
        return "inline", ("mps" if on_mps else "cuda")
    if save_hessians_dir is not None or plan_aux[0] or plan_aux[1]:
        return "two_step", ("mps" if on_mps else "cuda")
    if on_mps:
        return "two_step", "mps"
    return "inline", "cuda"


def _resolve_plan_model_and_scope(
    plan_obj: dict[str, Any] | None,
    *,
    model_dir: pathlib.Path,
    requested_scope: str,
) -> str:
    """Validate saved plan identity and return the effective quantization/calibration scope."""
    if plan_obj is None:
        return requested_scope
    plan_mname = str(plan_obj.get("model_dir_name") or "").strip()
    if plan_mname and plan_mname != model_dir.name:
        raise CliUsageError(
            f"--plan was generated for model {plan_mname!r}, refusing to apply to {model_dir.name!r}"
        )
    plan_scope = str(plan_obj.get("scope") or "").strip()
    if plan_scope:
        if requested_scope == "auto":
            return plan_scope
        if requested_scope != plan_scope:
            raise CliUsageError(
                f"--plan was generated for scope={plan_scope!r}, conflicting with --scope {requested_scope!r}"
            )
    return requested_scope


def _check_existing_complete_overlay(out_dir: pathlib.Path, pkg_mode: str) -> None:
    """Fail closed when requesting `overlay` packaging into an existing `complete` checkpoint dir."""
    if pkg_mode != "overlay" or not out_dir.is_dir():
        return
    for pat in ("model-utq-passthrough*.safetensors", "ple-donor-*.safetensors"):
        matches = sorted(p.name for p in out_dir.glob(pat))
        if matches:
            raise CliUsageError(
                f"Refusing --packaging-mode overlay into existing complete checkpoint directory {out_dir} "
                f"(found {matches[0]}); use a fresh --output directory or --packaging-mode complete"
            )
    cfg_p = out_dir / "utq_config.json"
    if cfg_p.is_file():
        try:
            existing = json.loads(cfg_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
        if isinstance(existing, dict) and existing.get("packaging_mode") == "complete":
            raise CliUsageError(
                f"Refusing --packaging-mode overlay into existing complete checkpoint directory {out_dir} "
                "(utq_config.json declares packaging_mode='complete'); use a fresh --output directory "
                "or --packaging-mode complete"
            )


def _extract_plan_summary(plan_obj: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract normalized plan summary fields from real `plan_allocation` output."""
    if not isinstance(plan_obj, dict):
        return None
    if "avg_quant_bpw" in plan_obj or "estimated_resident_gib" in plan_obj:
        return {k: plan_obj[k] for k in _PLAN_SUMMARY_KEYS if k in plan_obj}
    legacy = plan_obj.get("summary")
    return dict(legacy) if isinstance(legacy, dict) else None


def _render_dry_run_text(payload: dict[str, Any]) -> str:
    lines = [
        f"utq convert [dry-run]: {payload['model_dir']} -> {payload['out_dir']}",
        f"  Route:      {payload['route']} (mode={payload['mode']}, deterministic={payload['deterministic']})",
        f"  Packaging:  {payload['packaging_mode']} (ple={payload['ple_quant']}, "
        f"passthrough={payload['passthrough_quant']}, mtp={payload['mtp_quant']})",
    ]
    if payload.get("plan_summary"):
        ps = payload["plan_summary"]
        lines.append(
            f"  Plan:       avg={ps.get('avg_quant_bpw')} bpw, "
            f"resident={ps.get('estimated_resident_gib')} GiB"
        )
        if ps.get("rate_spec") is not None:
            lines.append(f"  Rate spec:  {ps['rate_spec']}")
    else:
        lines.append(f"  Rate spec:  {payload['bpw_spec']}")
    if payload.get("memory_budget"):
        mb = payload["memory_budget"]
        lines.append(
            f"  Budget:     TP={mb['tensor_parallel_size']}, max_len={mb['max_model_len']}, "
            f"kv={mb['kv_cache_dtype']}, safe_weights<={mb['safe_weight_budget_bytes'] / (1 << 30):.2f} GiB"
        )
    lines.append(f"  Verify:     strict_align=True, check_sha256={payload['check_sha256']}")
    if payload.get("pv_tune"):
        lines.append(f"  PV-Tuning:  enabled -> {payload['pv_out_dir']}")
    return "\n".join(lines)


__all__ = [
    "_assert_writable_disjoint",
    "_check_existing_complete_overlay",
    "_extract_plan_summary",
    "_is_apple_silicon",
    "_paths_overlap",
    "_render_dry_run_text",
    "_resolve_plan_model_and_scope",
    "_select_execution_route",
    "_validate_existing_progress_file",
]
