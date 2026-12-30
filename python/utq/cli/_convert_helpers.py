# SPDX-License-Identifier: Apache-2.0
"""Helper functions for `utq convert` validation, path safety, routing, and plan summaries."""
from __future__ import annotations

import json
import os
import pathlib
import platform
import re
import stat
import sys
import unicodedata
from typing import Any

from .._cli_util import CliUsageError
from .._core.paths import _check_raw_dotdot_symlinks, _walk_check_no_symlinks, assert_safe_output_file
from ..vision.detect import tensor_count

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


def _effective_source_format(requested: str, stats: dict, route: str, eval_options, pv_corpus) -> str:
    fmt = stats.get("detected_source_format") if requested == "auto" else requested
    if fmt in ("fp8", "mxfp4"):
        if route != "pre_captured":
            raise CliUsageError(f"Compressed {fmt} sources require --hessian-dir or explicit --allow-rtn-fallback")
        if eval_options is not None or pv_corpus is not None:
            flag = "--eval" if eval_options is not None else "--pv-tune"
            raise CliUsageError(f"{flag} requires an unquantized float teacher. The selected source is {fmt}.")
    return fmt or requested


def _check_existing_pv_promoted_output(out_dir: pathlib.Path) -> None:
    """Do not resume a base conversion into an already tuned checkpoint."""
    from .._core.paths import read_safetensors_header

    if not out_dir.is_dir():
        return
    refusal = f"Refusing to overwrite PV-tuned output {out_dir}. Choose a fresh --output directory."
    try:
        _check_raw_dotdot_symlinks(out_dir, "utq convert(--output)")
        _walk_check_no_symlinks(out_dir.absolute(), "utq convert(--output)")
        for name in ("pv_tuning_manifest.json", "pv_manifest.json"):
            if (out_dir / name).is_file():
                raise CliUsageError(f"{refusal} Found {name}.")
        for shard in out_dir.iterdir():
            if not shard.match("model-utq-*.safetensors"):
                continue
            _walk_check_no_symlinks(shard.absolute(), "utq convert(existing shard)")
            if not shard.is_file():
                raise ValueError(f"Expected a regular output shard: {shard.name}")
            header, _, _ = read_safetensors_header(shard)
            if not isinstance(header, dict) or not isinstance(header.get("__metadata__", {}), dict):
                raise ValueError(f"Invalid metadata in {shard.name}")
            if any(key.startswith("utq_heal_") for key in header.get("__metadata__", {})):
                raise CliUsageError(f"{refusal} Found utq_heal_ metadata in {shard.name}.")
    except (OSError, ValueError) as exc:
        raise CliUsageError(f"Cannot verify existing output {out_dir}: {exc}") from exc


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
    if payload.get("vision_bpw"):
        lines.append(f"  Vision:     {tensor_count(payload['vision_tensor_count'])} at {payload['vision_bpw']} bpw")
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
    for w in payload.get("warnings") or ():
        lines.append(f"  Warning:    {w}")
    return "\n".join(lines)


def _collect_convert_gdn_warnings(ctx: dict[str, Any], payload: dict[str, Any] | None = None) -> list[str]:
    """Return GDN/Triton preflight warnings when `utq convert` targets a GDN model on CUDA."""
    from .gdn_preflight import collect_gdn_preflight_warnings

    ws = collect_gdn_preflight_warnings(model_dir=ctx.get("model_dir"), is_cuda=(ctx.get("cal_dev") == "cuda"))
    if ws and payload is not None:
        payload["warnings"] = ws
    return ws


def _default_ple_dir_for_complete(
    model_dir: pathlib.Path,
    pkg_mode: str,
    ple_quant: str,
    ple_dir: pathlib.Path | None,
) -> pathlib.Path | None:
    """Auto-isolate base-model PLE shards into pure files on complete BF16PLE builds so repackaging works."""
    if ple_dir is not None or pkg_mode != "complete" or ple_quant != "none":
        return ple_dir
    idx_p = model_dir / "model.safetensors.index.json"
    if not idx_p.is_file():
        return None
    try:
        wm = (json.loads(idx_p.read_text(encoding="utf-8")) or {}).get("weight_map") or {}
    except (OSError, ValueError):
        return None
    from ..pack.ple_fp8 import is_ple_ngram_tensor_key

    return model_dir if any(is_ple_ngram_tensor_key(str(k)) for k in wm) else None


def _load_model_config_opt(model_dir: pathlib.Path) -> dict[str, Any] | None:
    cfg_p = model_dir / "config.json"
    if not cfg_p.is_file():
        return None
    try:
        obj = json.loads(cfg_p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def plan_convert_allocation(
    model_dir: pathlib.Path, *, passthrough_quant: str = "none", **kwargs: Any
) -> dict[str, Any]:
    """Supply packed resident sizes through the allocator's explicit header byte counts."""
    from ..allocate import planner

    if passthrough_quant == "none":
        return planner.plan_allocation(model_dir, **kwargs)
    if passthrough_quant != "int8_gs64":
        raise ValueError(f"Unsupported passthrough_quant={passthrough_quant!r}")

    from .._core.discovery import discover_targets
    from ..pack import UTQ_AUX_GROUP_SIZE, is_int8_gs64_candidate

    headers = planner.read_checkpoint_tensor_headers(model_dir)
    config = planner._read_dir_config_json(model_dir)
    _, _, consumed = discover_targets(
        headers, scope=kwargs.get("scope", "auto"), config=config, exclude_proj=kwargs.get("exclude_proj")
    )
    offload = [re.compile(pattern) for pattern in kwargs.get("offload_patterns") or ()]
    resident = headers.copy()
    for name, (dtype, shape, _) in headers.items():
        if name in consumed or not is_int8_gs64_candidate(name, shape, dtype):
            continue
        if not any(rx.search(name) for rx in offload):
            n, k = shape
            resident[name] = (dtype, shape, n * k + 2 * n * (k // UTQ_AUX_GROUP_SIZE))
    return planner.plan_allocation_from_headers(resident, model_dir.name, config=config, **kwargs)


__all__ = [
    "plan_convert_allocation",
    "_assert_writable_disjoint",
    "_check_existing_complete_overlay",
    "_collect_convert_gdn_warnings",
    "_default_ple_dir_for_complete",
    "_extract_plan_summary",
    "_is_apple_silicon",
    "_load_model_config_opt",
    "_paths_overlap",
    "_render_dry_run_text",
    "_resolve_plan_model_and_scope",
    "_select_execution_route",
    "_validate_existing_progress_file",
]
