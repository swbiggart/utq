# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib Gated DeltaNet (GDN) / Triton / FLA runtime preflight probe for CLI commands."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import pathlib
import re
import shlex
import shutil
import sys
from typing import Any

_VER_NUM_RE = re.compile(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?")
_GDN_MODEL_TYPES: tuple[str, ...] = ("qwen3_5", "qwen4", "gated_deltanet")


def _has_module(name: str) -> bool:
    try:
        if "." not in name:
            return importlib.util.find_spec(name) is not None
        parts = name.split(".")
        spec = importlib.util.find_spec(parts[0])
        if spec is None or not spec.submodule_search_locations:
            return False
        for loc in spec.submodule_search_locations:
            base = pathlib.Path(loc).joinpath(*parts[1:])
            if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
                return True
        return False
    except Exception:
        return False


def find_triton_c_compiler() -> str | None:
    """Return path/name of an executable C compiler usable by Triton (`$CC`, `gcc`, `clang`, `cc`)."""
    raw_cc = os.environ.get("CC", "").strip()
    if raw_cc:
        try:
            head = shlex.split(raw_cc)[0]
        except ValueError:
            head = raw_cc
        if head:
            if os.path.isfile(head) and os.access(head, os.X_OK):
                return head
            found = shutil.which(head)
            if found:
                return found
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _parse_version_tuple(ver: str | None) -> tuple[int, ...] | None:
    if not ver:
        return None
    m = _VER_NUM_RE.match(str(ver).strip())
    if not m:
        return None
    return tuple(int(g) if g is not None else 0 for g in m.groups())


def model_has_gdn_layers(model_dir: str | pathlib.Path | None) -> bool:
    """Return True if `model_dir` declares Gated DeltaNet / `linear_attention` layers (O(header))."""
    if model_dir is None:
        return False
    mdir = pathlib.Path(model_dir).expanduser()
    if not mdir.is_dir():
        return False
    cfg_p = mdir / "config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = None
        if isinstance(cfg, dict):
            scopes = [cfg]
            if isinstance(cfg.get("text_config"), dict):
                scopes.append(cfg["text_config"])
            for sc in scopes:
                lt = sc.get("layer_types")
                if isinstance(lt, list) and any(
                    isinstance(x, str) and ("linear_attention" in x.lower() or "gated_delta" in x.lower())
                    for x in lt
                ):
                    return True
                mt = str(sc.get("model_type") or "").lower()
                if any(tok in mt for tok in _GDN_MODEL_TYPES):
                    return True
    idx_p = mdir / "model.safetensors.index.json"
    if idx_p.is_file():
        try:
            wm = (json.loads(idx_p.read_text(encoding="utf-8")) or {}).get("weight_map")
        except (OSError, ValueError):
            wm = None
        if isinstance(wm, dict) and any(".linear_attn." in str(k) for k in wm):
            return True
    return False


def probe_gdn_runtime(*, sm: str | None = None) -> dict[str, Any]:
    """Probe installed Triton FLA / `einops` / `causal_conv1d` packages and C compiler readiness."""
    fla_ops_ok = _has_module("fla.ops.gated_delta_rule")
    einops_ok = _has_module("einops")
    cc1d_ok = _has_module("causal_conv1d")
    c_compiler = find_triton_c_compiler()
    try:
        triton_ver: str | None = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        triton_ver = None
    fla_ready = bool(fla_ops_ok and einops_ok and c_compiler)
    warnings: list[str] = []
    if not (fla_ops_ok and einops_ok):
        warnings.append(
            "Fast Triton Gated DeltaNet kernels (fla) are not installed; GDN models fall back to pure PyTorch "
            '(~10-30x slower PV-Tuning). Install on Linux CUDA with: pip install "utq[gdn]" '
            "(or pip install einops fla-core flash-linear-attention)."
        )
    elif c_compiler is None:
        warnings.append(
            "Triton FLA kernels are installed but no C compiler ($CC, gcc, clang, or cc) was found; "
            "Triton JIT compilation will fail at runtime. Install gcc or set CC=/path/to/cc."
        )
    vtup = _parse_version_tuple(triton_ver)
    if fla_ready and sm and str(sm).startswith(("sm_120", "sm_121")) and vtup is not None and vtup < (3, 7, 1):
        warnings.append(
            f"NVIDIA Blackwell ({sm}) detected with Triton {triton_ver}; "
            "Triton >= 3.7.1 is recommended for FLA GDN kernels."
        )
    return {
        "fla_ops_installed": fla_ops_ok,
        "einops_installed": einops_ok,
        "causal_conv1d_installed": cc1d_ok,
        "c_compiler": c_compiler,
        "triton_version": triton_ver,
        "fla_ready": fla_ready,
        "warnings": warnings,
    }


def collect_gdn_preflight_warnings(
    *, model_dir: str | pathlib.Path | None, is_cuda: bool, sm: str | None = None
) -> list[str]:
    """Return GDN/Triton preflight warnings only when targeting a GDN model on CUDA."""
    if not is_cuda or not model_has_gdn_layers(model_dir):
        return []
    return list(probe_gdn_runtime(sm=sm)["warnings"])


def emit_gdn_preflight_warnings(warnings: list[str], *, quiet: bool = False) -> None:
    """Print preflight warnings to stderr unless suppressed."""
    if quiet or not warnings:
        return
    for w in warnings:
        print(f"[utq warning] {w}", file=sys.stderr)


def format_gdn_doctor_line(gdn: dict[str, Any] | None) -> str:
    """Format a single concise `utq doctor` status line for optional GDN Triton kernels."""
    if not isinstance(gdn, dict):
        return 'not probed'
    if gdn.get("fla_ready"):
        cc_name = os.path.basename(str(gdn.get("c_compiler") or ""))
        tver = gdn.get("triton_version") or "unknown"
        return f"fla ready (triton {tver}, cc={cc_name})"
    if gdn.get("fla_ops_installed") and gdn.get("einops_installed") and not gdn.get("c_compiler"):
        return "fla installed, missing C compiler ($CC/gcc/clang/cc)"
    return 'not installed (pip install "utq[gdn]")'


__all__ = [
    "collect_gdn_preflight_warnings",
    "emit_gdn_preflight_warnings",
    "find_triton_c_compiler",
    "format_gdn_doctor_line",
    "model_has_gdn_layers",
    "probe_gdn_runtime",
]
