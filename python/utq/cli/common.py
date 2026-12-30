# SPDX-License-Identifier: Apache-2.0
"""Shared CLI constants, argument validators, and error formatters for `utq.cli` (stdlib-only)."""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
from typing import Any

from .._cli_util import (
    CliUsageError,
    parse_cuda_device_id,
    parse_layer_spec,
    style_fail,
)
from ..allocate import bpw_to_bpw_x2

PRESET_DEFAULTS: dict[str, tuple[int, int]] = {
    # preset -> (block_ldl, warm_steps)
    "fast": (1, 32),
    "balanced": (8, 128),
    "quality": (8, 128),
    "max": (8, 128),
}

PRESET_EXTENDED_DEFAULTS: dict[str, dict[str, Any]] = {
    "fast": {
        "block_ldl": 1,
        "warm_steps": 32,
        "default_mode": "standard",
        "default_max_docs": 64,
        "default_pv_preset": "fast",
    },
    "balanced": {
        "block_ldl": 8,
        "warm_steps": 128,
        "default_mode": "standard",
        "default_max_docs": 64,
        "default_pv_preset": "balanced",
    },
    "quality": {
        "block_ldl": 8,
        "warm_steps": 128,
        "default_mode": "standard",
        "default_max_docs": 64,
        "default_pv_preset": "balanced",
    },
    "max": {
        "block_ldl": 8,
        "warm_steps": 128,
        "default_mode": "standard",
        "default_max_docs": 1568,
        "default_pv_preset": "thorough",
    },
}


def resolve_preset_defaults(preset: str) -> dict[str, Any]:
    """Return extended defaults for `preset` (`fast`, `balanced`, `quality`, or `max`)."""
    key = str(preset or "balanced").strip().lower()
    if key not in PRESET_EXTENDED_DEFAULTS:
        raise CliUsageError(
            f"unsupported --preset {preset!r}: expected one of {', '.join(PRESET_EXTENDED_DEFAULTS)}"
        )
    return dict(PRESET_EXTENDED_DEFAULTS[key])

_CANONICAL_CMD_MAP: dict[str, str] = {}

_INSTALL_HINTS: dict[str, str] = {
    "quantize": (
        'Install quantization extras with pip install "utq[quant]" '
        "to use the bundled encoder. Source builds need the CUDA Toolkit with nvcc "
        "or Apple Command Line Tools on Apple Silicon."
    ),
    "build-encoder": (
        'Install quantization extras with pip install "utq[quant]" '
        "and use the bundled encoder or set UTQ_CUDA_ENCODER_LIB. Source builds require the CUDA Toolkit with nvcc."
    ),
    "calibrate": (
        'Install calibration extras with pip install "utq[hf]". '
        "Inline CUDA encoding uses the bundled encoder. Only source builds need nvcc."
    ),
    "eval": (
        'Install evaluation extras with: pip install "utq[hf]" '
        "(note: 'utq compare' runs in pure Python stdlib without PyTorch)."
    ),
    "tune": (
        'Install tuning extras with pip install "utq[hf]" datasets. '
        "The --dataset pv-mix option needs datasets. Only CUDA source builds need nvcc."
    ),
    "tune run": (
        'Install tuning extras with pip install "utq[hf]" datasets. '
        "The --dataset pv-mix option needs datasets. Only CUDA source builds need nvcc."
    ),
    "tune build-corpus": 'Install corpus extras with: pip install "utq[hf]" datasets (for --dataset pv-mix).',
    "convert": (
        'Install conversion extras with pip install "utq[hf]" to use the bundled encoder. '
        "Source builds need nvcc or Apple Command Line Tools."
    ),
    "index stats": 'Install PyTorch/safetensors extras with: pip install "utq[hf]" for --ref-dir dequant-diff stats.',
    "trace-router": 'Install calibration extras with: pip install "utq[hf]".',
    "bench": "utq bench runs in pure Python stdlib; verify network reachability to --url.",
    "mlx": (
        'Install Apple Silicon MLX extras with: pip install "utq[mlx]" '
        '(or pip install "utq[mlx,vlm]" for vision/VLM models; requires Python 3.11+ on Apple Silicon).'
    ),
    "mlx generate": (
        'Install Apple Silicon MLX extras with: pip install "utq[mlx]" '
        '(or pip install "utq[mlx,vlm]" for vision/VLM models; requires Python 3.11+ on Apple Silicon).'
    ),
    "mlx serve": (
        'Install Apple Silicon MLX extras with: pip install "utq[mlx]" '
        '(or pip install "utq[mlx,vlm]" for vision/VLM models; requires Python 3.11+ on Apple Silicon).'
    ),
    "omlx": (
        "Install oMLX 0.8.7 in this Apple Silicon Python environment (macOS 15+, arm64) "
        "before running 'utq omlx serve'."
    ),
    "omlx serve": (
        "Install oMLX 0.8.7 in this Apple Silicon Python environment (macOS 15+, arm64) "
        "before running 'utq omlx serve'."
    ),
}

_METAL_TOOLCHAIN_ERR_RX = re.compile(
    r"clang\+\+|xcode-select|xcrun|metal toolchain|metal encoder",
    re.IGNORECASE,
)

_ROOT_EPILOG = """\
Create:
  convert          End-to-end plan -> calibrate -> quantize -> finalize -> verify in one command
  plan             Compute mixed-precision half-bit allocation from safetensors headers or a UTQ Index
  quantize         Quantize a model layer-by-layer into 16 KiB-aligned utq.v1 shards
  calibrate        Calibrate FP64 Hessians and quantize dense or MoE models in waves
  tune             Run Hybrid PV-Tuning, build eval-disjoint corpora, or evaluate promotion gates
  finalize         Verify shards and write utq_config.json or assemble a complete checkpoint

Index & Mix:
  search           Search Hugging Face Hub for UTQ Indexes and source checkpoints
  index            Build, verify, or compute per-expert stats for a UTQ Index (utq.index.v1)
  trace-router     Record per-expert router traffic (utq.router_profile.v1) over prompts
  mix              Combine source checkpoints from a saved recipe or a UTQ Index + memory budget

Inspect & Verify:
  discover         Review local checkpoint headers and sign or verify code approvals
  inspect          Inspect a utq.v1 .safetensors shard header and alignment
  verify           Verify a utq.v1 shard or checkpoint directory
  publish          Check and optionally upload a conversion to the Hub
  reproduce        Verify a conversion recipe and checkpoint hashes
  card             Generate a Hugging Face model card (README.md) for a complete checkpoint

Evaluate:
  eval             Evaluate a utq.v1 checkpoint against a BF16 teacher
  compare          Compare two evaluation reports with paired bootstrap confidence intervals

Serve & Hardware:
  doctor           Inspect hardware/runtime readiness and recommend a fitting checkpoint
  serve            Launch a UTQ server (vLLM on NVIDIA CUDA, oMLX/MLX on Apple Silicon)
  bench            Run a streaming TTFT, prefill, and decode smoke benchmark against a server

Apple Silicon:
  omlx             Run oMLX serve with the process-local UTQ loader
  mlx              Generate text (`mlx generate`) or serve (`mlx serve`) a utq.v1 checkpoint via MLX

Developer:
  codebooks        Verify and print canonical codebook LUT SHA-256 hashes
  build-encoder    Locate the CUDA encoder or build and cache it from source
  completion       Generate shell completion scripts for bash, zsh, or fish

Run 'utq COMMAND --help' for command-specific options and examples.
Automation / coding agents: run `utq --agent-guide`."""


def _canonical_cmd(cmd: str | None) -> str:
    if not cmd:
        return ""
    return _CANONICAL_CMD_MAP.get(cmd, cmd)


def _resolve_preset(preset: str, block_ldl: int | None, warm_steps: int | None) -> tuple[int, int]:
    p_ldl, p_warm = PRESET_DEFAULTS[preset]
    return (
        p_ldl if block_ldl is None else int(block_ldl),
        p_warm if warm_steps is None else int(warm_steps),
    )


# Preserved helper symbol for existing callers/tests.
def _parse_layer_spec(spec: str | None) -> list[int] | None:
    return parse_layer_spec(spec, "--layers")


def _validate_rate_spec_syntax(rate_spec: str, flag: str = "--bpw") -> None:
    """Validate uniform bpw or layer range map syntax before loading models or GPUs."""
    raw = str(rate_spec).strip()
    if not raw:
        raise CliUsageError(f"{flag} must not be empty")
    if ":" not in raw and "," not in raw:
        try:
            bpw_to_bpw_x2(raw)
        except ValueError as exc:
            raise CliUsageError(f"invalid {flag} {rate_spec!r}: {exc}") from exc
        return
    for seg in raw.split(","):
        tok = seg.strip()
        if not tok:
            raise CliUsageError(f"invalid {flag} {rate_spec!r}: empty segment")
        if ":" not in tok:
            raise CliUsageError(f"invalid {flag} segment {tok!r}: expected LAYER_RANGE:BPW (e.g. 0-3:3.5)")
        rng, bpw_s = tok.split(":", 1)
        parse_layer_spec(rng.strip(), flag)
        try:
            bpw_to_bpw_x2(bpw_s.strip())
        except ValueError as exc:
            raise CliUsageError(f"invalid {flag} {rate_spec!r}: {exc}") from exc


def _parse_gpus_arg(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        raise CliUsageError("--gpus must not be empty (expected comma-separated GPU indices like '0,1')")
    gpus: list[int] = []
    seen: set[int] = set()
    for tok in s.split(","):
        item = tok.strip()
        if not item:
            raise CliUsageError(f"invalid --gpus {raw!r}: empty GPU entry")
        gid = parse_cuda_device_id(item, "--gpus")
        if gid in seen:
            raise CliUsageError(f"duplicate GPU index {gid} in --gpus {raw!r}")
        seen.add(gid)
        gpus.append(gid)
    return gpus


_TARGET_MOD_RX = re.compile(r"^(.*?):(dense|lm_head)=([^:=]+)$")


def _split_calibrate_target_spec(spec: str) -> tuple[str, str]:
    """Split a `--target` entry (`RATE=DIR`, `DIR@RATE`, or `plan:FILE=DIR`, with optional `:dense=/:lm_head=`)."""
    if "@" in spec:
        lhs, rhs = spec.rsplit("@", 1)
        if "=" not in lhs:
            return rhs.strip(), lhs.strip()
    eq_idx = -1
    pos = 0
    while True:
        idx = spec.find("=", pos)
        if idx < 0:
            break
        prefix = spec[:idx]
        if prefix.endswith(":dense") or prefix.endswith(":lm_head"):
            pos = idx + 1
            continue
        eq_idx = idx
        break
    if eq_idx < 0:
        raise CliUsageError(
            f"--target expects RATE=DIR, DIR@RATE (optional :dense=BPW / :lm_head=BPW), or plan:FILE=DIR, got {spec!r}"
        )
    return spec[:eq_idx].strip(), spec[eq_idx + 1 :].strip()


def _strip_target_rate_modifiers(key: str) -> tuple[str, dict[str, int]]:
    """Peel trailing `:dense=BPW` / `:lm_head=BPW` modifiers from a target key and validate half-bit rates."""
    cur = key
    mods: dict[str, int] = {}
    while True:
        m = _TARGET_MOD_RX.match(cur)
        if not m:
            break
        base_part, mkey, mval = m.group(1).strip(), m.group(2), m.group(3).strip()
        if mkey in mods:
            raise CliUsageError(f"duplicate :{mkey}= modifier in --target key {key!r}")
        try:
            mods[mkey] = bpw_to_bpw_x2(mval)
        except ValueError as exc:
            raise CliUsageError(f"invalid --target :{mkey}={mval!r}: {exc}") from exc
        cur = base_part
    return cur, mods


def _parse_calibrate_targets(raw_specs: list[str]) -> dict[str, pathlib.Path]:
    """Validate `--target RATE=DIR` / `DIR@RATE[:dense=D][:lm_head=H]` / `plan:FILE=DIR` entries before loading."""
    if not raw_specs:
        raise CliUsageError("at least one --target RATE=DIR (or DIR@RATE / plan:FILE=DIR) is required")
    out_dirs: dict[str, pathlib.Path] = {}
    seen_resolved_dirs: dict[pathlib.Path, str] = {}
    seen_plan_paths: set[pathlib.Path] = set()
    for spec in raw_specs:
        key, dst_str = _split_calibrate_target_spec(spec)
        if not key:
            raise CliUsageError(f"--target {spec!r} has an empty rate or plan key")
        if not dst_str:
            raise CliUsageError(f"--target {spec!r} has an empty output directory")
        if key in out_dirs:
            raise CliUsageError(f"duplicate --target key {key!r}")
        base_key, _mods = _strip_target_rate_modifiers(key)
        if not base_key:
            raise CliUsageError(f"--target {spec!r} is missing a base rate or plan before modifiers")
        if base_key.startswith("plan:"):
            plan_str = base_key[5:].strip()
            if not plan_str:
                raise CliUsageError(f"--target {spec!r} has an empty plan path after 'plan:'")
            plan_res = pathlib.Path(plan_str).resolve()
            if plan_res in seen_plan_paths:
                raise CliUsageError(f"duplicate --target plan file {plan_str!r}")
            seen_plan_paths.add(plan_res)
        else:
            _validate_rate_spec_syntax(base_key, "--target")
        dst_path = pathlib.Path(dst_str)
        dst_res = dst_path.resolve()
        if dst_res in seen_resolved_dirs:
            raise CliUsageError(
                f"duplicate --target output directory {dst_str!r} "
                f"(conflicts with {seen_resolved_dirs[dst_res]!r}; both resolve to {dst_res})"
            )
        seen_resolved_dirs[dst_res] = dst_str
        out_dirs[key] = dst_path
    return out_dirs


def _format_missing_dep_error(cmd_name: str, exc: BaseException) -> str:
    pkg = getattr(exc, "name", None)
    if not pkg and getattr(exc, "__cause__", None) is not None:
        pkg = getattr(exc.__cause__, "name", None)
    if pkg == "huggingface_hub":
        hint = 'Install Hub support with pip install "utq[hub]".'
    elif pkg == "mlx_vlm":
        hint = (
            'Install Apple Silicon MLX VLM extras with: pip install "utq[mlx,vlm]" '
            "(requires Python 3.11+ on Apple Silicon)."
        )
    elif cmd_name in ("mlx", "mlx generate", "mlx serve") and pkg in ("mlx", "mlx_lm"):
        hint = _INSTALL_HINTS["mlx"]
    else:
        hint = _INSTALL_HINTS.get(
            cmd_name, 'Install optional dependencies (e.g. pip install "utq[hf]" or "utq[quant]").'
        )
    if pkg:
        return f"missing required dependency {pkg!r}. {hint}"
    raw = str(exc).strip()
    if "pip install" in raw:
        return raw
    return f"{raw}. {hint}" if raw else f"missing required optional dependency. {hint}"


def _emit_cli_error(
    cmd_name: str,
    message: str,
    *,
    use_json: bool,
    code: str | None = None,
    hint: str | None = None,
) -> None:
    if use_json:
        payload: dict[str, object] = {"ok": False, "error": message}
        if code:
            payload["code"] = code
        if cmd_name:
            payload["cmd"] = cmd_name
        if hint:
            payload["hint"] = hint
        try:
            print(json.dumps(payload, indent=2), flush=True)
        except BrokenPipeError:
            try:
                fd = sys.stdout.fileno()
                dn = os.open(os.devnull, os.O_WRONLY)
                try:
                    os.dup2(dn, fd)
                finally:
                    os.close(dn)
            except (AttributeError, OSError):
                pass
        return
    prefix = f"utq {cmd_name}" if cmd_name else "utq"
    err_tok = style_fail("error:", sys.stderr)
    try:
        print(f"{prefix}: {err_tok} {message}", file=sys.stderr, flush=True)
    except BrokenPipeError:
        pass


__all__ = [
    "PRESET_DEFAULTS",
    "PRESET_EXTENDED_DEFAULTS",
    "_CANONICAL_CMD_MAP",
    "_INSTALL_HINTS",
    "_METAL_TOOLCHAIN_ERR_RX",
    "_ROOT_EPILOG",
    "_canonical_cmd",
    "_emit_cli_error",
    "_format_missing_dep_error",
    "_parse_calibrate_targets",
    "_parse_gpus_arg",
    "_parse_layer_spec",
    "_resolve_preset",
    "_validate_rate_spec_syntax",
    "resolve_preset_defaults",
]


def add_disk_stream_args(group: Any) -> None:
    group.add_argument("--stream-from-disk", action="store_true",
                       help="Read one physical decoder layer at a time from local safetensors")
    group.add_argument("--activation-dir", metavar="DIR", type=pathlib.Path,
                       help="Temporary activation memmaps for --stream-from-disk (required for looped decoders)")
    group.add_argument("--activation-cap-gib", metavar="GIB", type=float,
                       help="Maximum space in GiB for activation memmaps")


def disk_stream_options(args: Any, mode: str = "standard") -> dict[str, Any]:
    from ..calibrate.data import validate_disk_options

    disk = getattr(args, "stream_from_disk", False)
    if disk and mode != "standard":
        raise CliUsageError("--stream-from-disk requires standard calibration")
    directory, cap = getattr(args, "activation_dir", None), getattr(args, "activation_cap_gib", None)
    try:
        validate_disk_options(getattr(args, "stream_layers", False), disk, directory, cap)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    if disk and (getattr(args, "hessian_dir", None) or getattr(args, "allow_rtn_fallback", False)):
        raise CliUsageError("--stream-from-disk requires a calibration pass")
    return dict(stream_from_disk=disk, activation_dir=directory, activation_cap_gib=cap)
