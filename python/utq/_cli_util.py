# SPDX-License-Identifier: Apache-2.0
"""utq._cli_util — Shared stdlib-only CLI validation, ANSI-16 styling, and plan render facade."""
from __future__ import annotations

import argparse
import contextlib
import os
import pathlib
import stat
from typing import Any

from ._core.term import (
    VALID_COLOR_MODES as VALID_COLOR_MODES,
    _RESET as _RESET,
    _SGR_CODES as _SGR_CODES,
    cli_display_prefs,
    get_color_mode,
    sgr as sgr,
    terminal_width as terminal_width,
    use_color as use_color,
)
from ._core.env import env_str, parse_quantize_device_spec
from ._core.geometry import GIB
from ._core.overlay import POLICY_HF
from .discover import verify_remote_code_approval
from .discover.signing import CliUsageError as CliUsageError, approval_secondary_specs

MIB = 1024 ** 2
KIB = 1024


def add_discovery_approval_args(parser_or_group):
    parser_or_group.add_argument("--discovery-report", metavar="FILE",
                                 help="Signed local discovery report required with --trust-remote-code")
    parser_or_group.add_argument("--discovery-key-file", metavar="FILE",
                                 help="Private operator key for --discovery-report verification")


def check_discovery_approval(args, primary, *secondary, overlay_policy=POLICY_HF):
    if getattr(args, "trust_remote_code", False):
        try:
            specs, base = approval_secondary_specs(
                primary, secondary, base_dir=getattr(args, "base_dir", None), policy=overlay_policy,
            )
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            raise CliUsageError(f"--trust-remote-code: {exc}") from exc
        verify_remote_code_approval(
            primary_model_spec=primary, secondary_model_specs=specs, overlay_base=base,
            report_path=getattr(args, "discovery_report", None), key_file=getattr(args, "discovery_key_file", None),
        )


def style_pass(text: str, stream: Any = None) -> str:
    return sgr(text, "green_bold", enabled=use_color(stream))


def style_warn(text: str, stream: Any = None) -> str:
    return sgr(text, "yellow", enabled=use_color(stream))


def style_fail(text: str, stream: Any = None) -> str:
    return sgr(text, "red_bold", enabled=use_color(stream))


def fmt_size(nbytes: int) -> str:
    """Format a byte count concisely with exact binary units."""
    nb = int(nbytes)
    if nb >= GIB:
        return f"{nb / GIB:.2f} GiB ({nb:,} bytes)"
    if nb >= MIB:
        return f"{nb / MIB:.2f} MiB ({nb:,} bytes)"
    if nb >= KIB:
        return f"{nb / KIB:.1f} KiB ({nb:,} bytes)"
    return f"{nb:,} bytes"


def add_global_flags(parser: argparse.ArgumentParser) -> None:
    """Allow global `--debug`, `-q/--quiet`, and `--color` after any subcommand or group parser."""
    existing = {opt for act in parser._actions for opt in act.option_strings}
    if "--config" not in existing:
        parser.add_argument("--config", metavar="FILE", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    if "--debug" not in existing:
        parser.add_argument(
            "--debug",
            action="store_true",
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
    if "-q" not in existing and "--quiet" not in existing:
        parser.add_argument(
            "-q",
            "--quiet",
            action="store_true",
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
    if "--color" not in existing:
        parser.add_argument(
            "--color",
            choices=VALID_COLOR_MODES,
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )


def add_debug_flag(parser: argparse.ArgumentParser) -> None:
    """Backward-compatible alias attaching global CLI flags (`--debug`, `-q/--quiet`, `--color`)."""
    add_global_flags(parser)


def add_tui_flags(
    parser: argparse.ArgumentParser,
    *,
    include_progress_jsonl: bool = True,
) -> None:
    """Attach standard `--no-tui` and optional `--progress-jsonl FILE` progress flags."""
    existing = {opt for act in parser._actions for opt in act.option_strings}
    if "--no-tui" not in existing:
        parser.add_argument(
            "--no-tui",
            action="store_true",
            default=False,
            help="Disable live ANSI Horizon progress TUI and emit plain single-line stderr logs",
        )
    if include_progress_jsonl and "--progress-jsonl" not in existing:
        parser.add_argument(
            "--progress-jsonl",
            dest="progress_jsonl",
            default=None,
            metavar="PATH",
            help="Append structured utq.progress.v1 JSONL progress events to PATH",
        )


def json_progress(args: argparse.Namespace) -> contextlib.AbstractContextManager:
    """Silence nested progress renderers for JSON commands without changing encoder configs."""
    if getattr(args, "json", False):
        return cli_display_prefs(color_mode=get_color_mode(), quiet=True)
    return contextlib.nullcontext()


def resolve_progress_jsonl(args: argparse.Namespace, ctx: str) -> pathlib.Path | None:
    """Validate and resolve optional `--progress-jsonl PATH` via `assert_safe_output_file`."""
    raw = getattr(args, "progress_jsonl", None)
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        raise CliUsageError("--progress-jsonl must not be empty")
    from ._core.paths import assert_safe_output_file

    p = pathlib.Path(s).expanduser()
    try:
        assert_safe_output_file(p, ctx)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    try:
        st = os.stat(p)
    except FileNotFoundError:
        return p
    if not stat.S_ISREG(st.st_mode):
        raise CliUsageError(f"--progress-jsonl must be a regular file: {p}")
    if st.st_nlink > 1:
        raise CliUsageError(f"--progress-jsonl refuses multiply linked file (st_nlink={st.st_nlink}): {p}")
    return p


def add_vram_budget_flags(
    parser: argparse.ArgumentParser,
    *,
    device_memory_group: Any | None = None,
    target_conflict_help: str | None = None,
) -> None:
    """Attach vLLM/UTQ-native OOM-safe hardware-budget planning flags."""
    grp = parser.add_argument_group("Hardware memory budget options")
    dm_target = device_memory_group if device_memory_group is not None else grp
    conflict_note = (
        target_conflict_help
        if target_conflict_help is not None
        else "mutually exclusive with --target-gib/--target-bytes"
    )
    dm_target.add_argument(
        "--device-memory-gib",
        dest="device_memory_gib",
        type=float,
        default=None,
        metavar="GIB",
        help=f"Per-device VRAM or Apple Silicon unified memory budget in GiB ({conflict_note})",
    )
    grp.add_argument(
        "--max-model-len",
        dest="max_model_len",
        type=int,
        default=None,
        metavar="INT",
        help="Maximum sequence length for KV-cache budgeting (default: 8192 when --device-memory-gib is set)",
    )
    grp.add_argument(
        "-tp",
        "--tensor-parallel-size",
        dest="tensor_parallel_size",
        type=int,
        default=None,
        metavar="INT",
        help=(
            "Number of tensor-parallel devices sharing weights and KV cache "
            "(default: 1 when --device-memory-gib is set)"
        ),
    )
    grp.add_argument(
        "--kv-cache-dtype",
        dest="kv_cache_dtype",
        choices=("fp8", "auto", "bf16"),
        default=None,
        help=(
            "KV-cache element dtype for memory budgeting: fp8, auto, or bf16 "
            "(default: fp8 when --device-memory-gib is set)"
        ),
    )
    grp.add_argument(
        "--gpu-memory-utilization",
        dest="gpu_memory_utilization",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Usable fraction of device memory in [0.10, 0.99] (default: 0.90 when --device-memory-gib is set)",
    )
    grp.add_argument(
        "--reserve-gib",
        dest="reserve_gib",
        type=float,
        default=None,
        metavar="GIB",
        help="Optional per-device CUDA/MLX runtime and activation overhead reserve override in GiB",
    )


def resolve_single_value(
    *pairs: tuple[str, Any],
    required: bool = True,
    missing_message: str | None = None,
) -> Any:
    """Resolve a single option across positional/canonical/alias forms, rejecting conflicts."""
    present: list[tuple[str, Any]] = [(label, val) for label, val in pairs if val is not None]
    if len(present) > 1:
        names = " and ".join(label for label, _ in present)
        raise CliUsageError(f"specify only one of {names}, not both")
    if not present:
        if required:
            if missing_message:
                raise CliUsageError(missing_message)
            first = pairs[0][0] if pairs else "argument"
            raise CliUsageError(f"{first} is required")
        return None
    return present[0][1]


def parse_cuda_device_id(raw: str | int, flag: str = "--device") -> int:
    """Parse a CUDA GPU index from `0` or `cuda:0` (rejects negative/invalid values)."""
    s = str(raw).strip()
    if s.lower().startswith("cuda:"):
        s = s[5:].strip()
    if not s or not s.isdigit():
        raise CliUsageError(f"invalid {flag} {raw!r}: expected a GPU index like '0' or 'cuda:0'")
    return int(s)


def parse_calibrate_device(
    raw: str | None,
    gpus: list[int] | None = None,
    *,
    hessians_only: bool = False,
    allow_mps_inline: bool = False,
    flag: str = "--device",
) -> tuple[str | None, int]:
    """Validate and normalize `--device` for `utq calibrate`.

    Returns `(device_spec, device_id)` where `device_spec` is `None` (auto), `'auto'`,
    `'cuda:N'`, `'mps'`, or `'cpu'`. Non-CUDA backends require `--hessians-only` unless `allow_mps_inline=True`.
    """
    if raw is not None and gpus is not None:
        raise CliUsageError("cannot combine --device and --gpus; pass either --device ... or --gpus 0,1")
    if gpus is not None:
        return None, int(gpus[0])
    if raw is None:
        return None, 0
    s = str(raw).strip().lower()
    if s == "auto":
        return "auto", 0
    if s in ("mps", "mps:0", "metal"):
        if not hessians_only and not allow_mps_inline:
            raise CliUsageError(
                f"{flag} {raw!r} requires --hessians-only --save-hessians-dir DIR; "
                "run 'utq quantize --device metal --hessian-dir DIR ...' next to encode on Apple Silicon"
            )
        return "mps", 0
    if s == "cpu":
        if not hessians_only:
            raise CliUsageError(f"{flag} 'cpu' requires --hessians-only --save-hessians-dir DIR")
        return "cpu", 0
    if s == "cuda":
        return "cuda:0", 0
    if s.startswith("cuda:") or s.isdigit():
        gid = parse_cuda_device_id(raw, flag)
        return f"cuda:{gid}", gid
    raise CliUsageError(
        f"invalid {flag} {raw!r}: expected 'auto', 'cuda', 'cuda:N', 'N', 'mps', 'metal', or 'cpu'"
    )


def parse_quantize_device(
    raw: str | None,
    gpus: list[int] | None = None,
    flag: str = "--device",
) -> tuple[str, int | None]:
    """Validate and normalize `--device` for `utq quantize`.

    Returns `(kind, explicit_cuda_idx)` where `kind` is `'auto'`, `'cuda'`, or `'metal'`.
    Raises `CliUsageError` on invalid device values or conflicts with `--gpus`.
    """
    try:
        return parse_quantize_device_spec(raw, gpus, flag=flag)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc


def normalize_torch_device(raw: str | None, flag: str = "--device") -> str | None:
    """Normalize a PyTorch device flag accepting `0`, `cuda:0`, `cpu`, `mps`, `auto`, etc."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        raise CliUsageError(f"{flag} must not be empty (expected e.g. '0', 'cuda:0', 'mps', or 'cpu')")
    if s.isdigit():
        return f"cuda:{int(s)}"
    if s.startswith("-") and s[1:].isdigit():
        raise CliUsageError(f"invalid {flag} {raw!r}: GPU index must be >= 0")
    low = s.lower()
    if low in ("auto", "cpu", "cuda", "mps", "metal"):
        return "mps" if low == "metal" else low
    if low == "mps:0":
        return "mps"
    if low.startswith("cuda:"):
        idx = low[5:].strip()
        if not idx or not idx.isdigit():
            raise CliUsageError(f"invalid {flag} {raw!r}: expected 'cuda:<non-negative-int>'")
        return f"cuda:{int(idx)}"
    return low


def parse_layer_spec(spec: str | None, flag: str = "--layers") -> list[int] | None:
    """Parse a layer index list/range spec (e.g. `0-3,19,24-25`), rejecting descending/empty ranges."""
    if spec is None:
        return None
    raw = str(spec).strip()
    if not raw:
        raise CliUsageError(f"{flag} must not be empty (expected e.g. '0-3,19' or '0,1,2')")
    out: list[int] = []
    seen: set[int] = set()
    for seg in raw.split(","):
        tok = seg.strip()
        if not tok:
            raise CliUsageError(f"invalid {flag} {spec!r}: empty range segment")
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2:
                raise CliUsageError(f"invalid {flag} {spec!r}: malformed range {tok!r}")
            lo_s, hi_s = parts[0].strip(), parts[1].strip()
            if not lo_s.isdigit() or not hi_s.isdigit():
                raise CliUsageError(
                    f"invalid {flag} {spec!r}: range bounds must be non-negative integers in {tok!r}"
                )
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise CliUsageError(f"invalid {flag} {spec!r}: descending range {tok!r} ({lo} > {hi})")
            for idx in range(lo, hi + 1):
                if idx in seen:
                    raise CliUsageError(f"invalid {flag} {spec!r}: overlapping/duplicate layer {idx}")
                seen.add(idx)
                out.append(idx)
        else:
            if not tok.isdigit():
                raise CliUsageError(
                    f"invalid {flag} {spec!r}: layer index must be a non-negative integer, got {tok!r}"
                )
            idx = int(tok)
            if idx in seen:
                raise CliUsageError(f"invalid {flag} {spec!r}: overlapping/duplicate layer {idx}")
            seen.add(idx)
            out.append(idx)
    if not out:
        raise CliUsageError(f"{flag} produced an empty layer list")
    return out


def validate_explicit_local_path(raw: str | None, label: str = "model path") -> None:
    """Fail closed (exit 2) when an explicit local filesystem path does not exist on disk."""
    if raw is None:
        return
    s = str(raw).strip()
    if not s:
        return
    p = pathlib.Path(s).expanduser()
    is_local = (
        p.is_absolute()
        or s in (".", "..")
        or s.startswith(("./", "../", "~"))
        or s.count("/") > 1
        or "\\" in s
    )
    if is_local and not p.exists():
        raise CliUsageError(f"local {label} does not exist: {raw}")


def set_external_env_default(name: str, default: str) -> str:
    """Set a non-UTQ runtime environment default (e.g. `MLX_*`) only when unset or blank."""
    cur = env_str(name)
    if cur is not None:
        return cur
    os.environ[name] = default
    return default


def render_plan(
    plan: dict[str, Any],
    *,
    saved_path: str | None = None,
    verbose: bool = False,
    color: bool | None = None,
    width: int | None = None,
    stream: Any = None,
) -> str:
    """Render single-target or multi-target `utq plan` output (delegates to `utq.cli.plan_render`)."""
    from .cli.plan_render import render_plan as _render_plan

    return _render_plan(
        plan,
        saved_path=saved_path,
        verbose=verbose,
        color=color,
        width=width,
        stream=stream,
    )
