# SPDX-License-Identifier: Apache-2.0
"""utq._cli_util — Shared stdlib-only CLI validation, ANSI-16 styling, and plan render facade."""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys
from typing import Any

from ._core.env import env_str, parse_quantize_device_spec
from ._core.geometry import GIB

MIB = 1024 ** 2
KIB = 1024

_RESET = "\x1b[0m"

# Standard 16-color ANSI SGR styles ONLY (no 24-bit RGB; works cleanly on light & dark terminals).
_SGR_CODES: dict[str, str] = {
    "bold": "1",
    "dim": "2",
    "red": "31",
    "red_bold": "1;31",
    "green": "32",
    "green_bold": "1;32",
    "yellow": "33",
    "yellow_bold": "1;33",
    "magenta": "35",
    "magenta_bold": "1;35",
    "cyan": "36",
    "cyan_bold": "1;36",
}


class CliUsageError(Exception):
    """CLI argument or usage error (exits with status code 2)."""


def use_color(stream: Any = None) -> bool:
    """Return True only for interactive TTYs when NO_COLOR is unset and TERM != dumb."""
    if env_str("NO_COLOR") is not None:
        return False
    if (env_str("TERM", "") or "").lower() == "dumb":
        return False
    st = sys.stdout if stream is None else stream
    return bool(hasattr(st, "isatty") and st.isatty())


def terminal_width(fallback: int = 96) -> int:
    """Return detected terminal column count (fallback when unavailable)."""
    return int(shutil.get_terminal_size((fallback, 24)).columns)


def sgr(text: str, style: str, *, enabled: bool) -> str:
    """Wrap `text` in a standard 16-color ANSI SGR code when `enabled` is True."""
    if not enabled or not style:
        return text
    code = _SGR_CODES.get(style)
    if not code:
        return text
    return f"\x1b[{code}m{text}{_RESET}"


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


def add_debug_flag(parser: argparse.ArgumentParser) -> None:
    """Allow `--debug` after a subcommand without clobbering the root `--debug` flag."""
    parser.add_argument(
        "--debug",
        action="store_true",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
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
    flag: str = "--device",
) -> tuple[str | None, int]:
    """Validate and normalize `--device` for `utq calibrate`.

    Returns `(device_spec, device_id)` where `device_spec` is `None` (auto), `'auto'`,
    `'cuda:N'`, `'mps'`, or `'cpu'`. Non-CUDA backends require `--hessians-only`.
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
        if not hessians_only:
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
    """Normalize a PyTorch device flag accepting `0`, `cuda:0`, `cpu`, `mps`, etc."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        raise CliUsageError(f"{flag} must not be empty (expected e.g. '0', 'cuda:0', or 'cpu')")
    if s.isdigit():
        return f"cuda:{int(s)}"
    if s.startswith("-") and s[1:].isdigit():
        raise CliUsageError(f"invalid {flag} {raw!r}: GPU index must be >= 0")
    low = s.lower()
    if low.startswith("cuda:"):
        idx = low[5:].strip()
        if not idx or not idx.isdigit():
            raise CliUsageError(f"invalid {flag} {raw!r}: expected 'cuda:<non-negative-int>'")
        return f"cuda:{int(idx)}"
    return s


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
