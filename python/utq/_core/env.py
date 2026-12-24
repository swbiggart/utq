# SPDX-License-Identifier: Apache-2.0
"""Single-owner `UTQ_*` environment variable parsing (`"" == unset`, stdlib-only)."""
from __future__ import annotations

import contextlib
import os
import pathlib
from typing import Iterator

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_SECURITY_TRUE_TOKENS = frozenset({"1", "true", "yes"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})


def env_str(name: str, default: str | None = None) -> str | None:
    """Read an environment variable treating empty or whitespace-only values as unset."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def env_bool(name: str, default: bool = False, *, strict: bool = False) -> bool:
    """Parse a boolean environment variable (`"" == unset` -> `default`)."""
    raw = env_str(name)
    if raw is None:
        return default
    low = raw.lower()
    if low in _TRUE_TOKENS:
        return True
    if low in _FALSE_TOKENS:
        return False
    if strict:
        raise ValueError(f"Invalid boolean for {name}={raw!r} (expected 1/0/true/false/yes/no/on/off)")
    return False


def env_int(
    name: str,
    default: int | None = None,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    strict: bool = True,
) -> int | None:
    """Parse an integer environment variable (`"" == unset` -> `default`)."""
    raw = env_str(name)
    if raw is None:
        return default
    try:
        val = int(raw, 10)
    except ValueError as exc:
        if strict:
            raise ValueError(f"Invalid integer for {name}={raw!r}") from exc
        return default
    if min_value is not None and val < min_value:
        if strict:
            raise ValueError(f"{name}={val} must be >= {min_value}")
        return min_value
    if max_value is not None and val > max_value:
        if strict:
            raise ValueError(f"{name}={val} must be <= {max_value}")
        return max_value
    return val


def env_path(
    name: str,
    default: str | pathlib.Path | None = None,
    *,
    expanduser: bool = True,
) -> pathlib.Path | None:
    """Parse a filesystem path environment variable (`"" == unset` -> `default`)."""
    raw = env_str(name)
    if raw is None:
        if default is None:
            return None
        p = pathlib.Path(default)
        return p.expanduser() if expanduser else p
    p = pathlib.Path(raw)
    return p.expanduser() if expanduser else p


def env_cache_dir() -> pathlib.Path:
    """Return canonical UTQ cache directory (`UTQ_CACHE_DIR` with `"" == unset` -> `~/.cache/utq`)."""
    p = env_path("UTQ_CACHE_DIR")
    if p is not None:
        return p
    return pathlib.Path.home() / ".cache" / "utq"


def env_src_dir() -> pathlib.Path | None:
    """Return optional `UTQ_SRC_DIR` override path (`"" == unset`)."""
    return env_path("UTQ_SRC_DIR")


def env_base_model_dir() -> pathlib.Path | None:
    """Return optional `UTQ_BASE_MODEL_DIR` override path (`"" == unset`)."""
    return env_path("UTQ_BASE_MODEL_DIR")


def env_allow_unverified_base() -> bool:
    """Return True iff `UTQ_ALLOW_UNVERIFIED_BASE` is in exact 0.1.0 `('1', 'true', 'yes')`."""
    raw = env_str("UTQ_ALLOW_UNVERIFIED_BASE")
    return raw is not None and raw.lower() in _SECURITY_TRUE_TOKENS


def env_copy() -> dict[str, str]:
    """Return a shallow copy of the current process environment dictionary."""
    return dict(os.environ)


def env_ci_active() -> bool:
    """Return True when running inside a CI environment (`CI` truthy or `GITHUB_ACTIONS` set)."""
    if env_bool("CI", default=False):
        return True
    return env_str("GITHUB_ACTIONS") is not None


def env_force_color() -> bool:
    """Return True when `FORCE_COLOR` or `CLICOLOR_FORCE` is non-empty and not `'0'`."""
    for var in ("FORCE_COLOR", "CLICOLOR_FORCE"):
        raw = env_str(var)
        if raw is not None and raw != "0":
            return True
    return False


def parse_quantize_device_spec(
    raw: str | None,
    gpus: list[int] | None = None,
    flag: str = "--device",
) -> tuple[str, int | None]:
    """Validate and normalize `--device` for `utq quantize` (stdlib-only, raises `ValueError`).

    Returns `(kind, explicit_cuda_idx)` where `kind` is `'auto'`, `'cuda'`, or `'metal'`.
    """
    if raw is None:
        return "auto", None
    s = str(raw).strip().lower()
    if s == "auto":
        return "auto", None
    if s in ("metal", "mps", "mps:0"):
        if gpus:
            raise ValueError(f"--gpus cannot be combined with {flag} metal/mps")
        return "metal", None
    if s == "cuda":
        return "cuda", None
    if s.startswith("cuda:"):
        idx_s = s[5:].strip()
        if not idx_s or not idx_s.isdigit():
            raise ValueError(f"invalid {flag} {raw!r}: expected 'cuda:<non-negative-int>'")
        if gpus:
            raise ValueError(f"--gpus cannot be combined with {flag} cuda:N")
        return "cuda", int(idx_s)
    raise ValueError(
        f"invalid {flag} {raw!r}: expected 'auto', 'cuda', 'cuda:N', 'metal', or 'mps'"
    )


@contextlib.contextmanager
def temporary_env(updates: dict[str, str]) -> Iterator[None]:
    """Temporarily set environment variables and restore prior values on exit."""
    prev = {k: os.environ.get(k) for k in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


__all__ = [
    "env_allow_unverified_base",
    "env_base_model_dir",
    "env_bool",
    "env_cache_dir",
    "env_ci_active",
    "env_copy",
    "env_force_color",
    "env_int",
    "env_path",
    "env_src_dir",
    "env_str",
    "parse_quantize_device_spec",
    "temporary_env",
]
