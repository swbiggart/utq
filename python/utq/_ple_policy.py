# SPDX-License-Identifier: Apache-2.0
"""Shared Linux disk-backed mmap NF4 PLE policy (stdlib-only, used by doctor, serve, and vLLM)."""
from __future__ import annotations

import pathlib

from ._core.env import env_str

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})
_VLLM_PLE_MMAP_AUTO_TOTAL_GIB = 24.0
_VLLM_PLE_MMAP_AUTO_AVAIL_GIB = 15.0
_VLLM_PLE_MMAP_AUTO_INT8_TOTAL_GIB = 32.0
_VLLM_PLE_MMAP_AUTO_INT8_AVAIL_GIB = 25.0


def linux_host_ram_gib() -> tuple[float | None, float | None]:
    """Read `(MemTotal, MemAvailable)` in GiB from `/proc/meminfo`, or `(None, None)` off-Linux."""
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    total_kb: int | None = None
    avail_kb: int | None = None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    except Exception:
        return None, None
    tot = round(total_kb / (1024.0 * 1024.0), 2) if total_kb is not None else None
    avail = round(avail_kb / (1024.0 * 1024.0), 2) if avail_kb is not None else None
    return tot, avail


def resolve_vllm_ple_mmap(
    cli_mode: str = "auto",
    *,
    total_gib: float | None = None,
    avail_gib: float | None = None,
    ple_dtype: str | None = None,
) -> tuple[bool, str]:
    """Resolve Linux disk-backed mmap quantized PLE mode consistently across doctor, serve, and vLLM.

    Precedence: explicit CLI (`on`/`off`) -> `UTQ_VLLM_PLE_MMAP` env -> auto host RAM thresholds.
    `int8_gs64` tables are ~2x larger than `nf4_gs64` and use higher RAM floors (32 GiB total / 25 GiB avail).
    Returns `(enabled, reason)`.
    """
    mode = str(cli_mode or "auto").strip().lower()
    if mode in ("on", "1", "true", "yes"):
        return True, "cli"
    if mode in ("off", "0", "false", "no"):
        return False, "cli"
    raw_env = (env_str("UTQ_VLLM_PLE_MMAP") or "auto").strip().lower()
    if raw_env in _TRUE_TOKENS:
        return True, "env"
    if raw_env in _FALSE_TOKENS:
        return False, "env"
    if str(ple_dtype or "").strip().lower() == "int8_gs64":
        min_total, min_avail = _VLLM_PLE_MMAP_AUTO_INT8_TOTAL_GIB, _VLLM_PLE_MMAP_AUTO_INT8_AVAIL_GIB
    else:
        min_total, min_avail = _VLLM_PLE_MMAP_AUTO_TOTAL_GIB, _VLLM_PLE_MMAP_AUTO_AVAIL_GIB
    if total_gib is not None and float(total_gib) < min_total:
        return True, "auto_low_total_ram"
    if avail_gib is not None and float(avail_gib) < min_avail:
        return True, "auto_low_avail_ram"
    return False, "auto_pinned"
