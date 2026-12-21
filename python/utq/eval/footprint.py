# SPDX-License-Identifier: Apache-2.0
"""Artifact disk footprint, file SHA-256, device-accurate VRAM monitor, and provenance helpers."""
from __future__ import annotations

import hashlib
import importlib.metadata
import pathlib
import platform
import re
import subprocess
import sys
import threading
from typing import Any

from .._core.shard_prov import write_text_atomic as _core_write_text_atomic


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def measure_disk_footprint(path: pathlib.Path) -> dict[str, Any]:
    """Measure all-in disk footprint + quantized shards + host-RAM tables cleanly."""
    if not path.exists():
        return {
            "disk_total_bytes": None,
            "disk_total_gib": None,
            "weight_files_bytes": None,
            "weight_files_gib": None,
            "quantized_utq_shards_gib": None,
            "host_ram_tables_gib": None,
        }
    if path.is_file():
        m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
        if m:
            prefix, _idx, total = m.group(1), m.group(2), int(m.group(3))
            parts = sorted(path.parent.glob(f"{prefix}-*-of-{total:05d}.gguf"))
            tot_b = sum(p.stat().st_size for p in parts)
            return {
                "disk_total_bytes": tot_b,
                "disk_total_gib": round(tot_b / (1024**3), 4),
                "weight_files_bytes": tot_b,
                "weight_files_gib": round(tot_b / (1024**3), 4),
                "quantized_utq_shards_gib": None,
                "host_ram_tables_gib": 0.0,
            }
        sz = path.stat().st_size
        return {
            "disk_total_bytes": sz,
            "disk_total_gib": round(sz / (1024**3), 4),
            "weight_files_bytes": sz,
            "weight_files_gib": round(sz / (1024**3), 4),
            "quantized_utq_shards_gib": None,
            "host_ram_tables_gib": 0.0,
        }

    tot_b = 0
    weight_b = 0
    host_tbl_b = 0
    utq_shard_b = 0
    for p in path.rglob("*"):
        if not p.is_file() or ".cache" in p.relative_to(path).parts:
            continue
        sz = p.stat().st_size
        tot_b += sz
        low = p.name.lower()
        if any(low.endswith(ext) for ext in (".safetensors", ".gguf", ".bin")):
            weight_b += sz
            if any(k in low for k in ("ngram_embedding", "ple_table", "per_layer_embed", "host_table")):
                host_tbl_b += sz
            if "utq" in low and "passthrough" not in low and low.endswith(".safetensors"):
                utq_shard_b += sz

    return {
        "disk_total_bytes": tot_b,
        "disk_total_gib": round(tot_b / (1024**3), 4),
        "weight_files_bytes": weight_b,
        "weight_files_gib": round(weight_b / (1024**3), 4),
        "quantized_utq_shards_gib": round(utq_shard_b / (1024**3), 4) if utq_shard_b else None,
        "host_ram_tables_gib": round(host_tbl_b / (1024**3), 4),
    }


def _device_vram_used_bytes(device: str) -> int | None:
    """Return exact device-level VRAM used in bytes via `torch.cuda.mem_get_info(device)`."""
    import torch

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.init()
        free_b, total_b = torch.cuda.mem_get_info(device)
        return int(total_b - free_b)
    return None


def _device_vram_used_gib(device: str) -> float | None:
    used_b = _device_vram_used_bytes(device)
    return round(used_b / (1024**3), 4) if used_b is not None else None


def _resolve_cuda_device_uuid(device: str) -> str | None:
    """Return `GPU-<uuid>` for `nvidia-smi --id` via PyTorch device properties (never raw index)."""
    try:
        import torch

        if not (torch.cuda.is_available() and str(device).startswith("cuda")):
            return None
        props = torch.cuda.get_device_properties(device)
        uuid_obj = getattr(props, "uuid", None)
        if uuid_obj is None:
            return None
        raw = str(uuid_obj).strip()
        if not raw:
            return None
        return raw if raw.startswith("GPU-") else f"GPU-{raw}"
    except Exception:
        return None


class _VramMonitor:
    """Device-accurate peak VRAM sampler using `torch.cuda.mem_get_info(device)`.

    Properly honors `CUDA_VISIBLE_DEVICES` and exact torch device index, tracks pre-load
    baseline deltas (`used_before_bytes`, `peak_used_bytes`, `peak_delta_bytes`), and
    optionally cross-checks `nvidia-smi` ONLY by exact GPU UUID (never raw torch index).
    """

    def __init__(
        self,
        device: str = "cuda:0",
        *,
        used_before_bytes: int | None = None,
        initial_used_bytes: int | None = None,
        interval_s: float = 0.1,
        enable_nvidia_smi: bool = True,
    ) -> None:
        self.device = str(device)
        self.used_before_bytes = int(used_before_bytes) if used_before_bytes is not None else None
        self.interval_s = float(interval_s)
        self.enable_nvidia_smi = bool(enable_nvidia_smi)
        self.gpu_uuid: str | None = _resolve_cuda_device_uuid(self.device) if self.enable_nvidia_smi else None
        self.peak_used_bytes: int = int(initial_used_bytes) if initial_used_bytes is not None else 0
        self.nvidia_smi_peak_mib: float = 0.0
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    @property
    def peak_delta_bytes(self) -> int | None:
        if self.used_before_bytes is None or self.peak_used_bytes <= 0:
            return None
        return max(0, int(self.peak_used_bytes) - int(self.used_before_bytes))

    def _poll_torch_bytes(self) -> int | None:
        try:
            return _device_vram_used_bytes(self.device)
        except Exception:
            return None

    def _poll_nvidia_smi_mib(self) -> float:
        if not self.gpu_uuid:
            return 0.0
        try:
            q = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_uuid}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if q.returncode == 0 and q.stdout.strip():
                return float(q.stdout.strip().splitlines()[0])
        except Exception:
            pass
        return 0.0

    def _sample_once(self) -> None:
        used_b = self._poll_torch_bytes()
        if used_b is not None and used_b > self.peak_used_bytes:
            self.peak_used_bytes = used_b
        if self.gpu_uuid:
            mib = self._poll_nvidia_smi_mib()
            if mib > self.nvidia_smi_peak_mib:
                self.nvidia_smi_peak_mib = mib

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "_VramMonitor":
        self._sample_once()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=2)
        self._sample_once()


def _collect_installed_versions() -> dict[str, str | None]:
    """Collect installed Python & ML dependency versions for report provenance."""
    from .. import __version__ as utq_version

    def _pkg_ver(name: str) -> str | None:
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__version__", None):
            return str(mod.__version__)
        try:
            return str(importlib.metadata.version(name))
        except Exception:
            return None

    return {
        "python": platform.python_version(),
        "torch": _pkg_ver("torch"),
        "transformers": _pkg_ver("transformers"),
        "safetensors": _pkg_ver("safetensors"),
        "utq": str(utq_version),
    }


def _write_text_atomic(dst: pathlib.Path, content: str) -> None:
    _core_write_text_atomic(dst, content)


__all__ = [
    "_VramMonitor",
    "_collect_installed_versions",
    "_device_vram_used_bytes",
    "_device_vram_used_gib",
    "_resolve_cuda_device_uuid",
    "_write_text_atomic",
    "measure_disk_footprint",
    "sha256_file",
]
