# SPDX-License-Identifier: Apache-2.0
"""Zero-download hardware advisor and runtime pre-flight check (`utq doctor`, stdlib-only)."""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
from typing import Any

from .._cli_util import CliUsageError
from .._core.env import env_str
from .._ple_policy import linux_host_ram_gib, resolve_vllm_ple_mmap

# Published Qwen4-35B-A3B checkpoint slots (exact verified footprints from docs/hardware-guide.md).
PUBLISHED_SLOTS: tuple[dict[str, Any], ...] = (
    {
        "slug": "5.0bpw-23G",
        "repo": "swbiggart/Qwen4-35B-A3B-UTQ-5.0bpw-23G",
        "bpw": 5.0,
        "non_ple_gib": 22.92,
        "disk_gib": 33.05,
        "min_vram_vlm_gib": 30.0,
        "min_vram_lm_gib": 28.0,
        "min_mac_ram_gib": 48.0,
        "layout": "uniform (K=1)",
    },
    {
        "slug": "4.7bpw-22G",
        "repo": "swbiggart/Qwen4-35B-A3B-UTQ-4.7bpw-22G",
        "bpw": 4.72,
        "non_ple_gib": 21.88,
        "disk_gib": 32.02,
        "min_vram_vlm_gib": 28.0,
        "min_vram_lm_gib": 26.0,
        "min_mac_ram_gib": 48.0,
        "layout": "per_expert_bpw (K=2)",
    },
    {
        "slug": "4.0bpw-19G",
        "repo": "swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G",
        "bpw": 4.0,
        "non_ple_gib": 19.04,
        "disk_gib": 29.17,
        "min_vram_vlm_gib": 25.0,
        "min_vram_lm_gib": 22.5,
        "min_mac_ram_gib": 36.0,
        "layout": "per_expert_bpw (K=2)",
    },
    {
        "slug": "3.6bpw-18G",
        "repo": "swbiggart/Qwen4-35B-A3B-UTQ-3.6bpw-18G",
        "bpw": 3.59,
        "non_ple_gib": 17.48,
        "disk_gib": 27.62,
        "min_vram_vlm_gib": 22.0,
        "min_vram_lm_gib": 20.5,
        "min_mac_ram_gib": 32.0,
        "layout": "per_expert_bpw (K=2)",
    },
    {
        "slug": "3.0bpw-16G",
        "repo": "swbiggart/Qwen4-35B-A3B-UTQ-3.0bpw-16G",
        "bpw": 3.0,
        "non_ple_gib": 15.29,
        "disk_gib": 25.42,
        "min_vram_vlm_gib": 20.0,
        "min_vram_lm_gib": 18.5,
        "min_mac_ram_gib": 24.0,
        "layout": "uniform (K=1)",
    },
    {
        "slug": "2.0bpw-12G",
        "repo": "swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G",
        "bpw": 2.0,
        "non_ple_gib": 11.40,
        "disk_gib": 21.54,
        "min_vram_vlm_gib": 16.5,
        "min_vram_lm_gib": 14.5,
        "min_mac_ram_gib": 16.0,
        "layout": "uniform (K=1)",
    },
)

_VERIFIED_SMS = frozenset({"sm_80", "sm_86", "sm_89", "sm_90", "sm_120"})
_WHEEL_COMPILED_SMS = frozenset({"sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"})
_COMPAT_CUBIN_SMS = frozenset({"sm_103"})
_SOURCE_JIT_SMS = frozenset({"sm_121"})
_SUPPORTED_SMS = _WHEEL_COMPILED_SMS | _COMPAT_CUBIN_SMS | _SOURCE_JIT_SMS
_NF4_PLE_TABLE_GIB = 10.13
_PINNED_PLE_HOST_RSS_GIB = 15.0
_MMAP_PLE_HOST_RSS_GIB = 4.0
_CUDA_RUNTIME_OVERHEAD_GIB = 1.3
_VISION_ENCODER_GIB = 0.95


def _run_cmd(cmd: list[str], timeout: int = 5) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _probe_cublas_available() -> str | None:
    for lib_name in ("libcublas.so.13", "libcublas.so.12", "libcublas.so"):
        try:
            handle = ctypes.CDLL(lib_name)
            if hasattr(handle, "cublasGemmGroupedBatchedEx"):
                return lib_name
        except OSError:
            continue
    return None


def _probe_vllm_plugin_registered() -> bool:
    try:
        eps = importlib.metadata.entry_points()
        if hasattr(eps, "select"):
            found = list(eps.select(group="vllm.general_plugins"))
        else:
            found = list(eps.get("vllm.general_plugins", ()))  # type: ignore[union-attr]
        return any(getattr(ep, "name", "") == "utq" for ep in found)
    except Exception:
        return False


def _detect_nvidia_gpus() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            vram_gib = round(float(parts[1]) / 1024.0, 2)
        except ValueError:
            vram_gib = 0.0
        cc = parts[2].replace(".", "")
        sm = f"sm_{cc}" if cc.isdigit() else parts[2]
        gpus.append({"name": parts[0], "vram_gib": vram_gib, "sm": sm, "driver": parts[3]})
    return gpus


def _detect_macos_hw() -> dict[str, Any]:
    mem_raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
    ram_gib = round(int(mem_raw) / float(1 << 30), 2) if (mem_raw and mem_raw.isdigit()) else None
    chip = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon"
    wired_raw = _run_cmd(["sysctl", "-n", "iogpu.wired_limit_mb"])
    wired_limit_mb = int(wired_raw) if (wired_raw and wired_raw.lstrip("-").isdigit()) else None
    swap_raw = _run_cmd(["sysctl", "-n", "vm.swapusage"]) or ""
    swap_used_mb: float | None = None
    m = re.search(r"used\s*=\s*([0-9.]+)([MGT])", swap_raw)
    if m:
        val = float(m.group(1))
        unit = m.group(2)
        swap_used_mb = val if unit == "M" else (val * 1024.0 if unit == "G" else val * 1024.0 * 1024.0)
    return {
        "chip": chip,
        "ram_gib": ram_gib,
        "wired_limit_mb": wired_limit_mb,
        "swap_used_mb": round(swap_used_mb, 1) if swap_used_mb is not None else None,
    }


def detect_hardware(
    *,
    platform_override: str = "auto",
    vram_gib: float | None = None,
    ram_gib: float | None = None,
    sm_override: str | None = None,
) -> dict[str, Any]:
    """Collect local GPU, RAM, runtime, and disk telemetry without downloading weights."""
    sys_name = platform.system()
    arch = platform.machine().lower()
    is_apple = sys_name == "Darwin" and arch in ("arm64", "aarch64")
    gpus = _detect_nvidia_gpus()

    eff_platform = platform_override
    if eff_platform == "auto":
        if vram_gib is not None or sm_override is not None:
            eff_platform = "cuda"
        elif gpus:
            eff_platform = "cuda"
        elif is_apple:
            eff_platform = "macos"
        else:
            eff_platform = "cuda"

    disk_free_gib = round(shutil.disk_usage(os.getcwd()).free / float(1 << 30), 2)
    info: dict[str, Any] = {
        "platform": eff_platform,
        "os": sys_name,
        "arch": arch,
        "python": platform.python_version(),
        "disk_free_gib": disk_free_gib,
        "warnings": [],
    }

    if eff_platform == "cuda":
        gpu0 = gpus[0] if gpus else {}
        eff_vram = float(vram_gib) if vram_gib is not None else float(gpu0.get("vram_gib") or 0.0)
        eff_sm = sm_override.lower() if sm_override else str(gpu0.get("sm") or "")
        if eff_sm and not eff_sm.startswith("sm_"):
            eff_sm = f"sm_{eff_sm.replace('.', '')}"
        tot_ram, avail_ram = linux_host_ram_gib()
        eff_ram = float(ram_gib) if ram_gib is not None else tot_ram
        eff_avail_ram = None if ram_gib is not None else avail_ram
        cublas_lib = _probe_cublas_available() if sys_name == "Linux" else None
        vllm_ver = _pkg_version("vllm")
        info.update(
            {
                "gpu_name": gpu0.get("name") or ("Manual NVIDIA GPU" if vram_gib is not None else "Not detected"),
                "gpu_count": len(gpus) if gpus else (1 if vram_gib is not None else 0),
                "vram_gib": eff_vram,
                "sm": eff_sm or "unknown",
                "driver": gpu0.get("driver") or "unknown",
                "host_ram_gib": eff_ram,
                "host_ram_avail_gib": eff_avail_ram,
                "vllm_version": vllm_ver,
                "vllm_plugin_registered": _probe_vllm_plugin_registered(),
                "cublas_grouped_prefill_lib": cublas_lib,
                "nvcc_present": shutil.which("nvcc") is not None,
                "ple_mmap_env": env_str("UTQ_VLLM_PLE_MMAP") or "auto",
            }
        )
        if eff_sm and eff_sm != "unknown":
            if eff_sm not in _SUPPORTED_SMS:
                info["warnings"].append(
                    f"Compute capability {eff_sm} is below Ampere (sm_80) or unsupported by UTQ CUDA kernels."
                )
            elif eff_sm in _SOURCE_JIT_SMS:
                info["warnings"].append(
                    f"{eff_sm} compiles from source via sdist + nvcc JIT (not in the x86_64 wheel fatbin)."
                )
            elif eff_sm in _COMPAT_CUBIN_SMS:
                info["warnings"].append(
                    f"{eff_sm} reuses the binary-compatible sm_100 cubin; run `utq bench` after launch."
                )
            elif eff_sm not in _VERIFIED_SMS:
                info["warnings"].append(
                    f"{eff_sm} is compiled into the x86_64 wheel fatbin but not yet hardware-verified on physical "
                    "silicon for K=2; run `utq bench` after launch."
                )
        if eff_ram is not None and eff_ram < 24.0:
            info["warnings"].append(
                f"Host RAM is {eff_ram:.1f} GiB (< 24 GiB); pinned NF4 PLE needs ~{_PINNED_PLE_HOST_RSS_GIB:.0f} GiB "
                "RSS. UTQ auto-enables disk-backed mmap NF4 PLE "
                f"(UTQ_VLLM_PLE_MMAP=auto, ~{_MMAP_PLE_HOST_RSS_GIB:.0f} GiB RSS)."
            )
        if vram_gib is None and not gpus:
            info["warnings"].append("No NVIDIA GPU detected via nvidia-smi; pass --vram-gib to size another host.")
        if sys_name == "Linux" and vllm_ver is None and vram_gib is None:
            info["warnings"].append("vLLM not installed in this environment (required for NVIDIA serving).")
        if sys_name == "Linux" and cublas_lib is None and gpus:
            info["warnings"].append(
                "libcublas.so.{13,12} not found on dynamic library path; long MoE prefill will use fused TC fallback."
            )
    else:
        manual_mac = (ram_gib is not None) or not is_apple
        mac = _detect_macos_hw() if not manual_mac else {"chip": "Apple Silicon (manual)", "ram_gib": None}
        eff_ram = float(ram_gib) if ram_gib is not None else mac.get("ram_gib")
        info.update(
            {
                "chip": mac.get("chip", "Apple Silicon"),
                "ram_gib": eff_ram,
                "wired_limit_mb": mac.get("wired_limit_mb"),
                "swap_used_mb": 0.0 if manual_mac else mac.get("swap_used_mb"),
                "omlx_installed": importlib.util.find_spec("omlx") is not None,
                "mlx_lm_version": _pkg_version("mlx-lm"),
                "mlx_vlm_version": _pkg_version("mlx-vlm"),
            }
        )
        if mac.get("wired_limit_mb") not in (None, 0):
            info["warnings"].append(
                f"iogpu.wired_limit_mb={mac['wired_limit_mb']} (non-zero); run "
                "`sudo sysctl iogpu.wired_limit_mb=0` before serving large checkpoints."
            )
        if (mac.get("swap_used_mb") or 0.0) > 64.0:
            info["warnings"].append(
                f"macOS swap is non-zero ({mac['swap_used_mb']:.1f} MiB); close memory-heavy apps before benchmarking."
            )
        if not info["omlx_installed"] and not info["mlx_lm_version"]:
            info["warnings"].append(
                'Neither oMLX nor mlx-lm is installed; install oMLX 0.8.7 or `pip install "utq[mlx,vlm]"`.'
            )

    if disk_free_gib < 28.0:
        info["warnings"].append(
            f"Only {disk_free_gib:.1f} GiB free on current volume; complete Qwen4 checkpoints need 22–34 GiB."
        )
    return info


def _pick_cuda_quick_pick(
    slots_out: list[dict[str, Any]], vram: float, *, lm_only: bool
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Select balanced quick-pick recommendation (matching docs/hardware-guide.md) and max-fitting slot."""
    fitting = [s for s in slots_out if s["status"] == "fits"]
    fitting_lm = [s for s in slots_out if s["status"] == "fits_lm_only"]
    max_fit = fitting[0] if fitting else (fitting_lm[0] if fitting_lm else None)
    if not fitting:
        return max_fit, max_fit
    by_slug = {s["slug"]: s for s in fitting}
    if not lm_only and 28.0 <= vram < 40.0 and "4.0bpw-19G" in by_slug:
        return by_slug["4.0bpw-19G"], max_fit
    return max_fit, max_fit


def _mac_resident_ple_ok(ram_gib: float, non_ple_gib: float, swap_used_mb: float | None) -> bool:
    """Mirror `utq.mlx.ple_nf4.want_resident_ple` auto residency guards (48 GiB, 0 swap, working set)."""
    if ram_gib < 48.0 or swap_used_mb is None or float(swap_used_mb) > 0.0:
        return False
    needed_gib = _NF4_PLE_TABLE_GIB + float(non_ple_gib) + 8.0
    working_set_gib = ram_gib * 0.75
    return needed_gib <= working_set_gib


def recommend_for_hardware(hw: dict[str, Any], *, lm_only: bool = False) -> dict[str, Any]:
    """Evaluate all published Qwen4-35B-A3B slots for `hw` and produce an exact serve command."""
    slots_out: list[dict[str, Any]] = []
    plat = hw["platform"]

    if plat == "cuda":
        vram = float(hw.get("vram_gib") or 0.0)
        use_mmap, _mmap_reason = resolve_vllm_ple_mmap(
            "auto",
            total_gib=hw.get("host_ram_gib"),
            avail_gib=hw.get("host_ram_avail_gib"),
        )
        for slot in PUBLISHED_SLOTS:
            non_ple = float(slot["non_ple_gib"])
            vision = 0.0 if lm_only else _VISION_ENCODER_GIB
            kv_vlm = round(vram - non_ple - _VISION_ENCODER_GIB - _CUDA_RUNTIME_OVERHEAD_GIB, 2)
            kv_lm = round(vram - non_ple - _CUDA_RUNTIME_OVERHEAD_GIB, 2)
            kv_est = kv_lm if lm_only else kv_vlm
            min_req = float(slot["min_vram_lm_gib"] if lm_only else slot["min_vram_vlm_gib"])
            if vram >= min_req:
                status = "fits"
            elif not lm_only and vram >= float(slot["min_vram_lm_gib"]):
                status = "fits_lm_only"
            else:
                status = "too_large"
            slots_out.append(
                {
                    "slug": slot["slug"],
                    "repo": slot["repo"],
                    "bpw": slot["bpw"],
                    "non_ple_gib": non_ple,
                    "disk_gib": slot["disk_gib"],
                    "est_kv_gib": max(0.0, kv_est),
                    "est_kv_lm_only_gib": max(0.0, kv_lm),
                    "status": status,
                    "layout": slot["layout"],
                    "vision_gib": vision,
                }
            )

        chosen, max_fit = _pick_cuda_quick_pick(slots_out, vram, lm_only=lm_only)
        need_lm_flag = lm_only or (chosen is not None and chosen["status"] == "fits_lm_only")
        base_res: dict[str, Any] = {
            "recommended": chosen,
            "max_fitting": max_fit,
            "use_lm_only": need_lm_flag,
            "use_ple_mmap": use_mmap,
            "ple_host_ram_gib": _MMAP_PLE_HOST_RSS_GIB if use_mmap else _PINNED_PLE_HOST_RSS_GIB,
            "ple_table_gib": _NF4_PLE_TABLE_GIB,
            "serve_command": None,
            "raw_command": None,
            "mix_hint": None,
            "slots": slots_out,
        }
        if chosen is not None:
            chosen["status"] = "recommended"
            serve_cmd = ["utq", "serve", chosen["repo"]]
            if need_lm_flag:
                serve_cmd.append("--lm-only")
            if use_mmap:
                serve_cmd.extend(["--ple-mmap", "on"])
            raw_vllm = ["vllm", "serve", chosen["repo"], "--quantization", "utq", "--kv-cache-dtype", "fp8"]
            if need_lm_flag:
                raw_vllm.append("--language-model-only")
            if use_mmap:
                raw_vllm.append("--enforce-eager")
            vision_cost = 0.0 if need_lm_flag else _VISION_ENCODER_GIB
            mix_target = round(max(11.5, vram - _CUDA_RUNTIME_OVERHEAD_GIB - vision_cost - 2.5), 1)
            mix_hint = (
                f"utq mix --index swbiggart/Qwen4-35B-A3B-UTQ-Sources --target-gib {mix_target} "
                f"-o ./Qwen4-custom-{mix_target}G"
                if 13.0 <= mix_target <= 22.5
                else None
            )
            base_res.update(
                {
                    "serve_command": " ".join(serve_cmd),
                    "raw_command": ("UTQ_VLLM_PLE_MMAP=1 " if use_mmap else "UTQ_VLLM_PLE_MMAP=0 ")
                    + " ".join(raw_vllm),
                    "mix_hint": mix_hint,
                }
            )
        return base_res

    # Apple Silicon macOS (matches docs/hardware-guide.md quick picks & ple_nf4.want_resident_ple)
    ram = float(hw.get("ram_gib") or 0.0)
    swap_mb = hw.get("swap_used_mb")
    fitting_mac: list[dict[str, Any]] = []
    for slot in PUBLISHED_SLOTS:
        fits = ram >= float(slot["min_mac_ram_gib"])
        resident_ok = _mac_resident_ple_ok(ram, float(slot["non_ple_gib"]), swap_mb)
        ple_mode = (
            "resident NF4 PLE (~10.13 GiB table, 0 MB swap)"
            if resident_ok
            else "mmap SSD stream (0 MB added swap)"
        )
        entry = {
            "slug": slot["slug"],
            "repo": slot["repo"],
            "bpw": slot["bpw"],
            "non_ple_gib": slot["non_ple_gib"],
            "disk_gib": slot["disk_gib"],
            "ple_mode": ple_mode,
            "status": "fits" if fits else "too_large",
            "layout": slot["layout"],
        }
        if fits:
            fitting_mac.append(entry)
        slots_out.append(entry)
    max_fit_mac = fitting_mac[0] if fitting_mac else None
    by_slug_mac = {s["slug"]: s for s in fitting_mac}
    if 44.0 <= ram < 60.0 and "4.0bpw-19G" in by_slug_mac:
        chosen_mac: dict[str, Any] | None = by_slug_mac["4.0bpw-19G"]
    elif ram >= 60.0 and "4.7bpw-22G" in by_slug_mac:
        chosen_mac = by_slug_mac["4.7bpw-22G"]
    else:
        chosen_mac = max_fit_mac
    if chosen_mac is not None:
        chosen_mac["status"] = "recommended"
        use_ssd_ple = not _mac_resident_ple_ok(ram, float(chosen_mac["non_ple_gib"]), swap_mb)
        return {
            "recommended": chosen_mac,
            "max_fitting": max_fit_mac,
            "use_ssd_ple": use_ssd_ple,
            "serve_command": f"utq serve {chosen_mac['repo']}",
            "raw_command": "utq omlx serve --model-dir ./models --host 127.0.0.1",
            "mix_hint": None,
            "slots": slots_out,
        }
    return {
        "recommended": None,
        "max_fitting": None,
        "use_ssd_ple": True,
        "serve_command": None,
        "raw_command": None,
        "mix_hint": None,
        "slots": slots_out,
    }


def _render_doctor_text(hw: dict[str, Any], rec: dict[str, Any]) -> str:
    lines: list[str] = ["UTQ Hardware & Runtime Doctor (zero-download pre-flight)", ""]
    if hw["platform"] == "cuda":
        lines.append(f"  Platform:   NVIDIA CUDA ({hw['os']} {hw['arch']}, Python {hw['python']})")
        gpu_desc = f"{hw['gpu_name']} ({hw['vram_gib']:.1f} GiB VRAM, {hw['sm']}, driver {hw['driver']})"
        lines.append(f"  GPU:        {gpu_desc}")
        ram_s = f"{hw['host_ram_gib']:.1f} GiB" if hw.get("host_ram_gib") is not None else "unknown"
        ple_mode = "mmap ~4 GiB RSS" if rec["use_ple_mmap"] else "pinned ~15 GiB RSS"
        lines.append(f"  Host RAM:   {ram_s} (NF4 PLE table {rec['ple_table_gib']:.1f} GiB; mode: {ple_mode})")
        cublas_s = hw.get("cublas_grouped_prefill_lib") or "not found (fused TC fallback)"
        lines.append(f"  cuBLAS:     {cublas_s}")
        vllm_s = hw.get("vllm_version") or "not installed"
        plug_s = "yes" if hw.get("vllm_plugin_registered") else "no"
        lines.append(f"  vLLM:       {vllm_s} (utq plugin registered: {plug_s})")
    else:
        lines.append(f"  Platform:   Apple Silicon ({hw['chip']}, Python {hw['python']})")
        ram_s = f"{hw['ram_gib']:.1f} GiB" if hw.get("ram_gib") is not None else "unknown"
        wl, sw = hw.get("wired_limit_mb"), hw.get("swap_used_mb")
        lines.append(f"  Memory:     {ram_s} unified (wired_limit_mb={wl}, swap={sw} MiB)")
        omlx_s = "installed" if hw.get("omlx_installed") else "missing"
        mlx_lm_s = hw.get("mlx_lm_version") or "missing"
        mlx_vlm_s = hw.get("mlx_vlm_version") or "missing"
        lines.append(f"  Runtimes:   oMLX={omlx_s}, mlx-lm={mlx_lm_s}, mlx-vlm={mlx_vlm_s}")
    lines.append(f"  Disk free:  {hw['disk_free_gib']:.1f} GiB")

    if hw["warnings"]:
        lines.append("")
        lines.append("Warnings:")
        for w in hw["warnings"]:
            lines.append(f"  - {w}")

    lines.append("")
    lines.append("Published Qwen4-35B-A3B Checkpoint Fit:")
    if hw["platform"] == "cuda":
        lines.append(f"  {'Checkpoint':<14} {'GPU Non-PLE':>11} {'Disk':>8} {'Est KV':>8}  Status")
        for s in rec["slots"]:
            lines.append(
                f"  {s['slug']:<14} {s['non_ple_gib']:>8.2f} GiB {s['disk_gib']:>5.1f} GiB "
                f"{s['est_kv_gib']:>5.1f} GiB  {s['status']}"
            )
    else:
        lines.append(f"  {'Checkpoint':<14} {'Non-PLE':>11} {'Disk':>8}  Status")
        for s in rec["slots"]:
            lines.append(f"  {s['slug']:<14} {s['non_ple_gib']:>8.2f} GiB {s['disk_gib']:>5.1f} GiB  {s['status']}")

    lines.append("")
    if rec["recommended"]:
        lines.append(f"Recommended: {rec['recommended']['repo']}")
        lines.append(f"  Quick serve: {rec['serve_command']}")
        lines.append(f"  Direct cmd:  {rec['raw_command']}")
        if rec.get("mix_hint"):
            lines.append(f"  Custom mix:  {rec['mix_hint']}")
    else:
        lines.append("Recommended: none of the published Qwen4-35B-A3B slots fit this memory budget.")
    return "\n".join(lines)


def _cmd_doctor(args: argparse.Namespace) -> int:
    plat = str(args.platform)
    ram_gib = args.ram_gib
    if args.mac_ram_gib is not None:
        if plat == "cuda":
            raise CliUsageError("cannot combine --mac-ram-gib with --platform cuda")
        plat = "macos"
        ram_gib = args.mac_ram_gib
    for label, val in (("--vram-gib", args.vram_gib), ("--ram-gib", ram_gib)):
        if val is not None and float(val) <= 0.0:
            raise CliUsageError(f"{label} must be > 0, got {val}")
    hw = detect_hardware(
        platform_override=plat,
        vram_gib=args.vram_gib,
        ram_gib=ram_gib,
        sm_override=args.sm,
    )
    rec = recommend_for_hardware(hw, lm_only=bool(args.lm_only))
    payload = {"ok": True, "hardware": hw, "recommendation": rec}
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_render_doctor_text(hw, rec))
    return 0


def register_doctor_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "doctor",
        allow_abbrev=False,
        help="Inspect local hardware/runtime readiness and recommend a fitting checkpoint",
        description=(
            "Inspect NVIDIA CUDA or Apple Silicon hardware, host RAM, cuBLAS/vLLM/oMLX readiness, "
            "and recommend the best-fitting published checkpoint without downloading weights."
        ),
        epilog=(
            "Examples:\n"
            "  utq doctor\n"
            "  utq doctor --vram-gib 24 --ram-gib 16 --sm sm_86\n"
            "  utq doctor --mac-ram-gib 48 --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--platform", choices=("auto", "cuda", "macos"), default="auto", help="Target hardware platform")
    p.add_argument("--vram-gib", type=float, default=None, help="Override NVIDIA GPU VRAM in GiB for offline sizing")
    p.add_argument("--sm", default=None, help="Override CUDA compute capability (e.g. sm_86, sm_89, sm_120)")
    p.add_argument("--ram-gib", type=float, default=None, help="Override host/unified RAM in GiB")
    p.add_argument("--mac-ram-gib", type=float, default=None, help="Shortcut for --platform macos --ram-gib N")
    p.add_argument("--lm-only", action="store_true", help="Size for --language-model-only (skips vision encoder)")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    from .._cli_util import add_global_flags
    add_global_flags(p)
    p.set_defaults(func=_cmd_doctor)
