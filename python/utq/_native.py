# SPDX-License-Identifier: Apache-2.0
"""utq._native — Zero-Dependency Native Runtime & Metallib Locator (stdlib-only).

Locates bundled prebuilt libraries inside `utq/_libs/`, explicit environment overrides,
local source-tree builds, content-hashed cache binaries, or falls back to an on-demand
`nvcc -cudart static` build (without `-Werror`) from packaged CUDA runtime sources.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
import pathlib
import platform
import re
import shutil
import site
import struct
import subprocess
import sys

from ._core.env import env_copy, env_str as _env_nonempty

_BUNDLED_CUDA_SMS: frozenset[int] = frozenset({80, 86, 89, 90, 100, 103, 120})
_SM_RX = re.compile(r"^(?:sm|compute)_(\d+)[a-z]?$", re.IGNORECASE)
_NVCC_VER_RX = re.compile(r"(?:V(\d+\.\d+\.\d+)|release\s+(\d+\.\d+))")
_NVCC_VER_CACHE: dict[tuple[str, int, int], str] = {}
_CUDA_JIT_TIMEOUT_SEC = 600


@dataclass(frozen=True)
class NativeArtifact:
    """Resolved native binary path plus provenance source tag.

    `source` is one of:
      - `"arg"`   — explicit `runtime_lib` path passed by caller
      - `"env"`   — `UTQ_CUDA_RUNTIME_LIB` / `UTQ_METAL_METALLIB` / `UTQ_METAL_RUNTIME_LIB`
      - `"wheel"` — prebuilt binary bundled in `utq/_libs/`
      - `"local"` — local source-checkout binary under `kernels/{cuda,metal}/`
      - `"cache"` — content-hashed cached binary in `UTQ_CACHE_DIR` / `~/.cache/utq`
      - `"built"` — freshly compiled on-demand into the user cache via `nvcc -cudart static`
    """

    path: pathlib.Path
    source: str


_LAST_CUDA_RUNTIME: NativeArtifact | None = None


def get_last_cuda_runtime_provenance() -> NativeArtifact | None:
    """Return the most recent `NativeArtifact` resolved by `locate_cuda_runtime` / `resolve_cuda_runtime`."""
    return _LAST_CUDA_RUNTIME


def _pkg_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent


def _utq_root() -> pathlib.Path | None:
    """Return the parent UTQ source checkout root iff it is a genuine UTQ checkout, else None."""
    pkg = _pkg_dir()
    parents = pkg.parents
    if len(parents) <= 1:
        return None
    cand = parents[1]
    if (
        (cand / "pyproject.toml").is_file()
        and (cand / "kernels" / "cuda").is_dir()
        and (cand / "include" / "utq_v1.h").is_file()
    ):
        return cand
    return None


def _libs_dir() -> pathlib.Path:
    return _pkg_dir() / "_libs"


def _parse_sm_number(sm: str) -> int | None:
    m = _SM_RX.match(sm.strip())
    return int(m.group(1)) if m else None


def _supported_sm_list_str() -> str:
    return ", ".join(f"sm_{s}" for s in sorted(_BUNDLED_CUDA_SMS))


def _check_min_cuda_sm(sm_num: int | None, label: str) -> None:
    if sm_num is not None and sm_num < 80:
        raise RuntimeError(
            f"UTQ CUDA runtime requires compute capability >= 8.0 (Ampere+); got {label}. "
            f"Supported bundled SMs: {_supported_sm_list_str()}."
        )


def _probe_loaded_torch_cuda_sm(device_id: int) -> tuple[int, int] | None:
    cuda_mod = getattr(sys.modules.get("torch"), "cuda", None)
    if cuda_mod is None:
        return None
    try:
        if not cuda_mod.is_available():
            return None
        cap = cuda_mod.get_device_capability(int(device_id))
        return int(cap[0]), int(cap[1])
    except Exception:
        return None


def _bundled_elf_machine_matches(path: pathlib.Path) -> bool:
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(20)
    except OSError:
        return True
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
        return True
    e_machine = struct.unpack_from("<H", hdr, 18)[0]
    mach = platform.machine().lower()
    if e_machine == 62:  # EM_X86_64
        return mach in ("x86_64", "amd64")
    if e_machine == 183:  # EM_AARCH64
        return mach in ("aarch64", "arm64")
    return True


def _visible_cuda_physical_id(device_id: int) -> str:
    env_map = env_copy()
    if "CUDA_VISIBLE_DEVICES" not in env_map:
        return str(int(device_id))
    raw = env_map["CUDA_VISIBLE_DEVICES"]
    if not raw.strip():
        raise RuntimeError("CUDA_VISIBLE_DEVICES is empty; no visible CUDA devices")
    visible: list[str] = []
    for tok in raw.split(","):
        item = tok.strip()
        if not item or item == "-1" or item.lower() == "nodevfiles":
            break
        visible.append(item)
    if device_id < 0 or device_id >= len(visible):
        raise RuntimeError(
            f"CUDA device {device_id} is unavailable under CUDA_VISIBLE_DEVICES={raw!r} "
            f"({len(visible)} visible device(s))"
        )
    return visible[device_id]


def nvcc_version_tag(nvcc_path: str) -> str:
    """Return a short `nvcc` version string for cache keys (returns `'unknown'` if non-file/unprobeable)."""
    p = pathlib.Path(nvcc_path)
    try:
        st = p.stat()
        if not p.is_file():
            return "unknown"
    except OSError:
        return "unknown"
    key = (str(p), int(st.st_mtime_ns), int(st.st_size))
    if key in _NVCC_VER_CACHE:
        return _NVCC_VER_CACHE[key]
    tag = "unknown"
    try:
        proc = subprocess.run([nvcc_path, "--version"], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            m = _NVCC_VER_RX.search(proc.stdout + "\n" + proc.stderr)
            if m:
                tag = m.group(1) or m.group(2) or "unknown"
    except Exception:
        tag = "unknown"
    _NVCC_VER_CACHE[key] = tag
    return tag


def locate_cuda_runtime_sources() -> tuple[pathlib.Path, pathlib.Path]:
    """Locate `(utq_cuda_runtime.cu, include_dir)` from UTQ_SRC_DIR, installed wheel, or source tree."""
    pkg = _pkg_dir()
    repo_root = _utq_root()
    candidates: list[tuple[pathlib.Path, pathlib.Path]] = []
    if env_src := _env_nonempty("UTQ_SRC_DIR"):
        p = pathlib.Path(env_src)
        candidates.append((p / "kernels" / "cuda" / "utq_cuda_runtime.cu", p / "include"))
    # Wheel / sdist package-data layout (`utq/_native_cuda`, `utq/_native_include`)
    candidates.append((pkg / "_native_cuda" / "utq_cuda_runtime.cu", pkg / "_native_include"))
    # Source checkout layout (`kernels/cuda`, `include`)
    if repo_root is not None:
        candidates.append((repo_root / "kernels" / "cuda" / "utq_cuda_runtime.cu", repo_root / "include"))
    for src, inc_dir in candidates:
        if src.is_file() and (inc_dir / "utq_v1.h").is_file():
            return src, inc_dir
    raise FileNotFoundError(
        "Missing UTQ CUDA runtime sources (`utq_cuda_runtime.cu` / `utq_v1.h`). "
        "Install a prebuilt `utq` wheel or set UTQ_CUDA_RUNTIME_LIB=/path/to/libutq_cuda_runtime.so or UTQ_SRC_DIR."
    )


def find_nvcc() -> tuple[str, list[str], list[str]]:
    """Locate `nvcc` binary and any companion include/lib directories (stdlib-only)."""
    candidates: list[pathlib.Path] = []
    if env_nvcc := _env_nonempty("UTQ_NVCC"):
        candidates.append(pathlib.Path(env_nvcc))
    if path_nvcc := shutil.which("nvcc"):
        candidates.append(pathlib.Path(path_nvcc))
    if cuda_home := _env_nonempty("CUDA_HOME"):
        candidates.append(pathlib.Path(cuda_home) / "bin" / "nvcc")
    for p in sorted(pathlib.Path("/usr/local").glob("cuda*/bin/nvcc"), reverse=True):
        candidates.append(p)

    sp_dirs: list[pathlib.Path] = []
    try:
        sp_dirs.extend(pathlib.Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    sp_dirs.extend(pathlib.Path(p) for p in sys.path if "site-packages" in p)
    seen_sp: set[pathlib.Path] = set()
    for sp in sp_dirs:
        if sp in seen_sp or not sp.exists():
            continue
        seen_sp.add(sp)
        for p in sorted(sp.glob("nvidia/*/bin/nvcc"), reverse=True):
            candidates.append(p)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            root = cand.parent.parent
            inc = [str(root / "include")] if (root / "include").is_dir() else []
            lib = [str(root / "lib")] if (root / "lib").is_dir() else []
            if (root / "lib64").is_dir():
                lib.append(str(root / "lib64"))
            return str(cand), inc, lib

    raise FileNotFoundError(
        "Could not locate `nvcc`. Install a prebuilt `utq` wheel, install CUDA Toolkit / `nvidia-cuda-nvcc`, "
        "or set UTQ_CUDA_RUNTIME_LIB=/path/to/libutq_cuda_runtime.so."
    )


def _format_sm(major: int, minor: int) -> str:
    if (major, minor) in ((12, 0), (12, 1), (10, 0), (9, 0)):
        return f"sm_{major}{minor}a"
    return f"sm_{major}{minor}"


def detect_cuda_arch(device_id: int = 0) -> str:
    """Detect NVIDIA SM architecture flag (UTQ_CUDA_ARCH -> loaded torch -> nvidia-smi -> libcuda)."""
    if env_arch := _env_nonempty("UTQ_CUDA_ARCH"):
        return env_arch

    # 1. Reuse already-imported torch.cuda (respects CUDA_VISIBLE_DEVICES automatically)
    if loaded_cap := _probe_loaded_torch_cuda_sm(int(device_id)):
        return _format_sm(loaded_cap[0], loaded_cap[1])

    # Respect CUDA_VISIBLE_DEVICES masking before probing physical GPUs
    phys_id = _visible_cuda_physical_id(int(device_id))

    # 2. Try nvidia-smi (no GPU context created)
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            proc = subprocess.run(
                [smi, f"--id={phys_id}", "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                lines = proc.stdout.strip().splitlines()
                if lines:
                    parts = lines[0].strip().split(".")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        return _format_sm(int(parts[0]), int(parts[1]))
        except Exception:
            pass

    # 3. Fallback to CUDA driver API via ctypes
    for libname in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            libcuda = ctypes.CDLL(libname)
            if libcuda.cuInit(0) != 0:
                continue
            dev = ctypes.c_int(0)
            if libcuda.cuDeviceGet(ctypes.byref(dev), int(device_id)) != 0:
                continue
            maj = ctypes.c_int(0)
            mn = ctypes.c_int(0)
            # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
            if (
                libcuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev) == 0
                and libcuda.cuDeviceGetAttribute(ctypes.byref(mn), 76, dev) == 0
            ):
                return _format_sm(int(maj.value), int(mn.value))
        except Exception:
            continue

    raise RuntimeError(
        f"Unable to detect CUDA compute capability for device {device_id}; "
        "set UTQ_CUDA_ARCH (e.g. sm_89 or sm_120a) or UTQ_CUDA_RUNTIME_LIB."
    )


def _record_cuda_runtime(art: NativeArtifact) -> NativeArtifact:
    global _LAST_CUDA_RUNTIME
    _LAST_CUDA_RUNTIME = art
    return art


def resolve_cuda_runtime(
    auto_build: bool = True,
    *,
    device_id: int = 0,
    arch: str | None = None,
    runtime_lib: str | pathlib.Path | None = None,
) -> NativeArtifact:
    """Resolve `libutq_cuda_runtime.so` and return `NativeArtifact(path, source)`.

    Lookup precedence:
      1. Explicit `runtime_lib` path (`source="arg"`)
      2. `UTQ_CUDA_RUNTIME_LIB` environment variable (`source="env"`)
      3. Bundled wheel shared object `utq/_libs/libutq_cuda_runtime.so` (`source="wheel"`)
      4. Local source checkout `kernels/cuda/libutq_cuda_runtime.so` (`source="local"`)
      5. Content-hashed user cache `UTQ_CACHE_DIR` / `~/.cache/utq` (`source="cache"`)
      6. On-demand `nvcc -cudart static` build without `-Werror` (`source="built"`, when `auto_build=True`)
    """
    if runtime_lib is not None:
        p = pathlib.Path(runtime_lib)
        if not p.is_file():
            raise FileNotFoundError(f"runtime_lib={p} does not exist")
        return _record_cuda_runtime(NativeArtifact(path=p, source="arg"))

    if env_lib := _env_nonempty("UTQ_CUDA_RUNTIME_LIB"):
        p = pathlib.Path(env_lib)
        if not p.is_file():
            raise FileNotFoundError(f"UTQ_CUDA_RUNTIME_LIB={env_lib} does not exist")
        return _record_cuda_runtime(NativeArtifact(path=p, source="env"))

    explicit_sm = (arch or "").strip() or (_env_nonempty("UTQ_CUDA_ARCH") or "")
    probed_sm_num: int | None = None
    if explicit_sm:
        probed_sm_num = _parse_sm_number(explicit_sm)
        _check_min_cuda_sm(probed_sm_num, explicit_sm)
    elif loaded_cap := _probe_loaded_torch_cuda_sm(int(device_id)):
        probed_sm_num = loaded_cap[0] * 10 + loaded_cap[1]
        _check_min_cuda_sm(probed_sm_num, f"sm_{loaded_cap[0]}{loaded_cap[1]}")

    bundled = _libs_dir() / "libutq_cuda_runtime.so"
    bundled_skip_reason: str | None = None
    if bundled.is_file():
        if not _bundled_elf_machine_matches(bundled):
            bundled_skip_reason = f"bundled wheel binary ELF architecture does not match host {platform.machine()}"
        elif probed_sm_num is not None and probed_sm_num not in _BUNDLED_CUDA_SMS:
            bundled_skip_reason = (
                f"target sm_{probed_sm_num} is outside bundled wheel SMs ({_supported_sm_list_str()})"
            )
        else:
            return _record_cuda_runtime(NativeArtifact(path=bundled, source="wheel"))

    repo_root = _utq_root()
    if repo_root is not None and bundled_skip_reason is None:
        local_prebuilt = repo_root / "kernels" / "cuda" / "libutq_cuda_runtime.so"
        if local_prebuilt.is_file():
            return _record_cuda_runtime(NativeArtifact(path=local_prebuilt, source="local"))

    try:
        src, utq_inc_dir = locate_cuda_runtime_sources()
    except FileNotFoundError as exc:
        if not auto_build:
            detail = f" ({bundled_skip_reason})" if bundled_skip_reason else ""
            raise FileNotFoundError(
                f"libutq_cuda_runtime.so not usable from bundled wheel ({bundled}){detail} and runtime sources "
                f"unavailable (auto_build=False; supported bundled SMs: {_supported_sm_list_str()}; "
                "or set UTQ_CUDA_RUNTIME_LIB)"
            ) from exc
        raise

    hdr_v1 = utq_inc_dir / "utq_v1.h"
    hdr_k = src.parent / "kernels_utq.cuh"
    hdr_rt = src.parent / "utq_cuda_runtime.h"
    try:
        sm = explicit_sm or detect_cuda_arch(device_id)
    except RuntimeError as exc:
        if not auto_build:
            raise FileNotFoundError(
                f"libutq_cuda_runtime.so not found in bundled wheel ({bundled}) and CUDA arch could not be "
                f"detected ({exc}); auto_build=False"
            ) from exc
        raise
    _check_min_cuda_sm(_parse_sm_number(sm), sm)

    nvcc_info: tuple[str, list[str], list[str]] | None = None
    if sys.platform == "win32":
        if auto_build:
            raise RuntimeError(
                "On-demand CUDA runtime compilation is not supported on native Windows (win32); "
                "use WSL2 (Ubuntu) with NVIDIA CUDA, native Linux, or Apple Silicon macOS 15+."
            )
        nvcc_tag = "unknown"
    else:
        try:
            nvcc_info = find_nvcc()
            nvcc_tag = nvcc_version_tag(nvcc_info[0])
        except FileNotFoundError:
            nvcc_tag = "unknown"

    hdr_fp8 = src.parent / "utq_fp8_prefill.cuh"
    h = hashlib.sha256()
    for dep in (src, hdr_v1, hdr_k, hdr_rt, hdr_fp8):
        if dep.is_file():
            h.update(dep.read_bytes())
    h.update(f"{sm}:arch={platform.machine()}:nvcc={nvcc_tag}:cudart=static".encode("utf-8"))
    tag = h.hexdigest()[:12]

    cache_root = _env_nonempty("UTQ_CACHE_DIR") or str(pathlib.Path.home() / ".cache" / "utq")
    cache_dir = pathlib.Path(cache_root)
    out_so = cache_dir / f"libutq_cuda_runtime_{sm}_{tag}.so"
    if out_so.is_file():
        return _record_cuda_runtime(NativeArtifact(path=out_so, source="cache"))
    if not auto_build:
        detail = f"; {bundled_skip_reason}" if bundled_skip_reason else ""
        raise FileNotFoundError(
            f"libutq_cuda_runtime.so not found for {sm} (checked bundled {bundled} and cache {out_so}{detail}; "
            f"auto_build=False; supported bundled SMs: {_supported_sm_list_str()}; or set UTQ_CUDA_RUNTIME_LIB)"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    nvcc, inc_dirs, lib_dirs = nvcc_info if nvcc_info is not None else find_nvcc()
    tmp_so = cache_dir / f".libutq_cuda_runtime_{sm}_{tag}.{os.getpid()}.so"
    cmd = [
        nvcc, "-O3", "-std=c++17", f"-arch={sm}", "-cudart", "static",
        "-I", str(utq_inc_dir), "-I", str(src.parent),
        "-Xcompiler", "-fPIC", "--shared", str(src), "-o", str(tmp_so),
    ]
    for d in inc_dirs:
        cmd.extend(["-I", d])
    for d in lib_dirs:
        cmd.extend(["-L", d])

    env = env_copy()
    if lib_dirs:
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev] if prev else []))

    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=_CUDA_JIT_TIMEOUT_SEC)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nvcc failed building libutq_cuda_runtime.so ({sm}):\nCMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        os.replace(tmp_so, out_so)
    except Exception:
        tmp_so.unlink(missing_ok=True)
        raise
    return _record_cuda_runtime(NativeArtifact(path=out_so, source="built"))


def locate_cuda_runtime(
    auto_build: bool = True,
    *,
    device_id: int = 0,
    arch: str | None = None,
    runtime_lib: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Locate `libutq_cuda_runtime.so` and record provenance (see `resolve_cuda_runtime`)."""
    return resolve_cuda_runtime(auto_build=auto_build, device_id=device_id, arch=arch, runtime_lib=runtime_lib).path


def macos_version_tuple() -> tuple[int, int]:
    """Return `(major, minor)` parsed from `platform.mac_ver()[0]`, or `(0, 0)` if unavailable."""
    ver_str = (platform.mac_ver()[0] or "").strip()
    if not ver_str:
        return (0, 0)
    parts = ver_str.split(".")
    try:
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0)
    except ValueError:
        return (0, 0)


def _macos_supports_metal4() -> bool:
    """Return True only on macOS 26+ where Metal 4.0 metallibs (`osver=26.0`) are supported."""
    return macos_version_tuple() >= (26, 0)


def resolve_metal_metallib(prefer_metal4: bool = True) -> NativeArtifact | None:
    """Resolve bundled or local precompiled Metal shader library with provenance."""
    if env_lib := _env_nonempty("UTQ_METAL_METALLIB"):
        p = pathlib.Path(env_lib)
        if not p.is_file():
            raise FileNotFoundError(f"UTQ_METAL_METALLIB={env_lib} does not exist")
        return NativeArtifact(path=p, source="env")
    supports_m4 = _macos_supports_metal4()
    names = (
        ("utq_metal4.metallib", "utq_metal32.metallib")
        if (prefer_metal4 and supports_m4)
        else (("utq_metal32.metallib", "utq_metal4.metallib") if supports_m4 else ("utq_metal32.metallib",))
    )
    for name in names:
        if (cand := _libs_dir() / name).is_file():
            return NativeArtifact(path=cand, source="wheel")
    if (repo_root := _utq_root()) is not None:
        for name in (*names, "utq_kernels.metallib"):
            if (cand := repo_root / "kernels" / "metal" / name).is_file():
                return NativeArtifact(path=cand, source="local")
    return None


def locate_metal_metallib(prefer_metal4: bool = True) -> pathlib.Path | None:
    """Locate bundled or local precompiled Metal shader library."""
    art = resolve_metal_metallib(prefer_metal4=prefer_metal4)
    return art.path if art is not None else None


def resolve_metal_runtime() -> NativeArtifact | None:
    """Resolve bundled or local `libutq_metal_runtime.dylib` on macOS with provenance."""
    if env_lib := _env_nonempty("UTQ_METAL_RUNTIME_LIB"):
        p = pathlib.Path(env_lib)
        if not p.is_file():
            raise FileNotFoundError(f"UTQ_METAL_RUNTIME_LIB={env_lib} does not exist")
        return NativeArtifact(path=p, source="env")
    if (bundled := _libs_dir() / "libutq_metal_runtime.dylib").is_file():
        return NativeArtifact(path=bundled, source="wheel")
    if (repo_root := _utq_root()) is not None and (local := repo_root / "kernels" / "metal" / "libutq_metal_runtime.dylib").is_file():
        return NativeArtifact(path=local, source="local")
    return None


def locate_runtime_headers() -> dict[str, pathlib.Path]:
    """Locate `utq_v1.h`, `utq_cuda_runtime.h`, and `utq_metal_runtime.h` across wheel or source layouts."""
    pkg, repo_root = _pkg_dir(), _utq_root()
    env_root = pathlib.Path(env_src) if (env_src := _env_nonempty("UTQ_SRC_DIR")) else None
    header_specs = (
        ("utq_v1.h", ("include",), "_native_include"),
        ("utq_cuda_runtime.h", ("include", "kernels/cuda"), "_native_cuda"),
        ("utq_metal_runtime.h", ("include", "kernels/metal"), "_native_metal"),
    )
    found: dict[str, pathlib.Path] = {}
    for name, rel_dirs, pkg_sub in header_specs:
        cands = [env_root / rd / name for rd in rel_dirs] if env_root is not None else []
        cands.append(pkg / "_native_include" / name)
        if pkg_sub != "_native_include":
            cands.append(pkg / pkg_sub / name)
        if repo_root is not None:
            cands.append(repo_root / rel_dirs[-1] / name)
        for cand in cands:
            if cand.is_file():
                found[name] = cand.resolve()
                break
    return found


def locate_vllm_aux_library(device_id: int = 0) -> pathlib.Path:
    """Locate bundled or on-demand compiled `libutq_selector2.so` (`selector2.cu` + `aux_quant_ops.cu`)."""
    bundled = _libs_dir() / "libutq_selector2.so"
    if bundled.is_file() and _bundled_elf_machine_matches(bundled):
        return bundled
    pkg, repo_root = _pkg_dir(), _utq_root()
    src_dir = (repo_root / "kernels" / "vllm") if repo_root is not None else (pkg / "_native_vllm")
    srcs = (src_dir / "aux_quant_ops.cu", src_dir / "selector2.cu")
    if not all(s.is_file() for s in srcs):
        raise FileNotFoundError(f"Missing vLLM auxiliary CUDA sources in {src_dir}")
    sm = (_env_nonempty("UTQ_CUDA_ARCH") or "") or detect_cuda_arch(device_id)
    _check_min_cuda_sm(_parse_sm_number(sm), sm)
    nvcc, inc_dirs, lib_dirs = find_nvcc()
    h = hashlib.sha256()
    for s in srcs:
        h.update(s.read_bytes())
    h.update(f"{sm}:{platform.machine()}:{nvcc_version_tag(nvcc)}".encode("utf-8"))
    cache_dir = pathlib.Path(_env_nonempty("UTQ_CACHE_DIR") or str(pathlib.Path.home() / ".cache" / "utq"))
    out_so = cache_dir / f"libutq_selector2_{sm}_{h.hexdigest()[:12]}.so"
    if out_so.is_file():
        return out_so
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_so = cache_dir / f".libutq_selector2_{sm}_{os.getpid()}.so"
    cmd = [nvcc, "-O3", "-std=c++17", f"-arch={sm}", "-cudart", "static",
           "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
           "-Xcompiler", "-fPIC", "--shared", *(str(s) for s in srcs), "-o", str(tmp_so),
           *(x for d in inc_dirs for x in ("-I", d)), *(x for d in lib_dirs for x in ("-L", d))]
    try:
        proc = subprocess.run(cmd, env=env_copy(), capture_output=True, text=True, timeout=_CUDA_JIT_TIMEOUT_SEC)
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed building libutq_selector2.so ({sm}):\n{proc.stderr}")
        os.replace(tmp_so, out_so)
    except Exception:
        tmp_so.unlink(missing_ok=True)
        raise
    return out_so


def locate_metal_runtime() -> pathlib.Path | None:
    """Locate bundled or local `libutq_metal_runtime.dylib` on macOS if present."""
    art = resolve_metal_runtime()
    return art.path if art is not None else None


__all__ = [
    "_BUNDLED_CUDA_SMS", "NativeArtifact", "detect_cuda_arch", "find_nvcc",
    "get_last_cuda_runtime_provenance", "locate_cuda_runtime", "locate_cuda_runtime_sources",
    "locate_metal_metallib", "locate_metal_runtime", "locate_runtime_headers",
    "locate_vllm_aux_library", "macos_version_tuple", "nvcc_version_tag",
    "resolve_cuda_runtime", "resolve_metal_metallib", "resolve_metal_runtime",
]
