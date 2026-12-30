# SPDX-License-Identifier: Apache-2.0
"""Shared stdlib-only encoder source discovery, provenance hashing, validation, and cached builds."""
from __future__ import annotations

import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
import sys
from typing import Any, Callable, Iterable

from .. import _native
from .env import env_bool, env_cache_dir, env_src_dir, env_str
from .paths import collect_provenance_py_files

_CB_HALF_SIZES: dict[int, int] = {0: 64, 1: 256, 2: 512}

QUANTIZER_PROVENANCE_SOURCES: tuple[str, ...] = (
    "adapters/base.py", "adapters/hf_generic.py", "calibrate.py", "decode.py",
    "embed_head.py", "encode/math_ops.py", "pack.py", "pipeline.py",
)

_OPTIONAL_PROVENANCE_PACKAGES: tuple[str, ...] = ("_core", "allocate", "adapters", "encode", "sequential")
_OPTIONAL_PROVENANCE_FILES = ("__init__.py", "_native.py", "plugins.py")
# Pure terminal/UI and offline memory-budget modules never affect quantized weights or shard bytes.
_UI_ONLY_PROVENANCE_EXCLUDES: tuple[str, ...] = (
    "_core/encode_tui.py",
    "_core/term.py",
    "allocate/vram_budget.py",
)


class MetalToolchainError(RuntimeError):
    """Raised when the Apple Silicon Metal or Objective-C++ compiler toolchain fails."""


def hash_file(h: Any, path: pathlib.Path) -> None:
    """Stream-update a hashlib digest object with the raw bytes of `path`."""
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)


def env_cuda_arch() -> str | None: return env_str("UTQ_CUDA_ARCH")
def env_cuda_enc_lib() -> str | None: return env_str("UTQ_CUDA_ENCODER_LIB")
def env_metal_enc_lib() -> str | None: return env_str("UTQ_METAL_ENC_LIB")
def env_metal_enc_metallib() -> str | None: return env_str("UTQ_METAL_ENC_METALLIB")


def format_cuda_sm(major: int, minor: int) -> str:
    """Format NVIDIA SM flag (`sm_120a`, `sm_121a`, `sm_100a`, `sm_90a`, or `sm_XY`)."""
    suffix = "a" if (major, minor) in ((12, 0), (12, 1), (10, 0), (9, 0)) else ""
    return f"sm_{major}{minor}{suffix}"


def validate_cb_rate_lut(cb_id: int, rate_x2: int, lut_shape: tuple[int, ...]) -> None:
    """Validate `(cb_id, rate_x2)` and exact 1D `lut_pos` length before native C `memcpy`."""
    if cb_id not in _CB_HALF_SIZES:
        raise ValueError(f"Invalid cb_id={cb_id}; expected 0, 1, or 2")
    if rate_x2 < 2 or rate_x2 > 12:
        raise ValueError(f"Invalid rate_x2={rate_x2}; expected 2..12")
    if not ((cb_id == 0) if rate_x2 <= 7 else (cb_id in (1, 2))):
        raise ValueError(f"Invalid (cb_id={cb_id}, rate_x2={rate_x2}) pair for utq.v1")
    expected_half = _CB_HALF_SIZES[cb_id]
    if len(lut_shape) != 1 or lut_shape[0] != expected_half:
        raise ValueError(f"lut_pos must be 1D of length {expected_half} for cb_id={cb_id}, got shape {lut_shape}")


def validate_quantize_shapes(
    w_shape: tuple[int, ...],
    l_shape: tuple[int, ...] | None,
    shared_L: bool,
    *,
    w_label: str = "d_W",
    l_label: str = "d_L",
) -> tuple[int, int, int]:
    """Validate `[E, N, K]` weight and optional LDLQ factor shapes before native dispatch."""
    if len(w_shape) != 3:
        raise ValueError(f"Expected 3D {w_label} [E, N, K], got {tuple(w_shape)}")
    e_dim, n_dim, k_dim = int(w_shape[0]), int(w_shape[1]), int(w_shape[2])
    if n_dim % 32 != 0 or k_dim % 128 != 0:
        raise ValueError(f"Shapes N={n_dim}, K={k_dim} must be multiples of 32 and 128")
    if l_shape is not None:
        exp_l = (k_dim, k_dim) if shared_L else (e_dim, k_dim, k_dim)
        if tuple(int(d) for d in l_shape) != exp_l:
            raise ValueError(f"{l_label} shape {tuple(l_shape)} != expected {exp_l} (shared_L={shared_L})")
    return e_dim, n_dim, k_dim


def resolve_n_slots(sm_count: int = 0, requested_n_slots: int = 0, env_slots: str | None = None) -> int:
    """Resolve concurrent encoder scratch slots matching native `resolve_n_slots()`."""
    raw = env_str("UTQ_ENCODER_SLOTS") if env_slots is None else env_slots
    if raw is not None and raw != "":
        try:
            v = int(raw.strip(), 10)
        except ValueError as exc:
            raise ValueError(f"Invalid UTQ_ENCODER_SLOTS={raw!r}: expected integer in 1..4096") from exc
        if v <= 0 or v > 4096:
            raise ValueError(f"Invalid UTQ_ENCODER_SLOTS={raw!r}: expected integer in 1..4096")
        return v
    req = int(requested_n_slots)
    if req < 0 or req > 4096:
        raise ValueError(f"Invalid n_slots={req}: expected 0 (auto) or integer in 1..4096")
    if req > 0:
        return req
    return min(512, max(32, 2 * int(sm_count))) if sm_count > 0 else 128


def find_nvcc() -> tuple[str, list[str], list[str]]:
    """Locate `nvcc` binary and companion include/lib paths (delegates to `utq._native.find_nvcc`)."""
    try:
        return _native.find_nvcc()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Could not locate `nvcc`. Install CUDA Toolkit or `nvidia-cuda-nvcc`, "
            "or set UTQ_CUDA_ENCODER_LIB=/path/to/libutq_enc.so."
        ) from exc


def is_apple_silicon_macos() -> bool:
    """Return True iff running on Apple Silicon macOS 15+ (darwin/arm64, macOS >= 15.0)."""
    return (
        sys.platform == "darwin"
        and platform.machine().lower() in ("arm64", "aarch64")
        and _native.macos_version_tuple() >= (15, 0)
    )


def has_xcode_clt() -> bool:
    """Return True iff real Xcode or Command Line Tools are installed (not just Apple's /usr/bin shim)."""
    xsel = shutil.which("xcode-select")
    if not xsel:
        return False
    try:
        proc = subprocess.run([xsel, "-p"], capture_output=True, text=True, timeout=10)
    except Exception:
        return False
    dev_dir = proc.stdout.strip()
    return proc.returncode == 0 and bool(dev_dir) and pathlib.Path(dev_dir).is_dir()


def _reject_native_windows(op_label: str) -> None:
    if sys.platform == "win32":
        raise RuntimeError(
            f"{op_label} is not supported on native Windows (win32); "
            "use WSL2 (Ubuntu) with NVIDIA CUDA, native Linux, or Apple Silicon macOS 15+."
        )


def _tool_ver_tag(cmd: list[str], *, require_file: bool = False) -> str:
    if require_file and not pathlib.Path(cmd[0]).is_file():
        return "unknown"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            line = (proc.stdout or proc.stderr or "").strip().splitlines()
            if line:
                return hashlib.sha256(line[0].strip().encode("utf-8")).hexdigest()[:8]
    except Exception:
        pass
    return "unknown"


def find_clangxx() -> str:
    """Locate `clang++` binary for compiling the Apple Silicon Metal encoder."""
    if env_cxx := env_str("UTQ_CLANGXX"):
        p = pathlib.Path(env_cxx)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    for cand in ("clang++", "/usr/bin/clang++"):
        if found := shutil.which(cand):
            return found
    raise FileNotFoundError(
        "Could not locate `clang++` to compile the Apple Silicon Metal encoder. "
        "Install Apple Command Line Tools with: xcode-select --install"
    )


def can_run_xcrun_metal() -> bool:
    """Return True iff `xcrun -sdk macosx metal` is installed and runnable."""
    xcrun = shutil.which("xcrun")
    if not xcrun:
        return False
    try:
        cmd = [xcrun, "-sdk", "macosx", "metal", "--version"]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).returncode == 0
    except Exception:
        return False


def _encoder_source_roots(pkg_dir: pathlib.Path, utq_root: pathlib.Path) -> list[tuple[pathlib.Path, pathlib.Path]]:
    roots: list[tuple[pathlib.Path, pathlib.Path]] = []
    if env_src := env_src_dir():
        roots.append((env_src / "quantizer", env_src / "include"))
    roots.append((pkg_dir / "_native_quantizer", pkg_dir / "_native_include"))
    roots.append((utq_root / "quantizer", utq_root / "include"))
    return roots


def locate_cuda_encoder_sources(pkg_dir: pathlib.Path, utq_root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Locate `(utq_trellis_enc.cu, include_dir)` from UTQ_SRC_DIR, installed wheel, or source tree."""
    for qdir, inc_dir in _encoder_source_roots(pkg_dir, utq_root):
        src = qdir / "utq_trellis_enc.cu"
        if src.is_file() and (inc_dir / "utq_v1.h").is_file():
            return src, inc_dir
    raise FileNotFoundError(
        "Missing UTQ CUDA encoder sources (`utq_trellis_enc.cu` / `utq_v1.h`). "
        "Reinstall `utq` wheel or set UTQ_SRC_DIR / UTQ_CUDA_ENCODER_LIB."
    )


def locate_metal_encoder_sources(
    pkg_dir: pathlib.Path,
    utq_root: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Locate `(utq_trellis_enc.metal, utq_metal_enc.mm, include_dir)`."""
    for qdir, inc_dir in _encoder_source_roots(pkg_dir, utq_root):
        msrc, mmsrc = qdir / "utq_trellis_enc.metal", qdir / "utq_metal_enc.mm"
        if msrc.is_file() and mmsrc.is_file() and (inc_dir / "utq_v1.h").is_file():
            return msrc, mmsrc, inc_dir
    raise FileNotFoundError(
        "Missing UTQ Metal encoder sources (`utq_trellis_enc.metal`, `utq_metal_enc.mm`, `utq_v1.h`). "
        "Reinstall `utq` or set UTQ_SRC_DIR / UTQ_METAL_ENC_LIB."
    )


def collect_encoder_provenance_files(
    pkg_dir: pathlib.Path,
    *,
    backend: str,
    extra_entries: Iterable[str] = (),
) -> list[pathlib.Path]:
    """Return sorted deduplicated `.py` files on the encoder path for deterministic provenance hashing."""
    req_backend = "encode/metal.py" if backend == "metal" else "encode/cuda.py"
    req_entries = tuple(dict.fromkeys((*QUANTIZER_PROVENANCE_SOURCES, req_backend, *extra_entries)))
    files = collect_provenance_py_files(
        pkg_dir,
        req_entries,
        optional_packages=_OPTIONAL_PROVENANCE_PACKAGES,
        exclude_rel_paths=_UI_ONLY_PROVENANCE_EXCLUDES,
    )
    seen = set(files)
    for opt_name in _OPTIONAL_PROVENANCE_FILES:
        cand = pkg_dir / opt_name
        if cand.is_file() and cand not in seen:
            seen.add(cand)
            files.append(cand)
    files.sort(key=lambda p: p.relative_to(pkg_dir).as_posix())
    return files


def _hash_py_deps(h: Any, pkg_dir: pathlib.Path, py_deps: Iterable[pathlib.Path]) -> None:
    for dep in py_deps:
        if dep.is_file():
            h.update(dep.relative_to(pkg_dir).as_posix().encode("utf-8"))
            h.update(b"\x00")
            hash_file(h, dep)
    if not env_bool("UTQ_SCALE_REFIT", True):
        h.update(b"\x00scale_refit=0")


def cuda_encoder_source_tag(
    pkg_dir: pathlib.Path,
    utq_root: pathlib.Path,
    *,
    wheel_lib: pathlib.Path | None = None,
    extra_entries: Iterable[str] = (),
) -> str:
    """Return deterministic provenance tag for the CUDA encoder (`<12hex>` or `ext_<12hex>`)."""
    py_deps = collect_encoder_provenance_files(pkg_dir, backend="cuda", extra_entries=extra_entries)
    h = hashlib.sha256()
    # Release assembly hashes both Linux architectures without loading foreign binaries.
    artifact = (
        _native.NativeArtifact(wheel_lib, "wheel") if wheel_lib is not None
        else _native.resolve_cuda_encoder(pkg_dir, device_id=None)
    )
    external = artifact is not None and artifact.source == "env"
    if artifact is not None:
        h.update(b"ext:" if external else b"lib_wheel:")
        hash_file(h, artifact.path)
    else:
        src, utq_inc_dir = locate_cuda_encoder_sources(pkg_dir, utq_root)
        hash_file(h, src)
        hash_file(h, utq_inc_dir / "utq_v1.h")
    _hash_py_deps(h, pkg_dir, py_deps)
    return ("ext_" if external else "") + h.hexdigest()[:12]


def metal_encoder_source_tag(
    pkg_dir: pathlib.Path,
    utq_root: pathlib.Path,
    *,
    locate_sources: Callable[[], tuple[pathlib.Path, pathlib.Path, pathlib.Path]] | None = None,
    extra_entries: Iterable[str] = (),
) -> str:
    """Return deterministic provenance tag for the Metal encoder (`metal_<12hex>` or `mext_<12hex>`)."""
    py_deps = collect_encoder_provenance_files(pkg_dir, backend="metal", extra_entries=extra_entries)
    h = hashlib.sha256()
    ext_override = False
    cached_sources: tuple[pathlib.Path, pathlib.Path, pathlib.Path] | None = None

    def _sources() -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
        nonlocal cached_sources
        if cached_sources is None:
            cached_sources = (
                locate_sources() if locate_sources is not None else locate_metal_encoder_sources(pkg_dir, utq_root)
            )
        return cached_sources

    bundled_dylib = pkg_dir / "_libs" / "libutq_metal_enc.dylib"
    if env_lib := env_metal_enc_lib():
        p = pathlib.Path(env_lib)
        if not p.is_file():
            raise FileNotFoundError(f"UTQ_METAL_ENC_LIB={env_lib} does not exist")
        ext_override = True
        h.update(b"lib_ext:")
        hash_file(h, p)
    elif bundled_dylib.is_file():
        h.update(b"lib_wheel:")
        hash_file(h, bundled_dylib)
    else:
        _, mmsrc, inc_dir = _sources()
        h.update(b"lib_src:")
        hash_file(h, mmsrc)
        hash_file(h, inc_dir / "utq_v1.h")

    bundled_mtlb = pkg_dir / "_libs" / "utq_trellis_enc_m32.metallib"
    if env_mtlb := env_metal_enc_metallib():
        mp = pathlib.Path(env_mtlb)
        if not mp.is_file():
            raise FileNotFoundError(f"UTQ_METAL_ENC_METALLIB={env_mtlb} does not exist")
        ext_override = True
        h.update(b"shader_ext:")
        hash_file(h, mp)
    elif bundled_mtlb.is_file():
        h.update(b"shader_wheel:")
        hash_file(h, bundled_mtlb)
    else:
        msrc, _, _ = _sources()
        h.update(b"shader_src:")
        hash_file(h, msrc)

    _hash_py_deps(h, pkg_dir, py_deps)
    return ("mext_" if ext_override else "metal_") + h.hexdigest()[:12]


def _run_checked(cmd: list[str], err_cls: type[Exception], label: str, env: dict[str, str] | None = None) -> None:
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise err_cls(f"{label}:\nCMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def ensure_libutq_enc(
    device_id: int = 0,
    arch: str | None = None,
    *,
    pkg_dir: pathlib.Path,
    utq_root: pathlib.Path,
    nvcc_finder: Callable[[], tuple[str, list[str], list[str]]] = find_nvcc,
    arch_detector: Callable[[int], str] | None = None,
    base_env: dict[str, str] | None = None,
) -> pathlib.Path:
    """Use an explicit or wheel encoder before checking the source build cache and compiler."""
    if artifact := _native.resolve_cuda_encoder(pkg_dir, device_id=device_id, arch=arch):
        return artifact.path

    _reject_native_windows("UTQ CUDA encoder compilation")
    src, utq_inc_dir = locate_cuda_encoder_sources(pkg_dir, utq_root)
    hdr = utq_inc_dir / "utq_v1.h"
    sm = arch.strip() if (arch and arch.strip()) else (
        arch_detector(device_id) if arch_detector is not None else _native.detect_cuda_arch(device_id)
    )
    nvcc_info: tuple[str, list[str], list[str]] | None = None
    try:
        nvcc_info = nvcc_finder()
        nvcc_tag = _native.nvcc_version_tag(nvcc_info[0])
    except FileNotFoundError:
        nvcc_tag = "unknown"

    h = hashlib.sha256()
    hash_file(h, src)
    hash_file(h, hdr)
    h.update(f"{sm}:arch={platform.machine()}:nvcc={nvcc_tag}".encode("utf-8"))
    tag = h.hexdigest()[:12]

    cache_dir = env_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_so = cache_dir / f"libutq_enc_{sm}_{tag}.so"
    if out_so.is_file():
        return out_so

    nvcc, inc_dirs, lib_dirs = nvcc_info if nvcc_info is not None else nvcc_finder()
    tmp_so = cache_dir / f".libutq_enc_{sm}_{tag}.{os.getpid()}.so"
    cmd = [
        nvcc, "-O3", "-std=c++17", f"-arch={sm}", "-I", str(utq_inc_dir),
        "-Xcompiler", "-fPIC", "--shared", str(src), "-o", str(tmp_so),
    ]
    for d in inc_dirs:
        cmd.extend(["-I", d])
    for d in lib_dirs:
        cmd.extend(["-L", d])

    run_env: dict[str, str] | None = None
    if base_env is not None:
        run_env = dict(base_env)
        if lib_dirs:
            prev = run_env.get("LD_LIBRARY_PATH", "")
            run_env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev] if prev else []))

    try:
        _run_checked(cmd, RuntimeError, f"nvcc failed building libutq_enc.so ({sm})", env=run_env)
        os.replace(tmp_so, out_so)
    except Exception:
        tmp_so.unlink(missing_ok=True)
        raise
    return out_so


def ensure_metal_shader_artifact(
    msrc: pathlib.Path | None,
    cache_dir: pathlib.Path,
    *,
    pkg_dir: pathlib.Path,
    utq_root: pathlib.Path,
    locate_sources: Callable[[], tuple[pathlib.Path, pathlib.Path, pathlib.Path]] | None = None,
    xcrun_checker: Callable[[], bool] = can_run_xcrun_metal,
) -> pathlib.Path:
    """Return precompiled Metal 3.2 `.metallib` (or `.metal` source fallback when CLI unavailable)."""
    if env_mtlb := env_metal_enc_metallib():
        p = pathlib.Path(env_mtlb)
        if not p.is_file():
            raise FileNotFoundError(f"UTQ_METAL_ENC_METALLIB={env_mtlb} does not exist")
        return p

    bundled = pkg_dir / "_libs" / "utq_trellis_enc_m32.metallib"
    if bundled.is_file():
        return bundled

    if msrc is None:
        msrc, _, _ = (
            locate_sources() if locate_sources is not None else locate_metal_encoder_sources(pkg_dir, utq_root)
        )

    has_xcrun = xcrun_checker()
    if not has_xcrun:
        return msrc
    mt_tag = _tool_ver_tag(["xcrun", "-sdk", "macosx", "metal", "--version"])
    h = hashlib.sha256()
    hash_file(h, msrc)
    h.update(f"metal3.2-macos15.0-nofastmath:arch={platform.machine()}:tool={mt_tag}".encode("utf-8"))
    tag = h.hexdigest()[:12]

    out_mtlb = cache_dir / f"utq_trellis_enc_m32_{tag}.metallib"
    if out_mtlb.is_file():
        return out_mtlb

    cache_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_air = cache_dir / f".utq_trellis_enc_m32_{tag}.{pid}.air"
    tmp_mtlb = cache_dir / f".utq_trellis_enc_m32_{tag}.{pid}.metallib"
    try:
        cmd_air = [
            "xcrun", "-sdk", "macosx", "metal", "-std=metal3.2", "-mmacosx-version-min=15.0",
            "-O3", "-fno-fast-math", "-Wall", "-Wextra", "-c", str(msrc), "-o", str(tmp_air),
        ]
        _run_checked(cmd_air, MetalToolchainError, "xcrun metal failed compiling utq_trellis_enc.metal")
        cmd_lib = ["xcrun", "-sdk", "macosx", "metallib", str(tmp_air), "-o", str(tmp_mtlb)]
        _run_checked(cmd_lib, MetalToolchainError, "xcrun metallib failed linking utq_trellis_enc")
        os.replace(tmp_mtlb, out_mtlb)
        return out_mtlb
    finally:
        tmp_air.unlink(missing_ok=True)
        tmp_mtlb.unlink(missing_ok=True)


def ensure_libutq_metal_enc(
    *,
    pkg_dir: pathlib.Path,
    utq_root: pathlib.Path,
    apple_silicon_checker: Callable[[], bool] = is_apple_silicon_macos,
    clangxx_finder: Callable[[], str] = find_clangxx,
    locate_sources: Callable[[], tuple[pathlib.Path, pathlib.Path, pathlib.Path]] | None = None,
    xcrun_checker: Callable[[], bool] = can_run_xcrun_metal,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Return `(libutq_metal_enc.dylib, shader_path)`, compiling on-demand into `UTQ_CACHE_DIR`."""
    _reject_native_windows("UTQ Metal encoder compilation")
    if not apple_silicon_checker():
        raise RuntimeError(
            "UTQ Metal encoder requires Apple Silicon macOS 15+ (darwin/arm64), "
            f"got {sys.platform}/{platform.machine()}"
        )

    cache_dir = env_cache_dir()

    def _shader(msrc: pathlib.Path | None) -> pathlib.Path:
        return ensure_metal_shader_artifact(
            msrc, cache_dir, pkg_dir=pkg_dir, utq_root=utq_root,
            locate_sources=locate_sources, xcrun_checker=xcrun_checker,
        )

    if env_lib := env_metal_enc_lib():
        dylib_p = pathlib.Path(env_lib)
        if not dylib_p.is_file():
            raise FileNotFoundError(f"UTQ_METAL_ENC_LIB={env_lib} does not exist")
        return dylib_p, _shader(None)

    bundled_dylib = pkg_dir / "_libs" / "libutq_metal_enc.dylib"
    if bundled_dylib.is_file():
        return bundled_dylib, _shader(None)

    msrc, mmsrc, inc_dir = (
        locate_sources() if locate_sources is not None else locate_metal_encoder_sources(pkg_dir, utq_root)
    )
    shader_path = _shader(msrc)
    clangxx = clangxx_finder()
    cxx_tag = _tool_ver_tag([clangxx, "--version"], require_file=True)

    h = hashlib.sha256()
    hash_file(h, mmsrc)
    hash_file(h, inc_dir / "utq_v1.h")
    h.update(f"arm64-macos15.0-arc:arch={platform.machine()}:cxx={cxx_tag}".encode("utf-8"))
    tag = h.hexdigest()[:12]

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dylib = cache_dir / f"libutq_metal_enc_{tag}.dylib"
    if out_dylib.is_file():
        return out_dylib, shader_path

    tmp_dylib = cache_dir / f".libutq_metal_enc_{tag}.{os.getpid()}.dylib"
    cmd = [
        clangxx, "-ObjC++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-fobjc-arc", "-fPIC",
        "-dynamiclib", "-mmacosx-version-min=15.0", "-I", str(inc_dir),
        "-framework", "Metal", "-framework", "Foundation", str(mmsrc), "-o", str(tmp_dylib),
    ]
    try:
        _run_checked(cmd, MetalToolchainError, "clang++ failed building libutq_metal_enc.dylib")
        os.replace(tmp_dylib, out_dylib)
    except Exception:
        tmp_dylib.unlink(missing_ok=True)
        raise
    return out_dylib, shader_path


def make_cuda_enc_builder(
    *,
    get_pkg_dir: Callable[[], pathlib.Path],
    get_utq_root: Callable[[], pathlib.Path],
    get_nvcc: Callable[[], Callable[[], tuple[str, list[str], list[str]]]],
    get_arch: Callable[[], Callable[[int], str]],
    get_env: Callable[[], dict[str, str]] | None = None,
) -> Callable[..., pathlib.Path]:
    """Bind late-resolved CUDA encoder builder preserving module-level monkeypatch hooks."""

    def ensure_libutq_enc_bound(device_id: int = 0, arch: str | None = None) -> pathlib.Path:
        return ensure_libutq_enc(
            device_id=device_id, arch=arch, pkg_dir=get_pkg_dir(), utq_root=get_utq_root(),
            nvcc_finder=get_nvcc(), arch_detector=get_arch(),
            base_env=get_env() if get_env is not None else None,
        )

    ensure_libutq_enc_bound.__name__ = "ensure_libutq_enc"
    ensure_libutq_enc_bound.__doc__ = ensure_libutq_enc.__doc__
    return ensure_libutq_enc_bound


def make_metal_enc_builder(
    *,
    get_pkg_dir: Callable[[], pathlib.Path],
    get_utq_root: Callable[[], pathlib.Path],
    get_is_apple_silicon: Callable[[], Callable[[], bool]],
    get_find_clangxx: Callable[[], Callable[[], str]],
    get_locate_sources: Callable[[], Callable[[], tuple[pathlib.Path, pathlib.Path, pathlib.Path]]],
    get_xcrun_checker: Callable[[], Callable[[], bool]],
) -> Callable[[], tuple[pathlib.Path, pathlib.Path]]:
    """Bind late-resolved Metal encoder builder preserving module-level monkeypatch hooks."""

    def ensure_libutq_metal_enc_bound() -> tuple[pathlib.Path, pathlib.Path]:
        return ensure_libutq_metal_enc(
            pkg_dir=get_pkg_dir(), utq_root=get_utq_root(),
            apple_silicon_checker=get_is_apple_silicon(), clangxx_finder=get_find_clangxx(),
            locate_sources=get_locate_sources(), xcrun_checker=get_xcrun_checker(),
        )

    ensure_libutq_metal_enc_bound.__name__ = "ensure_libutq_metal_enc"
    ensure_libutq_metal_enc_bound.__doc__ = ensure_libutq_metal_enc.__doc__
    return ensure_libutq_metal_enc_bound


__all__ = [
    "MetalToolchainError", "QUANTIZER_PROVENANCE_SOURCES", "can_run_xcrun_metal",
    "collect_encoder_provenance_files", "cuda_encoder_source_tag", "ensure_libutq_enc",
    "ensure_libutq_metal_enc", "ensure_metal_shader_artifact", "env_cuda_arch",
    "env_cuda_enc_lib", "env_metal_enc_lib", "env_metal_enc_metallib", "find_clangxx",
    "find_nvcc", "format_cuda_sm", "has_xcode_clt", "hash_file", "is_apple_silicon_macos",
    "locate_cuda_encoder_sources", "locate_metal_encoder_sources", "make_cuda_enc_builder",
    "make_metal_enc_builder", "metal_encoder_source_tag", "resolve_n_slots",
    "validate_cb_rate_lut", "validate_quantize_shapes",
]
