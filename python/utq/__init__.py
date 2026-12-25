# SPDX-License-Identifier: Apache-2.0
"""UTQ (Unified Trellis Quantization, utq.v1) — Format Tools & Multi-GPU Quantizer."""
from __future__ import annotations

import pathlib
import sys

from ._core.env import env_cache_dir, env_str
from .pack import (
    CB_SPECS,
    DEFAULT_CB_SCALE,
    PINNED_LUT_SHA256,
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST,
    UTQ_SCALE_FACTOR,
    TensorWriteSpec,
    base_manifest_sha256,
    build_signed_i8_lut,
    bundle_upstream_notices,
    complete_base_manifest_sha256,
    finalize_utq_dir,
    infer_tensor_kind,
    inspect_utq_safetensors,
    verify_lut_hashes,
    verify_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from .plugins import (
    BUILTIN_ENCODER_NAME,
    UTQ_ENCODER_ENTRYPOINT_GROUP,
    UTQ_ENCODER_PLUGINS_ENV,
    EncoderPlugin,
    PluginConfigError,
    PluginNotFoundError,
    list_encoder_plugin_names,
    list_encoder_plugins,
    parse_encoder_opts,
    resolve_encoder_plugin,
)

__version__ = "0.2.0"


def _pkg_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent


def _utq_root() -> pathlib.Path:
    pkg = _pkg_dir()
    parents = pkg.parents
    return parents[1] if len(parents) > 1 else pkg


def _env_nonempty(name: str) -> str | None:
    return env_str(name)


def _is_utq_native_lib(path: pathlib.Path) -> bool:
    if not path.is_file():
        return False
    name = path.name
    if name.startswith("libutq_cuda") and name.endswith(".so"):
        return True
    if name.startswith("libutq_metal") and name.endswith(".dylib"):
        return True
    if (name.startswith("utq_metal") or name == "utq_kernels.metallib") and name.endswith(".metallib"):
        return True
    return False


def _dir_has_native_lib(path: pathlib.Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return any(_is_utq_native_lib(p) for p in path.iterdir())
    except OSError:
        return False


def get_include() -> str:
    """Return the include directory containing `utq_v1.h` (and runtime headers in built wheels)."""
    pkg = _pkg_dir()
    candidates: list[pathlib.Path] = []
    if env_src := _env_nonempty("UTQ_SRC_DIR"):
        candidates.append(pathlib.Path(env_src) / "include")
    # Installed wheel / package-data layout (`utq/_native_include`)
    candidates.append(pkg / "_native_include")
    # Source checkout layout (`include/`)
    candidates.append(_utq_root() / "include")
    for cand in candidates:
        if (cand / "utq_v1.h").is_file():
            return str(cand.resolve())
    raise FileNotFoundError(
        "Could not locate UTQ include directory containing utq_v1.h "
        "(checked UTQ_SRC_DIR/include, utq/_native_include, and source include/)."
    )


def get_spec_dir() -> str:
    """Return the directory path containing canonical `luts.bin` and `luts.sha256`."""
    pkg = _pkg_dir()
    candidates: list[pathlib.Path] = []
    if env_src := _env_nonempty("UTQ_SRC_DIR"):
        candidates.append(pathlib.Path(env_src) / "spec")
    # Installed wheel / package-data layout (`utq/_spec`)
    candidates.append(pkg / "_spec")
    # Source checkout layout (`spec/`)
    candidates.append(_utq_root() / "spec")
    for cand in candidates:
        if (cand / "luts.bin").is_file() and (cand / "luts.sha256").is_file():
            return str(cand.resolve())
    raise FileNotFoundError(
        "Could not locate UTQ spec directory containing luts.bin and luts.sha256 "
        "(checked UTQ_SRC_DIR/spec, utq/_spec, and source spec/)."
    )


def get_luts_path() -> str:
    """Return the exact file path to the canonical 1,664-byte `luts.bin` codebook table."""
    return str((pathlib.Path(get_spec_dir()) / "luts.bin").resolve())


def get_lib_dir() -> str:
    """Return the directory containing compiled UTQ native libraries (env -> wheel -> local -> cache).

    Matches actual UTQ native artifacts (`libutq_cuda*.so`, `libutq_metal*.dylib`,
    `utq_metal*.metallib`) and fails closed with `FileNotFoundError` if an explicit
    env override is missing or no compiled native library exists.
    """
    is_darwin = sys.platform == "darwin"
    env_order = (
        ("UTQ_METAL_RUNTIME_LIB", "UTQ_CUDA_RUNTIME_LIB", "UTQ_METAL_METALLIB")
        if is_darwin
        else ("UTQ_CUDA_RUNTIME_LIB", "UTQ_METAL_RUNTIME_LIB", "UTQ_METAL_METALLIB")
    )
    for env_key in env_order:
        if env_val := _env_nonempty(env_key):
            p = pathlib.Path(env_val)
            if not p.is_file():
                raise FileNotFoundError(f"{env_key}={env_val} does not exist")
            return str(p.resolve().parent)

    bundled = _pkg_dir() / "_libs"
    if _dir_has_native_lib(bundled):
        return str(bundled.resolve())

    roots: list[pathlib.Path] = []
    if env_src := _env_nonempty("UTQ_SRC_DIR"):
        roots.append(pathlib.Path(env_src))
    roots.append(_utq_root())

    rel_order = (
        (("kernels", "metal"), ("kernels", "cuda"), ("build",))
        if is_darwin
        else (("kernels", "cuda"), ("kernels", "metal"), ("build",))
    )
    for root in roots:
        for rel in rel_order:
            cand = root.joinpath(*rel)
            if _dir_has_native_lib(cand):
                return str(cand.resolve())

    cache_dir = env_cache_dir()
    if _dir_has_native_lib(cache_dir):
        return str(cache_dir.resolve())

    raise FileNotFoundError(
        "Could not locate a compiled UTQ native library "
        "(checked env overrides, utq/_libs/, local kernels/{cuda,metal}/, and ~/.cache/utq). "
        "Install a prebuilt platform wheel, set UTQ_CUDA_RUNTIME_LIB / UTQ_METAL_RUNTIME_LIB, "
        "or build the native runtime."
    )


__all__ = [
    "__version__",
    "BUILTIN_ENCODER_NAME",
    "CB_SPECS",
    "DEFAULT_CB_SCALE",
    "EncoderPlugin",
    "PINNED_LUT_SHA256",
    "PluginConfigError",
    "PluginNotFoundError",
    "UTQ_ALIGN",
    "UTQ_BIT_ORDER",
    "UTQ_ENCODER_ENTRYPOINT_GROUP",
    "UTQ_ENCODER_PLUGINS_ENV",
    "UTQ_FORMAT_VERSION",
    "UTQ_MIN_READER_VERSION",
    "UTQ_MUL_CONST",
    "UTQ_SCALE_FACTOR",
    "TensorWriteSpec",
    "base_manifest_sha256",
    "build_signed_i8_lut",
    "bundle_upstream_notices",
    "complete_base_manifest_sha256",
    "finalize_utq_dir",
    "get_include",
    "get_lib_dir",
    "get_luts_path",
    "get_spec_dir",
    "infer_tensor_kind",
    "inspect_utq_safetensors",
    "list_encoder_plugin_names",
    "list_encoder_plugins",
    "parse_encoder_opts",
    "resolve_encoder_plugin",
    "verify_lut_hashes",
    "verify_utq_dir",
    "verify_utq_safetensors",
    "write_aligned_safetensors_streaming",
]
