# SPDX-License-Identifier: Apache-2.0
"""utq._native_mlx — Zero-Dependency Verbatim MLX Metal Shader Loader (stdlib-only).

Loads packaged `kernels/mlx/*.metal` shader fragments verbatim from an installed
wheel (`utq._native_mlx` data directory), a source checkout (`kernels/mlx/`), or
an explicit `UTQ_SRC_DIR` override while preserving byte-identical MSL source strings.
"""
from __future__ import annotations

import functools
import pathlib
import re

from ._core.env import env_src_dir

_FILE_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("header_core.metal", ("_UTQ_MLX_METAL_HEADER_CORE",)),
    ("header_moe.metal", ("_UTQ_MLX_METAL_HEADER_MOE",)),
    ("dense_decode.metal", (
        "_UTQ_MLX_PREP_SRC", "_UTQ_MLX_DEC_C1_1_SRC", "_UTQ_MLX_DEC_C1_2_SRC",
        "_UTQ_MLX_DEC_C1_3_SRC", "_UTQ_MLX_DEC_BATCH_SRC", "_UTQ_MLX_RED_SRC",
    )),
    ("dense_dequant_embed.metal", ("_UTQ_MLX_DEQUANT_Q_SRC", "_UTQ_MLX_EMBED_SRC", "_UTQ_MLX_DEQUANT_SRC")),
    ("moe_decode.metal", (
        "_UTQ_MLX_MOE_DEC_GU_ACT_SRC", "_UTQ_MLX_MOE_DEC_PROJ_SRC",
        "_UTQ_MLX_MOE_ACT_SRC", "_UTQ_MLX_MOE_BUILD_TILES_SRC",
    )),
    ("moe_prefill.metal", ("_UTQ_MLX_MOE_PREP_NORM_SRC", "_UTQ_MLX_MOE_PRE_GU_ACT_SRC", "_UTQ_MLX_MOE_PRE_PROJ_SRC")),
    ("nax_header_probe.metal", ("_UTQ_MLX_NAX_HEADER_EXT", "_UTQ_MLX_NAX_PROBE_HEADER", "_UTQ_MLX_NAX_PROBE_SRC")),
    ("nax_w8a16.metal", ("_UTQ_MLX_NAX_PREP_I8_SRC", "_UTQ_MLX_NAX_W8A16_SK_SRC")),
    ("nax_int8.metal", ("_UTQ_MLX_NAX_FUSED_I8_SRC", "_UTQ_MLX_NAX_DEQUANT_I8_SRC", "_UTQ_MLX_NAX_B128_GEMM_SRC")),
    ("dual_rate.metal", ("_UTQ_MLX_DUAL_GU_SRC", "_UTQ_MLX_DUAL_DN_SRC")),
    ("dual_prefill.metal", ("_UTQ_MLX_DUAL_PRE_HEADER", "_UTQ_MLX_DUAL_PRE_SRC", "_UTQ_MLX_DUAL_TILES_SRC")),
    ("multi_rate.metal", (
        "_UTQ_MLX_MULTI_RATE_HEADER", "_UTQ_MLX_MULTI_DEC_GU_ACT_SRC",
        "_UTQ_MLX_MULTI_DEC_PROJ_SRC", "_UTQ_MLX_MULTI_PRE_SRC",
    )),
    ("multi_rate_decode.metal", (
        "_UTQ_MLX_MULTI_GROUP_SLOTS_SRC", "_UTQ_MLX_MULTI_GROUP_HEADER", "_UTQ_MLX_MULTI_GROUP_SRC",
    )),
    ("shared_expert.metal", ("_UTQ_MLX_SHARED_GU_SRC", "_UTQ_MLX_SHARED_DN_COMBINE_SRC")),
    ("lane_major_core.metal", ("_UTQ_MLX_LM_HEADER_EXT",)),
    ("lane_major_dense.metal", (
        "_UTQ_MLX_TRANSCODE_LM_SRC", "_UTQ_MLX_DEC_C1_1_LM_SRC", "_UTQ_MLX_DEC_C1_2_LM_SRC",
        "_UTQ_MLX_DEC_C1_3_LM_SRC", "_UTQ_MLX_DEC_BATCH_LM_SRC",
    )),
    ("lane_major_dequant.metal", ("_UTQ_MLX_DEQUANT_Q_LM_SRC", "_UTQ_MLX_EMBED_LM_SRC", "_UTQ_MLX_DEQUANT_LM_SRC")),
    ("lane_major_moe.metal", (
        "_UTQ_MLX_MOE_DEC_GU_ACT_LM_SRC", "_UTQ_MLX_MOE_DEC_PROJ_LM_SRC",
        "_UTQ_MLX_MOE_PRE_GU_ACT_LM_SRC", "_UTQ_MLX_MOE_PRE_PROJ_LM_SRC",
    )),
    ("lane_major_nax.metal", (
        "_UTQ_MLX_NAX_W8A16_SK_LM_SRC", "_UTQ_MLX_NAX_FUSED_I8_LM_SRC", "_UTQ_MLX_NAX_DEQUANT_I8_LM_SRC",
    )),
    ("nax_moe_prefill.metal", (
        "_UTQ_MLX_NAX_MOE_HEADER",
        "_UTQ_MLX_NAX_DUAL_TILES_SRC", "_UTQ_MLX_NAX_DUAL_PRE_SRC",
        "_UTQ_MLX_NAX_MOE_GU_SRC", "_UTQ_MLX_NAX_MOE_DN_SRC", "_UTQ_MLX_NAX_MULTI_PRE_SRC",
    )),
    ("exact_verify_can.metal", (
        "_UTQ_MLX_EXACT_CAN_EXT", "_UTQ_MLX_DEC_EXACT_1_SRC",
        "_UTQ_MLX_DEC_EXACT_2_SRC", "_UTQ_MLX_DEC_EXACT_3_SRC",
    )),
    ("exact_verify_lm.metal", (
        "_UTQ_MLX_EXACT_LM_EXT", "_UTQ_MLX_DEC_EXACT_1_LM_SRC",
        "_UTQ_MLX_DEC_EXACT_2_LM_SRC", "_UTQ_MLX_DEC_EXACT_3_LM_SRC",
    )),
    ("aux_quant.metal", (
        "_UTQ_MLX_AUX_HEADER", "_UTQ_MLX_AUX_I8_GEMV_SRC", "_UTQ_MLX_AUX_I8_DEQUANT_SRC",
        "_UTQ_MLX_AUX_I8_GATHER_SRC",
        "_UTQ_MLX_AUX_NF4_DEQUANT_SRC", "_UTQ_MLX_AUX_NF4_GATHER_SRC",
    )),
)

MLX_SHADER_FILES: tuple[str, ...] = tuple(fname for fname, _ in _FILE_SECTIONS)
_SHADER_SECTION_FILES: dict[str, str] = {sec: fname for fname, secs in _FILE_SECTIONS for sec in secs}

_H_CORE = "_UTQ_MLX_METAL_HEADER_CORE"
_H_MOE = "_UTQ_MLX_METAL_HEADER_MOE"
_COMPOSITE_SHADERS: dict[str, tuple[str, ...]] = {
    "_UTQ_MLX_METAL_HEADER": (_H_CORE, _H_MOE),
    "_UTQ_MLX_LM_HEADER": (_H_CORE, _H_MOE, "_UTQ_MLX_LM_HEADER_EXT"),
    "_UTQ_MLX_NAX_HEADER": (_H_CORE, _H_MOE, "_UTQ_MLX_NAX_HEADER_EXT"),
    "_UTQ_MLX_LM_NAX_HEADER": (_H_CORE, _H_MOE, "_UTQ_MLX_LM_HEADER_EXT", "_UTQ_MLX_NAX_HEADER_EXT"),
    "_UTQ_MLX_EXACT_CAN_HEADER": (_H_CORE, "_UTQ_MLX_EXACT_CAN_EXT"),
    "_UTQ_MLX_EXACT_LM_HEADER": (_H_CORE, "_UTQ_MLX_LM_HEADER_EXT", "_UTQ_MLX_EXACT_CAN_EXT", "_UTQ_MLX_EXACT_LM_EXT"),
}
_INTERNAL_PARTS = frozenset({
    _H_CORE, _H_MOE, "_UTQ_MLX_NAX_HEADER_EXT",
    "_UTQ_MLX_LM_HEADER_EXT", "_UTQ_MLX_EXACT_CAN_EXT", "_UTQ_MLX_EXACT_LM_EXT",
})
MLX_SHADER_NAMES: frozenset[str] = frozenset(
    {k for k in _SHADER_SECTION_FILES if k not in _INTERNAL_PARTS} | set(_COMPOSITE_SHADERS)
)

_BEGIN_RX = re.compile(r"// === UTQ_MLX_SHADER_BEGIN: ([A-Za-z0-9_]+) ===")
_END_TEMPLATE = "// === UTQ_MLX_SHADER_END: {name} ==="


def _pkg_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent


def _utq_root() -> pathlib.Path:
    pkg = _pkg_dir()
    parents = pkg.parents
    return parents[1] if len(parents) > 1 else pkg


def locate_mlx_shader_dir() -> pathlib.Path:
    """Locate packaged MLX `.metal` shader directory (`UTQ_SRC_DIR` -> wheel -> source tree)."""
    candidates: list[pathlib.Path] = []
    src_override = env_src_dir()
    if src_override is not None:
        candidates.append(src_override / "kernels" / "mlx")
    candidates.append(_pkg_dir() / "_native_mlx")
    candidates.append(_utq_root() / "kernels" / "mlx")
    for cand in candidates:
        if (cand / MLX_SHADER_FILES[0]).is_file():
            return cand
    raise FileNotFoundError(
        "Missing UTQ MLX Metal shader resources (`kernels/mlx/*.metal`). "
        "Reinstall `utq` or set UTQ_SRC_DIR to a valid UTQ checkout."
    )


def list_mlx_shader_files() -> list[pathlib.Path]:
    """Return resolved paths of all packaged MLX `.metal` resource files (fail-closed if any missing)."""
    sdir = locate_mlx_shader_dir()
    paths: list[pathlib.Path] = []
    missing: list[str] = []
    for fname in MLX_SHADER_FILES:
        p = sdir / fname
        if not p.is_file():
            missing.append(fname)
        else:
            paths.append(p)
    if missing:
        raise FileNotFoundError(f"Incomplete UTQ MLX shader directory {sdir}: missing {missing}")
    return paths


def _parse_metal_sections(text: str, filename: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    pos = 0
    for match in _BEGIN_RX.finditer(text):
        if match.start() < pos:
            raise ValueError(f"{filename}: nested shader section marker near offset {match.start()}")
        name = match.group(1)
        if name in sections:
            raise ValueError(f"{filename}: duplicate shader section {name!r}")
        end_marker = _END_TEMPLATE.format(name=name)
        end_idx = text.find(end_marker, match.end())
        if end_idx < 0:
            raise ValueError(f"{filename}: unterminated shader section {name!r}")
        sections[name] = text[match.end() : end_idx]
        pos = end_idx + len(end_marker)
    return sections


@functools.lru_cache(maxsize=None)
def _load_file_sections(filename: str) -> dict[str, str]:
    path = locate_mlx_shader_dir() / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing UTQ MLX shader file: {path}")
    return _parse_metal_sections(path.read_text(encoding="utf-8"), filename)


def _load_section(section_name: str) -> str:
    fname = _SHADER_SECTION_FILES[section_name]
    sections = _load_file_sections(fname)
    if section_name not in sections:
        raise KeyError(f"UTQ MLX shader section {section_name!r} not found in {fname}")
    return sections[section_name]


@functools.lru_cache(maxsize=None)
def load_mlx_shader(name: str) -> str:
    """Return verbatim MSL shader text for `name` (byte-identical to frozen 0.1.0 pins)."""
    if name in _COMPOSITE_SHADERS:
        return "".join(_load_section(part) for part in _COMPOSITE_SHADERS[name])
    if name in _SHADER_SECTION_FILES and name in MLX_SHADER_NAMES:
        return _load_section(name)
    raise KeyError(f"Unknown UTQ MLX shader name: {name!r}")


def clear_shader_cache() -> None:
    """Clear cached shader file parses and assembled MSL strings."""
    _load_file_sections.cache_clear()
    load_mlx_shader.cache_clear()


__all__ = [
    "MLX_SHADER_FILES",
    "MLX_SHADER_NAMES",
    "clear_shader_cache",
    "list_mlx_shader_files",
    "load_mlx_shader",
    "locate_mlx_shader_dir",
]
