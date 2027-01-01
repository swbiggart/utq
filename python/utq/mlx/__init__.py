# SPDX-License-Identifier: Apache-2.0
"""utq.mlx — Zero-Fork Apple Silicon MLX / `mlx-lm` Plugin for Frozen `utq.v1`.

Provides native Apple Silicon Metal kernels via `mx.fast.metal_kernel` (MSL 3.2+
and M5+ Metal 4 NAX, packaged in `kernels/mlx/*.metal`) with zero engine forks
and zero top-level third-party imports:

  - Roofline `C=1` fused decode GEMV, batched small-`M` decode, M5+ Metal 4 NAX
    3-regime prefill, and MSL 3.2 N-tiled prefill (`UTQMLXLinear` / `utq_mlx_linear`)
  - Native Metal `UTQMLXSwitchGLU` MoE decode & grouped prefill (`kind="moe"`)
  - On-the-fly native Metal `UTQMLXEmbedding` token lookup (`0 MiB` materialization)
  - Zero-requantization `mx.distributed` tensor parallelism (`shard_utq_mlx_model`)
  - `complete` & `overlay` (`base_weights/`) checkpoint loading (`load_mlx_model`)
  - CLI registration (`register_cli`) for `utq mlx generate` and `utq mlx serve`
"""
from __future__ import annotations

from typing import Any

from .module_paths import is_visual_prefix as _is_visual_prefix
from .._native_mlx import MLX_SHADER_NAMES, load_mlx_shader
from .aux_quant import (
    _get_offloaded_nf4_ngram_embedding_cls,
    _get_resident_nf4_ngram_embedding_cls,
    _get_utq_mlx_int8_linear_cls,
)
from ._state import (
    DEFAULT_MLX_CORS_ORIGINS as DEFAULT_MLX_CORS_ORIGINS,
    DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT as DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT,
    DEFAULT_PREFILL_MAX_DEQUANT_BYTES as DEFAULT_PREFILL_MAX_DEQUANT_BYTES,
    DEFAULT_PREFILL_STREAM_CHUNK_BYTES as DEFAULT_PREFILL_STREAM_CHUNK_BYTES,
    DEFAULT_PREFILL_THRESHOLD as DEFAULT_PREFILL_THRESHOLD,
    _LazyWeightBox as _LazyWeightBox,
    _ParamsCache as _ParamsCache,
    _env_flag as _env_flag,
    _exact_fp32_enabled as _exact_fp32_enabled,
    _float_to_u32 as _float_to_u32,
    _require_mlx as _require_mlx,
    _validate_strict_bounds as _validate_strict_bounds,
)
from .cli import (
    _cmd_mlx_generate as _cmd_mlx_generate,
    _resolve_cli_model as _resolve_cli_model,
    register_cli,
)
from .embedding import (
    _get_utq_mlx_embedding_cls,
    utq_mlx_embedding,
)
from .fused import _get_utq_mlx_fused_linear_cls
from .kernels import (
    _choose_batch_sk_tg as _choose_batch_sk_tg,
    _choose_c1_geometry as _choose_c1_geometry,
    _choose_moe_dec_sk_tg as _choose_moe_dec_sk_tg,
    _clamp_pow2_sk as _clamp_pow2_sk,
    _get_dummy_f32 as _get_dummy_f32,
    _get_kernels as _get_kernels,
    _get_lut_f16 as _get_lut_f16,
    _get_lut_i8 as _get_lut_i8,
    _get_nax_kernels as _get_nax_kernels,
    _has_nax_metal4 as _has_nax_metal4,
    _is_m5_plus_apple_gpu as _is_m5_plus_apple_gpu,
    _is_ultra_apple_gpu as _is_ultra_apple_gpu,
    _probe_nax_metal4 as _probe_nax_metal4,
    _try_eval_stream_tile as _try_eval_stream_tile,
)
from .layout import (
    _get_default_mlx_layout as _get_default_mlx_layout,
    _get_lm_kernels as _get_lm_kernels,
    _get_lm_nax_kernels as _get_lm_nax_kernels,
    _is_lm_trellis as _is_lm_trellis,
    transcode_to_lane_major,
)
from .linear import _get_utq_mlx_linear_cls
from .loader import (
    load,
    load_mlx_model as load_mlx_model,
    load_mlx_vlm_model as load_mlx_vlm_model,
)
from .moe import (
    _UTQSwitchProjHandle as _UTQSwitchProjHandle,
    _get_utq_mlx_switch_glu_cls,
)
from .moe_ops import (
    _validate_moe_proj as _validate_moe_proj,
    _validate_switch_glu_act as _normalize_moe_act_args,
    utq_mlx_switch_glu,
)
from .ops import dequantize_utq_mlx, utq_mlx_linear
from .per_expert import _get_utq_mlx_per_expert_switch_glu_cls
from .ple_fp8 import _get_offloaded_fp8_ngram_embedding_cls
from .ple_int8 import _get_offloaded_int8_ngram_embedding_cls, _get_resident_int8_ngram_embedding_cls
from .server import (
    _cmd_mlx_serve as _cmd_mlx_serve,
    _resolve_cors_origins as _resolve_cors_origins,
)
from .siblings import (
    _FusedSiblingGroup as _FusedSiblingGroup,
    _SharedRotGroup as _SharedRotGroup,
    _SiblingScopeHolder as _SiblingScopeHolder,
    _run_c1_fused_siblings as _run_c1_fused_siblings,
    _sibling_fusion_scope as _sibling_fusion_scope,
    _wire_sibling_groups as _wire_sibling_groups,
    _wrap_parent_sibling_scope as _wrap_parent_sibling_scope,
)
from .skeleton import (
    _MOE_LEAF_TO_ROLE as _MOE_LEAF_TO_ROLE,
    _SUPERSEDED_WEIGHT_SUFFIXES as _SUPERSEDED_WEIGHT_SUFFIXES,
    _apply_mlx_base_quantization as _apply_mlx_base_quantization,
    _get_mlx_submodule as _get_mlx_submodule,
    _group_moe_triplets as _group_moe_triplets,
    _infer_base_layer_quant_params as _infer_base_layer_quant_params,
    _infer_model_dtype as _infer_model_dtype,
    _infer_switch_glu_activation as _infer_switch_glu_activation,
    _is_raw_base_key_superseded as _is_raw_base_key_superseded,
    _is_sanitized_key_superseded as _is_sanitized_key_superseded,
    _is_switch_glu_module as _is_switch_glu_module,
    _resolve_mlx_moe_module_path as _resolve_mlx_moe_module_path,
    _resolve_mlx_module_path as _resolve_mlx_module_path,
    _resolve_model_dir as _resolve_model_dir,
    _set_mlx_submodule as _set_mlx_submodule,
)
from .tp import (
    _resolve_dist_group as _resolve_dist_group,
    _resolve_shard_slices as _resolve_shard_slices,
    _slice_utq_tensors as _slice_utq_tensors,
    _take_slices as _take_slices,
    shard_utq_mlx_model,
)
from .vlm import (
    MLX_VLM_PREFERRED_MODEL_TYPES,
    should_use_mlx_vlm as _should_use_mlx_vlm,  # noqa: F401
)

# Mutable per-process GPU capability caches (kept on package root for test monkeypatching)
_IS_ULTRA_GPU: bool | None = None
_IS_M5_PLUS_GPU: bool | None = None
_HAS_NAX_METAL4: bool | None = None

# Lazily materialized via __getattr__ (annotated without runtime binding so `import utq` stays stdlib-only).
OffloadedFP8NGramEmbedding: Any
OffloadedInt8NGramEmbedding: Any
ResidentInt8NGramEmbedding: Any
OffloadedNF4NGramEmbedding: Any
ResidentNF4NGramEmbedding: Any
UTQMLXInt8Linear: Any
UTQMLXFusedLinear: Any
UTQMLXLinear: Any
UTQMLXEmbedding: Any
UTQMLXSwitchGLU: Any
UTQMLXPerExpertSwitchGLU: Any


def __getattr__(name: str) -> Any:
    if name == "OffloadedFP8NGramEmbedding":
        return _get_offloaded_fp8_ngram_embedding_cls()
    if name == "OffloadedInt8NGramEmbedding":
        return _get_offloaded_int8_ngram_embedding_cls()
    if name == "ResidentInt8NGramEmbedding":
        return _get_resident_int8_ngram_embedding_cls()
    if name == "OffloadedNF4NGramEmbedding":
        return _get_offloaded_nf4_ngram_embedding_cls()
    if name == "ResidentNF4NGramEmbedding":
        return _get_resident_nf4_ngram_embedding_cls()
    if name == "UTQMLXInt8Linear":
        return _get_utq_mlx_int8_linear_cls()
    if name == "UTQMLXFusedLinear":
        return _get_utq_mlx_fused_linear_cls()
    if name == "UTQMLXLinear":
        return _get_utq_mlx_linear_cls()
    if name == "UTQMLXEmbedding":
        return _get_utq_mlx_embedding_cls()
    if name == "UTQMLXSwitchGLU":
        return _get_utq_mlx_switch_glu_cls()
    if name == "UTQMLXPerExpertSwitchGLU":
        return _get_utq_mlx_per_expert_switch_glu_cls()
    if name in MLX_SHADER_NAMES:
        return load_mlx_shader(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Explicit references so re-exported private compat symbols are preserved under strict linters
_COMPAT_EXPORTS = (
    _is_visual_prefix,
    _normalize_moe_act_args,
)

__all__ = [
    "MLX_VLM_PREFERRED_MODEL_TYPES",
    "OffloadedFP8NGramEmbedding",
    "OffloadedInt8NGramEmbedding",
    "ResidentInt8NGramEmbedding",
    "OffloadedNF4NGramEmbedding",
    "ResidentNF4NGramEmbedding",
    "UTQMLXEmbedding",
    "UTQMLXFusedLinear",
    "UTQMLXInt8Linear",
    "UTQMLXLinear",
    "UTQMLXPerExpertSwitchGLU",
    "UTQMLXSwitchGLU",
    "dequantize_utq_mlx",
    "load",
    "register_cli",
    "shard_utq_mlx_model",
    "transcode_to_lane_major",
    "utq_mlx_embedding",
    "utq_mlx_linear",
    "utq_mlx_switch_glu",
]
