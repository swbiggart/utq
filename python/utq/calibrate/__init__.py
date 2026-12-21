# SPDX-License-Identifier: Apache-2.0
"""utq.calibrate — Chunked Wave FP32->FP64 Hessian Builder & Inline Multi-bpw Dense/MoE Quantizer.

Solves the high-dimension Hessian memory wall (e.g., `K=17408` `down_proj` -> `2.4 GB` FP64/layer,
`155 GB` across 64 layers) by processing `layers_per_wave` layers at a time across dense,
hybrid linear-attention, and routed MoE (`stacked` and per-expert `ModuleList`) decoder layers,
with optional `--hessians-only`, `--stream-layers`, multi-GPU `--gpus`, and untied `lm_head` capture.
"""
from __future__ import annotations

from .._core.shard import sha256_file_short as _sha256_file_short  # noqa: F401
from .data import (  # noqa: F401
    CalibrationConfig,
    _load_hf_model,
    build_calibration_provenance,
    load_calibration_tokens,
    load_mixed_calibration_tokens,
    resolve_calibration_paths,
)
from .presets import (  # noqa: F401
    CALIBRATION_DATASETS,
    MIX_DEFAULT_WEIGHTS,
    MIX_EXCLUDED_EVAL_FAMILIES,
    MIX_SOURCES,
    allocate_corpus_quotas,
    extract_oasst1_messages,
    find_ngram_overlaps,
    materialize_mix_preset,
    parse_mix_weights,
)
from .discovery import (  # noqa: F401
    _MOE_SUBMODULE_NAMES,
    _SKIP_WALK_ATTRS,
    _MoeLayerSpec,
    _apply_moe_activation_torch,
    _assert_dense_decoder_layer,
    _config_declares_moe,
    _detect_moe_submodules,
    _discover_layer_moe_spec,
    _extract_moe_proj_weight_f32,
    _find_decoder_layers,
    _find_unhandled_moe_submodules,
    _is_module_like_attr,
    _iter_layer_linear_groups,
    _iter_layer_non_moe_linear_groups,
    _validate_calibrate_layer_specs,
    is_protected_hybrid_module,
)
from .hessians import (  # noqa: F401
    LmHeadHessianAccumulator,
    discover_lm_head,
    save_dense_layer_hessian,
    save_lm_head_fisher,
    save_lm_head_hessian,
    save_moe_layer_hessian,
    write_hessian_pack_metadata_and_manifest,
)
from .hybrid import (  # noqa: F401
    TargetRateSpec,
    build_hybrid_expected_proj_maps,
    parse_calibrate_target_spec,
    quantize_hybrid_wave_layer,
    resolve_target_extra_rates,
)
from .quant import _quantize_dense_precomputed  # noqa: F401
from .runner import run_calibration
from .stream import stream_calibrate_layers  # noqa: F401

__all__ = [
    "CalibrationConfig",
    "LmHeadHessianAccumulator",
    "MIX_DEFAULT_WEIGHTS",
    "MIX_EXCLUDED_EVAL_FAMILIES",
    "MIX_SOURCES",
    "discover_lm_head",
    "load_calibration_tokens",
    "materialize_mix_preset",
    "run_calibration",
    "stream_calibrate_layers",
]
