# SPDX-License-Identifier: Apache-2.0
"""utq.allocate — Zero-Dependency Optimal Memory-Budget Allocator (`utq plan`).

Reads Hugging Face `.safetensors` JSON headers ONLY (zero weight loading, zero torch/numpy),
computes exact `utq.v1` resident byte footprints (including padding, `s_row`, deduplicated
`signs_alias` groups, and 16 KB shard alignment), and solves for the globally near-optimal
half-bit allocation (`1.5..6.0 bpw` in `0.5 bpw` steps) minimizing predicted KL divergence
under either a strict resident memory budget (`--target-gib`) or average bits per weight (`--target-bpw`).
"""
from __future__ import annotations

from .._core.model_specs import LAYER_PREFIX_PATTERNS as _LAYER_PREFIX_PATTERNS  # noqa: F401
from .discovery import (  # noqa: F401
    _logical_nk,
    _scale_companions,
    _unpack_hdr_entry,
    analyze_checkpoint_geometry,
    read_checkpoint_tensor_headers,
)
from .kl_gate import build_component_variants, evaluate_kl_gate
from .mix_planner import parse_domain_blend, plan_source_mix
from .plan_io import extract_plan_assignments, extract_plan_aux_bpw, load_utq_plan, shard_pool_key
from .planner import (  # noqa: F401
    _format_rate_spec,
    plan_allocation,
    plan_allocation_from_headers,
    plan_multi_target,
    plan_multi_target_from_headers,
)
from .sensitivity import (  # noqa: F401
    EMPIRICAL_DISTORTION_CURVE,
    _match_proj_pin,
    _validate_sens_value,
    load_sensitivity,
    parse_pins,
    resolve_distortion_curve,
)
from .solver import _solve_units  # noqa: F401
from .types import (  # noqa: F401
    GIB,
    AllocUnit,
    CheckpointGeometry,
    ProjectionSpec,
    _BPW_STR_TO_RX2,
    _pad_up,
    _tensor_nbytes,
    bpw_to_bpw_x2,
)
from .vram_budget import (  # noqa: F401
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_MAX_MODEL_LEN,
    VALID_KV_CACHE_DTYPES,
    compute_vram_budget,
    finalize_memory_budget,
    kv_cache_bytes,
    resolve_vram_budget_from_args,
    runtime_overhead_bytes,
)

__all__ = [
    "AllocUnit",
    "CheckpointGeometry",
    "DEFAULT_GPU_MEMORY_UTILIZATION",
    "DEFAULT_MAX_MODEL_LEN",
    "EMPIRICAL_DISTORTION_CURVE",
    "GIB",
    "ProjectionSpec",
    "VALID_KV_CACHE_DTYPES",
    "analyze_checkpoint_geometry",
    "bpw_to_bpw_x2",
    "build_component_variants",
    "compute_vram_budget",
    "evaluate_kl_gate",
    "extract_plan_assignments",
    "extract_plan_aux_bpw",
    "finalize_memory_budget",
    "kv_cache_bytes",
    "load_sensitivity",
    "load_utq_plan",
    "parse_domain_blend",
    "parse_pins",
    "plan_allocation",
    "plan_allocation_from_headers",
    "plan_multi_target",
    "plan_multi_target_from_headers",
    "plan_source_mix",
    "read_checkpoint_tensor_headers",
    "resolve_distortion_curve",
    "resolve_vram_budget_from_args",
    "runtime_overhead_bytes",
    "shard_pool_key",
]
