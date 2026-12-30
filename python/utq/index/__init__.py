# SPDX-License-Identifier: Apache-2.0
"""UTQ Index stats, builder/verifier, router tracing, search, and streaming Range mixing."""
from __future__ import annotations

from ._joint_solver import AuxDonorSpec, DenseDonorSpec, discover_aux_donors, discover_dense_donors, plan_joint_mix
from ._local_reuse import load_expert_hash_sidecar
from ._progress import (
    MixHorizonTUI,
    compute_recipe_rate_histogram,
    format_joint_profile_summary,
    format_rate_histogram,
)
from ._rate_compat import parse_mix_bpw_x2, valid_mix_bpw_codebook
from .builder import build_utq_index, verify_utq_index
from .exact_planner import isotonic_nonincreasing, plan_exact_per_expert_mix, verify_recipe_can_fuse_gu
from .mix import mix_from_recipe
from .publish import publish_recipe_to_hf
from .search import format_search_table, search_utq_models
from .stats import compute_source_stats, emit_shard_stats
from .trace import collect_router_stats_from_tensors, trace_router_profile
from .tune import TuneConfig, TuneUsageError, tune_index

__all__ = [
    "AuxDonorSpec",
    "DenseDonorSpec",
    "MixHorizonTUI",
    "TuneConfig",
    "TuneUsageError",
    "build_utq_index",
    "collect_router_stats_from_tensors",
    "compute_recipe_rate_histogram",
    "compute_source_stats",
    "discover_aux_donors",
    "discover_dense_donors",
    "emit_shard_stats",
    "format_joint_profile_summary",
    "format_rate_histogram",
    "format_search_table",
    "isotonic_nonincreasing",
    "load_expert_hash_sidecar",
    "mix_from_recipe",
    "parse_mix_bpw_x2",
    "plan_exact_per_expert_mix",
    "plan_joint_mix",
    "publish_recipe_to_hf",
    "search_utq_models",
    "trace_router_profile",
    "tune_index",
    "valid_mix_bpw_codebook",
    "verify_recipe_can_fuse_gu",
    "verify_utq_index",
]
