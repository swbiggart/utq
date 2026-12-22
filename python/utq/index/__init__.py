# SPDX-License-Identifier: Apache-2.0
"""UTQ Index stats, builder/verifier, router tracing, search, and streaming Range mixing."""
from __future__ import annotations

from .builder import build_utq_index, verify_utq_index
from .exact_planner import isotonic_nonincreasing, plan_exact_per_expert_mix, verify_recipe_can_fuse_gu
from ._local_reuse import load_expert_hash_sidecar
from .mix import mix_from_recipe
from .publish import publish_recipe_to_hf
from .search import format_search_table, search_utq_models
from .stats import compute_source_stats, emit_shard_stats
from .trace import collect_router_stats_from_tensors, trace_router_profile

__all__ = [
    "build_utq_index",
    "collect_router_stats_from_tensors",
    "compute_source_stats",
    "emit_shard_stats",
    "format_search_table",
    "isotonic_nonincreasing",
    "load_expert_hash_sidecar",
    "mix_from_recipe",
    "plan_exact_per_expert_mix",
    "publish_recipe_to_hf",
    "search_utq_models",
    "trace_router_profile",
    "verify_recipe_can_fuse_gu",
    "verify_utq_index",
]
