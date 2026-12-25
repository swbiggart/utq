# SPDX-License-Identifier: Apache-2.0
"""Thin re-exports of canonical `1.0-6.0 bpw` geometry and `utq.pack` validation helpers."""
from __future__ import annotations

from .._core.geometry import bpw_to_bpw_x2 as parse_mix_bpw_x2
from ..pack import (
    default_codebook_for_bpw_x2 as default_mix_codebook,
    valid_bpw_codebook as valid_mix_bpw_codebook,
    validate_index_doc as validate_index_doc_compat,
    validate_recipe_doc as validate_recipe_doc_compat,
    validate_stats_doc as validate_stats_doc_compat,
    verify_utq_safetensors as verify_shard_compat,
    verify_utq_safetensors_header as verify_shard_header_compat,
)

__all__ = [
    "default_mix_codebook",
    "parse_mix_bpw_x2",
    "valid_mix_bpw_codebook",
    "validate_index_doc_compat",
    "validate_recipe_doc_compat",
    "validate_stats_doc_compat",
    "verify_shard_compat",
    "verify_shard_header_compat",
]
