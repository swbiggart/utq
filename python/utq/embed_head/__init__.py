# SPDX-License-Identifier: Apache-2.0
"""utq.embed_head — Embedding (`embed_tokens`) & Output Head (`lm_head`) UTQ Quantization.

Quantizes input token embeddings (`kind="embedding"`) with identity Hessian / row-wise RMS
scaling into 16 KiB-aligned `model-utq-embed.safetensors`, and output heads (`kind="dense"`)
with optional calibrated FP64 Hessians (`--lm-head-hessian` or auto-discovered
`hessian_lm_head*.pt` inside `--hessian-dir`) into 16 KiB-aligned `model-utq-lm_head.safetensors`.

Large vocabularies (e.g. 248,320 x 5,120) are quantized in 32-row-aligned chunks so peak GPU
VRAM stays bounded while remaining bit-exact with single-shot `quantize_weight_utq`.
"""
from __future__ import annotations

from .._core.shard import derive_aux_su_seed as _derive_aux_su_seed  # noqa: F401
from .plan import (  # noqa: F401
    DEFAULT_ROW_CHUNK,
    EMBED_SHARD_NAME,
    LM_HEAD_SHARD_NAME,
    EmbedHeadPlan,
    _is_non_text_tensor,
    discover_embed_weight_key,
    discover_lm_head_weight_key,
    lm_head_hessian_fingerprint,
    load_lm_head_fisher,
    load_lm_head_hessian,
    parse_embed_head_bpw,
    read_tie_word_embeddings,
    read_tie_word_embeddings_setting,
    resolve_embed_head_codebook,
    resolve_lm_head_fisher_path,
    resolve_lm_head_hessian_path,
    validate_embed_head_plan,
)
from .quantize import _quantize_2d_row_chunked, quantize_aux_matrix  # noqa: F401
from .runner import (  # noqa: F401
    _aux_shard_matches_expected,
    _write_aux_shard,
    prune_stale_aux_shards,
    quantize_embed_and_lm_head,
)

__all__ = [
    "DEFAULT_ROW_CHUNK",
    "EMBED_SHARD_NAME",
    "LM_HEAD_SHARD_NAME",
    "EmbedHeadPlan",
    "discover_embed_weight_key",
    "discover_lm_head_weight_key",
    "lm_head_hessian_fingerprint",
    "load_lm_head_fisher",
    "load_lm_head_hessian",
    "parse_embed_head_bpw",
    "prune_stale_aux_shards",
    "quantize_aux_matrix",
    "quantize_embed_and_lm_head",
    "read_tie_word_embeddings",
    "read_tie_word_embeddings_setting",
    "resolve_embed_head_codebook",
    "resolve_lm_head_fisher_path",
    "resolve_lm_head_hessian_path",
    "validate_embed_head_plan",
]
