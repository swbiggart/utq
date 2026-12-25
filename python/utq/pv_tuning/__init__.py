# SPDX-License-Identifier: Apache-2.0
"""First-party Hybrid `utq.v1` PV-Tuning package (`utq.pv_tuning`).

Provides output-side row scaling, compressed UTQ-resident autograd (`UTQCompressedLinearFn`,
`UTQCompressedMoEFn`), micro-batched Stage-1 block PV with layer-error-weighted batched `top_experts`
Viterbi projection, compressed-resident Stage-2 E2E logit KL polish, boilerplate-aware eval-disjoint
corpus builder (`--dataset pv-mix`), mandatory 3-way anti-overfitting gate, and Horizon TUI runner.
"""
from __future__ import annotations

from .compressed_ops import (
    DequantFn,
    RowScaledLinear,
    UTQCompressedLinear,
    default_trellis_dequant_fn,
    eager_row_scaled_linear_reference,
    eager_row_scaled_moe_reference,
    get_compressed_linear_fn,
    get_compressed_moe_fn,
    get_default_dequant_fn,
    utq_compressed_linear,
    utq_compressed_moe,
)
from .config import (
    CANONICAL_DOMAINS,
    MAX_ADVISORY_VRAM_CEILING_GIB,
    PV_MIX_DATASET_NAME,
    VALID_DISCRETE_SCOPES,
    VALID_EXPERT_RANK_METRICS,
    CorpusConfig,
    PVGateConfig,
    PVTuningConfig,
    PvGateConfig,
    PvTuneConfig,
    Stage1Config,
    Stage2Config,
    apply_deterministic_mode,
    pv_engine_source_hash,
)
from .corpus import (
    PV_MIX_DATASET_SPECS,
    CorpusContaminationError,
    CorpusGuardError,
    EvalOverlapIndex,
    audit_corpus_jsonl,
    build_pv_corpus,
    normalize_text,
    resolve_dataset_sources,
    strip_tool_call_boilerplate,
)
from .gate import (
    PVGateReport,
    PvGateReport,
    SplitGateResult,
    evaluate_pv_gate,
    extract_eval_kl_and_domains,
)
from .runner import (
    LoadedPVRuntime,
    LoadedPvRuntime,
    PVGuardError,
    build_pv_plan,
    make_pv_horizon_tui,
    run_pv_pipeline,
)
from .stage1_core import (
    Stage1LayerResult,
    Stage1Result,
    optimize_layer_block_pv,
    run_stage1_block_pv,
)
from .stage1_discrete import (
    BatchedDiscreteProjector,
    DiscreteAcceptanceEvent,
    DiscreteProjectionRequest,
    DiscreteProjectionResult,
    DiscreteProjector,
    allocate_layer_error_weighted_expert_budgets,
    default_utq_batched_discrete_projector,
    default_utq_discrete_projector,
)
from .stage2_e2e_kl import (
    CachedTopKLogits,
    NonFiniteTrainingError,
    Stage2Result,
    Stage2StepMetric,
    TeacherLogitsFn,
    cache_teacher_topk_logits,
    compute_cached_topk_kl_loss,
    compute_exact_kl_loss,
    run_stage2_e2e_kl,
)


def __getattr__(name: str) -> object:
    if name == "UTQCompressedLinearFn":
        return get_compressed_linear_fn()
    if name == "UTQCompressedMoEFn":
        return get_compressed_moe_fn()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BatchedDiscreteProjector",
    "CANONICAL_DOMAINS",
    "CachedTopKLogits",
    "CorpusConfig",
    "CorpusContaminationError",
    "CorpusGuardError",
    "DequantFn",
    "DiscreteAcceptanceEvent",
    "DiscreteProjectionRequest",
    "DiscreteProjectionResult",
    "DiscreteProjector",
    "EvalOverlapIndex",
    "LoadedPVRuntime",
    "LoadedPvRuntime",
    "MAX_ADVISORY_VRAM_CEILING_GIB",
    "NonFiniteTrainingError",
    "PVGateConfig",
    "PVGateReport",
    "PVGuardError",
    "PVTuningConfig",
    "PV_MIX_DATASET_NAME",
    "PV_MIX_DATASET_SPECS",
    "PvGateConfig",
    "PvGateReport",
    "PvTuneConfig",
    "RowScaledLinear",
    "SplitGateResult",
    "Stage1Config",
    "Stage1LayerResult",
    "Stage1Result",
    "Stage2Config",
    "Stage2Result",
    "Stage2StepMetric",
    "TeacherLogitsFn",
    "UTQCompressedLinear",
    "UTQCompressedLinearFn",  # noqa: F822
    "UTQCompressedMoEFn",  # noqa: F822
    "VALID_DISCRETE_SCOPES",
    "VALID_EXPERT_RANK_METRICS",
    "allocate_layer_error_weighted_expert_budgets",
    "apply_deterministic_mode",
    "audit_corpus_jsonl",
    "build_pv_corpus",
    "build_pv_plan",
    "cache_teacher_topk_logits",
    "compute_cached_topk_kl_loss",
    "compute_exact_kl_loss",
    "default_trellis_dequant_fn",
    "default_utq_batched_discrete_projector",
    "default_utq_discrete_projector",
    "eager_row_scaled_linear_reference",
    "eager_row_scaled_moe_reference",
    "evaluate_pv_gate",
    "extract_eval_kl_and_domains",
    "get_compressed_linear_fn",
    "get_compressed_moe_fn",
    "get_default_dequant_fn",
    "make_pv_horizon_tui",
    "normalize_text",
    "optimize_layer_block_pv",
    "pv_engine_source_hash",
    "resolve_dataset_sources",
    "run_pv_pipeline",
    "run_stage1_block_pv",
    "run_stage2_e2e_kl",
    "strip_tool_call_boilerplate",
    "utq_compressed_linear",
    "utq_compressed_moe",
]
