# SPDX-License-Identifier: Apache-2.0
"""utq.eval — Built-In Unclamped FP64 KL & Paired-Document Bootstrap Evaluator.

Provides two CLI subcommands registered via `register_cli(subparsers)`:
  - `utq eval`: Evaluate a `utq.v1` checkpoint (`utq.hf.load()`) against a reference
    BF16 teacher on WikiText-2 (`--wikitext`) and/or a multi-domain JSONL prompt
    panel (`--panel`), producing a reproducible JSON (`schema: "utq.eval_report.v1"`)
    and Markdown report with exact unclamped IEEE-754 FP64 Forward KL, Reverse KL,
    Top-1/Top-5 agreement, confident-flip rate (`p_teacher >= 0.90`), ΔPPL,
    device-accurate `torch.cuda.mem_get_info` VRAM deltas, and per-document stats.
  - `utq compare`: Pure Python 3.9+ stdlib (zero PyTorch/NumPy/GPU required)
    deterministic paired-document bootstrap comparison of two `utq.eval_report.v1`
    JSON reports from UTQ or any external engine.

All optional ML imports (`torch`, `numpy`, `safetensors`, `transformers`) are
strictly lazy so `utq eval --help` and `utq compare` run in pure Python stdlib.
"""
from __future__ import annotations

import subprocess  # noqa: F401 — preserved attribute for `mock.patch.object(utq.eval.subprocess, "run", ...)`

from .cli import (  # noqa: F401
    _cmd_compare,
    _cmd_eval,
    _resolve_model_arg,
    register_cli,
)
from .constants import (  # noqa: F401
    DEFAULT_BOOTSTRAP,
    DEFAULT_CONFIDENT_THRESHOLD,
    DEFAULT_MIN_DOCS,
    DEFAULT_SEED,
    POSITION_BUCKETS,
    SCHEMA_COMPARE,
    SCHEMA_REPORT,
    SCHEMA_TEACHER_CACHE,
    _METRIC_SPECS,
)
from .footprint import (  # noqa: F401
    _VramMonitor,
    _collect_installed_versions,
    _device_vram_used_bytes,
    _device_vram_used_gib,
    _resolve_cuda_device_uuid,
    _write_text_atomic,
    measure_disk_footprint,
    sha256_file,
)
from .harness import evaluate_utq_checkpoint
from .kl import (
    kl_metrics_fp64_numpy,
    kl_metrics_fp64_py,
    kl_metrics_fp64_torch,
    log_softmax_fp64_py,
)
from .ppl import (  # noqa: F401
    _docs_have_keys,
    _extract_tracks,
    _median_list,
    _quantile_sorted,
    bootstrap_arm_ci,
    compare_reports,
    exact_binomial_sign_test_p,
    paired_doc_bootstrap,
)
from .report import (  # noqa: F401
    _fmt_opt_float,
    _fmt_pval,
    render_comparison_markdown,
    render_comparison_summary,
    render_eval_markdown,
    render_eval_summary,
)
from .scoring import (  # noqa: F401
    _score_student_against_cache,
    verify_loaded_utq_modules,
)
from .teacher_cache import (  # noqa: F401
    _capture_teacher_track,
    _load_bf16_teacher_model,
    _locate_lm_head,
    _normalize_teacher_spec,
    _reconstruct_teacher_logits,
    _resolve_track_cache_dir,
    validate_teacher_cache_manifest,
)
from .tokenize import (  # noqa: F401
    _apply_chat_template_ids,
    _resolve_bos_id,
    _unwrap_token_ids,
    tokenize_panel_sequences,
    tokenize_wikitext_sequences,
)

__all__ = [
    "DEFAULT_BOOTSTRAP",
    "DEFAULT_CONFIDENT_THRESHOLD",
    "DEFAULT_MIN_DOCS",
    "DEFAULT_SEED",
    "POSITION_BUCKETS",
    "SCHEMA_COMPARE",
    "SCHEMA_REPORT",
    "SCHEMA_TEACHER_CACHE",
    "bootstrap_arm_ci",
    "compare_reports",
    "evaluate_utq_checkpoint",
    "exact_binomial_sign_test_p",
    "kl_metrics_fp64_numpy",
    "kl_metrics_fp64_py",
    "kl_metrics_fp64_torch",
    "log_softmax_fp64_py",
    "measure_disk_footprint",
    "paired_doc_bootstrap",
    "register_cli",
    "render_comparison_markdown",
    "render_eval_markdown",
    "sha256_file",
    "tokenize_panel_sequences",
    "tokenize_wikitext_sequences",
    "validate_teacher_cache_manifest",
    "verify_loaded_utq_modules",
]
