# SPDX-License-Identifier: Apache-2.0
"""utq.card — Engine-Neutral Hugging Face Model Card Generator (stdlib-only).

Verifies a `utq.v1` checkpoint directory via `verify_utq_dir`, computes exact
all-in byte totals (quantized vs. passthrough breakdown), shard/rate/codebook
statistics, and provenance from `utq_config.json`, and emits a zero-hype,
engine-neutral Hugging Face `README.md`.
"""
from __future__ import annotations

from .cli import _cmd_card, register_cli  # noqa: F401
from .license import (  # noqa: F401
    _classify_single_license_text,
    _detect_license_spdx,
    _find_license_files,
)
from .render import (  # noqa: F401
    _render_eval_results_lines,
    _yaml_quote,
    generate_model_card,
    render_model_card,
)
from .summary import (  # noqa: F401
    DEFAULT_OTHER_LICENSE_NAME,
    DEFAULT_SPEC_REPO_URL,
    DEFAULT_X_HANDLE,
    _AUX_EXCLUDED_NAMES,
    _fmt_bpw,
    _fmt_bytes,
    _fmt_gib,
    _read_optional_json,
    summarize_utq_dir,
)

__all__ = [
    "DEFAULT_OTHER_LICENSE_NAME",
    "DEFAULT_SPEC_REPO_URL",
    "DEFAULT_X_HANDLE",
    "generate_model_card",
    "register_cli",
    "render_model_card",
    "summarize_utq_dir",
]
