# SPDX-License-Identifier: Apache-2.0
"""Schema identifiers, defaults, and metric definitions for `utq.eval` (stdlib-only)."""
from __future__ import annotations

from typing import Any

SCHEMA_REPORT = "utq.eval_report.v1"
SCHEMA_COMPARE = "utq.eval_comparison.v1"
SCHEMA_TEACHER_CACHE = "utq.teacher_cache.v1"

POSITION_BUCKETS: tuple[tuple[int, int], ...] = ((1, 512), (513, 2048), (2049, 4096))
DEFAULT_CONFIDENT_THRESHOLD = 0.90
DEFAULT_BOOTSTRAP = 10000
DEFAULT_SEED = 20261215
DEFAULT_MIN_DOCS = 10

_METRIC_SPECS: dict[str, dict[str, Any]] = {
    "forward_kl": {
        "sum_key": "sum_kl",
        "denom_key": "tokens",
        "lower_is_better": True,
        "label": "Forward KL (nats)",
        "scale": 1.0,
    },
    "reverse_kl": {
        "sum_key": "sum_rev_kl",
        "denom_key": "tokens",
        "lower_is_better": True,
        "label": "Reverse KL (nats)",
        "scale": 1.0,
    },
    "top1": {
        "sum_key": "top1_matches",
        "denom_key": "tokens",
        "lower_is_better": False,
        "label": "Top-1 Agreement",
        "scale": 100.0,
    },
    "confident_flip": {
        "sum_key": "confident_flips",
        "denom_key": "confident_tokens",
        "lower_is_better": True,
        "label": "Confident-Flip Rate",
        "scale": 100.0,
    },
}

__all__ = [
    "DEFAULT_BOOTSTRAP",
    "DEFAULT_CONFIDENT_THRESHOLD",
    "DEFAULT_MIN_DOCS",
    "DEFAULT_SEED",
    "POSITION_BUCKETS",
    "SCHEMA_COMPARE",
    "SCHEMA_REPORT",
    "SCHEMA_TEACHER_CACHE",
    "_METRIC_SPECS",
]
