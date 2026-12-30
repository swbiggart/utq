# SPDX-License-Identifier: Apache-2.0
"""Common source statistics writer for offline measurement and encoding."""
from __future__ import annotations

import pathlib
from typing import Any

from .._core.paths import write_json_atomic
from .index_schemas import UTQ_STATS_SCHEMA, validate_stats_doc


def emit_shard_stats(
    out_path: str | pathlib.Path,
    *,
    base_model: str,
    compat_fingerprint: str,
    layers: dict[str, dict[str, Any]],
    rate_x2: int | None = None,
    codebook_id: int | None = None,
    metric_source: str = "encoder_measurement",
    device: str | None = None,
) -> dict[str, Any]:
    """Validate and atomically write a `utq.stats.v1` sidecar (`utq_stats.json`)."""
    doc: dict[str, Any] = {
        "schema_version": UTQ_STATS_SCHEMA,
        "base_model": str(base_model),
        "compat_fingerprint": str(compat_fingerprint),
        "metric_source": str(metric_source),
        "layers": layers,
    }
    if metric_source == "encoder_measurement":
        doc["ref_mode"] = "source"
    if rate_x2 is not None:
        doc["bpw_x2"] = int(rate_x2)
    if codebook_id is not None:
        doc["codebook_id"] = int(codebook_id)
    if device:
        doc["device"] = str(device)
    validate_stats_doc(doc)
    write_json_atomic(pathlib.Path(out_path), doc)
    return doc
