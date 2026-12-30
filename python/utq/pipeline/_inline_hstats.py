# SPDX-License-Identifier: Apache-2.0
"""Preserve per-expert measurements with shards, including resume and pool hits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .._core.compat import shard_compat_fingerprint_from_header
from .._core.paths import read_safetensors_header
from ..pack import encode_f16_b64, encode_u32_b64
from ..pack.stats import emit_shard_stats


def attach_measurement(target: dict[str, Any], result: Any, hits: Any) -> None:
    """Store ratios, not percentages. Dense tensors and RTN have no routed measurement."""
    errors = getattr(result, "expert_h_err", None)
    if errors is None:
        return
    count = result.orig_shape[0]
    if len(errors) != count:
        raise ValueError(f"Expected {count} expert errors for {target['prefix']}")
    target["h_err_f16_b64"] = encode_f16_b64(errors)
    if hits is not None:
        values = hits.tolist()
        if len(values) != count or any(int(v) != v or not 0 <= v <= 0xFFFFFFFF for v in values):
            raise ValueError(f"Invalid routed expert hits for {target['prefix']}")
        target["expert_hits_u32_b64"] = encode_u32_b64([int(v) for v in values])


def _projections(header: dict, targets: list[dict]) -> dict:
    projections = {}
    for t in targets:
        if "h_err_f16_b64" not in t:
            continue
        prefix = t["prefix"]
        role = prefix.rsplit(".", 1)[-1]
        e, rows, cols, words = header[f"{prefix}.trellis"]["shape"]
        projections[role] = {
            "prefix": prefix,
            "num_experts": e,
            "shape": [e, rows * 32, cols * 8],
            "bpw_x2": t["bpw_x2"],
            "codebook_id": t["codebook_id"],
            "trellis_bytes_per_expert": rows * cols * words * 4,
            "h_err_f16_b64": t["h_err_f16_b64"],
        }
        if "expert_hits_u32_b64" in t:
            projections[role]["expert_hits_u32_b64"] = t["expert_hits_u32_b64"]
    return projections


def _existing_metric_source(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return data.get("metric_source") if isinstance(data, dict) else None


def emit_inline_stats(out: Path, model: str, fingerprint: str, layers: list[int], *, partial: bool) -> None:
    """Rebuild from small shard headers, so interrupted and subset runs need no BF16 rereads."""
    paths = {out / f"model-utq-L{i:03d}.safetensors" for i in layers}
    if partial:
        paths.update(out.glob("model-utq-L[0-9]*.safetensors"))
    stats = {}
    fingerprints = set()
    rates = set()
    cbs = set()
    for path in sorted(paths):
        if not path.is_file():
            continue
        header, _, size = read_safetensors_header(path)
        meta = header.get("__metadata__", {})
        if meta.get("model_fingerprint") != fingerprint:
            continue
        projections = _projections(header, json.loads(meta.get("targets_json", "[]")))
        if not projections:
            continue
        fingerprints.add(shard_compat_fingerprint_from_header(header, ctx=path.name))
        rates.update(t["bpw_x2"] for t in projections.values())
        cbs.update(t["codebook_id"] for t in projections.values())
        stats[str(int(meta["layer_idx"]))] = dict(shard=path.name, shard_bytes=size, projections=projections)
    dest = out / "utq_stats.json"
    existing_source = _existing_metric_source(dest)
    if existing_source and existing_source != "encoder_measurement":
        return
    if not stats:
        if existing_source == "encoder_measurement":
            dest.unlink()
        return
    if len(fingerprints) != 1:
        raise ValueError("Incompatible routed shard fingerprints for inline expert statistics")
    emit_shard_stats(
        dest,
        base_model=model,
        compat_fingerprint=fingerprints.pop(),
        layers=stats,
        rate_x2=next(iter(rates)) if len(rates) == 1 else None,
        codebook_id=next(iter(cbs)) if len(cbs) == 1 else None,
    )
