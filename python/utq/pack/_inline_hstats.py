# SPDX-License-Identifier: Apache-2.0
"""Preserve per-expert measurements with shards, including resume and pool hits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .._core.compat import shard_compat_fingerprint_from_header
from .._core.paths import _walk_check_no_symlinks, read_safetensors_header, write_json_atomic
from .._core.shard import sha256_file_cached
from .index_schemas import UTQ_STATS_SCHEMA, canonical_json_sha256, encode_f16_b64, encode_u32_b64, validate_stats_doc
from .stats import emit_shard_stats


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


def _existing_stats(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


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
    existing_source = (_existing_stats(dest) or {}).get("metric_source")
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


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".stats.json")


def _merge_layer(path, model, header, size, projections):
    fingerprint = shard_compat_fingerprint_from_header(header, ctx=path.name)
    dest = path.parent / "utq_stats.json"
    layers = {}
    if previous := _existing_stats(dest):
        if previous.get("metric_source") != "encoder_measurement":
            return
        if previous.get("compat_fingerprint") != fingerprint:
            raise ValueError("Incompatible routed shard fingerprints for calibrated statistics")
        layers = previous["layers"]
    key = str(header["__metadata__"]["layer_idx"])
    layers[key] = dict(shard=path.name, shard_bytes=size, projections=projections)
    layers = dict(sorted(layers.items(), key=lambda pair: int(pair[0])))
    all_projs = [p for layer in layers.values() for p in layer["projections"].values()]
    tiers = {p["bpw_x2"] for p in all_projs}
    books = {p["codebook_id"] for p in all_projs}
    emit_shard_stats(dest, base_model=model, compat_fingerprint=fingerprint, layers=layers,
                     rate_x2=next(iter(tiers)) if len(tiers) == 1 else None,
                     codebook_id=next(iter(books)) if len(books) == 1 else None)


def record_calibrated_stats(path, model, targets, measurements, *, pool_path=None, digest=None):
    """Keep the exact errors and counts beside each shard without changing its encoded bytes."""
    header, _, size = read_safetensors_header(path)
    measured = []
    for target in targets:
        prefix = target["prefix"]
        if prefix in measurements:
            entry = dict(target)
            attach_measurement(entry, *measurements[prefix])
            measured.append(entry)
    projections = _projections(header, measured)
    for proj in projections.values():
        result, hits = measurements[proj["prefix"]]
        proj["H_err"] = result.expert_h_err
        proj["moe_hits"] = [int(n) for n in hits.tolist()]
    record = {"sha256": digest or sha256_file_cached(path), "projections": projections}
    record["checksum"] = canonical_json_sha256(record)
    write_json_atomic(_sidecar(path), record)
    if pool_path is not None:
        write_json_atomic(_sidecar(pool_path), record)
    _merge_layer(path, model, header, size, projections)


class CalibratedStats:
    """Validate a candidate before reuse and publish its measurements after the shard arrives."""

    def __init__(self, lid):
        self.lid = lid

    def accept(self, path: Path, digest: str | None) -> bool:
        sidecar = _sidecar(path)
        try:
            _walk_check_no_symlinks(sidecar.absolute(), "calibrated statistics")
            record = json.loads(sidecar.read_bytes())
            if not isinstance(record, dict):
                return False
            checksum = record.pop("checksum")
            if checksum != canonical_json_sha256(record) or record["sha256"] != (digest or sha256_file_cached(path)):
                return False
            header, _, size = read_safetensors_header(path)
            meta = header["__metadata__"]
            if int(meta["layer_idx"]) != self.lid:
                return False
            projections = record["projections"]
            fingerprint = shard_compat_fingerprint_from_header(header, ctx=path.name)
            validate_stats_doc({
                "schema_version": UTQ_STATS_SCHEMA, "compat_fingerprint": fingerprint,
                "metric_source": "encoder_measurement", "layers": {str(self.lid): {"projections": projections}},
            })
            targets = json.loads(meta["targets_json"])
            for target in targets:
                prefix = target["prefix"]
                if len(header[prefix + ".trellis"]["shape"]) == 4:
                    proj = projections[prefix.rsplit(".", 1)[-1]]
                    target["h_err_f16_b64"] = encode_f16_b64(proj["H_err"])
                    target["expert_hits_u32_b64"] = encode_u32_b64(proj["moe_hits"])
            expected = _projections(header, targets)
            for role, proj in expected.items():
                proj.update(H_err=projections[role]["H_err"], moe_hits=projections[role]["moe_hits"])
            if projections != expected:
                return False
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            return False
        self.source, self.header, self.size = path, header, size
        self.record = dict(record, checksum=checksum)
        return True

    def restore(self, path: Path, model: str) -> None:
        if path != self.source:
            write_json_atomic(_sidecar(path), self.record)
        _merge_layer(path, model, self.header, self.size, self.record["projections"])
