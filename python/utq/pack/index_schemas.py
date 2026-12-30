# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib versioned schemas and compact binary codecs for UTQ Indexes, Stats, Recipes, and Router Profiles."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
from typing import Any, Sequence

from .._core.compat import resolve_source_shard_geometry
from .constants import UTQ_FEATURE_RATE_HIGH, valid_bpw_codebook

UTQ_STATS_SCHEMA = "utq.stats.v1"
UTQ_INDEX_SCHEMA = "utq.index.v1"
UTQ_RECIPE_SCHEMA = "utq.recipe.v1"
UTQ_ROUTER_PROFILE_SCHEMA = "utq.router_profile.v1"

VALID_STATS_METRIC_SOURCES = frozenset({
    "scale_energy_proxy", "weight_error", "hessian_weighted_error", "encoder_measurement",
})
VALID_RECIPE_METRIC_SOURCES = VALID_STATS_METRIC_SOURCES | frozenset({"analytic_fallback"})

_SHA40_RX = re.compile(r"[0-9a-f]{40}")
_SHA64_RX = re.compile(r"[0-9a-f]{64}")
_SAFE_SHARD_NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.safetensors")
_SAFE_HF_REPO_ID_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")


def is_valid_hf_repo_id(repo_id: Any) -> bool:
    """Return True iff `repo_id` is a safe `owner/repo` HF identifier without URL delimiters or traversal."""
    return isinstance(repo_id, str) and ".." not in repo_id and bool(_SAFE_HF_REPO_ID_RX.fullmatch(repo_id))


def validate_safe_shard_filename(filename: Any, label: str = "filename") -> str:
    """Validate that `filename` is a safe plain `.safetensors` basename (no slashes, `..`, or NUL)."""
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"{label}: shard filename must be a non-empty string, got {filename!r}")
    if (
        any(token in filename for token in ("/", "\\", "..", "\x00", ":"))
        or not _SAFE_SHARD_NAME_RX.fullmatch(filename)
    ):
        raise ValueError(f"{label}: unsafe shard filename {filename!r} (must be a plain .safetensors basename)")
    return filename


def _validate_shards_map(shards: Any, label: str) -> None:
    if not isinstance(shards, dict) or not shards:
        raise ValueError(f"{label}: shards map must be non-empty")
    seen_filenames: dict[str, str] = {}
    for lkey, sinfo in shards.items():
        if not isinstance(sinfo, dict):
            raise ValueError(f"{label}.shards[{lkey!r}]: entry must be an object")
        fn = validate_safe_shard_filename(sinfo.get("filename"), f"{label}.shards[{lkey!r}].filename")
        if fn in seen_filenames:
            raise ValueError(
                f"{label}.shards[{lkey!r}]: duplicate shard filename {fn!r} "
                f"(already mapped by layer {seen_filenames[fn]!r})"
            )
        seen_filenames[fn] = str(lkey)
        sz = sinfo.get("size_bytes")
        if isinstance(sz, bool) or not isinstance(sz, int) or sz <= 0:
            raise ValueError(f"{label}.shards[{lkey!r}]: size_bytes must be a positive integer, got {sz!r}")
        if "sha256" in sinfo and sinfo["sha256"] is not None:
            _require_sha64(sinfo["sha256"], f"{label}.shards[{lkey!r}].sha256")
        if "num_experts" in sinfo and sinfo["num_experts"] is not None:
            ne = sinfo["num_experts"]
            if isinstance(ne, bool) or not isinstance(ne, int) or ne <= 0:
                raise ValueError(f"{label}.shards[{lkey!r}]: num_experts must be positive int, got {ne!r}")
        if "projection_roles" in sinfo and sinfo["projection_roles"] is not None:
            pr = sinfo["projection_roles"]
            if not isinstance(pr, list) or not pr or not all(isinstance(r, str) and r.strip() for r in pr):
                raise ValueError(f"{label}.shards[{lkey!r}]: projection_roles must be non-empty list[str]")


def _validate_source_entry(
    d: dict[str, Any],
    label: str,
    *,
    allow_local: bool = True,
    allow_redacted: bool = False,
) -> None:
    raw_kind = d.get("source_kind")
    if not isinstance(raw_kind, str) or not raw_kind:
        raise ValueError(f"{label}: source_kind is required (expected 'hf' or 'local')")
    source_kind = raw_kind
    author = d.get("author")
    if source_kind == "hf":
        repo_id = d.get("repo_id")
        if not is_valid_hf_repo_id(repo_id):
            raise ValueError(f"{label}: invalid HF repo_id={repo_id!r} (expected safe 'owner/repo')")
        owner = str(repo_id).split("/", 1)[0]
        if not is_pinned_commit_sha(d.get("revision")):
            raise ValueError(
                f"{label}: HF source revision must be a pinned 40-char commit SHA, got {d.get('revision')!r}"
            )
        if author is not None and str(author).strip() != owner:
            raise ValueError(f"{label}: HF source author={author!r} must match repo owner {owner!r}")
    elif source_kind == "local_redacted":
        if not allow_redacted:
            raise ValueError(
                f"{label}: source_kind='local_redacted' is provenance-only and cannot be re-mixed; "
                "use pinned HF sources (source_kind='hf') for replayable recipes"
            )
        if "local_dir" in d or "repo_id" in d:
            raise ValueError(f"{label}: local_redacted source must not contain local_dir or repo_id")
    elif source_kind == "local":
        if not allow_local:
            raise ValueError(f"{label}: source_kind='local' is forbidden in remote indexes/recipes")
        if not isinstance(d.get("local_dir"), str) or not d["local_dir"].strip():
            raise ValueError(f"{label}: local source requires non-empty local_dir")
    else:
        raise ValueError(f"{label}: unsupported source_kind={source_kind!r}")
    _validate_shards_map(d.get("shards"), label)


def is_pinned_commit_sha(rev: Any) -> bool:
    """Return True iff `rev` is a pinned 40-character lowercase Git commit SHA."""
    return isinstance(rev, str) and bool(_SHA40_RX.fullmatch(rev))


def canonical_json_sha256(obj: Any) -> str:
    """Return deterministic SHA-256 hex digest of a canonical JSON encoding."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def encode_f16_b64(values: Sequence[float]) -> str:
    """Encode a finite float sequence as little-endian IEEE-754 float16 base64."""
    buf = bytearray(len(values) * 2)
    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float16 value at index {i}: {v!r}")
        # Clamp overflow to float16 max finite magnitude so huge energies never become inf
        fv = max(-65504.0, min(65504.0, fv))
        struct.pack_into("<e", buf, i * 2, fv)
    return base64.b64encode(bytes(buf)).decode("ascii")


def decode_f16_b64(b64_str: str, expected_len: int | None = None) -> list[float]:
    """Decode little-endian IEEE-754 float16 base64 into Python floats."""
    if not isinstance(b64_str, str):
        raise ValueError("Expected base64 string for float16 array")
    raw = base64.b64decode(b64_str.encode("ascii"), validate=True)
    if (len(raw) % 2) != 0:
        raise ValueError(f"Invalid float16 byte length {len(raw)} (must be even)")
    n = len(raw) // 2
    if expected_len is not None and n != expected_len:
        raise ValueError(f"float16 array length {n} != expected {expected_len}")
    vals = [float(x) for x in struct.unpack(f"<{n}e", raw)] if n else []
    for i, fv in enumerate(vals):
        if not math.isfinite(fv):
            raise ValueError(f"Decoded non-finite float16 value at index {i}")
    return vals


def encode_u32_b64(values: Sequence[int]) -> str:
    """Encode non-negative uint32 integers as little-endian base64."""
    buf = bytearray(len(values) * 4)
    for i, v in enumerate(values):
        iv = int(v)
        if iv < 0 or iv > 0xFFFFFFFF:
            raise ValueError(f"uint32 value out of range at index {i}: {iv}")
        struct.pack_into("<I", buf, i * 4, iv)
    return base64.b64encode(bytes(buf)).decode("ascii")


def decode_u32_b64(b64_str: str, expected_len: int | None = None) -> list[int]:
    """Decode little-endian uint32 base64 into Python ints."""
    if not isinstance(b64_str, str):
        raise ValueError("Expected base64 string for uint32 array")
    raw = base64.b64decode(b64_str.encode("ascii"), validate=True)
    if (len(raw) % 4) != 0:
        raise ValueError(f"Invalid uint32 byte length {len(raw)} (must be multiple of 4)")
    n = len(raw) // 4
    if expected_len is not None and n != expected_len:
        raise ValueError(f"uint32 array length {n} != expected {expected_len}")
    return list(struct.unpack(f"<{n}I", raw)) if n else []


def encode_u8_b64(values: Sequence[int]) -> str:
    """Encode uint8 integers (0..255) as base64."""
    out = bytearray(len(values))
    for i, v in enumerate(values):
        iv = int(v)
        if iv < 0 or iv > 255:
            raise ValueError(f"uint8 value out of range at index {i}: {iv}")
        out[i] = iv
    return base64.b64encode(bytes(out)).decode("ascii")


def decode_u8_b64(b64_str: str, expected_len: int | None = None) -> list[int]:
    """Decode uint8 base64 into Python ints."""
    if not isinstance(b64_str, str):
        raise ValueError("Expected base64 string for uint8 array")
    raw = base64.b64decode(b64_str.encode("ascii"), validate=True)
    if expected_len is not None and len(raw) != expected_len:
        raise ValueError(f"uint8 array length {len(raw)} != expected {expected_len}")
    return list(raw)


def _require_sha64(val: Any, label: str) -> str:
    if not isinstance(val, str) or not _SHA64_RX.fullmatch(val):
        raise ValueError(f"{label} must be a 64-char lowercase SHA-256 hex string, got {val!r}")
    return val


def validate_stats_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate a `utq.stats.v1` per-expert/per-projection sidecar document."""
    if not isinstance(doc, dict):
        raise ValueError("utq_stats document must be a JSON object")
    if doc.get("schema_version") != UTQ_STATS_SCHEMA:
        raise ValueError(f"Unsupported stats schema_version={doc.get('schema_version')!r}, expected {UTQ_STATS_SCHEMA}")
    if "ref_mode" in doc and doc["ref_mode"] != "source":
        raise ValueError("utq_stats.ref_mode must be 'source'")
    _require_sha64(doc.get("compat_fingerprint"), "compat_fingerprint")
    msrc = doc.get("metric_source")
    if not isinstance(msrc, str) or msrc not in VALID_STATS_METRIC_SOURCES:
        raise ValueError(f"utq_stats.metric_source={msrc!r} must be one of {sorted(VALID_STATS_METRIC_SOURCES)}")
    layers = doc.get("layers")
    if not isinstance(layers, dict) or not layers:
        raise ValueError("utq_stats.layers must be a non-empty object")
    for lkey, linfo in layers.items():
        if not isinstance(linfo, dict):
            raise ValueError(f"utq_stats.layers[{lkey!r}] must be an object")
        projs = linfo.get("projections")
        if not isinstance(projs, dict) or not projs:
            raise ValueError(f"utq_stats.layers[{lkey!r}].projections must be a non-empty object")
        for pkey, pinfo in projs.items():
            if not isinstance(pinfo, dict):
                raise ValueError(f"utq_stats projection {pkey!r} must be an object")
            num_experts = int(pinfo.get("num_experts", 0))
            if num_experts <= 0:
                raise ValueError(f"utq_stats {pkey!r}: num_experts must be positive")
            if "trellis_bytes_per_expert" in pinfo:
                tbe = pinfo["trellis_bytes_per_expert"]
                if isinstance(tbe, bool) or not isinstance(tbe, int) or tbe <= 0:
                    raise ValueError(f"utq_stats {pkey!r}: trellis_bytes_per_expert must be positive int")
            if "H_err" in pinfo or "moe_hits" in pinfo:
                err, hits = pinfo.get("H_err"), pinfo.get("moe_hits")
                if not isinstance(err, list) or not isinstance(hits, list) or len(err) != len(hits):
                    raise ValueError("Expected paired per-expert H_err and moe_hits arrays")
                if any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in err):
                    raise ValueError("Invalid H_err ratio")
                if len(err) != num_experts or any(type(x) is not int or not 0 <= x <= 0xFFFFFFFF for x in hits):
                    raise ValueError("Invalid expert count or moe_hits")
            if "expert_hits_u32_b64" in pinfo:
                decode_u32_b64(pinfo["expert_hits_u32_b64"], expected_len=num_experts)
            for arr_key in ("h_err_f16_b64", "snr_db_f16_b64", "norm2_f16_b64"):
                if arr_key in pinfo and pinfo[arr_key] is not None:
                    decode_f16_b64(pinfo[arr_key], expected_len=num_experts)
            if "bpw_x2" in pinfo and "codebook_id" in pinfo:
                if not valid_bpw_codebook(int(pinfo["bpw_x2"]), int(pinfo["codebook_id"])):
                    raise ValueError(f"utq_stats {pkey!r}: invalid (bpw_x2, codebook_id)")
    return doc


def validate_router_profile_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate a `utq.router_profile.v1` domain routing trace."""
    if not isinstance(doc, dict):
        raise ValueError("router_profile document must be a JSON object")
    if doc.get("schema_version") != UTQ_ROUTER_PROFILE_SCHEMA:
        raise ValueError(
            f"Unsupported router_profile schema_version={doc.get('schema_version')!r} "
            f"(expected {UTQ_ROUTER_PROFILE_SCHEMA!r})"
        )
    if not isinstance(doc.get("profile_name"), str) or not doc["profile_name"].strip():
        raise ValueError("router_profile.profile_name must be a non-empty string")
    if int(doc.get("tokens_traced", 0)) < 0:
        raise ValueError("router_profile.tokens_traced must be >= 0")
    layers = doc.get("layers")
    if not isinstance(layers, dict) or not layers:
        raise ValueError("router_profile.layers must be a non-empty object")
    for lkey, linfo in layers.items():
        if not isinstance(linfo, dict):
            raise ValueError(f"router_profile.layers[{lkey!r}] must be an object")
        num_experts = int(linfo.get("num_experts", 0))
        if num_experts <= 0:
            raise ValueError(f"router_profile.layers[{lkey!r}]: num_experts must be positive")
        g2 = decode_f16_b64(linfo["routing_weight_sq_share_f16_b64"], expected_len=num_experts)
        if any(v < 0.0 for v in g2):
            raise ValueError(f"router_profile.layers[{lkey!r}]: negative routing_weight_sq_share")
        decode_u32_b64(linfo["expert_hits_u32_b64"], expected_len=num_experts)
    return doc


def validate_index_doc(doc: dict[str, Any], *, allow_local: bool = True) -> dict[str, Any]:
    """Strictly validate a `utq.index.v1` UTQ Index document (including optional `index_sha256`)."""
    if not isinstance(doc, dict):
        raise ValueError("utq_index document must be a JSON object")
    if doc.get("schema_version") != UTQ_INDEX_SCHEMA:
        raise ValueError(
            f"Unsupported index schema_version={doc.get('schema_version')!r} (expected {UTQ_INDEX_SCHEMA!r})"
        )
    _require_sha64(doc.get("compat_fingerprint"), "compat_fingerprint")
    if not isinstance(doc.get("base_model"), str) or not doc["base_model"].strip():
        raise ValueError("utq_index.base_model must be a non-empty string")
    recorded_sha = doc.get("index_sha256")
    if recorded_sha is not None:
        _require_sha64(recorded_sha, "index_sha256")
        body = {k: v for k, v in doc.items() if k != "index_sha256"}
        actual_sha = canonical_json_sha256(body)
        if actual_sha != recorded_sha:
            raise ValueError(f"utq_index.index_sha256 mismatch (recorded={recorded_sha}, actual={actual_sha})")
    sources = doc.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("utq_index.sources must be a non-empty list")
    seen_pairs: set[tuple[int, int]] = set()
    seen_keys: set[str] = set()
    for i, d in enumerate(sources):
        if not isinstance(d, dict):
            raise ValueError(f"utq_index.sources[{i}] must be an object")
        rx2, cb = int(d.get("bpw_x2", -1)), int(d.get("codebook_id", -1))
        if not valid_bpw_codebook(rx2, cb):
            raise ValueError(f"utq_index.sources[{i}]: invalid (bpw_x2={rx2}, codebook_id={cb})")
        if (rx2, cb) in seen_pairs:
            raise ValueError(f"utq_index.sources[{i}]: duplicate source for (bpw_x2={rx2}, codebook_id={cb})")
        seen_pairs.add((rx2, cb))
        skey = d.get("key")
        if skey is not None:
            skey_s = str(skey)
            if skey_s in seen_keys:
                raise ValueError(f"utq_index.sources[{i}]: duplicate source key {skey_s!r}")
            seen_keys.add(skey_s)
        if "metric_source" in d and d["metric_source"] is not None:
            if d["metric_source"] not in VALID_STATS_METRIC_SOURCES:
                raise ValueError(
                    f"utq_index.sources[{i}]: invalid metric_source={d['metric_source']!r}"
                )
        _validate_source_entry(d, f"utq_index.sources[{i}]", allow_local=allow_local)

    features = doc.get("required_features", [])
    if not isinstance(features, list) or (UTQ_FEATURE_RATE_HIGH in features) != any(r >= 13 for r, _ in seen_pairs):
        raise ValueError("utq_index.required_features must declare rate_high exactly for high precision sources")
    if doc.get("stats_metric_source") is not None:
        if doc["stats_metric_source"] not in VALID_STATS_METRIC_SOURCES:
            raise ValueError(f"utq_index.stats_metric_source={doc['stats_metric_source']!r} is invalid")

    if (raw_sstats := doc.get("source_stats")) is not None:
        _validate_index_source_stats(raw_sstats, sources)

    base_comps = doc.get("base_components")
    if base_comps is not None:
        if not isinstance(base_comps, dict):
            raise ValueError("utq_index.base_components must be an object")
        for cname, cspec in base_comps.items():
            if not isinstance(cspec, dict) or not isinstance(cspec.get("variants"), dict) or not cspec["variants"]:
                raise ValueError(f"utq_index.base_components[{cname!r}] requires non-empty variants map")
            dflt = cspec.get("default_variant")
            if dflt is not None and dflt not in cspec["variants"]:
                raise ValueError(f"utq_index.base_components[{cname!r}].default_variant={dflt!r} not in variants")
            for vname, vspec in cspec["variants"].items():
                if not isinstance(vspec, dict) or float(vspec.get("resident_gib", -1.0)) < 0.0:
                    raise ValueError(f"utq_index.base_components[{cname!r}].variants[{vname!r}]: invalid resident_gib")

    doms = doc.get("domain_profiles")
    if doms is not None:
        if not isinstance(doms, dict):
            raise ValueError("utq_index.domain_profiles must be an object")
        for dname, dprof in doms.items():
            if not isinstance(dprof, dict) or not isinstance(dprof.get("layers"), dict):
                raise ValueError(f"utq_index.domain_profiles[{dname!r}] must contain a layers map")
    return doc


def validate_recipe_doc(
    doc: dict[str, Any],
    *,
    allow_local: bool = True,
    allow_redacted: bool = False,
) -> dict[str, Any]:
    """Strictly validate a `<200 KB` shareable `utq.recipe.v1` checkpoint mixing recipe."""
    if not isinstance(doc, dict):
        raise ValueError("utq_recipe document must be a JSON object")
    if doc.get("schema_version") != UTQ_RECIPE_SCHEMA:
        raise ValueError(
            f"Unsupported recipe schema_version={doc.get('schema_version')!r} (expected {UTQ_RECIPE_SCHEMA!r})"
        )
    _require_sha64(doc.get("compat_fingerprint"), "compat_fingerprint")
    if not isinstance(doc.get("base_model"), str) or not doc["base_model"].strip():
        raise ValueError("utq_recipe.base_model must be a non-empty string")
    if "metric_source" in doc and doc["metric_source"] is not None:
        if doc["metric_source"] not in VALID_RECIPE_METRIC_SOURCES:
            raise ValueError(f"utq_recipe.metric_source={doc['metric_source']!r} is invalid")
    if "warnings" in doc and doc["warnings"] is not None:
        ws = doc["warnings"]
        if not isinstance(ws, list) or not all(isinstance(w, str) and w.strip() for w in ws):
            raise ValueError("utq_recipe.warnings must be a list of non-empty strings")
    recorded_sha = doc.get("recipe_sha256")
    if recorded_sha is not None:
        _require_sha64(recorded_sha, "recipe_sha256")
        body = {k: v for k, v in doc.items() if k != "recipe_sha256"}
        actual_sha = canonical_json_sha256(body)
        if actual_sha != recorded_sha:
            raise ValueError(f"utq_recipe.recipe_sha256 mismatch (recorded={recorded_sha}, actual={actual_sha})")
    sources = doc.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("utq_recipe.sources must be a non-empty object")
    seen_pairs: dict[tuple[int, int], str] = {}
    for sk, sv in sources.items():
        if not isinstance(sv, dict):
            raise ValueError(f"utq_recipe.sources[{sk!r}] must be an object")
        _validate_source_entry(
            sv, f"utq_recipe.sources[{sk!r}]", allow_local=allow_local, allow_redacted=allow_redacted
        )
        if "bpw_x2" not in sv or "codebook_id" not in sv:
            raise ValueError(f"utq_recipe.sources[{sk!r}]: bpw_x2 and codebook_id are required")
        rx2, cb = int(sv["bpw_x2"]), int(sv["codebook_id"])
        if not valid_bpw_codebook(rx2, cb):
            raise ValueError(f"utq_recipe.sources[{sk!r}]: invalid (bpw_x2={rx2}, codebook_id={cb})")
        if (rx2, cb) in seen_pairs:
            raise ValueError(
                f"utq_recipe.sources[{sk!r}]: duplicate source for (bpw_x2={rx2}, codebook_id={cb}) "
                f"(already defined by {seen_pairs[(rx2, cb)]!r})"
            )
        seen_pairs[(rx2, cb)] = str(sk)
    layers = doc.get("layers")
    if not isinstance(layers, dict) or not layers:
        raise ValueError("utq_recipe.layers must be a non-empty object")
    for lkey, lspec in layers.items():
        if not isinstance(lspec, dict):
            raise ValueError(f"utq_recipe.layers[{lkey!r}] must be an object")
        mode = str(lspec.get("mode", ""))
        if mode == "whole_layer":
            if str(lspec.get("source", "")) not in sources:
                raise ValueError(f"utq_recipe.layers[{lkey!r}]: unknown source {lspec.get('source')!r}")
        elif mode == "per_projection":
            pmap = lspec.get("projections")
            if not isinstance(pmap, dict) or not pmap:
                raise ValueError(f"utq_recipe.layers[{lkey!r}]: per_projection requires projections map")
            for pkey, sref in pmap.items():
                if str(sref) not in sources:
                    raise ValueError(f"utq_recipe.layers[{lkey!r}].projections[{pkey!r}]: unknown source {sref!r}")
        elif mode == "per_expert":
            num_experts = int(lspec.get("num_experts", 0))
            if num_experts <= 0:
                raise ValueError(f"utq_recipe.layers[{lkey!r}]: per_expert requires positive num_experts")
            pmap = lspec.get("projections")
            if not isinstance(pmap, dict) or not pmap:
                raise ValueError(f"utq_recipe.layers[{lkey!r}]: per_expert requires projections map")
            for pkey, pspec in pmap.items():
                if isinstance(pspec, str):
                    if pspec not in sources:
                        raise ValueError(f"utq_recipe.layers[{lkey!r}].projections[{pkey!r}]: unknown source {pspec!r}")
                elif isinstance(pspec, dict):
                    rates = decode_u8_b64(pspec["expert_bpw_x2_b64"], expected_len=num_experts)
                    cbs = decode_u8_b64(pspec["expert_codebook_id_b64"], expected_len=num_experts)
                    for e, (r, cb) in enumerate(zip(rates, cbs)):
                        if not valid_bpw_codebook(r, cb):
                            raise ValueError(
                                f"utq_recipe.layers[{lkey!r}].projections[{pkey!r}][{e}]: invalid ({r}, {cb})"
                            )
                else:
                    raise ValueError(f"utq_recipe.layers[{lkey!r}].projections[{pkey!r}]: invalid spec")
        else:
            raise ValueError(f"utq_recipe.layers[{lkey!r}]: invalid mode={mode!r}")
    return doc


def _validate_index_source_stats(source_stats: Any, sources: list[dict[str, Any]]) -> None:
    """Validate structure and layer/projection/expert coverage of `utq_index.source_stats`."""
    if not isinstance(source_stats, dict):
        raise ValueError("utq_index.source_stats must be an object")
    source_by_key = {str(d.get("key") or f"r{d['bpw_x2']}_cb{d['codebook_id']}"): d for d in sources}
    layer_shapes: dict[str, tuple[tuple[str, ...], int]] = {}
    for sk, s_layers in source_stats.items():
        if sk not in source_by_key:
            raise ValueError(f"utq_index.source_stats[{sk!r}] does not match any declared source key")
        if not isinstance(s_layers, dict) or not s_layers:
            raise ValueError(f"utq_index.source_stats[{sk!r}] must be a non-empty per-layer object")
        expected_layers = set((source_by_key[sk].get("shards") or {}).keys())
        missing_layers = sorted(expected_layers - set(s_layers.keys()))
        if missing_layers:
            raise ValueError(
                f"utq_index.source_stats[{sk!r}] is missing layer stats for {missing_layers[:4]}"
            )
        for lkey, linfo in s_layers.items():
            if not isinstance(linfo, dict):
                raise ValueError(f"utq_index.source_stats[{sk!r}][{lkey!r}] must be an object")
            projs = linfo.get("projections")
            if not isinstance(projs, dict) or not projs:
                raise ValueError(f"utq_index.source_stats[{sk!r}][{lkey!r}].projections must be non-empty")
            layer_e: int | None = None
            for pkey, pinfo in projs.items():
                if not isinstance(pinfo, dict):
                    raise ValueError(f"utq_index.source_stats[{sk!r}][{lkey!r}][{pkey!r}] must be an object")
                ne = pinfo.get("num_experts")
                if isinstance(ne, bool) or not isinstance(ne, int) or ne <= 0:
                    raise ValueError(f"utq_index.source_stats[{sk!r}][{lkey!r}][{pkey!r}]: invalid num_experts={ne!r}")
                if layer_e is None:
                    layer_e = ne
                elif layer_e != ne:
                    raise ValueError(
                        f"utq_index.source_stats[{sk!r}][{lkey!r}]: mismatched num_experts ({ne} != {layer_e})"
                    )
                tbe = pinfo.get("trellis_bytes_per_expert")
                if isinstance(tbe, bool) or not isinstance(tbe, int) or tbe <= 0:
                    raise ValueError(
                        f"utq_index.source_stats[{sk!r}][{lkey!r}][{pkey!r}]: invalid trellis_bytes_per_expert={tbe!r}"
                    )
                if pinfo.get("h_err_f16_b64") is None:
                    raise ValueError(
                        f"utq_index.source_stats[{sk!r}][{lkey!r}][{pkey!r}]: missing required h_err_f16_b64"
                    )
                if "expert_hits_u32_b64" in pinfo:
                    decode_u32_b64(pinfo["expert_hits_u32_b64"], expected_len=ne)
                herr = decode_f16_b64(pinfo["h_err_f16_b64"], expected_len=ne)
                if any(not math.isfinite(v) or v < 0.0 for v in herr):
                    raise ValueError(
                        f"utq_index.source_stats[{sk!r}][{lkey!r}][{pkey!r}]: h_err_f16_b64 contains negative/non-finite value"
                    )
                for arr_key in ("snr_db_f16_b64", "norm2_f16_b64"):
                    if arr_key in pinfo and pinfo[arr_key] is not None:
                        decode_f16_b64(pinfo[arr_key], expected_len=ne)
            assert layer_e is not None
            exp_roles, exp_ne = resolve_source_shard_geometry(source_by_key[sk], lkey)
            if exp_roles is not None and not set(projs.keys()).issubset(set(exp_roles)):
                raise ValueError(
                    f"utq_index.source_stats[{sk!r}][{lkey!r}]: unknown projection(s) {sorted(set(projs) - set(exp_roles))}"
                )
            if exp_ne is not None and layer_e > exp_ne:
                raise ValueError(f"utq_index.source_stats[{sk!r}][{lkey!r}]: num_experts {layer_e} > shard {exp_ne}")
            sig = (tuple(sorted(projs.keys())), layer_e)
            if lkey in layer_shapes and layer_shapes[lkey] != sig:
                raise ValueError(
                    f"utq_index.source_stats[{sk!r}][{lkey!r}]: projection/expert schema {sig} != {layer_shapes[lkey]}"
                )
            layer_shapes[lkey] = sig


def check_source_stats_coverage(
    source_stats: Any,
    source_keys: Sequence[str],
    common_layers: Sequence[str],
    sources: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, str | None]:
    """Return `(True, None)` iff every `(source_key, layer, projection, expert)` has complete measured stats."""
    if not isinstance(source_stats, dict) or not source_keys or not common_layers:
        return False, "missing source_stats table"
    src_by_key: dict[str, dict[str, Any]] = {}
    if isinstance(sources, dict):
        src_by_key = {str(k): v for k, v in sources.items() if isinstance(v, dict)}
    elif sources is not None:
        src_by_key = {str(d.get("key") or f"r{d['bpw_x2']}_cb{d['codebook_id']}"): d for d in sources if isinstance(d, dict)}
    for sk in source_keys:
        s_layers = source_stats.get(sk)
        if not isinstance(s_layers, dict) or not s_layers:
            return False, f"source {sk!r} has no per-layer stats"
        for lkey in common_layers:
            linfo = s_layers.get(lkey)
            if not isinstance(linfo, dict):
                return False, f"source {sk!r} missing stats for layer {lkey!r}"
            projs = linfo.get("projections")
            if not isinstance(projs, dict) or not projs:
                return False, f"source {sk!r} layer {lkey!r} missing projections"
    for lkey in common_layers:
        ref_roles = sorted(source_stats[source_keys[0]][lkey]["projections"].keys())
        ref_e = int(source_stats[source_keys[0]][lkey]["projections"][ref_roles[0]].get("num_experts", 0))
        if ref_e <= 0:
            return False, f"layer {lkey!r} has non-positive num_experts"
        for sk in source_keys:
            projs = source_stats[sk][lkey]["projections"]
            if sorted(projs.keys()) != ref_roles:
                return False, f"source {sk!r} layer {lkey!r} projection roles {sorted(projs.keys())} != {ref_roles}"
            if sk in src_by_key:
                try:
                    exp_roles, exp_ne = resolve_source_shard_geometry(src_by_key[sk], lkey)
                except Exception as exc:
                    return False, f"source {sk!r} layer {lkey!r} shard geometry check failed: {exc}"
                if exp_roles is None or exp_ne is None:
                    return False, f"source {sk!r} layer {lkey!r} lacks verified shard geometry"
                if sorted(projs.keys()) != sorted(exp_roles) or ref_e != exp_ne:
                    return False, f"source {sk!r} layer {lkey!r} stats geometry != shard ({exp_roles}, E={exp_ne})"
            for role in ref_roles:
                pinfo = projs[role]
                ne = pinfo.get("num_experts")
                tbe = pinfo.get("trellis_bytes_per_expert")
                if isinstance(ne, bool) or ne != ref_e or isinstance(tbe, bool) or not isinstance(tbe, int) or tbe <= 0:
                    return False, f"source {sk!r} layer {lkey!r} {role!r} invalid expert/byte metadata"
                if pinfo.get("h_err_f16_b64") is None:
                    return False, f"source {sk!r} layer {lkey!r} {role!r} missing h_err_f16_b64"
                try:
                    decode_f16_b64(pinfo["h_err_f16_b64"], expected_len=ref_e)
                except Exception as exc:
                    return False, f"source {sk!r} layer {lkey!r} {role!r} invalid h_err_f16_b64: {exc}"
    return True, None


def budget_component_warnings(recipe: dict[str, Any]) -> list[str]:
    """Return canonical warnings for budgeted non-default component variants not materialized by overlays."""
    sel_comps = recipe.get("selected_components") or {}
    if not isinstance(sel_comps, dict):
        return []
    return [
        f"Component {c}={cs.get('variant')!r} was budgeted in the recipe but is not materialized by overlay assembly."
        for c, cs in sorted(sel_comps.items())
        if isinstance(cs, dict) and str(cs.get("variant", "")) not in ("", "bf16", "none")
    ]
