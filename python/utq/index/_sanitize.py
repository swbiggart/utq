# SPDX-License-Identifier: Apache-2.0
"""Strict schema-rebuilding sanitization for `utq.recipe.v1` publishing to Hugging Face Hub."""
from __future__ import annotations

import math
import pathlib
import re
from typing import Any

from ..pack.index_schemas import budget_component_warnings
from ._joint_schema import validate_joint_plan_entry
from ..pack import (
    UTQ_RECIPE_SCHEMA,
    canonical_json_sha256,
    is_pinned_commit_sha,
    is_valid_hf_repo_id,
    validate_recipe_doc,
)

_SAFE_TOKEN_RX = re.compile(r"[A-Za-z0-9._-]{1,64}")
_SAFE_REL_FILE_RX = re.compile(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*")
_SAFE_NOTE_RX = re.compile(r"[A-Za-z0-9 _.,;!?()+\-%=]{1,256}")
_HEX64_RX = re.compile(r"[0-9a-f]{64}")
_WFP_RX = re.compile(r"(?:[0-9a-f]{16,64}|empty)")
_COMPAT_REV_RX = re.compile(r"(?:utq-compat|sha256):[0-9a-f]{16,64}")
_REMOTE_URL_RX = re.compile(r"\b(?:https?|s3|hf)://(?![/?#])[^\s<>\"',;|()\[\]{}]+", re.I)
_LOCAL_ABS_PATH_RX = re.compile(
    r"(?:(?<![\w.:/])/(?:[\w.-]+/)+[\w.-]*|(?:^|[\s\"'(])~/[\w.-]+|file:///|[A-Za-z]:[\\/]|\\\\[\w.-]+\\)",
    re.I,
)
_CANONICAL_AUX_NAMES = {
    "embed": "model-utq-embed.safetensors",
    "lm_head": "model-utq-lm_head.safetensors",
}


def _require_int_field(mapping: dict[str, Any], key: str, label: str) -> int:
    if key not in mapping or isinstance(mapping[key], bool):
        raise ValueError(f"{label}: missing required integer field {key!r}")
    try:
        return int(mapping[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: invalid integer field {key!r}={mapping[key]!r}") from exc


def _assert_no_local_paths(value: Any, path: str = "$") -> None:
    """Fail closed if any sanitized recipe key or string contains a local filesystem path."""
    if isinstance(value, dict):
        for k, v in value.items():
            _assert_no_local_paths(k, f"{path}.<key>")
            _assert_no_local_paths(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _assert_no_local_paths(v, f"{path}[{i}]")
    elif isinstance(value, str):
        text = _REMOTE_URL_RX.sub(" ", value) if "://" in value else value
        if _LOCAL_ABS_PATH_RX.search(text):
            raise ValueError(f"Refusing local path in sanitized recipe at {path}: {value!r}")


def _sanitize_joint_plan(jp: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Allowlist `joint_plan` metadata, stripping local donor paths while keeping rates and SHA-256 pins."""
    had_local = False
    out: dict[str, Any] = {}
    if isinstance(jp.get("dense_donors"), dict):
        clean_donors: dict[str, dict[str, Any]] = {}
        for dkey, dinfo in sorted(jp["dense_donors"].items()):
            safe_dk = _require_safe_key(dkey, "joint_plan.dense_donors")
            if not isinstance(dinfo, dict):
                raise ValueError(f"joint_plan.dense_donors[{safe_dk}]: expected mapping")
            raw_ldir = dinfo.get("local_dir")
            if isinstance(raw_ldir, str) and raw_ldir.strip():
                had_local = True
            elif raw_ldir is not None:
                raise ValueError(f"joint_plan.dense_donors[{safe_dk}].local_dir: expected string or null")
            entry: dict[str, Any] = {
                "bpw_x2": _require_int_field(dinfo, "bpw_x2", f"joint_plan.dense_donors[{safe_dk}]"),
                "codebook_id": _require_int_field(dinfo, "codebook_id", f"joint_plan.dense_donors[{safe_dk}]"),
            }
            if isinstance(dinfo.get("layer_shas"), dict):
                lshas: dict[str, str] = {}
                for lk, sha in sorted(
                    dinfo["layer_shas"].items(),
                    key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0,
                ):
                    safe_lk = _require_safe_key(lk, f"joint_plan.dense_donors[{safe_dk}].layer_shas")
                    if not isinstance(sha, str) or not _HEX64_RX.fullmatch(sha):
                        raise ValueError(
                            f"joint_plan.dense_donors[{safe_dk}].layer_shas[{safe_lk}]: invalid sha256={sha!r}"
                        )
                    lshas[safe_lk] = sha
                entry["layer_shas"] = lshas
            if isinstance(dinfo.get("layer_bpw_x2"), dict):
                lbpw: dict[str, int] = {}
                for lk, rx2 in sorted(
                    dinfo["layer_bpw_x2"].items(),
                    key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0,
                ):
                    safe_lk = _require_safe_key(lk, f"joint_plan.dense_donors[{safe_dk}].layer_bpw_x2")
                    if isinstance(rx2, bool) or not isinstance(rx2, int) or rx2 <= 0:
                        raise ValueError(
                            f"joint_plan.dense_donors[{safe_dk}].layer_bpw_x2[{safe_lk}]: invalid bpw_x2={rx2!r}"
                        )
                    lbpw[safe_lk] = rx2
                entry["layer_bpw_x2"] = lbpw
            clean_donors[safe_dk] = entry
        out["dense_donors"] = clean_donors
    if isinstance(jp.get("layer_dense_donor"), dict):
        out["layer_dense_donor"] = {
            _require_safe_key(lk, "joint_plan.layer_dense_donor"): _require_safe_key(
                dv, f"joint_plan.layer_dense_donor[{lk}]"
            )
            for lk, dv in sorted(
                jp["layer_dense_donor"].items(),
                key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0,
            )
        }
    if isinstance(jp.get("layer_dense_bytes"), dict):
        out["layer_dense_bytes"] = {
            _require_safe_key(lk, "joint_plan.layer_dense_bytes"): int(bv)
            for lk, bv in sorted(
                jp["layer_dense_bytes"].items(),
                key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0,
            )
            if not isinstance(bv, bool) and isinstance(bv, int) and bv >= 0
        }
    if "has_explicit_dense" in jp:
        out["has_explicit_dense"] = bool(jp["has_explicit_dense"])
    for field in ("embed", "lm_head"):
        ainfo = jp.get(field)
        if ainfo is None:
            out[field] = None
            continue
        if not isinstance(ainfo, dict):
            raise ValueError(f"joint_plan.{field}: expected mapping or null")
        if "key" not in ainfo:
            raise ValueError(f"joint_plan.{field}: missing required field 'key'")
        clean_a: dict[str, Any] = {
            "key": _require_safe_key(ainfo["key"], f"joint_plan.{field}.key"),
            "bpw_x2": _require_int_field(ainfo, "bpw_x2", f"joint_plan.{field}"),
            "codebook_id": _require_int_field(ainfo, "codebook_id", f"joint_plan.{field}"),
            "size_bytes": _require_int_field(ainfo, "size_bytes", f"joint_plan.{field}"),
        }
        loss_val = ainfo.get("loss")
        if loss_val is None:
            clean_a["loss"] = None
        elif not isinstance(loss_val, bool) and isinstance(loss_val, (int, float)) and math.isfinite(float(loss_val)):
            clean_a["loss"] = float(loss_val)
        sha_val = ainfo.get("sha256")
        if sha_val is not None and sha_val != "":
            if not isinstance(sha_val, str) or not _HEX64_RX.fullmatch(sha_val):
                raise ValueError(f"joint_plan.{field}.sha256: invalid sha256={sha_val!r}")
            clean_a["sha256"] = sha_val
        raw_path = ainfo.get("path")
        raw_fn = ainfo.get("filename")
        if isinstance(raw_path, str) and raw_path.strip():
            had_local = True
            raw_fn = _CANONICAL_AUX_NAMES[field]
        elif raw_path is not None:
            raise ValueError(f"joint_plan.{field}.path: expected string or null")
        if isinstance(raw_fn, str) and raw_fn:
            if "/" in raw_fn or "\\" in raw_fn or not _is_safe_rel_component_file(raw_fn):
                raise ValueError(f"joint_plan.{field}.filename: unsafe basename {raw_fn!r}")
            clean_a["filename"] = raw_fn
        out[field] = clean_a
    mr = jp.get("max_rates")
    out["max_rates"] = None if mr is None else int(mr)
    if isinstance(jp.get("active_expert_tiers"), list):
        out["active_expert_tiers"] = [
            _require_safe_key(t, "joint_plan.active_expert_tiers") for t in jp["active_expert_tiers"]
        ]
    for ik in (
        "dense_bytes_total", "embed_bytes", "lm_head_bytes", "moe_trellis_bytes",
        "ragged_overhead_bytes", "total_bytes", "target_bytes", "headroom_bytes", "candidates_evaluated",
    ):
        iv = jp.get(ik)
        if not isinstance(iv, bool) and isinstance(iv, int):
            out[ik] = iv
    return out, had_local


def _require_safe_key(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not _SAFE_TOKEN_RX.fullmatch(raw) or ".." in raw:
        raise ValueError(f"Unsafe {label} key {raw!r} for Hub publish")
    return raw


def _is_safe_rel_component_file(raw: Any) -> bool:
    if not isinstance(raw, str) or not raw or len(raw) > 256:
        return False
    if not _SAFE_REL_FILE_RX.fullmatch(raw):
        return False
    return ".." not in pathlib.PurePosixPath(raw).parts


def _is_safe_plain_note(raw: Any) -> bool:
    if not isinstance(raw, str) or ".." in raw:
        return False
    return bool(_SAFE_NOTE_RX.fullmatch(raw))


def _sanitize_component_entry(cspec: dict[str, Any]) -> dict[str, Any]:
    """Allowlist and strictly type-validate component metadata so zero local paths can leak."""
    entry: dict[str, Any] = {}
    v = cspec.get("variant")
    if isinstance(v, str) and _SAFE_TOKEN_RX.fullmatch(v):
        entry["variant"] = v
    dt = cspec.get("dtype")
    if isinstance(dt, str) and _SAFE_TOKEN_RX.fullmatch(dt):
        entry["dtype"] = dt
    for nk in ("resident_gib", "kl_delta"):
        val = cspec.get(nk)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
            entry[nk] = float(val)
    nb = cspec.get("bytes")
    if not isinstance(nb, bool) and isinstance(nb, int) and nb >= 0:
        entry["bytes"] = nb
    if is_valid_hf_repo_id(cspec.get("repo")):
        entry["repo"] = str(cspec["repo"])
    if is_pinned_commit_sha(cspec.get("revision")):
        entry["revision"] = str(cspec["revision"])
    if _is_safe_plain_note(cspec.get("notes")):
        entry["notes"] = str(cspec["notes"])
    if isinstance(cspec.get("files"), list) and all(_is_safe_rel_component_file(f) for f in cspec["files"]):
        entry["files"] = [str(f) for f in cspec["files"]]
    return entry


def _sanitize_shard_entry(sinfo: dict[str, Any], label: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "filename": str(sinfo["filename"]),
        "size_bytes": int(sinfo["size_bytes"]),
    }
    sha = sinfo.get("sha256")
    if sha is not None and sha != "":
        if not isinstance(sha, str) or not _HEX64_RX.fullmatch(sha):
            raise ValueError(f"{label}: invalid sha256={sha!r}")
        out["sha256"] = sha
    wfp = sinfo.get("weight_content_fp")
    if wfp is not None and str(wfp).strip() != "":
        wfp_s = str(wfp).strip()
        if not _WFP_RX.fullmatch(wfp_s):
            raise ValueError(f"{label}: invalid weight_content_fp={wfp!r} (expected lowercase 16..64-hex or 'empty')")
        out["weight_content_fp"] = wfp_s
    return out


def _sanitize_source_entry(dk: str, d: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    kind = d.get("source_kind")
    if kind == "hf" and "local_dir" in d:
        raise ValueError(f"HF source {dk!r} must not carry local_dir")
    raw_author = d.get("author")
    safe_author = str(raw_author) if isinstance(raw_author, str) and _SAFE_TOKEN_RX.fullmatch(raw_author) else ""
    raw_shards = d.get("shards") or {}
    shards: dict[str, dict[str, Any]] = {}
    for lk, sv in sorted(raw_shards.items()):
        safe_lk = _require_safe_key(lk, f"sources[{dk}].shards")
        if not isinstance(sv, dict):
            raise ValueError(f"sources[{dk}].shards[{safe_lk}]: expected mapping")
        shards[safe_lk] = _sanitize_shard_entry(sv, f"sources[{dk}].shards[{safe_lk}]")
    if set(shards.keys()) != set(raw_shards.keys()):
        raise ValueError(f"sources[{dk}]: shard key mismatch after sanitization")

    if kind in ("local", "local_redacted") or "local_dir" in d:
        return (
            {
                "source_kind": "local_redacted",
                "author": safe_author or "local",
                "bpw_x2": int(d["bpw_x2"]),
                "codebook_id": int(d["codebook_id"]),
                "shards": shards,
            },
            True,
        )
    repo_id = str(d["repo_id"])
    owner = repo_id.split("/", 1)[0] if "/" in repo_id else ""
    return (
        {
            "source_kind": "hf",
            "author": safe_author or owner,
            "repo_id": repo_id,
            "revision": str(d["revision"]),
            "bpw_x2": int(d["bpw_x2"]),
            "codebook_id": int(d["codebook_id"]),
            "shards": shards,
        },
        False,
    )


def _sanitize_layer_entry(lk: str, ls: dict[str, Any], valid_sources: set[str]) -> dict[str, Any]:
    mode = str(ls["mode"])
    if mode == "whole_layer":
        source = _require_safe_key(ls["source"], f"layers[{lk}].source")
        return {"mode": "whole_layer", "source": source}
    raw_projs = ls.get("projections")
    if not isinstance(raw_projs, dict) or not raw_projs:
        raise ValueError(f"layers[{lk}]: projections must be a non-empty mapping")
    if mode == "per_projection":
        projs: dict[str, Any] = {}
        for r, dk in sorted(raw_projs.items()):
            safe_r = _require_safe_key(r, f"layers[{lk}].projections")
            safe_dk = _require_safe_key(dk, f"layers[{lk}].projections[{safe_r}]")
            projs[safe_r] = safe_dk
        return {"mode": "per_projection", "projections": projs}
    if mode == "per_expert":
        projs = {}
        for r, ps in sorted(raw_projs.items()):
            safe_r = _require_safe_key(r, f"layers[{lk}].projections")
            if isinstance(ps, str):
                safe_dk = _require_safe_key(ps, f"layers[{lk}].projections[{safe_r}]")
                if safe_dk not in valid_sources:
                    raise ValueError(f"layers[{lk}].projections[{safe_r}]: unknown source {safe_dk!r}")
                projs[safe_r] = safe_dk
            elif isinstance(ps, dict):
                projs[safe_r] = {
                    "expert_bpw_x2_b64": str(ps["expert_bpw_x2_b64"]),
                    "expert_codebook_id_b64": str(ps["expert_codebook_id_b64"]),
                }
            else:
                raise ValueError(f"layers[{lk}].projections[{safe_r}]: expected source key or per-expert spec")
        if set(projs.keys()) != set(raw_projs.keys()):
            raise ValueError(f"layers[{lk}]: projection role mismatch after sanitization")
        return {"mode": "per_expert", "num_experts": int(ls["num_experts"]), "projections": projs}
    raise ValueError(f"layers[{lk}]: unsupported layer mode {mode!r}")


def _sanitize_recipe_for_hf(
    recipe: dict[str, Any],
    *,
    base_manifest_sha: str | None = None,
    include_overlay_warnings: bool = True,
) -> dict[str, Any]:
    """Rebuild `recipe` strictly from the v1 publish schema allowlist so zero local paths or extra keys leak."""
    compat_fp = str(recipe["compat_fingerprint"])
    raw_bm = recipe.get("base_model")
    if is_valid_hf_repo_id(raw_bm) or (isinstance(raw_bm, str) and _SAFE_TOKEN_RX.fullmatch(raw_bm)):
        safe_bm = str(raw_bm)
    else:
        safe_bm = "local-redacted"

    raw_brev = recipe.get("base_revision")
    if is_pinned_commit_sha(raw_brev) or (isinstance(raw_brev, str) and _COMPAT_REV_RX.fullmatch(raw_brev)):
        safe_brev: str | None = str(raw_brev)
    else:
        safe_brev = None

    has_local = bool(recipe.get("provenance_only") is True)
    raw_sources = recipe.get("sources") or {}
    clean_sources: dict[str, dict[str, Any]] = {}
    for dk, d in sorted(raw_sources.items()):
        safe_dk = _require_safe_key(dk, "sources")
        if not isinstance(d, dict):
            raise ValueError(f"sources[{safe_dk}]: expected mapping")
        cd, is_loc = _sanitize_source_entry(safe_dk, d)
        has_local = has_local or is_loc
        clean_sources[safe_dk] = cd

    raw_layers = recipe.get("layers") or {}
    valid_dks = set(clean_sources.keys())
    clean_layers: dict[str, dict[str, Any]] = {}
    for lk, ls in sorted(raw_layers.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
        safe_lk = _require_safe_key(lk, "layers")
        if not isinstance(ls, dict):
            raise ValueError(f"layers[{safe_lk}]: expected mapping")
        clean_layers[safe_lk] = _sanitize_layer_entry(safe_lk, ls, valid_dks)

    if set(clean_sources.keys()) != set(raw_sources.keys()) or set(clean_layers.keys()) != set(raw_layers.keys()):
        raise ValueError("Recipe source/layer key set changed during publish sanitization")

    clean: dict[str, Any] = {
        "schema_version": UTQ_RECIPE_SCHEMA,
        "base_model": safe_bm,
        "compat_fingerprint": compat_fp,
        "sources": clean_sources,
        "layers": clean_layers,
    }
    if base_manifest_sha:
        clean["base_manifest_sha256"] = base_manifest_sha
    if isinstance(recipe.get("joint_plan"), dict):
        clean_jp, jp_local = _sanitize_joint_plan(recipe["joint_plan"])
        has_local = has_local or jp_local
        clean["joint_plan"] = clean_jp
    if safe_brev is not None:
        clean["base_revision"] = safe_brev
    eh_sha = recipe.get("expert_hashes_sha256")
    if isinstance(eh_sha, str) and _HEX64_RX.fullmatch(eh_sha):
        clean["expert_hashes_sha256"] = eh_sha
    for sk in ("granularity", "author", "metric_source"):
        sv = recipe.get(sk)
        if isinstance(sv, str) and _SAFE_TOKEN_RX.fullmatch(sv):
            clean[sk] = sv
    if recipe.get("budget_scope") in ("total_resident", "routed_shards_only"):
        clean["budget_scope"] = str(recipe["budget_scope"])
    for fk in (
        "avg_quant_bpw",
        "target_gib",
        "weights_budget_gib",
        "kv_reserve_gib",
        "fixed_overhead_gib",
        "estimated_moe_gib",
        "estimated_components_gib",
        "weights_gib",
        "estimated_resident_gib",
        "headroom_gib",
        "estimated_delta_kl",
        "estimated_h_err",
    ):
        fv = recipe.get(fk)
        if not isinstance(fv, bool) and isinstance(fv, (int, float)) and math.isfinite(float(fv)):
            clean[fk] = float(fv)
    if has_local:
        clean["provenance_only"] = True

    if isinstance(recipe.get("domain_blend"), dict):
        blend = {
            str(k): float(v)
            for k, v in sorted(recipe["domain_blend"].items())
            if isinstance(k, str)
            and _SAFE_TOKEN_RX.fullmatch(k)
            and not isinstance(v, bool)
            and isinstance(v, (int, float))
            and math.isfinite(float(v))
        }
        if blend:
            clean["domain_blend"] = blend

    if isinstance(recipe.get("selected_components"), dict):
        clean["selected_components"] = {
            str(cname): _sanitize_component_entry(cspec)
            for cname, cspec in sorted(recipe["selected_components"].items())
            if isinstance(cname, str) and _SAFE_TOKEN_RX.fullmatch(cname) and isinstance(cspec, dict)
        }

    comp_warnings = list(budget_component_warnings(clean)) if include_overlay_warnings else []
    if clean.get("budget_scope") == "routed_shards_only":
        comp_warnings.append(
            "Index declares no base_components and fixed_non_routed_bytes=0; "
            "budget caps layer shard bytes only (excludes lm_head, passthrough, vision, MTP, and PLE)."
        )
    if comp_warnings:
        clean["warnings"] = list(dict.fromkeys(comp_warnings))

    _assert_no_local_paths(clean)
    validate_recipe_doc(clean, allow_local=False, allow_redacted=has_local)
    validate_joint_plan_entry(clean.get("joint_plan"), allow_local=False)
    clean["recipe_sha256"] = canonical_json_sha256(clean)
    return clean
