# SPDX-License-Identifier: Apache-2.0
"""Structural provenance, index, and manifest-vs-shard checks for `verify_utq_dir`."""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from .._core.paths import parse_strict_int
from .constants import UTQ_VALID_KINDS, infer_tensor_kind, valid_bpw_codebook
from .verify_shard import _validate_orig_shape
from .verify_per_expert import validate_manifest_v2_tensor

_HEX64_RE = re.compile(r"[0-9a-f]{64}")


def _validate_mode_and_provenance(
    cfg: dict[str, Any],
    pkg_mode: Any,
    all_listed_shards: set[str],
    shard_sha_map: dict[str, str],
    errors: list[str],
) -> None:
    """Validate `packaging_mode`, `is_complete`, `base_revision`, `base_manifest_sha256`, and `shard_sha256`."""
    if pkg_mode not in ("complete", "overlay"):
        errors.append(
            f"utq_config.json: missing or invalid packaging_mode={pkg_mode!r} (expected 'complete' or 'overlay')"
        )
        return

    if "is_complete" in cfg:
        ic = cfg["is_complete"]
        expected_ic = pkg_mode == "complete"
        if not isinstance(ic, bool) or ic != expected_ic:
            errors.append(
                f"utq_config.json: is_complete={ic!r} disagrees with packaging_mode={pkg_mode!r}"
            )

    brev = cfg.get("base_revision")
    bsha = cfg.get("base_manifest_sha256")
    if not isinstance(brev, str) or not brev.strip():
        errors.append(f"utq_config.json: packaging_mode={pkg_mode!r} requires non-empty 'base_revision'")
    if not isinstance(bsha, str) or not _HEX64_RE.fullmatch(bsha):
        errors.append(
            f"utq_config.json: packaging_mode={pkg_mode!r} requires 64-hex 'base_manifest_sha256', got {bsha!r}"
        )

    raw_shas = cfg.get("shard_sha256")
    if pkg_mode == "complete":
        if not isinstance(raw_shas, dict) or not raw_shas:
            errors.append("utq_config.json: packaging_mode='complete' requires non-empty 'shard_sha256'")
        else:
            for sname in sorted(all_listed_shards):
                dig = shard_sha_map.get(sname)
                if not isinstance(dig, str) or not _HEX64_RE.fullmatch(dig):
                    errors.append(
                        f"utq_config.json: shard_sha256 missing or invalid 64-hex digest for {sname!r}"
                    )
    elif raw_shas is not None:
        if not isinstance(raw_shas, dict):
            errors.append("utq_config.json: 'shard_sha256' must be a JSON object")
        else:
            for sname, dig in sorted(raw_shas.items()):
                if not isinstance(dig, str) or not _HEX64_RE.fullmatch(dig):
                    errors.append(f"utq_config.json: invalid 64-hex shard_sha256 for {sname!r}: {dig!r}")


def _validate_index_and_disk_coverage(
    *,
    mdir: pathlib.Path,
    idx_data: dict[str, Any] | None,
    idx_load_failed: bool,
    pkg_mode: Any,
    shard_headers: dict[str, dict[str, Any]],
    all_listed_shards: set[str],
    errors: list[str],
) -> None:
    """Enforce index presence, mode flags, bidirectional weight_map coverage, and no orphan shards."""
    if pkg_mode in ("complete", "overlay") and idx_data is None and not idx_load_failed:
        errors.append(f"packaging_mode={pkg_mode!r} requires model.safetensors.index.json")

    for sp in sorted(mdir.glob("*.safetensors")):
        if sp.name not in all_listed_shards:
            errors.append(f"unindexed shard present on disk: {sp.name}")

    if idx_data is None:
        return

    wmap = idx_data["weight_map"]
    if not wmap:
        errors.append("model.safetensors.index.json: 'weight_map' must not be empty")

    idx_meta = idx_data.get("metadata")
    if not isinstance(idx_meta, dict):
        errors.append("model.safetensors.index.json: missing or invalid 'metadata' object")
        idx_meta = {}
    else:
        idx_mode = idx_meta.get("packaging_mode")
        if idx_mode is not None and pkg_mode in ("complete", "overlay") and idx_mode != pkg_mode:
            errors.append(
                f"model.safetensors.index.json: metadata.packaging_mode={idx_mode!r} "
                f"conflicts with utq_config.json packaging_mode={pkg_mode!r}"
            )
        q_only = idx_meta.get("utq_quantized_shards_only")
        if pkg_mode == "complete" and q_only is not False:
            errors.append(
                f"packaging_mode='complete' requires index metadata utq_quantized_shards_only=false, got {q_only!r}"
            )
        elif pkg_mode == "overlay" and q_only is not True:
            errors.append(
                f"packaging_mode='overlay' requires index metadata utq_quantized_shards_only=true, got {q_only!r}"
            )

    for tname, sname in wmap.items():
        if not isinstance(tname, str) or not tname or not isinstance(sname, str) or not sname:
            errors.append(f"index weight_map contains invalid entry ({tname!r}: {sname!r})")
            continue
        if sname not in shard_headers:
            errors.append(f"index weight_map[{tname!r}]: missing shard {sname!r}")
        elif tname not in shard_headers[sname]:
            errors.append(f"index weight_map[{tname!r}]: tensor absent from {sname!r}")

    seen_owner: dict[str, str] = {}
    for sname in sorted(shard_headers):
        for tname in shard_headers[sname]:
            if tname == "__metadata__":
                continue
            if tname in seen_owner:
                errors.append(
                    f"duplicate tensor {tname!r} present in both {seen_owner[tname]!r} and {sname!r}"
                )
            else:
                seen_owner[tname] = sname
            mapped = wmap.get(tname)
            if mapped != sname:
                errors.append(
                    f"index weight_map missing or mismatched entry for tensor {tname!r} "
                    f"in {sname!r} (index has {mapped!r})"
                )


def _parse_shard_meta_maps(shard_headers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pre-parse per-shard metadata JSON maps for manifest-vs-shard consistency checks."""
    cb_maps: dict[str, dict[str, int]] = {}
    meta_cbs: dict[str, int | None] = {}
    su_aliases: dict[str, dict[str, str]] = {}
    kind_maps: dict[str, dict[str, str]] = {}
    orig_shapes: dict[str, dict[str, list[int]]] = {}

    for sname, hdr in shard_headers.items():
        meta = hdr.get("__metadata__", {})
        if not isinstance(meta, dict):
            meta = {}
        if "codebook_map_json" in meta:
            try:
                parsed = json.loads(meta["codebook_map_json"])
                if isinstance(parsed, dict):
                    cb_maps[sname] = {
                        str(k): int(v) for k, v in parsed.items() if isinstance(v, int) and not isinstance(v, bool)
                    }
            except Exception:
                pass
        if "codebook_id" in meta:
            try:
                meta_cbs[sname] = parse_strict_int(meta["codebook_id"])
            except Exception:
                meta_cbs[sname] = None
        else:
            meta_cbs[sname] = None
        if "signs_alias_json" in meta:
            try:
                parsed_al = json.loads(meta["signs_alias_json"])
                if isinstance(parsed_al, dict):
                    su_aliases[sname] = {str(k): str(v) for k, v in parsed_al.items()}
            except Exception:
                pass
        if "kind_map_json" in meta:
            try:
                parsed_km = json.loads(meta["kind_map_json"])
                if isinstance(parsed_km, dict):
                    kind_maps[sname] = {str(k): str(v) for k, v in parsed_km.items()}
            except Exception:
                pass
        if "orig_shapes_json" in meta:
            try:
                parsed_os = json.loads(meta["orig_shapes_json"])
                if isinstance(parsed_os, dict):
                    orig_shapes[sname] = {
                        str(k): list(v) for k, v in parsed_os.items() if isinstance(v, list)
                    }
            except Exception:
                pass

    return {
        "cb_maps": cb_maps,
        "meta_cbs": meta_cbs,
        "su_aliases": su_aliases,
        "kind_maps": kind_maps,
        "orig_shapes": orig_shapes,
    }


def _validate_manifest_tensors(
    *,
    tensors_cfg: dict[str, Any],
    shard_headers: dict[str, dict[str, Any]],
    utq_shard_names: set[str],
    passthrough_set: set[str],
    shard_maps: dict[str, dict[str, Any]],
    errors: list[str],
    flat_info_by_shard: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    """Verify every manifest tensor against its shard header and ensure no `.trellis` tensor is omitted."""
    cb_maps: dict[str, dict[str, int]] = shard_maps["cb_maps"]
    meta_cbs: dict[str, int | None] = shard_maps["meta_cbs"]
    su_aliases: dict[str, dict[str, str]] = shard_maps["su_aliases"]
    kind_maps: dict[str, dict[str, str]] = shard_maps["kind_maps"]
    orig_shapes: dict[str, dict[str, list[int]]] = shard_maps["orig_shapes"]

    covered_trellis: set[tuple[str, str]] = set()
    for pfx, tinfo in tensors_cfg.items():
        if not isinstance(tinfo, dict):
            errors.append(f"tensors[{pfx!r}]: entry must be a JSON object")
            continue
        kind = tinfo.get("kind")
        if kind not in UTQ_VALID_KINDS:
            errors.append(f"tensors[{pfx!r}]: invalid kind={kind!r} (expected one of {sorted(UTQ_VALID_KINDS)})")
        sname = tinfo.get("shard")
        if not isinstance(sname, str) or not sname or sname not in shard_headers:
            errors.append(f"tensors[{pfx!r}]: shard {sname!r} not loaded")
            continue
        if sname in passthrough_set:
            errors.append(f"tensors[{pfx!r}]: UTQ tensor references passthrough shard {sname!r}")
            continue
        hdr = shard_headers[sname]
        if tinfo.get("per_expert") is True or f"{pfx}.trellis_flat" in hdr:
            covered_trellis.add((sname, pfx))
            disk_fi = (flat_info_by_shard or {}).get(sname, {}).get(pfx)
            validate_manifest_v2_tensor(
                pfx=pfx,
                tinfo=tinfo,
                sname=sname,
                hdr=hdr,
                su_aliases=su_aliases,
                orig_shapes=orig_shapes,
                validate_orig_shape_fn=_validate_orig_shape,
                errors=errors,
                disk_flat_info=disk_fi,
            )
            continue
        tw_key = f"{pfx}.trellis"
        sr_key = f"{pfx}.scales"
        if tw_key not in hdr:
            errors.append(f"tensors[{pfx!r}]: missing {tw_key} in {sname}")
            continue
        covered_trellis.add((sname, pfx))
        tshape = hdr[tw_key]["shape"]
        if kind == "moe" and len(tshape) != 4:
            errors.append(f"tensors[{pfx!r}]: kind='moe' requires 4D trellis, got {tshape}")
            continue
        if kind in ("dense", "embedding") and len(tshape) != 3:
            errors.append(f"tensors[{pfx!r}]: kind={kind!r} requires 3D trellis, got {tshape}")
            continue

        shard_km = kind_maps.get(sname)
        expected_kind = infer_tensor_kind(pfx, tshape, kind_map=shard_km)
        if kind in UTQ_VALID_KINDS and kind != expected_kind:
            errors.append(
                f"tensors[{pfx!r}]: manifest kind={kind!r} disagrees with shard kind={expected_kind!r} in {sname}"
            )

        disk_rx2 = int(tshape[-1]) // 4
        cfg_rx2 = tinfo.get("bpw_x2")
        cfg_cb = tinfo.get("codebook_id")
        if isinstance(cfg_rx2, bool) or cfg_rx2 != disk_rx2:
            errors.append(f"tensors[{pfx!r}]: manifest bpw_x2={cfg_rx2} != shard trellis bpw_x2={disk_rx2}")
        if isinstance(cfg_cb, bool) or not isinstance(cfg_cb, int) or not valid_bpw_codebook(disk_rx2, cfg_cb):
            errors.append(f"tensors[{pfx!r}]: invalid (bpw_x2={disk_rx2}, codebook_id={cfg_cb})")
        else:
            shard_cb = cb_maps[sname].get(pfx) if sname in cb_maps else meta_cbs.get(sname)
            if shard_cb is not None and shard_cb != cfg_cb:
                errors.append(
                    f"tensors[{pfx!r}]: manifest codebook_id={cfg_cb} != shard codebook_id={shard_cb} in {sname}"
                )

        if len(tshape) == 4:
            padded_shape = [int(tshape[0]), int(tshape[1]) * 32, int(tshape[2]) * 8]
            valid_su_shapes = ([int(tshape[2]) * 8 // 32], [int(tshape[0]), int(tshape[2]) * 8 // 32])
        else:
            padded_shape = [int(tshape[0]) * 32, int(tshape[1]) * 8]
            valid_su_shapes = ([int(tshape[1]) * 8 // 32],)
        if tinfo.get("shape") is not None and list(tinfo["shape"]) != padded_shape:
            errors.append(f"tensors[{pfx!r}]: manifest shape {tinfo['shape']} != disk padded {padded_shape}")

        shard_orig = orig_shapes.get(sname, {}).get(pfx)
        if "orig_shape" in tinfo:
            _validate_orig_shape(pfx, tinfo["orig_shape"], padded_shape, errors)
            if shard_orig is not None:
                if tinfo["orig_shape"] != shard_orig:
                    errors.append(
                        f"tensors[{pfx!r}]: manifest orig_shape={tinfo['orig_shape']!r} != "
                        f"shard orig_shapes_json={shard_orig!r} in {sname}"
                    )
            elif isinstance(tinfo["orig_shape"], list) and list(tinfo["orig_shape"]) != padded_shape:
                errors.append(
                    f"tensors[{pfx!r}]: manifest orig_shape={tinfo['orig_shape']!r} trims padded "
                    f"shape {padded_shape} without matching shard orig_shapes_json in {sname}"
                )
        elif shard_orig is not None:
            errors.append(
                f"tensors[{pfx!r}]: shard {sname} records orig_shape={shard_orig!r} "
                "but manifest omits 'orig_shape'"
            )

        if sr_key not in hdr:
            errors.append(f"tensors[{pfx!r}]: missing {sr_key} in {sname}")

        su_alias = tinfo.get("signs_alias")
        shard_alias = su_aliases.get(sname, {}).get(pfx)
        if su_alias is not None:
            if not isinstance(su_alias, str) or not su_alias:
                errors.append(f"tensors[{pfx!r}]: invalid signs_alias={su_alias!r}")
                continue
            if shard_alias != su_alias:
                errors.append(
                    f"tensors[{pfx!r}]: manifest signs_alias={su_alias!r} disagrees with "
                    f"shard signs_alias_json={shard_alias!r} in {sname}"
                )
            su_target = su_alias
        else:
            if f"{pfx}.signs" not in hdr and shard_alias is not None:
                errors.append(
                    f"tensors[{pfx!r}]: shard {sname} uses signs_alias={shard_alias!r} but manifest omits 'signs_alias'"
                )
            su_target = f"{pfx}.signs"

        su_info = hdr.get(su_target)
        if su_info is None:
            errors.append(
                f"tensors[{pfx!r}]: same-shard signs target {su_target!r} does not exist in {sname}"
            )
        elif su_info.get("dtype") != "U32" or su_info.get("shape") not in valid_su_shapes:
            errors.append(
                f"tensors[{pfx!r}]: signs target {su_target!r} has invalid dtype/shape "
                f"({su_info.get('dtype')}, {su_info.get('shape')})"
            )

    for sname in sorted(utq_shard_names):
        hdr = shard_headers.get(sname, {})
        allowed_keys: set[str] = set()
        for pfx, tinfo in tensors_cfg.items():
            if not isinstance(tinfo, dict) or str(tinfo.get("shard") or "") != sname:
                continue
            allowed_keys.update(
                (
                    f"{pfx}.trellis",
                    f"{pfx}.trellis_flat",
                    f"{pfx}.scales",
                    f"{pfx}.signs",
                    f"{pfx}.expert_bpw_x2",
                    f"{pfx}.expert_codebook_id",
                )
            )
            su_al = tinfo.get("signs_alias")
            if isinstance(su_al, str) and su_al:
                allowed_keys.add(su_al)
        for k in sorted(hdr):
            if k == "__metadata__":
                continue
            if k.endswith(".trellis"):
                pfx = k.removesuffix(".trellis")
                if (sname, pfx) not in covered_trellis:
                    errors.append(f"{sname}: quantized tensor {pfx!r} missing from utq_config.json['tensors']")
            elif k.endswith(".trellis_flat"):
                pfx = k.removesuffix(".trellis_flat")
                if (sname, pfx) not in covered_trellis:
                    errors.append(f"{sname}: quantized tensor {pfx!r} missing from utq_config.json['tensors']")
            elif k not in allowed_keys:
                errors.append(f"{sname}: unexpected non-UTQ tensor {k!r} in UTQ shard")


def _validate_passthrough_manifest(
    *,
    cfg: dict[str, Any],
    passthrough_set: set[str],
    shard_headers: dict[str, dict[str, Any]],
    allow_empty_passthrough: bool,
    errors: list[str],
) -> int:
    """Validate complete-mode passthrough shard/tensor counts and exact `passthrough_tensors` agreement."""
    actual_pt_tensors: set[str] = set()
    for ps in sorted(passthrough_set):
        if ps in shard_headers:
            for k in shard_headers[ps]:
                if k != "__metadata__":
                    actual_pt_tensors.add(k)

    if not allow_empty_passthrough and (not passthrough_set or not actual_pt_tensors):
        errors.append(
            "packaging_mode='complete' requires non-empty passthrough shard(s) "
            "(pass --allow-empty-passthrough only for synthetic all-quantized models)"
        )

    if "passthrough_tensors" in cfg:
        raw_pts = cfg["passthrough_tensors"]
        if not isinstance(raw_pts, list) or not all(isinstance(pt, str) and pt for pt in raw_pts):
            errors.append("packaging_mode='complete': 'passthrough_tensors' must be a list of non-empty strings")
        else:
            if len(raw_pts) != len(set(raw_pts)):
                errors.append("packaging_mode='complete': 'passthrough_tensors' contains duplicate entries")
            cfg_pt_set = set(raw_pts)
            missing_pt = sorted(cfg_pt_set - actual_pt_tensors)
            extra_pt = sorted(actual_pt_tensors - cfg_pt_set)
            for pt in missing_pt:
                errors.append(f"packaging_mode='complete': missing passthrough tensor {pt!r}")
            for pt in extra_pt:
                errors.append(
                    f"packaging_mode='complete': passthrough shard tensor {pt!r} omitted from 'passthrough_tensors'"
                )
    return len(actual_pt_tensors)
