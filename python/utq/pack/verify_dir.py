# SPDX-License-Identifier: Apache-2.0
"""Full-directory `utq.v1` checkpoint verifier (`verify_utq_dir`)."""
from __future__ import annotations

import json
import pathlib
from typing import Any

from .._core.compat import compute_dir_compat_fingerprint, is_valid_hex64
from .._core.paths import (
    assert_contained_file,
    read_safetensors_header,
    validate_safe_rel_path,
)
from .aux_quant import validate_aux_quant_invariants
from .constants import (
    UTQ_BIT_ORDER,
    UTQ_CROSS_SHARD_CORE_KEYS,
    UTQ_CROSS_SHARD_LAYER_KEYS,
    UTQ_FEATURE_PER_EXPERT,
    UTQ_FEATURE_RATE_HIGH,
    UTQ_MUL_CONST,
    UTQ_SCALE_FACTOR,
    check_cross_shard_metadata_consistency,
)
from .notices import _is_visual_tensor_name
from .ple_fp8 import (
    is_ple_ngram_tensor_key,
    validate_complete_ple_invariants,
    validate_verbatim_ple_shards_precheck,
)
from .verify_checks import (
    _parse_shard_meta_maps,
    _validate_index_and_disk_coverage,
    _validate_manifest_tensors,
    _validate_mode_and_provenance,
    _validate_passthrough_manifest,
)
from .verify_shard import (
    _parse_min_reader_version,
    _validate_required_features,
    verify_utq_safetensors,
)
from .writer import inspect_utq_safetensors


def _has_license_file(mdir: pathlib.Path) -> bool:
    for cand in mdir.iterdir():
        if not cand.is_file():
            continue
        u = cand.name.upper()
        if u.startswith("LICENSE") or u == "MODEL_LICENSE":
            v_errs: list[str] = []
            if validate_safe_rel_path(mdir, cand.name, "license", v_errs) is not None:
                return True
    return False


def _has_tokenizer_file(mdir: pathlib.Path) -> bool:
    for fname in ("tokenizer.json", "tokenizer_config.json"):
        v_errs: list[str] = []
        cand = validate_safe_rel_path(mdir, fname, "tokenizer", v_errs)
        if cand is not None and cand.is_file():
            return True
    return False


def _parse_layer_id_from_shard(path: pathlib.Path, meta: dict[str, Any]) -> int | None:
    if "layer_idx" in meta:
        try:
            return int(meta["layer_idx"])
        except (TypeError, ValueError):
            pass
    stem = path.stem
    if "-L" in stem:
        tail = stem.rsplit("-L", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return None


def _validate_complete_config_json(
    mdir: pathlib.Path,
    idx_data: dict[str, Any] | None,
    errors: list[str],
    warnings: list[str],
    *,
    has_any_per_expert: bool = False,
) -> list[str] | None:
    mcfg_p = validate_safe_rel_path(mdir, "config.json", "verify_utq_dir", errors)
    if mcfg_p is None:
        return None
    if not mcfg_p.is_file():
        errors.append("packaging_mode='complete' requires config.json in checkpoint directory")
        return None
    try:
        mcfg = json.loads(mcfg_p.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"config.json is not valid JSON: {exc}")
        return None
    if not isinstance(mcfg, dict):
        errors.append("config.json must decode to a JSON object")
        return None
    qcfg = mcfg.get("quantization_config")
    q_req_feats: list[str] | None = None
    if has_any_per_expert and (not isinstance(qcfg, dict) or qcfg.get("quant_method") != "utq"):
        errors.append(
            f"config.json: checkpoint with .trellis_flat shards requires quantization_config with "
            f"quant_method='utq' and {UTQ_FEATURE_PER_EXPERT!r} in required_features"
        )
    elif qcfg is not None:
        if not isinstance(qcfg, dict):
            errors.append("config.json: 'quantization_config' must be a JSON object")
        elif qcfg.get("quant_method") == "utq":
            if qcfg.get("format") not in (None, "utq.v1"):
                errors.append(
                    f"config.json: invalid quantization_config.format={qcfg.get('format')!r} (expected 'utq.v1')"
                )
            _parse_min_reader_version(
                qcfg.get("min_reader_version"),
                "config.json:quantization_config",
                errors,
                required=has_any_per_expert,
            )
            q_req_feats = _validate_required_features(
                qcfg.get("required_features"),
                "config.json:quantization_config",
                errors,
            )
            if has_any_per_expert and UTQ_FEATURE_PER_EXPERT not in q_req_feats:
                errors.append(
                    f"config.json: quantization_config for .trellis_flat checkpoint requires "
                    f"{UTQ_FEATURE_PER_EXPERT!r} in required_features"
                )
            if qcfg.get("packaging_mode") not in (None, "complete"):
                errors.append(
                    f"config.json: invalid quantization_config.packaging_mode={qcfg.get('packaging_mode')!r} "
                    "(expected 'complete')"
                )
    archs = mcfg.get("architectures")
    if (
        isinstance(archs, list)
        and any(isinstance(a, str) and a.endswith("ForConditionalGeneration") for a in archs)
        and isinstance(mcfg.get("text_config"), dict)
        and idx_data is not None
        and not any(_is_visual_tensor_name(k) for k in idx_data.get("weight_map", {}))
    ):
        warnings.append(
            "config.json declares ForConditionalGeneration but checkpoint contains no visual weights; "
            "re-run `utq finalize --base-dir <base_dir>` to stamp text-only ForCausalLM"
        )
    return q_req_feats


def verify_utq_dir(
    model_dir: str | pathlib.Path,
    strict_utq: bool = True,
    strict_align: bool = False,
    verify_hashes: bool = False,
    allow_empty_passthrough: bool = False,
) -> dict[str, Any]:
    """Perform full-directory validation of a `utq.v1` checkpoint directory.

    Validates:
      - `utq_config.json` schema (`schema_version`, `min_reader_version`, `packaging_mode`,
        `required_features`, frozen ABI constants, and overlay/complete provenance fields)
      - Safe relative shard paths (rejects `..`, absolute paths, and symlink escapes)
      - Presence, zero-gap framing, disjoint UTQ/passthrough roles, and tensor invariants of every shard
      - Bidirectional manifest-vs-shard agreement (`kind`, `bpw_x2`, `codebook_id`, `shape`, `orig_shape`, `signs_alias`)
      - Cross-shard metadata consistency
      - `model.safetensors.index.json` mode flags and exact bidirectional tensor/shard coverage
      - Complete-mode invariants (`config.json`, tokenizer, `LICENSE*`, non-empty passthrough shards/tensors)
      - Optional streaming SHA-256 verification against `shard_sha256` (`verify_hashes=True`)
    """
    mdir = pathlib.Path(model_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"UTQ model directory does not exist: {mdir}")

    cfg_path = assert_contained_file(mdir, "utq_config.json", "verify_utq_dir")
    if cfg_path is None:
        raise FileNotFoundError(f"Missing utq_config.json in {mdir}")

    errors: list[str] = []
    warnings: list[str] = []
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in {cfg_path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_path}: root must be a JSON object")

    sv = cfg.get("schema_version") or cfg.get("format")
    if sv != "utq.v1":
        errors.append(f"utq_config.json: unsupported schema_version={sv!r} (expected 'utq.v1')")
    if "format" in cfg and cfg["format"] != "utq.v1":
        errors.append(f"utq_config.json: unsupported format={cfg['format']!r} (expected 'utq.v1')")
    min_ver = _parse_min_reader_version(
        cfg.get("min_reader_version"), "utq_config.json", errors, required=True
    )
    cfg_req_features = _validate_required_features(cfg.get("required_features"), "utq_config.json", errors)

    mc_raw = cfg.get("mul_const")
    try:
        if mc_raw is None or int(str(mc_raw), 0) != UTQ_MUL_CONST:
            errors.append(f"utq_config.json: invalid mul_const={mc_raw!r} (expected 0x{UTQ_MUL_CONST:08X})")
    except ValueError:
        errors.append(f"utq_config.json: invalid mul_const={mc_raw!r}")
    if cfg.get("bit_order") != UTQ_BIT_ORDER:
        errors.append(f"utq_config.json: invalid bit_order={cfg.get('bit_order')!r} (expected {UTQ_BIT_ORDER!r})")
    if cfg.get("tile_shape") != "32x8":
        errors.append(f"utq_config.json: invalid or missing tile_shape={cfg.get('tile_shape')!r} (expected '32x8')")
    if isinstance(cfg.get("hadamard_block"), bool) or cfg.get("hadamard_block") != 128:
        errors.append(
            f"utq_config.json: invalid or missing hadamard_block={cfg.get('hadamard_block')!r} (expected 128)"
        )
    if cfg.get("rot_out") is not False:
        errors.append(f"utq_config.json: invalid or missing rot_out={cfg.get('rot_out')!r} (expected false)")
    if cfg.get("tail_bite") is not True:
        errors.append(f"utq_config.json: invalid or missing tail_bite={cfg.get('tail_bite')!r} (expected true)")
    if cfg.get("signs_dtype") != "packed_1bit_u32":
        errors.append(
            f"utq_config.json: invalid or missing signs_dtype={cfg.get('signs_dtype')!r} (expected 'packed_1bit_u32')"
        )
    if "scale_factor" in cfg:
        srf = cfg["scale_factor"]
        if isinstance(srf, bool) or not isinstance(srf, (int, float)) or float(srf) != UTQ_SCALE_FACTOR:
            errors.append(
                f"utq_config.json: invalid scale_factor={srf!r} (expected {UTQ_SCALE_FACTOR})"
            )

    pkg_mode = cfg.get("packaging_mode")

    tensors_cfg = cfg.get("tensors")
    if not isinstance(tensors_cfg, dict) or not tensors_cfg:
        errors.append("utq_config.json: missing or empty 'tensors' map")
        tensors_cfg = {}

    passthrough_shards_cfg = list(cfg.get("passthrough_shards") or [])
    passthrough_set = set(str(s) for s in passthrough_shards_cfg)

    referenced_utq_shards: set[str] = set()
    for tinfo in tensors_cfg.values():
        if isinstance(tinfo, dict) and tinfo.get("shard"):
            referenced_utq_shards.add(str(tinfo["shard"]))
    for linfo in (cfg.get("layers") or {}).values():
        if isinstance(linfo, dict) and linfo.get("shard"):
            referenced_utq_shards.add(str(linfo["shard"]))

    overlap_roles = sorted(referenced_utq_shards & passthrough_set)
    if overlap_roles:
        errors.append(f"utq_config.json: shard(s) listed as both UTQ and passthrough: {overlap_roles}")

    all_listed_shards: set[str] = set(referenced_utq_shards) | set(passthrough_set)
    shard_sha_map: dict[str, str] = {}
    if isinstance(cfg.get("shard_sha256"), dict):
        shard_sha_map = {str(k): str(v) for k, v in cfg["shard_sha256"].items()}
        all_listed_shards |= set(shard_sha_map.keys())

    idx_path = validate_safe_rel_path(mdir, "model.safetensors.index.json", "verify_utq_dir", errors)
    idx_data: dict[str, Any] | None = None
    idx_load_failed = False
    if idx_path is not None and idx_path.is_file():
        try:
            parsed_idx = json.loads(idx_path.read_text(encoding="utf-8"))
            if not isinstance(parsed_idx, dict) or not isinstance(parsed_idx.get("weight_map"), dict):
                errors.append("model.safetensors.index.json: missing valid 'weight_map'")
                idx_load_failed = True
            else:
                idx_data = parsed_idx
                for sname in idx_data["weight_map"].values():
                    if isinstance(sname, str) and sname:
                        all_listed_shards.add(sname)
        except Exception as exc:
            errors.append(f"model.safetensors.index.json: invalid JSON: {exc}")
            idx_load_failed = True

    _validate_mode_and_provenance(cfg, pkg_mode, all_listed_shards, shard_sha_map, errors)

    # Verify every referenced shard path is safe, exists, has disjoint role, and is structurally valid
    shard_headers: dict[str, dict[str, Any]] = {}
    shard_results: list[dict[str, Any]] = []
    flat_info_by_shard: dict[str, dict[str, dict[str, Any]]] = {}
    utq_shard_metas: list[tuple[str, dict[str, Any], int | None]] = []
    utq_shard_names: set[str] = set()

    verbatim_declared: set[str] = set()
    if pkg_mode == "complete" and isinstance(cfg.get("verbatim_passthrough_shards"), list):
        verbatim_declared = {str(s) for s in cfg["verbatim_passthrough_shards"] if isinstance(s, str) and s}

    for sname in sorted(all_listed_shards):
        sp = validate_safe_rel_path(mdir, sname, "utq_config.json", errors)
        if sp is None:
            continue
        if not sp.is_file():
            errors.append(f"missing referenced shard: {sname}")
            continue
        try:
            hdr, _, _ = read_safetensors_header(sp)
        except Exception as exc:
            errors.append(f"{sname}: unreadable safetensors header: {exc}")
            continue
        shard_headers[sname] = hdr
        raw_meta = hdr.get("__metadata__", {})
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        has_trellis = any(
            k != "__metadata__" and (k.endswith(".trellis") or k.endswith(".trellis_flat")) for k in hdr
        )
        meta_is_pt = str(meta.get("utq_role", "")).strip() == "passthrough"

        if sname in passthrough_set:
            if pkg_mode == "overlay":
                errors.append(f"{sname}: passthrough shard is not permitted in packaging_mode='overlay'")
            if has_trellis:
                errors.append(f"{sname}: passthrough shard must not contain .trellis tensors")
            is_passthrough = True
        elif sname in referenced_utq_shards:
            if meta_is_pt:
                errors.append(f"{sname}: UTQ shard must not be labeled utq_role='passthrough'")
            if not has_trellis:
                errors.append(f"{sname}: UTQ shard contains no .trellis tensors")
            is_passthrough = False
        else:
            if meta_is_pt and has_trellis:
                errors.append(f"{sname}: shard labeled utq_role='passthrough' must not contain .trellis tensors")
                is_passthrough = False
            elif has_trellis:
                is_passthrough = False
            else:
                if pkg_mode == "overlay":
                    errors.append(f"{sname}: passthrough shard is not permitted in packaging_mode='overlay'")
                elif "passthrough_shards" in cfg:
                    errors.append(f"{sname}: passthrough shard not listed in utq_config.json['passthrough_shards']")
                passthrough_set.add(sname)
                is_passthrough = True

        shard_keys = [k for k in hdr if k != "__metadata__"]
        is_verified_verbatim_ple = (
            is_passthrough
            and sname in verbatim_declared
            and bool(shard_keys)
            and all(is_ple_ngram_tensor_key(k) for k in shard_keys)
        )
        try:
            res = verify_utq_safetensors(
                sp,
                strict_utq=(strict_utq and not is_passthrough),
                strict_align=(strict_align and not is_verified_verbatim_ple),
            )
            shard_results.append(res)
            if res.get("flat_info"):
                flat_info_by_shard[sname] = dict(res["flat_info"])
            for w in res.get("warnings", []):
                if is_verified_verbatim_ple and "is not 16 KB aligned" in w:
                    continue
                warnings.append(f"{sname}: {w}")
            if not is_passthrough:
                utq_shard_names.add(sname)
                utq_shard_metas.append((sname, meta, _parse_layer_id_from_shard(sp, meta)))
        except ValueError as exc:
            errors.append(str(exc))
            continue

        if verify_hashes:
            if sname not in shard_sha_map:
                errors.append(f"{sname}: missing SHA-256 entry in utq_config.json['shard_sha256']")
            else:
                insp = inspect_utq_safetensors(sp, compute_sha256=True)
                if insp["sha256"] != shard_sha_map[sname]:
                    errors.append(
                        f"{sname}: SHA-256 mismatch (disk={insp['sha256']}, manifest={shard_sha_map[sname]})"
                    )

    has_rate_high = any(r["has_rate_high"] for r in shard_results)
    if has_rate_high != (UTQ_FEATURE_RATE_HIGH in cfg_req_features):
        errors.append("utq_config.json: rate_high must match use of bpw_x2 >= 13")
    has_any_per_expert = any(r.get("n_trellis_flat", 0) > 0 for r in shard_results)
    if has_any_per_expert and UTQ_FEATURE_PER_EXPERT not in cfg_req_features:
        errors.append(
            f"utq_config.json: checkpoint with .trellis_flat shards requires "
            f"{UTQ_FEATURE_PER_EXPERT!r} in required_features"
        )

    # Cross-shard metadata consistency check across UTQ shards
    all_utq_group = [(sn, m) for sn, m, _ in utq_shard_metas]
    errors.extend(check_cross_shard_metadata_consistency(all_utq_group, UTQ_CROSS_SHARD_CORE_KEYS))
    layer_group = [(sn, m) for sn, m, lid in utq_shard_metas if lid is not None]
    errors.extend(
        check_cross_shard_metadata_consistency(
            layer_group if layer_group else all_utq_group, UTQ_CROSS_SHARD_LAYER_KEYS
        )
    )

    utq_shard_headers = [(sn, shard_headers[sn]) for sn in sorted(utq_shard_names) if sn in shard_headers]
    canonical_fp: str | None = None
    if utq_shard_headers:
        try:
            canonical_fp = compute_dir_compat_fingerprint(utq_shard_headers, ctx=str(mdir))
        except ValueError as exc:
            errors.append(str(exc))
            canonical_fp = None
    if "compat_fingerprint" in cfg and cfg["compat_fingerprint"] is not None:
        decl_fp = cfg["compat_fingerprint"]
        if not (isinstance(decl_fp, str) and len(decl_fp) == 64 and is_valid_hex64(decl_fp)):
            errors.append(f"utq_config.json: invalid compat_fingerprint={decl_fp!r} (expected 64-char hex)")
        elif canonical_fp is None:
            errors.append(
                "utq_config.json: compat_fingerprint declared but no canonical shard-derived digest could be derived"
            )
        elif decl_fp.lower() != canonical_fp:
            errors.append(
                f"utq_config.json: compat_fingerprint={decl_fp.lower()!r} disagrees with "
                f"canonical shard digest {canonical_fp!r}"
            )

    shard_maps = _parse_shard_meta_maps(shard_headers)
    _validate_manifest_tensors(
        tensors_cfg=tensors_cfg,
        shard_headers=shard_headers,
        utq_shard_names=utq_shard_names,
        passthrough_set=passthrough_set,
        shard_maps=shard_maps,
        errors=errors,
        flat_info_by_shard=flat_info_by_shard,
    )
    _validate_index_and_disk_coverage(
        mdir=mdir,
        idx_data=idx_data,
        idx_load_failed=idx_load_failed,
        pkg_mode=pkg_mode,
        shard_headers=shard_headers,
        all_listed_shards=all_listed_shards,
        errors=errors,
    )

    passthrough_tensor_count = 0
    if pkg_mode == "complete":
        qcfg_req_feats = _validate_complete_config_json(
            mdir, idx_data, errors, warnings, has_any_per_expert=has_any_per_expert
        )
        if has_rate_high != (UTQ_FEATURE_RATE_HIGH in (qcfg_req_feats or [])):
            errors.append("config.json: rate_high must match use of bpw_x2 >= 13")
        if not _has_tokenizer_file(mdir):
            errors.append(
                "packaging_mode='complete' requires tokenizer.json or tokenizer_config.json in checkpoint directory"
            )
        if not _has_license_file(mdir):
            errors.append(
                "packaging_mode='complete' requires verbatim upstream LICENSE* or MODEL_LICENSE in checkpoint directory"
            )
        passthrough_tensor_count = _validate_passthrough_manifest(
            cfg=cfg,
            passthrough_set=passthrough_set,
            shard_headers=shard_headers,
            allow_empty_passthrough=allow_empty_passthrough,
            errors=errors,
        )
        validate_verbatim_ple_shards_precheck(cfg, passthrough_set, shard_headers, errors)
        validate_complete_ple_invariants(
            cfg=cfg,
            mdir=mdir,
            passthrough_set=passthrough_set,
            shard_headers=shard_headers,
            errors=errors,
        )
        validate_aux_quant_invariants(
            cfg=cfg,
            cfg_req_features=cfg_req_features,
            qcfg_req_features=qcfg_req_feats,
            passthrough_set=passthrough_set,
            shard_headers=shard_headers,
            errors=errors,
        )
    else:
        for ps in sorted(passthrough_set):
            if ps in shard_headers:
                passthrough_tensor_count += sum(1 for k in shard_headers[ps] if k != "__metadata__")
        aux_in_overlay = [
            f for f in cfg_req_features if f in ("int8_gs64", "int8_ple_gs64", "nf4_ple_gs64", "nf4_mtp_gs64")
        ]
        if aux_in_overlay:
            errors.append(
                f"packaging_mode={pkg_mode!r} cannot declare passthrough auxiliary features {aux_in_overlay}"
            )
        for ak in ("int8_gs64_tensors", "nf4_mtp_gs64_tensors"):
            if cfg.get(ak):
                errors.append(f"packaging_mode={pkg_mode!r} cannot declare {ak!r}")
        if (ple_dt := str(cfg.get("ple_embedding_dtype") or "").strip()) in ("nf4_gs64", "int8_gs64"):
            errors.append(f"packaging_mode={pkg_mode!r} cannot declare ple_embedding_dtype={ple_dt!r}")

    if errors:
        raise ValueError(f"UTQ directory verification failed for {mdir}:\n  - " + "\n  - ".join(errors))

    return {
        "ok": True,
        "dir": str(mdir),
        "packaging_mode": pkg_mode,
        "min_reader_version": min_ver,
        "n_shards": len(shard_results),
        "n_utq_shards": len(utq_shard_metas),
        "n_passthrough_shards": len(passthrough_set),
        "n_tensors": len(tensors_cfg),
        "n_passthrough_tensors": passthrough_tensor_count,
        "warnings": warnings,
        "shards": shard_results,
    }
