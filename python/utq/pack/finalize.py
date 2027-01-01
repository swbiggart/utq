# SPDX-License-Identifier: Apache-2.0
"""Checkpoint finalizer (`finalize_utq_dir`) assembling `utq_config.json`, index, and summary."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Callable

from .._core.compat import compute_dir_compat_fingerprint
from .._core.overlay import complete_base_manifest_sha256
from .._core.paths import (
    assert_contained_file,
    read_safetensors_header,
    write_json_atomic,
)
from .constants import (
    CB_SPECS, UTQ_BIT_ORDER, UTQ_FEATURE_INT8_GS64, UTQ_FEATURE_NF4_MTP_GS64,
    UTQ_PLE_FEATURES, UTQ_FEATURE_PER_EXPERT, UTQ_FEATURE_RATE_1P0, UTQ_FEATURE_RATE_HIGH,
    UTQ_FORMAT_VERSION, UTQ_MAX_PASSTHROUGH_SHARD_BYTES, UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST, UTQ_SCALE_FACTOR, infer_tensor_kind, valid_bpw_codebook,
)
from .verify_per_expert import build_v2_manifest_entry
from .finalize_checks import (
    _cleanup_stale_ple_artifacts, _enforce_shard_metadata_consistency,
    _infer_embedding_tied_weights, _is_valid_mix_finalize, _scan_existing_notices, _scan_finalize_shards,
    _valid_hex64, _validate_base_identity, _validate_completeness_and_plan,
)
from .lut import verify_lut_hashes
from .notices import (
    _copy_complete_metadata_files, _is_visual_tensor_name, _stamp_complete_config_json,
    _stream_passthrough_shards, bundle_upstream_notices,
)
from .ple_fp8 import (
    bundle_ple_donor_notices, extract_ple_embedding_dtype_from_config,
    is_ple_ngram_tensor_key, stage_ple_override_shards,
)
from .verify_dir import _has_tokenizer_file, _parse_layer_id_from_shard
from .verify_shard import verify_utq_safetensors
from .writer import inspect_utq_safetensors


def finalize_utq_dir(
    out_dir: str | pathlib.Path,
    model_dir: str | pathlib.Path | None = None,
    extra_config: dict[str, Any] | None = None,
    plan: dict[str, Any] | None = None,
    expected_layers: list[int] | None = None,
    layer_results_override: dict[int, dict[str, Any]] | None = None,
    elapsed_s: float | None = None,
    require_license: bool = False,
    allow_partial: bool = False,
    complete_from: str | pathlib.Path | None = None,
    base_revision: str | None = None,
    exclude_prefixes: list[str] | None = None,
    tied_weights: bool | None = None,
    allow_empty_passthrough: bool = False,
    max_passthrough_shard_bytes: int = UTQ_MAX_PASSTHROUGH_SHARD_BYTES,
    ple_dir: str | pathlib.Path | None = None,
    aux_transform_fn: Callable[..., Any] | None = None,
    aux_recorded_out: dict[str, list[str]] | None = None,
    aux_ple_stage_fn: Callable[..., dict[str, Any]] | None = None,
    expected_prefixes: dict[int, list[str]] | None = None,
) -> dict[str, Any]:
    """Build complete spec-§5 `utq_config.json`, `model.safetensors.index.json`, and `utq_quant_summary.json`.

    Scans all `model-utq-*.safetensors` shards on disk in `out_dir`, verifies every shard,
    enforces cross-shard provenance consistency and completeness against `expected_layers`/`plan`,
    optionally assembles a self-contained `"complete"` checkpoint from `complete_from` (with
    optional replacement PLE N-gram shards from `ple_dir`), and writes all manifests atomically —
    safe to run once after multi-process GPU sharding.
    """
    odir = pathlib.Path(out_dir)
    if not odir.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {odir}")
    if ple_dir is not None and complete_from is None:
        raise ValueError("--ple-dir requires --base-dir (packaging_mode='complete')")

    base_src_dir: pathlib.Path | None = (
        pathlib.Path(complete_from)
        if complete_from is not None
        else (pathlib.Path(model_dir) if model_dir is not None else None)
    )
    if complete_from is not None:
        if not pathlib.Path(complete_from).is_dir():
            raise FileNotFoundError(f"--base-dir base directory does not exist: {complete_from}")
        if pathlib.Path(complete_from).resolve() == odir.resolve():
            raise ValueError(
                "--base-dir and target directory must be distinct directories "
                "(source config.json is never modified in place)"
            )

    utq_shards, existing_passthrough_shards = _scan_finalize_shards(
        odir, keep_existing_passthrough=(complete_from is None)
    )

    lut_hashes = verify_lut_hashes()
    weight_map: dict[str, str] = {}
    shard_hashes: dict[str, str] = {}
    layer_manifest: dict[str, Any] = {}
    tensors_manifest: dict[str, Any] = {}
    summary_layers: dict[str, Any] = {}
    total_size = 0
    found_layer_ids: set[int] = set()
    utq_shard_records: list[tuple[str, dict[str, Any], int | None]] = []
    shard_tensor_keys: dict[str, tuple[str, ...]] = {}

    has_any_per_expert = False
    has_any_rate_1p0 = has_rate_high = False
    utq_shard_headers: list[tuple[str, dict[str, Any]]] = []
    for sp in utq_shards:
        ver_sp = verify_utq_safetensors(sp, strict_utq=True)
        has_rate_high |= ver_sp["has_rate_high"]
        flat_map = ver_sp.get("flat_info", {})
        if flat_map:
            has_any_per_expert = True
        insp = inspect_utq_safetensors(sp, compute_sha256=True)
        hdr, data_start, fsize = read_safetensors_header(sp)
        utq_shard_headers.append((sp.name, hdr))
        meta = insp["metadata"]
        shard_hashes[sp.name] = insp["sha256"]
        total_size += fsize

        cb_map: dict[str, int] = {}
        if "codebook_map_json" in meta:
            cb_map = {str(k): int(v) for k, v in json.loads(meta["codebook_map_json"]).items()}
        su_aliases: dict[str, str] = {}
        if "signs_alias_json" in meta:
            su_aliases = {str(k): str(v) for k, v in json.loads(meta["signs_alias_json"]).items()}
        orig_shapes: dict[str, list[int]] = {}
        if "orig_shapes_json" in meta:
            orig_shapes = {str(k): list(v) for k, v in json.loads(meta["orig_shapes_json"]).items()}
        kind_map: dict[str, str] = {}
        if "kind_map_json" in meta:
            kind_map = {str(k): str(v) for k, v in json.loads(meta["kind_map_json"]).items()}
        tied_map: dict[str, bool] = {}
        if "tied_weights_json" in meta:
            raw_tw = json.loads(meta["tied_weights_json"])
            if isinstance(raw_tw, dict):
                tied_map = {str(k): bool(v) for k, v in raw_tw.items()}

        shard_rates: set[int] = set()
        shard_cbs: set[int] = set()
        actual_proj_rates: dict[str, int] = {}
        actual_proj_cbs: dict[str, int] = {}
        for tname, tinfo in hdr.items():
            if tname == "__metadata__":
                continue
            if tname in weight_map and (base_src_dir or expected_prefixes or plan):
                raise ValueError(f"Duplicate emitted tensor {tname} in {sp.name} and {weight_map[tname]}")
            weight_map[tname] = sp.name
            if tname.endswith(".trellis"):
                pfx = tname.removesuffix(".trellis")
                sh = tinfo["shape"]
                rx2 = int(sh[-1]) // 4
                cid = cb_map[pfx] if pfx in cb_map else int(meta["codebook_id"])
                if not valid_bpw_codebook(rx2, cid):
                    raise ValueError(f"{sp.name}:{pfx}: invalid (bpw_x2={rx2}, codebook_id={cid})")
                if rx2 == 2:
                    has_any_rate_1p0 = True
                shard_rates.add(rx2)
                shard_cbs.add(cid)
                actual_proj_rates[pfx] = rx2
                actual_proj_cbs[pfx] = cid
                kind = infer_tensor_kind(pfx, sh, kind_map=kind_map)
                if len(sh) == 4:
                    padded_shape = [int(sh[0]), int(sh[1]) * 32, int(sh[2]) * 8]
                else:
                    padded_shape = [int(sh[0]) * 32, int(sh[1]) * 8]
                entry: dict[str, Any] = {
                    "kind": kind,
                    "shape": padded_shape,
                    "bpw_x2": rx2,
                    "codebook_id": cid,
                    "shard": sp.name,
                }
                if pfx in orig_shapes:
                    entry["orig_shape"] = orig_shapes[pfx]
                if pfx in su_aliases:
                    entry["signs_alias"] = su_aliases[pfx]
                if pfx in tied_map:
                    entry["tied_weights"] = tied_map[pfx]
                tensors_manifest[pfx] = entry
            elif tname.endswith(".trellis_flat"):
                pfx = tname.removesuffix(".trellis_flat")
                finfo = flat_map[pfx]
                if 2 in finfo["bpw_x2_set"]:
                    has_any_rate_1p0 = True
                shard_rates.update(finfo["bpw_x2_set"])
                shard_cbs.update(finfo["codebook_id_set"])
                tensors_manifest[pfx] = build_v2_manifest_entry(
                    pfx=pfx, shard_name=sp.name, finfo=finfo, orig_shapes=orig_shapes, su_aliases=su_aliases
                )

        lid = _parse_layer_id_from_shard(sp, meta)
        if lid is not None:
            found_layer_ids.add(lid)
        lkey = str(lid) if lid is not None else sp.stem
        is_mixed_layer = len(shard_rates) != 1 or len(shard_cbs) != 1 or bool(flat_map)
        lay_entry: dict[str, Any] = {
            "shard": sp.name,
            "mixed_projection_bpw": len(shard_rates) > 1 or bool(flat_map),
            "sha256": insp["sha256"],
            "file_bytes": fsize,
        }
        if not is_mixed_layer and shard_rates and shard_cbs:
            lay_entry["bpw_x2"] = next(iter(shard_rates))
            lay_entry["codebook_id"] = next(iter(shard_cbs))
        elif shard_rates or shard_cbs:
            lay_entry["bpw_x2_set"] = sorted(shard_rates)
            lay_entry["codebook_id_set"] = sorted(shard_cbs)
        if actual_proj_rates:
            lay_entry["projection_bpw_x2"] = actual_proj_rates
            lay_entry["projection_codebooks"] = actual_proj_cbs
        if "hessian_mode" in meta:
            lay_entry["hessian_mode"] = meta["hessian_mode"]
        layer_manifest[lkey] = lay_entry

        if layer_results_override and lid is not None and lid in layer_results_override:
            summary_layers[lkey] = layer_results_override[lid]
        else:
            rec: dict[str, Any] = {
                "shard": sp.name,
                "data_start": data_start,
                "file_bytes": fsize,
                "sha256": insp["sha256"],
            }
            if "bpw_x2" in lay_entry:
                rec["bpw_x2"] = lay_entry["bpw_x2"]
                rec["codebook_id"] = lay_entry["codebook_id"]
            elif "bpw_x2_set" in lay_entry:
                rec["bpw_x2_set"] = lay_entry["bpw_x2_set"]
                rec["codebook_id_set"] = lay_entry["codebook_id_set"]
            if "targets_json" in meta:
                try:
                    rec["targets"] = json.loads(meta["targets_json"])
                except Exception:
                    pass
            summary_layers[lkey] = rec

        utq_shard_records.append((sp.name, meta, lid))
        shard_tensor_keys[sp.name] = tuple(k for k in hdr if k != "__metadata__")

    is_mix = _is_valid_mix_finalize(odir, extra_config)
    inferred_meta = _enforce_shard_metadata_consistency(utq_shard_records, is_mix=is_mix)
    _validate_completeness_and_plan(
        odir=odir, base_src_dir=base_src_dir, plan=plan, expected_layers=expected_layers,
        allow_partial=allow_partial, found_layer_ids=found_layer_ids, inferred_meta=inferred_meta,
        layer_manifest=layer_manifest, expected_prefixes=expected_prefixes,
        emitted=tensors_manifest, mode=(extra_config or {}).get("mode"),
        shard_layers={name: lid for name, _, lid in utq_shard_records},
        is_mix=is_mix, shard_records=utq_shard_records,
    )

    # Validate base header identity AND recorded shard weight_content_fp BEFORE writing any notices/metadata.
    base_hdr_sha = _validate_base_identity(
        base_src_dir=base_src_dir,
        inferred_meta=inferred_meta,
        utq_shard_records=utq_shard_records,
        shard_tensor_keys_by_name=shard_tensor_keys,
    )

    copied_notices: list[str] = []
    if base_src_dir is not None:
        copied_notices = (
            bundle_upstream_notices(base_src_dir, odir)
            if (require_license or complete_from is not None)
            else _scan_existing_notices(odir)
        )
    else:
        copied_notices = _scan_existing_notices(odir)
        if require_license and not any(
            c.upper().startswith("LICENSE") or c.upper() == "MODEL_LICENSE" for c in copied_notices
        ):
            raise FileNotFoundError(
                f"Refusing to finalize {odir}: no upstream LICENSE file present "
                "(pass --base-dir <base_dir> or --allow-missing-license)"
            )

    existing_cfg: dict[str, Any] = {}
    existing_cfg_p = assert_contained_file(odir, "utq_config.json", "finalize_utq_dir")
    if existing_cfg_p is not None:
        try:
            parsed_ex = json.loads(existing_cfg_p.read_text(encoding="utf-8"))
            if isinstance(parsed_ex, dict):
                existing_cfg = parsed_ex
        except Exception:
            existing_cfg = {}

    base_sha: str | None = base_hdr_sha
    resolved_base_rev: str | None = base_revision or (f"sha256:{base_hdr_sha[:16]}" if base_hdr_sha else None)
    passthrough_shards: list[str] = []
    passthrough_tensors: list[str] = []
    copied_meta_files: list[str] = []
    preserved_extra: dict[str, Any] = {}
    ple_extra_cfg: dict[str, Any] = {}
    aux_recorded: dict[str, list[str]] = (
        aux_recorded_out if aux_recorded_out is not None else {"int8_gs64": [], "nf4_mtp_gs64": []}
    )
    stamp_ple_dtype: str | None = None
    packaging_mode = "overlay"

    if complete_from is not None:
        src_base = pathlib.Path(complete_from)
        packaging_mode = "complete"
        copied_meta_files = _copy_complete_metadata_files(src_base, odir)
        if not (odir / "config.json").is_file():
            raise FileNotFoundError(f"packaging_mode='complete' requires config.json in base checkpoint {src_base}")
        if not _has_tokenizer_file(odir):
            raise FileNotFoundError(
                f"packaging_mode='complete' requires tokenizer.json or tokenizer_config.json in {src_base}"
            )
        ple_res: dict[str, Any] | None = None
        if aux_ple_stage_fn is not None:
            ple_res = aux_ple_stage_fn(
                base_dir=src_base,
                src_dir=pathlib.Path(ple_dir) if ple_dir is not None else src_base,
                out_dir=odir,
                quantized_prefixes=set(tensors_manifest.keys()),
                max_shard_bytes=max_passthrough_shard_bytes,
            )
            if ple_dir is not None:
                copied_notices = sorted(set(copied_notices) | set(bundle_ple_donor_notices(pathlib.Path(ple_dir), odir, copied_notices)))
        elif ple_dir is not None:
            ple_res = stage_ple_override_shards(
                base_dir=src_base, ple_dir=pathlib.Path(ple_dir), out_dir=odir,
                quantized_prefixes=set(tensors_manifest.keys()), utq_shard_names={sp.name for sp in utq_shards},
                max_shard_bytes=max_passthrough_shard_bytes,
            )
            copied_notices = sorted(set(copied_notices) | set(bundle_ple_donor_notices(pathlib.Path(ple_dir), odir, copied_notices)))
        emitted_pt = _stream_passthrough_shards(
            src_base, odir, quantized_prefixes=set(tensors_manifest.keys()), exclude_prefixes=exclude_prefixes,
            base_manifest_sha=base_hdr_sha, max_shard_bytes=max_passthrough_shard_bytes,
            exclude_key_fn=is_ple_ngram_tensor_key if ple_res is not None else None,
            transform_fn=aux_transform_fn,
        )
        emitted_records: list[tuple[pathlib.Path, list[str], bool]] = [
            (pt_shard, pt_names, False) for pt_shard, pt_names in emitted_pt
        ]
        if ple_res is not None:
            emitted_records.extend(ple_res["emitted_records"])
            if ple_res.get("ple_source_manifest_sha256"):
                ple_extra_cfg["ple_source_manifest_sha256"] = ple_res["ple_source_manifest_sha256"]
            if ple_res.get("ple_embedding_dtype"):
                ple_extra_cfg["ple_embedding_dtype"] = ple_res["ple_embedding_dtype"]
            if ple_res.get("verbatim_passthrough_shards"):
                ple_extra_cfg["verbatim_passthrough_shards"] = ple_res["verbatim_passthrough_shards"]
        _cleanup_stale_ple_artifacts(
            odir,
            existing_cfg,
            keep_names={rec[0].name for rec in (ple_res["emitted_records"] if ple_res is not None else ())},
        )
        if not emitted_records:
            for old_sp in sorted(odir.glob("model-utq-passthrough*.safetensors")):
                old_sp.unlink(missing_ok=True)
            if not allow_empty_passthrough:
                raise ValueError(
                    f"packaging_mode='complete' from {src_base} produced an empty passthrough shard "
                    "(no unquantized tensors retained; pass --allow-empty-passthrough only for synthetic all-quantized models)"
                )
        if emitted_records:
            for pt_shard, pt_names, is_verbatim in emitted_records:
                verify_utq_safetensors(pt_shard, strict_utq=False, strict_align=not is_verbatim)
                pt_insp = inspect_utq_safetensors(pt_shard, compute_sha256=True)
                shard_hashes[pt_shard.name] = pt_insp["sha256"]
                total_size += pt_insp["file_bytes"]
                passthrough_shards.append(pt_shard.name)
                passthrough_tensors.extend(pt_names)
                for tn in pt_names:
                    weight_map[tn] = pt_shard.name
            passthrough_tensors.sort()
            base_sha = complete_base_manifest_sha256(
                base_hdr_sha or "", {s: shard_hashes[s] for s in passthrough_shards}
            )
        if (
            existing_cfg.get("packaging_mode") == "complete"
            and _valid_hex64(existing_cfg.get("base_manifest_sha256"))
            and existing_cfg.get("base_manifest_sha256") == base_sha
        ):
            if base_revision is None and isinstance(existing_cfg.get("base_revision"), str):
                ex_rev = existing_cfg["base_revision"].strip()
                if ex_rev:
                    resolved_base_rev = ex_rev
            for pk in ("source_model_id", "base_model"):
                if pk in existing_cfg and existing_cfg[pk]:
                    preserved_extra[pk] = existing_cfg[pk]
        stamp_ple_dtype = ple_res["ple_embedding_dtype"] if ple_res is not None else None
    elif existing_passthrough_shards and (odir / "config.json").is_file():
        packaging_mode = "complete"
        for pt_sp in existing_passthrough_shards:
            verify_utq_safetensors(pt_sp, strict_utq=False)
            pt_insp = inspect_utq_safetensors(pt_sp, compute_sha256=True)
            pt_hdr, _, _ = read_safetensors_header(pt_sp)
            shard_hashes[pt_sp.name] = pt_insp["sha256"]
            total_size += pt_insp["file_bytes"]
            passthrough_shards.append(pt_sp.name)
            for tn, tinfo in pt_hdr.items():
                if tn != "__metadata__":
                    weight_map[tn] = pt_sp.name
                    passthrough_tensors.append(tn)
                    dt_s = str(tinfo.get("dtype") or "") if isinstance(tinfo, dict) else ""
                    if dt_s == "I8" and not is_ple_ngram_tensor_key(tn):
                        aux_recorded["int8_gs64"].append(tn)
                    elif dt_s == "U8" and tn.startswith("mtp."):
                        aux_recorded["nf4_mtp_gs64"].append(tn)
        passthrough_tensors.sort()
        pt_sha_map = {s: shard_hashes[s] for s in passthrough_shards}

        ex_shas = existing_cfg.get("shard_sha256")
        ex_pt_list = existing_cfg.get("passthrough_shards")
        unchanged_existing_complete = (
            existing_cfg.get("packaging_mode") == "complete"
            and isinstance(ex_pt_list, list)
            and set(str(s) for s in ex_pt_list) == set(passthrough_shards)
            and isinstance(ex_shas, dict)
            and all(ex_shas.get(s) == d for s, d in pt_sha_map.items())
            and _valid_hex64(existing_cfg.get("base_manifest_sha256"))
        )
        if unchanged_existing_complete and base_hdr_sha is None:
            base_sha = str(existing_cfg["base_manifest_sha256"])
            if base_revision is None and isinstance(existing_cfg.get("base_revision"), str):
                ex_rev = existing_cfg["base_revision"].strip()
                if ex_rev:
                    resolved_base_rev = ex_rev
            if isinstance(existing_cfg.get("copied_metadata"), list):
                copied_meta_files = [str(x) for x in existing_cfg["copied_metadata"] if isinstance(x, str)]
            for pk in ("source_model_id", "base_model"):
                if pk in existing_cfg and existing_cfg[pk]:
                    preserved_extra[pk] = existing_cfg[pk]
        else:
            if base_hdr_sha is not None:
                hdr_digest = base_hdr_sha
            else:
                # SPEC §5.1 fallback: compute H_hdr over pre-stamp config.json bytes only.
                cfg_p = assert_contained_file(odir, "config.json", "finalize_utq_dir")
                cfg_bytes = cfg_p.read_bytes() if cfg_p is not None else b""
                hdr_digest = hashlib.sha256(b"config.json\x00" + cfg_bytes).hexdigest()
            base_sha = complete_base_manifest_sha256(hdr_digest, pt_sha_map)
            if unchanged_existing_complete and existing_cfg.get("base_manifest_sha256") == base_sha:
                if base_revision is None and isinstance(existing_cfg.get("base_revision"), str):
                    ex_rev = existing_cfg["base_revision"].strip()
                    if ex_rev:
                        resolved_base_rev = ex_rev
                for pk in ("source_model_id", "base_model"):
                    if pk in existing_cfg and existing_cfg[pk]:
                        preserved_extra[pk] = existing_cfg[pk]
        for pk in ("ple_source_manifest_sha256", "ple_embedding_dtype"):
            if existing_cfg.get(pk):
                ple_extra_cfg[pk] = existing_cfg[pk]
        ex_verb = existing_cfg.get("verbatim_passthrough_shards")
        if isinstance(ex_verb, list):
            kept_verb = [str(s) for s in ex_verb if str(s) in pt_sha_map]
            if kept_verb:
                ple_extra_cfg["verbatim_passthrough_shards"] = kept_verb
        if not resolved_base_rev:
            resolved_base_rev = f"sha256:{base_sha[:16]}"
        cfg_ex_obj = json.loads((odir / "config.json").read_text(encoding="utf-8"))
        stamp_ple_dtype = extract_ple_embedding_dtype_from_config(cfg_ex_obj)
    elif base_sha is None and _valid_hex64(existing_cfg.get("base_manifest_sha256")):
        base_sha = str(existing_cfg["base_manifest_sha256"])
        if base_revision is None and isinstance(existing_cfg.get("base_revision"), str):
            ex_rev = existing_cfg["base_revision"].strip()
            if ex_rev:
                resolved_base_rev = ex_rev

    out_min_reader_ver = UTQ_MIN_READER_VERSION
    cfg_extra_feats: list[str] = []
    if has_any_per_expert:
        cfg_extra_feats.append(UTQ_FEATURE_PER_EXPERT)
    if has_any_rate_1p0:
        cfg_extra_feats.append(UTQ_FEATURE_RATE_1P0)
    if has_rate_high:
        cfg_extra_feats.append(UTQ_FEATURE_RATE_HIGH)
    if aux_recorded["int8_gs64"]:
        cfg_extra_feats.append(UTQ_FEATURE_INT8_GS64)
    if stamp_ple_dtype in UTQ_PLE_FEATURES:
        cfg_extra_feats.append(UTQ_PLE_FEATURES[stamp_ple_dtype])
    if aux_recorded["nf4_mtp_gs64"]:
        cfg_extra_feats.append(UTQ_FEATURE_NF4_MTP_GS64)
    if packaging_mode == "complete":
        has_visual = any(_is_visual_tensor_name(k) for k in weight_map) or any(
            _is_visual_tensor_name(k) for k in tensors_manifest
        )
        _stamp_complete_config_json(
            odir / "config.json",
            has_visual_weights=has_visual,
            ple_embedding_dtype=stamp_ple_dtype,
            min_reader_version=out_min_reader_ver,
            required_features=cfg_extra_feats or None,
        )

    _infer_embedding_tied_weights(
        odir=odir,
        base_src_dir=base_src_dir,
        packaging_mode=packaging_mode,
        tied_weights=tied_weights,
        tensors_manifest=tensors_manifest,
        weight_map=weight_map,
    )

    req_features: list[str] = ["lsb_ring", "packed_1bit_u32_signs"]
    if any(e["kind"] == "embedding" for e in tensors_manifest.values()):
        req_features.append("embedding")
    if any(e.get("tied_weights") is True for e in tensors_manifest.values()):
        req_features.append("tied_weights")
    for feat in cfg_extra_feats:
        if feat not in req_features:
            req_features.append(feat)

    def _lkey_sort(k: str) -> tuple[int, str]:
        return (0, f"{int(k):06d}") if k.isdigit() else (1, k)

    layer_manifest = {k: layer_manifest[k] for k in sorted(layer_manifest, key=_lkey_sort)}
    summary_layers = {k: summary_layers[k] for k in sorted(summary_layers, key=_lkey_sort)}

    write_json_atomic(
        odir / "model.safetensors.index.json",
        {
            "metadata": {
                "total_size": total_size,
                "packaging_mode": packaging_mode,
                "utq_quantized_shards_only": packaging_mode != "complete",
            },
            "weight_map": weight_map,
        },
    )

    utq_cfg: dict[str, Any] = {
        "schema_version": "utq.v1", "min_reader_version": out_min_reader_ver,
        "packaging_mode": packaging_mode, "required_features": req_features,
        "format": "utq.v1", "format_version": UTQ_FORMAT_VERSION,
        "bit_order": UTQ_BIT_ORDER, "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "tile_shape": "32x8", "tail_bite": True, "hadamard_block": 128, "rot_out": False,
        "signs_dtype": "packed_1bit_u32", "scale_factor": UTQ_SCALE_FACTOR,
        "codebooks": {str(cid): CB_SPECS[cid][0] for cid in sorted(CB_SPECS)},
        "codebook_lut_sha256": {str(cid): lut_hashes[cid] for cid in sorted(lut_hashes)},
    }
    if resolved_base_rev:
        utq_cfg["base_revision"] = resolved_base_rev
    if base_sha:
        utq_cfg["base_manifest_sha256"] = base_sha
    if packaging_mode == "complete":
        utq_cfg["passthrough_shards"] = passthrough_shards
        utq_cfg["passthrough_tensors"] = passthrough_tensors
        if aux_recorded["int8_gs64"]:
            utq_cfg["int8_gs64_tensors"] = sorted(aux_recorded["int8_gs64"])
        if aux_recorded["nf4_mtp_gs64"]:
            utq_cfg["nf4_mtp_gs64_tensors"] = sorted(aux_recorded["nf4_mtp_gs64"])
        if copied_meta_files:
            utq_cfg["copied_metadata"] = copied_meta_files
        utq_cfg.update(ple_extra_cfg)
    else:
        utq_cfg["non_quantized_tensors_note"] = (
            "packaging_mode='overlay': model.safetensors.index.json indexes UTQ-quantized shards only; "
            "unquantized tensors are loaded from the pinned base checkpoint."
        )
    canonical_compat_fp = compute_dir_compat_fingerprint(utq_shard_headers, ctx=str(odir))
    if extra_config and "compat_fingerprint" in extra_config and extra_config["compat_fingerprint"] is not None:
        supplied_cfp = str(extra_config["compat_fingerprint"]).strip().lower()
        if not _valid_hex64(supplied_cfp) or (canonical_compat_fp is not None and supplied_cfp != canonical_compat_fp):
            raise ValueError(
                f"extra_config compat_fingerprint={supplied_cfp!r} disagrees with canonical shard digest "
                f"{canonical_compat_fp!r}"
            )
    if canonical_compat_fp is not None:
        utq_cfg["compat_fingerprint"] = canonical_compat_fp
    if inferred_meta:
        utq_cfg["encoder_metadata"] = inferred_meta
    if preserved_extra:
        utq_cfg.update(preserved_extra)
    if extra_config:
        utq_cfg.update(extra_config)
    if canonical_compat_fp is not None:
        utq_cfg["compat_fingerprint"] = canonical_compat_fp
    if plan is not None:
        utq_cfg["plan"] = plan
    utq_cfg["tensors"] = tensors_manifest
    utq_cfg["layers"] = layer_manifest
    utq_cfg["shard_sha256"] = shard_hashes
    utq_cfg["copied_notices"] = copied_notices
    write_json_atomic(odir / "utq_config.json", utq_cfg)

    summary: dict[str, Any] = {
        "format": "utq.v1", "min_reader_version": out_min_reader_ver, "packaging_mode": packaging_mode,
        "model_dir": base_src_dir.name if base_src_dir is not None else inferred_meta.get("model_dir_name", ""),
        "out_dir": odir.name, "n_shards": len(utq_shards) + len(passthrough_shards),
        "n_utq_shards": len(utq_shards), "n_passthrough_shards": len(passthrough_shards),
        "n_tensors": len(tensors_manifest), "n_passthrough_tensors": len(passthrough_tensors),
        "total_bytes": total_size, "copied_notices": copied_notices, "layers": summary_layers,
    }
    if elapsed_s is not None:
        summary["total_elapsed_s"] = round(float(elapsed_s), 2)
    if extra_config:
        for k in ("gpus", "block_ldl", "rate_spec", "skipped_resumed_layers", "encoded_layers", "reused_pool_layers"):
            if k in extra_config:
                summary[k] = extra_config[k]
    write_json_atomic(odir / "utq_quant_summary.json", summary)
    return summary
