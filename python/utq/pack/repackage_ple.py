# SPDX-License-Identifier: Apache-2.0
"""Fast hardlink-based PLE shard repackaging (`BF16, FP8, NF4, INT8`) for verified complete `utq.v1` checkpoints."""
from __future__ import annotations

import hashlib
import importlib
import json
import pathlib
import shutil
from collections.abc import Callable
from typing import Any

from .._core.overlay import complete_base_manifest_sha256
from .._core.paths import (
    assert_contained_file,
    assert_safe_output_dir,
    copy_file_contained_atomic,
    read_safetensors_header,
    require_safe_rel_path,
    same_dir_path,
    write_json_atomic,
)
from .._core.shard_prov import link_or_copy_atomic
from .constants import UTQ_MAX_PASSTHROUGH_SHARD_BYTES, UTQ_PLE_FEATURES
from .ple_fp8 import (
    bundle_ple_donor_notices,
    extract_ple_embedding_dtype_from_config,
    is_ple_ngram_tensor_key,
    stage_ple_override_shards,
    stamp_ple_embedding_dtype_in_config,
)
from .verify_dir import verify_utq_dir
from .verify_shard import verify_utq_safetensors
from .writer import inspect_utq_safetensors

_REWRITTEN_META_JSONS: frozenset[str] = frozenset({
    "config.json", "model.safetensors.index.json", "utq_config.json", "utq_manifest.json",
})


def _assert_disjoint_dirs(src: pathlib.Path, dst: pathlib.Path) -> None:
    src_res, dst_res = src.resolve(strict=False), dst.resolve(strict=False)
    if same_dir_path(src, dst) or src_res == dst_res or src_res in dst_res.parents or dst_res in src_res.parents:
        raise ValueError(f"Refusing overlapping repackage directories: src_dir={str(src)!r} overlaps out_dir={str(dst)!r}")


def check_pv_student_ple_independence(ckpt_dir: str | pathlib.Path) -> dict[str, Any]:
    """Inspect checkpoint manifests and record whether PV-Tuning student ran on base-model BF16 PLE."""
    cdir = pathlib.Path(ckpt_dir).expanduser()
    if not cdir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {cdir}")

    utq_cfg: dict[str, Any] = {}
    if (uc_p := assert_contained_file(cdir, "utq_config.json", "check_pv_student_ple_independence")) is not None:
        parsed = json.loads(uc_p.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            utq_cfg = parsed

    pv_manifest_file: str | None = None
    pv_manifest: dict[str, Any] | None = None
    for cand_name in ("pv_tuning_manifest.json", "pv_manifest.json"):
        if (mp := assert_contained_file(cdir, cand_name, "check_pv_student_ple_independence")) is not None:
            parsed_m = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(parsed_m, dict):
                pv_manifest, pv_manifest_file = parsed_m, cand_name
                break

    packaged_ple_dtype = str(utq_cfg.get("ple_embedding_dtype") or "").strip() or None
    if packaged_ple_dtype is None:
        if (cfg_p := assert_contained_file(cdir, "config.json", "check_pv_student_ple_independence")) is not None:
            try:
                mcfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                packaged_ple_dtype = extract_ple_embedding_dtype_from_config(mcfg if isinstance(mcfg, dict) else None)
            except Exception:
                packaged_ple_dtype = None

    pv_tuned = pv_manifest is not None
    # utq.pv_tuning._lazy_teacher.install_shared_memmap_bf16_ple mounts base-model BF16 PLE via
    # SharedMemmapBF16PLE and install_utq_weights_into_student_model never replaces ngram_embedding
    # with packaged PLE shards; PV-tuned UTQ weights are therefore independent of packaged PLE dtype.
    return {
        "pv_tuned": pv_tuned,
        "pv_manifest_file": pv_manifest_file,
        "pv_mode": pv_manifest.get("mode") if isinstance(pv_manifest, dict) else None,
        "packaged_ple_dtype": packaged_ple_dtype or "bfloat16",
        "pv_student_ple_source": "base_model_bf16_memmap" if pv_tuned else "not_pv_tuned",
        "ple_independent_of_pv": True,
        "note": (
            "PV-Tuning student executes on base-model BF16 memmap PLE (SharedMemmapBF16PLE) rather than "
            "packaged PLE shards; repackaging PLE preserves PV-tuned UTQ weights without re-tuning."
            if pv_tuned
            else "Checkpoint has no PV-Tuning manifest; repackaging PLE preserves all UTQ layer shards verbatim."
        ),
    }


def _classify_source_shards(
    src_dir: pathlib.Path, utq_cfg: dict[str, Any], idx_doc: dict[str, Any],
) -> tuple[list[str], list[str], list[str], dict[str, list[int]], bool]:
    """Partition shards into `(utq_shards, kept_non_ple_pt, stripped_pure_ple, logical_ple_shapes, src_is_nf4)`."""
    pt_declared = {str(s) for s in (utq_cfg.get("passthrough_shards") or []) if isinstance(s, str) and s}
    shards_from_index: dict[str, list[str]] = {}
    for k, sname in (idx_doc.get("weight_map") or {}).items():
        shards_from_index.setdefault(str(sname), []).append(str(k))

    utq_shards: list[str] = []
    kept_non_ple_pt: list[str] = []
    stripped_pure_ple: list[str] = []
    logical_ple_shapes: dict[str, list[int]] = {}
    src_is_nf4 = False

    for sname in sorted(shards_from_index):
        sp = require_safe_rel_path(src_dir, sname, "repackage_ple")
        if not sp.is_file():
            raise FileNotFoundError(f"Source shard missing in {src_dir}: {sname}")
        hdr, _, _ = read_safetensors_header(sp)
        keys = [k for k in hdr if k != "__metadata__"]
        has_trellis = any(k.endswith(".trellis") or k.endswith(".trellis_flat") for k in keys)
        if has_trellis or sname not in pt_declared:
            if any(is_ple_ngram_tensor_key(k) for k in keys):
                raise ValueError(f"Non-passthrough shard {sname!r} unexpectedly contains PLE N-gram tensors")
            utq_shards.append(sname)
            continue
        ple_keys = [k for k in keys if is_ple_ngram_tensor_key(k)]
        if not ple_keys:
            kept_non_ple_pt.append(sname)
            continue
        if len(ple_keys) != len(keys):
            raise ValueError(
                f"Source shard {sname!r} mixes PLE N-gram tensors ({len(ple_keys)}) with non-PLE weights "
                f"({len(keys) - len(ple_keys)}); refusing destructive repackage (re-finalize from base checkpoint "
                "with --ple-dir or --ple-quant to separate pure PLE shards)."
            )
        stripped_pure_ple.append(sname)
        for pk in ple_keys:
            pinfo = hdr.get(pk)
            if not pk.endswith(".weight") or not isinstance(pinfo, dict) or not isinstance(pinfo.get("shape"), list):
                continue
            sh = [int(d) for d in pinfo["shape"]]
            if str(pinfo.get("dtype") or "") == "U8" and len(sh) == 2:
                src_is_nf4 = True
                logical_ple_shapes[pk] = [sh[0], sh[1] * 2]
            else:
                logical_ple_shapes[pk] = sh
    return utq_shards, kept_non_ple_pt, stripped_pure_ple, logical_ple_shapes, src_is_nf4


def _verify_staged_ple_shapes(
    emitted_records: list[tuple[pathlib.Path, list[str], bool]],
    logical_ple_shapes: dict[str, list[int]],
    target_is_nf4: bool,
) -> None:
    if not logical_ple_shapes:
        return
    staged_shapes: dict[str, list[int]] = {}
    for sp, _keys, _verb in emitted_records:
        hdr, _, _ = read_safetensors_header(sp)
        for k, info in hdr.items():
            if k != "__metadata__" and k.endswith(".weight") and is_ple_ngram_tensor_key(k) and isinstance(info, dict):
                staged_shapes[k] = [int(d) for d in info.get("shape", [])]
    for k, exp_full in sorted(logical_ple_shapes.items()):
        got = staged_shapes.get(k)
        if got is None:
            raise ValueError(f"Repackaged PLE output is missing source PLE weight tensor {k!r}")
        exp = [exp_full[0], exp_full[1] // 2] if (target_is_nf4 and len(exp_full) == 2) else exp_full
        if got != exp:
            raise ValueError(f"Repackaged PLE shape mismatch on {k!r}: got {got}, expected {exp}")


def _ple_features(cfg: dict[str, Any], dtype: str | None) -> list[str]:
    features = [str(f) for f in (cfg.get("required_features") or []) if f not in UTQ_PLE_FEATURES.values()]
    if dtype in UTQ_PLE_FEATURES:
        features.append(UTQ_PLE_FEATURES[dtype])
    return features


def _update_config_for_ple(out_dir: pathlib.Path, src_cfg: dict[str, Any], *, eff_ple_dtype: str | None) -> None:
    cfg = json.loads(json.dumps(src_cfg))
    if eff_ple_dtype:
        stamp_ple_embedding_dtype_in_config(cfg, eff_ple_dtype)
    else:
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"].pop("ple_embedding_dtype", None)
        cfg.pop("ple_embedding_dtype", None)
    qcfg = cfg.get("quantization_config")
    if isinstance(qcfg, dict) and qcfg.get("quant_method") == "utq":
        feats = _ple_features(qcfg, eff_ple_dtype)
        if feats:
            qcfg["required_features"] = feats
        else:
            qcfg.pop("required_features", None)
    write_json_atomic(out_dir / "config.json", cfg)


def _write_repackaged_manifests(
    src_p: pathlib.Path, out_p: pathlib.Path, src_cfg: dict[str, Any], src_utq_cfg: dict[str, Any],
    ple_res: dict[str, Any], new_wmap: dict[str, str], new_pt_shards: list[str], new_pt_tensors: list[str],
    new_shard_hashes: dict[str, str], copied_notices: list[str], total_size: int, ple_indep: dict[str, Any],
) -> None:
    eff_ple_dtype = ple_res.get("ple_embedding_dtype")
    _update_config_for_ple(out_p, src_cfg, eff_ple_dtype=eff_ple_dtype)
    write_json_atomic(
        out_p / "model.safetensors.index.json",
        {"metadata": {"total_size": total_size, "packaging_mode": "complete", "utq_quantized_shards_only": False}, "weight_map": new_wmap},
    )
    new_utq_cfg = json.loads(json.dumps(src_utq_cfg))
    req_feats = _ple_features(new_utq_cfg, eff_ple_dtype)
    new_utq_cfg.update({
        "required_features": req_feats, "passthrough_shards": new_pt_shards, "passthrough_tensors": new_pt_tensors,
        "shard_sha256": new_shard_hashes, "copied_notices": sorted(set(copied_notices)),
        "repackaged_from": src_p.name, "ple_independence": ple_indep,
    })
    verb = list(ple_res["verbatim_passthrough_shards"]) if ple_res.get("verbatim_passthrough_shards") else None
    for key, val in (("ple_embedding_dtype", eff_ple_dtype), ("verbatim_passthrough_shards", verb), ("ple_source_manifest_sha256", ple_res.get("ple_source_manifest_sha256"))):
        if val:
            new_utq_cfg[key] = val
        else:
            new_utq_cfg.pop(key, None)

    cfg_hdr_dig = hashlib.sha256(b"config.json\x00" + (out_p / "config.json").read_bytes()).hexdigest()
    new_utq_cfg["base_manifest_sha256"] = complete_base_manifest_sha256(
        cfg_hdr_dig, {s: new_shard_hashes[s] for s in new_pt_shards}
    )
    write_json_atomic(out_p / "utq_config.json", new_utq_cfg)

    if (src_man_p := assert_contained_file(src_p, "utq_manifest.json", "repackage_ple")) is not None:
        man_doc = json.loads(src_man_p.read_text(encoding="utf-8"))
        if isinstance(man_doc, dict):
            man_doc.update({
                "ple_embedding_dtype": eff_ple_dtype or "bfloat16", "passthrough_shards": new_pt_shards,
                "shard_sha256": new_shard_hashes, "total_size": total_size,
                "repackaged_from": src_p.name, "ple_independence": ple_indep,
            })
            write_json_atomic(out_p / "utq_manifest.json", man_doc)


def repackage_ple_checkpoint(
    src_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    *,
    ple_quant: str = "none",
    ple_dir: str | pathlib.Path | None = None,
    base_model_dir: str | pathlib.Path | None = None,
    verify_hashes: bool = False,
    max_shard_bytes: int = UTQ_MAX_PASSTHROUGH_SHARD_BYTES,
    aux_ple_stage_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Repackage a complete verified `utq.v1` checkpoint with replacement BF16, FP8, NF4, or INT8 PLE shards."""
    src_p, out_p = pathlib.Path(src_dir).expanduser(), pathlib.Path(out_dir).expanduser()
    if not src_p.is_dir():
        raise FileNotFoundError(f"Source UTQ checkpoint directory does not exist: {src_p}")
    _assert_disjoint_dirs(src_p, out_p)

    pq = str(ple_quant or "none").strip().lower()
    if pq != "none" and pq not in UTQ_PLE_FEATURES:
        raise ValueError(f"Unsupported ple_quant={ple_quant!r}: expected 'none', 'nf4_gs64' or 'int8_gs64'")
    ple_p = pathlib.Path(ple_dir).expanduser() if ple_dir is not None else None
    base_p = pathlib.Path(base_model_dir).expanduser() if base_model_dir is not None else None
    if pq in UTQ_PLE_FEATURES and ple_p is not None:
        raise ValueError(f"Cannot combine ple_quant={pq!r} with ple_dir (choose exactly one target PLE mode)")
    if pq == "none" and ple_p is None and base_p is None:
        raise ValueError("Specify target PLE mode: ple_quant, ple_dir=DIR, or base_model_dir=DIR")
    if ple_p is not None and not ple_p.is_dir():
        raise FileNotFoundError(f"--ple-dir directory does not exist: {ple_p}")
    if base_p is not None and not base_p.is_dir():
        raise FileNotFoundError(f"--base-model directory does not exist: {base_p}")

    for req_name in ("config.json", "model.safetensors.index.json", "utq_config.json"):
        if assert_contained_file(src_p, req_name, "repackage_ple") is None:
            raise FileNotFoundError(f"Source checkpoint {src_p} is missing required {req_name}")

    src_ver = verify_utq_dir(src_p, strict_utq=True, strict_align=True, verify_hashes=verify_hashes)
    if src_ver.get("packaging_mode") != "complete":
        raise ValueError(
            f"repackage_ple_checkpoint requires a complete UTQ checkpoint, got packaging_mode={src_ver.get('packaging_mode')!r}"
        )

    src_utq_cfg = json.loads((src_p / "utq_config.json").read_text(encoding="utf-8"))
    src_cfg = json.loads((src_p / "config.json").read_text(encoding="utf-8"))
    src_idx = json.loads((src_p / "model.safetensors.index.json").read_text(encoding="utf-8"))
    utq_shards, kept_non_ple_pt, stripped_ple, logical_ple_shapes, src_is_nf4 = _classify_source_shards(
        src_p, src_utq_cfg, src_idx
    )
    src_dtype = src_utq_cfg.get("ple_embedding_dtype")
    if pq in UTQ_PLE_FEATURES and src_dtype in UTQ_PLE_FEATURES and base_p is None:
        raise ValueError(
            f"Source checkpoint already uses {src_dtype} PLE; pass base_model_dir to re-quantize from BF16/FP8 PLE"
        )
    if out_p.exists() and (not out_p.is_dir() or any(out_p.iterdir())):
        raise ValueError(f"Refusing to overwrite existing non-empty output directory: {out_p}")

    created_out = not out_p.exists()
    assert_safe_output_dir(out_p, "repackage_ple_checkpoint")
    ple_indep = check_pv_student_ple_independence(src_p)
    try:
        kept_shards = [*utq_shards, *kept_non_ple_pt]
        for sname in kept_shards:
            link_or_copy_atomic(require_safe_rel_path(src_p, sname, "repackage_ple").resolve(), out_p / sname)

        copied_notices: list[str] = []
        for item in sorted(src_p.iterdir()):
            if not item.is_file() or item.name.endswith(".safetensors") or item.name in _REWRITTEN_META_JSONS:
                continue
            copy_file_contained_atomic(src_p, out_p, item.name, "repackage_ple")
            u = item.name.upper()
            if u.startswith(("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES")) or u == "MODEL_LICENSE":
                copied_notices.append(item.name)

        quantized_prefixes = set((src_utq_cfg.get("tensors") or {}).keys())
        if pq in UTQ_PLE_FEATURES:
            stager = aux_ple_stage_fn or importlib.import_module("utq.index.aux_repack").PLE_STAGERS[pq]
            ple_res = stager(
                src_dir=(base_p if base_p is not None else src_p), out_dir=out_p,
                quantized_prefixes=quantized_prefixes, base_dir=base_p, max_shard_bytes=max_shard_bytes,
            )
        else:
            donor_dir = ple_p if ple_p is not None else base_p
            assert donor_dir is not None
            ple_res = stage_ple_override_shards(
                base_dir=(base_p if base_p is not None else (donor_dir if src_is_nf4 else src_p)),
                ple_dir=donor_dir, out_dir=out_p, quantized_prefixes=quantized_prefixes,
                utq_shard_names=set(kept_shards), max_shard_bytes=max_shard_bytes,
            )
            copied_notices = sorted(set(copied_notices) | set(bundle_ple_donor_notices(donor_dir, out_p, copied_notices)))

        emitted_records: list[tuple[pathlib.Path, list[str], bool]] = list(ple_res["emitted_records"])
        eff_ple_dtype = ple_res.get("ple_embedding_dtype")
        _verify_staged_ple_shapes(emitted_records, logical_ple_shapes, target_is_nf4=(eff_ple_dtype == "nf4_gs64"))

        new_wmap: dict[str, str] = {}
        new_shard_hashes: dict[str, str] = {}
        old_shas = src_utq_cfg.get("shard_sha256") if isinstance(src_utq_cfg.get("shard_sha256"), dict) else {}
        total_size = 0
        for sname in kept_shards:
            sp = out_p / sname
            hdr, _, fsize = read_safetensors_header(sp)
            total_size += int(fsize)
            for k in hdr:
                if k != "__metadata__":
                    new_wmap[k] = sname
            prev_sha = old_shas.get(sname)
            new_shard_hashes[sname] = (
                prev_sha if (not verify_hashes and isinstance(prev_sha, str) and len(prev_sha) == 64)
                else inspect_utq_safetensors(sp, compute_sha256=True)["sha256"]
            )

        new_pt_shards = list(kept_non_ple_pt)
        new_pt_tensors = [k for k, sn in new_wmap.items() if sn in set(kept_non_ple_pt)]
        for pt_sp, pt_names, is_verbatim in emitted_records:
            verify_utq_safetensors(pt_sp, strict_utq=False, strict_align=not is_verbatim)
            pt_insp = inspect_utq_safetensors(pt_sp, compute_sha256=True)
            new_shard_hashes[pt_sp.name] = pt_insp["sha256"]
            total_size += int(pt_insp["file_bytes"])
            new_pt_shards.append(pt_sp.name)
            new_pt_tensors.extend(pt_names)
            for tn in pt_names:
                new_wmap[tn] = pt_sp.name
        new_pt_tensors.sort()

        _write_repackaged_manifests(
            src_p, out_p, src_cfg, src_utq_cfg, ple_res, new_wmap, new_pt_shards,
            new_pt_tensors, new_shard_hashes, copied_notices, total_size, ple_indep,
        )
        ver = verify_utq_dir(out_p, strict_utq=True, strict_align=True, verify_hashes=verify_hashes)
    except Exception:
        if created_out and out_p.exists():
            shutil.rmtree(out_p, ignore_errors=True)
        elif out_p.is_dir():
            for child in list(out_p.iterdir()):
                try:
                    child.unlink(missing_ok=True)
                except OSError:
                    shutil.rmtree(child, ignore_errors=True)
        raise

    return {
        "ok": True, "src_dir": str(src_p), "out_dir": str(out_p),
        "ple_embedding_dtype": eff_ple_dtype or "bfloat16", "stripped_ple_shards": stripped_ple,
        "emitted_ple_shards": [rec[0].name for rec in emitted_records], "hardlinked_shards": kept_shards,
        "total_bytes": total_size, "ple_independence": ple_indep, "verify": ver,
    }


__all__ = ["check_pv_student_ple_independence", "repackage_ple_checkpoint"]
