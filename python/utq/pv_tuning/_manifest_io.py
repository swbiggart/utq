# SPDX-License-Identifier: Apache-2.0
"""`utq_config.json` / passthrough shard refresh and student weight installation after PV-Tuning."""
from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Mapping
from typing import Any

from .._core.compat import compute_dir_compat_fingerprint, is_valid_hex64
from .._core.paths import read_safetensors_header, write_json_atomic
from ..calibrate.discovery import _find_decoder_layers
from ..calibrate.stream import _move_module_respecting_cpu_only
from ..decode import load_utq_shard_dequant
from ..pack import (
    UTQ_ALIGN,
    UTQ_FEATURE_PER_EXPERT,
    UTQ_MIN_READER_VERSION,
    TensorWriteSpec,
    infer_tensor_kind,
    valid_bpw_codebook,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from ..pack.verify_dir import _parse_layer_id_from_shard
from ..pack.verify_per_expert import build_v2_manifest_entry
from ._corpus_io import sha256_file
from ._seq_compat import swap_layer_weights_inplace


def resolve_shard_key_optional(available: Mapping[str, Any], prefix: str) -> str | None:
    if prefix in available:
        return prefix
    if prefix.startswith("model.language_model."):
        alt = "model." + prefix[len("model.language_model.") :]
        if alt in available:
            return alt
    elif prefix.startswith("model."):
        alt = "model.language_model." + prefix[len("model.") :]
        if alt in available:
            return alt
    return None


def patch_passthrough_shards(stage_dir: pathlib.Path, aux_param_updates: Mapping[str, Any]) -> dict[str, str]:
    """Patch updated continuous non-trellis params (norms/routers) into 16 KiB-aligned passthrough shards."""
    if not aux_param_updates:
        return {}
    from safetensors import safe_open

    cfg_p = stage_dir / "utq_config.json"
    if not cfg_p.is_file():
        return {}
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    updated_shas: dict[str, str] = {}
    for sname in [str(s) for s in (cfg.get("passthrough_shards") or []) if isinstance(s, str) and s]:
        sp = stage_dir / sname
        if not sp.is_file():
            continue
        hdr, _, _ = read_safetensors_header(sp)
        meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
        hits: dict[str, Any] = {}
        for tname in hdr:
            if tname == "__metadata__":
                continue
            cand = aux_param_updates.get(tname)
            if cand is None and (alt := resolve_shard_key_optional(aux_param_updates, tname)) is not None:
                cand = aux_param_updates[alt]
            if cand is not None:
                hits[tname] = cand
        if not hits:
            continue
        specs: list[TensorWriteSpec] = []
        with safe_open(str(sp), framework="pt", device="cpu") as fh:
            for tname, tinfo in hdr.items():
                if tname == "__metadata__" or not isinstance(tinfo, dict):
                    continue
                orig_t = fh.get_tensor(tname)
                if tname in hits:
                    new_t = hits[tname].detach().to(device="cpu", dtype=orig_t.dtype).contiguous()
                    if tuple(new_t.shape) != tuple(orig_t.shape):
                        raise ValueError(f"Passthrough update {tname!r} shape mismatch: {tuple(new_t.shape)} != {tuple(orig_t.shape)}")
                    specs.append(TensorWriteSpec(tname, str(tinfo["dtype"]), [int(d) for d in orig_t.shape], new_t))
                else:
                    specs.append(TensorWriteSpec(tname, str(tinfo["dtype"]), [int(d) for d in orig_t.shape], orig_t))
        tmp_p = sp.with_name(f".{sp.name}.pv.{os.getpid()}.tmp")
        try:
            write_aligned_safetensors_streaming(tmp_p, specs, metadata=meta, align=UTQ_ALIGN)
            os.replace(tmp_p, sp)
        except Exception:
            tmp_p.unlink(missing_ok=True)
            raise
        updated_shas[sname] = sha256_file(sp)
    return updated_shas


def refresh_utq_config_after_pv(
    stage_dir: pathlib.Path,
    emitted_layer_shas: Mapping[str, str],
    updated_passthrough_shas: Mapping[str, str] | None = None,
    updated_extra_utq_shas: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Refresh `utq_config.json` and `model.safetensors.index.json` atomically after PV shard writes."""
    cfg_p = stage_dir / "utq_config.json"
    if not cfg_p.is_file():
        return None
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_p}: root must be a JSON object")

    shard_sha_map = {str(k): str(v) for k, v in (cfg.get("shard_sha256") or {}).items()}
    emitted_map: dict[str, str] = {}
    for lid_s, sha_hex in emitted_layer_shas.items():
        sname = f"model-utq-L{int(lid_s):03d}.safetensors"
        emitted_map[sname] = shard_sha_map[sname] = str(sha_hex)
    for sname, sha_hex in (updated_passthrough_shas or {}).items():
        shard_sha_map[str(sname)] = str(sha_hex)
    for sname, sha_hex in (updated_extra_utq_shas or {}).items():
        emitted_map[str(sname)] = shard_sha_map[str(sname)] = str(sha_hex)

    passthrough_set = {str(s) for s in (cfg.get("passthrough_shards") or []) if isinstance(s, str) and s}
    tensors_cfg, layers_cfg = dict(cfg.get("tensors") or {}), dict(cfg.get("layers") or {})
    utq_headers: list[tuple[str, dict[str, Any]]] = []
    utq_names: set[str] = set()
    utq_wmap: dict[str, str] = {}
    has_per_exp, total_size = False, 0

    for sp in sorted(stage_dir.glob("*.safetensors")):
        if not sp.is_file():
            continue
        fsize = int(sp.stat().st_size)
        total_size += fsize
        sname = sp.name
        if sname in passthrough_set:
            if not is_valid_hex64(shard_sha_map.get(sname)):
                shard_sha_map[sname] = sha256_file(sp)
            continue
        hdr, _, _ = read_safetensors_header(sp)
        if not any(k != "__metadata__" and (k.endswith(".trellis") or k.endswith(".trellis_flat")) for k in hdr):
            continue
        utq_names.add(sname)
        utq_headers.append((sname, hdr))
        flat_map = verify_utq_safetensors(sp, strict_utq=True, strict_align=True).get("flat_info", {})
        has_per_exp = has_per_exp or bool(flat_map)
        sha_val = emitted_map.get(sname) or (shard_sha_map[sname] if is_valid_hex64(shard_sha_map.get(sname)) else sha256_file(sp))
        shard_sha_map[sname] = sha_val

        meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
        cb_map = {str(k): int(v) for k, v in json.loads(meta.get("codebook_map_json", "{}")).items()}
        su_aliases = {str(k): str(v) for k, v in json.loads(meta.get("signs_alias_json", "{}")).items()}
        orig_shapes = {str(k): list(v) for k, v in json.loads(meta.get("orig_shapes_json", "{}")).items()}
        kind_map = {str(k): str(v) for k, v in json.loads(meta.get("kind_map_json", "{}")).items()}
        tied_map = {str(k): bool(v) for k, v in json.loads(meta.get("tied_weights_json", "{}")).items()} if "tied_weights_json" in meta else {}

        for old_p in [k for k, v in tensors_cfg.items() if isinstance(v, dict) and str(v.get("shard") or "") == sname]:
            tensors_cfg.pop(old_p, None)

        s_rates, s_cbs, proj_r, proj_c = set(), set(), {}, {}
        for tname, tinfo in hdr.items():
            if tname == "__metadata__":
                continue
            utq_wmap[tname] = sname
            if tname.endswith(".trellis"):
                pfx, sh = tname.removesuffix(".trellis"), tinfo["shape"]
                rx2 = int(sh[-1]) // 4
                cid = cb_map[pfx] if pfx in cb_map else int(meta["codebook_id"])
                if not valid_bpw_codebook(rx2, cid):
                    raise ValueError(f"{sname}:{pfx}: invalid (bpw_x2={rx2}, codebook_id={cid})")
                s_rates.add(rx2)
                s_cbs.add(cid)
                proj_r[pfx], proj_c[pfx] = rx2, cid
                pad_sh = [int(sh[0]), int(sh[1]) * 32, int(sh[2]) * 8] if len(sh) == 4 else [int(sh[0]) * 32, int(sh[1]) * 8]
                ent: dict[str, Any] = {"kind": infer_tensor_kind(pfx, sh, kind_map=kind_map), "shape": pad_sh, "bpw_x2": rx2, "codebook_id": cid, "shard": sname}
                if pfx in orig_shapes:
                    ent["orig_shape"] = orig_shapes[pfx]
                if pfx in su_aliases:
                    ent["signs_alias"] = su_aliases[pfx]
                if pfx in tied_map:
                    ent["tied_weights"] = tied_map[pfx]
                tensors_cfg[pfx] = ent
            elif tname.endswith(".trellis_flat"):
                pfx = tname.removesuffix(".trellis_flat")
                fi = flat_map[pfx]
                s_rates.update(fi["bpw_x2_set"])
                s_cbs.update(fi["codebook_id_set"])
                tensors_cfg[pfx] = build_v2_manifest_entry(pfx=pfx, shard_name=sname, finfo=fi, orig_shapes=orig_shapes, su_aliases=su_aliases)

        lid = _parse_layer_id_from_shard(sp, meta)
        lkey = str(lid) if lid is not None else sp.stem
        mixed = len(s_rates) != 1 or len(s_cbs) != 1 or bool(flat_map)
        le: dict[str, Any] = {"shard": sname, "mixed_projection_bpw": len(s_rates) > 1 or bool(flat_map), "sha256": sha_val, "file_bytes": fsize}
        if not mixed and s_rates and s_cbs:
            le["bpw_x2"], le["codebook_id"] = next(iter(s_rates)), next(iter(s_cbs))
        elif s_rates or s_cbs:
            le["bpw_x2_set"], le["codebook_id_set"] = sorted(s_rates), sorted(s_cbs)
        if proj_r:
            le["projection_bpw_x2"], le["projection_codebooks"] = proj_r, proj_c
        if "hessian_mode" in meta:
            le["hessian_mode"] = meta["hessian_mode"]
        if lid is not None or lkey in layers_cfg:
            layers_cfg[lkey] = le

    req_f = [f for f in (cfg.get("required_features") or ["lsb_ring", "packed_1bit_u32_signs"]) if f != UTQ_FEATURE_PER_EXPERT]
    if has_per_exp:
        req_f.append(UTQ_FEATURE_PER_EXPERT)
    cfg["required_features"], cfg["tensors"], cfg["shard_sha256"] = req_f, tensors_cfg, shard_sha_map
    cfg["layers"] = {k: layers_cfg[k] for k in sorted(layers_cfg, key=lambda s: (0, f"{int(s):06d}") if s.isdigit() else (1, s))}
    if utq_headers:
        fp = compute_dir_compat_fingerprint(utq_headers, ctx=str(stage_dir))
        if fp is not None:
            cfg["compat_fingerprint"] = fp
        else:
            cfg.pop("compat_fingerprint", None)
    write_json_atomic(cfg_p, cfg)

    idx_p = stage_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        idx_doc = json.loads(idx_p.read_text(encoding="utf-8"))
        if isinstance(idx_doc, dict) and isinstance(idx_doc.get("weight_map"), dict):
            nw = {str(k): str(v) for k, v in idx_doc["weight_map"].items() if str(v) not in utq_names}
            nw.update(utq_wmap)
            idx_doc["weight_map"] = nw
            if isinstance(idx_doc.get("metadata"), dict):
                idx_doc["metadata"]["total_size"] = total_size
            write_json_atomic(idx_p, idx_doc)

    mcfg_p = stage_dir / "config.json"
    if mcfg_p.is_file() and cfg.get("packaging_mode") == "complete":
        mcfg = json.loads(mcfg_p.read_text(encoding="utf-8"))
        qcfg = mcfg.get("quantization_config") if isinstance(mcfg, dict) else None
        if isinstance(qcfg, dict) and qcfg.get("quant_method") == "utq":
            qfeats = [f for f in (qcfg.get("required_features") or []) if f != UTQ_FEATURE_PER_EXPERT]
            if has_per_exp:
                qfeats.append(UTQ_FEATURE_PER_EXPERT)
                qcfg.setdefault("min_reader_version", UTQ_MIN_READER_VERSION)
            qcfg["required_features"] = qfeats
            write_json_atomic(mcfg_p, mcfg)
    return cfg


def install_utq_weights_into_student_model(
    student_model: Any, ckpt_dir: pathlib.Path, *,
    max_layers: int | None = None, lazy_loader: Any | None = None, aux_param_updates: Mapping[str, Any] | None = None,
    device: Any = "cpu", cpu_only_suffixes: tuple[str, ...] = (),
) -> None:
    """Decode UTQ layer + optional `embed`/`lm_head` shards into `student_model` in-place."""
    import torch

    target_dev = torch.device(device)
    layer_pfx, layers_mod = _find_decoder_layers(student_model)
    n_use = len(layers_mod) if max_layers is None else min(len(layers_mod), int(max_layers))
    for lid in range(len(layers_mod)):
        lmod = layers_mod[lid]
        if lazy_loader is not None and (any(p.device.type == "meta" for p in lmod.parameters()) or any(b.device.type == "meta" for b in lmod.buffers())):
            lazy_loader.materialize_layer(lid, lmod)
        if lid < n_use:
            sp = ckpt_dir / f"model-utq-L{lid:03d}.safetensors"
            if sp.is_file():
                has_fp32_lin = any(p.is_floating_point() and p.dtype == torch.float32 and p.ndim >= 2 for p in lmod.parameters())
                deq_dt = torch.float32 if has_fp32_lin else torch.bfloat16
                weights = load_utq_shard_dequant(sp, device="cpu", out_dtype=deq_dt)
                marker = f".layers.{lid}."
                w_map = {(k.split(marker, 1)[1] if marker in k else k): v for k, v in weights.items()}
                swap_layer_weights_inplace(lmod, w_map, layer_pfx=f"{layer_pfx}.{lid}")
                weights.clear()
        if target_dev.type != "cpu":
            _move_module_respecting_cpu_only(lmod, target_dev, cpu_only_suffixes, prefix=f"{layer_pfx}.{lid}")

    for sname, mod in (
        ("model-utq-embed.safetensors", student_model.get_input_embeddings() if callable(getattr(student_model, "get_input_embeddings", None)) else None),
        ("model-utq-lm_head.safetensors", getattr(student_model, "lm_head", None)),
    ):
        ep = ckpt_dir / sname
        if ep.is_file() and mod is not None and hasattr(mod, "weight"):
            for _k, v in load_utq_shard_dequant(ep, device="cpu", out_dtype=torch.float32).items():
                if tuple(v.shape) == tuple(mod.weight.shape):
                    with torch.no_grad():
                        mod.weight.data.copy_(v.to(device=mod.weight.device, dtype=mod.weight.dtype))
                    break

    if aux_param_updates:
        pmap = dict(student_model.named_parameters())
        with torch.no_grad():
            for raw_k, upd_t in aux_param_updates.items():
                p = pmap.get(raw_k)
                if p is None and (alt := resolve_shard_key_optional(pmap, raw_k)) is not None:
                    p = pmap[alt]
                if p is not None and tuple(p.shape) == tuple(upd_t.shape):
                    p.data.copy_(upd_t.detach().to(device=p.device, dtype=p.dtype))


__all__ = [
    "install_utq_weights_into_student_model",
    "patch_passthrough_shards",
    "refresh_utq_config_after_pv",
    "resolve_shard_key_optional",
]
