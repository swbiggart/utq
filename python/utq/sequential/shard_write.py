# SPDX-License-Identifier: Apache-2.0
"""Atomic 16 KiB-aligned healed-shard writing, alias-preserving dense updates, and MoE expert patching."""
from __future__ import annotations

import json
import os
import pathlib
import secrets
from collections.abc import Mapping
from typing import Any

from utq._core.paths import assert_safe_output_file, read_safetensors_header
from utq.pack import UTQ_ALIGN, TensorWriteSpec, verify_utq_safetensors, write_aligned_safetensors_streaming
from .config import HEAL_META_ALLOWLIST, HEAL_META_SIG, HEAL_META_SOURCE_SHA256, HEAL_META_SOURCE_TAG
from .shard_io import (
    _classify_shard_prefixes, _expected_dense_geometry, _range_streamer, _read_tensor_raw_bytes,
    _sha256_file, _source_to_raw_bytes, _split_dense_tensor_name, _validate_moe_expert_entry, _validate_scale_tensor,
)


def _apply_dense_updates(
    dense_tensor_updates: Mapping[str, Any],
    src_path: pathlib.Path,
    hdr: dict[str, Any],
    data_start: int,
    meta_out: dict[str, str],
    spec_overrides: dict[str, TensorWriteSpec],
    updated_prefixes: set[str],
    updated_rate_cb: dict[str, tuple[int, int]] | None = None,
) -> None:
    cb_map = json.loads(meta_out["codebook_map_json"]) if "codebook_map_json" in meta_out else {}
    rate_map = json.loads(meta_out["bpw_x2_map_json"]) if "bpw_x2_map_json" in meta_out else {}
    orig_shapes_snapshot = json.loads(meta_out["orig_shapes_json"]) if "orig_shapes_json" in meta_out else {}
    orig_shapes = dict(orig_shapes_snapshot)
    targets_by_pfx: dict[str, dict[str, Any]] = {}
    if "targets_json" in meta_out:
        parsed_tgts = json.loads(meta_out["targets_json"])
        if isinstance(parsed_tgts, list):
            for rec in parsed_tgts:
                if isinstance(rec, dict) and isinstance(rec.get("prefix"), str):
                    targets_by_pfx[rec["prefix"]] = rec
    kind_map = json.loads(meta_out["kind_map_json"]) if "kind_map_json" in meta_out else {}
    alias_map: dict[str, str] = json.loads(meta_out["signs_alias_json"]) if "signs_alias_json" in meta_out else {}
    dense_pfxs, moe_pfxs = _classify_shard_prefixes(hdr, kind_map)

    owner_to_deps: dict[str, set[str]] = {}
    for dep, target_su in alias_map.items():
        if not target_su.endswith(".signs"):
            raise ValueError(f"Invalid signs_alias_json target {target_su!r} for {dep!r}")
        owner_to_deps.setdefault(target_su.removesuffix(".signs"), set()).add(dep)

    pending_signs: dict[str, tuple[TensorWriteSpec, bytes]] = {}

    for key, val in dense_tensor_updates.items():
        key_s = str(key)
        if isinstance(val, TensorWriteSpec):
            tname = str(val.name)
            pfx, suf = _split_dense_tensor_name(tname)
            if pfx in moe_pfxs or pfx not in dense_pfxs:
                raise ValueError(f"dense_tensor_updates cannot target non-dense/MoE prefix {pfx!r} via {tname!r}")
            if key_s != tname and key_s != pfx:
                raise ValueError(f"dense_tensor_updates key {key_s!r} mismatches TensorWriteSpec.name {tname!r}")
            orig_tr_sh, orig_sc_sh, orig_su_sh, exp_orig_sh, _ = _expected_dense_geometry(
                pfx, hdr, alias_map, orig_shapes_snapshot, targets_by_pfx
            )
            if suf == ".scales":
                got_sc_sh = [int(d) for d in val.shape]
                if got_sc_sh != orig_sc_sh:
                    raise ValueError(f"Dense scales shape mismatch for {tname!r}: got {got_sc_sh}, expected {orig_sc_sh}")
                sc_t = _validate_scale_tensor(val.source, sk=tname, exp_shape=orig_sc_sh, orig_n=exp_orig_sh[0])
                spec_overrides[tname] = TensorWriteSpec(tname, "F32", orig_sc_sh, sc_t)
            elif suf == ".trellis":
                got_tr_sh = [int(d) for d in val.shape]
                if val.dtype != "U32" or len(got_tr_sh) != 3:
                    raise ValueError(f"Dense trellis update {tname!r} must be 3D U32, got ({val.dtype}, {val.shape})")
                if got_tr_sh != orig_tr_sh:
                    raise ValueError(
                        f"Dense trellis shape change rejected for raw TensorWriteSpec {tname!r}: "
                        f"got {got_tr_sh}, expected {orig_tr_sh} (use QuantizedTensorResult to change rate)"
                    )
                spec_overrides[tname] = val
            else:
                got_su_sh = [int(d) for d in val.shape]
                if val.dtype != "U32" or len(got_su_sh) != 1:
                    raise ValueError(f"Dense signs update {tname!r} must be 1D U32, got ({val.dtype}, {val.shape})")
                if got_su_sh != orig_su_sh:
                    raise ValueError(f"Dense signs shape mismatch for {tname!r}: got {got_su_sh}, expected {orig_su_sh}")
                pending_signs[pfx] = (val, _source_to_raw_bytes(val.source))
            updated_prefixes.add(pfx)
            continue

        if hasattr(val, "trellis_i32") and hasattr(val, "s_row_eff_f32") and hasattr(val, "su_i32"):
            pfx = key_s
            if pfx in moe_pfxs or pfx not in dense_pfxs:
                raise ValueError(f"dense_tensor_updates cannot target non-dense/MoE prefix {pfx!r}")
            if int(val.trellis_i32.ndim) != 3:
                raise ValueError(f"Dense update {pfx!r} requires 3D trellis, got {tuple(val.trellis_i32.shape)}")
            orig_tr_sh, orig_sc_sh, orig_su_sh, exp_orig_sh, exp_pad_sh = _expected_dense_geometry(
                pfx, hdr, alias_map, orig_shapes_snapshot, targets_by_pfx
            )
            got_orig_sh, got_pad_sh = [int(d) for d in val.orig_shape], [int(d) for d in val.padded_shape]
            got_tr_sh = [int(d) for d in val.trellis_i32.shape]
            got_sc_sh = [int(d) for d in val.s_row_eff_f32.shape]
            got_su_sh = [int(d) for d in val.su_i32.shape]
            if got_orig_sh != exp_orig_sh:
                raise ValueError(f"Dense update {pfx!r} orig_shape mismatch: got {got_orig_sh}, expected {exp_orig_sh}")
            if got_pad_sh != exp_pad_sh:
                raise ValueError(f"Dense update {pfx!r} padded_shape mismatch: got {got_pad_sh}, expected {exp_pad_sh}")
            if got_sc_sh != orig_sc_sh:
                raise ValueError(f"Dense update {pfx!r} scales shape mismatch: got {got_sc_sh}, expected {orig_sc_sh}")
            if got_tr_sh[:2] != orig_tr_sh[:2]:
                raise ValueError(f"Dense update {pfx!r} trellis tile shape mismatch: got {got_tr_sh[:2]}, expected {orig_tr_sh[:2]}")
            if got_tr_sh[2] != 4 * int(val.rate_x2):
                raise ValueError(f"Dense update {pfx!r} trellis width {got_tr_sh[2]} != 4 * rate_x2 ({4 * int(val.rate_x2)})")
            if got_su_sh != orig_su_sh:
                raise ValueError(f"Dense update {pfx!r} signs shape mismatch: got {got_su_sh}, expected {orig_su_sh}")
            sc_t = _validate_scale_tensor(val.s_row_eff_f32, sk=f"{pfx}.scales", exp_shape=orig_sc_sh, orig_n=exp_orig_sh[0])
            spec_overrides[f"{pfx}.trellis"] = TensorWriteSpec(f"{pfx}.trellis", "U32", got_tr_sh, val.trellis_i32)
            spec_overrides[f"{pfx}.scales"] = TensorWriteSpec(f"{pfx}.scales", "F32", orig_sc_sh, sc_t)
            su_spec = TensorWriteSpec(f"{pfx}.signs", "U32", orig_su_sh, val.su_i32)
            pending_signs[pfx] = (su_spec, _source_to_raw_bytes(val.su_i32))
            cb_map[pfx], rate_map[pfx], kind_map[pfx] = int(val.cb_id), int(val.rate_x2), "dense"
            if updated_rate_cb is not None:
                updated_rate_cb[pfx] = (int(val.rate_x2), int(val.cb_id))
            if exp_orig_sh != exp_pad_sh:
                orig_shapes[pfx] = list(exp_orig_sh)
            else:
                orig_shapes.pop(pfx, None)
            updated_prefixes.add(pfx)
            continue

        raise TypeError(f"Unsupported dense_tensor_updates value for {key!r}: {type(val).__name__}")

    def _orig_su_bytes(pfx: str) -> bytes:
        su_key = f"{pfx}.signs" if f"{pfx}.signs" in hdr else alias_map.get(pfx, "")
        return _read_tensor_raw_bytes(src_path, hdr, data_start, su_key)

    for pfx, (_su_spec, new_bytes) in pending_signs.items():
        deps = owner_to_deps.get(pfx, set())
        if deps and new_bytes != _orig_su_bytes(pfx):
            missing_deps = sorted(d for d in deps if d not in pending_signs)
            if missing_deps:
                raise ValueError(
                    f"Partial alias-owner signs update rejected for {pfx!r}: "
                    f"dependents {missing_deps} must be updated coherently in the same call"
                )

    for pfx, (su_spec, new_bytes) in pending_signs.items():
        if pfx in alias_map:
            owner_pfx = alias_map[pfx].removesuffix(".signs")
            owner_final_bytes = (
                pending_signs[owner_pfx][1] if owner_pfx in pending_signs else _orig_su_bytes(owner_pfx)
            )
            if new_bytes == owner_final_bytes:
                continue
            alias_map.pop(pfx, None)
        spec_overrides[f"{pfx}.signs"] = su_spec

    if alias_map:
        meta_out["signs_alias_json"] = json.dumps(alias_map, sort_keys=True, separators=(",", ":"))
    else:
        meta_out.pop("signs_alias_json", None)

    features = json.loads(meta_out.get("required_features_json", "[]"))
    if any(int(r) >= 13 for r in rate_map.values()):
        if "rate_high" not in features:
            meta_out["required_features_json"] = json.dumps([*features, "rate_high"])
    elif "rate_high" in features:
        meta_out["required_features_json"] = json.dumps([f for f in features if f != "rate_high"])
    for map_key, single_key, mapping in (
        ("codebook_map_json", "codebook_id", cb_map),
        ("bpw_x2_map_json", "bpw_x2", rate_map),
    ):
        if mapping:
            meta_out[map_key] = json.dumps(mapping, sort_keys=True, separators=(",", ":"))
            vals = set(mapping.values())
            if len(vals) > 1:
                meta_out.pop(single_key, None)
            elif single_key in meta_out:
                meta_out[single_key] = str(next(iter(vals)))
    if orig_shapes:
        meta_out["orig_shapes_json"] = json.dumps(orig_shapes, sort_keys=True, separators=(",", ":"))
    else:
        meta_out.pop("orig_shapes_json", None)
    if kind_map:
        meta_out["kind_map_json"] = json.dumps(kind_map, sort_keys=True, separators=(",", ":"))


def _apply_moe_expert_updates(
    moe_expert_updates: Mapping[tuple[str, int], Any],
    src_path: pathlib.Path,
    hdr: dict[str, Any],
    data_start: int,
    meta_out: dict[str, str],
    spec_overrides: dict[str, TensorWriteSpec],
    updated_prefixes: set[str],
) -> None:
    """Patch selected experts in ragged `.trellis_flat` or uniform 4D `.trellis` MoE projections."""
    import numpy as np
    import torch

    from utq.pack.verify_per_expert import read_per_expert_tables

    alias_map: dict[str, str] = json.loads(meta_out["signs_alias_json"]) if "signs_alias_json" in meta_out else {}
    orig_shapes: dict[str, list[int]] = json.loads(meta_out["orig_shapes_json"]) if "orig_shapes_json" in meta_out else {}
    rate_map: dict[str, int] = json.loads(meta_out["bpw_x2_map_json"]) if "bpw_x2_map_json" in meta_out else {}
    cb_map: dict[str, int] = json.loads(meta_out["codebook_map_json"]) if "codebook_map_json" in meta_out else {}

    grouped: dict[str, dict[int, Any]] = {}
    for key, qres in moe_expert_updates.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"moe_expert_updates keys must be (prefix, expert_idx) tuples, got {key!r}")
        pfx, e_idx = str(key[0]), key[1]
        if isinstance(e_idx, bool) or not isinstance(e_idx, int) or e_idx < 0:
            raise ValueError(f"Invalid expert_idx {e_idx!r} for {pfx!r}")
        grouped.setdefault(pfx, {})[e_idx] = qres

    for pfx, exp_map in sorted(grouped.items()):
        sc_k = f"{pfx}.scales"
        if sc_k not in hdr or not isinstance(hdr[sc_k], dict):
            raise KeyError(f"MoE scales tensor missing for {pfx!r} in {src_path}")
        sc_sh = [int(d) for d in hdr[sc_k]["shape"]]
        if len(sc_sh) != 2 or hdr[sc_k].get("dtype") != "F32":
            raise ValueError(f"MoE scales {sc_k!r} must be 2D F32 [E, N_pad], got ({hdr[sc_k].get('dtype')}, {sc_sh})")
        e_dim, n_pad = sc_sh[0], sc_sh[1]
        if n_pad % 32 != 0:
            raise ValueError(f"MoE scales {sc_k!r} N_pad={n_pad} must be a multiple of 32")
        orig_n = int(orig_shapes[pfx][-2]) if pfx in orig_shapes else n_pad

        su_k = f"{pfx}.signs" if f"{pfx}.signs" in hdr else alias_map.get(pfx, "")
        if not su_k or su_k not in hdr:
            raise KeyError(f"MoE signs tensor missing for {pfx!r} in {src_path}")
        su_sh = [int(d) for d in hdr[su_k]["shape"]]
        su_raw = _read_tensor_raw_bytes(src_path, hdr, data_start, su_k)
        k_pad = int(su_sh[-1]) * 32
        if k_pad <= 0 or k_pad % 128 != 0:
            raise ValueError(f"MoE signs {su_k!r} K_pad={k_pad} must be a positive multiple of 128")
        n_rt, n_cb = n_pad // 32, k_pad // 8

        sc_bytes = (
            _source_to_raw_bytes(spec_overrides[sc_k].source)
            if sc_k in spec_overrides
            else _read_tensor_raw_bytes(src_path, hdr, data_start, sc_k)
        )
        sc_arr = np.frombuffer(sc_bytes, dtype=np.float32).reshape(e_dim, n_pad).copy()

        tf_k, tr_k = f"{pfx}.trellis_flat", f"{pfx}.trellis"
        if tf_k in hdr:
            flat_bytes = (
                _source_to_raw_bytes(spec_overrides[tf_k].source)
                if tf_k in spec_overrides
                else _read_tensor_raw_bytes(src_path, hdr, data_start, tf_k)
            )
            flat_arr = np.frombuffer(flat_bytes, dtype=np.uint32).copy()
            rates, cbs = read_per_expert_tables(src_path, hdr, data_start, pfx)
            if len(rates) != e_dim or len(cbs) != e_dim:
                raise ValueError(f"{pfx}: expert table lengths ({len(rates)}, {len(cbs)}) != E={e_dim}")
            offs, sizes, cur = [], [], 0
            for rx2 in rates:
                sz = n_rt * n_cb * 4 * int(rx2)
                offs.append(cur)
                sizes.append(sz)
                cur += sz
            if cur != int(flat_arr.size):
                raise ValueError(f"{tf_k}: word count {flat_arr.size} != derived sum {cur}")

            for e_idx, qres in sorted(exp_map.items()):
                _validate_moe_expert_entry(pfx, e_idx, e_dim, qres, su_sh, su_raw, su_k)
                if int(qres.rate_x2) != int(rates[e_idx]):
                    raise ValueError(f"MoE update {pfx}[{e_idx}] rate_x2={qres.rate_x2} != shard table {rates[e_idx]}")
                if int(qres.cb_id) != int(cbs[e_idx]):
                    raise ValueError(f"MoE update {pfx}[{e_idx}] cb_id={qres.cb_id} != shard table {cbs[e_idx]}")
                tr_u32 = np.frombuffer(_source_to_raw_bytes(qres.trellis_i32), dtype=np.uint32)
                if int(tr_u32.size) != sizes[e_idx]:
                    raise ValueError(f"MoE update {pfx}[{e_idx}] trellis words {tr_u32.size} != expected {sizes[e_idx]}")
                flat_arr[offs[e_idx] : offs[e_idx] + sizes[e_idx]] = tr_u32
                sc_arr[e_idx, :] = _validate_scale_tensor(
                    qres.s_row_eff_f32, sk=f"{pfx}.scales[{e_idx}]", exp_shape=[n_pad], orig_n=orig_n
                ).numpy()

            spec_overrides[tf_k] = TensorWriteSpec(tf_k, "U32", [int(flat_arr.size)], flat_arr)
            spec_overrides[sc_k] = TensorWriteSpec(sc_k, "F32", [e_dim, n_pad], torch.from_numpy(sc_arr))
            updated_prefixes.add(pfx)
            continue

        if tr_k in hdr:
            tr_sh = [int(d) for d in hdr[tr_k]["shape"]]
            if len(tr_sh) != 4 or tr_sh[0] != e_dim:
                raise ValueError(f"Uniform MoE trellis {tr_k!r} must be 4D [E={e_dim}, ...], got {tr_sh}")
            tr_bytes = (
                _source_to_raw_bytes(spec_overrides[tr_k].source)
                if tr_k in spec_overrides
                else _read_tensor_raw_bytes(src_path, hdr, data_start, tr_k)
            )
            tr_arr = np.frombuffer(tr_bytes, dtype=np.uint32).reshape(tr_sh).copy()
            exp_rx2 = int(rate_map[pfx]) if pfx in rate_map else (int(meta_out["bpw_x2"]) if "bpw_x2" in meta_out else None)
            exp_cb = int(cb_map[pfx]) if pfx in cb_map else (int(meta_out["codebook_id"]) if "codebook_id" in meta_out else None)

            for e_idx, qres in sorted(exp_map.items()):
                _validate_moe_expert_entry(pfx, e_idx, e_dim, qres, su_sh, su_raw, su_k)
                if exp_rx2 is not None and int(qres.rate_x2) != exp_rx2:
                    raise ValueError(f"MoE update {pfx}[{e_idx}] rate_x2={qres.rate_x2} != shard {exp_rx2}")
                if exp_cb is not None and int(qres.cb_id) != exp_cb:
                    raise ValueError(f"MoE update {pfx}[{e_idx}] cb_id={qres.cb_id} != shard {exp_cb}")
                got_tr_sh = [int(d) for d in qres.trellis_i32.shape]
                if got_tr_sh != tr_sh[1:]:
                    raise ValueError(f"MoE update {pfx}[{e_idx}] trellis shape {got_tr_sh} != expected {tr_sh[1:]}")
                tr_arr[e_idx] = np.frombuffer(_source_to_raw_bytes(qres.trellis_i32), dtype=np.uint32).reshape(tr_sh[1:])
                sc_arr[e_idx, :] = _validate_scale_tensor(
                    qres.s_row_eff_f32, sk=f"{pfx}.scales[{e_idx}]", exp_shape=[n_pad], orig_n=orig_n
                ).numpy()

            spec_overrides[tr_k] = TensorWriteSpec(tr_k, "U32", tr_sh, tr_arr)
            spec_overrides[sc_k] = TensorWriteSpec(sc_k, "F32", [e_dim, n_pad], torch.from_numpy(sc_arr))
            updated_prefixes.add(pfx)
            continue

        raise KeyError(f"MoE trellis tensor (.trellis_flat or .trellis) missing for {pfx!r} in {src_path}")


def write_healed_shard_atomic(
    src_shard_path: str | pathlib.Path,
    dst_shard_path: str | pathlib.Path,
    *,
    scale_updates: Mapping[str, Any],
    dense_tensor_updates: Mapping[str, Any] | None = None,
    moe_expert_updates: Mapping[tuple[str, int], Any] | None = None,
    heal_meta: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Patch verified `.scales` / dense tensors into a fresh 16 KiB-aligned shard atomically."""
    src_p = pathlib.Path(src_shard_path)
    dst_p = assert_safe_output_file(pathlib.Path(dst_shard_path), "write_healed_shard_atomic")
    verify_utq_safetensors(src_p, strict_utq=True)
    hdr, data_start, _fsize = read_safetensors_header(src_p)
    meta_out: dict[str, str] = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    orig_enc = meta_out.get("encoder_tag")

    if not heal_meta:
        raise ValueError(f"heal_meta is required and must include a non-empty {HEAL_META_SIG!r}")
    for mk, mv in heal_meta.items():
        if str(mk) not in HEAL_META_ALLOWLIST:
            raise ValueError(f"Disallowed heal_meta key {mk!r}; allowed keys: {sorted(HEAL_META_ALLOWLIST)}")
        if mv is None or not isinstance(mv, str):
            raise ValueError(f"heal_meta[{mk!r}] must be a string, got {type(mv).__name__}")
    raw_sig = heal_meta.get(HEAL_META_SIG)
    if not isinstance(raw_sig, str) or not raw_sig.strip():
        raise ValueError(f"heal_meta must provide a non-empty string {HEAL_META_SIG!r}")
    heal_sig = raw_sig.strip()

    src_sha256 = _sha256_file(src_p)
    if HEAL_META_SOURCE_SHA256 in heal_meta and heal_meta[HEAL_META_SOURCE_SHA256].strip() != src_sha256:
        raise ValueError(f"heal_meta[{HEAL_META_SOURCE_SHA256!r}] disagrees with actual source shard SHA-256 {src_sha256}")
    if HEAL_META_SOURCE_TAG in heal_meta and orig_enc is not None and heal_meta[HEAL_META_SOURCE_TAG].strip() != orig_enc:
        raise ValueError(f"heal_meta[{HEAL_META_SOURCE_TAG!r}] disagrees with source encoder_tag {orig_enc!r}")

    for mk, mv in heal_meta.items():
        meta_out[str(mk)] = mv
    if orig_enc is not None:
        meta_out["encoder_tag"] = orig_enc
        meta_out[HEAL_META_SOURCE_TAG] = orig_enc
    meta_out[HEAL_META_SOURCE_SHA256] = src_sha256
    src_hfp = str(meta_out.get("hessian_fingerprint", "")).strip() or "untagged"
    meta_out["hessian_fingerprint"] = f"{src_hfp}:heal={heal_sig[:16]}"

    orig_shapes = json.loads(meta_out["orig_shapes_json"]) if "orig_shapes_json" in meta_out else {}
    spec_overrides: dict[str, TensorWriteSpec] = {}
    updated_prefixes: set[str] = set()

    for raw_k, new_sc in scale_updates.items():
        raw_s = str(raw_k)
        pfx = raw_s.removesuffix(".scales") if raw_s.endswith(".scales") else raw_s
        sk = f"{pfx}.scales"
        if sk not in hdr or not isinstance(hdr[sk], dict):
            raise KeyError(f"Scale update target {sk!r} not found in {src_p}")
        tinfo = hdr[sk]
        if tinfo.get("dtype") != "F32":
            raise ValueError(f"Scale target {sk!r} has dtype={tinfo.get('dtype')!r}, expected 'F32'")
        exp_sh = [int(d) for d in tinfo["shape"]]
        orig_n = int(orig_shapes[pfx][-2]) if pfx in orig_shapes else exp_sh[-1]
        sc_t = _validate_scale_tensor(new_sc, sk=sk, exp_shape=exp_sh, orig_n=orig_n)
        spec_overrides[sk] = TensorWriteSpec(name=sk, dtype="F32", shape=exp_sh, source=sc_t)
        updated_prefixes.add(pfx)

    updated_rate_cb: dict[str, tuple[int, int]] = {}
    if dense_tensor_updates:
        _apply_dense_updates(
            dense_tensor_updates, src_p, hdr, data_start, meta_out, spec_overrides, updated_prefixes, updated_rate_cb
        )
    if moe_expert_updates:
        _apply_moe_expert_updates(moe_expert_updates, src_p, hdr, data_start, meta_out, spec_overrides, updated_prefixes)

    if "targets_json" in meta_out and updated_prefixes:
        parsed_targets = json.loads(meta_out["targets_json"])
        if isinstance(parsed_targets, list):
            for rec in parsed_targets:
                if isinstance(rec, dict) and rec.get("prefix") in updated_prefixes:
                    rec["snr_db"] = None
                    rec["h_err_pct"] = None
                    pfx_t = rec["prefix"]
                    if pfx_t in updated_rate_cb:
                        rec["bpw_x2"], rec["codebook_id"] = updated_rate_cb[pfx_t]
            meta_out["targets_json"] = json.dumps(parsed_targets, separators=(",", ":"))

    specs: list[TensorWriteSpec] = []
    seen: set[str] = set()
    for tname, tinfo in hdr.items():
        if tname == "__metadata__" or not isinstance(tinfo, dict):
            continue
        seen.add(tname)
        if tname in spec_overrides:
            specs.append(spec_overrides[tname])
        else:
            start, end = int(tinfo["data_offsets"][0]), int(tinfo["data_offsets"][1])
            specs.append(
                TensorWriteSpec(
                    name=tname, dtype=str(tinfo["dtype"]), shape=[int(d) for d in tinfo["shape"]],
                    source=_range_streamer(src_p, data_start + start, end - start),
                )
            )
    for extra_name, extra_spec in spec_overrides.items():
        if extra_name not in seen:
            specs.append(extra_spec)

    tmp_p = dst_p.parent / f".{dst_p.name}.{secrets.token_hex(8)}.heal.tmp"
    try:
        write_aligned_safetensors_streaming(tmp_p, specs, metadata=meta_out, align=UTQ_ALIGN)
        verified = verify_utq_safetensors(tmp_p, strict_utq=True, strict_align=True)
        assert_safe_output_file(dst_p, "write_healed_shard_atomic")
        os.replace(tmp_p, dst_p)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise
    verified["path"] = str(dst_p)
    return verified


__all__ = [
    "_apply_dense_updates",
    "_apply_moe_expert_updates",
    "write_healed_shard_atomic",
]
