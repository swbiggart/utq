# SPDX-License-Identifier: Apache-2.0
"""Hardened resumable coalesced HTTP Range & local checkpoint mixing (`utq mix`)."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
from typing import Any, Callable

from .._core.compat import shard_compat_fingerprint
from .._core.paths import (
    assert_safe_output_dir,
    assert_safe_output_file,
    read_safetensors_header,
    require_safe_rel_path,
    same_dir_path,
    write_json_atomic,
)
from ..pack.index_schemas import budget_component_warnings
from ..pack import (
    UTQ_FEATURE_PER_EXPERT,
    TensorWriteSpec,
    decode_u8_b64,
    finalize_utq_dir,
    validate_recipe_doc,
    validate_safe_shard_filename,
    verify_utq_safetensors,
    verify_utq_safetensors_header,
    write_aligned_safetensors_streaming,
)
from ._carrier import (
    _MIX_STATE_FILE,
    _append_dense_carrier_layer,
    _check_pre_finalize_shards,
    _copy_dense_carrier_aux_shards,
    _load_mix_state,
    _local_source_live_sha,
    _verify_finalized_mix_shas,
)
from ._helpers import (
    _actual_disk_name,
    _check_all_layer_metadata_consistency,
    _collect_prior_owned_shas,
    _contained_shard_path,
    _extract_source_proj_cb_rate,
    _map_unique_4d_roles,
    _needed_sources_for_layer,
    _plan_unique_layer_destinations,
    _recipe_canonical_sha,
    _resolve_required_overlay_base_sha,
    _sha256_file,
    _validate_no_source_output_overlap,
    _verify_base_dir_identity,
    _verify_source_provenance_symmetric,
    _verify_remote_shard_pin,
    _verify_whole_layer_shard,
)
from .range_io import _RangeShardSource, _coalesce_spans, _open_source_shard


def _mix_combined_shard(
    layer_spec: dict[str, Any],
    lkey: str,
    sources: dict[str, dict[str, Any]],
    out_path: pathlib.Path,
    *,
    expected_compat_fp: str,
    recipe_sha: str,
    hf_token: str | None,
    url_resolver: Callable[[str, str, str], str] | None,
    api: Any | None = None,
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] | None = None,
    dense_carrier_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Mix one `per_projection` or `per_expert` shard via coalesced Range reads + atomic verified write."""
    mode = str(layer_spec["mode"])
    pmap = layer_spec["projections"]
    pair_to_dk: dict[tuple[int, int], str] = {
        (int(d["bpw_x2"]), int(d["codebook_id"])): dk for dk, d in sources.items()
    }
    needed_dks = _needed_sources_for_layer(layer_spec, sources, lkey)

    readers: dict[str, _RangeShardSource] = {}
    headers: dict[str, tuple[dict[str, Any], int]] = {}
    local_source_shas: dict[str, str] = {}
    for dk in needed_dks:
        sinfo = sources[dk]["shards"][lkey]
        fn = validate_safe_shard_filename(sinfo["filename"], f"sources[{dk}].shards[{lkey}]")
        src = _open_source_shard(sources[dk], fn, hf_token=hf_token, url_resolver=url_resolver)
        if src.local_path is not None:
            actual_sz = src.local_path.stat().st_size
            if actual_sz != int(sinfo["size_bytes"]):
                raise ValueError(
                    f"Layer {lkey}: local source {dk!r} size {actual_sz} != declared {sinfo['size_bytes']}"
                )
            actual_sha = _sha256_file(src.local_path)
            if sinfo.get("sha256") and actual_sha != str(sinfo["sha256"]):
                raise ValueError(
                    f"Layer {lkey}: local source {dk!r} SHA-256 mismatch ({actual_sha} != {sinfo['sha256']})"
                )
            local_source_shas[dk] = actual_sha
        dhdr, dstart = src.header()
        verify_utq_safetensors_header(
            dhdr, dstart, int(sinfo["size_bytes"]), name=f"{dk}:{fn}", strict_utq=True, strict_align=False
        )
        _verify_remote_shard_pin(
            sources[dk], lkey, src, api=api, repo_info_cache=repo_info_cache,
            hf_token=hf_token, url_resolver=url_resolver,
        )
        readers[dk] = src
        headers[dk] = (dhdr, dstart)

    shared_prov = _verify_source_provenance_symmetric(lkey, needed_dks, headers, expected_compat_fp, sources=sources)

    ref_dk = needed_dks[0]
    ref_hdr, _ = headers[ref_dk]
    ref_meta = dict(ref_hdr.get("__metadata__", {}) or {})
    ref_su_aliases = json.loads(ref_meta.get("signs_alias_json", "{}"))
    allow_dense = dense_carrier_dir is not None
    role_to_pfx = _map_unique_4d_roles(ref_hdr, lkey, allow_colocated_dense=allow_dense)
    for dk in needed_dks[1:]:
        d_roles = _map_unique_4d_roles(headers[dk][0], lkey, allow_colocated_dense=allow_dense)
        if d_roles != role_to_pfx:
            raise ValueError(
                f"Layer {lkey}: source {dk!r} projection mapping {d_roles} != reference {role_to_pfx}"
            )
    if set(pmap.keys()) != set(role_to_pfx.keys()):
        raise ValueError(
            f"Layer {lkey}: recipe projections {sorted(pmap)} do not match source shard roles {sorted(role_to_pfx)}"
        )

    specs: list[TensorWriteSpec] = []
    u8_specs: list[TensorWriteSpec] = []
    rate_map_out: dict[str, int] = {}
    cb_map_out: dict[str, int] = {}
    su_alias_out: dict[str, str] = {}
    orig_shapes_extra: dict[str, Any] = {}
    written_su_keys: set[str] = set()
    any_ragged = False
    layer_e_dim: int | None = int(layer_spec["num_experts"]) if mode == "per_expert" else None

    for role in sorted(pmap):
        pspec = pmap[role]
        pfx = role_to_pfx[role]
        ref_tw_sh = [int(d) for d in ref_hdr[f"{pfx}.trellis"]["shape"]]
        ref_sr_sh = [int(d) for d in ref_hdr[f"{pfx}.scales"]["shape"]]
        e_dim, n_rt, n_cb = ref_tw_sh[0], ref_tw_sh[1], ref_tw_sh[2]
        n_dim = ref_sr_sh[1]
        if ref_sr_sh[0] != e_dim or n_rt * 32 != n_dim:
            raise ValueError(f"Layer {lkey} {pfx}: inconsistent ref source geometry {ref_tw_sh} vs {ref_sr_sh}")
        if layer_e_dim is not None and e_dim != layer_e_dim:
            raise ValueError(f"Layer {lkey} {pfx}: source e_dim={e_dim} != expected {layer_e_dim}")
        layer_e_dim = e_dim

        su_key = f"{pfx}.signs" if f"{pfx}.signs" in ref_hdr else ref_su_aliases.get(pfx)
        if not su_key or su_key not in ref_hdr:
            raise KeyError(f"Layer {lkey} {pfx}: missing signs in source {ref_dk}")
        ref_su_bytes = readers[ref_dk].read_tensor_bytes(su_key)

        for dk in needed_dks:
            dhdr, _ = headers[dk]
            d_tw = dhdr.get(f"{pfx}.trellis")
            d_sr = dhdr.get(f"{pfx}.scales")
            if not isinstance(d_tw, dict) or not isinstance(d_sr, dict):
                raise ValueError(f"Layer {lkey} {pfx}: source {dk!r} missing .trellis/.scales")
            d_rx2, d_cb = _extract_source_proj_cb_rate(dhdr, pfx)
            if d_rx2 != int(sources[dk]["bpw_x2"]) or d_cb != int(sources[dk]["codebook_id"]):
                raise ValueError(
                    f"Layer {lkey} {pfx}: source {dk!r} header ({d_rx2}, {d_cb}) != "
                    f"declared ({sources[dk]['bpw_x2']}, {sources[dk]['codebook_id']})"
                )
            if [int(d) for d in d_tw["shape"]] != [e_dim, n_rt, n_cb, 4 * d_rx2]:
                raise ValueError(
                    f"Layer {lkey} {pfx}: source {dk!r} trellis shape {d_tw['shape']} != "
                    f"[{e_dim}, {n_rt}, {n_cb}, {4 * d_rx2}]"
                )
            if [int(d) for d in d_sr["shape"]] != [e_dim, n_dim]:
                raise ValueError(f"Layer {lkey} {pfx}: source {dk!r} scales shape {d_sr['shape']} != [{e_dim}, {n_dim}]")
            if dk != ref_dk:
                d_aliases = json.loads((dhdr.get("__metadata__", {}) or {}).get("signs_alias_json", "{}"))
                d_su_key = f"{pfx}.signs" if f"{pfx}.signs" in dhdr else d_aliases.get(pfx)
                if not d_su_key or readers[dk].read_tensor_bytes(d_su_key) != ref_su_bytes:
                    raise ValueError(f"Layer {lkey} {pfx}: signs mismatch between sources {ref_dk} and {dk}")

        if f"{pfx}.signs" not in ref_hdr:
            su_alias_out[pfx] = su_key
        if su_key not in written_su_keys:
            specs.append(TensorWriteSpec(su_key, "U32", list(ref_hdr[su_key]["shape"]), ref_su_bytes))
            written_su_keys.add(su_key)

        if isinstance(pspec, str):
            dk = pspec
            dhdr, _ = headers[dk]
            tw_bytes = readers[dk].read_tensor_bytes(f"{pfx}.trellis")
            sr_bytes = readers[dk].read_tensor_bytes(f"{pfx}.scales")
            specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", list(dhdr[f"{pfx}.trellis"]["shape"]), tw_bytes))
            specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", list(dhdr[f"{pfx}.scales"]["shape"]), sr_bytes))
            rate_map_out[pfx] = int(sources[dk]["bpw_x2"])
            cb_map_out[pfx] = int(sources[dk]["codebook_id"])
        else:
            any_ragged = True
            rates = decode_u8_b64(pspec["expert_bpw_x2_b64"], expected_len=e_dim)
            cbs = decode_u8_b64(pspec["expert_codebook_id_b64"], expected_len=e_dim)
            by_dk_experts: dict[str, list[int]] = {}
            for e, (r, cb) in enumerate(zip(rates, cbs)):
                by_dk_experts.setdefault(pair_to_dk[(r, cb)], []).append(e)

            tw_slices: dict[int, bytes] = {}
            sr_slices: dict[int, bytes] = {}
            for dk, exps in by_dk_experts.items():
                dhdr, dstart = headers[dk]
                src = readers[dk]
                tw_offs = dhdr[f"{pfx}.trellis"]["data_offsets"]
                sr_offs = dhdr[f"{pfx}.scales"]["data_offsets"]
                rx2 = int(sources[dk]["bpw_x2"])
                exp_tw_bytes = n_rt * n_cb * (4 * rx2) * 4
                exp_sr_bytes = n_dim * 4
                if int(tw_offs[1]) - int(tw_offs[0]) != e_dim * exp_tw_bytes:
                    raise ValueError(f"Layer {lkey} {pfx}: source {dk!r} trellis byte span mismatch")
                if int(sr_offs[1]) - int(sr_offs[0]) != e_dim * exp_sr_bytes:
                    raise ValueError(f"Layer {lkey} {pfx}: source {dk!r} scales byte span mismatch")
                tw_base = dstart + int(tw_offs[0])
                sr_base = dstart + int(sr_offs[0])

                for cs, ce in _coalesce_spans([(tw_base + e * exp_tw_bytes, tw_base + (e + 1) * exp_tw_bytes) for e in exps]):
                    chunk = src.read_range(cs, ce - cs)
                    for e in exps:
                        es = tw_base + e * exp_tw_bytes
                        if cs <= es and es + exp_tw_bytes <= ce:
                            tw_slices[e] = chunk[es - cs : es - cs + exp_tw_bytes]

                for cs, ce in _coalesce_spans([(sr_base + e * exp_sr_bytes, sr_base + (e + 1) * exp_sr_bytes) for e in exps]):
                    chunk = src.read_range(cs, ce - cs)
                    for e in exps:
                        es = sr_base + e * exp_sr_bytes
                        if cs <= es and es + exp_sr_bytes <= ce:
                            sr_slices[e] = chunk[es - cs : es - cs + exp_sr_bytes]

            flat_bytes = b"".join(tw_slices[e] for e in range(e_dim))
            sr_bytes = b"".join(sr_slices[e] for e in range(e_dim))
            specs.append(TensorWriteSpec(f"{pfx}.trellis_flat", "U32", [len(flat_bytes) // 4], flat_bytes))
            specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, n_dim], sr_bytes))
            u8_specs.append(TensorWriteSpec(f"{pfx}.expert_bpw_x2", "U8", [e_dim], bytes(rates)))
            u8_specs.append(TensorWriteSpec(f"{pfx}.expert_codebook_id", "U8", [e_dim], bytes(cbs)))

    if dense_carrier_dir is not None:
        _append_dense_carrier_layer(
            dense_carrier_dir, out_path.name, lkey,
            specs=specs, rate_map_out=rate_map_out, cb_map_out=cb_map_out,
            su_alias_out=su_alias_out, orig_shapes_extra=orig_shapes_extra,
            written_su_keys=written_su_keys, local_source_shas=local_source_shas, ref_hdr=ref_hdr,
        )

    specs.extend(u8_specs)

    feats = ["lsb_ring", "packed_1bit_u32_signs"]
    if any_ragged:
        feats.append(UTQ_FEATURE_PER_EXPERT)
    out_meta: dict[str, str] = {
        "schema_version": "utq.v1",
        "format": "utq.v1", "format_version": "1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(feats, separators=(",", ":")),
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "scale_factor": "128.0",
        "mix_recipe_sha256": recipe_sha,
    }
    if rate_map_out:
        out_meta["bpw_x2_map_json"] = json.dumps(rate_map_out, sort_keys=True, separators=(",", ":"))
        if not any_ragged and len(set(rate_map_out.values())) == 1:
            out_meta["bpw_x2"] = str(next(iter(rate_map_out.values())))
    if cb_map_out:
        out_meta["codebook_map_json"] = json.dumps(cb_map_out, sort_keys=True, separators=(",", ":"))
        if not any_ragged and len(set(cb_map_out.values())) == 1:
            out_meta["codebook_id"] = str(next(iter(cb_map_out.values())))
    if su_alias_out:
        out_meta["signs_alias_json"] = json.dumps(su_alias_out, sort_keys=True, separators=(",", ":"))
    out_meta.update(shared_prov)
    if orig_shapes_extra:
        cur_osh = json.loads(out_meta.get("orig_shapes_json", "{}"))
        cur_osh.update(orig_shapes_extra)
        out_meta["orig_shapes_json"] = json.dumps(cur_osh, sort_keys=True, separators=(",", ":"))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    os.close(fd)
    tmp_p = pathlib.Path(tmp_name)
    try:
        write_aligned_safetensors_streaming(tmp_p, specs, metadata=out_meta)
        verify_utq_safetensors(tmp_p, strict_utq=True, strict_align=True)
        assert_safe_output_file(out_path, f"layers[{lkey}]", root=out_path.parent)
        os.replace(tmp_p, out_path)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise

    return {
        "mode": mode, "bytes_fetched": sum(s.bytes_fetched for s in readers.values()),
        "http_requests": sum(s.http_requests for s in readers.values()),
        "out_bytes": out_path.stat().st_size, "local_source_shas": local_source_shas, "meta": out_meta,
    }


def _shard_matches_recipe_layer(
    dst_p: pathlib.Path,
    lkey: str,
    lspec: dict[str, Any],
    sources: dict[str, dict[str, Any]],
    recipe_sha: str,
    compat_fp: str,
    state_entry: dict[str, Any] | None,
    *,
    dense_carrier_dir: pathlib.Path | None = None,
) -> tuple[bool, dict[str, Any] | None, str | None, dict[str, str]]:
    if not dst_p.is_file():
        return False, None, None, {}
    try:
        actual_sha = _sha256_file(dst_p)
        if str(lspec["mode"]) == "whole_layer" and dense_carrier_dir is None:
            dk = str(lspec["source"])
            sinfo = sources[dk]["shards"][lkey]
            trusted_sha = sinfo.get("sha256")
            if not trusted_sha and str(sources[dk].get("source_kind")) == "local":
                trusted_sha = _local_source_live_sha(sources[dk], lkey)
            if not trusted_sha and isinstance(state_entry, dict):
                st_fn = state_entry.get("filename")
                if (
                    isinstance(st_fn, str)
                    and (st_fn == dst_p.name or same_dir_path(dst_p.parent / st_fn, dst_p))
                    and state_entry.get("source") == dk
                ):
                    trusted_sha = state_entry.get("sha256")
            if not trusted_sha or actual_sha != str(trusted_sha):
                return False, None, None, {}
            meta = _verify_whole_layer_shard(dst_p, lkey, sources[dk], compat_fp, precomputed_sha=actual_sha)
            return True, meta, actual_sha, {}

        st_fn = state_entry.get("filename") if isinstance(state_entry, dict) else None
        if (
            not isinstance(state_entry, dict)
            or not isinstance(st_fn, str)
            or (st_fn != dst_p.name and not same_dir_path(dst_p.parent / st_fn, dst_p))
            or state_entry.get("sha256") != actual_sha
        ):
            return False, None, None, {}
        saved_loc = state_entry.get("local_source_shas")
        if not isinstance(saved_loc, dict):
            saved_loc = {}
        live_loc: dict[str, str] = {}
        if dense_carrier_dir is not None:
            c_path = require_safe_rel_path(dense_carrier_dir, dst_p.name, f"dense_carrier:L{lkey}")
            if not c_path.is_file():
                return False, None, None, {}
            live_c_sha = _sha256_file(c_path)
            if saved_loc.get("__dense_carrier__") != live_c_sha:
                return False, None, None, {}
            live_loc["__dense_carrier__"] = live_c_sha
        elif "__dense_carrier__" in saved_loc:
            return False, None, None, {}
        for dk in _needed_sources_for_layer(lspec, sources, lkey):
            if str(sources[dk].get("source_kind")) == "local":
                live_sha = _local_source_live_sha(sources[dk], lkey)
                decl_sha = sources[dk]["shards"][lkey].get("sha256")
                if decl_sha:
                    if live_sha != str(decl_sha):
                        return False, None, None, {}
                else:
                    if dk not in saved_loc or live_sha != saved_loc[dk]:
                        return False, None, None, {}
                if live_sha is not None:
                    live_loc[dk] = live_sha
        verify_utq_safetensors(dst_p, strict_utq=True, strict_align=True)
        if shard_compat_fingerprint(dst_p) != compat_fp:
            return False, None, None, {}
        hdr, _, _ = read_safetensors_header(dst_p)
        meta = hdr.get("__metadata__", {}) or {}
        if str(meta.get("mix_recipe_sha256") or "") != recipe_sha:
            return False, None, None, {}
        return True, meta, actual_sha, live_loc
    except Exception:
        return False, None, None, {}


def mix_from_recipe(
    recipe_or_path: dict[str, Any] | str | pathlib.Path,
    out_dir: str | pathlib.Path,
    *,
    hf_token: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    finalize: bool = True,
    allow_local: bool = True,
    base_dir: str | pathlib.Path | None = None,
    base_manifest_sha256: str | None = None,
    url_resolver: Callable[[str, str, str], str] | None = None,
    _api: Any | None = None,
    dense_carrier_dir: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Assemble a verified local UTQ overlay checkpoint from a `utq.recipe.v1` via resumable Range combining."""
    if isinstance(recipe_or_path, dict):
        recipe = dict(recipe_or_path)
    else:
        recipe = json.loads(pathlib.Path(recipe_or_path).expanduser().read_text(encoding="utf-8"))
    validate_recipe_doc(recipe, allow_local=allow_local, allow_redacted=False)
    recipe_sha = _recipe_canonical_sha(recipe)
    compat_fp = str(recipe["compat_fingerprint"])
    sources = recipe["sources"]
    layers = recipe["layers"]
    dest_by_layer = _plan_unique_layer_destinations(layers, sources)
    eff_base_dir = pathlib.Path(base_dir).expanduser() if base_dir is not None else None
    eff_carrier_dir = (
        pathlib.Path(dense_carrier_dir).expanduser().resolve() if dense_carrier_dir is not None else None
    )

    eff_base_msha: str | None = None
    if finalize:
        eff_base_msha = _resolve_required_overlay_base_sha(
            recipe, base_dir=eff_base_dir, base_manifest_sha256=base_manifest_sha256
        )

    sel_comps = recipe.get("selected_components") or {}
    warnings = budget_component_warnings(recipe)
    raw_odir = pathlib.Path(out_dir).expanduser()
    if dry_run:
        dry_out: dict[str, Any] = {
            "ok": True, "dry_run": True, "out_dir": str(raw_odir), "num_layers": len(layers),
            "weights_gib": recipe.get("weights_gib"),
            "estimated_resident_gib": recipe.get("estimated_resident_gib"),
            "avg_quant_bpw": recipe.get("avg_quant_bpw"),
        }
        if sel_comps:
            dry_out["selected_components"] = sel_comps
        if warnings:
            dry_out["warnings"] = warnings
        return dry_out

    odir = assert_safe_output_dir(raw_odir, "mix_from_recipe").resolve()
    _validate_no_source_output_overlap(odir, sources, base_dir=eff_base_dir)
    if eff_carrier_dir is not None and same_dir_path(odir, eff_carrier_dir):
        raise ValueError(f"Output directory {odir} must not equal dense_carrier_dir {eff_carrier_dir}")

    mix_state = _load_mix_state(odir)
    prior_owned_shas = _collect_prior_owned_shas(mix_state)
    rec_state = mix_state.setdefault(recipe_sha, {}) if not force else {}
    if force:
        mix_state[recipe_sha] = rec_state

    bytes_fetched = 0
    http_requests = 0
    skipped_verified = 0
    mixed_layers = 0
    expected_filenames: set[str] = set()
    expected_shas: dict[str, str] = {}
    layer_metas: list[tuple[str, dict[str, Any]]] = []
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] = {}

    for lkey in sorted(layers, key=lambda x: int(x) if x.isdigit() else 0):
        lspec = layers[lkey]
        mode = str(lspec["mode"])
        dst_p = _contained_shard_path(odir, dest_by_layer[lkey], f"layers[{lkey}]")
        expected_filenames.add(dst_p.name)

        if not force:
            matched, prev_meta, reused_sha, reused_loc = _shard_matches_recipe_layer(
                dst_p, lkey, lspec, sources, recipe_sha, compat_fp, rec_state.get(lkey),
                dense_carrier_dir=eff_carrier_dir,
            )
            if matched and prev_meta is not None and reused_sha is not None:
                disk_fn = _actual_disk_name(odir, dst_p)
                layer_metas.append((disk_fn, prev_meta))
                expected_shas[dst_p.name] = reused_sha
                rec_state[lkey] = {
                    "filename": disk_fn,
                    "sha256": reused_sha,
                    "source": str(lspec["source"]) if mode == "whole_layer" else mode,
                    "local_source_shas": reused_loc,
                }
                skipped_verified += 1
                continue

        local_shas: dict[str, str] = {}
        if mode == "whole_layer" and eff_carrier_dir is None:
            dk = str(lspec["source"])
            sinfo = sources[dk]["shards"][lkey]
            src = _open_source_shard(sources[dk], str(sinfo["filename"]), hf_token=hf_token, url_resolver=url_resolver)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_p.name}.", suffix=".tmp", dir=str(odir))
            os.close(fd)
            tmp_p = pathlib.Path(tmp_name)
            try:
                src.stream_full_to(tmp_p, int(sinfo["size_bytes"]))
                sha_now = _sha256_file(tmp_p)
                _verify_remote_shard_pin(
                    sources[dk], lkey, src, api=_api, repo_info_cache=repo_info_cache,
                    hf_token=hf_token, url_resolver=url_resolver, precomputed_sha=sha_now,
                )
                wmeta = _verify_whole_layer_shard(tmp_p, lkey, sources[dk], compat_fp, precomputed_sha=sha_now)
                assert_safe_output_file(dst_p, f"layers[{lkey}]", root=odir)
                os.replace(tmp_p, dst_p)
            except Exception:
                if tmp_p.exists():
                    tmp_p.unlink()
                raise
            bytes_fetched += src.bytes_fetched
            http_requests += src.http_requests
            layer_metas.append((dst_p.name, wmeta))
        else:
            eff_lspec = lspec
            if mode == "whole_layer" and eff_carrier_dir is not None:
                dk_wl = str(lspec["source"])
                roles_wl = sources[dk_wl]["shards"][lkey].get("projection_roles") or [
                    "down_proj", "gate_proj", "up_proj"
                ]
                eff_lspec = {"mode": "per_projection", "projections": {r: dk_wl for r in roles_wl}}
            st = _mix_combined_shard(
                eff_lspec, lkey, sources, dst_p, expected_compat_fp=compat_fp,
                recipe_sha=recipe_sha, hf_token=hf_token, url_resolver=url_resolver,
                api=_api, repo_info_cache=repo_info_cache,
                dense_carrier_dir=eff_carrier_dir,
            )
            sha_now = _sha256_file(dst_p)
            local_shas = dict(st["local_source_shas"])
            bytes_fetched += int(st["bytes_fetched"])
            http_requests += int(st["http_requests"])
            layer_metas.append((dst_p.name, st["meta"]))

        disk_fn = _actual_disk_name(odir, dst_p)
        expected_shas[dst_p.name] = sha_now
        rec_state[lkey] = {
            "filename": disk_fn,
            "sha256": sha_now,
            "source": str(lspec["source"]) if mode == "whole_layer" else mode,
            "local_source_shas": local_shas,
        }
        write_json_atomic(odir / _MIX_STATE_FILE, mix_state)
        mixed_layers += 1

    _check_all_layer_metadata_consistency(layer_metas)
    if eff_base_dir is not None and not finalize:
        _verify_base_dir_identity(eff_base_dir, layer_metas)

    expected_paths = [odir / fn for fn in sorted(expected_filenames)]
    for stale_name, owned_digests in sorted(prior_owned_shas.items()):
        if stale_name in expected_filenames:
            continue
        cand = odir / stale_name
        if not cand.is_file():
            continue
        if any(same_dir_path(cand, ep) for ep in expected_paths if ep.exists()):
            continue
        if _sha256_file(cand) in owned_digests:
            assert_safe_output_file(cand, "prune_stale_shard", root=odir)
            cand.unlink()
            print(f"utq: pruned stale mixed shard {stale_name}", file=sys.stderr)
    for ep in expected_paths:
        if not ep.is_file():
            raise RuntimeError(f"Expected mixed shard missing on disk after prune: {ep}")
    write_json_atomic(odir / _MIX_STATE_FILE, {recipe_sha: rec_state})

    if eff_carrier_dir is not None:
        _copy_dense_carrier_aux_shards(
            eff_carrier_dir, odir,
            expected_filenames=expected_filenames,
            expected_paths=expected_paths,
            expected_shas=expected_shas,
        )

    write_json_atomic(odir / "utq_recipe.json", recipe)
    if finalize:
        assert eff_base_msha is not None
        _check_pre_finalize_shards(odir, expected_filenames, expected_paths)
        base_rev = str(recipe.get("base_revision") or f"utq-compat:{compat_fp[:16]}")
        extra_cfg: dict[str, Any] = {
            "base_model": str(recipe.get("base_model") or ""),
            "compat_fingerprint": compat_fp,
            "recipe_sha256": recipe_sha,
            "base_manifest_sha256": eff_base_msha,
        }
        exp_lids = sorted(int(k) for k in layers) if all(k.isdigit() for k in layers) else None
        finalize_utq_dir(
            odir,
            model_dir=eff_base_dir,
            base_revision=base_rev,
            expected_layers=exp_lids,
            extra_config=extra_cfg,
        )
        _verify_finalized_mix_shas(odir, expected_shas)

    out: dict[str, Any] = {
        "ok": True, "out_dir": str(odir), "packaging_mode": "overlay",
        "mixed_layers": mixed_layers, "skipped_verified": skipped_verified,
        "bytes_fetched": bytes_fetched, "http_requests": http_requests,
    }
    if sel_comps:
        out["selected_components"] = sel_comps
    if warnings:
        out["warnings"] = warnings
    return out
