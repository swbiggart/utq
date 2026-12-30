# SPDX-License-Identifier: Apache-2.0
"""Combined per-projection / per-expert shard writer with optional verified local delta reuse."""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
from typing import Any, Callable

from .._core.paths import assert_safe_output_file
from ..pack import (
    UTQ_FEATURE_PER_EXPERT,
    UTQ_FEATURE_RATE_HIGH,
    TensorWriteSpec,
    decode_u8_b64,
    validate_safe_shard_filename,
    write_aligned_safetensors_streaming,
)
from ._rate_compat import (
    verify_shard_compat as verify_utq_safetensors,
    verify_shard_header_compat as verify_utq_safetensors_header,
)
from ._carrier import _append_dense_carrier_layer
from ._helpers import (
    _PROVENANCE_KEYS,
    _extract_source_proj_cb_rate,
    _map_unique_4d_roles,
    _needed_sources_for_layer,
    _sha256_file,
    _verify_remote_shard_pin,
    _verify_source_provenance_symmetric,
)
from ._local_base import LocalCheckpointInfo
from ._local_reuse import (
    LayerReadPlan,
    build_local_layer_read_plan,
    expert_payload_sha256,
    read_local_projection_layouts,
    source_declares_full_provenance,
    verify_local_layer_declared_sources,
    verify_local_layer_provenance,
    verify_participating_sources_provenance,
)
from .range_io import _RangeShardSource, _coalesce_spans, _open_source_shard


def _open_and_verify_sources(
    needed_dks: list[str],
    lkey: str,
    sources: dict[str, dict[str, Any]],
    *,
    expected_compat_fp: str,
    hf_token: str | None,
    url_resolver: Callable[[str, str, str], str] | None,
    api: Any | None,
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] | None,
    strict_partial: bool,
    allow_inline_full_download: bool,
    readers_out: dict[str, _RangeShardSource] | None = None,
    allow_cross_hessian: bool = False,
) -> tuple[
    dict[str, _RangeShardSource],
    dict[str, tuple[dict[str, Any], int]],
    dict[str, str],
    dict[str, str],
]:
    readers: dict[str, _RangeShardSource] = readers_out if readers_out is not None else {}
    headers: dict[str, tuple[dict[str, Any], int]] = {}
    local_source_shas: dict[str, str] = {}
    for dk in needed_dks:
        sinfo = sources[dk]["shards"][lkey]
        fn = validate_safe_shard_filename(sinfo["filename"], f"sources[{dk}].shards[{lkey}]")
        src = _open_source_shard(
            sources[dk], fn, hf_token=hf_token, url_resolver=url_resolver, strict_partial=strict_partial
        )
        readers[dk] = src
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
            allow_inline_full_download=allow_inline_full_download,
        )
        readers[dk] = src
        headers[dk] = (dhdr, dstart)
    shared_prov = _verify_source_provenance_symmetric(
        lkey, needed_dks, headers, expected_compat_fp, sources=sources, allow_cross_hessian=allow_cross_hessian,
    )
    return readers, headers, local_source_shas, shared_prov


def _fetch_remote_experts(
    lkey: str,
    pfx: str,
    e_dim: int,
    n_rt: int,
    n_cb: int,
    n_dim: int,
    remote_by_dk: dict[str, tuple[int, ...]] | dict[str, list[int]],
    sources: dict[str, dict[str, Any]],
    headers: dict[str, tuple[dict[str, Any], int]],
    readers: dict[str, _RangeShardSource],
    *,
    max_gap: int,
    signs_bytes: bytes,
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None,
) -> tuple[dict[int, bytes], dict[int, bytes]]:
    tw_slices: dict[int, bytes] = {}
    sr_slices: dict[int, bytes] = {}
    for dk, exps in remote_by_dk.items():
        if not exps:
            continue
        dhdr, dstart = headers[dk]
        src = readers[dk]
        tw_offs = dhdr[f"{pfx}.trellis"]["data_offsets"]
        sr_offs = dhdr[f"{pfx}.scales"]["data_offsets"]
        rx2 = int(sources[dk]["bpw_x2"])
        cb_id = int(sources[dk]["codebook_id"])
        exp_tw_bytes = n_rt * n_cb * (4 * rx2) * 4
        exp_sr_bytes = n_dim * 4
        if int(tw_offs[1]) - int(tw_offs[0]) != e_dim * exp_tw_bytes:
            raise ValueError(f"Layer {lkey} {pfx}: source {dk!r} trellis byte span mismatch")
        if int(sr_offs[1]) - int(sr_offs[0]) != e_dim * exp_sr_bytes:
            raise ValueError(f"Layer {lkey} {pfx}: source {dk!r} scales byte span mismatch")
        tw_base = dstart + int(tw_offs[0])
        sr_base = dstart + int(sr_offs[0])

        tw_spans = [(tw_base + e * exp_tw_bytes, tw_base + (e + 1) * exp_tw_bytes) for e in exps]
        tw_merged = _coalesce_spans(tw_spans, max_gap=max_gap)
        for (cs, ce), chunk in zip(tw_merged, src.read_ranges(tw_merged)):
            for e in exps:
                es = tw_base + e * exp_tw_bytes
                if cs <= es and es + exp_tw_bytes <= ce:
                    tw_slices[e] = chunk[es - cs : es - cs + exp_tw_bytes]

        sr_spans = [(sr_base + e * exp_sr_bytes, sr_base + (e + 1) * exp_sr_bytes) for e in exps]
        sr_merged = _coalesce_spans(sr_spans, max_gap=max(max_gap, 262144))
        for (cs, ce), chunk in zip(sr_merged, src.read_ranges(sr_merged)):
            for e in exps:
                es = sr_base + e * exp_sr_bytes
                if cs <= es and es + exp_sr_bytes <= ce:
                    sr_slices[e] = chunk[es - cs : es - cs + exp_sr_bytes]

        if expert_hashes is not None:
            src_sha = str(sources[dk]["shards"][lkey].get("sha256") or "").lower()
            for e in exps:
                exp_dig = expert_hashes.get((src_sha, pfx, e, rx2, cb_id)) if src_sha else None
                if exp_dig is not None:
                    act_dig = expert_payload_sha256(
                        lkey, pfx, e, rx2, cb_id, tw_slices[e], sr_slices[e], signs_bytes
                    )
                    if act_dig != exp_dig:
                        raise ValueError(
                            f"Layer {lkey} {pfx}[{e}]: remote fetched payload digest mismatch vs pinned sidecar"
                        )
    return tw_slices, sr_slices


def _read_local_slices(
    lpath: pathlib.Path,
    local_slices: dict[int, Any],
    *,
    lkey: str,
    pfx: str,
    signs_bytes: bytes,
    target_rates: tuple[int, ...],
    target_codebooks: tuple[int, ...],
    sources: dict[str, dict[str, Any]],
    pair_to_dk: dict[tuple[int, int], str],
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None,
) -> tuple[dict[int, bytes], dict[int, bytes]]:
    tw_slices: dict[int, bytes] = {}
    sr_slices: dict[int, bytes] = {}
    if not local_slices:
        return tw_slices, sr_slices
    with lpath.open("rb") as lf:
        for e, sl in sorted(local_slices.items()):
            lf.seek(sl.trellis_offset)
            tw_b = lf.read(sl.trellis_len)
            if len(tw_b) != sl.trellis_len:
                raise ValueError(f"Short read on local trellis slice expert {e} in {lpath}")
            lf.seek(sl.scales_offset)
            sr_b = lf.read(sl.scales_len)
            if len(sr_b) != sl.scales_len:
                raise ValueError(f"Short read on local scales slice expert {e} in {lpath}")
            if expert_hashes is not None:
                rx2, cb_id = target_rates[e], target_codebooks[e]
                dk = pair_to_dk[(rx2, cb_id)]
                src_sha = str(sources[dk]["shards"][lkey].get("sha256") or "").lower()
                exp_dig = expert_hashes.get((src_sha, pfx, e, rx2, cb_id)) if src_sha else None
                if exp_dig is not None:
                    act_dig = expert_payload_sha256(lkey, pfx, e, rx2, cb_id, tw_b, sr_b, signs_bytes)
                    if act_dig != exp_dig:
                        raise ValueError(
                            f"Layer {lkey} {pfx}[{e}]: local checkpoint slice changed during read (digest mismatch)"
                        )
            tw_slices[e] = tw_b
            sr_slices[e] = sr_b
    return tw_slices, sr_slices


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
    local_info: LocalCheckpointInfo | None = None,
    local_plan: LayerReadPlan | None = None,
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None = None,
    expected_carrier_sha: str | None = None,
    transfer_stats: dict[str, int] | None = None,
    allow_cross_hessian: bool = False,
) -> dict[str, Any]:
    """Mix one `per_projection` or `per_expert` shard via coalesced Range reads + optional local delta reuse."""
    mode = str(layer_spec["mode"])
    pmap = layer_spec["projections"]
    pair_to_dk: dict[tuple[int, int], str] = {
        (int(d["bpw_x2"]), int(d["codebook_id"])): dk for dk, d in sources.items()
    }
    all_dks = _needed_sources_for_layer(layer_spec, sources, lkey)
    use_local = local_info is not None
    eff_plan = local_plan
    if use_local and eff_plan is not None:
        remote_dks = {dk for pp in eff_plan.projections.values() for dk in pp.remote_by_dk}
        unpinned_dks = {dk for dk in all_dks if not source_declares_full_provenance(sources, [dk], lkey)}
        needed_dks = sorted(remote_dks | unpinned_dks)
    else:
        needed_dks = list(all_dks)

    readers: dict[str, _RangeShardSource] = {}
    try:
        headers: dict[str, tuple[dict[str, Any], int]] = {}
        local_source_shas: dict[str, str] = {}
        shared_prov: dict[str, str] = {}
        if needed_dks:
            readers, headers, local_source_shas, shared_prov = _open_and_verify_sources(
                needed_dks, lkey, sources, expected_compat_fp=expected_compat_fp,
                hf_token=hf_token, url_resolver=url_resolver, api=api, repo_info_cache=repo_info_cache,
                strict_partial=use_local, allow_inline_full_download=not use_local, readers_out=readers,
                allow_cross_hessian=allow_cross_hessian,
            )
        agreed_prov = verify_participating_sources_provenance(
            lkey, all_dks, sources, headers or None, allow_cross_hessian=allow_cross_hessian,
        )
        return _finish_mix_combined_shard(
            layer_spec, lkey, sources, out_path, mode=mode, pmap=pmap, pair_to_dk=pair_to_dk,
            needed_dks=needed_dks, readers=readers, headers=headers,
            local_source_shas=local_source_shas, shared_prov=shared_prov, agreed_prov=agreed_prov,
            expected_compat_fp=expected_compat_fp, recipe_sha=recipe_sha,
            dense_carrier_dir=dense_carrier_dir, local_info=local_info,
            eff_plan=eff_plan, expert_hashes=expert_hashes, use_local=use_local,
            expected_carrier_sha=expected_carrier_sha, allow_cross_hessian=allow_cross_hessian,
        )
    finally:
        if transfer_stats is not None:
            transfer_stats["bytes_fetched"] = sum(s.bytes_fetched for s in readers.values())
            transfer_stats["http_requests"] = sum(s.http_requests for s in readers.values())


def _finish_mix_combined_shard(
    layer_spec: dict[str, Any],
    lkey: str,
    sources: dict[str, dict[str, Any]],
    out_path: pathlib.Path,
    *,
    mode: str,
    pmap: dict[str, Any],
    pair_to_dk: dict[tuple[int, int], str],
    needed_dks: list[str],
    readers: dict[str, _RangeShardSource],
    headers: dict[str, tuple[dict[str, Any], int]],
    local_source_shas: dict[str, str],
    shared_prov: dict[str, str],
    agreed_prov: dict[str, str],
    expected_compat_fp: str,
    recipe_sha: str,
    dense_carrier_dir: pathlib.Path | None,
    local_info: LocalCheckpointInfo | None,
    eff_plan: LayerReadPlan | None,
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None,
    use_local: bool,
    expected_carrier_sha: str | None = None,
    allow_cross_hessian: bool = False,
) -> dict[str, Any]:
    local_hdr: dict[str, Any] | None = None
    local_layouts: dict[str, Any] = {}

    allow_dense = (dense_carrier_dir is not None) or use_local
    if needed_dks:
        ref_dk: str | None = needed_dks[0]
        ref_hdr: dict[str, Any] | None = headers[ref_dk][0]
        ref_meta = dict(ref_hdr.get("__metadata__", {}) or {})
        ref_su_aliases = json.loads(ref_meta.get("signs_alias_json", "{}"))
        role_to_pfx = _map_unique_4d_roles(ref_hdr, lkey, allow_colocated_dense=allow_dense)
        for dk in needed_dks[1:]:
            d_roles = _map_unique_4d_roles(headers[dk][0], lkey, allow_colocated_dense=allow_dense)
            if d_roles != role_to_pfx:
                raise ValueError(
                    f"Layer {lkey}: source {dk!r} projection mapping {d_roles} != reference {role_to_pfx}"
                )
    else:
        assert eff_plan is not None
        ref_dk = None
        local_hdr, _, local_layouts, _ = read_local_projection_layouts(eff_plan.local_shard_path, lkey)
        ref_hdr = local_hdr
        ref_meta = dict(local_hdr.get("__metadata__", {}) or {})
        ref_su_aliases = json.loads(ref_meta.get("signs_alias_json", "{}"))
        role_to_pfx = {role: pp.proj_prefix for role, pp in eff_plan.projections.items()}
        for pk in (*_PROVENANCE_KEYS, "orig_shapes_json"):
            val = ref_meta.get(pk)
            if val is not None and str(val).strip():
                shared_prov[pk] = str(val).strip()
    for pk in ("encoder_tag", "hessian_fingerprint"):
        if pk in agreed_prov and (pk not in shared_prov or pk == "hessian_fingerprint"):
            shared_prov[pk] = agreed_prov[pk]

    if set(pmap.keys()) != set(role_to_pfx.keys()):
        raise ValueError(
            f"Layer {lkey}: recipe projections {sorted(pmap)} do not match source shard roles {sorted(role_to_pfx)}"
        )

    if local_info is not None:
        if eff_plan is None:
            eff_plan = build_local_layer_read_plan(
                local_info, lkey, layer_spec, sources,
                expected_compat_fp=expected_compat_fp, role_to_pfx=role_to_pfx,
                expert_hashes=expert_hashes, source_headers=headers or None, allow_cross_hessian=allow_cross_hessian,
            )
        if not local_layouts:
            local_hdr, _, local_layouts, _ = read_local_projection_layouts(eff_plan.local_shard_path, lkey)
        if local_hdr is not None:
            verify_local_layer_declared_sources(
                eff_plan.local_shard_path, local_hdr, lkey, sources, expected_compat_fp,
                allow_cross_hessian=allow_cross_hessian,
            )
            if headers:
                verify_local_layer_provenance(
                    eff_plan.local_shard_path, local_hdr, lkey, expected_compat_fp, headers,
                    allow_cross_hessian=allow_cross_hessian,
                )
        local_source_shas["__local_checkpoint__"] = eff_plan.local_shard_sha

    if str(shared_prov.get("hessian_fingerprint") or "").startswith("mixed:"):
        uh_bad = str(shared_prov.get("used_hessian") or "") != "true" or (
            local_hdr is not None
            and str((local_hdr.get("__metadata__") or {}).get("used_hessian") or "") != "true"
        )
        if uh_bad:
            raise ValueError(f"Layer {lkey}: mixed hessian_fingerprint requires used_hessian='true'")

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
        if ref_dk is not None:
            assert ref_hdr is not None
            ref_tw_sh = [int(d) for d in ref_hdr[f"{pfx}.trellis"]["shape"]]
            ref_sr_sh = [int(d) for d in ref_hdr[f"{pfx}.scales"]["shape"]]
            e_dim, n_rt, n_cb = ref_tw_sh[0], ref_tw_sh[1], ref_tw_sh[2]
            n_dim = ref_sr_sh[1]
            if ref_sr_sh[0] != e_dim or n_rt * 32 != n_dim:
                raise ValueError(f"Layer {lkey} {pfx}: inconsistent ref source geometry {ref_tw_sh} vs {ref_sr_sh}")
            su_key = f"{pfx}.signs" if f"{pfx}.signs" in ref_hdr else ref_su_aliases.get(pfx)
            if not su_key or su_key not in ref_hdr:
                raise KeyError(f"Layer {lkey} {pfx}: missing signs in source {ref_dk}")
            ref_su_bytes = readers[ref_dk].read_tensor_bytes(su_key)
            ref_su_shape = list(ref_hdr[su_key]["shape"])
            su_is_aliased = f"{pfx}.signs" not in ref_hdr
        else:
            assert local_hdr is not None
            loc_lay = local_layouts[pfx]
            e_dim, n_rt, n_cb, n_dim = loc_lay.num_experts, loc_lay.n_rt, loc_lay.n_cb, loc_lay.n_dim
            su_key = loc_lay.signs_key
            ref_su_bytes = loc_lay.signs_bytes
            ref_su_shape = list(local_hdr[su_key]["shape"])
            su_is_aliased = f"{pfx}.signs" not in local_hdr

        if layer_e_dim is not None and e_dim != layer_e_dim:
            raise ValueError(f"Layer {lkey} {pfx}: source e_dim={e_dim} != expected {layer_e_dim}")
        layer_e_dim = e_dim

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
                raise ValueError(
                    f"Layer {lkey} {pfx}: source {dk!r} scales shape {d_sr['shape']} != [{e_dim}, {n_dim}]"
                )
            if dk != ref_dk:
                d_aliases = json.loads((dhdr.get("__metadata__", {}) or {}).get("signs_alias_json", "{}"))
                d_su_key = f"{pfx}.signs" if f"{pfx}.signs" in dhdr else d_aliases.get(pfx)
                if not d_su_key or readers[dk].read_tensor_bytes(d_su_key) != ref_su_bytes:
                    raise ValueError(f"Layer {lkey} {pfx}: signs mismatch between sources {ref_dk} and {dk}")

        if eff_plan is not None:
            loc_lay = local_layouts[pfx]
            if loc_lay.signs_bytes != ref_su_bytes:
                raise ValueError(f"Layer {lkey} {pfx}: local checkpoint signs mismatch target sources")
            if (loc_lay.num_experts, loc_lay.n_rt, loc_lay.n_cb, loc_lay.n_dim) != (e_dim, n_rt, n_cb, n_dim):
                raise ValueError(f"Layer {lkey} {pfx}: local checkpoint geometry mismatch target sources")

        if su_is_aliased:
            su_alias_out[pfx] = su_key
        if su_key not in written_su_keys:
            specs.append(TensorWriteSpec(su_key, "U32", ref_su_shape, ref_su_bytes))
            written_su_keys.add(su_key)

        if eff_plan is not None:
            pplan = eff_plan.projections[role]
            tw_loc, sr_loc = _read_local_slices(
                eff_plan.local_shard_path, pplan.local_slices,
                lkey=lkey, pfx=pfx, signs_bytes=ref_su_bytes,
                target_rates=pplan.target_rates, target_codebooks=pplan.target_codebooks,
                sources=sources, pair_to_dk=pair_to_dk, expert_hashes=expert_hashes,
            )
            tw_rem, sr_rem = _fetch_remote_experts(
                lkey, pfx, e_dim, n_rt, n_cb, n_dim, pplan.remote_by_dk,
                sources, headers, readers, max_gap=0, signs_bytes=ref_su_bytes,
                expert_hashes=expert_hashes,
            )
            tw_all = {**tw_loc, **tw_rem}
            sr_all = {**sr_loc, **sr_rem}
            rates = pplan.target_rates
            cbs = pplan.target_codebooks
            is_uniform = (len(set(rates)) == 1 and len(set(cbs)) == 1)
            flat_bytes = b"".join(tw_all[e] for e in range(e_dim))
            sr_bytes = b"".join(sr_all[e] for e in range(e_dim))
            if is_uniform:
                rx2 = rates[0]
                specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [e_dim, n_rt, n_cb, 4 * rx2], flat_bytes))
                specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, n_dim], sr_bytes))
                rate_map_out[pfx] = rx2
                cb_map_out[pfx] = cbs[0]
            else:
                any_ragged = True
                specs.append(TensorWriteSpec(f"{pfx}.trellis_flat", "U32", [len(flat_bytes) // 4], flat_bytes))
                specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, n_dim], sr_bytes))
                u8_specs.append(TensorWriteSpec(f"{pfx}.expert_bpw_x2", "U8", [e_dim], bytes(rates)))
                u8_specs.append(TensorWriteSpec(f"{pfx}.expert_codebook_id", "U8", [e_dim], bytes(cbs)))
        elif isinstance(pspec, str):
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
            rates_b = decode_u8_b64(pspec["expert_bpw_x2_b64"], expected_len=e_dim)
            cbs_b = decode_u8_b64(pspec["expert_codebook_id_b64"], expected_len=e_dim)
            by_dk_experts: dict[str, list[int]] = {}
            for e, (r, cb) in enumerate(zip(rates_b, cbs_b)):
                by_dk_experts.setdefault(pair_to_dk[(r, cb)], []).append(e)
            tw_slices, sr_slices = _fetch_remote_experts(
                lkey, pfx, e_dim, n_rt, n_cb, n_dim, by_dk_experts,
                sources, headers, readers, max_gap=262144, signs_bytes=ref_su_bytes,
                expert_hashes=None,
            )
            flat_bytes = b"".join(tw_slices[e] for e in range(e_dim))
            sr_bytes = b"".join(sr_slices[e] for e in range(e_dim))
            specs.append(TensorWriteSpec(f"{pfx}.trellis_flat", "U32", [len(flat_bytes) // 4], flat_bytes))
            specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, n_dim], sr_bytes))
            u8_specs.append(TensorWriteSpec(f"{pfx}.expert_bpw_x2", "U8", [e_dim], bytes(rates_b)))
            u8_specs.append(TensorWriteSpec(f"{pfx}.expert_codebook_id", "U8", [e_dim], bytes(cbs_b)))

    carrier_dir = eff_plan.local_shard_path.parent if eff_plan is not None else dense_carrier_dir
    carrier_fn = eff_plan.local_shard_path.name if eff_plan is not None else out_path.name
    if carrier_dir is not None:
        _append_dense_carrier_layer(
            carrier_dir, carrier_fn, lkey,
            specs=specs, rate_map_out=rate_map_out, cb_map_out=cb_map_out,
            su_alias_out=su_alias_out, orig_shapes_extra=orig_shapes_extra,
            written_su_keys=written_su_keys, local_source_shas=local_source_shas, ref_hdr=ref_hdr,
            expected_carrier_sha=expected_carrier_sha,
        )
    if eff_plan is not None:
        live_local_sha = _sha256_file(eff_plan.local_shard_path)
        if (
            live_local_sha != eff_plan.local_shard_sha
            or local_source_shas.get("__dense_carrier__") != eff_plan.local_shard_sha
        ):
            raise ValueError(
                f"Layer {lkey}: local checkpoint shard {eff_plan.local_shard_path} changed during assembly "
                f"(live={live_local_sha[:16]} != planned={eff_plan.local_shard_sha[:16]})"
            )

    specs.extend(u8_specs)

    feats = ["lsb_ring", "packed_1bit_u32_signs"]
    if any_ragged:
        feats.append(UTQ_FEATURE_PER_EXPERT)
    has_rate_1p0 = any(int(v) == 2 for v in rate_map_out.values()) or any(
        s.name.endswith(".expert_bpw_x2") and (2 in bytes(s.source))
        for s in u8_specs
    )
    if has_rate_1p0:
        from ..pack.constants import UTQ_FEATURE_RATE_1P0

        feats.append(UTQ_FEATURE_RATE_1P0)
    if any(r >= 13 for r in rate_map_out.values()) or any(
        s.name.endswith(".expert_bpw_x2") and max(bytes(s.source)) >= 13 for s in u8_specs
    ):
        feats.append(UTQ_FEATURE_RATE_HIGH)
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
    if any(s.name.endswith(".trellis") and len(s.shape) == 3 for s in specs):
        out_meta["scope"] = "all"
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
