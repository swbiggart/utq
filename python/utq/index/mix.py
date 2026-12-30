# SPDX-License-Identifier: Apache-2.0
"""Hardened resumable coalesced HTTP Range & local checkpoint mixing (`utq mix`)."""
from __future__ import annotations

import pathlib
import sys
import time
from typing import Any, Callable

from .._core.compat import shard_compat_fingerprint
from .._core.paths import (
    assert_safe_output_dir, assert_safe_output_file, read_safetensors_header,
    require_safe_rel_path, same_dir_path, write_json_atomic,
)
from ..pack import finalize_utq_dir, validate_safe_shard_filename
from ..pack.index_schemas import budget_component_warnings
from ._carrier import (
    _MIX_STATE_FILE, _check_pre_finalize_shards, _copy_aux_shard_file, _copy_dense_carrier_aux_shards,
    _download_whole_layer_shard, _load_mix_state, _local_source_live_sha, _resolve_joint_carrier_plan,
    _resolve_joint_carrier_shas, _verify_finalized_mix_shas,
)
from ._rate_compat import (
    validate_recipe_doc_compat as validate_recipe_doc,
    verify_shard_compat as verify_utq_safetensors,
)
from ._helpers import (
    _HEX64_RX, _actual_disk_name, _check_all_layer_metadata_consistency, _collect_prior_owned_shas,
    _contained_shard_path, _needed_sources_for_layer, _plan_unique_layer_destinations, _recipe_canonical_sha,
    _resolve_required_overlay_base_sha, _sha256_file, _validate_no_source_output_overlap,
    _verify_base_dir_identity, _verify_whole_layer_shard,
)
from ._local_base import LocalCheckpointInfo, inspect_local_checkpoint, validate_local_config_matches_sources
from ._local_finalize import (
    assert_disjoint_local_and_output, link_or_copy_file_atomic, stage_and_finalize_local_complete,
)
from ._joint_schema import assert_recipe_executable_for_mix
from ._local_reuse import (
    LayerReadPlan, build_local_layer_read_plan, load_expert_hash_sidecar, read_local_projection_layouts,
)
from ._mix_shard import _mix_combined_shard  # noqa: F401
from ._progress import MixHorizonTUI
from ._sanitize import _sanitize_recipe_for_hf
from .range_io import RemoteShardChangedError, close_thread_keepalive_conns


def _build_all_local_plans(
    local_info: LocalCheckpointInfo,
    layers: dict[str, dict[str, Any]],
    sources: dict[str, dict[str, Any]],
    compat_fp: str,
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None,
    allow_cross_hessian: bool = False,
) -> dict[str, LayerReadPlan]:
    plans: dict[str, LayerReadPlan] = {}
    for lkey in sorted(layers, key=lambda x: int(x) if x.isdigit() else 0):
        lpath = local_info.routed_layer_shards[lkey]
        _, _, layouts, _ = read_local_projection_layouts(lpath, lkey)
        role_to_pfx: dict[str, str] = {}
        for pfx in sorted(layouts):
            role = pfx.rsplit(".", 1)[-1]
            if role in role_to_pfx:
                raise ValueError(f"Layer {lkey}: duplicate local projection role {role!r}")
            role_to_pfx[role] = pfx
        plans[lkey] = build_local_layer_read_plan(
            local_info, lkey, layers[lkey], sources,
            expected_compat_fp=compat_fp, role_to_pfx=role_to_pfx,
            expert_hashes=expert_hashes, source_headers=None, allow_cross_hessian=allow_cross_hessian,
        )
    return plans


def _summarize_local_plans(
    local_info: LocalCheckpointInfo,
    plans: dict[str, LayerReadPlan],
) -> dict[str, Any]:
    local_dense = sum(p.local_dense_bytes for p in plans.values())
    local_exp = sum(p.local_expert_bytes for p in plans.values())
    remote_delta = sum(p.remote_delta_bytes for p in plans.values())
    reused_exp = sum(p.reused_experts for p in plans.values())
    changed_exp = sum(p.changed_experts for p in plans.values())
    unproven_exp = sum(p.unproven_experts for p in plans.values())
    wl_links = sum(1 for p in plans.values() if p.whole_layer_hardlink)
    return {
        "local_shared_bytes": local_info.local_shared_bytes,
        "local_dense_bytes": local_dense,
        "local_expert_bytes": local_exp,
        "local_reused_bytes": local_info.local_shared_bytes + local_dense + local_exp,
        "planned_remote_delta_bytes": remote_delta,
        "remote_delta_bytes": remote_delta,
        "reused_experts": reused_exp,
        "changed_experts": changed_exp,
        "unproven_experts": unproven_exp,
        "planned_whole_layer_hardlinks": wl_links,
        "whole_layer_hardlinks": wl_links,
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
    expected_carrier_sha: str | None = None,
    local_shard_sha: str | None = None,
    whole_layer_hardlink: bool = False,
    allow_cross_hessian: bool = False,
) -> tuple[bool, dict[str, Any] | None, str | None, dict[str, str]]:
    if not dst_p.is_file():
        return False, None, None, {}
    try:
        actual_sha = _sha256_file(dst_p)
        if whole_layer_hardlink and local_shard_sha is not None and str(lspec["mode"]) == "whole_layer":
            dk = str(lspec["source"])
            decl_sha = str(sources[dk]["shards"][lkey].get("sha256") or "").lower()
            if not decl_sha or actual_sha != local_shard_sha or actual_sha != decl_sha:
                return False, None, None, {}
            verify_utq_safetensors(dst_p, strict_utq=True, strict_align=True)
            meta = _verify_whole_layer_shard(dst_p, lkey, sources[dk], compat_fp, precomputed_sha=actual_sha)
            return True, meta, actual_sha, {"__local_checkpoint__": local_shard_sha}

        if str(lspec["mode"]) == "whole_layer" and dense_carrier_dir is None and local_shard_sha is None:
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
        if not allow_cross_hessian and state_entry.get("allow_cross_hessian") is True:
            return False, None, None, {}
        saved_loc = state_entry.get("local_source_shas")
        if not isinstance(saved_loc, dict):
            saved_loc = {}
        live_loc: dict[str, str] = {}
        if local_shard_sha is not None:
            if (
                state_entry.get("provenance_verified") is not True
                or saved_loc.get("__local_checkpoint__") != local_shard_sha
                or saved_loc.get("__dense_carrier__") != local_shard_sha
            ):
                return False, None, None, {}
            live_loc["__local_checkpoint__"] = local_shard_sha
            live_loc["__dense_carrier__"] = local_shard_sha
        elif "__local_checkpoint__" in saved_loc:
            return False, None, None, {}
        if dense_carrier_dir is not None:
            c_path = require_safe_rel_path(dense_carrier_dir, dst_p.name, f"dense_carrier:L{lkey}")
            if not c_path.is_file():
                return False, None, None, {}
            live_c_sha = _sha256_file(c_path)
            if (expected_carrier_sha is not None and live_c_sha != expected_carrier_sha) or saved_loc.get("__dense_carrier__") != live_c_sha:
                return False, None, None, {}
            live_loc["__dense_carrier__"] = live_c_sha
        elif "__dense_carrier__" in saved_loc and local_shard_sha is None:
            return False, None, None, {}
        for dk in _needed_sources_for_layer(lspec, sources, lkey):
            if str(sources[dk].get("source_kind")) == "local":
                live_sha = _local_source_live_sha(sources[dk], lkey)
                decl_sha = sources[dk]["shards"][lkey].get("sha256")
                if decl_sha:
                    if live_sha != str(decl_sha):
                        return False, None, None, {}
                elif dk in saved_loc and live_sha != saved_loc[dk]:
                    return False, None, None, {}
                elif dk not in saved_loc and local_shard_sha is None:
                    return False, None, None, {}
                if live_sha is not None and (dk in saved_loc or local_shard_sha is None):
                    live_loc[dk] = live_sha
        verify_utq_safetensors(dst_p, strict_utq=True, strict_align=True)
        if shard_compat_fingerprint(dst_p) != compat_fp:
            return False, None, None, {}
        hdr, _, _ = read_safetensors_header(dst_p)
        meta = hdr.get("__metadata__", {}) or {}
        if str(meta.get("mix_recipe_sha256") or "") != recipe_sha:
            return False, None, None, {}
        if not allow_cross_hessian and str(meta.get("hessian_fingerprint") or "").startswith("mixed:"):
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
    local_checkpoint_dir: str | pathlib.Path | None = None,
    expert_hashes_path: str | pathlib.Path | None = None,
    no_tui: bool = False,
    quiet: bool = False,
    tui: MixHorizonTUI | None = None,
    progress_stream: Any = None,
    progress_jsonl: pathlib.Path | str | None = None,
    allow_cross_hessian: bool = False,
) -> dict[str, Any]:
    """Assemble a verified UTQ checkpoint (overlay, or complete via `--local-checkpoint`) from `utq.recipe.v1`."""
    if isinstance(recipe_or_path, dict):
        recipe = dict(recipe_or_path)
    else:
        import json

        recipe = json.loads(pathlib.Path(recipe_or_path).expanduser().read_text(encoding="utf-8"))
    validate_recipe_doc(recipe, allow_local=allow_local, allow_redacted=False)
    assert_recipe_executable_for_mix(recipe)
    recipe_sha = _recipe_canonical_sha(recipe)
    compat_fp = str(recipe["compat_fingerprint"])
    sources = recipe["sources"]
    layers = recipe["layers"]
    eff_base_dir = pathlib.Path(base_dir).expanduser() if base_dir is not None else None
    eff_carrier_dir = (
        pathlib.Path(dense_carrier_dir).expanduser().resolve() if dense_carrier_dir is not None else None
    )

    if local_checkpoint_dir is not None:
        jp = recipe.get("joint_plan")
        if isinstance(jp, dict) and (jp.get("has_explicit_dense") or jp.get("embed") is not None or jp.get("lm_head") is not None):
            raise ValueError("local_checkpoint_dir cannot be combined with joint_plan recipes containing explicit dense/embed/lm_head donors.")
        if dense_carrier_dir is not None:
            raise ValueError("Cannot combine local_checkpoint_dir with dense_carrier_dir")
        if base_dir is not None:
            raise ValueError("Cannot combine local_checkpoint_dir with base_dir")
        if not finalize:
            raise ValueError("local_checkpoint_dir requires finalize=True (packaging_mode='complete')")
    elif expert_hashes_path is not None:
        raise ValueError("expert_hashes_path requires local_checkpoint_dir")

    expert_hashes = None
    if expert_hashes_path is not None:
        pinned_eh = recipe.get("expert_hashes_sha256")
        if not isinstance(pinned_eh, str) or not _HEX64_RX.fullmatch(pinned_eh):
            raise ValueError(
                "Refusing unpinned --expert-hashes: recipe is missing a lowercase 64-hex expert_hashes_sha256 digest"
            )
        expert_hashes = load_expert_hash_sidecar(expert_hashes_path, expected_sha256=pinned_eh)

    raw_odir = pathlib.Path(out_dir).expanduser()
    local_info: LocalCheckpointInfo | None = None
    local_plans: dict[str, LayerReadPlan] = {}
    local_stats: dict[str, Any] = {}
    exp_ov_sha: str | None = None
    if local_checkpoint_dir is not None:
        exp_ov_sha = _resolve_required_overlay_base_sha(
            recipe, base_dir=None, base_manifest_sha256=base_manifest_sha256
        )
        local_info = inspect_local_checkpoint(
            local_checkpoint_dir,
            expected_compat_fp=compat_fp,
            expected_overlay_base_sha=exp_ov_sha,
            expected_layers=set(layers.keys()),
            verify_hashes=True,
            require_base_sha=True,
        )
        validate_local_config_matches_sources(local_info, sources)
        assert_disjoint_local_and_output(local_info.root, raw_odir)
        local_plans = _build_all_local_plans(local_info, layers, sources, compat_fp, expert_hashes, allow_cross_hessian)
        local_stats = _summarize_local_plans(local_info, local_plans)
        dest_by_layer = {
            lk: validate_safe_shard_filename(local_info.routed_layer_shards[lk].name, f"local_layer_shards[{lk}]")
            for lk in layers
        }
        eff_base_msha: str | None = local_info.base_manifest_sha256
    else:
        dest_by_layer = _plan_unique_layer_destinations(layers, sources)
        eff_base_msha = (
            _resolve_required_overlay_base_sha(
                recipe, base_dir=eff_base_dir, base_manifest_sha256=base_manifest_sha256
            )
            if finalize
            else None
        )

    sel_comps = recipe.get("selected_components") or {}
    ov_warns = budget_component_warnings(recipe)
    rec_warns = [str(w) for w in (recipe.get("warnings") or []) if isinstance(w, str) and w]
    if local_info is not None:
        warnings = [w for w in rec_warns if w not in ov_warns]
    else:
        warnings = list(dict.fromkeys([*ov_warns, *rec_warns]))
    if dry_run:
        dry_out: dict[str, Any] = {
            "ok": True, "dry_run": True, "out_dir": str(raw_odir),
            "packaging_mode": "complete" if local_info is not None else "overlay",
            "num_layers": len(layers),
            "weights_gib": recipe.get("weights_gib"),
            "estimated_resident_gib": recipe.get("estimated_resident_gib"),
            "avg_quant_bpw": recipe.get("avg_quant_bpw"),
        }
        if "budget_scope" in recipe:
            dry_out["budget_scope"] = recipe["budget_scope"]
        if isinstance(recipe.get("joint_plan"), dict):
            dry_out["joint_plan"] = recipe["joint_plan"]
        if local_stats:
            dry_out.update(local_stats)
        if sel_comps:
            dry_out["selected_components"] = sel_comps
        if warnings:
            dry_out["warnings"] = warnings
        return dry_out

    odir = assert_safe_output_dir(raw_odir, "mix_from_recipe").resolve()
    _validate_no_source_output_overlap(odir, sources, base_dir=eff_base_dir)
    if local_info is not None:
        assert_disjoint_local_and_output(local_info.root, odir)
    if eff_carrier_dir is not None and same_dir_path(odir, eff_carrier_dir):
        raise ValueError(f"Output directory {odir} must not equal dense_carrier_dir {eff_carrier_dir}")
    joint_carriers, joint_aux = _resolve_joint_carrier_plan(recipe, odir=odir, allow_local=allow_local) if local_info is None else ({}, [])
    joint_carrier_shas = _resolve_joint_carrier_shas(recipe) if local_info is None else {}

    mix_state = _load_mix_state(odir)
    prior_owned_shas = _collect_prior_owned_shas(mix_state)
    rec_state = mix_state.setdefault(recipe_sha, {}) if not force else {}
    if force:
        mix_state[recipe_sha] = rec_state

    bytes_fetched = http_requests = skipped_verified = mixed_layers = 0
    actual_wl_hardlinks = actual_wl_copies = 0
    expected_filenames: set[str] = set()
    expected_shas: dict[str, str] = {}
    layer_metas: list[tuple[str, dict[str, Any]]] = []
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] = {}
    sorted_lkeys = sorted(layers, key=lambda x: int(x) if x.isdigit() else 0)
    own_tui = tui is None
    active_tui = tui or MixHorizonTUI(
        title=str(recipe.get("base_model") or "utq"),
        subtitle=f"{float(recipe.get('avg_quant_bpw') or 0.0):.2f} bpw",
        layer_keys=sorted_lkeys,
        include_aux=bool(joint_aux or eff_carrier_dir is not None),
        include_finalize=bool(finalize),
        stream=progress_stream,
        no_tui=no_tui,
        quiet=quiet,
        progress_jsonl=progress_jsonl,
    )
    ok_exit = False
    try:
        active_tui.start_assemble(len(sorted_lkeys))
        try:
            for lkey in sorted_lkeys:
                lspec = layers[lkey]
                mode = str(lspec["mode"])
                lplan = local_plans.get(lkey)
                layer_carrier = joint_carriers.get(lkey, eff_carrier_dir)
                dst_p = _contained_shard_path(odir, dest_by_layer[lkey], f"layers[{lkey}]")
                expected_filenames.add(dst_p.name)

                if not force:
                    prev_state = rec_state.get(lkey)
                    matched, prev_meta, reused_sha, reused_loc = _shard_matches_recipe_layer(
                        dst_p, lkey, lspec, sources, recipe_sha, compat_fp, prev_state,
                        dense_carrier_dir=layer_carrier,
                        expected_carrier_sha=joint_carrier_shas.get(lkey),
                        local_shard_sha=lplan.local_shard_sha if lplan is not None else None,
                        whole_layer_hardlink=bool(lplan and lplan.whole_layer_hardlink),
                        allow_cross_hessian=allow_cross_hessian,
                    )
                    if matched and prev_meta is not None and reused_sha is not None:
                        disk_fn = _actual_disk_name(odir, dst_p)
                        layer_metas.append((disk_fn, prev_meta))
                        expected_shas[dst_p.name] = reused_sha
                        keep_xh = isinstance(prev_state, dict) and prev_state.get("allow_cross_hessian") is True
                        rec_state[lkey] = {
                            "filename": disk_fn, "sha256": reused_sha,
                            "source": str(lspec["source"]) if mode == "whole_layer" else mode,
                            "local_source_shas": reused_loc,
                            **({"provenance_verified": True} if lplan is not None else {}),
                            **({"allow_cross_hessian": True} if keep_xh else {}),
                        }
                        skipped_verified += 1
                        active_tui.layer_done(lkey, mode=mode, bytes_fetched=bytes_fetched, resumed=True)
                        continue

                t_l0 = time.monotonic()
                active_tui.layer_start(lkey, mode=mode)
                local_shas: dict[str, str] = {}
                if lplan is not None and lplan.whole_layer_hardlink:
                    dk = str(lspec["source"])
                    verify_utq_safetensors(lplan.local_shard_path, strict_utq=True, strict_align=True)
                    wmeta = _verify_whole_layer_shard(
                        lplan.local_shard_path, lkey, sources[dk], compat_fp, precomputed_sha=lplan.local_shard_sha
                    )
                    link_kind = link_or_copy_file_atomic(lplan.local_shard_path, dst_p, out_root=odir)
                    sha_now = _sha256_file(dst_p)
                    if sha_now != lplan.local_shard_sha:
                        raise ValueError(
                            f"Layer {lkey}: local checkpoint shard changed during hardlink "
                            f"({sha_now[:16]} != {lplan.local_shard_sha[:16]})"
                        )
                    if link_kind == "hardlink":
                        actual_wl_hardlinks += 1
                    else:
                        actual_wl_copies += 1
                    local_shas = {"__local_checkpoint__": sha_now}
                    layer_metas.append((dst_p.name, wmeta))
                elif mode == "whole_layer" and layer_carrier is None and lplan is None:
                    dk = str(lspec["source"])
                    sha_now, wmeta, bf, hr = _download_whole_layer_shard(
                        sources[dk], lkey, dst_p, odir, compat_fp=compat_fp,
                        hf_token=hf_token, url_resolver=url_resolver,
                        api=_api, repo_info_cache=repo_info_cache,
                    )
                    bytes_fetched += bf
                    http_requests += hr
                    layer_metas.append((dst_p.name, wmeta))
                else:
                    eff_lspec = lspec
                    if mode == "whole_layer" and (layer_carrier is not None or lplan is not None):
                        dk_wl = str(lspec["source"])
                        roles_wl = (
                            sorted(lplan.projections)
                            if lplan is not None
                            else (
                                sources[dk_wl]["shards"][lkey].get("projection_roles")
                                or ["down_proj", "gate_proj", "up_proj"]
                            )
                        )
                        eff_lspec = {"mode": "per_projection", "projections": {r: dk_wl for r in roles_wl}}
                    for _shard_try in range(2):
                        tstats: dict[str, int] = {}
                        try:
                            st = _mix_combined_shard(
                                eff_lspec, lkey, sources, dst_p, expected_compat_fp=compat_fp,
                                recipe_sha=recipe_sha, hf_token=hf_token, url_resolver=url_resolver,
                                api=_api, repo_info_cache=repo_info_cache,
                                dense_carrier_dir=layer_carrier,
                                local_info=local_info, local_plan=lplan, expert_hashes=expert_hashes,
                                expected_carrier_sha=joint_carrier_shas.get(lkey),
                                transfer_stats=tstats,
                                allow_cross_hessian=allow_cross_hessian,
                            )
                            break
                        except RemoteShardChangedError:
                            bytes_fetched += tstats.get("bytes_fetched", 0)
                            http_requests += tstats.get("http_requests", 0)
                            if _shard_try == 1:
                                raise
                    sha_now = _sha256_file(dst_p)
                    local_shas = dict(st["local_source_shas"])
                    bytes_fetched += int(st["bytes_fetched"])
                    http_requests += int(st["http_requests"])
                    layer_metas.append((dst_p.name, st["meta"]))

                disk_fn = _actual_disk_name(odir, dst_p)
                expected_shas[dst_p.name] = sha_now
                rec_state[lkey] = {
                    "filename": disk_fn, "sha256": sha_now,
                    "source": str(lspec["source"]) if mode == "whole_layer" else mode,
                    "local_source_shas": local_shas,
                    **({"provenance_verified": True} if lplan is not None else {}),
                    **({"allow_cross_hessian": True} if allow_cross_hessian else {}),
                }
                write_json_atomic(odir / _MIX_STATE_FILE, mix_state)
                mixed_layers += 1
                active_tui.layer_done(lkey, mode=mode, bytes_fetched=bytes_fetched, elapsed_s=time.monotonic() - t_l0)
        finally:
            close_thread_keepalive_conns()
        active_tui.finish_assemble(f"{mixed_layers} mixed, {skipped_verified} resumed")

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
                if not quiet:
                    print(f"utq: pruned stale mixed shard {stale_name}", file=sys.stderr)
        for ep in expected_paths:
            if not ep.is_file():
                raise RuntimeError(f"Expected mixed shard missing on disk after prune: {ep}")
        write_json_atomic(odir / _MIX_STATE_FILE, {recipe_sha: rec_state})

        exp_lids = sorted(int(k) for k in layers) if all(k.isdigit() for k in layers) else None
        if local_info is not None:
            assert exp_ov_sha is not None
            active_tui.start_finalize()
            fin_res = stage_and_finalize_local_complete(
                local_info, odir, recipe=recipe, recipe_sha=recipe_sha, compat_fp=compat_fp,
                overlay_base_sha=exp_ov_sha,
                expected_filenames=expected_filenames, expected_shas=expected_shas, expected_layer_ids=exp_lids,
            )
            active_tui.finish_summary(recipe, finalized=True)
            ok_exit = True
            out: dict[str, Any] = {
                "ok": True, "out_dir": str(odir), "packaging_mode": "complete",
                "mixed_layers": mixed_layers, "skipped_verified": skipped_verified,
                "bytes_fetched": bytes_fetched, "http_requests": http_requests,
                **local_stats,
                "whole_layer_hardlinks": actual_wl_hardlinks,
                "whole_layer_copies": actual_wl_copies,
                **fin_res,
            }
            if "budget_scope" in recipe:
                out["budget_scope"] = recipe["budget_scope"]
            if sel_comps:
                out["selected_components"] = sel_comps
            if warnings:
                out["warnings"] = warnings
            return out

        if joint_aux:
            active_tui.start_aux(len(joint_aux))
            for idx_a, (aux_name, aux_src, exp_sz, exp_sha) in enumerate(joint_aux, 1):
                _copy_aux_shard_file(
                    aux_src, aux_name, odir, expected_filenames=expected_filenames,
                    expected_paths=expected_paths, expected_shas=expected_shas,
                    expected_size_bytes=exp_sz, expected_sha256=exp_sha,
                )
                active_tui.aux_done(idx_a, aux_name)
            active_tui.finish_aux(f"{len(joint_aux)} shards")
        elif eff_carrier_dir is not None:
            active_tui.start_aux(2)
            _copy_dense_carrier_aux_shards(
                eff_carrier_dir, odir, expected_filenames=expected_filenames,
                expected_paths=expected_paths, expected_shas=expected_shas,
            )
            active_tui.finish_aux("carrier aux")

        bmsha = eff_base_msha or (str(recipe["base_manifest_sha256"]) if recipe.get("base_manifest_sha256") else None)
        clean_recipe = _sanitize_recipe_for_hf(recipe, base_manifest_sha=bmsha, include_overlay_warnings=bool(finalize))
        pkg_recipe_sha = str(clean_recipe["recipe_sha256"])
        write_json_atomic(odir / "utq_recipe.json", clean_recipe)
        if finalize:
            assert eff_base_msha is not None
            active_tui.start_finalize()
            _check_pre_finalize_shards(odir, expected_filenames, expected_paths)
            base_rev = str(clean_recipe.get("base_revision") or f"utq-compat:{compat_fp[:16]}")
            extra_cfg: dict[str, Any] = {
                "base_model": str(clean_recipe.get("base_model") or ""), "compat_fingerprint": compat_fp,
                "recipe_sha256": pkg_recipe_sha, "base_manifest_sha256": eff_base_msha,
            }
            if recipe_sha != pkg_recipe_sha:
                extra_cfg["input_recipe_sha256"] = recipe_sha
            finalize_utq_dir(
                odir, model_dir=eff_base_dir, base_revision=base_rev,
                expected_layers=exp_lids, extra_config=extra_cfg,
            )
            _verify_finalized_mix_shas(odir, expected_shas)
        active_tui.finish_summary(recipe, finalized=bool(finalize))
        ok_exit = True
    finally:
        if own_tui:
            active_tui.close(ok=ok_exit)

    out = {
        "ok": True, "out_dir": str(odir), "packaging_mode": "overlay",
        "mixed_layers": mixed_layers, "skipped_verified": skipped_verified,
        "bytes_fetched": bytes_fetched, "http_requests": http_requests,
    }
    if "budget_scope" in recipe:
        out["budget_scope"] = recipe["budget_scope"]
    if sel_comps:
        out["selected_components"] = sel_comps
    if warnings:
        out["warnings"] = warnings
    return out
