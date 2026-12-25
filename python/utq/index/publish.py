# SPDX-License-Identifier: Apache-2.0
"""Safe, privacy-checked Hugging Face Hub publishing for `utq.recipe.v1` (zero-upload copy or 1-shard push)."""
from __future__ import annotations

import inspect
import json
import os
import pathlib
import tempfile
from typing import Any, Callable

from .._core.compat import check_sources_compatible, shard_compat_fingerprint_from_header
from ..pack.index_schemas import budget_component_warnings
from ..pack import (
    is_valid_hf_repo_id, validate_recipe_doc, verify_utq_safetensors, verify_utq_safetensors_header,
)
from ._helpers import (
    _check_all_layer_metadata_consistency, _collect_shard_metadata, _contained_shard_path,
    _extract_source_proj_cb_rate, _map_unique_4d_roles, _needed_sources_for_layer,
    _plan_unique_layer_destinations, _resolve_required_overlay_base_sha, _sha256_file,
    _verify_base_dir_identity, _verify_declared_wfp, _verify_remote_shard_pin,
    _verify_shard_tensor_layer_binding, _verify_source_provenance_symmetric,
    _verify_whole_layer_shard, _write_config_and_index,
)
from ._sanitize import _sanitize_component_entry, _sanitize_recipe_for_hf  # noqa: F401
from .mix import _mix_combined_shard
from .range_io import _open_source_shard


def _is_repo_not_found_error(exc: Exception) -> bool:
    if type(exc).__name__ != "RepositoryNotFoundError":
        return False
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    return status is not None and int(status) == 404


def _assert_repo_visibility_safe(
    api: Any,
    repo_id: str,
    *,
    want_private: bool,
    must_exist: bool = False,
) -> None:
    """Fail closed if `want_private=True` and visibility cannot be confirmed strictly private."""
    if not want_private:
        return
    if not hasattr(api, "repo_info"):
        raise RuntimeError(
            f"Refusing to publish private UTQ recipe to {repo_id!r}: API client lacks repo_info() visibility check"
        )
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model")
    except Exception as exc:
        if not must_exist and _is_repo_not_found_error(exc):
            return
        raise RuntimeError(
            f"Refusing to publish private UTQ recipe to {repo_id!r}: failed to verify repo visibility ({exc})"
        ) from exc
    priv = getattr(info, "private", None) if info is not None else None
    if priv is False:
        raise ValueError(
            f"Refusing to publish private UTQ recipe to existing PUBLIC repo {repo_id!r}; "
            "pass --public explicitly or target a new/private repo."
        )
    if priv is not True:
        raise ValueError(
            f"Refusing to publish private UTQ recipe to {repo_id!r}: could not confirm private visibility "
            f"(got private={priv!r})."
        )


def _build_overlay_manifest_from_remote_headers(
    recipe: dict[str, Any],
    *,
    api: Any,
    base_model: str,
    base_revision: str,
    base_manifest_sha: str,
    pub_recipe_sha: str,
    base_dir: str | pathlib.Path | None,
    hf_token: str | None,
    url_resolver: Callable[[str, str, str], str] | None,
) -> tuple[bytes, bytes]:
    """Strictly verify remote safetensors headers & Hub SHA pins and build finalized config & index JSON."""
    sources = recipe["sources"]
    layers = recipe["layers"]
    compat_fp = str(recipe["compat_fingerprint"])
    tensors_cfg: dict[str, Any] = {}
    weight_map: dict[str, str] = {}
    shard_sha_map: dict[str, str] = {}
    total_size = 0
    layer_metas: list[tuple[str, dict[str, Any]]] = []
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] = {}

    for lkey in sorted(layers, key=lambda x: int(x) if x.isdigit() else 0):
        dk = str(layers[lkey]["source"])
        d = sources[dk]
        sinfo = d["shards"][lkey]
        fn = str(sinfo["filename"])
        exp_sz = int(sinfo["size_bytes"])
        total_size += exp_sz
        src = _open_source_shard(d, fn, hf_token=hf_token, url_resolver=url_resolver)
        hdr, dstart = src.header()
        verify_utq_safetensors_header(
            hdr, dstart, exp_sz, name=f"{dk}:{fn}", strict_utq=True, strict_align=False
        )
        verified_sha = _verify_remote_shard_pin(
            d, lkey, src, api=api, repo_info_cache=repo_info_cache,
            hf_token=hf_token, url_resolver=url_resolver, require_sha=True,
        )
        if verified_sha:
            shard_sha_map[fn] = verified_sha

        lbl = f"source:{dk}:L{lkey}"
        actual_fp = shard_compat_fingerprint_from_header(hdr, ctx=lbl)
        if actual_fp != compat_fp:
            raise ValueError(
                f"Layer {lkey}: remote source {dk!r} compat_fingerprint mismatch "
                f"(actual={actual_fp}, expected={compat_fp})"
            )
        meta = hdr.get("__metadata__", {}) or {}
        check_sources_compatible([(lbl, meta)], require_weight_fp=True, require_same_layer=True)
        _verify_shard_tensor_layer_binding(hdr, lkey, meta, lbl)
        _verify_declared_wfp(sinfo, meta, lbl)
        layer_metas.append((f"{dk}:{fn}", meta))

        cb_map = json.loads(meta.get("codebook_map_json", "{}"))
        su_al = json.loads(meta.get("signs_alias_json", "{}"))
        orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
        exp_rx2, exp_cb = int(d["bpw_x2"]), int(d["codebook_id"])
        for k in sorted(hdr):
            if k == "__metadata__":
                continue
            if k.endswith(".trellis_flat"):
                raise ValueError(
                    f"Layer {lkey} {k}: zero-upload whole-layer publish requires uniform v1 shards (found .trellis_flat)"
                )
            weight_map[k] = fn
            if k.endswith(".trellis"):
                pfx = k[: -len(".trellis")]
                sh = [int(x) for x in hdr[k]["shape"]]
                if len(sh) == 4:
                    rx2, cb_id = _extract_source_proj_cb_rate(hdr, pfx)
                    if rx2 != exp_rx2 or cb_id != exp_cb:
                        raise ValueError(
                            f"Layer {lkey} {k}: remote header ({rx2}, {cb_id}) != declared source ({exp_rx2}, {exp_cb})"
                        )
                    entry: dict[str, Any] = {
                        "kind": "moe",
                        "shape": [sh[0], sh[1] * 32, sh[2] * 8],
                        "bpw_x2": rx2,
                        "codebook_id": cb_id,
                        "shard": fn,
                    }
                else:
                    rx2 = sh[-1] // 4
                    cb_id = int(cb_map.get(pfx, meta.get("codebook_id", exp_cb)))
                    entry = {
                        "kind": "dense",
                        "shape": [sh[0] * 32, sh[1] * 8],
                        "bpw_x2": rx2,
                        "codebook_id": cb_id,
                        "shard": fn,
                    }
                if pfx in orig_shapes:
                    entry["orig_shape"] = orig_shapes[pfx]
                if pfx in su_al:
                    entry["signs_alias"] = su_al[pfx]
                tensors_cfg[pfx] = entry

    _check_all_layer_metadata_consistency(layer_metas)
    if base_dir is not None:
        _verify_base_dir_identity(base_dir, layer_metas)

    cfg = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": 1,
        "min_reader_version": 1,
        "required_features": ["lsb_ring", "packed_1bit_u32_signs"],
        "packaging_mode": "overlay",
        "base_model": base_model,
        "base_revision": base_revision,
        "base_manifest_sha256": base_manifest_sha,
        "compat_fingerprint": compat_fp,
        "recipe_sha256": pub_recipe_sha,
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "tile_shape": "32x8",
        "hadamard_block": 128,
        "rot_out": False,
        "tail_bite": True,
        "signs_dtype": "packed_1bit_u32",
        "scale_factor": 128.0,
        "tensors": tensors_cfg,
        "shard_sha256": shard_sha_map,
    }
    index_obj = {
        "metadata": {
            "total_size": total_size,
            "packaging_mode": "overlay",
            "utq_quantized_shards_only": True,
        },
        "weight_map": weight_map,
    }
    return (
        (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        (json.dumps(index_obj, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


def _preflight_streaming_headers(
    recipe: dict[str, Any],
    *,
    api: Any,
    base_dir: str | pathlib.Path | None,
    hf_token: str | None,
    url_resolver: Callable[[str, str, str], str] | None,
    base_cache: dict[str, Any] | None = None,
) -> dict[tuple[str, str], str]:
    """Validate every participating source BEFORE create_repo; returns preflight-pinned local shard SHA-256 map."""
    sources = recipe["sources"]
    layers = recipe["layers"]
    compat_fp = str(recipe["compat_fingerprint"])
    layer_metas: list[tuple[str, dict[str, Any]]] = []
    pinned_local_shas: dict[tuple[str, str], str] = {}
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] = {}

    for lkey in sorted(layers, key=lambda x: int(x) if x.isdigit() else 0):
        lspec = layers[lkey]
        dks = _needed_sources_for_layer(lspec, sources, lkey)
        readers: dict[str, Any] = {}
        headers: dict[str, tuple[dict[str, Any], int]] = {}
        for dk in dks:
            d = sources[dk]
            sinfo = d["shards"][lkey]
            fn = str(sinfo["filename"])
            src = _open_source_shard(d, fn, hf_token=hf_token, url_resolver=url_resolver)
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
                pinned_local_shas[(lkey, dk)] = actual_sha
            hdr, dstart = src.header()
            verify_utq_safetensors_header(
                hdr, dstart, int(sinfo["size_bytes"]), name=f"{dk}:{fn}", strict_utq=True, strict_align=False
            )
            _verify_remote_shard_pin(
                d, lkey, src, api=api, repo_info_cache=repo_info_cache,
                hf_token=hf_token, url_resolver=url_resolver,
            )
            readers[dk] = src
            headers[dk] = (hdr, dstart)

        shared_prov = _verify_source_provenance_symmetric(lkey, dks, headers, compat_fp, sources=sources)
        layer_metas.append((f"L{lkey}", shared_prov))

        if str(lspec["mode"]) == "whole_layer":
            dk0 = dks[0]
            hdr0 = headers[dk0][0]
            exp_rx2, exp_cb = int(sources[dk0]["bpw_x2"]), int(sources[dk0]["codebook_id"])
            for k in sorted(hdr0):
                if k == "__metadata__":
                    continue
                if k.endswith(".trellis_flat"):
                    raise ValueError(f"Layer {lkey} {k}: whole-layer source shard must be uniform utq.v1")
                if k.endswith(".trellis") and len(hdr0[k].get("shape", ())) == 4:
                    rx2, cb = _extract_source_proj_cb_rate(hdr0, k[: -len(".trellis")])
                    if rx2 != exp_rx2 or cb != exp_cb:
                        raise ValueError(f"Layer {lkey} {k}: source {dk0!r} header ({rx2}, {cb}) != declared")
        else:
            ref_dk = dks[0]
            ref_hdr = headers[ref_dk][0]
            role_to_pfx = _map_unique_4d_roles(ref_hdr, lkey)
            for dk in dks[1:]:
                if _map_unique_4d_roles(headers[dk][0], lkey) != role_to_pfx:
                    raise ValueError(f"Layer {lkey}: source {dk!r} projection mapping mismatches reference")
            if set(lspec["projections"].keys()) != set(role_to_pfx.keys()):
                raise ValueError(f"Layer {lkey}: recipe projections do not match source shard roles")
            layer_e_dim: int | None = int(lspec["num_experts"]) if str(lspec["mode"]) == "per_expert" else None
            ref_al = json.loads((ref_hdr.get("__metadata__", {}) or {}).get("signs_alias_json", "{}"))
            for pfx in sorted(role_to_pfx.values()):
                ref_su_k = f"{pfx}.signs" if f"{pfx}.signs" in ref_hdr else ref_al.get(pfx)
                if not ref_su_k or ref_su_k not in ref_hdr:
                    raise KeyError(f"Layer {lkey} {pfx}: missing signs")
                ref_su_b = readers[ref_dk].read_tensor_bytes(ref_su_k)
                ref_shape = [int(x) for x in ref_hdr[f"{pfx}.trellis"]["shape"][:3]]
                if layer_e_dim is None:
                    layer_e_dim = ref_shape[0]
                elif ref_shape[0] != layer_e_dim:
                    raise ValueError(
                        f"Layer {lkey} {pfx}: recipe e_dim={layer_e_dim} != source {ref_dk!r} shape[0]={ref_shape[0]}"
                    )
                for dk in dks:
                    dhdr = headers[dk][0]
                    d_shape = [int(x) for x in dhdr[f"{pfx}.trellis"]["shape"][:3]]
                    if d_shape != ref_shape:
                        raise ValueError(
                            f"Layer {lkey} {pfx}: source {dk!r} shape {d_shape} != reference {ref_shape}"
                        )
                    rx2, cb = _extract_source_proj_cb_rate(dhdr, pfx)
                    if rx2 != int(sources[dk]["bpw_x2"]) or cb != int(sources[dk]["codebook_id"]):
                        raise ValueError(f"Layer {lkey} {pfx}: source {dk!r} header ({rx2}, {cb}) != declared")
                    if dk != ref_dk:
                        d_al = json.loads((dhdr.get("__metadata__", {}) or {}).get("signs_alias_json", "{}"))
                        d_su_k = f"{pfx}.signs" if f"{pfx}.signs" in dhdr else d_al.get(pfx)
                        if not d_su_k or readers[dk].read_tensor_bytes(d_su_k) != ref_su_b:
                            raise ValueError(f"Layer {lkey} {pfx}: signs mismatch between sources {ref_dk} and {dk}")
    _check_all_layer_metadata_consistency(layer_metas)
    if base_dir is not None:
        _verify_base_dir_identity(base_dir, layer_metas, base_cache=base_cache)
    return pinned_local_shas


def _render_published_overlay_card(repo_id: str, clean_recipe: dict[str, Any]) -> bytes:
    """Render minimal HF discovery card with canonical UTQ YAML frontmatter tags."""
    bm = str(clean_recipe.get("base_model") or "").strip()
    compat_fp = str(clean_recipe.get("compat_fingerprint") or "").strip()
    avg_bpw = clean_recipe.get("avg_quant_bpw")
    lines = ["---", "pipeline_tag: text-generation"]
    if bm and bm != "local-redacted" and is_valid_hf_repo_id(bm):
        lines.extend([f"base_model: {bm}", "base_model_relation: quantized"])
    tags = ["utq", "quantization", "utq_source"]
    if isinstance(avg_bpw, (int, float)):
        tags.append(f"utq_bpw:{float(avg_bpw):.2f}")
    if compat_fp:
        tags.append(f"utq_compat_id:{compat_fp}")
    lines.append("tags:")
    lines.extend(f"  - {t}" for t in tags)
    lines.extend([
        "---", "", f"# {repo_id}", "",
        "Mixed-precision **`utq.v1`** overlay checkpoint published via `utq mix --to-hf`.", "",
        f"- **Base model:** `{bm or 'unknown'}`",
        f"- **Average quantized precision:** `{avg_bpw if avg_bpw is not None else 'n/a'} bpw`",
        f"- **Compatibility ID:** `{compat_fp}`",
        f"- **Recipe SHA-256:** `{clean_recipe.get('recipe_sha256', '')}`", "",
    ])
    warn_list = clean_recipe.get("warnings") or budget_component_warnings(clean_recipe)
    if warn_list:
        lines.extend(["## Warnings / Component Budget Notice", *(f"- {w}" for w in warn_list), ""])
    return ("\n".join(lines)).encode("utf-8")


def publish_recipe_to_hf(
    recipe_or_path: dict[str, Any] | str | pathlib.Path,
    repo_id: str,
    *,
    private: bool = True,
    hf_token: str | None = None,
    dry_run: bool = False,
    allow_local: bool = True,
    base_dir: str | pathlib.Path | None = None,
    base_manifest_sha256: str | None = None,
    url_resolver: Callable[[str, str, str], str] | None = None,
    _api: Any | None = None,
) -> dict[str, Any]:
    """Publish a recipe to Hugging Face Hub (`private=True` default, visibility-checked, pre-validated)."""
    if isinstance(recipe_or_path, dict):
        recipe = dict(recipe_or_path)
    else:
        recipe = json.loads(pathlib.Path(recipe_or_path).expanduser().read_text(encoding="utf-8"))
    validate_recipe_doc(recipe, allow_local=allow_local, allow_redacted=False)
    jp = recipe.get("joint_plan")
    if isinstance(jp, dict) and (jp.get("has_explicit_dense") or jp.get("embed") is not None or jp.get("lm_head") is not None):
        raise ValueError(
            "publish_recipe_to_hf does not yet support joint_plan recipes with explicit dense/embed/lm_head donors; "
            "use local `utq mix --recipe <file> -o <dir>` instead."
        )
    if not is_valid_hf_repo_id(repo_id):
        raise ValueError(f"Invalid target HF repo_id={repo_id!r}; expected safe 'owner/repo'")

    compat_fp = str(recipe["compat_fingerprint"])
    sources = recipe["sources"]
    layers = recipe["layers"]
    dest_by_layer = _plan_unique_layer_destinations(layers, sources)
    eff_base_dir = pathlib.Path(base_dir).expanduser() if base_dir is not None else None
    eff_base_msha = _resolve_required_overlay_base_sha(
        recipe, base_dir=eff_base_dir, base_manifest_sha256=base_manifest_sha256
    )
    all_whole_hf = all(
        str(ls["mode"]) == "whole_layer" and str(sources[str(ls["source"])]["source_kind"]) == "hf"
        for ls in layers.values()
    )

    sel_comps = recipe.get("selected_components") or {}
    comp_warnings = budget_component_warnings(recipe)

    def _with_comp_meta(payload: dict[str, Any]) -> dict[str, Any]:
        if sel_comps:
            payload["selected_components"] = sel_comps
        if comp_warnings:
            payload["warnings"] = comp_warnings
        return payload

    if dry_run:
        return _with_comp_meta({
            "ok": True, "dry_run": True, "repo_id": repo_id, "private": bool(private),
            "mode": "server_side_copy_zero_upload" if all_whole_hf else "streaming_shard_push",
            "num_layers": len(layers),
        })

    if _api is None:
        from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi

        api = HfApi(token=hf_token)
    else:
        api = _api
        try:
            from huggingface_hub import CommitOperationAdd, CommitOperationCopy
        except ImportError:
            CommitOperationAdd = None  # type: ignore[assignment]
            CommitOperationCopy = None  # type: ignore[assignment]

    clean_recipe = _sanitize_recipe_for_hf(recipe, base_manifest_sha=eff_base_msha)
    pub_recipe_sha = str(clean_recipe["recipe_sha256"])
    recipe_bytes = (json.dumps(clean_recipe, indent=2, sort_keys=True) + "\n").encode("utf-8")
    card_bytes = _render_published_overlay_card(repo_id, clean_recipe)

    _assert_repo_visibility_safe(api, repo_id, want_private=bool(private), must_exist=False)

    if all_whole_hf and CommitOperationCopy is not None and CommitOperationAdd is not None:
        sig = inspect.signature(CommitOperationCopy.__init__)
        if "src_repo_id" not in sig.parameters and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            raise RuntimeError(
                "Zero-upload server-side copy requires huggingface_hub>=1.17.0 with CommitOperationCopy(src_repo_id=...)"
            )
        cfg_b, idx_b = _build_overlay_manifest_from_remote_headers(
            recipe,
            api=api,
            base_model=str(clean_recipe.get("base_model") or ""),
            base_revision=str(clean_recipe.get("base_revision") or f"utq-compat:{compat_fp[:16]}"),
            base_manifest_sha=eff_base_msha,
            pub_recipe_sha=pub_recipe_sha,
            base_dir=eff_base_dir,
            hf_token=hf_token,
            url_resolver=url_resolver,
        )
        api.create_repo(repo_id=repo_id, repo_type="model", private=bool(private), exist_ok=True)
        _assert_repo_visibility_safe(api, repo_id, want_private=bool(private), must_exist=True)
        ops: list[Any] = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_bytes),
            CommitOperationAdd(path_in_repo="utq_recipe.json", path_or_fileobj=recipe_bytes),
            CommitOperationAdd(path_in_repo="utq_config.json", path_or_fileobj=cfg_b),
            CommitOperationAdd(path_in_repo="model.safetensors.index.json", path_or_fileobj=idx_b),
        ]
        for lkey in sorted(layers, key=lambda x: int(x) if x.isdigit() else 0):
            dk = str(layers[lkey]["source"])
            d = sources[dk]
            fn = dest_by_layer[lkey]
            ops.append(
                CommitOperationCopy(
                    src_repo_id=str(d["repo_id"]),
                    src_repo_type="model",
                    src_revision=str(d["revision"]),
                    src_path_in_repo=fn,
                    path_in_repo=fn,
                )
            )
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=ops,
            commit_message=f"Mix UTQ recipe ({clean_recipe.get('avg_quant_bpw', '?')} bpw, zero-upload server copy)",
        )
        return _with_comp_meta({
            "ok": True, "repo_id": repo_id, "private": bool(private),
            "mode": "server_side_copy_zero_upload", "copied_shards": len(layers),
        })

    base_cache: dict[str, Any] = {}
    pinned_local_shas = _preflight_streaming_headers(
        recipe, api=api, base_dir=eff_base_dir, hf_token=hf_token, url_resolver=url_resolver, base_cache=base_cache
    )
    api.create_repo(repo_id=repo_id, repo_type="model", private=bool(private), exist_ok=True)
    _assert_repo_visibility_safe(api, repo_id, want_private=bool(private), must_exist=True)

    uploaded = 0
    tensors_cfg: dict[str, Any] = {}
    weight_map: dict[str, str] = {}
    shard_sha_map: dict[str, str] = {}
    total_bytes = 0
    any_ragged = False
    has_rate_1p0 = False
    layer_metas: list[tuple[str, dict[str, Any]]] = []
    repo_info_cache: dict[tuple[str, str], dict[str, tuple[int, str | None]] | None] = {}

    with tempfile.TemporaryDirectory(prefix="utq_hf_push_") as td:
        tmp_dir = pathlib.Path(td)
        for lkey in sorted(layers, key=lambda x: int(x) if x.isdigit() else 0):
            lspec = layers[lkey]
            fn = dest_by_layer[lkey]
            dst_p = _contained_shard_path(tmp_dir, fn, f"layers[{lkey}]")
            if lspec["mode"] == "whole_layer":
                dk = str(lspec["source"])
                sinfo = sources[dk]["shards"][lkey]
                src = _open_source_shard(sources[dk], fn, hf_token=hf_token, url_resolver=url_resolver)
                fd, tname = tempfile.mkstemp(prefix=f".{dst_p.name}.", suffix=".tmp", dir=str(tmp_dir))
                os.close(fd)
                tp = pathlib.Path(tname)
                try:
                    src.stream_full_to(tp, int(sinfo["size_bytes"]))
                    sha_now = _sha256_file(tp)
                    pin_sha = pinned_local_shas.get((lkey, dk))
                    if pin_sha is not None and sha_now != pin_sha:
                        raise ValueError(
                            f"Layer {lkey}: local source {dk!r} changed after preflight ({sha_now} != {pin_sha})"
                        )
                    _verify_remote_shard_pin(
                        sources[dk], lkey, src, api=api, repo_info_cache=repo_info_cache,
                        hf_token=hf_token, url_resolver=url_resolver, precomputed_sha=sha_now,
                    )
                    _verify_whole_layer_shard(tp, lkey, sources[dk], compat_fp, precomputed_sha=sha_now)
                    os.replace(tp, dst_p)
                except Exception:
                    if tp.exists():
                        tp.unlink()
                    raise
            else:
                st = _mix_combined_shard(
                    lspec, lkey, sources, dst_p, expected_compat_fp=compat_fp,
                    recipe_sha=pub_recipe_sha, hf_token=hf_token, url_resolver=url_resolver,
                    api=api, repo_info_cache=repo_info_cache,
                )
                for dk, live_sha in (st.get("local_source_shas") or {}).items():
                    pin_sha = pinned_local_shas.get((lkey, dk))
                    if pin_sha is not None and live_sha != pin_sha:
                        raise ValueError(
                            f"Layer {lkey}: local source {dk!r} changed after preflight ({live_sha} != {pin_sha})"
                        )
                sha_now = _sha256_file(dst_p)

            vinfo = verify_utq_safetensors(dst_p, strict_utq=True, strict_align=False)
            layer_metas.append((fn, dict(vinfo.get("metadata") or {})))
            _check_all_layer_metadata_consistency(layer_metas)
            if eff_base_dir is not None:
                _verify_base_dir_identity(eff_base_dir, [layer_metas[-1]], base_cache=base_cache)
            if int(vinfo.get("n_trellis_flat", 0)) > 0:
                any_ragged = True
            sh_meta = dict(vinfo.get("metadata") or {})
            try:
                if "rate_1p0" in json.loads(sh_meta.get("required_features_json", "[]")):
                    has_rate_1p0 = True
            except Exception:
                pass
            shard_sha_map[fn] = sha_now
            total_bytes += dst_p.stat().st_size
            sh_tensors, sh_wmap = _collect_shard_metadata(dst_p, vinfo)
            if any(isinstance(t, dict) and (t.get("bpw_x2") == 2 or 2 in (t.get("expert_bpw_x2") or ())) for t in sh_tensors.values()):
                has_rate_1p0 = True
            tensors_cfg.update(sh_tensors)
            weight_map.update(sh_wmap)

            api.upload_file(path_or_fileobj=str(dst_p), path_in_repo=fn, repo_id=repo_id, repo_type="model")
            dst_p.unlink()
            uploaded += 1

        cfg_p, idx_p = _write_config_and_index(
            tmp_dir, base_model=str(clean_recipe.get("base_model") or ""),
            base_revision=str(clean_recipe.get("base_revision") or f"utq-compat:{compat_fp[:16]}"),
            compat_fp=compat_fp, recipe_sha=pub_recipe_sha, base_manifest_sha=eff_base_msha,
            any_ragged=any_ragged, has_rate_1p0=has_rate_1p0, tensors_cfg=tensors_cfg, weight_map=weight_map,
            shard_sha_map=shard_sha_map, total_bytes=total_bytes,
        )
        rfile = tmp_dir / "utq_recipe.json"
        rfile.write_bytes(recipe_bytes)
        cfile = tmp_dir / "README.md"
        cfile.write_bytes(card_bytes)
        if CommitOperationAdd is not None and hasattr(api, "create_commit"):
            api.create_commit(
                repo_id=repo_id, repo_type="model",
                operations=[
                    CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_bytes),
                    CommitOperationAdd(path_in_repo=cfg_p.name, path_or_fileobj=cfg_p.read_bytes()),
                    CommitOperationAdd(path_in_repo=idx_p.name, path_or_fileobj=idx_p.read_bytes()),
                    CommitOperationAdd(path_in_repo=rfile.name, path_or_fileobj=recipe_bytes),
                ],
                commit_message=f"Finalize UTQ recipe metadata ({clean_recipe.get('avg_quant_bpw', '?')} bpw)",
            )
        else:
            for up_p in (cfile, cfg_p, idx_p, rfile):
                api.upload_file(path_or_fileobj=str(up_p), path_in_repo=up_p.name, repo_id=repo_id, repo_type="model")

    return _with_comp_meta({
        "ok": True, "repo_id": repo_id, "private": bool(private),
        "mode": "streaming_shard_push", "uploaded_shards": uploaded,
    })
