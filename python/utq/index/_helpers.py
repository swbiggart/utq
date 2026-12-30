# SPDX-License-Identifier: Apache-2.0
"""Shared validation, provenance, destination-uniqueness, manifest, and remote SHA pin helpers for `utq.index`."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections.abc import Iterable
from typing import Any

from .._core.compat import check_sources_compatible, shard_compat_fingerprint_from_header
from .._core.enc_common import hash_file
from .._core.paths import assert_safe_output_file, read_safetensors_header, same_dir_path
from ..pack import (
    UTQ_CROSS_SHARD_ALL_KEYS,
    UTQ_FEATURE_PER_EXPERT,
    canonical_equivalent_encoder_tag,
    canonical_json_sha256,
    check_cross_shard_metadata_consistency,
    decode_u8_b64,
    encoder_tags_equivalent,
    validate_safe_shard_filename,
)
from ._rate_compat import verify_shard_compat as verify_utq_safetensors
from ..pack.verify_per_expert import build_v2_manifest_entry
from ._verify import (  # noqa: F401
    _HEX64_RX,
    _compute_validated_base_dir_sha,
    _lookup_hf_sibling_meta,
    _resolve_auth_token,
    _resolve_required_overlay_base_sha,
    _verify_base_dir_identity,
    _verify_remote_shard_pin,
)

_TENSOR_LAYER_RX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_WFP_LOWER_RX = re.compile(r"(?:[0-9a-f]{16,64}|empty)")
_OWNED_LAYER_SHARD_RX = re.compile(r"model-utq-L\d+\.safetensors", re.IGNORECASE)

_PROVENANCE_KEYS: tuple[str, ...] = (
    "model_dir_name",
    "model_fingerprint",
    "weight_content_fp",
    "base_weights_fingerprint",
    "seed",
    "layer_idx",
    "scope",
    "block_ldl",
    "damp",
    "shrink_alpha",
    "warm_steps",
    "used_hessian",
    "cal_docs",
    "cal_len",
    "cal_file_sha256",
    "cal_shuffle_seed",
    "encoder_tag",
    "hessian_fingerprint",
)


def _contained_shard_path(base_dir: pathlib.Path, filename: str, label: str = "shard") -> pathlib.Path:
    safe_fn = validate_safe_shard_filename(filename, label)
    root = base_dir.resolve()
    return assert_safe_output_file(root / safe_fn, label, root=root)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    hash_file(h, path)
    return h.hexdigest()


def _recipe_canonical_sha(recipe: dict[str, Any]) -> str:
    if isinstance(recipe.get("recipe_sha256"), str) and _HEX64_RX.fullmatch(recipe["recipe_sha256"]):
        return str(recipe["recipe_sha256"])
    return canonical_json_sha256({k: v for k, v in recipe.items() if k != "recipe_sha256"})


def _needed_sources_for_layer(
    lspec: dict[str, Any],
    sources: dict[str, dict[str, Any]],
    lkey: str,
) -> list[str]:
    """Return sorted participating source keys actually referenced by `lspec`."""
    if str(lspec["mode"]) == "whole_layer":
        return [str(lspec["source"])]
    pair_to_dk: dict[tuple[int, int], str] = {
        (int(d["bpw_x2"]), int(d["codebook_id"])): sk for sk, d in sources.items()
    }
    needed: set[str] = set()
    for pspec in lspec["projections"].values():
        if isinstance(pspec, str):
            needed.add(pspec)
        else:
            rates = decode_u8_b64(pspec["expert_bpw_x2_b64"])
            cbs = decode_u8_b64(pspec["expert_codebook_id_b64"])
            for r, cb in zip(rates, cbs):
                if (r, cb) not in pair_to_dk:
                    raise ValueError(f"Layer {lkey}: recipe requests (bpw_x2={r}, cb_id={cb}) missing from sources")
                needed.add(pair_to_dk[(r, cb)])
    if not needed:
        raise ValueError(f"Layer {lkey}: no participating sources found")
    return sorted(needed)


def _extract_source_proj_cb_rate(hdr: dict[str, Any], pfx: str) -> tuple[int, int]:
    meta = hdr.get("__metadata__", {}) or {}
    tw_info = hdr.get(f"{pfx}.trellis")
    if not isinstance(tw_info, dict) or len(tw_info.get("shape", ())) != 4:
        raise ValueError(f"{pfx}: expected 4D .trellis in uniform source header")
    nw = int(tw_info["shape"][3])
    if nw <= 0 or (nw % 4) != 0:
        raise ValueError(f"{pfx}: invalid trellis width {nw}")
    actual_rx2 = nw // 4
    cb_map = json.loads(meta.get("codebook_map_json", "{}"))
    if pfx in cb_map:
        actual_cb = int(cb_map[pfx])
    elif "codebook_id" in meta:
        actual_cb = int(meta["codebook_id"])
    else:
        raise ValueError(f"{pfx}: source header missing codebook_id / codebook_map_json")
    return actual_rx2, actual_cb


def _map_unique_4d_roles(hdr: dict[str, Any], lkey: str, *, allow_colocated_dense: bool = False) -> dict[str, str]:
    """Map every 4D `.trellis` projection to a unique role suffix; reject colocated dense unless allowed."""
    dense_keys: list[str] = []
    role_to_pfx: dict[str, str] = {}
    for k, v in sorted(hdr.items()):
        if k == "__metadata__" or not isinstance(v, dict) or not k.endswith(".trellis"):
            continue
        if len(v.get("shape", ())) != 4:
            dense_keys.append(k)
            continue
        pfx = k[: -len(".trellis")]
        role = pfx.rsplit(".", 1)[-1]
        if role in role_to_pfx:
            raise ValueError(
                f"Layer {lkey}: ambiguous duplicate projection role {role!r} "
                f"across {role_to_pfx[role]!r} and {pfx!r}"
            )
        role_to_pfx[role] = pfx
    if dense_keys and not allow_colocated_dense:
        raise ValueError(
            f"Layer {lkey}: combining does not support colocated non-4D .trellis tensor(s): {dense_keys}"
        )
    return role_to_pfx


def _verify_shard_tensor_layer_binding(
    hdr: dict[str, Any],
    lkey: str,
    meta: dict[str, Any],
    label: str,
) -> None:
    """Verify tensor key layer indices agree with `layer_idx` metadata and recipe layer key."""
    declared_lid = str(meta.get("layer_idx", "")).strip()
    if lkey.isdigit() and declared_lid != lkey:
        raise ValueError(f"{label}: shard declares layer_idx={meta.get('layer_idx')!r} != {lkey!r}")
    for k in sorted(hdr):
        if k == "__metadata__" or not (k.endswith(".trellis") or k.endswith(".trellis_flat")):
            continue
        m = _TENSOR_LAYER_RX.search(k)
        if m is not None:
            t_lid = str(int(m.group(1)))
            if declared_lid and t_lid != declared_lid:
                raise ValueError(
                    f"{label}: tensor {k!r} belongs to layer {t_lid}, contradicting layer_idx={declared_lid!r}"
                )
            if lkey.isdigit() and t_lid != lkey:
                raise ValueError(f"{label}: tensor {k!r} belongs to layer {t_lid}, expected layer {lkey!r}")


def _verify_declared_wfp(sinfo: dict[str, Any], meta: dict[str, Any], label: str) -> None:
    actual = str(meta.get("weight_content_fp") or "").strip()
    if actual and not _WFP_LOWER_RX.fullmatch(actual):
        raise ValueError(
            f"{label}: invalid shard weight_content_fp={meta.get('weight_content_fp')!r} "
            "(expected lowercase 16..64-hex or 'empty')"
        )
    decl = str(sinfo.get("weight_content_fp") or "").strip()
    if decl:
        if not _WFP_LOWER_RX.fullmatch(decl):
            raise ValueError(
                f"{label}: invalid declared weight_content_fp={decl!r} (expected lowercase 16..64-hex or 'empty')"
            )
        if actual != decl:
            raise ValueError(
                f"{label}: shard weight_content_fp={meta.get('weight_content_fp')!r} != declared {decl!r}"
            )


def _mixed_hessian_fingerprint(vals: Iterable[str]) -> str:
    """Return a deterministic mixed-capture Hessian identifier independent of source order."""
    dig = hashlib.sha256(",".join(sorted(set(vals))).encode("utf-8")).hexdigest()[:16]
    return f"mixed:{dig}"


def _verify_source_provenance_symmetric(
    lkey: str,
    needed_dks: list[str],
    headers: dict[str, tuple[dict[str, Any], int]],
    expected_compat_fp: str,
    *,
    sources: dict[str, dict[str, Any]] | None = None,
    allow_cross_hessian: bool = False,
) -> dict[str, str]:
    """Fail-closed provenance check across all source checkpoints for one layer; returns shared metadata to preserve."""
    source_metas: list[tuple[str, dict[str, Any]]] = []
    for dk in needed_dks:
        dhdr = headers[dk][0]
        lbl = f"source:{dk}:L{lkey}"
        actual_fp = shard_compat_fingerprint_from_header(dhdr, ctx=lbl)
        if actual_fp != expected_compat_fp:
            raise ValueError(
                f"Layer {lkey}: source {dk!r} compat_fingerprint mismatch "
                f"(actual={actual_fp}, expected={expected_compat_fp})"
            )
        dmeta = dhdr.get("__metadata__", {}) or {}
        _verify_shard_tensor_layer_binding(dhdr, lkey, dmeta, lbl)
        if sources is not None and lkey in sources[dk].get("shards", {}):
            _verify_declared_wfp(sources[dk]["shards"][lkey], dmeta, lbl)
        source_metas.append((lbl, dmeta))

    check_sources_compatible(source_metas, require_weight_fp=True, require_same_layer=True)

    shared_out: dict[str, str] = {}
    for pkey in _PROVENANCE_KEYS:
        vals = {dk: (headers[dk][0].get("__metadata__", {}) or {}).get(pkey) for dk in needed_dks}
        present = {dk: str(v).strip() for dk, v in vals.items() if v is not None and str(v).strip() != ""}
        if not present:
            continue
        if len(present) != len(needed_dks):
            missing = sorted(set(needed_dks) - set(present))
            raise ValueError(
                f"Layer {lkey}: provenance key {pkey!r} present in {sorted(present)[0]!r} "
                f"but missing from source(s) {missing}"
            )
        uniq = set(present.values())
        if len(uniq) != 1:
            if pkey == "encoder_tag" and encoder_tags_equivalent(uniq):
                shared_out[pkey] = canonical_equivalent_encoder_tag(uniq)
                continue
            if pkey == "hessian_fingerprint" and allow_cross_hessian:
                uh_vals = {
                    dk: str((headers[dk][0].get("__metadata__", {}) or {}).get("used_hessian") or "")
                    for dk in needed_dks
                }
                if all(v == "true" for v in uh_vals.values()):
                    shared_out[pkey] = _mixed_hessian_fingerprint(uniq)
                    continue
                raise ValueError(
                    f"Layer {lkey}: --allow-cross-hessian requires used_hessian='true' on every source: {uh_vals}"
                )
            raise ValueError(f"Layer {lkey}: provenance mismatch on {pkey!r} across sources: {present}")
        shared_out[pkey] = next(iter(uniq))

    osh_vals = {
        dk: (headers[dk][0].get("__metadata__", {}) or {}).get("orig_shapes_json") for dk in needed_dks
    }
    present_osh = {dk: str(v) for dk, v in osh_vals.items() if v is not None and str(v).strip()}
    if present_osh:
        if len(present_osh) != len(needed_dks) or len(set(present_osh.values())) != 1:
            raise ValueError(f"Layer {lkey}: inconsistent orig_shapes_json across sources")
        shared_out["orig_shapes_json"] = next(iter(present_osh.values()))
    return shared_out


def _verify_whole_layer_shard(
    shard_p: pathlib.Path,
    lkey: str,
    source: dict[str, Any],
    compat_fp: str,
    *,
    precomputed_sha: str | None = None,
) -> dict[str, Any]:
    sinfo = source["shards"][lkey]
    if shard_p.stat().st_size != int(sinfo["size_bytes"]):
        raise ValueError(f"Layer {lkey}: size {shard_p.stat().st_size} != expected {sinfo['size_bytes']}")
    if sinfo.get("sha256"):
        actual_sha = precomputed_sha or _sha256_file(shard_p)
        if actual_sha != str(sinfo["sha256"]):
            raise ValueError(f"Layer {lkey}: SHA-256 mismatch ({actual_sha} != {sinfo['sha256']})")
    verify_utq_safetensors(shard_p, strict_utq=True, strict_align=False)
    hdr, _, _ = read_safetensors_header(shard_p)
    lbl = f"whole_layer:L{lkey}"
    actual_fp = shard_compat_fingerprint_from_header(hdr, ctx=str(shard_p))
    if actual_fp != compat_fp:
        raise ValueError(f"Layer {lkey} compat_fingerprint mismatch: got {actual_fp}, expected {compat_fp}")
    meta = hdr.get("__metadata__", {}) or {}
    check_sources_compatible([(lbl, meta)], require_weight_fp=True, require_same_layer=True)
    _verify_shard_tensor_layer_binding(hdr, lkey, meta, lbl)
    _verify_declared_wfp(sinfo, meta, lbl)
    exp_rx2, exp_cb = int(source["bpw_x2"]), int(source["codebook_id"])
    for k in sorted(hdr):
        if k == "__metadata__":
            continue
        if k.endswith(".trellis_flat"):
            raise ValueError(f"Layer {lkey} {k}: whole-layer source shard must be uniform utq.v1 (found .trellis_flat)")
        if k.endswith(".trellis") and len(hdr[k].get("shape", ())) == 4:
            rx2, cb = _extract_source_proj_cb_rate(hdr, k[: -len(".trellis")])
            if rx2 != exp_rx2 or cb != exp_cb:
                raise ValueError(f"Layer {lkey} {k}: actual ({rx2}, {cb}) != expected source ({exp_rx2}, {exp_cb})")
    return meta


def _collect_shard_metadata(
    shard_p: pathlib.Path,
    vinfo: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    hdr, _, _ = read_safetensors_header(shard_p)
    meta = hdr.get("__metadata__", {}) or {}
    cb_map = json.loads(meta.get("codebook_map_json", "{}"))
    su_al = json.loads(meta.get("signs_alias_json", "{}"))
    orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
    flat_info = vinfo.get("flat_info") or {}
    fn = shard_p.name
    tensors: dict[str, Any] = {}
    wmap: dict[str, str] = {}
    for k in sorted(hdr):
        if k == "__metadata__":
            continue
        wmap[k] = fn
        if k.endswith(".trellis"):
            pfx = k[: -len(".trellis")]
            sh = [int(x) for x in hdr[k]["shape"]]
            entry: dict[str, Any] = {
                "kind": "moe" if len(sh) == 4 else "dense",
                "shape": ([sh[0], sh[1] * 32, sh[2] * 8] if len(sh) == 4 else [sh[0] * 32, sh[1] * 8]),
                "bpw_x2": sh[-1] // 4,
                "codebook_id": int(cb_map.get(pfx, meta.get("codebook_id", 0))),
                "shard": fn,
            }
            if pfx in orig_shapes:
                entry["orig_shape"] = orig_shapes[pfx]
            if pfx in su_al:
                entry["signs_alias"] = su_al[pfx]
            tensors[pfx] = entry
        elif k.endswith(".trellis_flat"):
            pfx = k[: -len(".trellis_flat")]
            if pfx in flat_info:
                tensors[pfx] = build_v2_manifest_entry(
                    pfx=pfx, shard_name=fn, finfo=flat_info[pfx], orig_shapes=orig_shapes, su_aliases=su_al
                )
    return tensors, wmap


def _write_config_and_index(
    out_dir: pathlib.Path,
    *,
    base_model: str,
    base_revision: str,
    compat_fp: str,
    recipe_sha: str,
    base_manifest_sha: str,
    any_ragged: bool,
    has_rate_1p0: bool = False,
    tensors_cfg: dict[str, Any],
    weight_map: dict[str, str],
    shard_sha_map: dict[str, str],
    total_bytes: int,
) -> tuple[pathlib.Path, pathlib.Path]:
    feats = ["lsb_ring", "packed_1bit_u32_signs"]
    if any_ragged:
        feats.append(UTQ_FEATURE_PER_EXPERT)
    if has_rate_1p0:
        from ..pack.constants import UTQ_FEATURE_RATE_1P0

        feats.append(UTQ_FEATURE_RATE_1P0)
    if any(max(t.get("bpw_x2_set") or [t.get("bpw_x2", 0)]) >= 13 for t in tensors_cfg.values()):
        feats.append("rate_high")
    cfg: dict[str, Any] = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": 1,
        "min_reader_version": 1,
        "required_features": feats,
        "packaging_mode": "overlay",
        "base_model": base_model,
        "base_revision": base_revision,
        "base_manifest_sha256": base_manifest_sha,
        "compat_fingerprint": compat_fp,
        "recipe_sha256": recipe_sha,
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
    idx = {
        "metadata": {
            "total_size": total_bytes,
            "packaging_mode": "overlay",
            "utq_quantized_shards_only": True,
        },
        "weight_map": weight_map,
    }
    cfg_p = out_dir / "utq_config.json"
    idx_p = out_dir / "model.safetensors.index.json"
    cfg_p.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    idx_p.write_text(json.dumps(idx, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return cfg_p, idx_p


def _plan_unique_layer_destinations(
    layers: dict[str, dict[str, Any]],
    sources: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Precompute and enforce globally unique (case-insensitive) safe shard filenames across all layers."""
    dest_by_layer: dict[str, str] = {}
    seen_lower: dict[str, tuple[str, str]] = {}
    for lkey in sorted(layers, key=lambda x: int(x) if x.isdigit() else 0):
        lspec = layers[lkey]
        first_dk = _needed_sources_for_layer(lspec, sources, lkey)[0]
        if lkey not in sources[first_dk]["shards"]:
            raise ValueError(f"Layer {lkey!r}: missing shard entry in source {first_dk!r}")
        fn = validate_safe_shard_filename(
            sources[first_dk]["shards"][lkey]["filename"], f"layers[{lkey!r}]"
        )
        fn_low = fn.lower()
        if fn_low in seen_lower:
            prev_lkey, prev_fn = seen_lower[fn_low]
            raise ValueError(
                f"Output shard filename collision {fn!r} (conflicts with {prev_fn!r} from layer {prev_lkey!r}) "
                f"at layer {lkey!r}"
            )
        seen_lower[fn_low] = (lkey, fn)
        dest_by_layer[lkey] = fn
    return dest_by_layer


def _validate_no_source_output_overlap(
    odir: pathlib.Path,
    sources: dict[str, dict[str, Any]],
    *,
    base_dir: str | pathlib.Path | None = None,
) -> None:
    for sk, d in sources.items():
        if str(d.get("source_kind")) == "local":
            ldir = pathlib.Path(d["local_dir"]).expanduser()
            if same_dir_path(odir, ldir):
                raise ValueError(
                    f"Output directory {odir} must not overlap local source {sk!r} directory {ldir}"
                )
    if base_dir is not None:
        bdir = pathlib.Path(base_dir).expanduser()
        if same_dir_path(odir, bdir):
            raise ValueError(f"Output directory {odir} must not overlap base checkpoint directory {bdir}")


def _check_all_layer_metadata_consistency(layer_metas: list[tuple[str, dict[str, Any]]]) -> None:
    errs = check_cross_shard_metadata_consistency(layer_metas, UTQ_CROSS_SHARD_ALL_KEYS)
    if errs:
        raise ValueError("Inconsistent cross-layer shard metadata:\n  - " + "\n  - ".join(errs))


def _actual_disk_name(odir: pathlib.Path, dst_p: pathlib.Path) -> str:
    """Return the actual on-disk directory entry basename matching `dst_p` by inode identity."""
    try:
        if dst_p.exists():
            for entry in odir.iterdir():
                if same_dir_path(entry, dst_p):
                    return entry.name
    except OSError:
        pass
    return dst_p.name


def _list_utq_candidate_shards(source_dir: pathlib.Path, cfg: dict[str, Any] | None = None) -> list[pathlib.Path]:
    """Return UTQ candidate `.safetensors` shards, cleanly excluding passthrough and FP8 PLE shards."""
    skip_names: set[str] = set()
    if cfg is None:
        cfg_p = source_dir / "utq_config.json"
        if cfg_p.is_file():
            try:
                parsed = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    cfg = parsed
            except Exception:
                cfg = None
    if isinstance(cfg, dict):
        for k in ("passthrough_shards", "verbatim_passthrough_shards"):
            raw = cfg.get(k)
            if isinstance(raw, list):
                skip_names.update(str(x) for x in raw if isinstance(x, str))

    out: list[pathlib.Path] = []
    for sp in sorted(source_dir.glob("*.safetensors")):
        if sp.name in skip_names or "passthrough" in sp.name or "ple-fp8" in sp.name:
            continue
        hdr, _, _ = read_safetensors_header(sp)
        meta = hdr.get("__metadata__", {})
        tkeys = [k for k in hdr if k != "__metadata__"]
        has_utq_tensor = any(
            k.endswith((".trellis", ".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id")) for k in tkeys
        )
        has_utq_meta = any(mk in meta for mk in ("mul_const", "bit_order", "codebook_id", "codebook_map_json"))
        if not has_utq_tensor and not has_utq_meta and tkeys:
            continue
        out.append(sp)
    return out


def _check_shard_gu_signs_shared(hdr: dict[str, Any]) -> bool:
    """Return True iff `gate_proj`/`w1` and `up_proj`/`w3` in `hdr` share an identical sign tensor."""
    meta = hdr.get("__metadata__", {})
    su_alias = json.loads(meta.get("signs_alias_json", "{}")) if isinstance(meta, dict) else {}
    role_pfxs: dict[str, str] = {}
    for k, v in hdr.items():
        if k == "__metadata__" or not isinstance(v, dict):
            continue
        if k.endswith(".trellis") and len(v.get("shape", [])) == 4:
            pfx = k[: -len(".trellis")]
        elif k.endswith(".trellis_flat"):
            pfx = k[: -len(".trellis_flat")]
        else:
            continue
        role = pfx.rsplit(".", 1)[-1]
        if role in ("gate_proj", "up_proj", "w1", "w3"):
            role_pfxs[role] = pfx
    pair = ("gate_proj", "up_proj") if ("gate_proj" in role_pfxs and "up_proj" in role_pfxs) else (
        ("w1", "w3") if ("w1" in role_pfxs and "w3" in role_pfxs) else None
    )
    if pair is None:
        return False
    gpfx, upfx = role_pfxs[pair[0]], role_pfxs[pair[1]]
    g_su = f"{gpfx}.signs" if f"{gpfx}.signs" in hdr else su_alias.get(gpfx)
    u_su = f"{upfx}.signs" if f"{upfx}.signs" in hdr else su_alias.get(upfx)
    return bool(g_su and u_su and g_su == u_su and g_su in hdr)


def _collect_prior_owned_shas(asm_state: dict[str, Any]) -> dict[str, set[str]]:
    owned: dict[str, set[str]] = {}
    for rmap in asm_state.values():
        if not isinstance(rmap, dict):
            continue
        for entry in rmap.values():
            if not isinstance(entry, dict):
                continue
            fn = entry.get("filename")
            sha = entry.get("sha256")
            if (
                isinstance(fn, str)
                and _OWNED_LAYER_SHARD_RX.fullmatch(fn)
                and isinstance(sha, str)
                and _HEX64_RX.fullmatch(sha)
            ):
                owned.setdefault(fn, set()).add(sha)
    return owned
