# SPDX-License-Identifier: Apache-2.0
"""Cryptographic cross-source compatibility fingerprint and versioned index/recipe schema constants."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Any

from .paths import read_safetensors_header

_LAYER_NUM_RX = re.compile(r"\blayers\.\d+\.")
_MOE_ROLE_RX = re.compile(r"\.(gate_proj|up_proj|down_proj|w1|w2|w3)$")

UTQ_STATS_SCHEMA_VERSION = "utq.stats.v1"
UTQ_INDEX_SCHEMA_VERSION = "utq.index.v1"
UTQ_RECIPE_SCHEMA_VERSION = "utq.recipe.v1"
UTQ_ABI_VERSION = 1

_CANONICAL_ABI: dict[str, Any] = {
    "utq_abi_version": UTQ_ABI_VERSION,
    "mul_const": "0x6B859E4D",
    "bit_order": "lsb_ring",
    "tile_shape": "32x8",
    "hadamard_block": 128,
    "rot_out": False,
    "tail_bite": True,
    "signs_dtype": "packed_1bit_u32",
    "scale_factor": 128.0,
}


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` deterministically as compact sorted-key UTF-8 JSON bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _norm_seed(seed: int | str) -> int:
    if isinstance(seed, bool):
        raise ValueError("seed must be an integer or hex string, not bool")
    if isinstance(seed, int):
        return seed & 0xFFFFFFFFFFFFFFFF
    s = str(seed).strip()
    if not s:
        raise ValueError("seed must be non-empty")
    return int(s, 0) & 0xFFFFFFFFFFFFFFFF


def compute_layer_provenance_fingerprint(
    *,
    model_fingerprint: str,
    weight_content_fp: str,
    s_u_seed: int | str,
    base_model_id: str = "",
) -> str:
    """Compute canonical per-layer SHA-256 provenance digest binding weights, model ID, seed, and ABI.

    Distinct from the model-level `compat_fingerprint` (`shard_compat_fingerprint_from_header`),
    which omits per-layer `weight_content_fp` so all layers from the same source checkpoint match.
    """
    mf = str(model_fingerprint).strip()
    wf = str(weight_content_fp).strip()
    if not mf:
        raise ValueError("model_fingerprint is required for layer_provenance_fingerprint")
    if not wf:
        raise ValueError("weight_content_fp is required for layer_provenance_fingerprint")
    payload: dict[str, Any] = {
        "base_model_id": str(base_model_id).strip(),
        "model_fingerprint": mf,
        "weight_content_fp": wf,
        "s_u_seed": f"0x{_norm_seed(s_u_seed):08X}",
        **_CANONICAL_ABI,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def extract_shard_compat_fields(meta: dict[str, Any], *, ctx: str = "shard") -> dict[str, str]:
    """Extract normalized provenance fields required for safe cross-source combining."""
    out: dict[str, str] = {}
    for key in ("model_fingerprint", "weight_content_fp", "seed", "layer_idx", "model_dir_name", "scope"):
        raw = meta.get(key)
        if raw is not None and str(raw).strip():
            out[key] = str(raw).strip()
    if "seed" in out:
        try:
            out["seed"] = f"0x{_norm_seed(out['seed']):08X}"
        except ValueError as exc:
            raise ValueError(f"{ctx}: invalid seed={meta.get('seed')!r}") from exc
    return out


def check_sources_compatible(
    source_metas: list[tuple[str, dict[str, Any]]],
    *,
    require_weight_fp: bool = True,
    require_same_layer: bool = True,
) -> dict[str, str]:
    """Fail-closed check proving source shards share model identity, source weights, seed, and layer."""
    if not source_metas:
        raise ValueError("At least one source shard metadata entry is required")

    extracted: list[tuple[str, dict[str, str]]] = [
        (label, extract_shard_compat_fields(meta, ctx=label)) for label, meta in source_metas
    ]
    ref_label, ref = extracted[0]
    required_keys = ["model_fingerprint", "seed"]
    if require_weight_fp:
        required_keys.append("weight_content_fp")
    if require_same_layer:
        required_keys.append("layer_idx")

    for label, fields in extracted:
        for key in required_keys:
            if key not in fields:
                raise ValueError(f"{label}: missing required provenance field {key!r} for cross-source combining")
        for key in ("model_fingerprint", "weight_content_fp", "seed", "layer_idx", "scope"):
            if key == "layer_idx" and not require_same_layer:
                continue
            ref_val = ref.get(key)
            cur_val = fields.get(key)
            if ref_val is not None or cur_val is not None:
                if ref_val != cur_val:
                    raise ValueError(
                        f"Incompatible source checkpoints: {ref_label} has {key}={ref_val!r}, "
                        f"but {label} has {key}={cur_val!r}"
                    )

    result = dict(ref)
    if "model_fingerprint" in ref and "weight_content_fp" in ref and "seed" in ref:
        result["layer_provenance_fingerprint"] = compute_layer_provenance_fingerprint(
            model_fingerprint=ref["model_fingerprint"],
            weight_content_fp=ref["weight_content_fp"],
            s_u_seed=ref["seed"],
        )
    return result


def compute_allocation_digest(
    rate_tables: dict[str, list[int]],
    cb_tables: dict[str, list[int]],
) -> str:
    """Compute a deterministic SHA-256 digest over a complete per-expert/per-projection allocation."""
    payload = {
        "rates": {str(k): [int(x) for x in v] for k, v in sorted(rate_tables.items())},
        "codebooks": {str(k): [int(x) for x in v] for k, v in sorted(cb_tables.items())},
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def shard_compat_fingerprint_from_header(hdr: dict[str, Any], *, ctx: str = "shard") -> str:
    """Compute a deterministic 64-char model-level SHA-256 compatibility fingerprint from a shard header.

    Never trusts a self-declared `compat_fingerprint` metadata string (prevents spoofing). Binds
    model identity (`model_fingerprint` + `seed` + canonical ABI) without per-layer `weight_content_fp`
    so all layers from the same source checkpoint produce an identical model-level compatibility ID
    (per-layer `weight_content_fp` is verified separately per layer when combining across sources).
    """
    meta = hdr.get("__metadata__", {})
    if not isinstance(meta, dict):
        meta = {}
    fields = extract_shard_compat_fields(meta, ctx=ctx)
    mf = fields.get("model_fingerprint", "")
    bwf = str(meta.get("base_weights_fingerprint") or "").strip()
    seed = fields.get("seed", "")
    if not (mf or bwf):
        raise ValueError(
            f"{ctx}: missing required provenance field 'model_fingerprint' or 'base_weights_fingerprint' "
            "for compat_fingerprint"
        )
    if not seed:
        raise ValueError(f"{ctx}: missing required provenance field 'seed' for compat_fingerprint")

    moe_geom: dict[str, list[int]] = {}
    all_geom: dict[str, list[int]] = {}
    for k in sorted(hdr):
        if k == "__metadata__" or not isinstance(hdr[k], dict) or not k.endswith(".scales"):
            continue
        sc_pfx = k.removesuffix(".scales")
        tw = hdr.get(f"{sc_pfx}.trellis")
        tf = hdr.get(f"{sc_pfx}.trellis_flat")
        if not (isinstance(tw, dict) or isinstance(tf, dict)):
            continue
        sc_shape = [int(d) for d in hdr[k].get("shape", ())]
        norm_k = _LAYER_NUM_RX.sub("layers.*.", k)
        all_geom[norm_k] = sc_shape
        if (isinstance(tw, dict) and len(tw.get("shape", ())) == 4) or (
            isinstance(tf, dict) and len(sc_shape) == 2
        ):
            moe_geom[norm_k] = sc_shape
    geom = moe_geom if moe_geom else all_geom

    payload: dict[str, Any] = {
        **_CANONICAL_ABI,
        "model_fingerprint": mf,
        "base_weights_fingerprint": bwf,
        "seed": seed,
        "scales_shapes": geom,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def shard_compat_fingerprint(shard_path: str | pathlib.Path) -> str:
    """Compute a deterministic 64-char model-level SHA-256 compatibility fingerprint for a UTQ shard."""
    sp = pathlib.Path(shard_path)
    hdr, _, _ = read_safetensors_header(sp)
    return shard_compat_fingerprint_from_header(hdr, ctx=str(sp))


def is_moe_shard_header(hdr: dict[str, Any]) -> bool:
    """Return True iff `hdr` contains at least one routed-MoE quantized projection."""
    for k, v in hdr.items():
        if k == "__metadata__" or not isinstance(v, dict):
            continue
        if k.endswith(".trellis_flat"):
            return True
        if k.endswith(".trellis") and len(v.get("shape") or ()) == 4:
            return True
    return False


def compute_dir_compat_fingerprint(
    shard_headers: list[tuple[str, dict[str, Any]]],
    *,
    ctx: str = "checkpoint",
) -> str | None:
    """Compute and validate one canonical model-level `compat_fingerprint` across all eligible MoE shards.

    Returns `None` when the checkpoint has no eligible MoE shards or none carry provenance fields.
    Raises `ValueError` if eligible MoE shards disagree or have partial provenance coverage.
    """
    fps_by_shard: dict[str, str] = {}
    missing_prov: list[str] = []
    for name, hdr in shard_headers:
        if not is_moe_shard_header(hdr):
            continue
        meta = hdr.get("__metadata__", {})
        if not isinstance(meta, dict):
            meta = {}
        fields = extract_shard_compat_fields(meta, ctx=name)
        has_id = bool(fields.get("model_fingerprint") or str(meta.get("base_weights_fingerprint") or "").strip())
        has_seed = bool(fields.get("seed"))
        if not (has_id and has_seed):
            missing_prov.append(name)
            continue
        fps_by_shard[name] = shard_compat_fingerprint_from_header(hdr, ctx=name)

    if fps_by_shard and missing_prov:
        raise ValueError(
            f"{ctx}: partial compat_fingerprint provenance across MoE shards "
            f"(present in {sorted(fps_by_shard)[:3]}, missing in {sorted(missing_prov)[:3]})"
        )
    unique_fps = sorted(set(fps_by_shard.values()))
    if len(unique_fps) > 1:
        raise ValueError(
            f"{ctx}: inconsistent compat_fingerprint across eligible MoE shards: {unique_fps}"
        )
    return unique_fps[0] if unique_fps else None


def extract_moe_shard_geometry(hdr: dict[str, Any], *, ctx: str = "shard") -> tuple[list[str], int]:
    """Extract `(sorted_projection_roles, num_experts)` for MoE tensors in a safetensors header."""
    roles: list[str] = []
    e_dims: set[int] = set()
    for k, v in sorted(hdr.items()):
        if k == "__metadata__" or not isinstance(v, dict):
            continue
        if k.endswith(".trellis") and len(v.get("shape") or ()) == 4:
            pfx = k.removesuffix(".trellis")
            e_dims.add(int(v["shape"][0]))
        elif k.endswith(".trellis_flat"):
            pfx = k.removesuffix(".trellis_flat")
            sc = hdr.get(f"{pfx}.scales")
            if isinstance(sc, dict) and len(sc.get("shape") or ()) == 2:
                e_dims.add(int(sc["shape"][0]))
        else:
            continue
        m = _MOE_ROLE_RX.search(pfx)
        roles.append(m.group(1) if m else pfx)
    if not roles:
        return [], 0
    return sorted(set(roles)), (next(iter(e_dims)) if len(e_dims) == 1 else 0)


def verify_remote_source_geometry_and_stats(
    orig_source: dict[str, Any],
    probe_source: dict[str, Any],
    source_stats: dict[str, Any] | None,
) -> None:
    """Cross-check actual remote shard geometry against declared index metadata and `source_stats`."""
    sk = str(orig_source.get("key") or f"r{orig_source['bpw_x2']}_cb{orig_source['codebook_id']}")
    orig_shards = orig_source.get("shards") or {}
    probe_shards = probe_source.get("shards") or {}
    s_layers = source_stats.get(sk) if isinstance(source_stats, dict) else None
    for lkey, pinfo in sorted(probe_shards.items()):
        p_roles = sorted(str(r) for r in (pinfo.get("projection_roles") or []))
        p_ne = pinfo.get("num_experts")
        oinfo = orig_shards.get(lkey) if isinstance(orig_shards, dict) else None
        if isinstance(oinfo, dict):
            decl_roles = oinfo.get("projection_roles")
            if decl_roles is not None and sorted(str(r) for r in decl_roles) != p_roles:
                raise ValueError(
                    f"Remote source {sk!r} layer {lkey!r}: declared projection_roles={decl_roles} != shard {p_roles}"
                )
            decl_ne = oinfo.get("num_experts")
            if decl_ne is not None and int(decl_ne) != int(p_ne or 0):
                raise ValueError(
                    f"Remote source {sk!r} layer {lkey!r}: declared num_experts={decl_ne} != shard {p_ne}"
                )
        if isinstance(s_layers, dict) and lkey in s_layers:
            projs = (s_layers[lkey] or {}).get("projections") if isinstance(s_layers[lkey], dict) else None
            if not isinstance(projs, dict) or sorted(projs.keys()) != p_roles:
                raise ValueError(
                    f"Remote source {sk!r} layer {lkey!r}: source_stats projections "
                    f"{sorted(projs.keys()) if isinstance(projs, dict) else None} != shard {p_roles}"
                )
            for role, rinfo in projs.items():
                if not isinstance(rinfo, dict) or int(rinfo.get("num_experts") or 0) != int(p_ne or 0):
                    raise ValueError(
                        f"Remote source {sk!r} layer {lkey!r} {role!r}: source_stats num_experts != shard {p_ne}"
                    )


def is_valid_hex64(val: Any) -> bool:
    """Return True iff `val` is a 64-character lowercase/uppercase hex SHA-256 digest."""
    return isinstance(val, str) and len(val) == 64 and bool(re.fullmatch(r"[0-9a-fA-F]{64}", val))


def compute_model_compat_fingerprint(
    shard_headers: list[tuple[str, dict[str, Any]]],
    *,
    ctx: str = "checkpoint",
) -> str | None:
    """Alias for `compute_dir_compat_fingerprint`."""
    return compute_dir_compat_fingerprint(shard_headers, ctx=ctx)


def resolve_source_shard_geometry(
    source: dict[str, Any], lkey: str
) -> tuple[list[str] | None, int | None]:
    """Resolve `(projection_roles, num_experts)` from recorded shard metadata and/or local shard header."""
    sinfo = (source.get("shards") or {}).get(lkey)
    if not isinstance(sinfo, dict):
        return None, None
    raw_roles = sinfo.get("projection_roles")
    rec_roles = sorted(str(r) for r in raw_roles) if isinstance(raw_roles, list) and raw_roles else None
    raw_ne = sinfo.get("num_experts")
    rec_ne = int(raw_ne) if not isinstance(raw_ne, bool) and isinstance(raw_ne, int) and raw_ne > 0 else None
    if str(source.get("source_kind")) == "local":
        ldir = source.get("local_dir")
        fn = sinfo.get("filename")
        if isinstance(ldir, str) and ldir and isinstance(fn, str) and fn:
            sp = pathlib.Path(ldir) / fn
            if sp.is_file():
                hdr, _, _ = read_safetensors_header(sp)
                disk_roles, disk_ne = extract_moe_shard_geometry(hdr, ctx=str(sp))
                if disk_roles and disk_ne > 0:
                    if rec_roles is not None and rec_roles != disk_roles:
                        raise ValueError(f"{sp}: recorded projection_roles={rec_roles} != shard {disk_roles}")
                    if rec_ne is not None and rec_ne != disk_ne:
                        raise ValueError(f"{sp}: recorded num_experts={rec_ne} != shard {disk_ne}")
                    return disk_roles, disk_ne
    return rec_roles, rec_ne
