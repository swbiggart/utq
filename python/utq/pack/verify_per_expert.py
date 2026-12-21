# SPDX-License-Identifier: Apache-2.0
"""`utq.v1` `per_expert_bpw` shard, manifest, and finalizer validation helpers."""
from __future__ import annotations

import pathlib
from typing import Any

from .constants import (
    DTYPE_ITEMSIZE,
    UTQ_FEATURE_PER_EXPERT,
    valid_bpw_codebook,
)

MAX_TRELLIS_FLAT_WORDS = 0xFFFFFFFF  # 16 GiB per projection (U32 word count bound)


def _read_exact_u8(path: pathlib.Path, data_start: int, offs: list[int], ctx: str) -> bytes:
    start, end = int(offs[0]), int(offs[1])
    nbytes = end - start
    with path.open("rb") as fh:
        fh.seek(data_start + start)
        buf = fh.read(nbytes)
    if len(buf) != nbytes:
        raise ValueError(f"{ctx}: short read ({len(buf)} != {nbytes} bytes)")
    return buf


def read_per_expert_tables(
    path: pathlib.Path,
    hdr: dict[str, Any],
    data_start: int,
    prefix: str,
) -> tuple[list[int], list[int]]:
    """Read `(expert_bpw_x2, expert_codebook_id)` U8 tables for a `.trellis_flat` prefix."""
    rk = f"{prefix}.expert_bpw_x2"
    ck = f"{prefix}.expert_codebook_id"
    if rk not in hdr or ck not in hdr:
        raise ValueError(f"{prefix}: missing {rk} or {ck}")
    r_bytes = _read_exact_u8(path, data_start, hdr[rk]["data_offsets"], rk)
    c_bytes = _read_exact_u8(path, data_start, hdr[ck]["data_offsets"], ck)
    return list(r_bytes), list(c_bytes)


def verify_per_expert_tensors(
    *,
    path: pathlib.Path,
    hdr: dict[str, Any],
    data_start: int,
    meta: dict[str, Any],
    min_ver: int | None,
    req_features: list[str],
    trellis_prefixes: set[str],
    su_aliases: dict[str, str],
    kind_map: dict[str, str],
    orig_shapes: dict[str, Any],
    meta_rate: int | None,
    rate_map_meta: dict[str, int] | None,
    meta_cb: int | None,
    cb_map: dict[str, int] | None,
    validate_orig_shape_fn: Any,
    errors: list[str],
) -> dict[str, dict[str, Any]]:
    """Validate all `.trellis_flat` per-expert MoE projections and companion U8 tables."""
    flat_prefixes: list[str] = []
    rate_tbl_prefixes: set[str] = set()
    cb_tbl_prefixes: set[str] = set()

    for name in hdr:
        if name == "__metadata__":
            continue
        if name.endswith(".trellis_flat"):
            flat_prefixes.append(name.removesuffix(".trellis_flat"))
        elif name.endswith(".expert_bpw_x2"):
            rate_tbl_prefixes.add(name.removesuffix(".expert_bpw_x2"))
        elif name.endswith(".expert_codebook_id"):
            cb_tbl_prefixes.add(name.removesuffix(".expert_codebook_id"))

    flat_set = set(flat_prefixes)
    for pfx in sorted(rate_tbl_prefixes - flat_set):
        errors.append(f"{pfx}: orphan .expert_bpw_x2 without matching .trellis_flat")
    for pfx in sorted(cb_tbl_prefixes - flat_set):
        errors.append(f"{pfx}: orphan .expert_codebook_id without matching .trellis_flat")

    if not flat_prefixes:
        return {}

    if str(meta.get("utq_role", "")).strip() == "passthrough":
        errors.append(f"{path.name}: shard marked utq_role='passthrough' must not contain .trellis_flat tensors")
    if UTQ_FEATURE_PER_EXPERT not in req_features:
        errors.append(
            f"{path.name}: .trellis_flat requires {UTQ_FEATURE_PER_EXPERT!r} in required_features_json"
        )

    # Enforce 4-byte alignment on all multibyte tensors (rejects U8 tables placed before U32/F32).
    for tname, info in hdr.items():
        if tname == "__metadata__" or not isinstance(info, dict):
            continue
        dt = info.get("dtype")
        offs = info.get("data_offsets")
        itemsize = DTYPE_ITEMSIZE.get(str(dt), 1)
        if itemsize >= 4 and isinstance(offs, list) and len(offs) == 2 and isinstance(offs[0], int):
            if offs[0] % itemsize != 0:
                errors.append(
                    f"{tname}: payload offset {offs[0]} is not {itemsize}-byte aligned "
                    "(place U8 tables after multibyte tensors)"
                )

    flat_info: dict[str, dict[str, Any]] = {}
    for pfx in sorted(flat_prefixes):
        if pfx in trellis_prefixes:
            errors.append(f"{pfx}: ambiguous shard has both .trellis and .trellis_flat")
            continue

        tf_info = hdr[f"{pfx}.trellis_flat"]
        if not isinstance(tf_info, dict):
            errors.append(f"{pfx}.trellis_flat: header entry must be an object")
            continue
        tf_shape = tf_info.get("shape", [])
        if (
            tf_info.get("dtype") != "U32"
            or not isinstance(tf_shape, list)
            or len(tf_shape) != 1
            or isinstance(tf_shape[0], bool)
            or not isinstance(tf_shape[0], int)
            or tf_shape[0] <= 0
        ):
            errors.append(f"{pfx}.trellis_flat: must be non-empty 1D U32, got ({tf_info.get('dtype')}, {tf_shape})")
            continue
        total_words = int(tf_shape[0])
        if total_words > MAX_TRELLIS_FLAT_WORDS:
            errors.append(f"{pfx}.trellis_flat: {total_words} words exceeds U32 bound {MAX_TRELLIS_FLAT_WORDS}")

        sr_name = f"{pfx}.scales"
        if sr_name not in hdr or not isinstance(hdr[sr_name], dict):
            errors.append(f"{pfx}: missing or invalid .scales companion tensor")
            continue
        sr_info = hdr[sr_name]
        sr_shape = sr_info.get("shape", [])
        if (
            sr_info.get("dtype") != "F32"
            or not isinstance(sr_shape, list)
            or len(sr_shape) != 2
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in sr_shape)
        ):
            errors.append(f"{sr_name}: must be 2D F32 [E, N], got ({sr_info.get('dtype')}, {sr_shape})")
            continue
        e_dim, n_dim = int(sr_shape[0]), int(sr_shape[1])
        if n_dim % 32 != 0:
            errors.append(f"{sr_name}: N={n_dim} must be multiple of 32")
            continue
        n_rt = n_dim // 32

        su_direct = f"{pfx}.signs"
        if su_direct in hdr and pfx in su_aliases and su_aliases[pfx] != su_direct:
            errors.append(f"{pfx}: both {su_direct} and conflicting signs_alias_json={su_aliases[pfx]!r} present")
        su_name = su_direct if su_direct in hdr else su_aliases.get(pfx)
        if not su_name or su_name not in hdr or not isinstance(hdr[su_name], dict):
            errors.append(f"{pfx}: missing .signs companion tensor (and no valid same-shard signs_alias_json target)")
            continue
        su_info = hdr[su_name]
        su_shape = su_info.get("shape", [])
        if (
            su_info.get("dtype") != "U32"
            or not isinstance(su_shape, list)
            or len(su_shape) not in (1, 2)
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in su_shape)
        ):
            errors.append(f"{su_name}: referenced s_u must be 1D/2D U32, got ({su_info.get('dtype')}, {su_shape})")
            continue
        if len(su_shape) == 2 and int(su_shape[0]) != e_dim:
            errors.append(f"{su_name}: per-expert s_u shape[0]={su_shape[0]} != E={e_dim}")
            continue
        k_dim = int(su_shape[-1]) * 32
        if k_dim <= 0 or k_dim % 128 != 0:
            errors.append(f"{su_name}: K={k_dim} must be positive multiple of 128")
            continue
        n_cb = k_dim // 8

        if pfx in kind_map and kind_map[pfx] != "moe":
            errors.append(f"{pfx}: .trellis_flat requires kind='moe', got {kind_map[pfx]!r}")
        padded_shape = [e_dim, n_dim, k_dim]
        if pfx in orig_shapes:
            validate_orig_shape_fn(pfx, orig_shapes[pfx], padded_shape, errors)

        rk = f"{pfx}.expert_bpw_x2"
        ck = f"{pfx}.expert_codebook_id"
        if rk not in hdr or ck not in hdr:
            errors.append(f"{pfx}: .trellis_flat requires both {rk} and {ck}")
            continue
        for tkey in (rk, ck):
            ti = hdr[tkey]
            if not isinstance(ti, dict) or ti.get("dtype") != "U8" or ti.get("shape") != [e_dim]:
                errors.append(f"{tkey}: must be U8 [{e_dim}], got {ti!r}")
        if errors and any(e.startswith((f"{rk}:", f"{ck}:")) for e in errors):
            continue

        try:
            rates, cbs = read_per_expert_tables(path, hdr, data_start, pfx)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        expected_words = 0
        bad_pair = False
        for e_idx, (rx2, cid) in enumerate(zip(rates, cbs)):
            if not valid_bpw_codebook(rx2, cid):
                errors.append(f"{pfx}: expert {e_idx} has invalid (bpw_x2={rx2}, codebook_id={cid})")
                bad_pair = True
                break
            expected_words += n_rt * n_cb * 4 * rx2
        if bad_pair:
            continue
        if expected_words != total_words:
            errors.append(
                f"{pfx}.trellis_flat: word count {total_words} != derived sum {expected_words} from expert_bpw_x2"
            )
            continue

        rate_set = sorted(set(rates))
        cb_set = sorted(set(cbs))
        # Match CUDA runtime strictly: ragged projections must not carry scalar rate/cb metadata.
        if meta_rate is not None:
            errors.append(f"{pfx}: scalar bpw_x2={meta_rate} conflicts with ragged .trellis_flat projection (disallowed)")
        if rate_map_meta is not None and pfx in rate_map_meta:
            errors.append(f"{pfx}: bpw_x2_map_json[{pfx!r}] conflicts with ragged .trellis_flat projection (disallowed)")
        if meta_cb is not None:
            errors.append(f"{pfx}: scalar codebook_id={meta_cb} conflicts with ragged .trellis_flat projection (disallowed)")
        if cb_map is not None and pfx in cb_map:
            errors.append(f"{pfx}: codebook_map_json[{pfx!r}] conflicts with ragged .trellis_flat projection (disallowed)")

        flat_info[pfx] = {
            "shape": padded_shape,
            "bpw_x2_set": rate_set,
            "codebook_id_set": cb_set,
            "avg_bpw": round(sum(rates) / (2.0 * e_dim), 4),
            "trellis_words": total_words,
        }
    return flat_info


def build_v2_manifest_entry(
    *,
    pfx: str,
    shard_name: str,
    finfo: dict[str, Any],
    orig_shapes: dict[str, list[int]],
    su_aliases: dict[str, str],
) -> dict[str, Any]:
    """Build a `utq_config.json['tensors'][pfx]` entry for a `.trellis_flat` projection."""
    entry: dict[str, Any] = {
        "kind": "moe",
        "per_expert": True,
        "shape": list(finfo["shape"]),
        "bpw_x2_set": list(finfo["bpw_x2_set"]),
        "codebook_id_set": list(finfo["codebook_id_set"]),
        "avg_bpw": float(finfo["avg_bpw"]),
        "shard": shard_name,
    }
    if pfx in orig_shapes:
        entry["orig_shape"] = orig_shapes[pfx]
    if pfx in su_aliases:
        entry["signs_alias"] = su_aliases[pfx]
    return entry


def validate_manifest_v2_tensor(
    *,
    pfx: str,
    tinfo: dict[str, Any],
    sname: str,
    hdr: dict[str, Any],
    su_aliases: dict[str, dict[str, str]],
    orig_shapes: dict[str, dict[str, list[int]]],
    validate_orig_shape_fn: Any,
    errors: list[str],
    disk_flat_info: dict[str, Any] | None = None,
) -> None:
    """Validate a `per_expert=True` entry in `utq_config.json['tensors']` against its shard header."""
    if tinfo.get("kind") != "moe":
        errors.append(f"tensors[{pfx!r}]: per_expert tensor requires kind='moe', got {tinfo.get('kind')!r}")
    for suf in (".trellis_flat", ".scales", ".expert_bpw_x2", ".expert_codebook_id"):
        if f"{pfx}{suf}" not in hdr:
            errors.append(f"tensors[{pfx!r}]: missing {pfx}{suf} in {sname}")
    if f"{pfx}.scales" not in hdr:
        return
    sr_shape = hdr[f"{pfx}.scales"]["shape"]
    e_dim, n_dim = int(sr_shape[0]), int(sr_shape[1])

    su_alias = tinfo.get("signs_alias")
    shard_alias = su_aliases.get(sname, {}).get(pfx)
    su_target = su_alias if isinstance(su_alias, str) and su_alias else f"{pfx}.signs"
    if su_alias is not None and shard_alias != su_alias:
        errors.append(f"tensors[{pfx!r}]: manifest signs_alias={su_alias!r} != shard {shard_alias!r}")
    elif su_alias is None and f"{pfx}.signs" not in hdr and shard_alias is not None:
        errors.append(f"tensors[{pfx!r}]: shard uses signs_alias={shard_alias!r} omitted from manifest")

    su_info = hdr.get(su_target)
    if su_info is None:
        errors.append(f"tensors[{pfx!r}]: missing s_u target {su_target!r} in {sname}")
        return
    k_dim = int(su_info["shape"][-1]) * 32
    padded_shape = [e_dim, n_dim, k_dim]
    if tinfo.get("shape") is not None and list(tinfo["shape"]) != padded_shape:
        errors.append(f"tensors[{pfx!r}]: manifest shape {tinfo['shape']} != disk padded {padded_shape}")

    shard_orig = orig_shapes.get(sname, {}).get(pfx)
    if "orig_shape" in tinfo:
        validate_orig_shape_fn(pfx, tinfo["orig_shape"], padded_shape, errors)
        if shard_orig is not None and tinfo["orig_shape"] != shard_orig:
            errors.append(f"tensors[{pfx!r}]: manifest orig_shape={tinfo['orig_shape']!r} != shard {shard_orig!r}")
    elif shard_orig is not None:
        errors.append(f"tensors[{pfx!r}]: shard records orig_shape={shard_orig!r} omitted from manifest")

    rset = tinfo.get("bpw_x2_set")
    cset = tinfo.get("codebook_id_set")
    if not isinstance(rset, list) or not rset or not all(isinstance(x, int) and not isinstance(x, bool) for x in rset):
        errors.append(f"tensors[{pfx!r}]: per_expert tensor requires non-empty integer list 'bpw_x2_set'")
    elif disk_flat_info is not None and sorted(set(rset)) != list(disk_flat_info["bpw_x2_set"]):
        errors.append(
            f"tensors[{pfx!r}]: manifest bpw_x2_set={rset} != disk {disk_flat_info['bpw_x2_set']}"
        )
    if not isinstance(cset, list) or not cset or not all(isinstance(x, int) and not isinstance(x, bool) for x in cset):
        errors.append(f"tensors[{pfx!r}]: per_expert tensor requires non-empty integer list 'codebook_id_set'")
    elif disk_flat_info is not None and sorted(set(cset)) != list(disk_flat_info["codebook_id_set"]):
        errors.append(
            f"tensors[{pfx!r}]: manifest codebook_id_set={cset} != disk {disk_flat_info['codebook_id_set']}"
        )
