# SPDX-License-Identifier: Apache-2.0
"""Exact per-tier shard overhead, base-component byte, and fail-closed domain helpers for `exact_planner`."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Sequence

from .._core.paths import read_safetensors_header
from ..pack import decode_u8_b64
from ._helpers import _check_shard_gu_signs_shared

_GIB = float(1 << 30)
_SHARD_HEADER_PAD = 16384


def classify_roles(roles: Sequence[str]) -> tuple[str, str, str]:
    """Resolve `(gate_role, up_role, down_role)` from canonical `gate/up/down` or `w1/w3/w2`."""
    rset = set(roles)
    if {"gate_proj", "up_proj", "down_proj"}.issubset(rset):
        return "gate_proj", "up_proj", "down_proj"
    if {"w1", "w3", "w2"}.issubset(rset):
        return "w1", "w3", "w2"
    raise ValueError(f"Unsupported MoE projection roles for fused gate_up planning: {sorted(roles)}")


def source_shard_gu_signs_shared(src: dict[str, Any], lkey: str) -> bool:
    """Return True iff donor shard `(src, lkey)` proves shared `gate_proj`/`up_proj` sign storage."""
    sinfo = (src.get("shards") or {}).get(lkey)
    if not isinstance(sinfo, dict):
        return False
    if isinstance(sinfo.get("gu_signs_shared"), bool):
        return bool(sinfo["gu_signs_shared"])
    if str(src.get("source_kind")) == "local":
        ldir = src.get("local_dir")
        fn = sinfo.get("filename")
        if isinstance(ldir, str) and isinstance(fn, str):
            sp = pathlib.Path(ldir).expanduser() / fn
            if sp.is_file():
                hdr, _, _ = read_safetensors_header(sp)
                return _check_shard_gu_signs_shared(hdr)
    return False


def recipe_can_fuse_gu_status(recipe: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate rate/codebook equality AND donor sign ownership for fused `gate_up` across all layers."""
    layers = recipe.get("layers")
    sources = recipe.get("sources") or {}
    if not isinstance(layers, dict) or not layers:
        return False, "Recipe has no layers to verify can_fuse_gu"
    pair_to_sks: dict[tuple[int, int], list[str]] = {}
    for sk, d in sources.items():
        if isinstance(d, dict) and "bpw_x2" in d and "codebook_id" in d:
            pair_to_sks.setdefault((int(d["bpw_x2"]), int(d["codebook_id"])), []).append(str(sk))
    for lkey, lspec in sorted(layers.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
        mode = str(lspec.get("mode", ""))
        if mode == "whole_layer":
            sk = str(lspec.get("source") or "")
            if sk not in sources:
                return False, f"Layer {lkey}: unknown whole_layer source {sk!r}"
            if not source_shard_gu_signs_shared(sources[sk], lkey):
                return False, f"Layer {lkey}: whole_layer donor {sk!r} does not certify shared gate/up signs"
            continue
        pmap = lspec.get("projections")
        if not isinstance(pmap, dict):
            return False, f"Layer {lkey}: missing projections map"
        g_role, u_role, _ = classify_roles(list(pmap.keys()))
        gspec, uspec = pmap[g_role], pmap[u_role]
        if gspec != uspec:
            return False, f"Layer {lkey}: can_fuse_gu violated ({g_role} != {u_role})"
        used_sks: set[str] = set()
        if isinstance(gspec, str):
            used_sks.add(gspec)
        elif isinstance(gspec, dict):
            rates = decode_u8_b64(gspec["expert_bpw_x2_b64"])
            cbs = decode_u8_b64(gspec["expert_codebook_id_b64"])
            if len(rates) != len(cbs):
                return False, f"Layer {lkey}: mismatched expert_bpw_x2/expert_codebook_id lengths"
            for r, c in set(zip(rates, cbs)):
                cands = pair_to_sks.get((int(r), int(c))) or []
                if not cands:
                    return False, f"Layer {lkey}: no donor source matches pair {(int(r), int(c))}"
                used_sks.update(cands)
        else:
            return False, f"Layer {lkey}: unsupported projection spec type"
        for sk in sorted(used_sks):
            if sk not in sources or not source_shard_gu_signs_shared(sources[sk], lkey):
                return False, f"Layer {lkey}: donor {sk!r} does not certify shared gate/up signs"
    return True, None


def validate_exact_budget(
    target_bytes: int | None,
    target_gib: float | None,
    fixed_non_routed_bytes: int,
    kv_gib: float,
    fixed_overhead_gib: float,
) -> tuple[int, float]:
    if (target_bytes is None) == (target_gib is None):
        raise ValueError("Specify exactly one of target_bytes (int) or target_gib (float)")
    if target_bytes is not None:
        if not isinstance(target_bytes, int) or isinstance(target_bytes, bool) or target_bytes <= 0:
            raise ValueError(f"target_bytes must be a positive integer, got {target_bytes!r}")
        req_bytes = int(target_bytes)
        req_gib = req_bytes / _GIB
    else:
        assert target_gib is not None
        if not math.isfinite(float(target_gib)) or float(target_gib) <= 0.0:
            raise ValueError(f"target_gib must be positive and finite, got {target_gib!r}")
        req_gib = float(target_gib)
        req_bytes = int(round(req_gib * _GIB))
    if fixed_non_routed_bytes < 0:
        raise ValueError(f"fixed_non_routed_bytes must be >= 0, got {fixed_non_routed_bytes!r}")
    if not math.isfinite(float(kv_gib)) or float(kv_gib) < 0.0:
        raise ValueError(f"kv_gib must be finite and >= 0, got {kv_gib!r}")
    if not math.isfinite(float(fixed_overhead_gib)) or float(fixed_overhead_gib) < 0.0:
        raise ValueError(f"fixed_overhead_gib must be finite and >= 0, got {fixed_overhead_gib!r}")
    return req_bytes, req_gib


def resolve_component_bytes(selected_components: dict[str, dict[str, Any]]) -> int:
    """Return exact integer bytes for selected `base_components` (preferring `resident_bytes` if present)."""
    total = 0
    for cspec in selected_components.values():
        if not isinstance(cspec, dict):
            continue
        rb = cspec.get("resident_bytes")
        if isinstance(rb, int) and not isinstance(rb, bool) and rb >= 0:
            total += int(rb)
        else:
            total += int(round(float(cspec.get("resident_gib", 0.0)) * _GIB))
    return total


def _donor_routed_meta_bytes(
    lkey: str,
    sources: Sequence[dict[str, Any]],
    source_stats: dict[str, Any],
    source_keys: Sequence[str],
    roles_by_layer: dict[str, tuple[str, str, str]],
) -> int:
    """Estimate routed `.scales`, deduplicated `.signs`, and 16 KiB header growth absent from a dense-only carrier."""
    max_local_meta: int | None = None
    for src in sources:
        if str(src.get("source_kind")) != "local":
            continue
        ldir = src.get("local_dir")
        sinfo = (src.get("shards") or {}).get(lkey)
        fn = sinfo.get("filename") if isinstance(sinfo, dict) else None
        if not (isinstance(ldir, str) and isinstance(fn, str)):
            continue
        donor_path = pathlib.Path(ldir).expanduser() / fn
        if not donor_path.is_file():
            continue
        dhdr, _, _ = read_safetensors_header(donor_path)
        d_su_al = json.loads((dhdr.get("__metadata__") or {}).get("signs_alias_json", "{}"))
        routed_prefixes: list[str] = []
        for k, v in dhdr.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            if k.endswith(".trellis") and len(v.get("shape") or []) == 4:
                routed_prefixes.append(k[: -len(".trellis")])
            elif k.endswith(".trellis_flat"):
                routed_prefixes.append(k[: -len(".trellis_flat")])
        routed_meta = 0
        seen_signs: set[str] = set()
        for rpfx in sorted(set(routed_prefixes)):
            sc_entry = dhdr.get(f"{rpfx}.scales")
            if isinstance(sc_entry, dict):
                offs = sc_entry.get("data_offsets") or [0, 0]
                routed_meta += max(0, int(offs[1]) - int(offs[0]))
            su_key = f"{rpfx}.signs" if f"{rpfx}.signs" in dhdr else d_su_al.get(rpfx)
            if su_key and su_key not in seen_signs and isinstance(dhdr.get(su_key), dict):
                seen_signs.add(su_key)
                offs = dhdr[su_key].get("data_offsets") or [0, 0]
                routed_meta += max(0, int(offs[1]) - int(offs[0]))
        max_local_meta = routed_meta if max_local_meta is None else max(max_local_meta, routed_meta)
    if max_local_meta is not None:
        return max_local_meta + (_SHARD_HEADER_PAD if max_local_meta > 0 else 0)
    if source_keys and source_keys[0] in source_stats and lkey in roles_by_layer:
        p0 = source_stats[source_keys[0]]
        lay_map = p0["layers"] if ("layers" in p0 and lkey not in p0) else p0
        projs = lay_map[lkey]["projections"]
        roles = roles_by_layer[lkey]
        scales_b = sum(
            int(sh[0]) * int(sh[1]) * 4
            for r in roles
            for sh in [projs[r].get("shape") or [0, 0, 0]]
            if len(sh) >= 2
        )
        shared_gu = bool(sources and all(source_shard_gu_signs_shared(s, lkey) for s in sources))
        sign_roles = (roles[0], roles[2]) if (shared_gu and len(roles) >= 3) else roles
        signs_b = sum(
            int(sh[0]) * ((int(sh[2]) + 31) // 32) * 4
            for r in sign_roles
            for sh in [projs[r].get("shape") or [0, 0, 0]]
            if len(sh) >= 3
        )
        routed_meta = scales_b + signs_b
        return routed_meta + (_SHARD_HEADER_PAD if routed_meta > 0 else 0)
    return 0


def resolve_dense_carrier_overheads(
    dense_carrier_dir: str | pathlib.Path | None,
    common_layers: Sequence[str],
    sources: Sequence[dict[str, Any]],
    source_stats: dict[str, Any],
    source_keys: Sequence[str],
    roles_by_layer: dict[str, tuple[str, str, str]],
    *,
    layer_paths_by_layer: dict[str, pathlib.Path] | None = None,
) -> dict[str, int] | None:
    """Measure exact per-layer non-trellis shard overhead from a local `--dense-carrier` or `--local-checkpoint` dir."""
    if dense_carrier_dir is None and layer_paths_by_layer is None:
        return None
    cdir = pathlib.Path(dense_carrier_dir).expanduser().resolve() if dense_carrier_dir is not None else None
    if cdir is not None and not cdir.is_dir():
        raise FileNotFoundError(f"Dense carrier directory does not exist: {cdir}")
    out: dict[str, int] = {}
    for lkey in common_layers:
        if layer_paths_by_layer is not None and lkey in layer_paths_by_layer:
            sp = layer_paths_by_layer[lkey]
        else:
            assert cdir is not None
            fn = str(sources[0]["shards"][lkey]["filename"])
            sp = cdir / fn
        if not sp.is_file():
            raise FileNotFoundError(f"Dense carrier missing shard for layer {lkey}: {sp}")
        hdr, _, _ = read_safetensors_header(sp)
        routed_var_bytes = 0
        for k, v in hdr.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            shp = v.get("shape") or []
            offs = v.get("data_offsets") or [0, 0]
            span = max(0, int(offs[1]) - int(offs[0]))
            if (k.endswith(".trellis") and len(shp) == 4) or k.endswith(
                (".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id")
            ):
                routed_var_bytes += span
        # A dense-only carrier contributes its entire file plus the donor's routed scales/signs.
        extra_meta = (
            _donor_routed_meta_bytes(lkey, sources, source_stats, source_keys, roles_by_layer)
            if routed_var_bytes == 0
            else 0
        )
        out[lkey] = max(_SHARD_HEADER_PAD, int(sp.stat().st_size) - routed_var_bytes + extra_meta)
    return out


def compute_layer_shard_overheads(
    *,
    sources: Sequence[dict[str, Any]],
    common_layers: Sequence[str],
    e_by_layer: dict[str, int],
    step_bytes_lr: dict[str, tuple[int, int, int]],
    bpw_x2s: Sequence[int],
    roles_by_layer: dict[str, tuple[str, str, str]],
    layer_projs_fn: Any,
    source_keys: Sequence[str],
    moe_only_overhead: bool,
    carrier_ov_by_layer: dict[str, int] | None = None,
) -> tuple[dict[str, list[int]], dict[str, int], dict[str, list[int]]]:
    """Compute per-layer per-tier non-trellis shard overhead, minimum base overhead, and per-tier excess bytes."""
    n_tiers = len(sources)
    shard_ov_by_tier: dict[str, list[int]] = {}
    base_ov: dict[str, int] = {}
    ov_extra: dict[str, list[int]] = {}

    for lkey in common_layers:
        e_dim = e_by_layer[lkey]
        step_sum = sum(step_bytes_lr[lkey])
        if carrier_ov_by_layer is not None:
            c_ov = int(carrier_ov_by_layer[lkey])
            ovs = [c_ov] * n_tiers
        elif moe_only_overhead:
            p0 = layer_projs_fn(source_keys[0], lkey)
            roles = roles_by_layer[lkey]
            sc_bytes = sum(e_dim * int((p0[r].get("shape") or [e_dim, 0, 0])[1]) * 4 for r in roles)
            ovs = [sc_bytes + _SHARD_HEADER_PAD] * n_tiers
        else:
            ovs = []
            for ti, src in enumerate(sources):
                tr_b = e_dim * step_sum * int(bpw_x2s[ti])
                ovs.append(max(_SHARD_HEADER_PAD, int(src["shards"][lkey]["size_bytes"]) - tr_b))
        b_ov = min(ovs)
        shard_ov_by_tier[lkey] = ovs
        base_ov[lkey] = b_ov
        ov_extra[lkey] = [v - b_ov for v in ovs]
    return shard_ov_by_tier, base_ov, ov_extra


def compute_effective_gcd(
    all_steps: Sequence[int],
    ov_extra: dict[str, list[int]],
    common_layers: Sequence[str],
) -> tuple[int, int, bool]:
    """Choose DP byte quantum `eff_gcd` preserving exactness for aligned dense overhead deltas."""
    base_gcd = math.gcd(*all_steps)
    nz_extras = [v for row in ov_extra.values() for v in row if v > 0]
    if nz_extras:
        cand_gcd = math.gcd(base_gcd, *nz_extras)
        eff_gcd = cand_gcd if cand_gcd * 4 >= base_gcd else base_gcd
    else:
        eff_gcd = base_gcd
    max_rem_sum = sum(max((v % eff_gcd) for v in ov_extra[lk]) for lk in common_layers)
    exact_rem_mode = max_rem_sum <= 65536
    return eff_gcd, max_rem_sum, exact_rem_mode


def split_extra_ov(extra_b: int, eff_gcd: int, exact_rem_mode: bool) -> tuple[int, int]:
    """Split extra shard overhead bytes into `(q_units, rem_bytes)` for exact DP accounting."""
    if extra_b <= 0:
        return 0, 0
    if exact_rem_mode:
        return divmod(extra_b, eff_gcd)
    return (extra_b + eff_gcd - 1) // eff_gcd, 0


def validate_requested_domains(
    index_doc: dict[str, Any],
    domain_blend: dict[str, float],
    common_layers: Sequence[str],
    router_profile: dict[str, Any] | None,
) -> None:
    """Fail closed when any explicitly requested non-`general` domain profile is missing or incomplete."""
    if router_profile is not None:
        return
    dprofs = index_doc.get("domain_profiles")
    dprofs_map = dprofs if isinstance(dprofs, dict) else {}
    avail = sorted(dprofs_map.keys())
    for dname in domain_blend:
        dprof = dprofs_map.get(dname)
        if not isinstance(dprof, dict):
            if dname == "general":
                continue
            raise ValueError(
                f"Requested --domain profile {dname!r} not found in utq_index.domain_profiles "
                f"(available: {avail})"
            )
        layers_map = dprof.get("layers")
        if not isinstance(layers_map, dict):
            raise ValueError(
                f"Domain profile {dname!r} in utq_index.domain_profiles has no 'layers' mapping (available: {avail})"
            )
        missing_layers = [lk for lk in common_layers if not isinstance(layers_map.get(lk), dict)]
        if missing_layers:
            raise ValueError(
                f"Domain profile {dname!r} is incomplete across layers: missing {missing_layers[:5]} "
                f"({len(missing_layers)}/{len(common_layers)} layers missing; available: {avail})"
            )


def combine_layers_dp_numpy(
    layer_curves: list[list[float]],
    layer_buckets: list[list[int]],
    global_cap: int,
    *,
    inf: float,
    tie_tol: float,
) -> tuple[list[float], list[int], list[list[int]]] | None:
    """Optional NumPy vectorized backend for `combine_layers_dp` with identical tie-breaking."""
    try:
        import numpy as np
    except ImportError:
        return None
    n_layers = len(layer_curves)
    width = global_cap + 1
    big_b = 10**9
    cur = np.full(width, inf, dtype=np.float64)
    cur_b = np.full(width, big_b, dtype=np.int64)
    cur[0] = 0.0
    cur_b[0] = 0
    cur_max = 0
    backptr: list[list[int]] = []
    for l_idx in range(n_layers):
        cl = layer_curves[l_idx]
        bl = layer_buckets[l_idx]
        valid_js = [jl for jl, v in enumerate(cl) if v < 1e200]
        if not valid_js:
            raise ValueError(f"Layer index {l_idx} has no feasible states under the budget cap")
        nxt_max = min(global_cap, cur_max + valid_js[-1])
        nxt = np.full(nxt_max + 1, inf, dtype=np.float64)
        nxt_b = np.full(nxt_max + 1, big_b, dtype=np.int64)
        bp = np.full(nxt_max + 1, -1, dtype=np.int32)
        src_valid = cur[: cur_max + 1] < 1e200
        for jl in valid_js:
            lim = min(cur_max, global_cap - jl)
            if lim < 0:
                continue
            vl = cl[jl]
            kl = bl[jl]
            cand = cur[: lim + 1] + vl
            cand_b = cur_b[: lim + 1] + kl
            dst = nxt[jl : jl + lim + 1]
            dst_b = nxt_b[jl : jl + lim + 1]
            better = src_valid[: lim + 1] & (
                (cand < dst - tie_tol) | ((np.abs(cand - dst) <= tie_tol) & (cand_b < dst_b))
            )
            if np.any(better):
                dst[better] = cand[better]
                dst_b[better] = cand_b[better]
                bp[jl : jl + lim + 1][better] = jl
        cur[: nxt_max + 1] = nxt
        cur_b[: nxt_max + 1] = nxt_b
        if nxt_max + 1 < width:
            cur[nxt_max + 1 :] = inf
            cur_b[nxt_max + 1 :] = big_b
        cur_max = nxt_max
        backptr.append(bp.tolist())
    return cur.tolist(), cur_b.tolist(), backptr


__all__ = [
    "classify_roles",
    "combine_layers_dp_numpy",
    "compute_effective_gcd",
    "compute_layer_shard_overheads",
    "recipe_can_fuse_gu_status",
    "resolve_component_bytes",
    "resolve_dense_carrier_overheads",
    "source_shard_gu_signs_shared",
    "split_extra_ov",
    "validate_exact_budget",
    "validate_requested_domains",
]
