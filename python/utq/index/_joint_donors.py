# SPDX-License-Identifier: Apache-2.0
"""Dense, `embed_tokens`, and `lm_head` donor discovery & distortion calibration for joint UTQ mixing."""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import statistics
from typing import Any, Sequence

from .._core.paths import read_safetensors_header
from ..pack import UTQ_RECIPE_SCHEMA, canonical_json_sha256, encode_u8_b64
from ..pack.index_schemas import budget_component_warnings
from ._exact_budget import compute_layer_shard_overheads, recipe_can_fuse_gu_status, resolve_dense_carrier_overheads
from ._exact_dp import _INF, _TIE_TOL, reconstruct_k2, solve_layer_subset_dp
from ._helpers import _sha256_file
from ._rate_compat import default_mix_codebook, valid_mix_bpw_codebook, validate_recipe_doc_compat

_GIB = float(1 << 30)

_AUX_FILES: dict[str, str] = {
    "embed": "model-utq-embed.safetensors",
    "lm_head": "model-utq-lm_head.safetensors",
}

EMPIRICAL_CURVE_1_6: dict[int, float] = {
    2: 10.5000,
    3: 4.6000,
    4: 2.1000,
    5: 1.0000,
    6: 0.5150,
    7: 0.2652,
    8: 0.1366,
    9: 0.0703,
    10: 0.0362,
    11: 0.0186,
    12: 0.0096,
    # Measured gauss1024_i8 SNR approaches the signed int8 grid floor above 7 bpw.
    13: 0.0052,
    14: 0.0035,
    15: 0.00335,
    16: 0.00334,
}


@dataclasses.dataclass(frozen=True)
class AuxDonorSpec:
    """One candidate `embed_tokens` or `lm_head` safetensors donor for joint byte-budget allocation."""

    key: str
    bpw_x2: int
    codebook_id: int
    size_bytes: int
    loss: float | None = None
    path: str | None = None
    sha256: str | None = None
    resident_bytes: int | None = None

    @property
    def cost_bytes(self) -> int:
        """Keep the file size pin independent of the tuning budget."""
        return self.size_bytes if self.resident_bytes is None else self.resident_bytes


@dataclasses.dataclass(frozen=True)
class DenseDonorSpec:
    """One candidate per-layer dense-carrier donor for joint byte-budget allocation."""

    key: str
    bpw_x2: int
    codebook_id: int
    layer_bytes: dict[str, int]
    layer_losses: dict[str, float] | None = None
    local_dir: str | None = None
    layer_shas: dict[str, str] | None = None
    layer_bpw_x2: dict[str, int] | None = None


def _detect_3d_rate_cb(shard_path: pathlib.Path) -> tuple[int, int] | None:
    hdr, _, _ = read_safetensors_header(shard_path)
    meta = hdr.get("__metadata__", {}) or {}
    rm = json.loads(meta.get("bpw_x2_map_json", "{}")) if "bpw_x2_map_json" in meta else {}
    cm = json.loads(meta.get("codebook_map_json", "{}")) if "codebook_map_json" in meta else {}
    counts: dict[tuple[int, int], int] = {}
    for k, v in hdr.items():
        if k == "__metadata__" or not isinstance(v, dict) or not k.endswith(".trellis"):
            continue
        sh = v.get("shape") or []
        if len(sh) != 3:
            continue
        pfx = k.removesuffix(".trellis")
        rx2 = int(rm.get(pfx, int(sh[-1]) // 4))
        cb = int(cm.get(pfx, meta.get("codebook_id", default_mix_codebook(rx2))))
        counts[(rx2, cb)] = counts.get((rx2, cb), 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def discover_dense_donors(
    donor_specs: Sequence[DenseDonorSpec | str | pathlib.Path],
    common_layers: Sequence[str],
    sources: Sequence[dict[str, Any]],
    source_stats: dict[str, Any],
    source_keys: Sequence[str],
    roles_by_layer: dict[str, tuple[str, str, str]],
    *,
    skip_missing_dense: bool = False,
) -> list[DenseDonorSpec]:
    """Normalize explicit `DenseDonorSpec` objects or inspect local UTQ dense-carrier donor directories."""
    out: list[DenseDonorSpec] = []
    seen_dirs: set[str] = set()
    used_keys: set[str] = set()
    for item in donor_specs:
        if isinstance(item, DenseDonorSpec):
            if not valid_mix_bpw_codebook(item.bpw_x2, item.codebook_id):
                raise ValueError(f"Dense donor {item.key!r}: invalid (bpw_x2={item.bpw_x2}, cb={item.codebook_id})")
            missing = [lk for lk in common_layers if lk not in item.layer_bytes]
            if missing:
                raise ValueError(f"Dense donor {item.key!r} missing layer_bytes for {missing[:4]}")
            out.append(item)
            used_keys.add(item.key)
            continue
        ddir = pathlib.Path(item).expanduser().resolve()
        if not ddir.is_dir():
            raise FileNotFoundError(f"Dense donor directory does not exist: {ddir}")
        dkey_path = str(ddir)
        if dkey_path in seen_dirs:
            continue
        first_fn = str(sources[0]["shards"][common_layers[0]]["filename"])
        first_sp = ddir / first_fn
        if not first_sp.is_file():
            if skip_missing_dense:
                continue
            raise FileNotFoundError(f"Dense donor missing shard {first_sp}")
        pair = _detect_3d_rate_cb(first_sp)
        if pair is None:
            if skip_missing_dense:
                continue
            raise ValueError(f"Dense donor {ddir} contains no 3D dense .trellis tensors in {first_fn}")
        rx2, cb = pair
        if not valid_mix_bpw_codebook(rx2, cb):
            raise ValueError(f"Dense donor {ddir}: invalid 3D dense (bpw_x2={rx2}, cb={cb})")
        ov = resolve_dense_carrier_overheads(ddir, common_layers, sources, source_stats, source_keys, roles_by_layer)
        assert ov is not None
        base_key = f"dense_r{rx2}_cb{cb}"
        kname = base_key if base_key not in used_keys else f"{base_key}_{len(out)}"
        used_keys.add(kname)
        seen_dirs.add(dkey_path)
        layer_shas = {
            lk: _sha256_file(ddir / str(sources[0]["shards"][lk]["filename"]))
            for lk in common_layers
            if (ddir / str(sources[0]["shards"][lk]["filename"])).is_file()
        }
        out.append(DenseDonorSpec(key=kname, bpw_x2=rx2, codebook_id=cb, layer_bytes=ov, local_dir=dkey_path, layer_shas=layer_shas))
    out.sort(key=lambda d: (d.bpw_x2, d.codebook_id, d.key))
    return out


def discover_aux_donors(
    donor_specs: Sequence[AuxDonorSpec | str | pathlib.Path],
    kind: str,
    *,
    skip_missing: bool = False,
) -> list[AuxDonorSpec]:
    """Normalize explicit `AuxDonorSpec` objects or inspect local `embed`/`lm_head` safetensors donors."""
    fname = _AUX_FILES[kind]
    out: list[AuxDonorSpec] = []
    seen_paths: set[str] = set()
    used_keys: set[str] = set()
    for item in donor_specs:
        if isinstance(item, AuxDonorSpec):
            if not 0 < item.cost_bytes <= item.size_bytes or not valid_mix_bpw_codebook(item.bpw_x2, item.codebook_id):
                raise ValueError(f"{kind} donor {item.key!r}: invalid size or (bpw_x2, codebook_id)")
            out.append(item)
            used_keys.add(item.key)
            continue
        p = pathlib.Path(item).expanduser().resolve()
        fpath = (p / fname) if p.is_dir() else p
        if not fpath.is_file():
            if skip_missing:
                continue
            raise FileNotFoundError(f"{kind} donor file not found: {fpath}")
        pkey = str(fpath)
        if pkey in seen_paths:
            continue
        pair = _detect_3d_rate_cb(fpath)
        if pair is None:
            raise ValueError(f"{kind} donor {fpath} has no 3D UTQ .trellis tensor")
        rx2, cb = pair
        if not valid_mix_bpw_codebook(rx2, cb):
            raise ValueError(f"{kind} donor {fpath}: invalid (bpw_x2={rx2}, cb={cb})")
        base_key = f"{kind}_r{rx2}_cb{cb}"
        kname = base_key if base_key not in used_keys else f"{base_key}_{len(out)}"
        used_keys.add(kname)
        seen_paths.add(pkey)
        out.append(AuxDonorSpec(
            key=kname, bpw_x2=rx2, codebook_id=cb,
            size_bytes=int(fpath.stat().st_size), path=pkey, sha256=_sha256_file(fpath),
        ))
    out.sort(key=lambda a: (a.bpw_x2, a.codebook_id, a.size_bytes, a.key))
    return out


def calibrate_herr_scale(h_star: dict[str, list[list[list[float]]]], bpw_x2s: Sequence[int]) -> float:
    """Estimate median scaling ratio mapping `EMPIRICAL_CURVE_1_6` into `h_star` units."""
    ratios: list[float] = []
    for l_h in h_star.values():
        for e_h in l_h:
            for r_h in e_h:
                for ti, rx2 in enumerate(bpw_x2s):
                    c = EMPIRICAL_CURVE_1_6.get(int(rx2))
                    if c and r_h[ti] > 0.0 and math.isfinite(r_h[ti]):
                        ratios.append(r_h[ti] / c)
    return float(statistics.median(ratios)) if ratios else 1.0


def pareto_aux_pairs(
    embed_opts: Sequence[tuple[AuxDonorSpec | None, int, float]],
    lm_opts: Sequence[tuple[AuxDonorSpec | None, int, float]],
    max_aux_bytes: int,
) -> list[tuple[AuxDonorSpec | None, AuxDonorSpec | None, int, float]]:
    """Return byte-sorted Pareto-undominated `(embed, lm_head, total_bytes, total_loss)` choices."""
    raw = [
        (e_d, h_d, eb + hb, el + hl)
        for e_d, eb, el in embed_opts
        for h_d, hb, hl in lm_opts
        if eb + hb <= max_aux_bytes
    ]
    raw.sort(key=lambda t: (t[2], t[3]))
    pruned: list[tuple[AuxDonorSpec | None, AuxDonorSpec | None, int, float]] = []
    best_l = _INF
    for item in raw:
        if item[3] < best_l - _TIE_TOL:
            pruned.append(item)
            best_l = item[3]
    return pruned


def resolve_joint_donor_pool(
    *,
    dense_donors: Sequence[DenseDonorSpec | str | pathlib.Path] | None,
    embed_donors: Sequence[AuxDonorSpec | str | pathlib.Path] | None,
    lm_head_donors: Sequence[AuxDonorSpec | str | pathlib.Path] | None,
    auto_discover_donors: bool,
    common_layers: Sequence[str],
    sources: Sequence[dict[str, Any]],
    source_stats: dict[str, Any],
    source_keys: Sequence[str],
    bpw_x2s: Sequence[int],
    cb_ids: Sequence[int],
    roles_by_layer: dict[str, tuple[str, str, str]],
    e_by_layer: dict[str, int],
    step_bytes_lr: dict[str, tuple[int, int, int]],
    lprojs_fn: Any,
    scale_h: float,
    dense_weight: float,
    embed_weight: float | None,
    lm_head_weight: float | None,
) -> tuple[
    list[DenseDonorSpec],
    bool,
    dict[str, list[float]],
    list[tuple[AuxDonorSpec | None, int, float]],
    list[tuple[AuxDonorSpec | None, int, float]],
]:
    """Resolve and calibrate all dense, `embed_tokens`, and `lm_head` donor options."""
    local_src_dirs = [
        d["local_dir"] for d in sources
        if str(d.get("source_kind")) == "local" and d.get("local_dir") and pathlib.Path(d["local_dir"]).is_dir()
    ]
    resolved_dense: list[DenseDonorSpec] = []
    if dense_donors is not None:
        resolved_dense = discover_dense_donors(
            dense_donors, common_layers, sources, source_stats, source_keys, roles_by_layer
        )
    elif auto_discover_donors and local_src_dirs:
        resolved_dense = discover_dense_donors(
            local_src_dirs, common_layers, sources, source_stats, source_keys, roles_by_layer, skip_missing_dense=True
        )
    has_explicit_dense = bool(resolved_dense)
    if not resolved_dense:
        _, base_ov_s, _ = compute_layer_shard_overheads(
            sources=sources, common_layers=common_layers, e_by_layer=e_by_layer, step_bytes_lr=step_bytes_lr,
            bpw_x2s=bpw_x2s, roles_by_layer=roles_by_layer, layer_projs_fn=lprojs_fn,
            source_keys=source_keys, moe_only_overhead=False,
        )
        resolved_dense = [
            DenseDonorSpec(
                key="fixed_carrier", bpw_x2=bpw_x2s[0], codebook_id=cb_ids[0],
                layer_bytes=base_ov_s, layer_losses={lk: 0.0 for lk in common_layers},
            )
        ]

    search_aux_dirs = [d.local_dir for d in resolved_dense if d.local_dir] + local_src_dirs
    res_embed = (
        discover_aux_donors(embed_donors, "embed") if embed_donors is not None
        else (discover_aux_donors(search_aux_dirs, "embed", skip_missing=True) if auto_discover_donors else [])
    )
    res_lm = (
        discover_aux_donors(lm_head_donors, "lm_head") if lm_head_donors is not None
        else (discover_aux_donors(search_aux_dirs, "lm_head", skip_missing=True) if auto_discover_donors else [])
    )

    avg_moe_step = max(
        1.0,
        sum(e_by_layer[lk] * sum(step_bytes_lr[lk]) for lk in common_layers) / float(max(1, len(common_layers))),
    )

    def _aux_step_ratio(cands: Sequence[AuxDonorSpec]) -> float:
        if len(cands) >= 2:
            steps = [
                (cands[i + 1].cost_bytes - cands[i].cost_bytes) / float(cands[i + 1].bpw_x2 - cands[i].bpw_x2)
                for i in range(len(cands) - 1)
                if cands[i + 1].bpw_x2 > cands[i].bpw_x2 and cands[i + 1].cost_bytes > cands[i].cost_bytes
            ]
            if steps:
                return max(0.05, float(statistics.median(steps)) / avg_moe_step)
        if cands:
            return max(0.05, (cands[0].cost_bytes / float(max(1, cands[0].bpw_x2))) / avg_moe_step)
        return 1.0

    emb_w = float(embed_weight) if embed_weight is not None else 4.0 * _aux_step_ratio(res_embed)
    lm_w = float(lm_head_weight) if lm_head_weight is not None else 18.0 * _aux_step_ratio(res_lm)
    embed_opts: list[tuple[AuxDonorSpec | None, int, float]] = (
        [
            (e, e.cost_bytes, float(e.loss) if e.loss is not None else emb_w * scale_h * EMPIRICAL_CURVE_1_6[e.bpw_x2])
            for e in res_embed
        ]
        if res_embed else [(None, 0, 0.0)]
    )
    lm_opts: list[tuple[AuxDonorSpec | None, int, float]] = (
        [
            (h, h.cost_bytes, float(h.loss) if h.loss is not None else lm_w * scale_h * EMPIRICAL_CURVE_1_6[h.bpw_x2])
            for h in res_lm
        ]
        if res_lm else [(None, 0, 0.0)]
    )
    dense_losses: dict[str, list[float]] = {
        lk: [
            float(d.layer_losses[lk]) if (d.layer_losses is not None and lk in d.layer_losses)
            else float(dense_weight) * scale_h * EMPIRICAL_CURVE_1_6[(d.layer_bpw_x2 or {}).get(lk, d.bpw_x2)]
            for d in resolved_dense
        ]
        for lk in common_layers
    }
    return resolved_dense, has_explicit_dense, dense_losses, embed_opts, lm_opts


def reconstruct_joint_layer_units(
    u_mults: list[int],
    u_losses: list[list[float]],
    bpw_x2s: Sequence[int],
    base_rx2: int,
    sub: tuple[int, ...],
    uv: tuple[int, int] | None,
    j_moe: int,
    e_dim: int,
    tie_mode: str,
) -> list[int]:
    """Reconstruct per-unit tier indices from a chosen joint layer DP state."""
    if len(sub) == 1:
        return [sub[0]] * len(u_mults)
    if len(sub) == 2:
        assert uv is not None
        s0, s1 = sub
        if bpw_x2s[s1] == bpw_x2s[s0]:
            if tie_mode == "gud":
                return [s0 if ul[s0] <= ul[s1] else s1 for ul in u_losses]
            gm, dm = uv
            ug, ud = u_losses[:e_dim], u_losses[e_dim:]
            gp = [sub[gm]] * e_dim if gm >= 0 else [s0 if ul[s0] <= ul[s1] else s1 for ul in ug]
            dp = [sub[dm]] * e_dim if dm >= 0 else [s0 if ul[s0] <= ul[s1] else s1 for ul in ud]
            return gp + dp
        return reconstruct_k2([[ul[s0], ul[s1]] for ul in u_losses], (s0, s1), uv, tie_mode=tie_mode)
    deltas = [bpw_x2s[t] - bpw_x2s[sub[0]] for t in sub]
    sub_l = [[ul[t] for t in sub] for ul in u_losses]
    j_off = sum(u_mults) * (bpw_x2s[sub[0]] - base_rx2)

    def _bt(mults: list[int], losses: list[list[float]], target_j: int) -> list[int]:
        _, bps = solve_layer_subset_dp(mults, losses, deltas, target_j, record_backptr=True)
        assert bps is not None
        out_t = [sub[0]] * len(mults)
        rem = target_j
        for i in range(len(mults) - 1, -1, -1):
            tl = bps[i][rem]
            out_t[i] = sub[tl]
            rem -= mults[i] * deltas[tl]
        return out_t

    if tie_mode == "gud" or uv is None:
        return _bt(u_mults, sub_l, j_moe - j_off)
    gs, ds = uv
    um_g, um_d, sl_g, sl_d = u_mults[:e_dim], u_mults[e_dim:], sub_l[:e_dim], sub_l[e_dim:]
    gp = [sub[-1 - gs]] * e_dim if gs < 0 else _bt(um_g, sl_g, gs)
    dp = [sub[-1 - ds]] * e_dim if ds < 0 else _bt(um_d, sl_d, ds)
    return gp + dp


def assemble_joint_recipe(
    *,
    index_doc: dict[str, Any],
    authors: set[str],
    common_layers: Sequence[str],
    sources: Sequence[dict[str, Any]],
    source_keys: Sequence[str],
    bpw_x2s: Sequence[int],
    cb_ids: Sequence[int],
    roles_by_layer: dict[str, tuple[str, str, str]],
    e_by_layer: dict[str, int],
    step_bytes_lr: dict[str, tuple[int, int, int]],
    param_per_er: dict[str, tuple[float, float, float]],
    layer_unit_mults: list[list[int]],
    layer_unit_losses: list[list[list[float]]],
    resolved_dense: Sequence[DenseDonorSpec],
    has_explicit_dense: bool,
    best_base_rx2: int,
    chosen_jm: Sequence[tuple[int, int]],
    best_meta: Sequence[Sequence[Sequence[tuple[int, tuple[int, ...], tuple[int, int] | None, int]]]],
    chosen_e: AuxDonorSpec | None,
    chosen_h: AuxDonorSpec | None,
    selected_components: dict[str, Any],
    comp_bytes: int,
    fixed_non_routed_bytes: int,
    kv_gib: float,
    fixed_overhead_gib: float,
    req_target_bytes: int,
    req_target_gib: float,
    tie_mode: str,
    max_k: int,
    max_rates: int | None,
    rare_prior: float,
    imputed_curves: int,
    marginals: Sequence[float],
    metric_source: str,
    domain_blend: dict[str, float],
    include_ragged_u8_overhead: bool,
    allow_local: bool,
    cand_done: int,
    direct: Sequence[tuple[int, list[int]]] | None = None,
) -> dict[str, Any]:
    """Reconstruct exact layers, assert strict byte cap, validate, and seal a joint `utq.recipe.v1`."""
    layers_recipe, layer_dense_donor, layer_dense_bytes = {}, {}, {}
    used_trellis = used_ragged = used_dense = 0
    total_w_rx2 = total_pw = 0.0
    max_layer_buckets, active_tier_keys = 1, set()
    for l_idx, lk in enumerate(common_layers):
        e_dim = e_by_layer[lk]
        if direct is not None:
            di, unit_t = direct[l_idx]
        else:
            jl, sid = chosen_jm[l_idx]
            di, sub, uv, jm = best_meta[l_idx][jl][sid]
            unit_t = reconstruct_joint_layer_units(
                layer_unit_mults[l_idx], layer_unit_losses[l_idx], bpw_x2s, best_base_rx2, sub, uv, jm, e_dim, tie_mode
            )
        dspec = resolved_dense[di]
        layer_dense_donor[lk], layer_dense_bytes[lk] = dspec.key, int(dspec.layer_bytes[lk])
        used_dense += int(dspec.layer_bytes[lk])
        g_r, u_r, d_r = roles_by_layer[lk]
        sg, su, sd = step_bytes_lr[lk]
        pg, pu, pd = param_per_er[lk]
        g_ts = u_ts = unit_t if tie_mode == "gud" else unit_t[:e_dim]
        d_ts = unit_t if tie_mode == "gud" else unit_t[e_dim:]
        max_layer_buckets = max(max_layer_buckets, len({((bpw_x2s[g_ts[e]], cb_ids[g_ts[e]]), (bpw_x2s[u_ts[e]], cb_ids[u_ts[e]]), (bpw_x2s[d_ts[e]], cb_ids[d_ts[e]])) for e in range(e_dim)}))
        proj_out, all_same, has_rag = {}, set(), False
        for role, ts, st_b, prm in ((g_r, g_ts, sg, pg), (u_r, u_ts, su, pu), (d_r, d_ts, sd, pd)):
            used_trellis += sum(st_b * bpw_x2s[t] for t in ts)
            total_w_rx2 += sum(float(bpw_x2s[t]) * prm for t in ts)
            total_pw += float(e_dim) * prm
            active_tier_keys.update(source_keys[t] for t in ts)
            if len(set(ts)) == 1:
                sk = source_keys[ts[0]]
                proj_out[role] = sk
                all_same.add(sk)
            else:
                has_rag = True
                used_ragged += 2 * e_dim
                proj_out[role] = {"expert_bpw_x2_b64": encode_u8_b64([bpw_x2s[t] for t in ts]), "expert_codebook_id_b64": encode_u8_b64([cb_ids[t] for t in ts])}
        if not has_rag and len(all_same) == 1:
            layers_recipe[lk] = {"mode": "whole_layer", "source": next(iter(all_same))}
        elif not has_rag:
            layers_recipe[lk] = {"mode": "per_projection", "projections": proj_out}
        else:
            layers_recipe[lk] = {"mode": "per_expert", "num_experts": e_dim, "projections": proj_out}

    embed_b = chosen_e.cost_bytes if chosen_e is not None else 0
    lm_b = chosen_h.cost_bytes if chosen_h is not None else 0
    kv_bytes, fixed_ov_bytes = int(round(float(kv_gib) * _GIB)), int(round(float(fixed_overhead_gib) * _GIB))
    used_moe_bytes = used_trellis + used_dense + (used_ragged if include_ragged_u8_overhead else 0)
    used_total_bytes = fixed_non_routed_bytes + comp_bytes + kv_bytes + fixed_ov_bytes + used_moe_bytes + embed_b + lm_b
    if used_total_bytes > req_target_bytes:
        raise RuntimeError(f"Joint exact byte cap violated: used={used_total_bytes} > target={req_target_bytes}")

    recipe_sources = {
        sk: {("repo_id" if k == "repo" else k): v for k, v in d.items() if k in ("source_kind", "repo_id", "repo", "author", "revision", "local_dir", "bpw_x2", "codebook_id", "shards")}
        for sk, d in zip(source_keys, sources)
    }
    avg_bpw = 0.5 * (total_w_rx2 / max(1.0, total_pw))
    moe_gib, comp_gib = used_moe_bytes / _GIB, (comp_bytes + embed_b + lm_b) / _GIB
    weights_gib = moe_gib + comp_gib + (fixed_non_routed_bytes / _GIB)
    est_res_gib = weights_gib + float(kv_gib) + float(fixed_overhead_gib)
    def aux_pin(donor):
        if donor is None:
            return None
        pin = dataclasses.asdict(donor)
        pin.pop("resident_bytes")
        return pin

    joint_meta: dict[str, Any] = {
        "dense_donors": {
            d.key: {
                "bpw_x2": d.bpw_x2, "codebook_id": d.codebook_id,
                **({"local_dir": d.local_dir} if d.local_dir else {}),
                **({"layer_shas": d.layer_shas} if d.layer_shas else {}),
                **({"layer_bpw_x2": d.layer_bpw_x2} if d.layer_bpw_x2 else {}),
            }
            for d in resolved_dense
        },
        "layer_dense_donor": layer_dense_donor, "layer_dense_bytes": layer_dense_bytes,
        "has_explicit_dense": has_explicit_dense,
        "embed": aux_pin(chosen_e),
        "lm_head": aux_pin(chosen_h),
        "max_rates": int(max_rates) if max_rates is not None else None,
        "active_expert_tiers": sorted(active_tier_keys),
        "dense_bytes_total": int(used_dense), "embed_bytes": int(embed_b), "lm_head_bytes": int(lm_b),
        "moe_trellis_bytes": int(used_trellis), "ragged_overhead_bytes": int(used_ragged if include_ragged_u8_overhead else 0),
        "total_bytes": int(used_total_bytes), "target_bytes": int(req_target_bytes),
        "headroom_bytes": int(req_target_bytes - used_total_bytes), "candidates_evaluated": int(cand_done),
    }
    recipe: dict[str, Any] = {
        "schema_version": UTQ_RECIPE_SCHEMA, "base_model": str(index_doc["base_model"]),
        "compat_fingerprint": str(index_doc["compat_fingerprint"]),
        "author": next(iter(authors)) if len(authors) == 1 else "multi-author",
        "granularity": "expert", "planner": "joint_lagrangian" if direct is not None else "joint_exact_dp",
        "budget_scope": (
            "total_resident" if (bool(selected_components) or int(fixed_non_routed_bytes) > 0) else "routed_shards_only"
        ),
        "tie_mode": tie_mode, "max_k": max_k, "rare_prior": round(float(rare_prior), 6),
        "can_fuse_gu": False, "max_layer_buckets": max_layer_buckets, "imputed_curves": imputed_curves,
        "role_marginals": [round(m, 8) for m in marginals], "metric_source": metric_source, "domain_blend": domain_blend,
        "target_bytes": req_target_bytes, "fixed_non_routed_bytes": int(fixed_non_routed_bytes),
        "estimated_moe_bytes": int(used_moe_bytes), "estimated_total_bytes": int(used_total_bytes),
        "target_gib": round(req_target_gib, 4),
        "weights_budget_gib": round(max(0.0, req_target_gib - float(kv_gib) - float(fixed_overhead_gib)), 4),
        "kv_reserve_gib": round(float(kv_gib), 4), "fixed_overhead_gib": round(float(fixed_overhead_gib), 4),
        "estimated_moe_gib": round(moe_gib, 4), "estimated_components_gib": round(comp_gib, 4),
        "weights_gib": round(weights_gib, 4), "estimated_resident_gib": round(est_res_gib, 4),
        "headroom_gib": round(req_target_gib - est_res_gib, 4), "avg_quant_bpw": round(avg_bpw, 4),
        "selected_components": selected_components, "joint_plan": joint_meta,
        "sources": recipe_sources, "layers": layers_recipe,
    }
    for k in ("base_manifest_sha256", "base_revision", "expert_hashes_sha256"):
        if index_doc.get(k):
            recipe[k] = str(index_doc[k])
    if (warnings_out := list(budget_component_warnings(recipe))):
        recipe["warnings"] = warnings_out
    recipe["can_fuse_gu"] = bool(recipe_can_fuse_gu_status(recipe)[0])
    validate_recipe_doc_compat(recipe, allow_local=allow_local)
    recipe["recipe_sha256"] = canonical_json_sha256(recipe)
    return recipe


__all__ = [
    "AuxDonorSpec",
    "DenseDonorSpec",
    "EMPIRICAL_CURVE_1_6",
    "assemble_joint_recipe",
    "calibrate_herr_scale",
    "discover_aux_donors",
    "discover_dense_donors",
    "pareto_aux_pairs",
    "reconstruct_joint_layer_units",
    "resolve_joint_donor_pool",
]
