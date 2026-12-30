# SPDX-License-Identifier: Apache-2.0
"""Hybrid Dense+MoE target parsing, combined wave quantization, and inline `lm_head` support."""
from __future__ import annotations

import pathlib
import re
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable

from ..encode import math_ops
from .._core.shard import (
    LayerShardAccumulator,
    ShardProvenance,
    copy_model_metadata_files,
    derive_layer_su_seed,
    parse_bpw_map,
)
from ..allocate import bpw_to_bpw_x2, extract_plan_assignments, load_utq_plan
from ..encode.math_ops import compute_heff_shrinkage, make_rademacher_su, pad_up
from ..pack import (
    TensorWriteSpec,
    bundle_upstream_notices,
    default_codebook_for_bpw_x2,
    valid_bpw_codebook,
    verify_utq_safetensors,
)
from .data import CalibrationConfig
from .discovery import _MoeLayerSpec, _extract_moe_proj_weight_f32
from .hessians import (
    LmHeadHessianAccumulator,
    save_lm_head_fisher,
    save_lm_head_hessian,
    save_moe_layer_hessian,
    validate_moe_layer_hessians,
)
from .quant import (
    _emit_calibrated_layer_shard,
    _precompute_dense_group_cache,
    _quantize_dense_precomputed,
    _resolve_proj_rate_cb,
)

_TARGET_MOD_RX = re.compile(r"^(.*?):(dense|lm_head)=([^:=]+)$")
_TARGET_MOD_ALL_RX = re.compile(r"^(.*?):(dense|lm_head|embed)=([^:=]+)$")
CALIBRATE_SCOPES = ("auto", "dense", "experts", "all")


@dataclass(frozen=True)
class TargetRateSpec:
    """Resolved base rate spec plus optional per-target dense, `embed`, and `lm_head` `(bpw_x2, cb_id)`."""

    base_spec: str
    dense_rx2: int | None = None
    dense_cid: int | None = None
    lm_head_rx2: int | None = None
    lm_head_cid: int | None = None
    embed_rx2: int | None = None
    embed_cid: int | None = None


def parse_calibrate_target_spec(rspec: str) -> tuple[str, int | None, int | None]:
    """Strip optional trailing `:dense=BPW` / `:lm_head=BPW` modifiers from a calibrate target spec."""
    cur = str(rspec).strip()
    if not cur:
        raise ValueError("Target rate spec must not be empty")
    mods: dict[str, int] = {}
    while True:
        m = _TARGET_MOD_RX.match(cur)
        if not m:
            break
        base_part, mkey, mval = m.group(1).strip(), m.group(2), m.group(3).strip()
        if mkey in mods:
            raise ValueError(f"Duplicate :{mkey}= modifier in target spec {rspec!r}")
        mods[mkey] = bpw_to_bpw_x2(mval)
        cur = base_part
    if not cur:
        raise ValueError(f"Target spec {rspec!r} missing base rate or plan")
    return cur, mods.get("dense"), mods.get("lm_head")


def _resolve_opt_cb(rx2: int | None, cb_id: int | None, ctx: str) -> int | None:
    if rx2 is None:
        return None
    cid = int(cb_id) if cb_id is not None else default_codebook_for_bpw_x2(rx2)
    if not valid_bpw_codebook(rx2, cid):
        raise ValueError(f"{ctx}: rate {0.5 * rx2:.1f} bpw incompatible with codebook_id={cid}")
    return cid


def _parse_all_target_mods(rspec: str) -> tuple[str, int | None, int | None, int | None]:
    cur = str(rspec).strip()
    if not cur:
        raise ValueError("Target rate spec must not be empty")
    mods: dict[str, int] = {}
    while True:
        m = _TARGET_MOD_ALL_RX.match(cur)
        if not m:
            break
        base_part, mkey, mval = m.group(1).strip(), m.group(2), m.group(3).strip()
        if mkey in mods:
            raise ValueError(f"Duplicate :{mkey}= modifier in target spec {rspec!r}")
        mods[mkey] = bpw_to_bpw_x2(mval)
        cur = base_part
    if not cur:
        raise ValueError(f"Target spec {rspec!r} missing base rate or plan")
    return cur, mods.get("dense"), mods.get("lm_head"), mods.get("embed")


def resolve_target_extra_rates(
    rspec: str,
    *,
    default_dense_rate: str | float | None = None,
    default_lm_head_rate: str | float | None = None,
    default_embed_rate: str | float | None = None,
    cb_id: int | None = None,
) -> TargetRateSpec:
    """Resolve `(base_spec, dense_rx2, dense_cid, lm_head_rx2, lm_head_cid, embed_rx2, embed_cid)`."""
    base_spec, d_rx2, lm_rx2, emb_rx2 = _parse_all_target_mods(rspec)
    if d_rx2 is None and default_dense_rate is not None:
        d_rx2 = bpw_to_bpw_x2(default_dense_rate)
    if lm_rx2 is None and default_lm_head_rate is not None:
        lm_rx2 = bpw_to_bpw_x2(default_lm_head_rate)
    if emb_rx2 is None and default_embed_rate is not None:
        emb_rx2 = bpw_to_bpw_x2(default_embed_rate)
    return TargetRateSpec(
        base_spec=base_spec,
        dense_rx2=d_rx2,
        dense_cid=_resolve_opt_cb(d_rx2, cb_id, f"Target {rspec!r} dense"),
        lm_head_rx2=lm_rx2,
        lm_head_cid=_resolve_opt_cb(lm_rx2, cb_id, f"Target {rspec!r} lm_head"),
        embed_rx2=emb_rx2,
        embed_cid=_resolve_opt_cb(emb_rx2, cb_id, f"Target {rspec!r} embed"),
    )


def preload_target_plans(
    cfg: CalibrationConfig,
    model_name: str,
    has_any_moe: bool,
) -> tuple[dict[str, dict[str, Any] | None], str, dict[str, TargetRateSpec]]:
    if cfg.scope not in CALIBRATE_SCOPES:
        raise ValueError(f"Unsupported calibrate scope={cfg.scope!r} (expected {CALIBRATE_SCOPES})")
    preloaded: dict[str, dict[str, Any] | None] = {}
    target_rate_specs: dict[str, TargetRateSpec] = {}
    plan_scopes: set[str] = set()
    for rspec in cfg.out_dirs:
        tr = resolve_target_extra_rates(
            rspec,
            default_dense_rate=cfg.dense_rate,
            default_lm_head_rate=cfg.lm_head_rate,
            default_embed_rate=getattr(cfg, "embed_rate", None),
            cb_id=cfg.cb_id,
        )
        target_rate_specs[rspec] = tr
        if tr.base_spec.startswith("plan:"):
            pobj = load_utq_plan(tr.base_spec[5:])
            pmn = str(pobj.get("model_dir_name") or "")
            if pmn and pmn != model_name:
                raise ValueError(f"Plan {rspec} was generated for {pmn!r}, refusing to apply to {model_name!r}")
            pscope = str(pobj.get("scope") or "")
            if pscope and pscope not in CALIBRATE_SCOPES:
                raise ValueError(f"Plan {rspec} scope={pscope!r} is unsupported by 'utq calibrate'")
            if pscope:
                plan_scopes.add(pscope)
            preloaded[rspec] = pobj
        else:
            preloaded[rspec] = None
    if len(plan_scopes) > 1:
        raise ValueError(f"Conflicting plan scopes across --target entries: {sorted(plan_scopes)}")
    ps = next(iter(plan_scopes)) if plan_scopes else None
    if cfg.scope != "auto" and ps is not None and ps != "auto" and cfg.scope != ps:
        raise ValueError(f"Plan scope={ps!r} conflicts with calibrate scope={cfg.scope!r}")
    eff = cfg.scope if cfg.scope != "auto" else (ps if (ps and ps != "auto") else ("auto" if has_any_moe else "dense"))
    return preloaded, eff, target_rate_specs


def prepare_target_rate_maps(
    cfg: CalibrationConfig,
    preloaded_plans: dict[str, dict[str, Any] | None],
    target_rate_specs: dict[str, TargetRateSpec],
    layer_ids: list[int],
) -> tuple[
    dict[str, dict[int, int]],
    dict[str, dict[str, Any] | None],
    dict[str, dict[int, int]],
    dict[str, dict[tuple[int, str], tuple[int, int]]],
    dict[str, list[str]],
]:
    rate_maps, plan_objs, plan_cbs, proj_ov_maps, copied_meta = {}, {}, {}, {}, {}
    for rspec, odir in cfg.out_dirs.items():
        odir.mkdir(parents=True, exist_ok=True)
        if cfg.require_license:
            bundle_upstream_notices(cfg.model_dir, odir)
        copied_meta[rspec] = copy_model_metadata_files(cfg.model_dir, odir)
        pobj = preloaded_plans[rspec]
        if pobj is not None:
            rm, cb_m, pov = extract_plan_assignments(pobj)
            if cfg.finalize and set(layer_ids) != set(rm.keys()):
                raise ValueError(f"Plan {rspec} covers {len(rm)} layers, conflicting with --layers ({len(layer_ids)})")
            missing = [lid for lid in layer_ids if lid not in rm]
            if missing:
                raise ValueError(f"Plan {rspec} missing requested layers: {missing[:10]}")
            if cfg.cb_id is not None:
                lset = set(layer_ids)
                if any(int(cb_m[lid]) != int(cfg.cb_id) for lid in layer_ids if lid in cb_m) or any(
                    int(oc) != int(cfg.cb_id) for (ol, _), (_, oc) in pov.items() if ol in lset
                ):
                    raise ValueError(f"--codebook-id {cfg.cb_id} conflicts with plan {rspec}")
            rate_maps[rspec], plan_objs[rspec], plan_cbs[rspec], proj_ov_maps[rspec] = rm, pobj, cb_m, pov
        else:
            rate_maps[rspec] = parse_bpw_map(target_rate_specs[rspec].base_spec, layer_ids)
            plan_objs[rspec], plan_cbs[rspec], proj_ov_maps[rspec] = None, {}, {}
    return rate_maps, plan_objs, plan_cbs, proj_ov_maps, copied_meta


def build_hybrid_expected_proj_maps(
    *,
    lid: int,
    effective_scope: str,
    use_moe: bool,
    mspec: _MoeLayerSpec | None,
    dense_specs: list[tuple[str, str, str, Any]],
    layer_rx2: int,
    layer_cid: int,
    target_rates: TargetRateSpec,
    proj_overrides: dict[tuple[int, str], tuple[int, int]],
    cb_id: int | None,
) -> tuple[dict[str, int] | None, dict[str, int] | None]:
    """Build exact `(expected_proj_rates, expected_proj_cbs)` for hybrid/mixed-rate `ShardProvenance`."""
    pr: dict[str, int] = {}
    pc: dict[str, int] = {}
    if use_moe and mspec is not None:
        for pname in mspec.proj_names:
            pfx = f"{mspec.experts_pfx}.{pname}"
            pr[pfx], pc[pfx] = int(layer_rx2), int(layer_cid)
    d_rx2 = target_rates.dense_rx2 if target_rates.dense_rx2 is not None else int(layer_rx2)
    d_cid = target_rates.dense_cid if target_rates.dense_cid is not None else int(layer_cid)
    for pfx, _hkey, _sug, _mod in dense_specs:
        pr[pfx], pc[pfx] = int(d_rx2), int(d_cid)
    from .._core.target_coverage import apply_projection_overrides
    return apply_projection_overrides(lid, pr, pc, proj_overrides, cb_id)


def validate_sequential_target_overrides(
    cfg: CalibrationConfig,
    eff_scope: str,
    target_rate_specs: dict[str, TargetRateSpec],
    has_any_moe: bool,
    preloaded_plans: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Reject target/auxiliary overrides that sequential dual-stream QEP does not support."""
    if cfg.dense_hessian_dir is not None:
        raise ValueError("Sequential mode does not support pre-captured --dense-hessian-dir.")
    has_dense_ov = any(tr.dense_rx2 is not None for tr in target_rate_specs.values())
    if has_dense_ov and (eff_scope == "experts" or (has_any_moe and eff_scope == "auto")):
        raise ValueError(
            "Sequential mode requires --scope all or --scope dense when --dense-bpw / :dense= overrides are set "
            "on an MoE model."
        )
    if preloaded_plans:
        for rspec, tr in target_rate_specs.items():
            plan = preloaded_plans.get(rspec)
            if plan is not None and plan.get("granularity") == "projection" and tr.dense_rx2 is not None:
                raise ValueError(
                    f"Target {rspec!r} combines a projection-granularity plan with --dense-bpw / :dense= override; "
                    "projection plans set per-projection bitrates directly and cannot be mixed with dense modifiers."
                )
    if preloaded_plans is not None and hasattr(cfg, "model_dir"):
        from .coverage import calibration_targets
        calibration_targets(cfg, mode="sequential", in_memory=True)


def resolve_sequential_layer_proj_maps(
    *,
    lid: int,
    eff_scope: str,
    tgts: Any,
    layer_rx2: int,
    layer_cid: int,
    target_rates: TargetRateSpec,
    proj_overrides: dict[tuple[int, str], tuple[int, int]],
    cb_id: int | None,
) -> tuple[bool, bool, dict[str, int] | None, dict[str, int] | None]:
    """Compute `(use_moe, use_dense, expected_proj_rates, expected_proj_cbs)` for one sequential layer."""
    use_moe = tgts.moe_spec is not None and eff_scope != "dense"
    use_dense = eff_scope in ("all", "dense") or (eff_scope == "auto" and not use_moe)
    dense_specs = (
        [
            (t.full_prefix, t.hessian_key, t.sign_group or t.full_prefix, t.module)
            for t in (tgts.attn_in_linears + tgts.attn_out_linears + tgts.mlp_in_linears + tgts.mlp_out_linears)
        ]
        if use_dense
        else []
    )
    from .._core.target_coverage import check_routes
    check_routes((row[0] for row in dense_specs), mode="sequential")
    exp_pr, exp_pc = build_hybrid_expected_proj_maps(
        lid=lid,
        effective_scope=eff_scope,
        use_moe=use_moe,
        mspec=tgts.moe_spec,
        dense_specs=dense_specs,
        layer_rx2=layer_rx2,
        layer_cid=layer_cid,
        target_rates=target_rates,
        proj_overrides=proj_overrides,
        cb_id=cb_id,
    )
    return use_moe, use_dense, exp_pr, exp_pc


def load_dense_hessians_for_layer(
    dense_hessian_dir: pathlib.Path,
    lid: int,
    l_specs: list[tuple[str, str, str, Any]],
    *, shapes_only: bool = False,
) -> dict[tuple[int, str], Any]:
    """Load pre-captured dense FP64 Hessians for layer `lid` from `--dense-hessian-dir`."""
    import torch

    needed = sorted({hk for _, hk, _, _ in l_specs})
    if not needed:
        return {}
    cands = (
        f"layer_{lid:03d}.pt", f"layer_{lid:02d}.pt", f"layer_{lid}.pt",
        f"L{lid:03d}_hessians.pt", f"L{lid:02d}_hessians.pt", f"L{lid}_hessians.pt",
    )
    cand_p = next((dense_hessian_dir / n for n in cands if (dense_hessian_dir / n).is_file()), None)
    if cand_p is None:
        raise FileNotFoundError(f"Missing dense Hessian file for layer {lid} in {dense_hessian_dir}")
    obj = torch.load(cand_p, map_location="meta" if shapes_only else "cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict payload in {cand_p}, got {type(obj).__name__}")
    missing = [hk for hk in needed if hk not in obj]
    if missing:
        raise KeyError(f"{cand_p} missing required dense Hessian group(s) {missing}")
    for prefix, hk, _, mod in l_specs:
        k = mod.weight.shape[-1]
        if tuple(getattr(obj[hk], "shape", ())) != (k, k):
            raise ValueError(f"Invalid dense Hessian dimensions for {prefix}, expected {(k, k)}")
    return {(lid, hk): obj[hk] for hk in needed}


def quantize_hybrid_wave_layer(
    *,
    cfg: CalibrationConfig,
    enc: Any,
    lid: int,
    mspec: _MoeLayerSpec,
    l_specs: list[tuple[str, str, str, Any]],
    h_gu_raw: Any,
    h_dn_raw: Any,
    hits_l: Any,
    H_cpu: dict[tuple[int, str], Any],
    H128: Any,
    device: Any,
    plan_objs: dict[str, dict[str, Any] | None],
    proj_ov_maps: dict[str, dict[tuple[int, str], tuple[int, int]]],
    make_prov: Callable[[str, int, str], ShardProvenance],
    layer_results: dict[str, dict[int, dict[str, Any]]],
    progress: Any | None = None,
) -> None:
    """Quantize BOTH routed MoE experts and safe dense projections into ONE combined per-layer shard."""
    import torch

    grp_cache, save_h = _precompute_dense_group_cache(
        cfg=cfg, lid=lid, l_specs=l_specs, H_cpu=H_cpu, H128=H128, device=device
    )
    if cfg.save_hessians_dir is not None:
        save_moe_layer_hessian(
            cfg.save_hessians_dir, lid, mspec.experts_pfx, h_gu_raw, h_dn_raw, hits_l, extra_dense=save_h or None
        )
        del save_h
    else:
        validate_moe_layer_hessians(lid, mspec.experts_pfx, h_gu_raw, h_dn_raw, hits_l)

    h_gu_eff = compute_heff_shrinkage(h_gu_raw, hits_l, shrink_alpha=cfg.shrink_alpha)
    h_dn_eff = compute_heff_shrinkage(h_dn_raw, hits_l, shrink_alpha=cfg.shrink_alpha)
    del h_gu_raw, h_dn_raw, hits_l

    su_gu = make_rademacher_su(pad_up(mspec.hidden_dim, 128), derive_layer_su_seed(cfg.seed, lid, f"L{lid}_gu"), device=device)
    su_dn = make_rademacher_su(pad_up(mspec.intermediate_dim, 128), derive_layer_su_seed(cfg.seed, lid, f"L{lid}_dn"), device=device)
    moe_plan = (
        (0, f"{mspec.experts_pfx}.{mspec.proj_names[0]}", h_gu_eff, su_gu, f"L{lid}_gu"),
        (1, f"{mspec.experts_pfx}.{mspec.proj_names[1]}", h_gu_eff, su_gu, f"L{lid}_gu"),
        (2, f"{mspec.experts_pfx}.{mspec.proj_names[2]}", h_dn_eff, su_dn, f"L{lid}_dn"),
    )

    for rspec, odir in cfg.out_dirs.items():
        t_l = time.time()
        prov = make_prov(rspec, lid, "hybrid_wave")
        strict_p = plan_objs[rspec] is not None and plan_objs[rspec].get("granularity") == "projection"
        sp = odir / f"model-utq-L{lid:03d}.safetensors"
        if cfg.resume and sp.is_file() and prov.matches_shard(sp, verify_fn=verify_utq_safetensors):
            continue

        acc = LayerShardAccumulator()
        for pidx, pfx, h_eff, su_dev, sug in moe_plan:
            p_rx2, p_cid = _resolve_proj_rate_cb(
                lid=lid, pfx=pfx, rspec=rspec, rx2=prov.expected_rx2, cid=prov.expected_cid,
                cb_id_override=cfg.cb_id, proj_overrides=proj_ov_maps[rspec],
                strict_proj=strict_p, exp_pr=prov.expected_proj_rates, exp_pc=prov.expected_proj_cbs,
            )
            w_m = _extract_moe_proj_weight_f32(mspec, pidx)
            qres = math_ops.quantize_weight_utq(
                enc=enc, W=w_m, H=h_eff, su_f32=su_dev, rate_x2=p_rx2, cb_id=p_cid, damp=cfg.damp,
                block_ldl=cfg.block_ldl, shared_H=False, chunk_experts=cfg.chunk_experts,
                warm_steps=cfg.warm_steps, return_wq=False,
            )
            del w_m
            acc.add_target(pfx, qres, rate_x2=p_rx2, cb_id=p_cid, su_group=sug, used_hessian=True, hessian_mode="hybrid_wave", tensor_spec_cls=TensorWriteSpec)

        for pfx, hkey, sug, mod in l_specs:
            p_rx2, p_cid = _resolve_proj_rate_cb(
                lid=lid, pfx=pfx, rspec=rspec, rx2=prov.expected_rx2, cid=prov.expected_cid,
                cb_id_override=cfg.cb_id, proj_overrides=proj_ov_maps[rspec],
                strict_proj=strict_p, exp_pr=prov.expected_proj_rates, exp_pc=prov.expected_proj_cbs,
            )
            su_dev, H_rot, L_ldlq = grp_cache[hkey]
            W_f32 = mod.weight.detach().to(device=device, dtype=torch.float32)
            qres = _quantize_dense_precomputed(
                enc=enc, W=W_f32, su_dev=su_dev, H128=H128, H_rot=H_rot, d_L=L_ldlq,
                rate_x2=p_rx2, cb_id=p_cid, warm_steps=cfg.warm_steps,
            )
            del W_f32
            acc.add_target(pfx, qres, rate_x2=p_rx2, cb_id=p_cid, su_group=f"L{lid}_{sug}", used_hessian=True, hessian_mode="hybrid_wave", tensor_spec_cls=TensorWriteSpec)

        layer_results[rspec][lid] = _emit_calibrated_layer_shard(
            shard_path=sp, lid=lid, rspec=rspec, prov=prov, acc=acc, hessian_mode="hybrid_wave",
            shard_pool_dir=cfg.shard_pool_dir, t_l=t_l, block_ldl=cfg.block_ldl,
            log_tag=f" [Hybrid E={mspec.num_experts}+{len(l_specs)}D]",
            progress=progress,
        )

    grp_cache.clear()
    del h_gu_eff, h_dn_eff, su_gu, su_dn
    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def capture_lm_head_only(
    *, model: Any, cal_docs: list[Any], device: Any, lm_head_mod: Any, lm_head_acc: LmHeadHessianAccumulator
) -> None:
    """Capture `lm_head` Hessian/Fisher when all decoder layer shards were resumed."""
    import torch

    from .hooks import _resolve_model_input_device

    hk = lm_head_mod.register_forward_hook(lambda _m, inp, out: lm_head_acc.update(inp[0], logits=out))
    in_dev = _resolve_model_input_device(model, device)
    try:
        with torch.no_grad():
            for doc in cal_docs:
                _ = model(input_ids=doc.to(in_dev), use_cache=False)
    finally:
        hk.remove()


def quantize_calibrated_lm_heads(
    *,
    cfg: CalibrationConfig,
    target_rate_specs: dict[str, TargetRateSpec],
    lm_head_acc: LmHeadHessianAccumulator | None,
    primary_gid: int,
    so_path: pathlib.Path | None,
    model_fp: str,
    enc_tag: str,
    backend: str = "cuda",
    encoder: Any | None = None,
    metal_dylib: pathlib.Path | None = None,
    metal_shader: pathlib.Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Quantize optional `embed` / `lm_head` aux shards across targets requesting `--embed-bpw` or `--lm-head-bpw`."""
    from ..embed_head import prune_stale_aux_shards, quantize_embed_and_lm_head

    if cfg.finalize or cfg.layers is None or not cfg.resume:
        for rspec, odir in cfg.out_dirs.items():
            tr = target_rate_specs[rspec]
            prune_stale_aux_shards(
                odir,
                keep_embed=(tr.embed_rx2 is not None),
                keep_lm_head=(tr.lm_head_rx2 is not None),
            )
    if not any(tr.lm_head_rx2 is not None or tr.embed_rx2 is not None for tr in target_rate_specs.values()):
        return {}

    out_aux: dict[str, dict[str, Any]] = {}
    tmp_ctx = None
    h_path, f_path = cfg.lm_head_hessian, cfg.lm_head_fisher
    h_dir = cfg.save_hessians_dir or cfg.dense_hessian_dir
    need_lm_head = any(tr.lm_head_rx2 is not None for tr in target_rate_specs.values())
    try:
        if need_lm_head and h_path is None and lm_head_acc is not None:
            if cfg.save_hessians_dir is not None and (cfg.save_hessians_dir / "hessian_lm_head.pt").is_file():
                h_path = cfg.save_hessians_dir / "hessian_lm_head.pt"
                cand_f = cfg.save_hessians_dir / "lm_head_fisher.pt"
                if f_path is None and not cfg.no_lm_head_fisher and cand_f.is_file():
                    f_path = cand_f
            else:
                tmp_ctx = tempfile.TemporaryDirectory(prefix="utq_cal_lm_")
                tdir = pathlib.Path(tmp_ctx.name)
                h_lm, n_toks, h_dim = lm_head_acc.finalize()
                h_path = save_lm_head_hessian(tdir, h_lm, prefix=lm_head_acc.prefix, n_tokens=n_toks, hidden_size=h_dim)
                f_res = lm_head_acc.finalize_fisher()
                if f_path is None and not cfg.no_lm_head_fisher and f_res is not None:
                    f_lm, f_toks, v_dim = f_res
                    f_path = save_lm_head_fisher(tdir, f_lm, prefix=lm_head_acc.prefix, n_tokens=f_toks, vocab_size=v_dim)
                h_dir = tdir
        extra_enc_kw: dict[str, Any] = {}
        if encoder is not None:
            extra_enc_kw["encoder"] = encoder
        if metal_dylib is not None:
            extra_enc_kw["metal_dylib"] = metal_dylib
        if metal_shader is not None:
            extra_enc_kw["metal_shader"] = metal_shader
        for rspec, odir in cfg.out_dirs.items():
            tr = target_rate_specs[rspec]
            if tr.lm_head_rx2 is None and tr.embed_rx2 is None:
                continue
            has_lm = tr.lm_head_rx2 is not None
            aux = quantize_embed_and_lm_head(
                model_dir=cfg.model_dir,
                out_dir=odir,
                embed_rate=(0.5 * tr.embed_rx2 if tr.embed_rx2 is not None else None),
                lm_head_rate=(0.5 * tr.lm_head_rx2 if has_lm else None),
                lm_head_hessian=(h_path if has_lm else None),
                lm_head_fisher=(f_path if has_lm else None),
                no_lm_head_fisher=cfg.no_lm_head_fisher,
                hessian_dir=(h_dir if has_lm else None),
                cb_id=cfg.cb_id,
                device_id=primary_gid,
                damp=cfg.damp,
                block_ldl=cfg.block_ldl,
                warm_steps=cfg.warm_steps,
                seed=cfg.seed,
                resume=cfg.resume,
                allow_no_hessian=False,
                so_path=so_path,
                backend=backend,
                model_fingerprint=model_fp,
                encoder_tag=enc_tag,
                **extra_enc_kw,
            )
            if aux:
                out_aux[rspec] = aux
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return out_aux


__all__ = [
    "CALIBRATE_SCOPES",
    "TargetRateSpec",
    "build_hybrid_expected_proj_maps",
    "capture_lm_head_only",
    "load_dense_hessians_for_layer",
    "parse_calibrate_target_spec",
    "preload_target_plans",
    "prepare_target_rate_maps",
    "quantize_calibrated_lm_heads",
    "quantize_hybrid_wave_layer",
    "resolve_sequential_layer_proj_maps",
    "resolve_target_extra_rates",
    "validate_sequential_target_overrides",
]
