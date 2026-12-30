# SPDX-License-Identifier: Apache-2.0
"""Estimate hardlink savings with the same configuration and provenance checks as quantization."""
from __future__ import annotations

from .._cli_util import parse_quantize_device
from .._core.paths import _walk_check_no_symlinks
from ._convert_helpers import _is_apple_silicon
from .common import _resolve_preset


def quantize_config(args, ctx, h_dir_eff, plan_path=None, no_tui=True, progress_jsonl=None):
    from ..pipeline import QuantizeConfig

    model_dir, out_dir = ctx["model_dir"], ctx["out_dir"]
    block_ldl, warm_steps = _resolve_preset(args.preset, args.ldlq_block_size, args.viterbi_warmup_steps)
    return QuantizeConfig(
        model_dir=model_dir, out_dir=out_dir, bpw_spec=ctx["bpw_spec"] or "2.5",
        codebook_id=args.codebook_id, plan_path=plan_path, shard_pool_dir=ctx["shard_pool"],
        scope=ctx["scope"], gpus=ctx["gpus"], layers=ctx["layers"], hessian_dir=h_dir_eff,
        damp=args.hessian_damping, shrink_alpha=args.expert_shrinkage, block_ldl=block_ldl,
        chunk_experts=args.chunk_experts, warm_steps=warm_steps, seed=args.seed,
        resume=not args.no_resume, allow_no_hessian=ctx["allow_rtn"],
        require_license=not args.allow_missing_license, finalize=False,
        embed_rate=ctx["embed_bpw"], lm_head_rate=ctx["lm_head_bpw"],
        no_lm_head_fisher=bool(args.no_lm_head_fisher), antithetic_mlp=bool(args.antithetic_mlp),
        device=ctx["device_raw"], dense_rate=ctx["eff_dense_rate"], exclude_proj=ctx["exclude_proj"],
        no_tui=no_tui, progress_jsonl=progress_jsonl, mode=ctx["mode"], deterministic=ctx["deterministic"],
    )


def _verified_pool_shards(cfg, plan):
    """Yield the first verified shard for each layer in pool lookup order."""
    from dataclasses import replace

    from ..pack.constants import compatible_pool_tags
    from .._core.shard import ShardProvenance, _scan_checkpoint_shard_keys, layer_weight_content_fingerprint
    from ..adapters import get_adapter
    from ..allocate import shard_pool_key
    from ..encode.cuda import get_encoder_source_tag
    from ..encode.metal import get_metal_encoder_source_tag
    from ..pack import checkpoint_fingerprint, default_codebook_for_bpw_x2, verify_utq_safetensors
    from ..pipeline import _verify_pool_shard_integrity
    from ..pipeline.config import (
        _build_pipeline_layer_proj_maps, _combine_layer_hessian_fp, _resolve_dense_rate_cb, _resolve_plan_rates,
    )
    from ..pipeline.sequential_runner import build_layer_provenance_hfp

    pool = cfg.shard_pool_dir
    adapter = get_adapter(cfg.adapter, cfg.model_dir, scope=cfg.scope, exclude_proj=cfg.exclude_proj)
    layers, rates, codes, overrides, _ = _resolve_plan_rates(cfg, plan, cfg.layers or adapter.layer_indices())
    dense, dense_cb = _resolve_dense_rate_cb(cfg, plan)
    kind, _ = parse_quantize_device(cfg.device, cfg.gpus)
    metal = kind == "metal" or (kind == "auto" and not cfg.gpus and _is_apple_silicon())
    encoder = get_metal_encoder_source_tag() if metal else get_encoder_source_tag()
    fingerprint = checkpoint_fingerprint(cfg.model_dir)
    shards = _scan_checkpoint_shard_keys(cfg.model_dir)
    cache = {}
    for lid in layers:
        if (cfg.out_dir / f"model-utq-L{lid:03d}.safetensors").exists():
            continue  # Already included in existing_output_gib.
        if not any(pool.glob(f"L{lid:03d}_*.safetensors.sha256")):
            continue
        raw, used = _combine_layer_hessian_fp(cfg, lid, cache)
        has_moe = getattr(adapter, "_has_moe_layer", None)
        moe = cfg.scope == "experts" or (cfg.scope != "dense" and callable(has_moe) and has_moe(lid))
        hfp = build_layer_provenance_hfp(raw, cfg, is_moe=moe)
        rx2 = rates[lid]
        cid = cfg.codebook_id if cfg.codebook_id is not None else codes.get(lid, default_codebook_for_bpw_x2(rx2))
        shapes = {}
        pr, pc = _build_pipeline_layer_proj_maps(
            lid=lid, effective_scope=cfg.scope, adapter=adapter, layer_rx2=rx2, layer_cid=cid,
            dense_rx2=dense, dense_cid=dense_cb, proj_overrides=overrides, cb_id=cfg.codebook_id, shapes=shapes,
        )
        prov = ShardProvenance(
            expected_rx2=rx2, expected_cid=cid, expected_proj_rates=pr, expected_proj_cbs=pc,
            expected_shapes=shapes or None, exclude_proj=cfg.exclude_proj, quant_mode=cfg.mode,
            block_ldl=cfg.block_ldl, used_hessian=used, hessian_fingerprint=hfp, seed=cfg.seed,
            damp=cfg.damp, warm_steps=cfg.warm_steps, model_dir_name=cfg.model_dir.name, model_fingerprint=fingerprint,
            scope=cfg.scope, adapter=adapter.name, encoder_tag=encoder, shrink_alpha=cfg.shrink_alpha,
            weight_content_fp=layer_weight_content_fingerprint(
                cfg.model_dir, lid, hash_cache=cache, shard_map_cache=shards,
            ), allow_no_hessian=cfg.allow_no_hessian,
        )
        for tag in (encoder, *compatible_pool_tags(encoder)):
            expected = replace(prov, encoder_tag=tag)
            path = expected.pool_shard_path(pool, lid, pool_key_fn=shard_pool_key)
            if not path.is_file():
                continue
            _walk_check_no_symlinks(path.absolute(), "utq convert(--shard-pool)")
            _walk_check_no_symlinks(path.with_suffix(".safetensors.sha256").absolute(), "utq convert(--shard-pool)")
            if _verify_pool_shard_integrity(path) and expected.matches_shard(path, verify_fn=verify_utq_safetensors):
                yield path
                break


def reusable_bytes(ctx, args) -> int:
    """Give no credit for unknown future Hessians, missing inputs or unverified shards."""
    if args is None or ctx.get("route") != "pre_captured" or ctx["mode"] != "standard":
        return 0
    if not any(ctx["shard_pool"].glob("L*_*.safetensors.sha256")):
        return 0
    total = 0
    try:
        cfg = quantize_config(args, ctx, ctx["hessian_dir"])
        for path in _verified_pool_shards(cfg, ctx["plan_obj"]):
            total += path.stat().st_size
    except (OSError, ValueError, RuntimeError, KeyError):
        pass  # Fail closed on unverifiable cache entries.
    return total
