# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU / Metal streaming quantization runner for `utq.pipeline`."""
from __future__ import annotations

import concurrent.futures
import dataclasses
import pathlib
import queue
import sys
import threading
import time
from typing import Any

from .._core.shard import (
    LayerShardAccumulator,
    ShardProvenance,
    _scan_checkpoint_shard_keys,
    copy_model_metadata_files,
    derive_layer_su_seed,
    format_seed_hex,
    layer_weight_content_fingerprint,
    parse_bpw_map,
    save_to_pool,
    try_resume_or_pool_shard,
)
from ..adapters import get_adapter
from ..allocate import bpw_to_bpw_x2, extract_plan_assignments, extract_plan_aux_bpw, load_utq_plan, shard_pool_key
from ..encode.cuda import UtqCudaEncoder, ensure_libutq_enc, get_encoder_source_tag
from ..encode.math_ops import make_rademacher_su, pad_up, quantize_weight_utq
from ..encode.metal import UtqMetalEncoder, ensure_libutq_metal_enc, get_metal_encoder_source_tag
from ..pack import (
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    bundle_upstream_notices,
    checkpoint_fingerprint,
    default_codebook_for_bpw_x2,
    finalize_utq_dir,
    inspect_utq_safetensors,
    valid_bpw_codebook,
    verify_lut_hashes,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from .config import (
    QuantizeConfig,
    _apply_antithetic_dense_targets,
    _build_pipeline_layer_proj_maps,
    _combine_layer_hessian_fp,
    _load_layer_hessians,
    _resolve_dense_rate_cb,
    _resolve_quantize_backend,
    _validate_cuda_gpu_set,
)


def _prepare_plan_and_scope(
    cfg: QuantizeConfig,
) -> tuple[dict[str, Any] | None, str]:
    plan_obj: dict[str, Any] | None = None
    effective_scope = cfg.scope
    if cfg.plan_path is not None:
        plan_obj = load_utq_plan(cfg.plan_path)
        plan_mname = str(plan_obj.get("model_dir_name") or "")
        if plan_mname and plan_mname != cfg.model_dir.name:
            raise ValueError(
                f"Plan {cfg.plan_path} was generated for model {plan_mname!r}, "
                f"refusing to apply to {cfg.model_dir.name!r}"
            )
        plan_scope = str(plan_obj.get("scope") or "")
        if plan_scope:
            if cfg.scope == "auto":
                effective_scope = plan_scope
            elif cfg.scope != plan_scope:
                raise ValueError(
                    f"Plan {cfg.plan_path} was generated for scope={plan_scope!r}, "
                    f"conflicting with --scope {cfg.scope!r}"
                )
    return plan_obj, effective_scope


def _resolve_plan_rates(
    cfg: QuantizeConfig,
    plan_obj: dict[str, Any] | None,
    layer_ids: list[int],
) -> tuple[list[int], dict[int, int], dict[int, int], dict[tuple[int, str], tuple[int, int]], str]:
    if plan_obj is None:
        return layer_ids, parse_bpw_map(cfg.bpw_spec, layer_ids), {}, {}, cfg.bpw_spec

    rate_map, plan_cb_map, proj_overrides = extract_plan_assignments(plan_obj)
    if cfg.layers is None:
        layer_ids = sorted(rate_map.keys())
    elif cfg.finalize and set(layer_ids) != set(rate_map.keys()):
        raise ValueError(
            f"Plan {cfg.plan_path} covers {len(rate_map)} layers, conflicting with --layers subset "
            f"({len(layer_ids)} layers) when finalizing; pass --no-finalize for multi-process sharding"
        )
    missing_l = [lid for lid in layer_ids if lid not in rate_map]
    if missing_l:
        raise ValueError(f"Plan {cfg.plan_path} missing requested layers: {missing_l[:10]}")
    if cfg.codebook_id is not None:
        if any(int(plan_cb_map[lid]) != int(cfg.codebook_id) for lid in layer_ids if lid in plan_cb_map):
            raise ValueError(
                f"--codebook-id {cfg.codebook_id} conflicts with codebook assignments in plan {cfg.plan_path}"
            )
        layer_set = set(layer_ids)
        if any(int(ocid) != int(cfg.codebook_id) for (ol, _), (_, ocid) in proj_overrides.items() if ol in layer_set):
            raise ValueError(
                f"--codebook-id {cfg.codebook_id} conflicts with per-projection codebook assignments in plan {cfg.plan_path}"
            )
    return layer_ids, rate_map, plan_cb_map, proj_overrides, str(plan_obj.get("rate_spec", "plan"))


def quantize_model(cfg: QuantizeConfig) -> dict[str, Any]:
    """Run multi-GPU streaming layer-at-a-time quantization into 16 KB-aligned `utq.v1` shards."""
    import torch

    verify_lut_hashes()
    if cfg.hessian_dir is None and cfg.dense_hessian_dir is None and not cfg.allow_no_hessian:
        raise ValueError(
            "Refusing to quantize without Hessians (no-LDLQ degrades KL by ~12%). "
            "Pass --hessian-dir <dir> or explicitly pass --allow-rtn-fallback for RTN ablation."
        )

    plan_obj, effective_scope = _prepare_plan_and_scope(cfg)
    dense_rx2, dense_cid = _resolve_dense_rate_cb(cfg, plan_obj)
    plan_embed_bpw, plan_lm_head_bpw = extract_plan_aux_bpw(plan_obj) if plan_obj is not None else (None, None)
    eff_embed_rate = cfg.embed_rate if cfg.embed_rate is not None else plan_embed_bpw
    eff_lm_head_rate = cfg.lm_head_rate if cfg.lm_head_rate is not None else plan_lm_head_bpw
    for flag, cli_v, plan_v in (
        ("--embed-bpw", cfg.embed_rate, plan_embed_bpw),
        ("--lm-head-bpw", cfg.lm_head_rate, plan_lm_head_bpw),
    ):
        if cli_v is not None and plan_v is not None and bpw_to_bpw_x2(cli_v) != bpw_to_bpw_x2(plan_v):
            raise ValueError(
                f"{flag} {cli_v} conflicts with planned bpw {plan_v} in {cfg.plan_path}; "
                f"omit {flag} to inherit the plan or re-run 'utq plan'"
            )

    head_embed_plan = None
    if (
        eff_embed_rate is not None
        or eff_lm_head_rate is not None
        or cfg.lm_head_hessian is not None
        or cfg.lm_head_fisher is not None
    ):
        from ..embed_head import validate_embed_head_plan

        head_embed_plan = validate_embed_head_plan(
            model_dir=cfg.model_dir,
            embed_rate=eff_embed_rate,
            lm_head_rate=eff_lm_head_rate,
            lm_head_hessian=cfg.lm_head_hessian,
            lm_head_fisher=cfg.lm_head_fisher,
            no_lm_head_fisher=cfg.no_lm_head_fisher,
            hessian_dir=cfg.hessian_dir,
            cb_id=cfg.codebook_id,
            allow_no_hessian=cfg.allow_no_hessian,
            validate_hessian_contents=True,
        )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.shard_pool_dir is not None:
        cfg.shard_pool_dir.mkdir(parents=True, exist_ok=True)
    if cfg.require_license:
        bundle_upstream_notices(cfg.model_dir, cfg.out_dir)
    copied_meta = copy_model_metadata_files(cfg.model_dir, cfg.out_dir)

    adapter = get_adapter(cfg.adapter, cfg.model_dir, scope=effective_scope, exclude_proj=cfg.exclude_proj)
    init_layers = cfg.layers if cfg.layers is not None else adapter.layer_indices()
    if not init_layers:
        raise RuntimeError(f"No quantizable layers discovered in {cfg.model_dir}")

    layer_ids, rate_map, plan_cb_map, proj_overrides, effective_rate_spec = _resolve_plan_rates(
        cfg, plan_obj, init_layers
    )

    backend, gpus = _resolve_quantize_backend(cfg.device, cfg.gpus, torch)
    used_hessian = cfg.hessian_dir is not None or cfg.dense_hessian_dir is not None
    model_name = cfg.model_dir.name
    model_fp = checkpoint_fingerprint(cfg.model_dir)
    hash_cache: dict[tuple[str, int, int], str] = {}
    shard_map_cache = _scan_checkpoint_shard_keys(cfg.model_dir)
    enc_tag = get_metal_encoder_source_tag() if backend == "metal" else get_encoder_source_tag()
    adapter_name = getattr(adapter, "name", cfg.adapter)
    strict_proj_plan = plan_obj is not None and plan_obj.get("granularity") == "projection"

    def _layer_cb(lid: int, rx2: int) -> int:
        if cfg.codebook_id is not None:
            return int(cfg.codebook_id)
        if lid in plan_cb_map:
            return int(plan_cb_map[lid])
        return default_codebook_for_bpw_x2(rx2)

    def _layer_prov(lid: int, hfp: str, layer_used_h: bool, weight_fp: str) -> ShardProvenance:
        rx2 = rate_map[lid]
        cid = _layer_cb(lid, rx2)
        exp_pr, exp_pc = _build_pipeline_layer_proj_maps(
            lid=lid, effective_scope=effective_scope, adapter=adapter, layer_rx2=rx2, layer_cid=cid,
            dense_rx2=dense_rx2, dense_cid=dense_cid, proj_overrides=proj_overrides, cb_id=cfg.codebook_id,
        )
        return ShardProvenance(
            expected_rx2=rx2, expected_cid=cid, expected_proj_rates=exp_pr, expected_proj_cbs=exp_pc,
            block_ldl=cfg.block_ldl, used_hessian=layer_used_h, hessian_fingerprint=hfp, seed=cfg.seed,
            damp=cfg.damp, warm_steps=cfg.warm_steps, model_dir_name=model_name, model_fingerprint=model_fp,
            scope=effective_scope, adapter=adapter_name, encoder_tag=enc_tag, shrink_alpha=cfg.shrink_alpha,
            hessian_mode="fp", weight_content_fp=weight_fp, allow_no_hessian=cfg.allow_no_hessian,
        )

    work_q: queue.Queue[int] = queue.Queue()
    skipped_layers: list[int] = []
    reused_pool_layers: list[int] = []
    layer_prov_map: dict[int, ShardProvenance] = {}

    has_moe_fn = getattr(adapter, "_has_moe_layer", None)
    idx_obj = getattr(adapter, "index", None)
    keys_fn = getattr(idx_obj, "keys", None)
    adapter_keys: set[str] | None = set(keys_fn()) if callable(keys_fn) else None

    def _is_moe_layer(lid: int) -> bool:
        if effective_scope == "experts":
            return True
        if effective_scope == "dense":
            return False
        return bool(callable(has_moe_fn) and has_moe_fn(lid))

    for lid in layer_ids:
        shard_path = cfg.out_dir / f"model-utq-L{lid:03d}.safetensors"
        rx2 = rate_map[lid]
        cid = _layer_cb(lid, rx2)
        if not valid_bpw_codebook(rx2, cid):
            raise ValueError(f"L{lid}: invalid (bpw_x2={rx2}, codebook_id={cid}) pairing")
        raw_hfp, layer_used_h = _combine_layer_hessian_fp(cfg, lid, hash_cache)
        hfp = f"{raw_hfp}+antithetic_b128" if (cfg.antithetic_mlp and not _is_moe_layer(lid)) else raw_hfp
        wfp = layer_weight_content_fingerprint(
            cfg.model_dir, lid, hash_cache=hash_cache, shard_map_cache=shard_map_cache
        )
        prov = _layer_prov(lid, hfp, layer_used_h, wfp)
        layer_prov_map[lid] = prov

        reused = try_resume_or_pool_shard(
            shard_path,
            prov=prov,
            layer_idx=lid,
            resume=cfg.resume,
            pool_dir=cfg.shard_pool_dir,
            verify_fn=verify_utq_safetensors,
            inspect_fn=inspect_utq_safetensors,
            pool_key_fn=shard_pool_key,
        )
        if reused == "resume":
            skipped_layers.append(lid)
            continue
        if reused == "pool":
            reused_pool_layers.append(lid)
            continue
        work_q.put(lid)

    results: dict[int, dict[str, Any]] = {}
    lock = threading.Lock()
    abort_ev = threading.Event()
    t_start = time.time()
    so_path: pathlib.Path | None = None
    metal_dylib: pathlib.Path | None = None
    metal_shader: pathlib.Path | None = None

    if not work_q.empty():
        if backend == "metal":
            metal_dylib, metal_shader = ensure_libutq_metal_enc()
        else:
            _validate_cuda_gpu_set(gpus, torch)
            so_path = ensure_libutq_enc(device_id=gpus[0])
            if used_hessian:
                for gid in gpus:
                    wdev = torch.device(f"cuda:{gid}")
                    eye = torch.eye(8, dtype=torch.float64, device=wdev)
                    c_w, _ = torch.linalg.cholesky_ex(eye)
                    _ = torch.linalg.solve_triangular(c_w, eye, upper=False, left=False)
                    del eye, c_w

        def _open_encoder(gpu_id: int) -> Any:
            if backend == "metal":
                return UtqMetalEncoder(device_id=0, n_slots=0, dylib_path=metal_dylib, shader_path=metal_shader)
            torch.cuda.set_device(gpu_id)
            return UtqCudaEncoder(device_id=gpu_id, n_slots=0, so_path=so_path)

        def worker(gpu_id: int) -> None:
            with _open_encoder(gpu_id) as enc:
                enc_dev = getattr(enc, "torch_device", None) or f"cuda:{gpu_id}"
                dev_label = "Metal" if backend == "metal" else f"GPU{gpu_id}"
                while not abort_ev.is_set():
                    try:
                        lid = work_q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        t0 = time.time()
                        prov = layer_prov_map[lid]
                        rx2, cid = prov.expected_rx2, prov.expected_cid
                        exp_pr, exp_pc = prov.expected_proj_rates, prov.expected_proj_cbs

                        h_dict: dict[str, Any] | None = None
                        su_cache: dict[tuple[str, int], Any] = {}
                        acc = LayerShardAccumulator()
                        h_modes_seen: set[str] = set()
                        row_swt_map: dict[str, Any] = {}

                        if cfg.antithetic_mlp and not _is_moe_layer(lid):
                            tgt_iter: Any = list(adapter.iter_quant_targets(lid))
                            if tgt_iter:
                                e_hint = int(tgt_iter[0].weight.shape[0]) if tgt_iter[0].weight.ndim == 3 else None
                                h_dict = _load_layer_hessians(
                                    cfg.hessian_dir, lid, cfg.shrink_alpha, num_experts_hint=e_hint,
                                    dense_hessian_dir=cfg.dense_hessian_dir,
                                )
                                tgt_iter, row_swt_map, h_dict = _apply_antithetic_dense_targets(
                                    tgt_iter, h_dict, adapter_keys
                                )
                        else:
                            tgt_iter = adapter.iter_quant_targets(lid)

                        for tgt in tgt_iter:
                            if h_dict is None:
                                e_hint = int(tgt.weight.shape[0]) if tgt.weight.ndim == 3 else None
                                h_dict = _load_layer_hessians(
                                    cfg.hessian_dir, lid, cfg.shrink_alpha, num_experts_hint=e_hint,
                                    dense_hessian_dir=cfg.dense_hessian_dir,
                                )

                            if (lid, tgt.prefix) in proj_overrides:
                                prx2, pcid = proj_overrides[(lid, tgt.prefix)]
                                t_rx2 = prx2
                                t_cid = pcid if cfg.codebook_id is None else int(cfg.codebook_id)
                            elif exp_pr is not None and tgt.prefix in exp_pr:
                                t_rx2 = int(exp_pr[tgt.prefix])
                                t_cid = (
                                    int(cfg.codebook_id)
                                    if cfg.codebook_id is not None
                                    else (int(exp_pc[tgt.prefix]) if exp_pc and tgt.prefix in exp_pc else cid)
                                )
                            elif strict_proj_plan or exp_pr is not None:
                                raise KeyError(
                                    f"Per-projection plan missing target prefix {tgt.prefix!r} on L{lid} "
                                    f"(planned prefixes: {sorted((exp_pr or {}).keys())})"
                                )
                            elif tgt.weight.ndim == 2 and dense_rx2 is not None and dense_cid is not None:
                                t_rx2 = dense_rx2
                                t_cid = dense_cid
                            else:
                                t_rx2 = tgt.rate_x2 if tgt.rate_x2 is not None else rx2
                                if tgt.cb_id is not None:
                                    t_cid = int(tgt.cb_id)
                                elif cfg.codebook_id is not None:
                                    t_cid = int(cfg.codebook_id)
                                elif tgt.rate_x2 is None:
                                    t_cid = cid
                                else:
                                    t_cid = default_codebook_for_bpw_x2(t_rx2)
                            if not valid_bpw_codebook(t_rx2, t_cid):
                                raise ValueError(f"{tgt.prefix}: invalid (bpw_x2={t_rx2}, codebook_id={t_cid})")

                            pad_K = pad_up(int(tgt.weight.shape[-1]), 128)
                            su_key = (tgt.sign_group or tgt.prefix, pad_K)
                            if su_key not in su_cache:
                                su_seed = derive_layer_su_seed(cfg.seed, lid, su_key[0])
                                su_cache[su_key] = make_rademacher_su(pad_K, su_seed, device=enc_dev)
                            su_f32 = su_cache[su_key]

                            H = h_dict.get(tgt.hessian_key)
                            if H is None and not cfg.allow_no_hessian:
                                raise KeyError(
                                    f"Missing required Hessian key {tgt.hessian_key!r} for layer {lid} "
                                    f"(available keys: {sorted(h_dict.keys())}); refusing silent fallback to no-LDLQ"
                                )
                            shared_H = tgt.shared_hessian
                            if H is not None and H.ndim == 2:
                                shared_H = True
                                tgt_hmode = "pooled"
                            elif H is not None and H.ndim == 3:
                                shared_H = False
                                tgt_hmode = "per_expert"
                            else:
                                tgt_hmode = "none"
                            h_modes_seen.add(tgt_hmode)

                            q_extra: dict[str, Any] = {}
                            if tgt.prefix in row_swt_map:
                                q_extra["row_swt"] = row_swt_map[tgt.prefix]
                            qres = quantize_weight_utq(
                                enc=enc,
                                W=tgt.weight,
                                H=H,
                                su_f32=su_f32,
                                rate_x2=t_rx2,
                                cb_id=t_cid,
                                damp=cfg.damp,
                                block_ldl=cfg.block_ldl,
                                shared_H=shared_H,
                                chunk_experts=cfg.chunk_experts,
                                warm_steps=cfg.warm_steps,
                                return_wq=False,
                                **q_extra,
                            )
                            acc.add_target(
                                tgt.prefix,
                                qres,
                                rate_x2=t_rx2,
                                cb_id=t_cid,
                                su_group=tgt.sign_group,
                                used_hessian=H is not None,
                                hessian_mode=tgt_hmode,
                                tensor_spec_cls=TensorWriteSpec,
                            )
                            del tgt, qres

                        if exp_pr is not None:
                            unseen = sorted(set(exp_pr.keys()) - acc.seen_prefixes)
                            if unseen:
                                raise KeyError(f"Per-projection plan specified unknown target(s) on L{lid}: {unseen}")

                        h_mode = (
                            "none"
                            if not h_modes_seen
                            else (
                                next(iter(h_modes_seen))
                                if len(h_modes_seen) == 1
                                else ("hybrid" if h_modes_seen == {"per_expert", "pooled"} else "mixed")
                            )
                        )
                        used_h_all = (
                            bool(acc.target_stats)
                            and all(bool(t.get("used_hessian")) for t in acc.target_stats)
                            and h_mode not in ("none", "rtn", "fallback")
                        )
                        actual_prov = dataclasses.replace(prov, used_hessian=used_h_all)
                        meta = actual_prov.build_metadata(
                            layer_idx=lid,
                            format_version=UTQ_FORMAT_VERSION,
                            mul_const=UTQ_MUL_CONST,
                            bit_order=UTQ_BIT_ORDER,
                            hessian_mode=h_mode,
                            cb_map=acc.cb_map,
                            rate_map_proj=acc.rate_map_proj,
                            target_stats=acc.target_stats,
                            orig_shapes=acc.orig_shapes,
                            su_aliases=acc.su_aliases,
                        )
                        shard_path = cfg.out_dir / f"model-utq-L{lid:03d}.safetensors"
                        data_start = write_aligned_safetensors_streaming(shard_path, acc.write_specs, metadata=meta)
                        acc.write_specs.clear()
                        row_swt_map.clear()
                        del h_dict, su_cache, tgt_iter
                        verify_utq_safetensors(shard_path, strict_utq=True)

                        if cfg.shard_pool_dir is not None:
                            save_to_pool(
                                shard_path,
                                actual_prov.pool_shard_path(cfg.shard_pool_dir, lid, pool_key_fn=shard_pool_key),
                                inspect_fn=inspect_utq_safetensors,
                            )

                        dt = time.time() - t0
                        fb_pct, mean_snr, mean_herr = acc.summary_metrics()
                        with lock:
                            results[lid] = {
                                "gpu": gpu_id,
                                "shard": shard_path.name,
                                "data_start": data_start,
                                "bpw_x2": rx2,
                                "codebook_id": cid,
                                "hessian_mode": h_mode,
                                "hessian_fingerprint": prov.hessian_fingerprint,
                                "signs_alias": acc.su_aliases,
                                "tb_fallback_pct": round(fb_pct, 4),
                                "elapsed_s": round(dt, 2),
                                "targets": acc.target_stats,
                            }
                            print(
                                f"utq: {dev_label} L{lid:03d} ({0.5*rx2:.1f}b cb={cid} bLDL={cfg.block_ldl} "
                                f"H={h_mode}) | SNR={mean_snr:.2f} dB H_err={mean_herr:.4f}% fb={fb_pct:.2f}% | "
                                f"{dt:.1f}s -> {shard_path.name}",
                                file=sys.stderr,
                                flush=True,
                            )
                    except Exception:
                        abort_ev.set()
                        raise
                    finally:
                        work_q.task_done()

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            for fut in [pool.submit(worker, g) for g in gpus]:
                fut.result()

    if cfg.finalize or cfg.layers is None or not cfg.resume:
        from ..embed_head import prune_stale_aux_shards

        prune_stale_aux_shards(
            cfg.out_dir,
            keep_embed=(eff_embed_rate is not None),
            keep_lm_head=(eff_lm_head_rate is not None),
        )

    aux_results: dict[str, Any] = {}
    if head_embed_plan is not None and (
        head_embed_plan.embed_prefix is not None or head_embed_plan.lm_head_prefix is not None
    ):
        from ..embed_head import quantize_embed_and_lm_head

        aux_results = quantize_embed_and_lm_head(
            model_dir=cfg.model_dir,
            out_dir=cfg.out_dir,
            embed_rate=eff_embed_rate,
            lm_head_rate=eff_lm_head_rate,
            lm_head_hessian=cfg.lm_head_hessian,
            lm_head_fisher=cfg.lm_head_fisher,
            no_lm_head_fisher=cfg.no_lm_head_fisher,
            hessian_dir=cfg.hessian_dir,
            cb_id=cfg.codebook_id,
            device_id=gpus[0],
            damp=cfg.damp,
            block_ldl=cfg.block_ldl,
            warm_steps=cfg.warm_steps,
            seed=cfg.seed,
            resume=cfg.resume,
            allow_no_hessian=cfg.allow_no_hessian,
            so_path=so_path,
            backend=backend,
            metal_dylib=metal_dylib,
            metal_shader=metal_shader,
            index=getattr(adapter, "index", None),
            model_fingerprint=model_fp,
            encoder_tag=enc_tag,
            plan=head_embed_plan,
        )

    elapsed_tot = time.time() - t_start
    if not cfg.finalize:
        out_unfin: dict[str, Any] = {
            "format": "utq.v1",
            "finalized": False,
            "model_dir": str(cfg.model_dir),
            "out_dir": str(cfg.out_dir),
            "backend": backend,
            "gpus": gpus,
            "skipped_resumed_layers": skipped_layers,
            "reused_pool_layers": reused_pool_layers,
            "encoded_layers": len(results),
            "total_elapsed_s": round(elapsed_tot, 2),
        }
        if aux_results:
            out_unfin["embed_lm_head"] = aux_results
        return out_unfin

    extra_cfg: dict[str, Any] = {
        "block_ldl": cfg.block_ldl,
        "damp": cfg.damp,
        "shrink_alpha": cfg.shrink_alpha,
        "warm_steps": cfg.warm_steps,
        "seed": format_seed_hex(cfg.seed),
        "rate_spec": effective_rate_spec,
        "backend": backend,
        "gpus": gpus,
        "skipped_resumed_layers": skipped_layers,
        "reused_pool_layers": reused_pool_layers,
        "encoded_layers": len(results),
        "copied_metadata": copied_meta,
    }
    if aux_results:
        extra_cfg["embed_lm_head"] = aux_results

    return finalize_utq_dir(
        cfg.out_dir,
        model_dir=cfg.model_dir,
        extra_config=extra_cfg,
        plan=plan_obj,
        expected_layers=layer_ids,
        layer_results_override=results,
        elapsed_s=elapsed_tot,
        require_license=cfg.require_license,
    )
