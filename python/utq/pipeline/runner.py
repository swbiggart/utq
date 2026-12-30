# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU / Metal streaming quantization runner for `utq.pipeline`."""
from __future__ import annotations

import concurrent.futures
import dataclasses
import pathlib
import queue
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
    save_to_pool,
    try_resume_or_pool_shard,
)
from ..adapters import get_adapter
from ..allocate import bpw_to_bpw_x2, extract_plan_aux_bpw, shard_pool_key
from .._core.encode_tui import EncodeProgressTUI, StageSpec
from ..encode.cuda import UtqCudaEncoder, ensure_libutq_enc, get_encoder_source_tag
from ..encode.math_ops import make_rademacher_su, pad_up, quantize_weight_utq  # noqa: F401 — test patch seam
from ..encode.metal import UtqMetalEncoder, ensure_libutq_metal_enc, get_metal_encoder_source_tag
from ..sequential.progress import deterministic_execution
from ..pack._inline_hstats import attach_measurement, emit_inline_stats
from .sequential_runner import build_layer_provenance_hfp, encode_pipeline_target, summarize_refit_metrics
from ..pack.constants import compatible_pool_tags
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
    _prepare_plan_and_scope,
    _resolve_dense_rate_cb,
    _resolve_plan_rates,
    _resolve_quantize_backend,
    _validate_cuda_gpu_set,
)


def quantize_model(cfg: QuantizeConfig, *, resolved_plugin: Any | None = None) -> dict[str, Any]:
    """Dispatch quantization to the selected encoder plugin (defaults to built-in `utq.v1` encoder)."""
    from ..plugins import (
        BUILTIN_ENCODER_NAME,
        PluginConfigError,
        resolve_encoder_plugin,
        validate_encoder_opts_mapping,
        validate_plugin_name,
    )

    enc_name = validate_plugin_name(cfg.encoder or BUILTIN_ENCODER_NAME)
    opts = validate_encoder_opts_mapping(cfg.encoder_opts)
    if enc_name != BUILTIN_ENCODER_NAME:
        if resolved_plugin is not None:
            if getattr(resolved_plugin, "name", None) != enc_name:
                raise PluginConfigError(
                    f"Resolved plugin {getattr(resolved_plugin, 'name', None)!r} does not match cfg.encoder={enc_name!r}"
                )
            plugin = resolved_plugin
        else:
            plugin = resolve_encoder_plugin(enc_name)
        return plugin.quantize(cfg, opts)
    if opts:
        raise PluginConfigError(
            f"Built-in encoder does not accept --encoder-opt values: {sorted(opts.keys())}"
        )
    return quantize_model_builtin(cfg)


def quantize_model_builtin(cfg: QuantizeConfig) -> dict[str, Any]:
    """Run multi-GPU streaming layer-at-a-time quantization into 16 KB-aligned `utq.v1` shards."""
    with deterministic_execution(bool(cfg.deterministic), seed=int(cfg.seed)):
        return _quantize_model_builtin_impl(cfg)


def _quantize_model_builtin_impl(cfg: QuantizeConfig) -> dict[str, Any]:
    import torch

    verify_lut_hashes()
    if cfg.hessian_dir is None and cfg.dense_hessian_dir is None:
        if cfg.mode == "sequential":
            raise ValueError(
                "Sequential mode requires Hessians; pass --hessian-dir or use --mode standard --allow-rtn-fallback."
            )
        if not cfg.allow_no_hessian:
            raise ValueError(
                "Refusing to quantize without Hessians (no-LDLQ degrades KL by ~12%). "
                "Pass --hessian-dir <dir> or explicitly pass --allow-rtn-fallback for RTN ablation."
            )

    plan_obj, effective_scope, selected = _prepare_plan_and_scope(cfg)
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

    excluded = (*cfg.exclude_proj, "linear_attn.out_proj") if cfg.mode == "sequential" else cfg.exclude_proj
    adapter = get_adapter(cfg.adapter, cfg.model_dir, scope=effective_scope, exclude_proj=excluded)
    init_layers = selected if selected is not None else (cfg.layers or adapter.layer_indices())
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
        shapes = {}
        exp_pr, exp_pc = _build_pipeline_layer_proj_maps(
            lid=lid, effective_scope=effective_scope, adapter=adapter, layer_rx2=rx2, layer_cid=cid,
            dense_rx2=dense_rx2, dense_cid=dense_cid, proj_overrides=proj_overrides,
            cb_id=cfg.codebook_id, shapes=shapes,
        )
        return ShardProvenance(
            expected_rx2=rx2, expected_cid=cid, expected_proj_rates=exp_pr, expected_proj_cbs=exp_pc,
            expected_shapes=shapes or None, exclude_proj=excluded, quant_mode=cfg.mode,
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
        hfp = build_layer_provenance_hfp(raw_hfp, cfg, is_moe=_is_moe_layer(lid))
        wfp = layer_weight_content_fingerprint(
            cfg.model_dir, lid, hash_cache=hash_cache, shard_map_cache=shard_map_cache
        )
        prov = _layer_prov(lid, hfp, layer_used_h, wfp)
        layer_prov_map[lid] = prov

        reused = try_resume_or_pool_shard(
            shard_path,
            pool_tags=compatible_pool_tags(enc_tag),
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

    has_aux = head_embed_plan is not None and (
        head_embed_plan.embed_prefix is not None or head_embed_plan.lm_head_prefix is not None
    )
    n_aux = (
        int(head_embed_plan.embed_prefix is not None) + int(head_embed_plan.lm_head_prefix is not None)
        if has_aux and head_embed_plan is not None
        else 0
    )
    tui_stages = [StageSpec("encode", "Encode layers", total=len(layer_ids), unit="layers")]
    if has_aux:
        tui_stages.append(StageSpec("embed_head", "Embed / LM head", total=n_aux, unit="shards"))
    if cfg.finalize:
        tui_stages.append(StageSpec("finalize", "Finalize", total=0, unit=""))
    be_label = "Metal" if backend == "metal" else f"CUDA ({','.join(f'GPU{g}' for g in gpus)})"

    with EncodeProgressTUI(
        title=model_name,
        subtitle=f"{effective_rate_spec} · {effective_scope}",
        backend=be_label,
        stages=tui_stages,
        layer_ids=layer_ids,
        no_tui=cfg.no_tui,
        progress_jsonl=cfg.progress_jsonl,
    ) as tui:
        tui.start_stage("encode")
        if skipped_layers:
            tui.mark_layers(skipped_layers, "resumed", stage_key="encode")
        if reused_pool_layers:
            tui.mark_layers(reused_pool_layers, "pooled", stage_key="encode")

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
                            eff_seed = (
                                (int(cfg.seed) ^ ((int(lid) + 1) * 0x9E3779B1)) & 0xFFFFFFFF
                                if cfg.deterministic
                                else int(cfg.seed)
                            )
                            if cfg.deterministic and backend == "cuda" and torch.cuda.is_available():
                                torch.cuda.manual_seed(eff_seed)
                            tui.layer_start(lid, worker=dev_label, stage_key="encode")
                            prov = layer_prov_map[lid]
                            rx2, cid = prov.expected_rx2, prov.expected_cid
                            exp_pr, exp_pc = prov.expected_proj_rates, prov.expected_proj_cbs

                            h_dict: dict[str, Any] | None = None
                            su_cache: dict[tuple[str, int], Any] = {}
                            acc = LayerShardAccumulator()
                            h_modes_seen: set[str] = set()
                            row_swt_map: dict[str, Any] = {}
                            refit_metrics: list[dict[str, float]] = []
                            t_viterbi_s = 0.0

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

                                t_v0 = time.monotonic()
                                qres, m_refit = encode_pipeline_target(
                                    enc=enc, tgt=tgt, H=H, h_dict=h_dict, su_f32=su_f32, t_rx2=t_rx2, t_cid=t_cid,
                                    shared_H=shared_H, cfg=cfg, row_swt=row_swt_map.get(tgt.prefix),
                                    quantize_fn=quantize_weight_utq, seed=eff_seed,
                                )
                                t_viterbi_s += max(0.0, time.monotonic() - t_v0)
                                if m_refit is not None:
                                    refit_metrics.append(m_refit)
                                acc.add_target(
                                    tgt.prefix, qres, rate_x2=t_rx2, cb_id=t_cid, su_group=tgt.sign_group,
                                    used_hessian=H is not None, hessian_mode=tgt_hmode, tensor_spec_cls=TensorWriteSpec,
                                )
                                attach_measurement(acc.target_stats[-1], qres, h_dict.get("hits"))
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
                            t_w0 = time.monotonic()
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
                            t_write_s = max(0.0, time.monotonic() - t_w0)

                            dt = time.time() - t0
                            fb_pct, mean_snr, mean_herr = acc.summary_metrics()
                            refit_detail = summarize_refit_metrics(refit_metrics)
                            plain_line = (
                                f"utq: {dev_label} L{lid:03d} ({0.5*rx2:.1f}b cb={cid} bLDL={cfg.block_ldl} "
                                f"H={h_mode}) | SNR={mean_snr:.2f} dB H_err={mean_herr:.4f}% fb={fb_pct:.2f}% | "
                                f"{dt:.1f}s -> {shard_path.name}"
                            )
                            with lock:
                                results[lid] = {
                                    "gpu": gpu_id, "shard": shard_path.name, "data_start": data_start,
                                    "bpw_x2": rx2, "codebook_id": cid, "hessian_mode": h_mode,
                                    "hessian_fingerprint": prov.hessian_fingerprint, "signs_alias": acc.su_aliases,
                                    "tb_fallback_pct": round(fb_pct, 4), "elapsed_s": round(dt, 2),
                                    "targets": acc.target_stats,
                                }
                            tui.layer_done(
                                lid, worker=dev_label, elapsed_s=dt, snr_db=mean_snr, h_err_pct=mean_herr,
                                fb_pct=fb_pct, detail=refit_detail, plain_line=plain_line,
                                timings={"viterbi": t_viterbi_s, "write": t_write_s}, stage_key="encode",
                            )
                        except Exception:
                            abort_ev.set()
                            tui.mark_layers([lid], "failed", stage_key="encode")
                            raise
                        finally:
                            work_q.task_done()

            run_gpus = gpus
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(run_gpus)) as pool:
                for fut in [pool.submit(worker, g) for g in run_gpus]:
                    fut.result()
            results = {lid: results[lid] for lid in sorted(results)}

        tui.finish_stage(
            "encode",
            detail=f"{len(results)} enc, {len(skipped_layers)} res, {len(reused_pool_layers)} pool",
        )

        emit_inline_stats(cfg.out_dir, model_name, model_fp, layer_ids, partial=cfg.layers is not None)
        if cfg.finalize or cfg.layers is None or not cfg.resume:
            from ..embed_head import prune_stale_aux_shards

            prune_stale_aux_shards(
                cfg.out_dir,
                keep_embed=(eff_embed_rate is not None),
                keep_lm_head=(eff_lm_head_rate is not None),
            )

        aux_results: dict[str, Any] = {}
        if has_aux and head_embed_plan is not None:
            from ..embed_head import quantize_embed_and_lm_head

            tui.start_stage("embed_head")
            aux_results = quantize_embed_and_lm_head(
                model_dir=cfg.model_dir, out_dir=cfg.out_dir,
                embed_rate=eff_embed_rate,
                lm_head_rate=eff_lm_head_rate,
                lm_head_hessian=cfg.lm_head_hessian,
                lm_head_fisher=cfg.lm_head_fisher,
                no_lm_head_fisher=cfg.no_lm_head_fisher,
                hessian_dir=cfg.hessian_dir,
                cb_id=cfg.codebook_id,
                device_id=gpus[0],
                damp=cfg.damp, block_ldl=cfg.block_ldl, warm_steps=cfg.warm_steps,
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
            tui.finish_stage("embed_head", done=len(aux_results))

        elapsed_tot = time.time() - t_start
        if not cfg.finalize:
            out_unfin: dict[str, Any] = {
                "format": "utq.v1", "finalized": False, "model_dir": str(cfg.model_dir),
                "out_dir": str(cfg.out_dir), "mode": cfg.mode, "deterministic": bool(cfg.deterministic),
                "backend": backend, "gpus": gpus, "skipped_resumed_layers": skipped_layers,
                "reused_pool_layers": reused_pool_layers, "encoded_layers": len(results),
                "total_elapsed_s": round(elapsed_tot, 2),
            }
            if aux_results:
                out_unfin["embed_lm_head"] = aux_results
            return out_unfin

        tui.start_stage("finalize", detail="utq_config.json")
        extra_cfg: dict[str, Any] = {
            "mode": cfg.mode, "deterministic": bool(cfg.deterministic), "block_ldl": cfg.block_ldl,
            "damp": cfg.damp, "shrink_alpha": cfg.shrink_alpha, "warm_steps": cfg.warm_steps,
            "seed": format_seed_hex(cfg.seed), "rate_spec": effective_rate_spec, "backend": backend,
            "gpus": gpus, "skipped_resumed_layers": skipped_layers, "reused_pool_layers": reused_pool_layers,
            "encoded_layers": len(results), "copied_metadata": copied_meta,
        }
        if aux_results:
            extra_cfg["embed_lm_head"] = aux_results

        fin_res = finalize_utq_dir(
            cfg.out_dir,
            model_dir=cfg.model_dir,
            extra_config=extra_cfg,
            plan=plan_obj,
            expected_layers=layer_ids,
            expected_prefixes={i: list(p.expected_proj_rates or {}) for i, p in layer_prov_map.items()},
            layer_results_override=results,
            elapsed_s=elapsed_tot,
            require_license=cfg.require_license,
        )
        tui.finish_stage("finalize")
        return fin_res
