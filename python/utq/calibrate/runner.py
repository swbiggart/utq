# SPDX-License-Identifier: Apache-2.0
"""Chunked-wave calibration, `--hessians-only` Hessian pack builder, and inline multi-bpw runner."""
from __future__ import annotations

import gc
import time
from dataclasses import replace
from typing import Any, Callable

from .._core.shard import (
    ShardProvenance, _scan_checkpoint_shard_keys, format_seed_hex,
    hessian_source_fingerprint, layer_weight_content_fingerprint, try_resume_or_pool_shard,
)
from ..allocate import shard_pool_key
from .._core.encode_tui import EncodeProgressTUI, StageSpec
from ..encode.cuda import UtqCudaEncoder, ensure_libutq_enc, get_encoder_source_tag
from ..encode.math_ops import make_hadamard_128
from ..pack._inline_hstats import CalibratedStats
from ..pack.constants import compatible_pool_tags
from ..pack import (
    checkpoint_fingerprint, default_codebook_for_bpw_x2, detect_moe_activation,
    finalize_utq_dir, inspect_utq_safetensors, valid_bpw_codebook, verify_lut_hashes, verify_utq_safetensors,
)
from ..sequential.progress import deterministic_execution
from .data import (
    CalibrationConfig,
    _load_hf_model,
    _validate_calibrate_config,
    build_calibration_provenance,
    load_mixed_calibration_tokens,
    resolve_calibration_paths,
)
from .discovery import (
    _MoeLayerSpec, is_looped,
    _discover_layer_moe_spec,
    _find_decoder_layers,
    _iter_layer_linear_groups,
    _validate_calibrate_layer_specs,
)
from .hessians import (
    LmHeadHessianAccumulator,
    finalize_saved_hessian_pack,
    persist_wave_hessians_only,
    setup_lm_head_capture,
)
from .hooks import capture_wave_hessians
from .hybrid import (
    build_hybrid_expected_proj_maps,
    capture_lm_head_only,
    load_dense_hessians_for_layer,
    preload_target_plans as _preload_target_plans,
    prepare_target_rate_maps as _prepare_target_rate_maps,
    quantize_calibrated_lm_heads,
    quantize_hybrid_wave_layer,
)
from .quant import quantize_dense_wave_layer, quantize_moe_wave_layer
from .stream import stream_calibrate_layers
from .disk import disk_calibrate_layers, load_disk_skeleton


def _mps_available(torch_mod: Any) -> bool:
    backends = getattr(torch_mod, "backends", None)
    mps = getattr(backends, "mps", None)
    avail = getattr(mps, "is_available", None)
    return bool(callable(avail) and avail())


def _empty_device_cache(torch_mod: Any, device: Any) -> None:
    dev_type = getattr(device, "type", "")
    if dev_type == "cuda" and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
    elif dev_type == "mps":
        empty_fn = getattr(getattr(torch_mod, "mps", None), "empty_cache", None)
        if callable(empty_fn):
            empty_fn()


def _run_calibration_waves(
    *,
    cfg: CalibrationConfig,
    model: Any,
    layers_mod: Any,
    layer_pfx: str,
    target_layers: list[int],
    use_moe_on_layer: dict[int, bool],
    moe_specs: dict[int, _MoeLayerSpec],
    moe_act_mode: int,
    moe_swiglu_limit: float,
    moe_linear_beta: float,
    cal_docs: list[Any],
    device: Any,
    lm_mod: Any | None,
    lm_head_acc: LmHeadHessianAccumulator | None,
    on_wave: Callable[
        [
            list[int],
            dict[tuple[int, str], Any],
            dict[int, Any],
            dict[int, Any],
            dict[int, Any],
            dict[int, list[tuple[str, str, str, Any]]],
        ],
        None,
    ],
    use_dense_on_layer: dict[int, bool] | None = None,
    progress: Any | None = None,
) -> None:
    import torch

    if cfg.stream_layers or cfg.stream_from_disk:
        driver = disk_calibrate_layers if cfg.stream_from_disk else stream_calibrate_layers
        options = dict(cfg=cfg) if cfg.stream_from_disk else dict(
            layers_mod=layers_mod, layer_pfx=layer_pfx, layers_per_wave=cfg.layers_per_wave,
            exclude_proj=cfg.exclude_proj, stage_moe_to_cpu=not cfg.hessians_only,
        )
        driver(
            model=model, capture_layer_ids=target_layers, **options,
            use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs,
            moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
            cal_docs=cal_docs, device=device, lm_head_acc=lm_head_acc, lm_head_mod=lm_mod,
            use_dense_on_layer=use_dense_on_layer, on_wave_captured=on_wave, progress=progress,
        )
        return

    for w0 in range(0, len(target_layers), cfg.layers_per_wave):
        wave = target_layers[w0 : w0 + cfg.layers_per_wave]
        head = w0 + len(wave) == len(target_layers) and lm_head_acc is not None and lm_mod is not None
        H_cpu, moe_H_gu, moe_H_dn, moe_hits, wave_linears = capture_wave_hessians(
            model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, wave=wave,
            use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs,
            moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
            cal_docs=cal_docs, device=device, use_dense_on_layer=use_dense_on_layer,
            exclude_proj=cfg.exclude_proj, lm_head_mod=lm_mod if head else None, lm_head_acc=lm_head_acc if head else None,
            stage_moe_to_cpu=not cfg.hessians_only, gpus=cfg.gpus,
            early_stop_after_layer=None if head or is_looped(getattr(model, "config", None)) else max(wave),
            progress=progress,
        )
        on_wave(wave, H_cpu, moe_H_gu, moe_H_dn, moe_hits, wave_linears)
        for tensors in (H_cpu, moe_H_gu, moe_H_dn, moe_hits):
            tensors.clear()
        gc.collect()
        _empty_device_cache(torch, device)


def run_calibration(cfg: CalibrationConfig) -> dict[str, Any]:
    """Run wave-chunked FP32->FP64 calibration (`--hessians-only` or inline multi-bpw `utq.v1`)."""
    with deterministic_execution(bool(cfg.deterministic), seed=int(cfg.seed)):
        return _run_calibration_body(cfg)


def _run_calibration_body(cfg: CalibrationConfig) -> dict[str, Any]:
    import torch

    from .._core.target_coverage import target_shapes
    from .coverage import calibration_targets, validate_bindings
    dev_kind, primary_gid = _validate_calibrate_config(cfg)
    targets = calibration_targets(cfg)
    verify_lut_hashes()
    t_start = time.time()

    if dev_kind == "mps":
        if not _mps_available(torch):
            raise RuntimeError("Requested --device mps/metal, but PyTorch MPS is not available on this host.")
        device = torch.device("mps")
    elif dev_kind == "cpu":
        device = torch.device("cpu")
    elif dev_kind == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested CUDA calibration (--device cuda:{primary_gid}), but CUDA is not available. "
                "On Apple Silicon use '--hessians-only --device mps' followed by 'utq quantize --device metal'."
            )
        torch.cuda.set_device(primary_gid)
        device = torch.device(f"cuda:{primary_gid}")
    elif torch.cuda.is_available():
        torch.cuda.set_device(primary_gid)
        device = torch.device(f"cuda:{primary_gid}")
    elif cfg.hessians_only:
        device = torch.device("mps") if _mps_available(torch) else torch.device("cpu")
    else:
        raise RuntimeError(
            "Inline calibration+quantization (--target ...) requires NVIDIA CUDA, which is not available. "
            "On Apple Silicon use '--hessians-only --device mps' followed by 'utq quantize --device metal'."
        )

    so_path = None if cfg.hessians_only else ensure_libutq_enc(device_id=primary_gid)
    tokenizer, model = load_disk_skeleton(cfg) if cfg.stream_from_disk else _load_hf_model(
        cfg.model_dir,
        primary_gid,
        device=device,
        trust_remote_code=cfg.trust_remote_code,
        gpus=cfg.gpus,
        stream_layers=cfg.stream_layers,
    )
    layer_pfx, layers_mod = _find_decoder_layers(model)
    n_total = len(layers_mod)
    model_name = cfg.model_dir.name
    model_fp = checkpoint_fingerprint(cfg.model_dir)

    moe_specs: dict[int, _MoeLayerSpec] = {}
    for lid in range(n_total):
        mspec = _discover_layer_moe_spec(layers_mod[lid], f"{layer_pfx}.{lid}")
        if mspec is not None:
            moe_specs[lid] = mspec
    moe_act_mode, moe_swiglu_limit, moe_linear_beta = detect_moe_activation(
        getattr(model, "config", None), cfg.model_dir
    )

    preloaded_plans, effective_scope, target_rate_specs = _preload_target_plans(cfg, model_name, bool(moe_specs))
    if cfg.layers is not None:
        layer_ids = list(cfg.layers)
    elif effective_scope == "experts":
        layer_ids = sorted(moe_specs.keys())
    else:
        layer_ids = list(range(n_total))

    _validate_calibrate_layer_specs(
        layers_mod, layer_pfx, moe_specs, effective_scope=effective_scope,
        layer_ids=layer_ids, hf_cfg=getattr(model, "config", None), model_name=model_name, exclude_proj=cfg.exclude_proj,
    )

    use_moe_on_layer = {lid: (lid in moe_specs and effective_scope != "dense") for lid in layer_ids}
    need_specs = (targets is not None or effective_scope == "all" or cfg.dense_hessian_dir is not None
                  or (effective_scope == "dense" and (moe_specs or cfg.exclude_proj))
                  or any(tr.dense_rx2 is not None for tr in target_rate_specs.values()))
    dense_specs_by_layer = {
        lid: _iter_layer_linear_groups(
            layers_mod[lid], f"{layer_pfx}.{lid}", allow_moe=lid in moe_specs,
            allow_empty=use_moe_on_layer[lid] or bool(cfg.exclude_proj), exclude_proj=cfg.exclude_proj,
        )
        for lid in layer_ids if need_specs and (effective_scope == "all" or not use_moe_on_layer[lid])
    }
    if cfg.exclude_proj and (targets or effective_scope == "dense"):
        layer_ids = [i for i in layer_ids if i in (targets or {}) or use_moe_on_layer[i] or dense_specs_by_layer.get(i)]
    validate_bindings(targets, layers_mod, layer_ids, layer_pfx, {} if effective_scope == "dense" else moe_specs,
                      dense_specs_by_layer, capture_only=cfg.hessians_only)
    use_dense_on_layer = {lid: lid in dense_specs_by_layer or not use_moe_on_layer[lid] for lid in layer_ids}
    hook_dense_on_layer = {lid: (use_dense_on_layer[lid] and cfg.dense_hessian_dir is None) for lid in layer_ids}
    shrink_alpha_meta: float | None = cfg.shrink_alpha if any(use_moe_on_layer.values()) else None

    if cfg.dense_hessian_dir is not None:
        for lid, groups in dense_specs_by_layer.items():
            load_dense_hessians_for_layer(cfg.dense_hessian_dir, lid, groups, shapes_only=True)
    cal_paths, norm_weights = resolve_calibration_paths(cfg)
    cal_docs = load_mixed_calibration_tokens(
        cal_paths,
        tokenizer,
        n_docs=cfg.cal_docs,
        seq_len=cfg.cal_len,
        shuffle_seed=cfg.cal_shuffle_seed,
        strict_count=True,
        chat_template=cfg.chat_template,
        weights=norm_weights,
    )
    tot_cal_toks = sum(int(d.numel()) for d in cal_docs)
    cal_file_name, cal_sha, cal_hfp, mix_cal_meta = build_calibration_provenance(
        cfg, len(cal_docs), cal_docs=cal_docs, resolved_paths=cal_paths
    )
    mode_tag = "hessians-only" if cfg.hessians_only else f"targets={list(cfg.out_dirs.keys())}"
    stream_tag = " stream=disk" if cfg.stream_from_disk else " stream=on" if cfg.stream_layers else ""
    gpus_tag = f" gpus={cfg.gpus}" if cfg.gpus is not None else ""
    dev_tag = f" dev={device}" if getattr(device, "type", "") != "cuda" else ""
    load_msg = (
        f"utq: loaded {model_name} ({n_total}L, prefix={layer_pfx!r}, scope={effective_scope}, "
        f"moe_layers={sum(use_moe_on_layer.values())}) | "
        f"calib={len(cal_docs)} docs ({tot_cal_toks} tok, sha={cal_sha}, shuf={cfg.cal_shuffle_seed}) | "
        f"{mode_tag} | wave={cfg.layers_per_wave}L{stream_tag}{gpus_tag}{dev_tag}"
    )

    if cfg.save_hessians_dir is not None:
        cfg.save_hessians_dir.mkdir(parents=True, exist_ok=True)

    if cfg.hessians_only:
        assert cfg.save_hessians_dir is not None
        save_dir = cfg.save_hessians_dir
        lm_pfx, lm_mod, lm_head_acc, lm_reason = setup_lm_head_capture(
            model, model_dir=cfg.model_dir, save_hessians_dir=save_dir,
            stream_layers=cfg.stream_layers or cfg.stream_from_disk,
            layer_ids=layer_ids, n_total=n_total, will_run_forward=bool(layer_ids),
            capture_fisher=cfg.capture_lm_head_fisher,
        )
        captured_only_layers: list[int] = []
        with EncodeProgressTUI(
            title=model_name, subtitle=f"hessians-only · {effective_scope} · {len(cal_docs)} docs",
            backend=str(device).upper(),
            stages=[
                StageSpec("capture", "Capture Hessians", total=len(layer_ids), unit="layers"),
                StageSpec("finalize", "Write pack", total=0, unit=""),
            ],
            layer_ids=layer_ids, no_tui=cfg.no_tui, progress_jsonl=cfg.progress_jsonl,
        ) as tui:
            tui.log(load_msg)
            tui.start_stage("capture")

            def _persist_wave(
                wave: list[int],
                H_cpu: dict[tuple[int, str], Any],
                moe_H_gu: dict[int, Any],
                moe_H_dn: dict[int, Any],
                moe_hits: dict[int, Any],
                wave_linears: dict[int, list[tuple[str, str, str, Any]]],
            ) -> None:
                persist_wave_hessians_only(
                    save_dir, wave, use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs, H_cpu=H_cpu,
                    moe_H_gu=moe_H_gu, moe_H_dn=moe_H_dn, moe_hits=moe_hits, wave_linears=wave_linears,
                )
                captured_only_layers.extend(wave)
                for w_lid in wave:
                    tui.layer_done(w_lid, stage_key="capture", plain_line="")

            _run_calibration_waves(
                cfg=cfg, model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, target_layers=layer_ids,
                use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs, moe_act_mode=moe_act_mode,
                moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta, cal_docs=cal_docs,
                device=device, lm_mod=lm_mod, lm_head_acc=lm_head_acc, on_wave=_persist_wave,
                use_dense_on_layer=use_dense_on_layer, progress=tui,
            )
            tui.finish_stage("capture")
            tui.start_stage("finalize", detail="MANIFEST.sha256")
            lm_status, pack_info = finalize_saved_hessian_pack(
                save_dir, lm_head_acc=lm_head_acc, lm_pfx=lm_pfx, lm_reason=lm_reason,
                model_dir_name=model_name, model_fingerprint=model_fp, scope=effective_scope,
                layer_ids=captured_only_layers, n_total=n_total, cal_docs_n=len(cal_docs), cal_len=cfg.cal_len,
                cal_file_name=cal_file_name, cal_file_sha256=cal_sha, cal_shuffle_seed=cfg.cal_shuffle_seed,
                trust_remote_code=cfg.trust_remote_code, stream_layers=cfg.stream_layers, gpus=cfg.gpus,
                stream_from_disk=cfg.stream_from_disk,
                mix_cal_files=mix_cal_meta, chat_template=cfg.chat_template, deterministic=cfg.deterministic, seed=cfg.seed,
            )
            tui.finish_stage("finalize")
        return {
            "mode": "hessians_only",
            "format": "utq.hessian_pack.v1",
            "save_hessians_dir": str(save_dir),
            "model_dir_name": model_name,
            "model_fingerprint": model_fp,
            "scope": effective_scope,
            "layers": pack_info["meta"]["layers"],
            "layer_files": pack_info["layer_files"],
            "lm_head_hessian": lm_status,
            "meta_path": pack_info["meta_path"],
            "manifest_path": pack_info["manifest_path"],
            "manifest_sha256": pack_info["manifest_sha256"],
            "cal_docs": len(cal_docs),
            "cal_len": cfg.cal_len,
            "cal_file": cal_file_name,
            "cal_file_sha256": cal_sha,
            "cal_shuffle_seed": cfg.cal_shuffle_seed,
            "trust_remote_code": bool(cfg.trust_remote_code),
            "stream_layers": bool(cfg.stream_layers), "stream_from_disk": cfg.stream_from_disk,
            "gpus": [int(g) for g in cfg.gpus] if cfg.gpus is not None else None,
            "total_elapsed_s": round(time.time() - t_start, 2),
        }

    enc_tag = get_encoder_source_tag()
    if cfg.shard_pool_dir is not None:
        cfg.shard_pool_dir.mkdir(parents=True, exist_ok=True)

    rate_maps, plan_objs, plan_cbs, proj_ov_maps, copied_meta_map = _prepare_target_rate_maps(
        cfg, preloaded_plans, target_rate_specs, layer_ids
    )
    layer_results: dict[str, dict[int, dict[str, Any]]] = {r: {} for r in cfg.out_dirs}
    skipped_map: dict[str, list[int]] = {r: [] for r in cfg.out_dirs}
    reused_map: dict[str, list[int]] = {r: [] for r in cfg.out_dirs}
    hash_cache: dict[tuple[str, int, int], str] = {}
    shard_map_cache = _scan_checkpoint_shard_keys(cfg.model_dir)
    layer_wfps: dict[int, str] = {}

    def _make_prov(rspec: str, lid: int, hmode: str) -> ShardProvenance:
        rx2 = rate_maps[rspec][lid]
        cid = int(cfg.cb_id) if cfg.cb_id is not None else int(plan_cbs[rspec].get(lid, default_codebook_for_bpw_x2(rx2)))
        if not valid_bpw_codebook(rx2, cid):
            raise ValueError(f"L{lid} ({rspec}): invalid (rate_x2={rx2}, cb_id={cid}) pairing")
        pr, pc = build_hybrid_expected_proj_maps(
            lid=lid, effective_scope=effective_scope, use_moe=use_moe_on_layer[lid],
            mspec=moe_specs.get(lid), dense_specs=dense_specs_by_layer.get(lid, []),
            layer_rx2=rx2, layer_cid=cid, target_rates=target_rate_specs[rspec],
            proj_overrides=proj_ov_maps[rspec], cb_id=cfg.cb_id,
        )
        layer_hfp = f"{cal_hfp}:antithetic_b128" if (cfg.antithetic_mlp and not use_moe_on_layer[lid]) else cal_hfp
        if cfg.dense_hessian_dir is not None and use_dense_on_layer[lid]:
            dhfp = hessian_source_fingerprint(cfg.dense_hessian_dir, lid, cfg.shrink_alpha, hash_cache=hash_cache)
            layer_hfp = f"{layer_hfp}:dense_h={dhfp}"
        wfp = layer_wfps.setdefault(
            lid, layer_weight_content_fingerprint(cfg.model_dir, lid, hash_cache=hash_cache,
                                                  shard_map_cache=shard_map_cache),
        )
        return ShardProvenance(
            expected_rx2=rx2, expected_cid=cid, expected_proj_rates=pr, expected_proj_cbs=pc,
            exclude_proj=cfg.exclude_proj, quant_mode="standard",
            expected_shapes=target_shapes(targets[lid]) if targets else None,
            block_ldl=cfg.block_ldl, used_hessian=True, hessian_fingerprint=layer_hfp, seed=cfg.seed,
            damp=cfg.damp, warm_steps=cfg.warm_steps, model_dir_name=model_name, model_fingerprint=model_fp,
            scope=effective_scope, adapter="hf_calibrate", encoder_tag=enc_tag, shrink_alpha=shrink_alpha_meta,
            cal_docs=len(cal_docs), cal_len=cfg.cal_len, cal_file_name=cal_file_name, cal_file_sha256=cal_sha,
            cal_shuffle_seed=cfg.cal_shuffle_seed, hessian_mode=hmode, cal_sig=layer_hfp, weight_content_fp=wfp,
        )

    pending_dirs = {}
    for lid in layer_ids:
        pending = {}
        dense_mode = "dense_wave+antithetic_b128" if cfg.antithetic_mlp else "dense_wave"
        layer_hmode = (
            "hybrid_wave"
            if (use_moe_on_layer[lid] and use_dense_on_layer[lid])
            else ("moe_wave" if use_moe_on_layer[lid] else dense_mode)
        )
        for rspec, odir in cfg.out_dirs.items():
            sp = odir / f"model-utq-L{lid:03d}.safetensors"
            stats = CalibratedStats(lid) if use_moe_on_layer[lid] else None
            reused = try_resume_or_pool_shard(
                sp, prov=_make_prov(rspec, lid, layer_hmode), layer_idx=lid,
                pool_tags=compatible_pool_tags(enc_tag), accept_fn=stats.accept if stats else None,
                resume=cfg.resume, pool_dir=cfg.shard_pool_dir,
                verify_fn=verify_utq_safetensors, inspect_fn=inspect_utq_safetensors, pool_key_fn=shard_pool_key,
            )
            if reused and stats:
                stats.restore(sp, model_name)
            if reused == "resume":
                skipped_map[rspec].append(lid)
            elif reused == "pool":
                reused_map[rspec].append(lid)
            else:
                pending[rspec] = odir
        if pending:
            pending_dirs[lid] = pending
    pending_layers = list(pending_dirs)

    verified_msg = (
        f"utq: {len(layer_ids) - len(pending_layers)}/{len(layer_ids)} layers already verified; "
        f"running {len(pending_layers)} layers in waves of {cfg.layers_per_wave}"
    )

    need_inline_lm = any(tr.lm_head_rx2 is not None for tr in target_rate_specs.values())
    force_lm_cap = need_inline_lm and cfg.lm_head_hessian is None
    cap_fisher = bool(
        cfg.capture_lm_head_fisher or (force_lm_cap and not cfg.no_lm_head_fisher and cfg.lm_head_fisher is None)
    )
    lm_pfx, lm_mod, lm_head_acc, lm_reason = setup_lm_head_capture(
        model, model_dir=cfg.model_dir, save_hessians_dir=cfg.save_hessians_dir,
        stream_layers=cfg.stream_layers or cfg.stream_from_disk, layer_ids=layer_ids, n_total=n_total,
        will_run_forward=bool(pending_layers or force_lm_cap),
        capture_fisher=cap_fisher, force_capture=force_lm_cap,
    )
    H128 = make_hadamard_128(device, dtype=torch.float32)

    need_inline_aux = any(tr.lm_head_rx2 is not None or tr.embed_rx2 is not None for tr in target_rate_specs.values())
    cal_stages = [StageSpec("calibrate", "Calibrate waves", total=len(layer_ids), unit="layers")]
    if need_inline_aux:
        n_aux_t = sum(
            int(tr.lm_head_rx2 is not None) + int(tr.embed_rx2 is not None)
            for tr in target_rate_specs.values()
        )
        cal_stages.append(StageSpec("lm_head", "Embed / LM head", total=n_aux_t, unit="shards"))
    if cfg.finalize:
        cal_stages.append(StageSpec("finalize", "Finalize", total=len(cfg.out_dirs), unit="targets"))
    be_lbl = f"CUDA ({','.join(f'GPU{g}' for g in cfg.gpus)})" if cfg.gpus else str(device).upper()

    written_hessian_layers: list[int] = []
    with EncodeProgressTUI(
        title=model_name, subtitle=f"{effective_scope} · {len(cfg.out_dirs)} target(s) · {len(cal_docs)} docs",
        backend=be_lbl, stages=cal_stages, layer_ids=layer_ids,
        no_tui=cfg.no_tui, progress_jsonl=cfg.progress_jsonl,
    ) as tui:
        tui.log(load_msg)
        tui.log(verified_msg)
        tui.start_stage("calibrate")
        pending_set = set(pending_layers)
        resumed_done = [
            lid for lid in layer_ids if lid not in pending_set and all(lid in skipped_map[r] for r in cfg.out_dirs)
        ]
        pooled_done = [lid for lid in layer_ids if lid not in pending_set and lid not in set(resumed_done)]
        if resumed_done:
            tui.mark_layers(resumed_done, "resumed", stage_key="calibrate")
        if pooled_done:
            tui.mark_layers(pooled_done, "pooled", stage_key="calibrate")

        if pending_layers:
            with UtqCudaEncoder(device_id=primary_gid, n_slots=0, so_path=so_path) as enc:

                def _quantize_wave(
                    wave: list[int],
                    H_cpu: dict[tuple[int, str], Any],
                    moe_H_gu: dict[int, Any],
                    moe_H_dn: dict[int, Any],
                    moe_hits: dict[int, Any],
                    wave_linears: dict[int, list[tuple[str, str, str, Any]]],
                ) -> None:
                    for lid in wave:
                        layer_cfg = replace(cfg, out_dirs=pending_dirs[lid])
                        l_specs = wave_linears.get(lid) or dense_specs_by_layer.get(lid, [])
                        if cfg.dense_hessian_dir is not None and l_specs:
                            H_cpu.update(load_dense_hessians_for_layer(cfg.dense_hessian_dir, lid, l_specs))
                        if use_moe_on_layer[lid] and l_specs:
                            quantize_hybrid_wave_layer(
                                cfg=layer_cfg, enc=enc, lid=lid, mspec=moe_specs[lid], l_specs=l_specs,
                                h_gu_raw=moe_H_gu.pop(lid), h_dn_raw=moe_H_dn.pop(lid), hits_l=moe_hits.pop(lid),
                                H_cpu=H_cpu, H128=H128, device=device, plan_objs=plan_objs,
                                proj_ov_maps=proj_ov_maps, make_prov=_make_prov, layer_results=layer_results,
                                progress=tui,
                            )
                        elif use_moe_on_layer[lid]:
                            quantize_moe_wave_layer(
                                cfg=layer_cfg, enc=enc, lid=lid, mspec=moe_specs[lid],
                                h_gu_raw=moe_H_gu.pop(lid), h_dn_raw=moe_H_dn.pop(lid), hits_l=moe_hits.pop(lid),
                                device=device, plan_objs=plan_objs, proj_ov_maps=proj_ov_maps,
                                make_prov=_make_prov, layer_results=layer_results, progress=tui,
                            )
                        else:
                            quantize_dense_wave_layer(
                                cfg=layer_cfg, enc=enc, lid=lid, l_specs=l_specs,
                                H_cpu=H_cpu, H128=H128, device=device, plan_objs=plan_objs,
                                proj_ov_maps=proj_ov_maps, make_prov=_make_prov, layer_results=layer_results,
                                layer_mod=layers_mod[lid], progress=tui,
                            )
                        if cfg.save_hessians_dir is not None and (cfg.save_hessians_dir / f"layer_{lid:03d}.pt").is_file():
                            written_hessian_layers.append(lid)

                _run_calibration_waves(
                    cfg=cfg, model=model, layers_mod=layers_mod, layer_pfx=layer_pfx,
                    target_layers=pending_layers, use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs,
                    moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
                    cal_docs=cal_docs, device=device, lm_mod=lm_mod, lm_head_acc=lm_head_acc, on_wave=_quantize_wave,
                    use_dense_on_layer=hook_dense_on_layer, progress=tui,
                )
        elif force_lm_cap and lm_head_acc is not None and lm_mod is not None:
            if cfg.stream_layers or cfg.stream_from_disk:
                _run_calibration_waves(
                    model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, target_layers=[],
                    cfg=cfg, use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs,
                    moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
                    cal_docs=cal_docs, device=device, lm_head_acc=lm_head_acc, lm_mod=lm_mod,
                    on_wave=lambda *_a: None, progress=tui,
                )
            else:
                capture_lm_head_only(
                    model=model, cal_docs=cal_docs, device=device, lm_head_mod=lm_mod, lm_head_acc=lm_head_acc
                )
        tui.finish_stage("calibrate")

        if cfg.save_hessians_dir is not None and (written_hessian_layers or lm_head_acc is not None):
            finalize_saved_hessian_pack(
                cfg.save_hessians_dir,
                lm_head_acc=lm_head_acc, lm_pfx=lm_pfx, lm_reason=lm_reason,
                model_dir_name=model_name, model_fingerprint=model_fp, scope=effective_scope,
                layer_ids=written_hessian_layers, n_total=n_total, cal_docs_n=len(cal_docs), cal_len=cfg.cal_len,
                cal_file_name=cal_file_name, cal_file_sha256=cal_sha, cal_shuffle_seed=cfg.cal_shuffle_seed,
                trust_remote_code=cfg.trust_remote_code, stream_layers=cfg.stream_layers, gpus=cfg.gpus,
                stream_from_disk=cfg.stream_from_disk,
                mix_cal_files=mix_cal_meta, chat_template=cfg.chat_template, deterministic=cfg.deterministic, seed=cfg.seed,
            )

        if need_inline_aux:
            tui.start_stage("lm_head")
        aux_by_target = quantize_calibrated_lm_heads(
            cfg=cfg, target_rate_specs=target_rate_specs, lm_head_acc=lm_head_acc,
            primary_gid=primary_gid, so_path=so_path, model_fp=model_fp, enc_tag=enc_tag,
        )
        if need_inline_aux:
            tui.finish_stage("lm_head", done=len(aux_by_target))

        elapsed_tot = time.time() - t_start
        summaries: dict[str, dict[str, Any]] = {}
        if cfg.finalize:
            tui.start_stage("finalize")
        for idx_t, (rspec, odir) in enumerate(cfg.out_dirs.items(), 1):
            aux_res = aux_by_target.get(rspec)
            if not cfg.finalize:
                s_unfin: dict[str, Any] = {
                    "format": "utq.v1", "finalized": False, "out_dir": str(odir), "rate_spec": rspec,
                    "encoded_layers": len(layer_results[rspec]), "skipped_resumed_layers": skipped_map[rspec],
                    "reused_pool_layers": reused_map[rspec], "trust_remote_code": bool(cfg.trust_remote_code),
                    "total_elapsed_s": round(elapsed_tot, 2),
                }
                if aux_res:
                    s_unfin["embed_lm_head"] = aux_res
                summaries[rspec] = s_unfin
            else:
                extra_c: dict[str, Any] = {
                    "block_ldl": cfg.block_ldl, "damp": cfg.damp, "warm_steps": cfg.warm_steps,
                    "seed": format_seed_hex(cfg.seed), "rate_spec": rspec, "stream_from_disk": cfg.stream_from_disk,
                    "cal_docs": len(cal_docs), "cal_len": cfg.cal_len, "cal_file": cal_file_name,
                    "cal_file_sha256": cal_sha, "cal_shuffle_seed": cfg.cal_shuffle_seed,
                    "trust_remote_code": bool(cfg.trust_remote_code), "stream_layers": bool(cfg.stream_layers),
                    "skipped_resumed_layers": skipped_map[rspec], "reused_pool_layers": reused_map[rspec],
                    "encoded_layers": len(layer_results[rspec]), "copied_metadata": copied_meta_map[rspec],
                }
                if aux_res:
                    extra_c["embed_lm_head"] = aux_res
                summaries[rspec] = finalize_utq_dir(
                    odir, model_dir=cfg.model_dir, extra_config=extra_c, plan=plan_objs[rspec],
                    expected_layers=layer_ids, layer_results_override=layer_results[rspec],
                    expected_prefixes={i: list(target_shapes(ts)) for i, ts in targets.items()} if targets else None,
                    elapsed_s=elapsed_tot, require_license=cfg.require_license,
                )
                tui.update_stage("finalize", done=idx_t, detail=rspec)
        if cfg.finalize:
            tui.finish_stage("finalize")
        return summaries
