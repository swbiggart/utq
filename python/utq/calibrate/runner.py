# SPDX-License-Identifier: Apache-2.0
"""Chunked-wave calibration, `--hessians-only` Hessian pack builder, and inline multi-bpw runner."""
from __future__ import annotations

import gc
import sys
import time
from typing import Any, Callable

from .._core.shard import (
    ShardProvenance,
    _scan_checkpoint_shard_keys,
    format_seed_hex,
    hessian_source_fingerprint,
    layer_weight_content_fingerprint,
    try_resume_or_pool_shard,
)
from ..allocate import shard_pool_key
from ..encode.cuda import UtqCudaEncoder, ensure_libutq_enc, get_encoder_source_tag
from ..encode.math_ops import make_hadamard_128
from ..pack import (
    checkpoint_fingerprint,
    default_codebook_for_bpw_x2,
    detect_moe_activation,
    finalize_utq_dir,
    inspect_utq_safetensors,
    valid_bpw_codebook,
    verify_lut_hashes,
    verify_utq_safetensors,
)
from .data import (
    CalibrationConfig,
    _load_hf_model,
    build_calibration_provenance,
    load_mixed_calibration_tokens,
    resolve_calibration_paths,
)
from .discovery import (
    _MoeLayerSpec,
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


def _validate_calibrate_config(cfg: CalibrationConfig) -> tuple[str, int]:
    if cfg.chat_template not in ("off", "auto"):
        raise ValueError(f"Unsupported chat_template={cfg.chat_template!r} (expected 'off' or 'auto')")
    if cfg.dataset == "mix" and cfg.chat_template == "off":
        raise ValueError(
            "dataset='mix' includes chat 'messages' rows (OASST1) and cannot be combined with chat_template='off'"
        )
    has_lm_target = (cfg.lm_head_rate is not None) or any(":lm_head=" in r for r in cfg.out_dirs)
    if cfg.capture_lm_head_fisher and cfg.save_hessians_dir is None and not has_lm_target:
        raise ValueError("capture_lm_head_fisher=True requires save_hessians_dir (or --lm-head-bpw) to be specified")
    if cfg.lm_head_fisher is not None and cfg.no_lm_head_fisher:
        raise ValueError("Cannot combine lm_head_fisher and no_lm_head_fisher")
    if cfg.hessians_only:
        if cfg.save_hessians_dir is None:
            raise ValueError("hessians_only=True requires save_hessians_dir to be specified")
        if cfg.out_dirs:
            raise ValueError("hessians_only=True cannot be combined with out_dirs quantization targets")
    elif not cfg.out_dirs:
        raise ValueError("At least one out_dirs target is required when hessians_only=False")
    if cfg.gpus is not None:
        if not cfg.gpus:
            raise ValueError("gpus must not be empty when specified")
        if len(set(cfg.gpus)) != len(cfg.gpus):
            raise ValueError(f"Duplicate GPU indices in gpus={cfg.gpus!r}")
        if any(int(g) < 0 for g in cfg.gpus):
            raise ValueError(f"GPU indices must be non-negative, got gpus={cfg.gpus!r}")
        if cfg.stream_layers and len(cfg.gpus) > 1:
            raise ValueError("stream_layers=True streams onto a single GPU and cannot be combined with multi-GPU gpus")
        if cfg.device is not None and str(cfg.device).strip().lower() not in ("", "auto"):
            raise ValueError("Cannot combine device and gpus; specify either device or gpus")
        return "cuda", int(cfg.gpus[0])
    raw_dev = None if cfg.device is None else str(cfg.device).strip().lower()
    if not raw_dev or raw_dev == "auto":
        return "auto", int(cfg.device_id)
    if raw_dev in ("mps", "mps:0", "metal"):
        if not cfg.hessians_only:
            raise ValueError("device='mps'/'metal' requires hessians_only=True (use utq quantize --device metal next)")
        return "mps", 0
    if raw_dev == "cpu":
        if not cfg.hessians_only:
            raise ValueError("device='cpu' requires hessians_only=True")
        return "cpu", 0
    if raw_dev == "cuda":
        return "cuda", int(cfg.device_id)
    if raw_dev.startswith("cuda:") or raw_dev.isdigit():
        idx_s = raw_dev[5:].strip() if raw_dev.startswith("cuda:") else raw_dev
        if not idx_s or not idx_s.isdigit():
            raise ValueError(
                f"Invalid device={cfg.device!r}: expected 'auto', 'cuda[:N]', 'N', 'mps', 'metal', or 'cpu'"
            )
        return "cuda", int(idx_s)
    raise ValueError(f"Invalid device={cfg.device!r}: expected 'auto', 'cuda[:N]', 'N', 'mps', 'metal', or 'cpu'")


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
) -> None:
    import torch

    if not target_layers:
        return
    if cfg.stream_layers:
        stream_calibrate_layers(
            model=model, layers_mod=layers_mod, layer_pfx=layer_pfx,
            capture_layer_ids=target_layers, layers_per_wave=cfg.layers_per_wave,
            use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs,
            moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
            cal_docs=cal_docs, device=device, lm_head_acc=lm_head_acc, lm_head_mod=lm_mod,
            use_dense_on_layer=use_dense_on_layer, exclude_proj=cfg.exclude_proj, on_wave_captured=on_wave,
        )
        return

    for w0 in range(0, len(target_layers), cfg.layers_per_wave):
        wave = target_layers[w0 : w0 + cfg.layers_per_wave]
        H_cpu, moe_H_gu, moe_H_dn, moe_hits, wave_linears = capture_wave_hessians(
            model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, wave=wave,
            use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs,
            moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
            cal_docs=cal_docs, device=device, use_dense_on_layer=use_dense_on_layer,
            exclude_proj=cfg.exclude_proj,
            lm_head_mod=lm_mod if w0 == 0 else None, lm_head_acc=lm_head_acc if w0 == 0 else None,
        )
        on_wave(wave, H_cpu, moe_H_gu, moe_H_dn, moe_hits, wave_linears)
        H_cpu.clear()
        moe_H_gu.clear()
        moe_H_dn.clear()
        moe_hits.clear()
        gc.collect()
        _empty_device_cache(torch, device)


def run_calibration(cfg: CalibrationConfig) -> dict[str, Any]:
    """Run wave-chunked FP32->FP64 calibration (`--hessians-only` or inline multi-bpw `utq.v1`).

    Supports dense, hybrid linear-attention, and routed MoE (`stacked` and per-expert `ModuleList`)
    Hugging Face models across CUDA, Apple Silicon MPS (`--hessians-only`), multi-GPU (`--gpus`),
    and CPU-offloaded layer streaming (`--stream-layers`).
    """
    import torch

    dev_kind, primary_gid = _validate_calibrate_config(cfg)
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
    tokenizer, model = _load_hf_model(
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
        layer_ids=layer_ids, hf_cfg=getattr(model, "config", None), model_name=model_name,
    )

    use_moe_on_layer = {lid: (lid in moe_specs and effective_scope != "dense") for lid in layer_ids}
    need_dense_specs = (
        effective_scope == "all"
        or cfg.dense_hessian_dir is not None
        or any(tr.dense_rx2 is not None for tr in target_rate_specs.values())
    )
    dense_specs_by_layer: dict[int, list[tuple[str, str, str, Any]]] = {}
    if need_dense_specs:
        for lid in layer_ids:
            if effective_scope == "all" or not use_moe_on_layer[lid]:
                dense_specs_by_layer[lid] = _iter_layer_linear_groups(
                    layers_mod[lid], f"{layer_pfx}.{lid}",
                    allow_moe=use_moe_on_layer[lid], allow_empty=use_moe_on_layer[lid],
                    exclude_proj=cfg.exclude_proj,
                )
        use_dense_on_layer = {lid: bool(dense_specs_by_layer.get(lid)) for lid in layer_ids}
    else:
        use_dense_on_layer = {lid: (not use_moe_on_layer[lid]) for lid in layer_ids}
    hook_dense_on_layer = {lid: (use_dense_on_layer[lid] and cfg.dense_hessian_dir is None) for lid in layer_ids}
    shrink_alpha_meta: float | None = cfg.shrink_alpha if any(use_moe_on_layer.values()) else None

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
    stream_tag = " stream=on" if cfg.stream_layers else ""
    gpus_tag = f" gpus={cfg.gpus}" if cfg.gpus is not None else ""
    dev_tag = f" dev={device}" if getattr(device, "type", "") != "cuda" else ""
    print(
        f"utq: loaded {model_name} ({n_total}L, prefix={layer_pfx!r}, scope={effective_scope}, "
        f"moe_layers={sum(use_moe_on_layer.values())}) | "
        f"calib={len(cal_docs)} docs ({tot_cal_toks} tok, sha={cal_sha}, shuf={cfg.cal_shuffle_seed}) | "
        f"{mode_tag} | wave={cfg.layers_per_wave}L{stream_tag}{gpus_tag}{dev_tag}",
        file=sys.stderr,
        flush=True,
    )

    if cfg.save_hessians_dir is not None:
        cfg.save_hessians_dir.mkdir(parents=True, exist_ok=True)

    if cfg.hessians_only:
        assert cfg.save_hessians_dir is not None
        save_dir = cfg.save_hessians_dir
        lm_pfx, lm_mod, lm_head_acc, lm_reason = setup_lm_head_capture(
            model, model_dir=cfg.model_dir, save_hessians_dir=save_dir, stream_layers=cfg.stream_layers,
            layer_ids=layer_ids, n_total=n_total, will_run_forward=bool(layer_ids),
            capture_fisher=cfg.capture_lm_head_fisher,
        )
        captured_only_layers: list[int] = []

        def _persist_wave(
            wave: list[int],
            H_cpu: dict[tuple[int, str], Any],
            moe_H_gu: dict[int, Any],
            moe_H_dn: dict[int, Any],
            moe_hits: dict[int, Any],
            wave_linears: dict[int, list[tuple[str, str, str, Any]]],
        ) -> None:
            persist_wave_hessians_only(
                save_dir,
                wave,
                use_moe_on_layer=use_moe_on_layer,
                moe_specs=moe_specs,
                H_cpu=H_cpu,
                moe_H_gu=moe_H_gu,
                moe_H_dn=moe_H_dn,
                moe_hits=moe_hits,
                wave_linears=wave_linears,
            )
            captured_only_layers.extend(wave)

        _run_calibration_waves(
            cfg=cfg, model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, target_layers=layer_ids,
            use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs, moe_act_mode=moe_act_mode,
            moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta, cal_docs=cal_docs,
            device=device, lm_mod=lm_mod, lm_head_acc=lm_head_acc, on_wave=_persist_wave,
            use_dense_on_layer=use_dense_on_layer,
        )
        lm_status, pack_info = finalize_saved_hessian_pack(
            save_dir, lm_head_acc=lm_head_acc, lm_pfx=lm_pfx, lm_reason=lm_reason,
            model_dir_name=model_name, model_fingerprint=model_fp, scope=effective_scope,
            layer_ids=captured_only_layers, n_total=n_total, cal_docs_n=len(cal_docs), cal_len=cfg.cal_len,
            cal_file_name=cal_file_name, cal_file_sha256=cal_sha, cal_shuffle_seed=cfg.cal_shuffle_seed,
            trust_remote_code=cfg.trust_remote_code, stream_layers=cfg.stream_layers, gpus=cfg.gpus,
            mix_cal_files=mix_cal_meta, chat_template=cfg.chat_template,
        )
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
            "stream_layers": bool(cfg.stream_layers),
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
            lid,
            layer_weight_content_fingerprint(
                cfg.model_dir, lid, hash_cache=hash_cache, shard_map_cache=shard_map_cache
            ),
        )
        return ShardProvenance(
            expected_rx2=rx2, expected_cid=cid, expected_proj_rates=pr, expected_proj_cbs=pc,
            block_ldl=cfg.block_ldl, used_hessian=True, hessian_fingerprint=layer_hfp, seed=cfg.seed,
            damp=cfg.damp, warm_steps=cfg.warm_steps, model_dir_name=model_name, model_fingerprint=model_fp,
            scope=effective_scope, adapter="hf_calibrate", encoder_tag=enc_tag, shrink_alpha=shrink_alpha_meta,
            cal_docs=len(cal_docs), cal_len=cfg.cal_len, cal_file_name=cal_file_name, cal_file_sha256=cal_sha,
            cal_shuffle_seed=cfg.cal_shuffle_seed, hessian_mode=hmode, cal_sig=layer_hfp, weight_content_fp=wfp,
        )

    pending_layers: list[int] = []
    for lid in layer_ids:
        all_done = True
        dense_mode = "dense_wave+antithetic_b128" if cfg.antithetic_mlp else "dense_wave"
        layer_hmode = (
            "hybrid_wave"
            if (use_moe_on_layer[lid] and use_dense_on_layer[lid])
            else ("moe_wave" if use_moe_on_layer[lid] else dense_mode)
        )
        for rspec, odir in cfg.out_dirs.items():
            sp = odir / f"model-utq-L{lid:03d}.safetensors"
            reused = try_resume_or_pool_shard(
                sp, prov=_make_prov(rspec, lid, layer_hmode), layer_idx=lid,
                resume=cfg.resume, pool_dir=cfg.shard_pool_dir,
                verify_fn=verify_utq_safetensors, inspect_fn=inspect_utq_safetensors, pool_key_fn=shard_pool_key,
            )
            if reused == "resume":
                skipped_map[rspec].append(lid)
            elif reused == "pool":
                reused_map[rspec].append(lid)
            else:
                all_done = False
        if not all_done:
            pending_layers.append(lid)

    print(
        f"utq: {len(layer_ids) - len(pending_layers)}/{len(layer_ids)} layers already verified; "
        f"running {len(pending_layers)} layers in waves of {cfg.layers_per_wave}",
        file=sys.stderr, flush=True,
    )

    need_inline_lm = any(tr.lm_head_rx2 is not None for tr in target_rate_specs.values())
    force_lm_cap = need_inline_lm and cfg.lm_head_hessian is None
    cap_fisher = bool(
        cfg.capture_lm_head_fisher or (force_lm_cap and not cfg.no_lm_head_fisher and cfg.lm_head_fisher is None)
    )
    lm_pfx, lm_mod, lm_head_acc, lm_reason = setup_lm_head_capture(
        model, model_dir=cfg.model_dir, save_hessians_dir=cfg.save_hessians_dir,
        stream_layers=cfg.stream_layers, layer_ids=layer_ids, n_total=n_total,
        will_run_forward=bool(pending_layers or force_lm_cap),
        capture_fisher=cap_fisher, force_capture=force_lm_cap,
    )
    H128 = make_hadamard_128(device, dtype=torch.float32)

    written_hessian_layers: list[int] = []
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
                    l_specs = wave_linears.get(lid) or dense_specs_by_layer.get(lid, [])
                    if cfg.dense_hessian_dir is not None and l_specs:
                        H_cpu.update(load_dense_hessians_for_layer(cfg.dense_hessian_dir, lid, l_specs))
                    if use_moe_on_layer[lid] and l_specs:
                        quantize_hybrid_wave_layer(
                            cfg=cfg, enc=enc, lid=lid, mspec=moe_specs[lid], l_specs=l_specs,
                            h_gu_raw=moe_H_gu.pop(lid), h_dn_raw=moe_H_dn.pop(lid), hits_l=moe_hits.pop(lid),
                            H_cpu=H_cpu, H128=H128, device=device, plan_objs=plan_objs,
                            proj_ov_maps=proj_ov_maps, make_prov=_make_prov, layer_results=layer_results,
                        )
                    elif use_moe_on_layer[lid]:
                        quantize_moe_wave_layer(
                            cfg=cfg, enc=enc, lid=lid, mspec=moe_specs[lid],
                            h_gu_raw=moe_H_gu.pop(lid), h_dn_raw=moe_H_dn.pop(lid), hits_l=moe_hits.pop(lid),
                            device=device, plan_objs=plan_objs, proj_ov_maps=proj_ov_maps,
                            make_prov=_make_prov, layer_results=layer_results,
                        )
                    else:
                        quantize_dense_wave_layer(
                            cfg=cfg, enc=enc, lid=lid, l_specs=l_specs,
                            H_cpu=H_cpu, H128=H128, device=device, plan_objs=plan_objs,
                            proj_ov_maps=proj_ov_maps, make_prov=_make_prov, layer_results=layer_results,
                            layer_mod=layers_mod[lid],
                        )
                    if cfg.save_hessians_dir is not None and (cfg.save_hessians_dir / f"layer_{lid:03d}.pt").is_file():
                        written_hessian_layers.append(lid)

            _run_calibration_waves(
                cfg=cfg, model=model, layers_mod=layers_mod, layer_pfx=layer_pfx,
                target_layers=pending_layers, use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs,
                moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
                cal_docs=cal_docs, device=device, lm_mod=lm_mod, lm_head_acc=lm_head_acc, on_wave=_quantize_wave,
                use_dense_on_layer=hook_dense_on_layer,
            )
    elif force_lm_cap and lm_head_acc is not None and lm_mod is not None:
        if cfg.stream_layers:
            stream_calibrate_layers(
                model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, capture_layer_ids=[],
                layers_per_wave=cfg.layers_per_wave, use_moe_on_layer=use_moe_on_layer, moe_specs=moe_specs,
                moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit, moe_linear_beta=moe_linear_beta,
                cal_docs=cal_docs, device=device, lm_head_acc=lm_head_acc, lm_head_mod=lm_mod,
                on_wave_captured=lambda *_a: None,
            )
        else:
            capture_lm_head_only(
                model=model, cal_docs=cal_docs, device=device, lm_head_mod=lm_mod, lm_head_acc=lm_head_acc
            )

    if cfg.save_hessians_dir is not None and (written_hessian_layers or lm_head_acc is not None):
        finalize_saved_hessian_pack(
            cfg.save_hessians_dir,
            lm_head_acc=lm_head_acc, lm_pfx=lm_pfx, lm_reason=lm_reason,
            model_dir_name=model_name, model_fingerprint=model_fp, scope=effective_scope,
            layer_ids=written_hessian_layers, n_total=n_total, cal_docs_n=len(cal_docs), cal_len=cfg.cal_len,
            cal_file_name=cal_file_name, cal_file_sha256=cal_sha, cal_shuffle_seed=cfg.cal_shuffle_seed,
            trust_remote_code=cfg.trust_remote_code, stream_layers=cfg.stream_layers, gpus=cfg.gpus,
            mix_cal_files=mix_cal_meta, chat_template=cfg.chat_template,
        )

    aux_by_target = quantize_calibrated_lm_heads(
        cfg=cfg, target_rate_specs=target_rate_specs, lm_head_acc=lm_head_acc,
        primary_gid=primary_gid, so_path=so_path, model_fp=model_fp, enc_tag=enc_tag,
    )

    elapsed_tot = time.time() - t_start
    summaries: dict[str, dict[str, Any]] = {}
    for rspec, odir in cfg.out_dirs.items():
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
                "seed": format_seed_hex(cfg.seed), "rate_spec": rspec,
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
                elapsed_s=elapsed_tot, require_license=cfg.require_license,
            )
    return summaries
