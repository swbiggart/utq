# SPDX-License-Identifier: Apache-2.0
"""Sequential QEP helpers and dual-stream inline calibration runner for `utq.pipeline`."""
from __future__ import annotations

import gc
import math
import time
from typing import Any, Callable, Mapping

from .._core.shard import (
    LayerShardAccumulator,
    ShardProvenance,
    _scan_checkpoint_shard_keys,
    format_seed_hex,
    layer_weight_content_fingerprint,
)
from ..encode.cuda import UtqCudaEncoder, ensure_libutq_enc, get_encoder_source_tag
from ..encode.math_ops import make_rademacher_su, pad_up, quantize_weight_utq
from ..encode.metal import UtqMetalEncoder, ensure_libutq_metal_enc, get_metal_encoder_source_tag
from ..pack import (
    UTQ_BIT_ORDER, UTQ_FORMAT_VERSION, UTQ_MUL_CONST, TensorWriteSpec, checkpoint_fingerprint,
    default_codebook_for_bpw_x2, detect_moe_activation, finalize_utq_dir, valid_bpw_codebook,
    verify_lut_hashes, verify_utq_safetensors, write_aligned_safetensors_streaming,
)
from ..sequential.accumulators import DenseDualGramAccumulator, MoeDualGramAccumulator, select_dual_moe_accum_device
from ..sequential.config import (
    LayerDiagnostics, QepHyperparams, SequentialConfig, TrajectoryManifest,
    assert_legacy_reuse_disabled, format_seq_hessian_fingerprint, resolve_layer_su_seed,
    sequential_engine_source_hash,
)
from ..sequential.dual_stream import get_peak_rss_gib, run_dual_stream_layers, run_ordered_layer_subblocks
from ..sequential.engine import encode_weight_qep
from ..sequential.hooks import discover_sequential_layer_targets
from ..sequential.progress import create_sequential_tui, deterministic_execution, format_scale_refit_summary
from ..sequential.qep_math import normalize_and_shrink_gram_and_cross


def build_layer_provenance_hfp(raw_hfp: str, cfg: Any, *, is_moe: bool) -> str:
    """Attach antithetic or sequential provenance suffixes so sequential shards never collide with standard pools."""
    hfp = f"{raw_hfp}+antithetic_b128" if (cfg.antithetic_mlp and not is_moe) else raw_hfp
    if getattr(cfg, "mode", "standard") == "sequential":
        hp = QepHyperparams(shrink_alpha=float(cfg.shrink_alpha), lambda_rel=float(cfg.damp))
        return format_seq_hessian_fingerprint(
            hfp,
            hyperparams=hp,
            mode="sequential",
            deterministic=bool(getattr(cfg, "deterministic", False)),
        )
    return hfp


def lookup_cross_gram(h_dict: Mapping[str, Any], hkey: str) -> Any | None:
    """Return optional pre-captured cross-Gram `C` tensor for `hkey` from a Hessian dictionary."""
    for cand in (f"{hkey}_cross", f"C_{hkey}", f"{hkey}.C"):
        if cand in h_dict:
            return h_dict[cand]
    return None


def encode_pipeline_target(
    *,
    enc: Any,
    tgt: Any,
    H: Any | None,
    h_dict: Mapping[str, Any],
    su_f32: Any,
    t_rx2: int,
    t_cid: int,
    shared_H: bool,
    cfg: Any,
    row_swt: Any | None = None,
    quantize_fn: Any | None = None,
) -> tuple[Any, dict[str, float] | None]:
    """Encode one pipeline target in `'standard'` or `'sequential'` mode."""
    q_extra: dict[str, Any] = {}
    if row_swt is not None:
        q_extra["row_swt"] = row_swt
    if getattr(cfg, "mode", "standard") == "sequential":
        if H is None:
            raise ValueError(f"Sequential mode requires Hessians for {tgt.prefix!r}; pass --hessian-dir or use --mode standard --allow-rtn-fallback.")
        c_mat = lookup_cross_gram(h_dict, tgt.hessian_key)
        if c_mat is None:
            raise ValueError(f"Sequential mode requires cross-Gram matrix for {tgt.prefix!r} ({tgt.hessian_key}_cross / C_{tgt.hessian_key} / {tgt.hessian_key}.C).")
        hp = QepHyperparams(shrink_alpha=float(cfg.shrink_alpha), lambda_rel=float(cfg.damp))
        return encode_weight_qep(
            enc=enc, W_ref=tgt.weight, H_tilde=H, C=c_mat, su_f32=su_f32, rate_x2=t_rx2, hyperparams=hp, cb_id=t_cid,
            damp=cfg.damp, block_ldl=cfg.block_ldl, shared_H=shared_H, chunk_experts=cfg.chunk_experts,
            warm_steps=cfg.warm_steps, return_wq=False, deterministic=bool(getattr(cfg, "deterministic", False)),
            seed=int(cfg.seed), **q_extra,
        )
    q_fn = quantize_weight_utq if quantize_fn is None else quantize_fn
    qres = q_fn(
        enc=enc, W=tgt.weight, H=H, su_f32=su_f32, rate_x2=t_rx2, cb_id=t_cid, damp=cfg.damp, block_ldl=cfg.block_ldl,
        shared_H=shared_H, chunk_experts=cfg.chunk_experts, warm_steps=cfg.warm_steps, return_wq=False, **q_extra,
    )
    return qres, None


def summarize_refit_metrics(metrics_list: list[dict[str, float]]) -> str:
    """Aggregate per-target scale-refit acceptance metrics into a compact TUI detail string."""
    if not metrics_list:
        return ""
    n = float(len(metrics_list))
    agg = {
        "scale_beta_clip_rate": sum(float(m.get("scale_beta_clip_rate", 0.0)) for m in metrics_list) / n,
        "scale_beta_reject_rate": sum(float(m.get("scale_beta_reject_rate", 0.0)) for m in metrics_list) / n,
        "scale_beta_min": min(float(m.get("scale_beta_min", 1.0)) for m in metrics_list),
        "scale_beta_max": max(float(m.get("scale_beta_max", 1.0)) for m in metrics_list),
    }
    return format_scale_refit_summary(agg)


def _open_seq_encoder(dev_kind: str, gpu_id: int) -> tuple[Any, str, str]:
    import torch

    if dev_kind == "mps":
        dylib, shader = ensure_libutq_metal_enc()
        return UtqMetalEncoder(device_id=0, n_slots=0, dylib_path=dylib, shader_path=shader), get_metal_encoder_source_tag(), "Metal"
    so_path = ensure_libutq_enc(device_id=gpu_id)
    torch.cuda.set_device(gpu_id)
    return UtqCudaEncoder(device_id=gpu_id, n_slots=0, so_path=so_path), get_encoder_source_tag(), f"GPU{gpu_id}"


def _encode_dense_group(
    *,
    enc: Any,
    enc_dev: Any,
    lid: int,
    linears: tuple[Any, ...],
    c_in: Mapping[str, list[Any]],
    q_in: Mapping[str, list[Any]],
    resolve_pair: Callable[[str], tuple[int, int]],
    hp: QepHyperparams,
    cfg: Any,
    deterministic: bool,
    seed: int,
    su_cache: dict[tuple[str, int], Any],
    acc: LayerShardAccumulator,
    refit_list: list[dict[str, float]],
    timings: dict[str, float],
) -> dict[str, Any]:
    staged: dict[str, Any] = {}
    h_by_key: dict[str, tuple[Any, Any]] = {}
    t_a0 = time.monotonic()
    for tgt in linears:
        if tgt.hessian_key in h_by_key:
            continue
        c_docs, q_docs = c_in.get(tgt.hessian_key, []), q_in.get(tgt.hessian_key, [])
        if not c_docs or not q_docs:
            continue
        d_acc = DenseDualGramAccumulator(int(tgt.module.weight.shape[1]), device=enc_dev, compute_device=enc_dev)
        for xc, xq in zip(c_docs, q_docs):
            d_acc.update(xc, xq)
        h_by_key[tgt.hessian_key] = normalize_and_shrink_gram_and_cross(
            d_acc.H_raw, d_acc.C_raw, d_acc.n_tokens, shrink_alpha=hp.shrink_alpha
        )
    timings["accum"] += max(0.0, time.monotonic() - t_a0)

    t_v0 = time.monotonic()
    for tgt in linears:
        if tgt.hessian_key not in h_by_key:
            continue
        h_t, c_t = h_by_key[tgt.hessian_key]
        w_ref = tgt.module.weight.detach()
        pad_k = pad_up(int(w_ref.shape[-1]), 128)
        sg = tgt.sign_group or tgt.full_prefix
        if (sg, pad_k) not in su_cache:
            su_seed = resolve_layer_su_seed(seed, lid, tgt.rel_name, mode=hp.sign_seed_mode)
            su_cache[(sg, pad_k)] = make_rademacher_su(pad_k, su_seed, device=enc_dev)
        p_rx2, p_cid = resolve_pair(tgt.full_prefix)
        qres, m_refit = encode_weight_qep(
            enc=enc, W_ref=w_ref, H_tilde=h_t, C=c_t, su_f32=su_cache[(sg, pad_k)],
            rate_x2=p_rx2, hyperparams=hp, cb_id=p_cid, damp=cfg.damp, block_ldl=cfg.block_ldl,
            shared_H=True, chunk_experts=cfg.chunk_experts, warm_steps=cfg.warm_steps,
            return_wq=True, deterministic=deterministic, seed=seed,
        )
        refit_list.append(m_refit)
        if qres.Wq_orig is not None:
            staged[tgt.rel_name] = qres.Wq_orig.detach().to(device="cpu")
            qres.Wq_orig = None
        acc.add_target(
            tgt.full_prefix, qres, rate_x2=p_rx2, cb_id=p_cid, su_group=sg,
            used_hessian=True, hessian_mode="sequential_qep", tensor_spec_cls=TensorWriteSpec,
        )
    timings["viterbi"] += max(0.0, time.monotonic() - t_v0)
    del h_by_key
    return staged


def run_sequential_calibration(
    cfg: Any,
    *,
    deterministic: bool = False,
    seed: int | None = None,
    json_mode: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run first-party dual-stream sequential QEP inline calibration for `utq calibrate --mode sequential`."""
    import torch

    from ..calibrate.data import (
        _load_hf_model,
        _validate_calibrate_config,
        build_calibration_provenance,
        load_mixed_calibration_tokens,
        resolve_calibration_paths,
    )
    from ..calibrate.discovery import _extract_moe_proj_weight_f32, _find_decoder_layers
    from ..calibrate.hybrid import (
        preload_target_plans,
        prepare_target_rate_maps,
        resolve_sequential_layer_proj_maps,
        validate_sequential_target_overrides,
    )
    from ..calibrate.quant import _resolve_proj_rate_cb

    eff_seed = int(cfg.seed if seed is None else seed)
    dev_kind, primary_gid = _validate_calibrate_config(cfg, allow_mps_inline=True)
    if cfg.hessians_only:
        raise ValueError("Sequential mode cannot be combined with hessians_only=True")
    verify_lut_hashes()
    t_start = time.time()

    with deterministic_execution(deterministic, seed=eff_seed):
        hp = QepHyperparams(lambda_rel=float(cfg.damp), shrink_alpha=float(cfg.shrink_alpha))
        seq_cfg = SequentialConfig(mode="sequential", hyperparams=hp, deterministic=deterministic, seed=eff_seed)
        assert_legacy_reuse_disabled(seq_cfg, legacy_pool_dir=cfg.shard_pool_dir, legacy_resume=False)
        cal_paths, mix_weights = resolve_calibration_paths(cfg)
        has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        use_cuda = dev_kind in ("cuda", "auto") and torch.cuda.is_available()
        use_mps = (dev_kind == "mps") or (dev_kind == "auto" and not use_cuda and has_mps)
        dev_str = f"cuda:{primary_gid}" if use_cuda else ("mps" if use_mps else "cpu")
        device = torch.device(dev_str)
        tokenizer, model = _load_hf_model(
            cfg.model_dir, primary_gid, device=torch.device("cpu"),
            trust_remote_code=cfg.trust_remote_code, gpus=cfg.gpus, stream_layers=cfg.stream_layers,
        )
        cal_docs = load_mixed_calibration_tokens(
            cal_paths, tokenizer, n_docs=cfg.cal_docs, seq_len=cfg.cal_len,
            shuffle_seed=cfg.cal_shuffle_seed, chat_template=cfg.chat_template or "off",
            weights=mix_weights,
        )
        cal_file_name, cal_sha, cal_hfp_base, _mix_cal_meta = build_calibration_provenance(
            cfg, len(cal_docs), cal_docs, resolved_paths=cal_paths
        )
        cal_prov = {
            "cal_file_name": cal_file_name,
            "cal_file_sha256": cal_sha,
            "cal_docs": len(cal_docs),
            "cal_len": cfg.cal_len,
            "cal_shuffle_seed": cfg.cal_shuffle_seed,
        }
        layer_pfx, layers_mod = _find_decoder_layers(model)
        n_total = len(layers_mod)
        layer_ids = list(range(n_total)) if cfg.layers is None else sorted(set(int(x) for x in cfg.layers))
        moe_lids = [i for i in layer_ids if discover_sequential_layer_targets(layers_mod[i], f"{layer_pfx}.{i}").moe_spec is not None]
        has_any_moe = bool(moe_lids)
        preloaded_plans, eff_scope, target_rate_specs = preload_target_plans(cfg, cfg.model_dir.name, has_any_moe)
        validate_sequential_target_overrides(
            cfg, eff_scope, target_rate_specs, has_any_moe, preloaded_plans=preloaded_plans
        )
        if eff_scope == "experts":
            if cfg.layers is None:
                layer_ids = moe_lids
            else:
                non_moe = [i for i in layer_ids if i not in set(moe_lids)]
                if non_moe:
                    raise ValueError(
                        f"Sequential scope='experts' cannot encode non-MoE layer(s) {non_moe}; "
                        "pass --scope all or --scope dense, or select only MoE layers."
                    )
        if not layer_ids:
            raise ValueError(f"No layers selected for sequential calibration (scope={eff_scope!r})")
        max_lid = max(layer_ids)
        moe_act_mode, moe_swiglu_limit, moe_linear_beta = detect_moe_activation(getattr(model, "config", None))
        rate_maps, plan_by_target, cb_maps, proj_ov_maps, copied_meta_map = prepare_target_rate_maps(
            cfg, preloaded_plans, target_rate_specs, layer_ids
        )
        model_fp = checkpoint_fingerprint(cfg.model_dir)
        shard_map_cache = _scan_checkpoint_shard_keys(cfg.model_dir)
        hash_cache: dict[tuple[str, int, int], str] = {}
        eng_hash = sequential_engine_source_hash()
        summaries: dict[str, Any] = {}

        enc_dev_kind = "mps" if use_mps else "cuda"
        with _open_seq_encoder(enc_dev_kind, primary_gid)[0] as enc:
            enc_tag = get_metal_encoder_source_tag() if enc_dev_kind == "mps" else get_encoder_source_tag()
            w_label = "Metal" if enc_dev_kind == "mps" else f"GPU{primary_gid}"
            enc_dev = getattr(enc, "torch_device", None) or device

            for rspec, out_dir in cfg.out_dirs.items():
                copied_meta = copied_meta_map[rspec]
                layer_results: dict[int, dict[str, Any]] = {}
                layer_diags: list[dict[str, Any]] = []
                l_rates, l_cbs = rate_maps[rspec], cb_maps[rspec]
                strict_p = plan_by_target.get(rspec) is not None and plan_by_target[rspec].get("granularity") == "projection"
                want_set = set(layer_ids)

                with create_sequential_tui(
                    title=cfg.model_dir.name,
                    subtitle=f"{rspec} · sequential",
                    backend=w_label,
                    layer_ids=layer_ids,
                    no_tui=cfg.no_tui,
                    json_mode=json_mode,
                    progress_jsonl=getattr(cfg, "progress_jsonl", None),
                ) as tui:
                    tui.start_stage("capture")
                    tui.start_stage("sequential")

                    def _on_layer(ctx: Any) -> dict[str, Any]:
                        lid = ctx.layer_idx
                        if lid not in want_set:
                            ctx.advance_streams_inplace()
                            return {"state": "resumed"}
                        t_l0 = time.monotonic()
                        rx2 = int(l_rates[lid])
                        cid = (
                            int(cfg.cb_id)
                            if cfg.cb_id is not None
                            else (int(l_cbs[lid]) if lid in l_cbs else default_codebook_for_bpw_x2(rx2))
                        )
                        if not valid_bpw_codebook(rx2, cid):
                            raise ValueError(f"L{lid}: invalid (bpw_x2={rx2}, codebook_id={cid})")
                        tgts = discover_sequential_layer_targets(
                            ctx.layer_mod, ctx.layer_pfx, sign_seed_mode=hp.sign_seed_mode, exclude_proj=cfg.exclude_proj
                        )
                        use_moe, use_dense, exp_pr, exp_pc = resolve_sequential_layer_proj_maps(
                            lid=lid, eff_scope=eff_scope, tgts=tgts, layer_rx2=rx2, layer_cid=cid,
                            target_rates=target_rate_specs[rspec], proj_overrides=proj_ov_maps[rspec], cb_id=cfg.cb_id,
                        )
                        def _pair(pfx: str) -> tuple[int, int]:
                            return _resolve_proj_rate_cb(
                                lid=lid, pfx=pfx, rspec=rspec, rx2=rx2, cid=cid, cb_id_override=cfg.cb_id,
                                proj_overrides=proj_ov_maps[rspec], strict_proj=strict_p, exp_pr=exp_pr, exp_pc=exp_pc,
                            )
                        acc = LayerShardAccumulator()
                        su_cache: dict[tuple[str, int], Any] = {}
                        refit_list: list[dict[str, float]] = []
                        timings = {"accum": 0.0, "viterbi": 0.0, "write": 0.0}
                        moe_state: dict[str, Any] = {}

                        def _on_mlp_in(c_mi: Any, q_mi: Any, c_moe: list[Any], q_moe: list[Any]) -> dict[str, Any]:
                            st = (
                                _encode_dense_group(
                                    enc=enc, enc_dev=enc_dev, lid=lid, linears=tgts.mlp_in_linears,
                                    c_in=c_mi, q_in=q_mi, resolve_pair=_pair, hp=hp, cfg=cfg,
                                    deterministic=deterministic, seed=eff_seed, su_cache=su_cache,
                                    acc=acc, refit_list=refit_list, timings=timings,
                                )
                                if use_dense
                                else {}
                            )
                            mspec = tgts.moe_spec
                            if use_moe and mspec is not None and c_moe and q_moe:
                                t_a = time.monotonic()
                                adev = select_dual_moe_accum_device(ctx.layer_mod, mspec, chunk_experts=cfg.chunk_experts, staged_phases=True)
                                m_acc = MoeDualGramAccumulator(
                                    mspec.num_experts, mspec.hidden_dim, mspec.intermediate_dim,
                                    accum_device=adev, compute_device=device, allocate_down=False,
                                )
                                paired6 = [
                                    (cd.hidden_2d, qd.hidden_2d, qd.top_k_idx, cd.top_k_idx, cd.top_k_weights, qd.top_k_weights)
                                    for cd, qd in zip(c_moe, q_moe)
                                ]
                                m_acc.accumulate_gate_up_docs(paired6, chunk_experts=cfg.chunk_experts)
                                h_gu, c_gu = normalize_and_shrink_gram_and_cross(
                                    m_acc.H_gu, m_acc.C_gu, m_acc.hits, shrink_alpha=hp.shrink_alpha,
                                    shrink_c_to_pool=True, chunk_experts=cfg.chunk_experts,
                                )
                                timings["accum"] += max(0.0, time.monotonic() - t_a)
                                moe_state["m_acc"] = m_acc
                                moe_state["mspec"] = mspec
                                t_v = time.monotonic()
                                g_role, u_role = mspec.proj_names[0], mspec.proj_names[1]
                                for p_idx, role, role_kind in ((0, g_role, "gate"), (1, u_role, "up")):
                                    w_e = _extract_moe_proj_weight_f32(mspec, p_idx)
                                    pad_k = pad_up(int(w_e.shape[-1]), 128)
                                    sg = "gu"
                                    if (sg, pad_k) not in su_cache:
                                        su_seed = resolve_layer_su_seed(eff_seed, lid, f"mlp.experts.{role}", mode=hp.sign_seed_mode)
                                        su_cache[(sg, pad_k)] = make_rademacher_su(pad_k, su_seed, device=enc_dev)
                                    p_rx2, p_cid = _pair(f"{mspec.experts_pfx}.{role}")
                                    qres, mr = encode_weight_qep(
                                        enc=enc, W_ref=w_e, H_tilde=h_gu, C=c_gu, su_f32=su_cache[(sg, pad_k)],
                                        rate_x2=p_rx2, hyperparams=hp, cb_id=p_cid, damp=cfg.damp, block_ldl=cfg.block_ldl,
                                        shared_H=False, chunk_experts=cfg.chunk_experts, warm_steps=cfg.warm_steps,
                                        hits=m_acc.hits, role=role_kind,
                                        return_wq=True, deterministic=deterministic, seed=eff_seed,
                                    )
                                    refit_list.append(mr)
                                    moe_state[f"w_{role_kind}_clean"] = w_e
                                    wq = qres.Wq_orig.detach().cpu() if qres.Wq_orig is not None else w_e
                                    moe_state[f"w_{role_kind}_quant"] = wq
                                    st[f"{mspec.experts_pfx}.{role}"] = moe_state[f"w_{role_kind}_quant"]
                                    qres.Wq_orig = None
                                    acc.add_target(
                                        f"{mspec.experts_pfx}.{role}", qres, rate_x2=p_rx2, cb_id=p_cid, su_group=sg,
                                        used_hessian=True, hessian_mode="sequential_qep", tensor_spec_cls=TensorWriteSpec,
                                    )
                                timings["viterbi"] += max(0.0, time.monotonic() - t_v)
                                m_acc.release_gate_up()
                                del h_gu, c_gu
                            return st

                        def _on_mlp_out(c_mo: Any, q_mo: Any, c_moe: list[Any], q_moe: list[Any]) -> dict[str, Any]:
                            st = (
                                _encode_dense_group(
                                    enc=enc, enc_dev=enc_dev, lid=lid, linears=tgts.mlp_out_linears,
                                    c_in=c_mo, q_in=q_mo, resolve_pair=_pair, hp=hp, cfg=cfg,
                                    deterministic=deterministic, seed=eff_seed, su_cache=su_cache,
                                    acc=acc, refit_list=refit_list, timings=timings,
                                )
                                if use_dense
                                else {}
                            )
                            m_acc = moe_state.get("m_acc")
                            mspec = moe_state.get("mspec")
                            if m_acc is not None and mspec is not None and len(mspec.proj_names) >= 3:
                                d_role = mspec.proj_names[2]
                                t_a = time.monotonic()
                                paired3 = [(cd.hidden_2d, qd.hidden_2d, qd.top_k_idx) for cd, qd in zip(c_moe, q_moe)]
                                m_acc.accumulate_down_docs(
                                    paired3, moe_state["w_gate_clean"], moe_state["w_up_clean"],
                                    moe_state["w_gate_quant"], moe_state["w_up_quant"],
                                    moe_act_mode=moe_act_mode, moe_swiglu_limit=moe_swiglu_limit,
                                    moe_linear_beta=moe_linear_beta, chunk_experts=cfg.chunk_experts,
                                )
                                h_dn, c_dn = normalize_and_shrink_gram_and_cross(
                                    m_acc.H_dn, m_acc.C_dn, m_acc.hits, shrink_alpha=hp.shrink_alpha,
                                    shrink_c_to_pool=False, chunk_experts=cfg.chunk_experts,
                                )
                                timings["accum"] += max(0.0, time.monotonic() - t_a)
                                t_v = time.monotonic()
                                w_dn = _extract_moe_proj_weight_f32(mspec, 2)
                                pad_k = pad_up(int(w_dn.shape[-1]), 128)
                                su_seed = resolve_layer_su_seed(
                                    eff_seed, lid, f"mlp.experts.{d_role}", mode=hp.sign_seed_mode
                                )
                                su_dn = make_rademacher_su(pad_k, su_seed, device=enc_dev)
                                d_rx2, d_cid = _pair(f"{mspec.experts_pfx}.{d_role}")
                                qres, mr = encode_weight_qep(
                                    enc=enc, W_ref=w_dn, H_tilde=h_dn, C=c_dn, su_f32=su_dn,
                                    rate_x2=d_rx2, hyperparams=hp, cb_id=d_cid, damp=cfg.damp, block_ldl=cfg.block_ldl,
                                    shared_H=False, chunk_experts=cfg.chunk_experts, warm_steps=cfg.warm_steps,
                                    hits=m_acc.hits, role="down", return_wq=True, deterministic=deterministic, seed=eff_seed,
                                )
                                refit_list.append(mr)
                                if qres.Wq_orig is not None:
                                    st[f"{mspec.experts_pfx}.{d_role}"] = qres.Wq_orig.detach().cpu()
                                    qres.Wq_orig = None
                                acc.add_target(
                                    f"{mspec.experts_pfx}.{d_role}", qres, rate_x2=d_rx2, cb_id=d_cid, su_group="dn",
                                    used_hessian=True, hessian_mode="sequential_qep", tensor_spec_cls=TensorWriteSpec,
                                )
                                timings["viterbi"] += max(0.0, time.monotonic() - t_v)
                                del h_dn, c_dn
                            return st

                        sub_res = run_ordered_layer_subblocks(
                            ctx, tgts,
                            on_attn_in=(
                                lambda c, q: _encode_dense_group(
                                    enc=enc, enc_dev=enc_dev, lid=lid, linears=tgts.attn_in_linears,
                                    c_in=c, q_in=q, resolve_pair=_pair, hp=hp, cfg=cfg,
                                    deterministic=deterministic, seed=eff_seed, su_cache=su_cache,
                                    acc=acc, refit_list=refit_list, timings=timings,
                                )
                                if use_dense
                                else {}
                            ),
                            on_attn_out=(
                                lambda c, q: _encode_dense_group(
                                    enc=enc, enc_dev=enc_dev, lid=lid, linears=tgts.attn_out_linears,
                                    c_in=c, q_in=q, resolve_pair=_pair, hp=hp, cfg=cfg,
                                    deterministic=deterministic, seed=eff_seed, su_cache=su_cache,
                                    acc=acc, refit_list=refit_list, timings=timings,
                                )
                                if use_dense
                                else {}
                            ),
                            on_mlp_in=_on_mlp_in,
                            on_mlp_out=_on_mlp_out,
                            config=seq_cfg,
                            advance_streams=True,
                        )
                        timings["capture"] = float((sub_res.get("timings") or {}).get("capture", 0.0))
                        if not acc.write_specs:
                            raise ValueError(
                                f"L{lid}: sequential calibration encoded zero projections (scope={eff_scope!r})"
                            )
                        if exp_pr:
                            missing_p = sorted(set(exp_pr.keys()) - set(acc.rate_map_proj.keys()))
                            if missing_p:
                                raise ValueError(f"L{lid}: missing expected sequential projection(s): {missing_p}")

                        t_w0 = time.monotonic()
                        wfp = layer_weight_content_fingerprint(
                            cfg.model_dir, lid, hash_cache=hash_cache, shard_map_cache=shard_map_cache
                        )
                        seq_hfp = format_seq_hessian_fingerprint(
                            cal_hfp_base, hyperparams=hp, mode="sequential",
                            deterministic=deterministic, engine_source_hash=eng_hash,
                        )
                        prov = ShardProvenance(
                            expected_rx2=rx2, expected_cid=cid, expected_proj_rates=exp_pr, expected_proj_cbs=exp_pc,
                            block_ldl=cfg.block_ldl, used_hessian=True, hessian_fingerprint=seq_hfp, seed=eff_seed,
                            damp=cfg.damp, warm_steps=cfg.warm_steps, model_dir_name=cfg.model_dir.name,
                            model_fingerprint=model_fp, scope=eff_scope, adapter="calibrate_sequential",
                            encoder_tag=enc_tag, shrink_alpha=cfg.shrink_alpha, hessian_mode="sequential_qep",
                            weight_content_fp=wfp, **cal_prov,
                        )
                        meta = prov.build_metadata(
                            layer_idx=lid, format_version=UTQ_FORMAT_VERSION, mul_const=UTQ_MUL_CONST,
                            bit_order=UTQ_BIT_ORDER, hessian_mode="sequential_qep", cb_map=acc.cb_map,
                            rate_map_proj=acc.rate_map_proj, target_stats=acc.target_stats,
                            orig_shapes=acc.orig_shapes, su_aliases=acc.su_aliases,
                        )
                        shard_path = out_dir / f"model-utq-L{lid:03d}.safetensors"
                        data_start = write_aligned_safetensors_streaming(shard_path, acc.write_specs, metadata=meta)
                        verify_utq_safetensors(shard_path, strict_utq=True)
                        timings["write"] = max(0.0, time.monotonic() - t_w0)

                        dt = max(0.0, time.monotonic() - t_l0)
                        fb_pct, mean_snr, mean_herr = acc.summary_metrics()
                        detail = summarize_refit_metrics(refit_list)
                        layer_results[lid] = {
                            "shard": shard_path.name, "data_start": data_start, "bpw_x2": rx2, "codebook_id": cid,
                            "hessian_mode": "sequential_qep", "hessian_fingerprint": seq_hfp,
                            "tb_fallback_pct": round(fb_pct, 4), "elapsed_s": round(dt, 2),
                            "targets": acc.target_stats, "timings": timings,
                        }
                        layer_diags.append(
                            LayerDiagnostics(
                                layer_idx=lid, layer_type="moe" if tgts.moe_spec is not None else "dense",
                                elapsed_s=dt, stream_bytes_cpu=ctx.stream_bytes_cpu(),
                                peak_rss_gib=get_peak_rss_gib(),
                            ).to_dict()
                        )
                        return {
                            "layer_idx": lid, "timings": timings, "detail": detail,
                            "snr_db": None if math.isnan(mean_snr) else mean_snr,
                            "h_err_pct": None if math.isnan(mean_herr) else mean_herr,
                            "fb_pct": fb_pct,
                        }

                    run_dual_stream_layers(
                        model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, cal_docs=cal_docs,
                        device=device, on_layer=_on_layer, max_stream_lid=max_lid, config=seq_cfg,
                        tui=tui, progress_cb=progress_cb, stage_key="sequential", worker_label=w_label,
                    )
                    tui.finish_stage("sequential", detail=f"{len(layer_results)} layers")

                TrajectoryManifest(
                    mode="sequential", engine_source_hash=eng_hash, base_cal_hfp=cal_hfp_base,
                    hyperparams=hp.to_dict(), layer_diagnostics=layer_diags, deterministic=deterministic,
                ).write_atomic(out_dir / "trajectory_manifest.json")

                elapsed_tot = time.time() - t_start
                if cfg.finalize:
                    extra = {
                        "mode": "sequential", "deterministic": deterministic, "block_ldl": cfg.block_ldl,
                        "damp": cfg.damp, "shrink_alpha": cfg.shrink_alpha, "warm_steps": cfg.warm_steps,
                        "seed": format_seed_hex(eff_seed), "rate_spec": rspec, "encoded_layers": len(layer_results),
                        "copied_metadata": copied_meta,
                    }
                    summaries[rspec] = finalize_utq_dir(
                        out_dir, model_dir=cfg.model_dir, extra_config=extra,
                        plan=plan_by_target.get(rspec), expected_layers=layer_ids,
                        layer_results_override=layer_results, elapsed_s=elapsed_tot,
                        require_license=cfg.require_license,
                    )
                else:
                    summaries[rspec] = {
                        "format": "utq.v1", "finalized": False, "mode": "sequential",
                        "deterministic": deterministic, "out_dir": str(out_dir),
                        "encoded_layers": len(layer_results), "total_elapsed_s": round(elapsed_tot, 2),
                    }
        del model
        gc.collect()
    return summaries


__all__ = [
    "build_layer_provenance_hfp",
    "encode_pipeline_target",
    "lookup_cross_gram",
    "run_sequential_calibration",
    "summarize_refit_metrics",
]
