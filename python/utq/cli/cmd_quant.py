# SPDX-License-Identifier: Apache-2.0
"""Command handlers for `utq quantize` and `utq calibrate` (stdlib-only; lazy ML imports)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
from typing import Any

from .._cli_util import (
    CliUsageError,
    fmt_size,
    parse_calibrate_device,
    parse_layer_spec,
    parse_quantize_device,
    resolve_progress_jsonl,
    resolve_single_value,
)
from .common import (
    _parse_calibrate_targets,
    _parse_gpus_arg,
    _resolve_preset,
    _strip_target_rate_modifiers,
    _validate_rate_spec_syntax,
)


_PLAIN_JSONL_KEYS = ("text", "prompt", "content")


def _resolve_cli_mode(raw_mode: str | None, preset: str | None) -> str:
    if raw_mode is not None:
        cleaned = str(raw_mode).strip().lower()
        if cleaned not in ("standard", "sequential"):
            raise CliUsageError(f"invalid --mode {raw_mode!r}: expected 'standard' or 'sequential'")
        return cleaned
    return "sequential" if str(preset or "balanced").strip().lower() == "quality" else "standard"


def _validate_opt_rate(raw: str | None, flag: str, cb_id: int | None) -> None:
    if raw is None:
        return
    from ..embed_head import parse_embed_head_bpw, resolve_embed_head_codebook

    try:
        resolve_embed_head_codebook(parse_embed_head_bpw(raw, flag), cb_id)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc


def _check_messages_only_jsonl(cal_path: pathlib.Path) -> None:
    """Reject messages-only calibration JSONL early when `--chat-template off`."""
    if cal_path.suffix.lower() != ".jsonl" or not cal_path.is_file():
        return
    has_messages = False
    has_plain = False
    peeked = 0
    try:
        with open(cal_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                peeked += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    obj = None
                if isinstance(obj, dict):
                    if obj.get("messages"):
                        has_messages = True
                    if any(obj.get(k) for k in _PLAIN_JSONL_KEYS):
                        has_plain = True
                if peeked >= 32:
                    break
    except (OSError, UnicodeDecodeError):
        return
    if has_messages and not has_plain:
        raise CliUsageError(
            "calibration JSONL appears to contain chat 'messages' rows without 'text'; "
            "pass --chat-template auto"
        )


def _validate_post_quant_pv_tune_args(args: argparse.Namespace) -> str | None:
    if not bool(getattr(args, "pv_tune", False)):
        return None
    pv_corpus = getattr(args, "pv_corpus", None)
    if not pv_corpus or not str(pv_corpus).strip():
        raise CliUsageError("--pv-tune requires explicit --pv-corpus FILE (built with `utq tune build-corpus`)")
    corp_p = pathlib.Path(str(pv_corpus).strip()).expanduser()
    if not corp_p.is_file():
        raise CliUsageError(f"--pv-corpus file not found: {corp_p}")
    return str(corp_p)


def _resolve_pv_device(raw_device: str | None, gpus: list[int] | None) -> str:
    s = str(raw_device or "auto").strip()
    s_low = s.lower()
    if s_low != "auto":
        if s_low in ("metal", "mps", "mps:0"):
            return "mps"
        if s_low == "cpu":
            return "cpu"
        if s_low == "cuda":
            return f"cuda:{gpus[0]}" if gpus else "cuda:0"
        if s.isdigit():
            return f"cuda:{int(s)}"
        if s_low.startswith("cuda:") and s_low[5:].strip().isdigit():
            return f"cuda:{int(s_low[5:].strip())}"
        return s_low
    if gpus:
        return f"cuda:{gpus[0]}"
    from .cmd_tune import _resolve_device

    return _resolve_device("auto")


def _maybe_run_post_quant_pv_tune(
    args: argparse.Namespace,
    *,
    model_dir: str,
    ckpt_dir: pathlib.Path,
    device: str | None,
    gpus: list[int] | None,
    deterministic: bool,
    progress_jsonl: pathlib.Path | None = None,
) -> dict[str, Any] | None:
    pv_corpus = _validate_post_quant_pv_tune_args(args)
    if pv_corpus is None:
        return None
    from ..pv_tuning.config import PVTuningConfig, Stage1Config, Stage2Config, resolve_pv_preset
    from ..pv_tuning.runner import run_pv_pipeline

    eff_dev = _resolve_pv_device(device, gpus)
    pv_cycles, s2_steps = resolve_pv_preset(str(getattr(args, "pv_preset", "balanced")))
    pv_cfg = PVTuningConfig(
        stage1=Stage1Config(pv_cycles=pv_cycles, deterministic=deterministic, seed=int(args.seed)),
        stage2=Stage2Config(steps=s2_steps, deterministic=deterministic, seed=int(args.seed)),
        device=eff_dev,
        deterministic=deterministic,
        seed=int(args.seed),
    )
    return run_pv_pipeline(
        mode="run",
        checkpoint=ckpt_dir,
        base_model=model_dir,
        corpus=pv_corpus,
        out_dir=ckpt_dir.with_name(f"{ckpt_dir.name}-pv"),
        config=pv_cfg,
        cal_docs=int(getattr(args, "max_docs", 256)),
        cal_len=int(getattr(args, "tokens_per_doc", 1024)),
        overwrite=False,
        no_tui=bool(getattr(args, "no_tui", False)) or bool(getattr(args, "json", False)),
        quiet=bool(getattr(args, "json", False)),
        progress_jsonl=progress_jsonl,
    )


def _cmd_quantize(args: argparse.Namespace) -> int:
    model_dir = resolve_single_value(
        ("MODEL", getattr(args, "model_pos", None)),
        ("--model-dir", getattr(args, "model_dir", None)),
        required=True,
        missing_message="specify a source checkpoint via MODEL or -m/--model-dir",
    )
    out_dir = resolve_single_value(
        ("--output", getattr(args, "output", None)),
        required=True,
        missing_message="-o/--output is required",
    )
    cb_id = getattr(args, "codebook_id", None)
    gpus = _parse_gpus_arg(args.gpus)
    device_raw = getattr(args, "device", None)
    parse_quantize_device(device_raw, gpus, flag="--device")
    layers = parse_layer_spec(args.layers, "--layers")
    bpw_spec = getattr(args, "bpw", None)
    if bpw_spec is not None:
        _validate_rate_spec_syntax(bpw_spec, "--bpw")
    dense_bpw_raw = getattr(args, "dense_bpw", None)
    if dense_bpw_raw is not None:
        if args.plan is not None:
            raise CliUsageError("--dense-bpw cannot be combined with --plan")
        _validate_opt_rate(dense_bpw_raw, "--dense-bpw", cb_id)
    dense_h_raw = getattr(args, "dense_hessian_dir", None)
    if dense_h_raw is not None and not str(dense_h_raw).strip():
        raise CliUsageError("--dense-hessian-dir must not be empty")
    from .._core.discovery import normalize_exclude_proj

    try:
        exclude_proj = normalize_exclude_proj(getattr(args, "exclude_proj", None))
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    embed_bpw_raw = getattr(args, "embed_bpw", None)
    lm_head_bpw_raw = getattr(args, "lm_head_bpw", None)
    _validate_opt_rate(embed_bpw_raw, "--embed-bpw", cb_id)
    _validate_opt_rate(lm_head_bpw_raw, "--lm-head-bpw", cb_id)
    if args.lm_head_hessian is not None:
        if not str(args.lm_head_hessian).strip():
            raise CliUsageError("--lm-head-hessian must not be empty")
        if lm_head_bpw_raw is None and args.plan is None:
            raise CliUsageError("--lm-head-hessian requires --lm-head-bpw (or --plan with planned lm_head bpw)")
    lm_head_fisher_raw = getattr(args, "lm_head_fisher", None)
    no_lm_head_fisher = bool(getattr(args, "no_lm_head_fisher", False))
    if lm_head_fisher_raw is not None:
        if not str(lm_head_fisher_raw).strip():
            raise CliUsageError("--lm-head-fisher must not be empty")
        if lm_head_bpw_raw is None and args.plan is None:
            raise CliUsageError("--lm-head-fisher requires --lm-head-bpw (or --plan with planned lm_head bpw)")
        if no_lm_head_fisher:
            raise CliUsageError("cannot combine --lm-head-fisher and --no-lm-head-fisher")
    if args.hessian_damping <= 0.0 or not math.isfinite(args.hessian_damping):
        raise CliUsageError(f"--hessian-damping must be a positive finite number, got {args.hessian_damping}")
    if args.expert_shrinkage < 0.0 or not math.isfinite(args.expert_shrinkage):
        raise CliUsageError(f"--expert-shrinkage must be a finite number >= 0, got {args.expert_shrinkage}")
    if args.chunk_experts <= 0:
        raise CliUsageError(f"--chunk-experts must be > 0, got {args.chunk_experts}")
    if args.viterbi_warmup_steps is not None and args.viterbi_warmup_steps <= 0:
        raise CliUsageError(f"--viterbi-warmup-steps must be > 0, got {args.viterbi_warmup_steps}")

    from ..plugins import (
        BUILTIN_ENCODER_NAME,
        PluginConfigError,
        PluginNotFoundError,
        parse_encoder_opts,
        resolve_encoder_plugin,
        validate_plugin_name,
    )

    resolved_plugin = None
    try:
        encoder_name = validate_plugin_name(getattr(args, "encoder", BUILTIN_ENCODER_NAME))
        encoder_opts_dict = parse_encoder_opts(getattr(args, "encoder_opt", None))
        if encoder_name == BUILTIN_ENCODER_NAME and encoder_opts_dict:
            raise PluginConfigError(
                f"Built-in encoder does not accept --encoder-opt values: {sorted(encoder_opts_dict.keys())}"
            )
        if encoder_name != BUILTIN_ENCODER_NAME:
            resolved_plugin = resolve_encoder_plugin(encoder_name)
    except (PluginConfigError, PluginNotFoundError) as exc:
        raise CliUsageError(str(exc)) from exc

    _validate_post_quant_pv_tune_args(args)
    progress_jsonl = resolve_progress_jsonl(args, "utq quantize(--progress-jsonl)")
    if resolved_plugin is None or bool(getattr(args, "pv_tune", False)):
        for req_pkg in ("torch", "numpy", "safetensors"):
            if importlib.util.find_spec(req_pkg) is None:
                raise ModuleNotFoundError(f"No module named {req_pkg!r}", name=req_pkg)

    from ..pipeline import QuantizeConfig, quantize_model

    mode = _resolve_cli_mode(getattr(args, "mode", None), args.preset)
    deterministic = bool(getattr(args, "deterministic", False))
    block_ldl, warm_steps = _resolve_preset(args.preset, args.ldlq_block_size, args.viterbi_warmup_steps)
    cfg = QuantizeConfig(
        model_dir=pathlib.Path(model_dir),
        out_dir=pathlib.Path(out_dir),
        bpw_spec=bpw_spec or "2.5",
        codebook_id=cb_id,
        plan_path=pathlib.Path(args.plan) if args.plan else None,
        shard_pool_dir=pathlib.Path(args.shard_pool) if args.shard_pool else None,
        adapter=args.adapter,
        scope=args.scope,
        gpus=gpus,
        layers=layers,
        hessian_dir=pathlib.Path(args.hessian_dir) if args.hessian_dir else None,
        damp=args.hessian_damping,
        shrink_alpha=args.expert_shrinkage,
        block_ldl=block_ldl,
        chunk_experts=args.chunk_experts,
        warm_steps=warm_steps,
        seed=args.seed,
        resume=not args.no_resume,
        allow_no_hessian=args.allow_rtn_fallback,
        require_license=not args.allow_missing_license,
        finalize=not args.no_finalize,
        embed_rate=embed_bpw_raw,
        lm_head_rate=lm_head_bpw_raw,
        lm_head_hessian=pathlib.Path(args.lm_head_hessian) if args.lm_head_hessian else None,
        lm_head_fisher=pathlib.Path(lm_head_fisher_raw) if lm_head_fisher_raw else None,
        no_lm_head_fisher=no_lm_head_fisher,
        antithetic_mlp=bool(getattr(args, "antithetic_mlp", False)),
        device=device_raw,
        dense_rate=dense_bpw_raw,
        dense_hessian_dir=pathlib.Path(str(dense_h_raw).strip()) if dense_h_raw else None,
        exclude_proj=exclude_proj,
        encoder=encoder_name,
        encoder_opts=tuple(sorted(encoder_opts_dict.items())),
        no_tui=bool(getattr(args, "no_tui", False)) or bool(getattr(args, "json", False)),
        progress_jsonl=progress_jsonl,
        mode=mode,
        deterministic=deterministic,
    )
    summary = quantize_model(cfg, resolved_plugin=resolved_plugin) if resolved_plugin is not None else quantize_model(cfg)
    pv_res = _maybe_run_post_quant_pv_tune(
        args, model_dir=str(model_dir), ckpt_dir=pathlib.Path(summary.get("out_dir") or out_dir),
        device=device_raw, gpus=gpus, deterministic=deterministic, progress_jsonl=progress_jsonl,
    )
    if pv_res is not None:
        summary["pv_tune"] = pv_res
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Quantized {summary.get('encoded_layers', 0)} layer(s) "
            f"({len(summary.get('skipped_resumed_layers', []))} resumed, "
            f"{len(summary.get('reused_pool_layers', []))} from pool) "
            f"in {summary.get('total_elapsed_s', 0.0):.1f}s -> {summary.get('out_dir') or str(out_dir)}"
        )
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    model_dir = resolve_single_value(
        ("MODEL", getattr(args, "model_pos", None)),
        ("--model-dir", getattr(args, "model_dir", None)),
        required=True,
        missing_message="specify a source checkpoint via MODEL or -m/--model-dir",
    )
    cb_id = getattr(args, "codebook_id", None)
    hessians_only = bool(getattr(args, "hessians_only", False))
    stream_layers = bool(getattr(args, "stream_layers", False))
    trust_remote_code = bool(getattr(args, "trust_remote_code", False))
    save_h_raw = getattr(args, "save_hessians_dir", None)
    if save_h_raw is not None and not str(save_h_raw).strip():
        raise CliUsageError("--save-hessians-dir must not be empty")
    save_hessians_dir = pathlib.Path(str(save_h_raw).strip()) if save_h_raw else None

    raw_targets = list(getattr(args, "target", None) or [])
    if hessians_only:
        if save_hessians_dir is None:
            raise CliUsageError("--hessians-only requires --save-hessians-dir DIR")
        if raw_targets:
            raise CliUsageError("--hessians-only cannot be combined with --target")
        out_dirs: dict[str, pathlib.Path] = {}
    else:
        out_dirs = _parse_calibrate_targets(raw_targets)

    gpus = _parse_gpus_arg(getattr(args, "gpus", None))
    if gpus is not None and len(set(gpus)) != len(gpus):
        raise CliUsageError(f"duplicate GPU index in --gpus {args.gpus!r}")
    device_spec, device_id = parse_calibrate_device(
        getattr(args, "device", None), gpus, hessians_only=hessians_only, flag="--device"
    )
    if stream_layers and gpus is not None and len(gpus) > 1:
        raise CliUsageError(
            "--stream-layers streams waves onto a single GPU and cannot be combined with multi-GPU --gpus"
        )

    layers = parse_layer_spec(args.layers, "--layers")
    scope = str(getattr(args, "scope", "auto"))
    shrink_alpha = float(getattr(args, "expert_shrinkage", 200.0))
    chunk_experts = int(getattr(args, "chunk_experts", 32))

    if scope not in ("auto", "dense", "experts", "all"):
        raise CliUsageError(f"invalid --scope {scope!r}: expected 'auto', 'dense', 'experts', or 'all'")
    dense_bpw_raw = getattr(args, "dense_bpw", None)
    dense_h_raw = getattr(args, "dense_hessian_dir", None)
    if dense_h_raw is not None and not str(dense_h_raw).strip():
        raise CliUsageError("--dense-hessian-dir must not be empty")
    from .._core.discovery import normalize_exclude_proj

    try:
        exclude_proj = normalize_exclude_proj(getattr(args, "exclude_proj", None))
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    embed_bpw_raw = getattr(args, "embed_bpw", None)
    if embed_bpw_raw is not None and hessians_only:
        raise CliUsageError("--embed-bpw cannot be combined with --hessians-only")
    lm_head_bpw_raw = getattr(args, "lm_head_bpw", None)
    lm_head_h_raw = getattr(args, "lm_head_hessian", None)
    lm_head_f_raw = getattr(args, "lm_head_fisher", None)
    no_lm_head_fisher = bool(getattr(args, "no_lm_head_fisher", False))
    has_target_lm = any("lm_head" in _strip_target_rate_modifiers(k)[1] for k in out_dirs)
    _validate_opt_rate(dense_bpw_raw, "--dense-bpw", cb_id)
    _validate_opt_rate(embed_bpw_raw, "--embed-bpw", cb_id)
    _validate_opt_rate(lm_head_bpw_raw, "--lm-head-bpw", cb_id)
    if cb_id is not None and out_dirs:
        from ..embed_head import resolve_embed_head_codebook

        for k in out_dirs:
            for mkey, mrx2 in _strip_target_rate_modifiers(k)[1].items():
                try:
                    resolve_embed_head_codebook(mrx2, cb_id)
                except ValueError as exc:
                    raise CliUsageError(f"--target {k!r} (:{mkey}=): {exc}") from exc
    for raw_p, flg in ((lm_head_h_raw, "--lm-head-hessian"), (lm_head_f_raw, "--lm-head-fisher")):
        if raw_p is not None:
            if not str(raw_p).strip():
                raise CliUsageError(f"{flg} must not be empty")
            if lm_head_bpw_raw is None and not has_target_lm:
                raise CliUsageError(f"{flg} requires --lm-head-bpw or --target ...:lm_head=BPW")
    if lm_head_f_raw is not None and no_lm_head_fisher:
        raise CliUsageError("cannot combine --lm-head-fisher and --no-lm-head-fisher")
    if args.layers_per_batch <= 0:
        raise CliUsageError(f"--layers-per-batch must be > 0, got {args.layers_per_batch}")
    if args.max_docs <= 0:
        raise CliUsageError(f"--max-docs must be > 0, got {args.max_docs}")
    if args.tokens_per_doc <= 0:
        raise CliUsageError(f"--tokens-per-doc must be > 0, got {args.tokens_per_doc}")
    if args.hessian_damping <= 0.0 or not math.isfinite(args.hessian_damping):
        raise CliUsageError(f"--hessian-damping must be a positive finite number, got {args.hessian_damping}")
    if shrink_alpha < 0.0 or not math.isfinite(shrink_alpha):
        raise CliUsageError(f"--expert-shrinkage must be a finite number >= 0, got {shrink_alpha}")
    if chunk_experts <= 0:
        raise CliUsageError(f"--chunk-experts must be > 0, got {chunk_experts}")
    if args.viterbi_warmup_steps is not None and args.viterbi_warmup_steps <= 0:
        raise CliUsageError(f"--viterbi-warmup-steps must be > 0, got {args.viterbi_warmup_steps}")

    for key in out_dirs:
        base_k, _ = _strip_target_rate_modifiers(key)
        if not base_k.startswith("plan:"):
            continue
        plan_path = pathlib.Path(base_k[5:].strip())
        if plan_path.is_file():
            from ..allocate import load_utq_plan

            try:
                plan_obj = load_utq_plan(plan_path)
            except Exception as exc:
                raise CliUsageError(f"invalid plan file {plan_path}: {exc}") from exc
            aux_adj = plan_obj.get("aux_quant_adjustments")
            if isinstance(aux_adj, dict) and any(aux_adj.get(k) for k in ("embed", "lm_head")):
                aux_roles = [k for k in ("embed", "lm_head") if aux_adj.get(k)]
                raise CliUsageError(
                    f"plan {plan_path} includes auxiliary quantization ({', '.join(aux_roles)}), "
                    "which 'utq calibrate --target plan:...' does not quantize inline. "
                    "Run two-step calibration + quantization instead:\n"
                    f"  1. utq calibrate {model_dir} --corpus <CAL> --hessians-only "
                    "--save-hessians-dir ./hessians\n"
                    f"  2. utq quantize {model_dir} -o <OUT> --plan {plan_path} --hessian-dir ./hessians"
                )

    dataset = getattr(args, "dataset", None)
    cal_path_raw = getattr(args, "corpus", None)
    mix_cal_raw = list(getattr(args, "mix_corpus", None) or [])
    if any(not str(p).strip() for p in mix_cal_raw):
        raise CliUsageError("--mix-corpus must not be empty")
    if dataset is not None and mix_cal_raw:
        raise CliUsageError("--dataset cannot be combined with --mix-corpus")
    if dataset is None and (cal_path_raw is None or not str(cal_path_raw).strip()):
        raise CliUsageError("specify either --corpus FILE or --dataset mix")

    mix_weights_raw = getattr(args, "mix_weights", None)
    mix_weights: list[float] | None = None
    if mix_weights_raw is not None:
        from ..calibrate.presets import MIX_SOURCES, parse_mix_weights

        n_corpora = len(MIX_SOURCES) if dataset == "mix" else (1 + len(mix_cal_raw))
        try:
            mix_weights = parse_mix_weights(mix_weights_raw, n_corpora=n_corpora)
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc

    chat_template_raw = getattr(args, "chat_template", None)
    chat_template = ("auto" if dataset == "mix" else "off") if chat_template_raw is None else str(chat_template_raw)
    if chat_template not in ("off", "auto"):
        raise CliUsageError(f"invalid --chat-template {chat_template!r}: expected 'off' or 'auto'")
    if dataset == "mix" and chat_template == "off":
        raise CliUsageError(
            "--dataset mix includes chat 'messages' rows (OASST1) and cannot be combined with --chat-template off"
        )
    if chat_template == "off" and cal_path_raw is not None:
        _check_messages_only_jsonl(pathlib.Path(cal_path_raw))
        for raw_mix in mix_cal_raw:
            _check_messages_only_jsonl(pathlib.Path(str(raw_mix).strip()))

    raw_mode = getattr(args, "mode", None)
    if hessians_only:
        if raw_mode is not None and str(raw_mode).strip().lower() == "sequential":
            raise CliUsageError("--mode sequential cannot be combined with --hessians-only")
        cal_mode = "standard"
    else:
        cal_mode = _resolve_cli_mode(raw_mode, args.preset)
    deterministic = bool(getattr(args, "deterministic", False))

    if not hessians_only:
        _validate_post_quant_pv_tune_args(args)
    progress_jsonl = resolve_progress_jsonl(args, "utq calibrate(--progress-jsonl)")
    req_pkgs = ["torch", "transformers", "safetensors"]
    if gpus is not None and len(gpus) > 1:
        req_pkgs.append("accelerate")
    for req_pkg in req_pkgs:
        if importlib.util.find_spec(req_pkg) is None:
            raise ModuleNotFoundError(f"No module named {req_pkg!r}", name=req_pkg)

    from ..calibrate import CalibrationConfig, run_calibration
    from ..sequential.progress import deterministic_execution

    block_ldl, warm_steps = _resolve_preset(args.preset, args.ldlq_block_size, args.viterbi_warmup_steps)
    cfg = CalibrationConfig(
        model_dir=pathlib.Path(model_dir),
        cal_path=pathlib.Path(cal_path_raw) if cal_path_raw else None,
        out_dirs=out_dirs,
        cb_id=cb_id,
        shard_pool_dir=pathlib.Path(args.shard_pool) if args.shard_pool else None,
        device_id=device_id,
        device=device_spec,
        layers=layers,
        layers_per_wave=args.layers_per_batch,
        cal_docs=args.max_docs,
        cal_len=args.tokens_per_doc,
        cal_shuffle_seed=args.shuffle_seed,
        damp=args.hessian_damping,
        block_ldl=block_ldl,
        warm_steps=warm_steps,
        seed=args.seed,
        resume=not args.no_resume,
        require_license=not args.allow_missing_license,
        finalize=not args.no_finalize,
        save_hessians_dir=save_hessians_dir,
        scope=scope,
        shrink_alpha=shrink_alpha,
        chunk_experts=chunk_experts,
        hessians_only=hessians_only,
        stream_layers=stream_layers,
        gpus=gpus,
        trust_remote_code=trust_remote_code,
        mix_cal_paths=[pathlib.Path(str(p).strip()) for p in mix_cal_raw],
        mix_weights=mix_weights,
        dataset=dataset,
        chat_template=chat_template,
        capture_lm_head_fisher=bool(getattr(args, "capture_lm_head_fisher", False)),
        antithetic_mlp=bool(getattr(args, "antithetic_mlp", False)),
        dense_rate=dense_bpw_raw,
        dense_hessian_dir=pathlib.Path(str(dense_h_raw).strip()) if dense_h_raw else None,
        exclude_proj=exclude_proj,
        lm_head_rate=lm_head_bpw_raw,
        embed_rate=embed_bpw_raw,
        lm_head_hessian=pathlib.Path(str(lm_head_h_raw).strip()) if lm_head_h_raw else None,
        lm_head_fisher=pathlib.Path(str(lm_head_f_raw).strip()) if lm_head_f_raw else None,
        no_lm_head_fisher=no_lm_head_fisher,
        no_tui=bool(getattr(args, "no_tui", False)) or bool(getattr(args, "json", False)),
        progress_jsonl=progress_jsonl,
    )
    if cal_mode == "sequential":
        from ..pipeline.sequential_runner import run_sequential_calibration

        summaries = run_sequential_calibration(
            cfg, deterministic=deterministic, seed=args.seed, json_mode=bool(getattr(args, "json", False))
        )
    else:
        with deterministic_execution(deterministic, seed=args.seed):
            summaries = run_calibration(cfg)
    if not hessians_only and bool(getattr(args, "pv_tune", False)):
        for rspec, s in list(summaries.items()):
            pv_res = _maybe_run_post_quant_pv_tune(
                args, model_dir=str(model_dir), ckpt_dir=pathlib.Path(s["out_dir"]),
                device=device_spec, gpus=gpus, deterministic=deterministic, progress_jsonl=progress_jsonl,
            )
            if pv_res is not None:
                s["pv_tune"] = pv_res
    if args.json:
        print(json.dumps(summaries, indent=2))
    elif hessians_only:
        lm_info = summaries.get("lm_head_hessian") or {}
        if lm_info.get("captured"):
            lm_tag = str(lm_info.get("file", "captured"))
            if lm_info.get("fisher_file"):
                lm_tag += f"+{lm_info['fisher_file']}"
        else:
            lm_tag = f"skipped:{lm_info.get('reason')}"
        print(
            f"Captured {len(summaries.get('layers', []))} layer Hessian(s) "
            f"(lm_head={lm_tag}) in {summaries.get('total_elapsed_s', 0.0):.1f}s "
            f"-> {summaries.get('save_hessians_dir')}"
        )
    else:
        for rspec, s in summaries.items():
            detail = fmt_size(int(s["total_bytes"])) if "total_bytes" in s else "not finalized"
            enc_n = int(s.get("encoded_layers", 0))
            res_n = len(s.get("skipped_resumed_layers") or [])
            pool_n = len(s.get("reused_pool_layers") or [])
            print(
                f"Calibrated {rspec}: {detail} "
                f"(encoded={enc_n} resumed={res_n} pool_hit={pool_n}) -> {s['out_dir']}"
            )
    return 0


__all__ = ["_cmd_calibrate", "_cmd_quantize"]
