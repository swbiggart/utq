# SPDX-License-Identifier: Apache-2.0
"""Convert and verify a checkpoint, then optionally tune and evaluate it."""
from __future__ import annotations

import argparse, importlib.util, json, math, os, pathlib, shutil, sys, tempfile, time  # noqa: E401
from typing import Any

from .._cli_util import (
    check_discovery_approval,
    CliUsageError, fmt_size, json_progress, parse_calibrate_device, parse_layer_spec,
    parse_quantize_device, resolve_progress_jsonl, resolve_single_value,
)
from .._core.encode_tui import EncodeProgressTUI, StageSpec
from .._core.paths import _check_raw_dotdot_symlinks, _walk_check_no_symlinks, assert_safe_output_dir
from .._core.term import is_quiet
from ..allocate import bpw_to_bpw_x2, extract_plan_aux_bpw
from ..pack import finalize_utq_dir, valid_bpw_codebook, verify_utq_dir
from ..vision.cli_hooks import preflight_vision, run_vision
from ._convert_helpers import (
    _assert_writable_disjoint, _check_existing_complete_overlay, _check_existing_pv_promoted_output,
    _default_ple_dir_for_complete, _effective_source_format, _is_apple_silicon, _load_model_config_opt,
    plan_convert_allocation as plan_allocation,
    _resolve_plan_model_and_scope, _select_execution_route, _validate_existing_progress_file,
)
from .cmd_quant import _check_messages_only_jsonl, _resolve_cli_mode, _validate_opt_rate
from .cmd_tune import _maybe_run_post_quant_pv_tune, _validate_post_quant_pv_tune_args
from .common import _parse_gpus_arg, _resolve_preset, _validate_rate_spec_syntax, resolve_preset_defaults
from . import convert_preflight as preflight
from .gdn_preflight import emit_gdn_preflight_warnings
from .convert_pv import preflight_pv_staging_dirs
from .eta_live import LiveEtaTracker, infer_layer_types_from_config
from .plan_render import render_plan
from .plan_replay import build_resolved_convert_plan, load_replay, validate_source_selection, write_resolved_plan


def _validate_and_plan(args: argparse.Namespace) -> dict[str, Any]:
    raw = getattr(args, "_raw_argv", None)
    plan_obj_pre, replayed_attrs = load_replay(args, sys.argv[1:] if raw is None else raw)

    model_str = resolve_single_value(
        ("MODEL", getattr(args, "model_pos", None)),
        ("--model-dir", getattr(args, "model_dir", None)),
        required=True,
        missing_message="specify a source checkpoint via MODEL or -m/--model-dir",
    )
    out_str = resolve_single_value(
        ("--output", getattr(args, "output", None)), required=True, missing_message="-o/--output is required",
    )
    from .._checkpoint import resolve_checkpoint
    model_dir, identity = resolve_checkpoint(
        str(model_str), revision=args.base_revision, cached=args.dry_run, plan=plan_obj_pre,
    )
    identity = identity or getattr(args, "_source_identity", {})
    if identity:
        args.base_revision = identity["source_revision"]
    out_dir = pathlib.Path(str(out_str)).expanduser()
    if not model_dir.is_dir():
        raise CliUsageError(f"model directory does not exist: {model_dir}")
    if not out_dir.name or out_dir.name in (".", ".."):
        raise CliUsageError(f"--output must name a target directory, got {out_dir}")

    vision = preflight_vision(args, model_dir, omit_passthrough=True)
    cb_id = getattr(args, "codebook_id", None)
    gpus = _parse_gpus_arg(getattr(args, "gpus", None))
    device_raw = getattr(args, "device", None)
    parse_quantize_device(device_raw, gpus, flag="--device")
    if args.stream_layers and gpus is not None and len(gpus) > 1:
        raise CliUsageError("--stream-layers cannot be combined with multi-GPU --gpus")
    layers = parse_layer_spec(getattr(args, "layers", None), "--layers")

    bpw_spec = getattr(args, "bpw", None)
    target_gib = getattr(args, "target_gib", None)
    target_bpw = getattr(args, "target_bpw", None)
    dev_mem_gib = getattr(args, "device_memory_gib", None)
    plan_arg = getattr(args, "plan", None)

    is_planning = any(x is not None for x in (target_gib, target_bpw, dev_mem_gib))
    if not is_planning:
        bad_pf = [
            flag for flag, val in (
                ("--kv-gib", getattr(args, "kv_gib", None)),
                ("--fixed-overhead-gib", getattr(args, "fixed_overhead_gib", None)),
                ("--min-bpw", getattr(args, "min_bpw", None)),
                ("--max-bpw", getattr(args, "max_bpw", None)),
                ("--offload-pattern", getattr(args, "offload_pattern", None)),
            ) if val is not None
        ]
        if bad_pf:
            raise CliUsageError(
                f"{', '.join(bad_pf)} apply only with --target-gib, --target-bpw, or --device-memory-gib"
            )
    if bpw_spec is not None:
        _validate_rate_spec_syntax(bpw_spec, "--bpw")
        if cb_id is not None:
            for seg in str(bpw_spec).split(","):
                bs = seg.split(":", 1)[1].strip() if ":" in seg else seg.strip()
                if not valid_bpw_codebook(bpw_to_bpw_x2(bs), cb_id):
                    raise CliUsageError(f"--bpw {bs} is incompatible with --codebook-id {cb_id}")
    if target_gib is not None and (not math.isfinite(target_gib) or target_gib <= 0.0):
        raise CliUsageError(f"--target-gib must be a positive finite number, got {target_gib}")
    kv_gib = 0.0 if getattr(args, "kv_gib", None) is None else float(args.kv_gib)
    ov_gib = 0.0 if getattr(args, "fixed_overhead_gib", None) is None else float(args.fixed_overhead_gib)
    if kv_gib < 0.0 or not math.isfinite(kv_gib):
        raise CliUsageError(f"--kv-gib must be finite and >= 0, got {kv_gib}")
    if ov_gib < 0.0 or not math.isfinite(ov_gib):
        raise CliUsageError(f"--fixed-overhead-gib must be finite and >= 0, got {ov_gib}")

    from ..allocate.vram_budget import DEFAULT_GPU_MEMORY_UTILIZATION, validate_vram_budget_cli_flags

    try:
        validate_vram_budget_cli_flags(args)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc

    dense_bpw = getattr(args, "dense_bpw", None)
    embed_bpw = getattr(args, "embed_bpw", None)
    lm_head_bpw = getattr(args, "lm_head_bpw", None)
    if dense_bpw is not None and plan_arg is not None and "dense_bpw" not in replayed_attrs:
        raise CliUsageError("--dense-bpw cannot be combined with a pre-computed --plan")
    _validate_opt_rate(dense_bpw, "--dense-bpw", cb_id)
    _validate_opt_rate(embed_bpw, "--embed-bpw", cb_id)
    _validate_opt_rate(lm_head_bpw, "--lm-head-bpw", cb_id)

    from .._core.discovery import normalize_exclude_proj

    try:
        exclude_proj = normalize_exclude_proj(getattr(args, "exclude_proj", None))
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    preflight.check_plan_exclude_proj(plan_obj_pre, args.exclude_proj, exclude_proj, replayed_attrs)

    mode = _resolve_cli_mode(getattr(args, "mode", None), args.preset)
    allow_rtn = bool(getattr(args, "allow_rtn_fallback", False))
    hessian_dir = pathlib.Path(str(args.hessian_dir)).expanduser() if args.hessian_dir else None
    save_h_dir = pathlib.Path(str(args.save_hessians_dir)).expanduser() if args.save_hessians_dir else None
    shard_pool = pathlib.Path(str(args.shard_pool)).expanduser() if args.shard_pool else None
    ple_dir = pathlib.Path(str(args.ple_dir)).expanduser() if args.ple_dir else None
    corpus_raw = getattr(args, "corpus", None)
    dataset_raw = getattr(args, "dataset", None)
    if dataset_raw == "diverse" and getattr(args, "mix_weights", None) is not None:
        raise CliUsageError("--dataset diverse has fixed quotas and cannot be combined with --mix-weights")
    mix_corp_raw = list(getattr(args, "mix_corpus", None) or [])

    if hessian_dir is not None and not hessian_dir.is_dir():
        raise CliUsageError(f"--hessian-dir directory does not exist: {hessian_dir}")
    if hessian_dir is not None and (corpus_raw or dataset_raw or mix_corp_raw or save_h_dir is not None):
        raise CliUsageError(
            "--hessian-dir cannot be combined with --corpus, --dataset, --mix-corpus, or --save-hessians-dir"
        )
    if allow_rtn and (corpus_raw or dataset_raw or mix_corp_raw or save_h_dir is not None or hessian_dir is not None):
        raise CliUsageError("--allow-rtn-fallback cannot be combined with calibration or Hessian flags")
    if allow_rtn and mode == "sequential":
        raise CliUsageError("--allow-rtn-fallback cannot be combined with --mode sequential")
    if any(not str(x).strip() for x in mix_corp_raw):
        raise CliUsageError("--mix-corpus must not be empty")
    if mix_corp_raw and not corpus_raw:
        raise CliUsageError("--mix-corpus requires --corpus")
    if dataset_raw and mix_corp_raw:
        raise CliUsageError("--dataset cannot be combined with --mix-corpus")
    if getattr(args, "capture_lm_head_fisher", False) and getattr(args, "no_lm_head_fisher", False):
        raise CliUsageError("cannot combine --capture-lm-head-fisher and --no-lm-head-fisher")
    if args.viterbi_warmup_steps is not None and args.viterbi_warmup_steps <= 0:
        raise CliUsageError(f"--viterbi-warmup-steps must be > 0, got {args.viterbi_warmup_steps}")
    preset_defs = resolve_preset_defaults(args.preset)
    from ..calibrate.presets import calibration_limits

    try:
        max_docs, args.tokens_per_doc = calibration_limits(
            dataset_raw, args.max_docs, args.tokens_per_doc, default_docs=int(preset_defs["default_max_docs"])
        )
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    if max_docs <= 0 or args.tokens_per_doc <= 0 or args.layers_per_batch <= 0 or args.chunk_experts <= 0:
        raise CliUsageError("--max-docs, --tokens-per-doc, --layers-per-batch, and --chunk-experts must be > 0")
    if args.hessian_damping <= 0.0 or not math.isfinite(args.hessian_damping):
        raise CliUsageError("--hessian-damping must be positive and finite")
    if args.expert_shrinkage < 0.0 or not math.isfinite(args.expert_shrinkage):
        raise CliUsageError("--expert-shrinkage must be finite and >= 0")

    corpus_p = preflight.validate_corpus_file(corpus_raw, "--corpus") if corpus_raw is not None else None
    mix_cal_paths = [preflight.validate_corpus_file(x, "--mix-corpus") for x in mix_corp_raw]

    pkg_mode = str(getattr(args, "packaging_mode", "complete"))
    ple_quant = str(getattr(args, "ple_quant", "none"))
    pt_quant = str(getattr(args, "passthrough_quant", "none"))
    mtp_quant = str(getattr(args, "mtp_quant", "none"))
    has_aux_pkg = ple_dir is not None or ple_quant != "none" or pt_quant != "none" or mtp_quant != "none"
    if pkg_mode != "complete" and has_aux_pkg:
        raise CliUsageError(
            "--ple-dir/--ple-quant/--passthrough-quant/--mtp-quant require --packaging-mode complete"
        )
    if ple_dir is not None and not ple_dir.is_dir():
        raise CliUsageError(f"--ple-dir directory does not exist: {ple_dir}")
    _check_existing_complete_overlay(out_dir, pkg_mode)
    _check_existing_pv_promoted_output(out_dir)

    pv_corpus_str = _validate_post_quant_pv_tune_args(args)
    pv_corpus_p = pathlib.Path(pv_corpus_str) if pv_corpus_str else None
    raw_prog = getattr(args, "progress_jsonl", None)
    if raw_prog is not None and not str(raw_prog).strip():
        raise CliUsageError("--progress-jsonl must be a non-empty file path")
    prog_p = pathlib.Path(str(raw_prog).strip()).expanduser() if raw_prog is not None else None
    _validate_existing_progress_file(prog_p)

    plan_path: pathlib.Path | None = None
    if plan_arg is not None:
        plan_path = pathlib.Path(str(plan_arg)).expanduser()
        if not plan_path.is_file():
            raise CliUsageError(f"--plan file not found: {plan_path}")

    writable_paths: list[tuple[str, pathlib.Path | None]] = [
        ("--output", out_dir), ("--progress-jsonl", prog_p),
        ("--save-hessians-dir", save_h_dir), ("--shard-pool", shard_pool),
    ]
    from ..sequential.config import resolve_aux_sim_flag

    aux_sim = str(getattr(args, "aux_sim", "auto") or "auto")
    try:
        apply_int8_aux = resolve_aux_sim_flag(aux_sim, pt_quant)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    if pv_corpus_p is not None:
        preflight_pv_staging_dirs(out_dir, keep_pre_pv=bool(getattr(args, "keep_pre_pv", False)), cleanup=False)
        writable_paths.extend(preflight.pv_reserved_paths(out_dir))
    readonly_paths: list[tuple[str, pathlib.Path | None]] = [
        ("--model-dir", model_dir), ("--hessian-dir", hessian_dir), ("--ple-dir", ple_dir),
        ("--pv-corpus", pv_corpus_p), ("--corpus", corpus_p), ("--plan", plan_path),
        *((f"--mix-corpus[{i}]", mp) for i, mp in enumerate(mix_cal_paths)),
    ]
    eval_options = preflight.validate_eval_options(
        args, writable_paths, readonly_paths, model_dir=model_dir, pkg_mode=pkg_mode
    )
    _assert_writable_disjoint(writable_paths, readonly_paths)

    for ctx_lbl, dpath in (("--output", out_dir), ("--save-hessians-dir", save_h_dir), ("--shard-pool", shard_pool)):
        if dpath is not None:
            try:
                _check_raw_dotdot_symlinks(dpath, f"utq convert({ctx_lbl})")
                _walk_check_no_symlinks(
                    pathlib.Path(os.path.abspath(str(dpath))),
                    f"utq convert({ctx_lbl})",
                    allow_macos_os_root=True,
                )
                if dpath.exists() and not dpath.is_dir():
                    raise ValueError(f"utq convert({ctx_lbl}): destination path is not a regular directory: {dpath}")
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc

    dataset_eff = dataset_raw
    if hessian_dir is None and not allow_rtn and corpus_p is None and dataset_eff is None:
        dataset_eff = "mix"
    chat_raw = getattr(args, "chat_template", None)
    chat_eff = ("auto" if dataset_eff else "off") if chat_raw is None else str(chat_raw)
    if dataset_eff and chat_eff == "off":
        raise CliUsageError(f"--dataset {dataset_eff} requires --chat-template auto or on")
    if chat_eff == "off" and corpus_p is not None:
        _check_messages_only_jsonl(corpus_p)
        for mp in mix_cal_paths:
            _check_messages_only_jsonl(mp)

    mix_weights: list[float] | None = None
    if getattr(args, "mix_weights", None) is not None:
        from ..calibrate.presets import MIX_SOURCES, parse_mix_weights

        n_c = len(MIX_SOURCES) if dataset_eff == "mix" else (1 + len(mix_cal_paths))
        try:
            mix_weights = parse_mix_weights(args.mix_weights, n_corpora=n_c)
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc

    plan_obj: dict[str, Any] | None = plan_obj_pre
    if plan_obj is None and is_planning:
        raw_tp = getattr(args, "tensor_parallel_size", None)
        raw_kv = getattr(args, "kv_cache_dtype", None)
        raw_util = getattr(args, "gpu_memory_utilization", None)
        plan_excl = exclude_proj
        if mode == "sequential":
            plan_excl = tuple(dict.fromkeys((*exclude_proj, "linear_attn.out_proj")))
        try:
            plan_obj = plan_allocation(
                model_dir, target_gib=target_gib, target_bpw=target_bpw, device_memory_gib=dev_mem_gib,
                passthrough_quant=pt_quant,
                max_model_len=getattr(args, "max_model_len", None),
                tensor_parallel_size=1 if raw_tp is None else int(raw_tp),
                kv_cache_dtype="fp8" if raw_kv is None else str(raw_kv),
                gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION if raw_util is None else float(raw_util),
                reserve_gib=getattr(args, "reserve_gib", None), kv_gib=kv_gib, fixed_overhead_gib=ov_gib,
                scope=args.scope, min_bpw=2.0 if args.min_bpw is None else args.min_bpw,
                max_bpw=6.0 if args.max_bpw is None else args.max_bpw,
                offload_patterns=list(args.offload_pattern or []) or None, cb_id_override=cb_id,
                embed_bpw=embed_bpw, lm_head_bpw=lm_head_bpw, dense_bpw=dense_bpw, exclude_proj=plan_excl or None,
            )
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc

    if identity and plan_obj is not None and plan_obj_pre is None:
        plan_obj.update(identity)
    model_name = pathlib.Path(identity["model_dir_name"]) if identity else model_dir
    eff_scope = _resolve_plan_model_and_scope(plan_obj, model_dir=model_name, requested_scope=args.scope)
    plan_aux = extract_plan_aux_bpw(plan_obj) if plan_obj is not None else (None, None)
    for flg, cli_v, plan_v in (("--embed-bpw", embed_bpw, plan_aux[0]), ("--lm-head-bpw", lm_head_bpw, plan_aux[1])):
        if cli_v is not None and plan_v is not None and bpw_to_bpw_x2(cli_v) != bpw_to_bpw_x2(plan_v):
            raise CliUsageError(f"{flg} {cli_v} conflicts with planned bpw {plan_v}")

    if mode == "sequential" and hessian_dir is None and not allow_rtn:
        bad_seq = [
            lbl for lbl, active in (
                ("--save-hessians-dir", save_h_dir is not None), ("--shard-pool", shard_pool is not None),
            ) if active
        ]
        if bad_seq:
            raise CliUsageError(
                f"Sequential mode does not support {', '.join(bad_seq)} without --hessian-dir; "
                "pass --mode standard or omit those options"
            )
    eff_embed = embed_bpw if embed_bpw is not None else plan_aux[0]
    eff_lm = lm_head_bpw if lm_head_bpw is not None else plan_aux[1]
    auto_fisher = bool(getattr(args, "capture_lm_head_fisher", False)) or (
        eff_lm is not None and not bool(getattr(args, "no_lm_head_fisher", False))
    )
    route, cal_dev = _select_execution_route(
        hessian_dir=hessian_dir, allow_rtn=allow_rtn, save_hessians_dir=save_h_dir,
        mode=mode, device_raw=device_raw, gpus=gpus, plan_aux=plan_aux,
        apple_silicon=_is_apple_silicon(),
    )
    if route == "inline" and auto_fisher and eff_lm is None:
        raise CliUsageError("--capture-lm-head-fisher requires --save-hessians-dir or --lm-head-bpw")
    if args.source_format != "auto" and route != "pre_captured":
        raise CliUsageError("--source-format fp8/mxfp4 requires --hessian-dir or explicit --allow-rtn-fallback")
    expected, stats = validate_source_selection(
        model_dir, eff_scope, layers, exclude_proj, mode, args.antithetic_mlp, pv_corpus_p, plan_obj, dense_bpw, cb_id,
        replay=plan_path is not None, source_format=args.source_format, wave=args.layers_per_batch,
    )
    source_format = _effective_source_format(args.source_format, stats, route, eval_options, pv_corpus_p)
    eff_dense_rate = None if plan_obj is not None else dense_bpw
    return {
        "source_identity": identity, "vision": vision,
        "model_dir": model_dir, "out_dir": out_dir, "bpw_spec": bpw_spec, "plan_obj": plan_obj,
        "plan_path": plan_path, "plan_aux": plan_aux, "scope": eff_scope, "mode": mode, "max_docs": max_docs,
        "aux_sim": aux_sim, "apply_int8_aux": apply_int8_aux, "deterministic": bool(args.deterministic),
        "gpus": gpus, "device_raw": device_raw, "layers": layers, "hessian_dir": hessian_dir,
        "save_h_dir": save_h_dir, "shard_pool": shard_pool, "ple_dir": ple_dir, "dataset_eff": dataset_eff,
        "corpus": corpus_p, "mix_cal_paths": mix_cal_paths, "mix_weights": mix_weights,
        "chat_template": chat_eff, "dense_bpw": dense_bpw, "eff_dense_rate": eff_dense_rate,
        "embed_bpw": eff_embed, "lm_head_bpw": eff_lm, "exclude_proj": exclude_proj,
        "expected_prefixes": expected, "eval_options": eval_options,
        "auto_fisher": auto_fisher, "route": route, "cal_dev": cal_dev, "allow_rtn": allow_rtn,
        "pkg_mode": pkg_mode, "ple_quant": ple_quant, "pt_quant": pt_quant, "mtp_quant": mtp_quant,
        "pv_corpus": pv_corpus_p, "replayed_attrs": replayed_attrs, "resume": not args.no_resume,
        "exclude_prefix": list(args.exclude_prefix or ()), "source_format": source_format, **stats,
    }


def _cmd_convert(args: argparse.Namespace) -> int:
    check_discovery_approval(args, args.model_pos or args.model_dir)
    from .convert_tiers import run_conversions
    with json_progress(args):
        return run_conversions(args, _validate_and_plan, _run_conversion)


def _run_conversion(args, ctx, resources):
    _check_existing_pv_promoted_output(ctx["out_dir"])
    out_dir, model_dir, plan_obj = ctx["out_dir"], ctx["model_dir"], ctx["plan_obj"]
    is_json = args.json
    gdn_warnings = ctx["gdn_warnings"]
    if resources.get("disk_error"):
        raise CliUsageError(resources["disk_error"])
    emit_gdn_preflight_warnings(gdn_warnings + resources["warnings"], quiet=is_json or is_quiet())

    progress_jsonl = resolve_progress_jsonl(args, "utq convert(--progress-jsonl)")
    req_pkgs = ["torch", "numpy", "safetensors"]
    if ctx["route"] != "pre_captured" or ctx["eval_options"] is not None:
        req_pkgs.append("transformers")
    if ctx["gpus"] is not None and len(ctx["gpus"]) > 1:
        req_pkgs.append("accelerate")
    for pkg in req_pkgs:
        if importlib.util.find_spec(pkg) is None:
            raise ModuleNotFoundError(f"No module named {pkg!r}", name=pkg)

    t0 = time.monotonic()
    block_ldl, warm_steps = _resolve_preset(args.preset, args.ldlq_block_size, args.viterbi_warmup_steps)
    tmp_plan_dir: pathlib.Path | None = None
    tmp_h_dir: pathlib.Path | None = None
    eta_tracker = None
    try:
        try:
            assert_safe_output_dir(out_dir, "utq convert(--output)")
            if ctx["shard_pool"] is not None:
                assert_safe_output_dir(ctx["shard_pool"], "utq convert(--shard-pool)")
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        local_plan = plan_obj
        plan_path: pathlib.Path | None = ctx["plan_path"]
        if plan_obj is not None and (
            plan_path is None or ctx["source_identity"] or plan_path.suffix.lower() == ".toml"
        ):
            tmp_plan_dir = pathlib.Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.utq_plan.", dir=out_dir.parent))
            plan_path = tmp_plan_dir / "utq_plan.json"
            # The pipeline checks the local directory name. Keep the public plan tied to the repo.
            local_plan = dict(plan_obj, model_dir_name=model_dir.name) if ctx["source_identity"] else plan_obj
            plan_path.write_text(json.dumps(local_plan, indent=2), encoding="utf-8")

        rspec = f"plan:{plan_path}" if plan_path is not None else str(ctx["bpw_spec"])
        no_tui = bool(getattr(args, "no_tui", False)) or is_json
        h_dir_eff: pathlib.Path | None = ctx["hessian_dir"]
        if plan_obj is not None and not is_json and not no_tui and not is_quiet():
            print(render_plan(plan_obj, stream=sys.stderr), file=sys.stderr)

        if ctx["route"] in ("inline", "two_step"):
            from ..calibrate import CalibrationConfig, run_calibration
            from ..sequential.progress import deterministic_execution

            eff_dev_raw = ctx["device_raw"]
            if ctx["cal_dev"] == "mps" and (eff_dev_raw is None or str(eff_dev_raw).strip().lower() == "auto"):
                eff_dev_raw = "mps"
            dev_spec, dev_id = parse_calibrate_device(
                eff_dev_raw, ctx["gpus"], hessians_only=(ctx["route"] == "two_step"),
                allow_mps_inline=(ctx["route"] == "inline" and ctx["mode"] == "sequential"), flag="--device",
            )
            if ctx["route"] == "two_step":
                if ctx["save_h_dir"] is not None:
                    h_dir_eff = ctx["save_h_dir"]
                    try:
                        assert_safe_output_dir(h_dir_eff, "utq convert(--save-hessians-dir)")
                    except ValueError as exc:
                        raise CliUsageError(str(exc)) from exc
                else:
                    tmp_h_dir = pathlib.Path(
                        tempfile.mkdtemp(prefix=f".{out_dir.name}.utq_hessians.", dir=str(out_dir.parent))
                    )
                    h_dir_eff = tmp_h_dir
                cal_cfg = CalibrationConfig(
                    deterministic=ctx["deterministic"],
                    model_dir=model_dir, cal_path=ctx["corpus"], out_dirs={}, cb_id=args.codebook_id,
                    device_id=dev_id, device=dev_spec, layers=ctx["layers"],
                    layers_per_wave=args.layers_per_batch, cal_docs=ctx["max_docs"], cal_len=args.tokens_per_doc,
                    cal_shuffle_seed=args.shuffle_seed, damp=args.hessian_damping, block_ldl=block_ldl,
                    warm_steps=warm_steps, seed=args.seed, resume=not args.no_resume,
                    require_license=not args.allow_missing_license, finalize=False,
                    save_hessians_dir=h_dir_eff, scope=ctx["scope"], shrink_alpha=args.expert_shrinkage,
                    chunk_experts=args.chunk_experts, hessians_only=True, stream_layers=args.stream_layers,
                    gpus=ctx["gpus"], trust_remote_code=args.trust_remote_code,
                    mix_cal_paths=ctx["mix_cal_paths"], mix_weights=ctx["mix_weights"],
                    dataset=ctx["dataset_eff"], chat_template=ctx["chat_template"],
                    exclude_proj=ctx["exclude_proj"], apply_int8_aux_in_student=ctx["apply_int8_aux"],
                    capture_lm_head_fisher=ctx["auto_fisher"], no_lm_head_fisher=bool(args.no_lm_head_fisher),
                    no_tui=no_tui, progress_jsonl=progress_jsonl,
                )
                with deterministic_execution(ctx["deterministic"], seed=args.seed):
                    run_calibration(cal_cfg)
            else:
                cal_cfg = CalibrationConfig(
                    deterministic=ctx["deterministic"],
                    model_dir=model_dir, cal_path=ctx["corpus"], out_dirs={rspec: out_dir}, cb_id=args.codebook_id,
                    shard_pool_dir=ctx["shard_pool"], device_id=dev_id, device=dev_spec, layers=ctx["layers"],
                    layers_per_wave=args.layers_per_batch, cal_docs=ctx["max_docs"], cal_len=args.tokens_per_doc,
                    cal_shuffle_seed=args.shuffle_seed, damp=args.hessian_damping, block_ldl=block_ldl,
                    warm_steps=warm_steps, seed=args.seed, resume=not args.no_resume,
                    require_license=not args.allow_missing_license, finalize=False, save_hessians_dir=None,
                    scope=ctx["scope"], shrink_alpha=args.expert_shrinkage, chunk_experts=args.chunk_experts,
                    hessians_only=False, stream_layers=args.stream_layers, gpus=ctx["gpus"],
                    trust_remote_code=args.trust_remote_code, mix_cal_paths=ctx["mix_cal_paths"],
                    mix_weights=ctx["mix_weights"], dataset=ctx["dataset_eff"], chat_template=ctx["chat_template"],
                    capture_lm_head_fisher=ctx["auto_fisher"], antithetic_mlp=bool(args.antithetic_mlp),
                    dense_rate=ctx["eff_dense_rate"], exclude_proj=ctx["exclude_proj"],
                    lm_head_rate=ctx["lm_head_bpw"], embed_rate=ctx["embed_bpw"],
                    apply_int8_aux_in_student=ctx["apply_int8_aux"],
                    no_lm_head_fisher=bool(args.no_lm_head_fisher), no_tui=no_tui, progress_jsonl=progress_jsonl,
                )
                if ctx["mode"] == "sequential":
                    from ..pipeline.sequential_runner import run_sequential_calibration

                    eta_tracker = LiveEtaTracker(
                        layer_types=infer_layer_types_from_config(_load_model_config_opt(model_dir)),
                        selected_layers=ctx["layers"] if ctx["layers"] is not None else ctx["expected_prefixes"],
                    )
                    with eta_tracker.progress_callback(progress_jsonl) as _eta_cb:
                        run_sequential_calibration(
                            cal_cfg, deterministic=ctx["deterministic"], seed=args.seed,
                            json_mode=is_json, progress_cb=_eta_cb,
                        )
                else:
                    with deterministic_execution(ctx["deterministic"], seed=args.seed):
                        run_calibration(cal_cfg)

        if ctx["route"] in ("pre_captured", "two_step"):
            from ..pipeline import quantize_model
            from .convert_pool import quantize_config

            quantize_model(quantize_config(args, ctx, h_dir_eff, plan_path, no_tui, progress_jsonl))
        run_vision(args, model_dir, out_dir, ctx["gpus"], block_ldl, warm_steps)
        aux_xform = aux_rec = aux_ple_fn = None
        if ctx["pt_quant"] != "none" or ctx["mtp_quant"] != "none":
            from ..index.aux_repack import build_aux_passthrough_transformer

            aux_xform, aux_rec = build_aux_passthrough_transformer(
                passthrough_quant=ctx["pt_quant"], mtp_quant=ctx["mtp_quant"]
            )
        if ctx["ple_quant"] == "nf4_gs64":
            from ..index.aux_repack import stage_nf4_ple_shards

            aux_ple_fn = stage_nf4_ple_shards

        is_complete = ctx["pkg_mode"] == "complete"
        fin_stages = [StageSpec("finalize", "Finalize"), StageSpec("verify", "Verify")]
        with EncodeProgressTUI(
            title=model_dir.name, subtitle=f"{ctx['pkg_mode']} · verify", backend="CPU",
            stages=fin_stages, no_tui=no_tui, progress_jsonl=progress_jsonl,
        ) as fin_tui:
            fin_tui.start_stage("finalize", detail=f"{ctx['pkg_mode']} packaging")
            fin_res = finalize_utq_dir(
                out_dir, model_dir=(None if is_complete else model_dir),
                complete_from=(model_dir if is_complete else None), plan=local_plan, expected_layers=ctx["layers"],
                expected_prefixes=ctx["expected_prefixes"],
                require_license=not args.allow_missing_license, base_revision=args.base_revision,
                exclude_prefixes=args.exclude_prefix or None,
                ple_dir=_default_ple_dir_for_complete(model_dir, ctx["pkg_mode"], ctx["ple_quant"], ctx["ple_dir"]),
                aux_transform_fn=aux_xform, aux_recorded_out=aux_rec, aux_ple_stage_fn=aux_ple_fn,
            )
            actual_pkg_mode = fin_res.get("packaging_mode", ctx["pkg_mode"])
            if actual_pkg_mode != ctx["pkg_mode"]:
                raise RuntimeError(
                    f"Finalized packaging_mode={actual_pkg_mode!r} does not match requested {ctx['pkg_mode']!r}"
                )
            fin_tui.finish_stage("finalize", detail=fmt_size(int(fin_res.get("total_bytes", 0))))
            fin_tui.start_stage("verify", detail="strict_align=True" + (", sha256" if args.check_sha256 else ""))
            ver_res = verify_utq_dir(out_dir, strict_utq=True, strict_align=True, verify_hashes=bool(args.check_sha256))
            v_ok = bool(ver_res.get("ok"))
            fin_tui.finish_stage("verify", ok=v_ok, detail=("ok" if v_ok else "failed"))
        if not ver_res.get("ok"):
            raise RuntimeError(f"Final verification failed for {out_dir}: {ver_res.get('errors')}")
        write_resolved_plan(out_dir, build_resolved_convert_plan(
            base_plan=plan_obj, args=args, ctx=ctx, finalize_res=fin_res, out_dir=out_dir, pv_res=None
        ))
        pv_res: dict[str, Any] | None = None
        pv_ver: dict[str, Any] | None = None
        if ctx["pv_corpus"] is not None:
            pv_res = _maybe_run_post_quant_pv_tune(
                args, model_dir=str(model_dir), ckpt_dir=out_dir,
                device=ctx["device_raw"], gpus=ctx["gpus"],
                deterministic=ctx["deterministic"], progress_jsonl=progress_jsonl,
            )
            pv_out = pathlib.Path(pv_res["out_dir"]) if (pv_res and pv_res.get("out_dir")) else out_dir
            pv_promoted = bool(pv_res and pv_res.get("promoted") != "pre_pv")
            pv_ver = (
                ver_res if not pv_promoted else (
                    pv_res["verify"] if isinstance(pv_res.get("verify"), dict)
                    else verify_utq_dir(pv_out, strict_utq=True, strict_align=True, verify_hashes=args.check_sha256)
                )
            )
            if not pv_ver.get("ok"):
                raise RuntimeError(f"PV-tuned verification failed for {pv_out}: {pv_ver.get('errors')}")
            write_resolved_plan(pv_out, build_resolved_convert_plan(
                base_plan=plan_obj, args=args, ctx=ctx, finalize_res=fin_res, out_dir=pv_out, pv_res=pv_res
            ))
    finally:
        for td in (tmp_plan_dir, tmp_h_dir):
            if td is not None and td.exists():
                shutil.rmtree(td, ignore_errors=True)

    final_dir = str(pv_res["out_dir"]) if (pv_res and pv_res.get("out_dir")) else str(out_dir)
    from .cmd_publish import write_recipe
    if (pathlib.Path(final_dir) / "utq_config.json").is_file():
        write_recipe(pathlib.Path(final_dir), ctx)
    evaluation, eval_error = (
        preflight.run_evaluation_safe(args, ctx, final_dir) if ctx["eval_options"] is not None else (None, None)
    )
    elapsed = round(time.monotonic() - t0, 2)
    result: dict[str, Any] = {
        "ok": eval_error is None, "route": ctx["route"], "mode": ctx["mode"], "out_dir": str(out_dir),
        "packaging_mode": actual_pkg_mode, "elapsed_s": elapsed,
        "plan_path": str(pathlib.Path(final_dir) / "utq_plan.json"), "finalize": fin_res, "verify": ver_res,
    }
    if eta_tracker is not None:
        eta_tracker.record_stage("total", elapsed)
        if (summary := eta_tracker.summary())["completed_layers"]:
            result["eta_summary"] = summary
    if eval_error is not None:
        result.update(checkpoint_verified=True, eval_error=eval_error)
    if evaluation is not None:
        result["eval"] = evaluation
    if pv_res is not None:
        result.update(pv_tune=pv_res, pv_verify=pv_ver)
    if not is_json:
        sz = fmt_size(int(fin_res.get("total_bytes", 0)))
        print(f"Converted {model_dir} -> {out_dir} ({actual_pkg_mode}, {sz}, {elapsed:.1f}s)")
        lines, err_line = preflight.emit_eval_summary_lines(evaluation, eval_error, pv_res, final_dir)
        for line in lines:
            print(line)
        if err_line:
            print(err_line, file=sys.stderr)
        from .doctor_model import next_command
        print(next_command(final_dir, ctx["pkg_mode"]))
    return result


__all__ = ["_cmd_convert"]
