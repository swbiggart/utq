# SPDX-License-Identifier: Apache-2.0
"""CLI command handlers for `utq tune` (`run`, `build-corpus`, `gate`)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .._cli_util import (
    check_discovery_approval,
    CliUsageError,
    normalize_torch_device,
    resolve_progress_jsonl,
    style_fail,
    style_pass,
)
from .._core.paths import assert_safe_output_file, write_json_atomic

if TYPE_CHECKING:
    from ..pv_tuning.config import PVTuningConfig
    from ..pv_tuning.corpus import HfDatasetLoader


def run_pv_pipeline(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around `utq.pv_tuning.runner.run_pv_pipeline` to keep CLI startup fast."""
    from ..pv_tuning.runner import run_pv_pipeline as _run_pv_pipeline

    return _run_pv_pipeline(*args, **kwargs)


def _resolve_norm_path(raw: str | pathlib.Path) -> pathlib.Path:
    return pathlib.Path(raw).expanduser().resolve()


def _assert_no_path_collisions(pairs: Sequence[tuple[str, str | pathlib.Path | None]]) -> None:
    """Reject aliasing between output files, manifests, inputs, and `--progress-jsonl`."""
    seen: dict[pathlib.Path, str] = {}
    for label, raw in pairs:
        if raw is None or not str(raw).strip():
            continue
        norm = _resolve_norm_path(raw)
        if norm in seen:
            raise CliUsageError(f"path collision between {seen[norm]} and {label}: {norm}")
        seen[norm] = label


def _parse_kv_spec(raw: str, *, flag_name: str) -> tuple[str, str]:
    if "=" not in raw:
        raise CliUsageError(f"{flag_name} requires 'name=path_or_spec', got {raw!r}")
    k, v = raw.split("=", 1)
    k, v = k.strip(), v.strip()
    if not k or not v:
        raise CliUsageError(f"{flag_name} requires non-empty key and value, got {raw!r}")
    return k, v


def _parse_eval_scrub_args(raw_groups: Sequence[Sequence[str]] | None) -> list[tuple[str, str]]:
    """Flatten repeatable `--eval-scrub` path/kv groups into `[(split_name, path), ...]`."""
    out: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for grp in raw_groups or ():
        items = [grp] if isinstance(grp, str) else list(grp)
        for tok in items:
            s = str(tok).strip()
            if not s:
                continue
            if "=" in s:
                name, path_s = _parse_kv_spec(s, flag_name="--eval-scrub")
            else:
                path_s = s
                stem = pathlib.Path(s).stem
                low = stem.lower()
                if "xood" in low:
                    name = "xood"
                elif "fast_core" in low or "fast-core" in low:
                    name = "fast_core"
                elif "wt2" in low or "wikitext" in low:
                    name = "wt2"
                else:
                    name = stem or f"eval_{len(out)}"
                base_name = name
                suffix_i = 1
                while name in seen_names:
                    name = f"{base_name}_{suffix_i}"
                    suffix_i += 1
            seen_names.add(name)
            out.append((name, path_s))
    return out


def _resolve_device(raw_device: str) -> str:
    norm = normalize_torch_device(raw_device or "auto", "--device") or "auto"
    if norm != "auto":
        return "cuda:0" if norm == "cuda" else norm
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _config_from_run_args(args: argparse.Namespace) -> PVTuningConfig:
    from ..pv_tuning.config import (
        CorpusConfig,
        PVTuningConfig,
        Stage1Config,
        Stage2Config,
        resolve_pv_preset,
    )

    dev = _resolve_device(str(getattr(args, "device", "auto")))
    det = bool(getattr(args, "deterministic", False))
    comp = bool(getattr(args, "compressed_resident", True))
    seed = int(getattr(args, "seed", 42))
    vram_ceil = float(getattr(args, "target_vram_ceiling_gib", 60.0))

    opt_router = bool(getattr(args, "optimize_router", False))
    r_lr = float(getattr(args, "s2_router_lr", 1e-6))
    eff_s1_cycles, eff_s2_steps = resolve_pv_preset(
        getattr(args, "pv_preset", None),
        s1_pv_cycles=getattr(args, "s1_pv_cycles", None),
        s2_steps=getattr(args, "s2_steps", None),
    )
    s1 = Stage1Config(
        lr_continuous=float(getattr(args, "s1_lr", 1e-4)),
        anchor_weight=float(getattr(args, "s1_anchor_weight", 1e-4)),
        max_rkl_regression_ratio=float(getattr(args, "s1_max_rkl_ratio", 1.02)),
        continuous_steps=int(getattr(args, "s1_continuous_steps", 8)),
        pv_cycles=eff_s1_cycles,
        discrete_eta=float(getattr(args, "s1_discrete_eta", 0.05)),
        routing_kl_weight=float(getattr(args, "s1_routing_kl_weight", 0.1)),
        discrete_scope=str(getattr(args, "discrete_scope", "dense_shared")),
        top_k_experts=int(getattr(args, "top_k_experts", 16)),
        expert_rank_metric=str(getattr(args, "expert_rank_metric", "grad_norm")),
        layer_error_weighted_experts=bool(getattr(args, "layer_error_weighted", True)),
        optimize_router=opt_router,
        router_lr=r_lr,
        lazy_layers=not bool(getattr(args, "no_lazy_layers", False)),
        micro_batch_size=int(getattr(args, "s1_micro_batch", 4)),
        compressed_resident=comp,
        deterministic=det,
        target_vram_ceiling_gib=vram_ceil,
        seed=seed,
    )
    raw_tk = getattr(args, "s2_top_k_logits", 64)
    if raw_tk == 0:
        eff_tk: int | None = None
    else:
        eff_tk = raw_tk
    s2 = Stage2Config(
        lr=float(getattr(args, "s2_lr", 5e-5)),
        aux_lr=float(getattr(args, "s2_aux_lr", 1e-5)),
        router_lr=r_lr,
        warmup_fraction=float(getattr(args, "s2_warmup_fraction", 0.10)),
        min_lr_ratio=float(getattr(args, "s2_min_lr_ratio", 0.10)),
        anchor_weight=float(getattr(args, "s2_anchor_weight", 1e-4)),
        steps=eff_s2_steps,
        micro_batch_size=int(getattr(args, "s2_micro_batch_size", 4)),
        grad_accum_steps=int(getattr(args, "s2_grad_accum_steps", 4)),
        eval_every=int(getattr(args, "s2_eval_every", 4)),
        top_k_logits=eff_tk,
        temperature=float(getattr(args, "s2_temperature", 1.0)),
        use_grad_checkpointing=not bool(getattr(args, "s2_no_grad_checkpointing", False)),
        offload_frozen_layers=not bool(getattr(args, "s2_no_offload_frozen_layers", False)),
        compressed_resident=comp,
        optimize_router=opt_router,
        optimize_embed_head_scales=bool(getattr(args, "s2_optimize_embed_head_scales", False)),
        target_vram_ceiling_gib=vram_ceil,
        deterministic=det,
        seed=seed,
    )
    corp = CorpusConfig(dataset=getattr(args, "dataset", None), seed=seed)
    return PVTuningConfig(
        stage1=s1,
        stage2=s2,
        corpus=corp,
        device=dev,
        max_layers=getattr(args, "max_layers", None),
        budget_seconds=getattr(args, "budget_seconds", None),
        target_vram_ceiling_gib=vram_ceil,
        deterministic=det,
        compressed_resident=comp,
        skip_stage1=bool(getattr(args, "skip_stage1", False)),
        seed=seed,
    )


def _cmd_tune_run(
    args: argparse.Namespace,
    *,
    hf_loader: HfDatasetLoader | None = None,
    runtime_loader: Any | None = None,
) -> int:
    check_discovery_approval(args, args.base_model, args.checkpoint)
    use_json = bool(getattr(args, "json", False))
    no_tui = bool(getattr(args, "no_tui", False)) or use_json
    corpus_arg = getattr(args, "corpus", None)
    dataset_arg = getattr(args, "dataset", None)
    if bool(corpus_arg) == bool(dataset_arg):
        raise CliUsageError("specify exactly one of --corpus FILE or --dataset pv-mix")

    try:
        cfg = _config_from_run_args(args)
    except (ValueError, TypeError) as exc:
        raise CliUsageError(str(exc)) from exc

    mode = str(getattr(args, "mode", "run"))
    out_dir = pathlib.Path(args.output).expanduser()

    raw_progress = getattr(args, "progress_jsonl", None)
    if raw_progress is not None and str(raw_progress).strip():
        from ..pv_tuning.shard_write import PVGuardError, assert_paths_disjoint

        prog_p = pathlib.Path(str(raw_progress).strip()).expanduser()
        try:
            for label, target in (
                ("--checkpoint", getattr(args, "checkpoint", None)),
                ("--base-model", getattr(args, "base_model", None)),
                ("--output", out_dir),
                ("--corpus", corpus_arg),
                ("--teacher-logits-cache", getattr(args, "teacher_logits_cache", None)),
            ):
                if target is not None and str(target).strip():
                    assert_paths_disjoint(
                        prog_p, pathlib.Path(target).expanduser(),
                        src_context="--progress-jsonl", dst_context=label,
                    )
        except PVGuardError as exc:
            raise CliUsageError(str(exc)) from exc
    from .._core.paths import assert_contained_file
    from .._core.target_coverage import check_routes
    manifest = assert_contained_file(pathlib.Path(args.checkpoint).expanduser(), "utq_config.json", "utq tune run")
    if manifest:
        check_routes(json.loads(manifest.read_text(encoding="utf-8")).get("tensors", {}), pv=True)
    progress_jsonl = resolve_progress_jsonl(args, "utq tune run(--progress-jsonl)")
    from ..pv_tuning.corpus import CorpusContaminationError, CorpusGuardError, build_pv_corpus
    from ..pv_tuning.runner import build_pv_plan, make_pv_horizon_tui
    from ..pv_tuning.shard_write import PVGuardError

    if mode == "stage1" and bool(getattr(args, "skip_stage1", False)):
        raise CliUsageError("Cannot combine --mode stage1 with --skip-stage1")
    if dataset_arg:
        eval_splits = _parse_eval_scrub_args(getattr(args, "eval_scrub", None))
        if not eval_splits:
            raise CliUsageError("--dataset pv-mix requires --eval-scrub <paths...> for fail-closed overlap scrubbing")
    else:
        eval_splits = []
    if dataset_arg and not getattr(args, "dry_run", False):
        auto_corpus = out_dir.parent / f".{out_dir.name}.pv_mix_corpus.jsonl"
        auto_man = auto_corpus.with_name(auto_corpus.name + ".manifest.json")
        _assert_no_path_collisions([
            ("--progress-jsonl", progress_jsonl),
            ("auto-corpus", auto_corpus),
            ("auto-manifest", auto_man),
            *((f"--eval-scrub[{n}]", p) for n, p in eval_splits),
        ])
        try:
            with make_pv_horizon_tui(
                mode="build-corpus", backend=cfg.device, no_tui=no_tui, quiet=use_json, progress_jsonl=progress_jsonl
            ) as ctui:
                build_pv_corpus(
                    dataset=dataset_arg,
                    eval_splits=eval_splits,
                    out_jsonl=auto_corpus,
                    target_docs=cfg.corpus.target_docs,
                    seed=cfg.seed,
                    hf_loader=hf_loader,
                    tui=ctui,
                )
        except (CorpusGuardError, CorpusContaminationError, ValueError) as exc:
            raise CliUsageError(str(exc)) from exc
        corpus_path: str | pathlib.Path = auto_corpus
    else:
        corpus_path = corpus_arg if corpus_arg is not None else f"dataset:{dataset_arg}"

    from .gdn_preflight import collect_gdn_preflight_warnings, emit_gdn_preflight_warnings

    gdn_warnings = collect_gdn_preflight_warnings(
        model_dir=args.base_model, is_cuda=(not str(cfg.device).startswith(("cpu", "mps")))
    )
    try:
        if getattr(args, "dry_run", False):
            plan = build_pv_plan(
                subcommand=mode, checkpoint=args.checkpoint, base_model=args.base_model,
                corpus=corpus_path, out_dir=out_dir, config=cfg,
                cal_docs=int(args.cal_docs), cal_len=int(args.cal_len),
                overwrite=bool(args.overwrite), dry_run=True,
                teacher_logits_cache=getattr(args, "teacher_logits_cache", None),
            )
            if gdn_warnings:
                plan["warnings"] = gdn_warnings
            if use_json:
                print(json.dumps(plan, indent=2))
            else:
                print(f"utq tune {mode} [dry-run]: {plan['checkpoint']} -> {plan['out_dir']} (device={cfg.device})")
                for w in gdn_warnings:
                    print(f"  Warning: {w}")
            return 0

        emit_gdn_preflight_warnings(gdn_warnings, quiet=use_json or bool(getattr(args, "quiet", False)))
        res = run_pv_pipeline(
            mode=mode, checkpoint=args.checkpoint, base_model=args.base_model,
            corpus=corpus_path, out_dir=out_dir, config=cfg,
            cal_docs=int(args.cal_docs), cal_len=int(args.cal_len),
            overwrite=bool(args.overwrite), trust_remote_code=bool(args.trust_remote_code),
            runtime_loader=runtime_loader,
            teacher_logits_cache=getattr(args, "teacher_logits_cache", None),
            no_tui=no_tui, quiet=use_json, progress_jsonl=progress_jsonl,
        )
    except (PVGuardError, ValueError) as exc:
        raise CliUsageError(str(exc)) from exc

    if use_json:
        print(json.dumps(res, indent=2))
    else:
        badge = style_pass("PASS") if res.get("verified") else style_fail("UNVERIFIED")
        print(f"utq tune {mode}: {badge} {res['out_dir']} ({res['layers_emitted']} layers, {res['elapsed_s']:.1f}s)")
    return 0


def _cmd_tune_build_corpus(
    args: argparse.Namespace,
    *,
    hf_loader: HfDatasetLoader | None = None,
) -> int:
    use_json = bool(getattr(args, "json", False))
    no_tui = bool(getattr(args, "no_tui", False)) or use_json
    from ..pv_tuning.corpus import CorpusContaminationError, CorpusGuardError, build_pv_corpus
    from ..pv_tuning.runner import make_pv_horizon_tui

    dataset_arg = getattr(args, "dataset", None)
    raw_sources = list(getattr(args, "source", None) or [])
    if bool(dataset_arg) == bool(raw_sources):
        raise CliUsageError("specify exactly one of --dataset pv-mix or repeatable --source domain=path")

    sources = [_parse_kv_spec(s, flag_name="--source") for s in raw_sources]
    eval_splits = _parse_eval_scrub_args(getattr(args, "eval_scrub", None))
    if not eval_splits:
        raise CliUsageError("at least one --eval-scrub path is required")

    progress_jsonl = resolve_progress_jsonl(args, "utq tune build-corpus(--progress-jsonl)")
    out_jsonl_p = pathlib.Path(args.output).expanduser()
    out_man_raw = getattr(args, "out_manifest", None)
    out_man_p = (
        pathlib.Path(out_man_raw).expanduser()
        if out_man_raw
        else out_jsonl_p.with_name(out_jsonl_p.name + ".manifest.json")
    )
    _assert_no_path_collisions([
        ("--output", out_jsonl_p),
        ("--out-manifest", out_man_p),
        ("--progress-jsonl", progress_jsonl),
        *((f"--source[{d}]", p) for d, p in sources),
        *((f"--eval-scrub[{n}]", p) for n, p in eval_splits),
    ])
    try:
        with make_pv_horizon_tui(
            mode="build-corpus", backend="cpu", no_tui=no_tui, quiet=use_json, progress_jsonl=progress_jsonl
        ) as tui:
            manifest = build_pv_corpus(
                sources=sources,
                eval_splits=eval_splits,
                out_jsonl=args.output,
                out_manifest=getattr(args, "out_manifest", None),
                dataset=dataset_arg,
                target_docs=int(args.target_docs),
                ngram_size=int(args.ngram_size),
                substring_chars=int(args.substring_chars),
                min_chars=int(args.min_chars),
                seed=int(args.seed),
                strict_balance=bool(getattr(args, "strict_balance", False)),
                strip_tool_boilerplate=not bool(getattr(args, "no_strip_tool_boilerplate", False)),
                hf_loader=hf_loader,
                tui=tui,
            )
    except (CorpusGuardError, CorpusContaminationError, ValueError) as exc:
        raise CliUsageError(str(exc)) from exc

    payload = {"ok": True, **manifest}
    if use_json:
        print(json.dumps(payload, indent=2))
    else:
        doms = ", ".join(f"{k}={v}" for k, v in manifest["domain_counts"].items())
        print(f"utq tune build-corpus: {style_pass('0-OVERLAP')} {manifest['total_docs']} docs ({doms}) -> {manifest['out_jsonl']}")
    return 0


def _cmd_tune_gate(args: argparse.Namespace) -> int:
    from ..pv_tuning.config import PVGateConfig
    from ..pv_tuning.gate import evaluate_pv_gate
    from ..pv_tuning.runner import make_pv_horizon_tui

    use_json = bool(getattr(args, "json", False))
    no_tui = bool(getattr(args, "no_tui", False)) or use_json
    try:
        cfg = PVGateConfig(
            min_rel_improvement=float(args.min_rel_improvement),
            expected_corpus_sha256=getattr(args, "expected_corpus_sha256", None),
            require_candidate_manifest=not bool(getattr(args, "allow_unbound", False)),
            ple_mode=getattr(args, "ple_mode", None),
        )
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc

    baseline_evals: dict[str, Any] = {"xood": args.baseline_xood}
    candidate_evals: dict[str, Any] = {"xood": args.candidate_xood}
    for key, b_attr, c_attr in (
        ("fast_core", "baseline_fast_core", "candidate_fast_core"),
        ("wt2", "baseline_wt2", "candidate_wt2"),
        ("dec20_panel", "baseline_dec20_panel", "candidate_dec20_panel"),
    ):
        bv, cv = getattr(args, b_attr, None), getattr(args, c_attr, None)
        if bv is not None:
            baseline_evals[key] = bv
        if cv is not None:
            candidate_evals[key] = cv

    progress_jsonl = resolve_progress_jsonl(args, "utq tune gate(--progress-jsonl)")
    out_json_raw = getattr(args, "out_json", None)
    out_p = pathlib.Path(out_json_raw).expanduser() if out_json_raw else None
    if out_p is not None:
        assert_safe_output_file(out_p, "utq tune gate(--output)")
    io_pairs: list[tuple[str, str | pathlib.Path | None]] = [
        ("--output", out_p),
        ("--progress-jsonl", progress_jsonl),
    ]
    in_pairs: list[tuple[str, str | pathlib.Path | None]] = [
        ("--corpus-manifest", args.corpus_manifest),
        ("--candidate-manifest", getattr(args, "candidate_manifest", None)),
        *((f"--baseline-{k}", v) for k, v in baseline_evals.items()),
        *((f"--candidate-{k}", v) for k, v in candidate_evals.items()),
    ]
    if out_p is not None and progress_jsonl is not None:
        _assert_no_path_collisions(io_pairs)
    for o_lbl, o_val in io_pairs:
        if o_val is None:
            continue
        o_norm = _resolve_norm_path(o_val)
        for i_lbl, i_val in in_pairs:
            if i_val is not None and _resolve_norm_path(i_val) == o_norm:
                raise CliUsageError(f"path collision between {o_lbl} and {i_lbl}: {o_norm}")
    with make_pv_horizon_tui(
        mode="gate", backend="eval", no_tui=no_tui, quiet=use_json, progress_jsonl=progress_jsonl
    ) as tui:
        tui.start_stage("gate", total=len(set(baseline_evals) | set(candidate_evals)), detail="evaluating splits")
        report = evaluate_pv_gate(
            corpus_manifest=args.corpus_manifest,
            baseline_evals=baseline_evals,
            candidate_evals=candidate_evals,
            config=cfg,
            candidate_manifest=getattr(args, "candidate_manifest", None),
            tui=tui,
        )
    payload = report.to_dict()
    if out_p is not None:
        write_json_atomic(out_p, payload)

    if use_json:
        print(json.dumps(payload, indent=2))
    else:
        badge = style_pass("PROMOTE") if report.passed else style_fail("REJECT")
        print(f"utq tune gate: {badge} (zero_overlap={report.zero_overlap_verified})")
        for sname, sres in report.splits.items():
            b_v, c_v = sres.get("baseline"), sres.get("candidate")
            st = style_pass("OK") if sres.get("passed") else style_fail("FAIL")
            if b_v is not None and c_v is not None:
                print(f"  {sname:<12} {st}  {b_v:.6f} -> {c_v:.6f} (delta={sres['delta']:+.6f})")
            else:
                print(f"  {sname:<12} {st}  {sres.get('reason')}")
        if not report.passed and report.reasons:
            for r in report.reasons:
                print(f"  reason: {r}", file=sys.stderr)
    return 0 if report.passed else 1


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
    return f"cuda:{gpus[0]}" if gpus else _resolve_device("auto")


def _validate_post_quant_pv_tune_args(
    args: argparse.Namespace, *, hessians_only: bool = False, no_finalize: bool = False,
) -> str | None:
    pv_tune = bool(getattr(args, "pv_tune", False))
    pv_corpus = getattr(args, "pv_corpus", None)
    pv_preset = getattr(args, "pv_preset", None)
    if not pv_tune:
        if pv_corpus is not None:
            raise CliUsageError("--pv-corpus requires --pv-tune")
        if pv_preset is not None:
            raise CliUsageError("--pv-preset requires --pv-tune")
        return None
    if hessians_only:
        raise CliUsageError("--pv-tune cannot be combined with --hessians-only")
    if no_finalize:
        raise CliUsageError("--pv-tune requires finalization and cannot be combined with --no-finalize")
    if not pv_corpus or not str(pv_corpus).strip():
        raise CliUsageError("--pv-tune requires explicit --pv-corpus FILE (built with `utq tune build-corpus`)")
    corp_p = pathlib.Path(str(pv_corpus).strip()).expanduser()
    if not corp_p.is_file():
        raise CliUsageError(f"--pv-corpus file not found: {corp_p}")
    raw_docs = getattr(args, "pv_docs", None)
    if raw_docs is not None and (isinstance(raw_docs, bool) or not isinstance(raw_docs, int) or raw_docs <= 0):
        raise CliUsageError(f"--pv-docs must be a positive integer, got {raw_docs!r}")
    raw_scope = getattr(args, "pv_discrete_scope", None)
    if raw_scope is not None:
        from ..pv_tuning.config import VALID_DISCRETE_SCOPES

        if str(raw_scope).strip().lower() not in VALID_DISCRETE_SCOPES:
            raise CliUsageError(
                f"unsupported --pv-discrete-scope {raw_scope!r}: expected one of {', '.join(sorted(VALID_DISCRETE_SCOPES))}"
            )
    raw_top = getattr(args, "pv_top_experts", None)
    if raw_top is not None and (isinstance(raw_top, bool) or not isinstance(raw_top, int) or raw_top <= 0):
        raise CliUsageError(f"--pv-top-experts must be a positive integer, got {raw_top!r}")
    return str(corp_p)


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
    from .convert_pv import run_gated_post_quant_pv_tune

    return run_gated_post_quant_pv_tune(
        args,
        model_dir=model_dir,
        out_dir=ckpt_dir,
        device=device,
        gpus=gpus,
        deterministic=deterministic,
        progress_jsonl=progress_jsonl,
        pv_runner_fn=run_pv_pipeline,
    )


__all__ = [
    "_cmd_tune_build_corpus",
    "_cmd_tune_gate",
    "_cmd_tune_run",
    "_maybe_run_post_quant_pv_tune",
    "_resolve_pv_device",
    "_validate_post_quant_pv_tune_args",
]
