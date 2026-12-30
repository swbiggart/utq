# SPDX-License-Identifier: Apache-2.0
"""CLI registration and command handlers for `utq eval` and `utq compare` (stdlib-only)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
from typing import Any

from .._cli_util import (
    add_discovery_approval_args, check_discovery_approval,
    CliUsageError,
    add_debug_flag,
    add_tui_flags,
    normalize_torch_device,
    resolve_progress_jsonl,
    resolve_single_value,
    validate_explicit_local_path,
)
from .._core.encode_tui import EncodeProgressTUI, StageSpec
from .._core.paths import write_json_atomic
from .constants import (
    DEFAULT_BOOTSTRAP,
    DEFAULT_CONFIDENT_THRESHOLD,
    DEFAULT_MIN_DOCS,
    DEFAULT_SEED,
    _METRIC_SPECS,
)
from .footprint import _write_text_atomic
from .harness import evaluate_utq_checkpoint
from .ppl import compare_reports
from .report import (
    render_comparison_markdown,
    render_comparison_summary,
    render_eval_markdown,
    render_eval_summary,
)


def _resolve_model_arg(args: argparse.Namespace) -> str:
    val = resolve_single_value(
        ("MODEL", getattr(args, "model_pos", None)),
        ("--model", getattr(args, "model", None)),
        required=True,
        missing_message="specify a UTQ checkpoint via MODEL or -m/--model",
    )
    return str(val)


def _cmd_eval(args: argparse.Namespace) -> int:
    model_spec = _resolve_model_arg(args)
    check_discovery_approval(args, args.teacher or model_spec, model_spec)
    label = getattr(args, "label", None)
    out_json = getattr(args, "output_json", None)
    out_md = getattr(args, "output_md", None)
    if out_json and out_md and pathlib.Path(out_json).resolve() == pathlib.Path(out_md).resolve():
        both = pathlib.Path(out_json).resolve()
        raise CliUsageError(f"--output-json and --output-md must be distinct paths (both resolve to {both})")
    enable_thinking = getattr(args, "thinking", None)
    device = normalize_torch_device(args.device, "--device")
    assert device is not None
    teacher_device = normalize_torch_device(args.teacher_device, "--teacher-device")

    if args.max_sequence_length <= 0:
        raise CliUsageError(f"--max-sequence-length must be > 0, got {args.max_sequence_length}")
    if args.wikitext_len <= 0:
        raise CliUsageError(f"--wikitext-len must be > 0, got {args.wikitext_len}")
    if args.max_docs is not None and args.max_docs <= 0:
        raise CliUsageError(f"--max-docs must be > 0, got {args.max_docs}")
    if args.bootstrap <= 0:
        raise CliUsageError(f"--bootstrap must be > 0, got {args.bootstrap}")
    if not (0.0 < float(args.confident_threshold) <= 1.0):
        raise CliUsageError(f"--confident-threshold must be in (0, 1], got {args.confident_threshold}")

    for req_pkg in ("torch", "transformers", "safetensors"):
        if importlib.util.find_spec(req_pkg) is None:
            raise ModuleNotFoundError(f"No module named {req_pkg!r}", name=req_pkg)

    validate_explicit_local_path(model_spec, "model path")
    validate_explicit_local_path(args.teacher, "--teacher path")
    progress_jsonl = resolve_progress_jsonl(args, "utq eval(--progress-jsonl)")
    no_tui = bool(getattr(args, "no_tui", False)) or bool(args.json)

    with EncodeProgressTUI(
        title=f"utq eval · {pathlib.Path(model_spec).name}",
        subtitle=label or "",
        backend=device,
        stages=[StageSpec("eval", "Evaluate", total=0, unit="")],
        no_tui=no_tui,
        quiet=bool(args.json),
        progress_jsonl=progress_jsonl,
    ) as tui:
        tui.start_stage("eval", detail=model_spec)
        report = evaluate_utq_checkpoint(
            model_spec=model_spec,
            teacher_spec=args.teacher,
            teacher_revision=args.teacher_revision,
            teacher_cache_dir=pathlib.Path(args.teacher_cache) if args.teacher_cache else None,
            wikitext_path=pathlib.Path(args.wikitext) if args.wikitext else None,
            panel_path=pathlib.Path(args.panel) if args.panel else None,
            arm_name=label,
            device=device,
            teacher_device=teacher_device,
            max_len=args.max_sequence_length,
            wikitext_n_ctx=args.wikitext_len,
            max_docs=args.max_docs,
            enable_thinking=enable_thinking,
            add_bos=args.add_bos,
            allow_fallback_chat_template=args.allow_fallback_chat_template,
            confident_threshold=args.confident_threshold,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            fp32_lm_head=not args.no_fp32_lm_head,
            allow_materialized=args.allow_materialized,
            trust_remote_code=args.trust_remote_code,
        )
        tui.finish_stage("eval", ok=True)

    saved: list[str] = []
    if out_json:
        write_json_atomic(pathlib.Path(out_json), report)
        saved.append(str(out_json))
    if out_md:
        md_text = render_eval_markdown(report)
        _write_text_atomic(pathlib.Path(out_md), md_text)
        saved.append(str(out_md))

    if args.json:
        compact = {k: v for k, v in report.items() if k not in ("doc_stats", "schema")}
        compact["schema_version"] = "utq.eval_summary.v1"
        compact["doc_stats_omitted"] = True
        if isinstance(compact.get("tracks"), dict):
            compact["tracks"] = {
                tk: {k2: v2 for k2, v2 in tv.items() if k2 != "doc_stats"}
                for tk, tv in compact["tracks"].items()
            }
        print(json.dumps(compact, indent=2))
    else:
        print(render_eval_summary(report, saved_paths=saved), end="")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    report_a = getattr(args, "report_a_pos", None)
    report_b = getattr(args, "report_b_pos", None)
    if not report_a or not report_b:
        raise CliUsageError("specify two evaluation reports: utq compare REPORT_A REPORT_B")
    out_json = getattr(args, "output_json", None)
    out_md = getattr(args, "output_md", None)
    if out_json and out_md and pathlib.Path(out_json).resolve() == pathlib.Path(out_md).resolve():
        both = pathlib.Path(out_json).resolve()
        raise CliUsageError(f"--output-json and --output-md must be distinct paths (both resolve to {both})")
    if args.bootstrap <= 0:
        raise CliUsageError(f"--bootstrap must be > 0, got {args.bootstrap}")
    if args.min_docs <= 0:
        raise CliUsageError(f"--min-docs must be > 0, got {args.min_docs}")

    path_a = pathlib.Path(report_a)
    path_b = pathlib.Path(report_b)
    if not path_a.is_file():
        raise CliUsageError(f"report file does not exist: {path_a}")
    if not path_b.is_file():
        raise CliUsageError(f"report file does not exist: {path_b}")
    progress_jsonl = resolve_progress_jsonl(args, "utq compare(--progress-jsonl)")
    no_tui = bool(getattr(args, "no_tui", False)) or bool(args.json)
    rep_a = json.loads(path_a.read_text(encoding="utf-8"))
    rep_b = json.loads(path_b.read_text(encoding="utf-8"))
    with EncodeProgressTUI(
        title="utq compare",
        subtitle=f"{path_a.name} vs {path_b.name}",
        backend="cpu",
        stages=[StageSpec("compare", "Bootstrap CI", total=0, unit="")],
        no_tui=no_tui,
        quiet=bool(args.json),
        progress_jsonl=progress_jsonl,
    ) as tui:
        tui.start_stage("compare", detail=str(args.metric))
        cmp_res = compare_reports(
            rep_a,
            rep_b,
            metric=args.metric,
            track=args.track,
            by_domain=not args.no_by_domain,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            min_docs=args.min_docs,
            allow_panel_mismatch=args.allow_panel_mismatch,
            allow_vision_mismatch=getattr(args, "allow_vision_mismatch", False),
            allow_teacher_mismatch=getattr(args, "allow_teacher_mismatch", False),
        )
        tui.finish_stage("compare", ok=True)
    saved: list[str] = []
    if out_json:
        write_json_atomic(pathlib.Path(out_json), cmp_res)
        saved.append(str(out_json))
    if out_md:
        md_text = render_comparison_markdown(cmp_res)
        _write_text_atomic(pathlib.Path(out_md), md_text)
        saved.append(str(out_md))

    if args.json:
        print(json.dumps(cmp_res, indent=2))
    else:
        print(render_comparison_summary(cmp_res, saved_paths=saved), end="")
    return 0


def register_cli(subparsers: Any) -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Register `utq eval` and `utq compare` onto the unified UTQ CLI parser."""
    s_eval = subparsers.add_parser(
        "eval",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Evaluate a complete utq.v1 checkpoint against a BF16 teacher using unclamped FP64 "
            "Forward/Reverse KL, Top-1/Top-5 agreement, confident-flip rate, and Delta PPL."
        ),
        epilog=(
            "Examples:\n"
            "  utq eval ./model-utq --teacher ./model --wikitext wiki.test.raw "
            "--trust-remote-code --discovery-report signed.json --discovery-key-file ./operator.key\n"
            "  utq eval ./model-utq --teacher ./model-bf16 --wikitext wiki.test.raw --output-json eval.json\n"
            "  utq eval ./model-utq --teacher-cache ./tcache --panel panel.jsonl --label 2.5bpw --output-json a.json"
        ),
    )
    s_eval.add_argument(
        "model_pos",
        nargs="?",
        default=None,
        metavar="MODEL",
        help="UTQ checkpoint directory or Hugging Face repo ID",
    )
    s_eval.add_argument(
        "-m",
        "--model",
        default=None,
        help="UTQ checkpoint directory or repo ID (alternative to positional MODEL)",
    )
    s_eval.add_argument(
        "--teacher",
        default=None,
        help="Reference BF16 teacher directory or repo ID (required unless --teacher-cache exists)",
    )
    s_eval.add_argument(
        "--teacher-revision",
        default=None,
        help="Pinned Hugging Face revision or commit SHA for --teacher",
    )
    s_eval.add_argument(
        "--teacher-cache",
        default=None,
        metavar="DIR",
        help="Directory to load or persist compact FP32 teacher hidden-state cache",
    )
    s_eval.add_argument(
        "--wikitext",
        default=None,
        metavar="FILE",
        help="Raw WikiText-2 text file for WikiText-2 strided KL and perplexity evaluation",
    )
    s_eval.add_argument(
        "--panel",
        default=None,
        metavar="FILE",
        help="Multi-domain JSONL prompt panel ({doc_id, domain, messages}) for Multi-Domain evaluation",
    )
    s_eval.add_argument(
        "--label",
        dest="label",
        default=None,
        help="Display label for this model in the evaluation report",
    )
    s_eval.add_argument(
        "--device",
        default="cuda:0",
        help="PyTorch device for student and FP64 KL (e.g. 0, cuda:0, cpu; default: cuda:0)",
    )
    s_eval.add_argument(
        "--teacher-device",
        default=None,
        help="Device for BF16 teacher capture (default: --device; freed before student load)",
    )
    s_eval.add_argument(
        "--output-json",
        dest="output_json",
        default=None,
        metavar="FILE",
        help="Write full reproducible JSON report including per-document stats (required by 'utq compare')",
    )
    s_eval.add_argument(
        "--output-md",
        dest="output_md",
        default=None,
        metavar="FILE",
        help="Write Markdown evaluation report to FILE",
    )
    s_eval.add_argument(
        "--json",
        action="store_true",
        help="Print compact utq.eval_summary.v1 JSON to stdout (omits per-document stats; use --output-json for 'utq compare')",
    )

    ev_adv = s_eval.add_argument_group("Advanced options")
    ev_adv.add_argument(
        "--max-sequence-length",
        dest="max_sequence_length",
        type=int,
        default=4096,
        help="Maximum sequence length in tokens for --panel conversations (default: 4096)",
    )
    ev_adv.add_argument(
        "--wikitext-len",
        type=int,
        default=512,
        help="Chunk length in tokens for --wikitext (default: 512)",
    )
    ev_adv.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Cap on chunks/documents evaluated per track (default: all)",
    )
    ev_adv.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable reasoning/thinking mode in tokenizer.apply_chat_template when supported",
    )
    ev_adv.add_argument(
        "--add-bos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override leading BOS insertion on --wikitext chunks (default: tokenizer setting)",
    )
    ev_adv.add_argument(
        "--allow-fallback-chat-template",
        action="store_true",
        help="Use ChatML fallback formatting if the tokenizer defines no chat_template",
    )
    ev_adv.add_argument(
        "--confident-threshold",
        type=float,
        default=DEFAULT_CONFIDENT_THRESHOLD,
        help="Teacher top-1 probability threshold for confident-flip rate (default: 0.90)",
    )
    ev_adv.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP,
        help="Document bootstrap replicates for 95%% CIs (default: 10000)",
    )
    ev_adv.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic RNG seed for bootstrap CIs (default: 20261215)",
    )
    ev_adv.add_argument(
        "--no-fp32-lm-head",
        action="store_true",
        help="Disable symmetric FP32 lm_head logit parity hook (enabled by default)",
    )
    ev_adv.add_argument(
        "--allow-materialized",
        action="store_true",
        help="Allow PyTorch materialized fallback on CUDA if libutq_cuda_runtime.so is unavailable",
    )
    add_discovery_approval_args(ev_adv)
    ev_adv.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow executing custom modeling/tokenizer Python modules from the checkpoint",
    )
    add_tui_flags(s_eval)
    add_debug_flag(s_eval)
    s_eval.set_defaults(func=_cmd_eval)

    s_cmp = subparsers.add_parser(
        "compare",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Compare two utq.eval_report.v1 JSON reports (produced by 'utq eval --output-json') "
            "using deterministic paired-document bootstrap confidence intervals (stdlib-only)."
        ),
        epilog=(
            "Examples:\n"
            "  utq compare eval_a.json eval_b.json\n"
            "  utq compare eval_a.json eval_b.json --allow-vision-mismatch\n"
            "  utq compare eval_a.json eval_b.json --metric top1 --output-md compare.md"
        ),
    )
    s_cmp.add_argument(
        "report_a_pos",
        nargs="?",
        default=None,
        metavar="REPORT_A",
        help="Path to first utq.eval_report.v1 JSON report",
    )
    s_cmp.add_argument(
        "report_b_pos",
        nargs="?",
        default=None,
        metavar="REPORT_B",
        help="Path to second utq.eval_report.v1 JSON report",
    )
    s_cmp.add_argument(
        "--metric",
        choices=sorted(_METRIC_SPECS.keys()),
        default="forward_kl",
        help="Primary paired comparison metric (default: forward_kl)",
    )
    s_cmp.add_argument(
        "--track",
        default=None,
        help="Track name selector for multi-track reports (default: all shared tracks)",
    )
    s_cmp.add_argument(
        "--no-by-domain",
        action="store_true",
        help="Skip per-domain paired bootstrap breakdown",
    )
    s_cmp.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP,
        help="Bootstrap replicates (default: 10000)",
    )
    s_cmp.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic RNG seed (default: 20261215)",
    )
    s_cmp.add_argument(
        "--min-docs",
        type=int,
        default=DEFAULT_MIN_DOCS,
        help="Minimum paired documents required before reporting separation (default: 10)",
    )
    s_cmp.add_argument(
        "--allow-panel-mismatch",
        action="store_true",
        help="Allow comparing reports with missing or differing panel_sha256 digests",
    )
    s_cmp.add_argument(
        "--allow-vision-mismatch", action="store_true",
        help="Compare text-only metrics across different vision precisions without relaxing teacher checks",
    )
    s_cmp.add_argument(
        "--allow-teacher-mismatch",
        action="store_true",
        help="Allow comparing reports with differing teacher identity, PLE or vision precision",
    )
    s_cmp.add_argument(
        "--output-json",
        dest="output_json",
        default=None,
        metavar="FILE",
        help="Write structured comparison JSON to FILE",
    )
    s_cmp.add_argument(
        "--output-md",
        dest="output_md",
        default=None,
        metavar="FILE",
        help="Write Markdown comparison table to FILE",
    )
    s_cmp.add_argument(
        "--json",
        action="store_true",
        help="Print comparison JSON to stdout",
    )
    add_tui_flags(s_cmp)
    add_debug_flag(s_cmp)
    s_cmp.set_defaults(func=_cmd_compare)
    return s_eval, s_cmp


__all__ = [
    "_cmd_compare",
    "_cmd_eval",
    "_resolve_model_arg",
    "register_cli",
]
