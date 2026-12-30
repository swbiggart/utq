# SPDX-License-Identifier: Apache-2.0
"""Argparse subparser registration for `utq tune` (`run`, `build-corpus`, `gate`)."""
from __future__ import annotations

import argparse
from typing import Any

from .._cli_util import add_discovery_approval_args, add_debug_flag, add_tui_flags
from .cmd_tune import _cmd_tune_build_corpus, _cmd_tune_gate, _cmd_tune_run


def _add_tune_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("checkpoint", help="Source `utq.v1` checkpoint directory.")
    p.add_argument("--base-model", required=True, help="BF16 teacher base model directory or repo ID.")
    p.add_argument("-o", "--output", dest="output", required=True, help="Output UTQ checkpoint directory.")
    p.add_argument("--mode", choices=("run", "stage1", "stage2"), default="run", help="Tuning mode (default: run).")
    p.add_argument(
        "--pv-preset",
        choices=("fast", "balanced", "thorough"),
        default=None,
        help="PV-Tuning cycle/step preset: fast (1/8), balanced (2/16), or thorough (3/32).",
    )
    p.add_argument("--corpus", default=None, help="Path to eval-disjoint PV corpus JSONL.")
    p.add_argument(
        "--dataset",
        default=None,
        choices=("pv-mix",),
        help="Built-in multi-domain corpus preset ('pv-mix'; mutually exclusive with --corpus).",
    )
    p.add_argument(
        "--eval-scrub",
        action="append",
        nargs="+",
        default=None,
        help="Eval split path(s) (`path` or `name=path`) to scrub against when using --dataset pv-mix.",
    )
    p.add_argument("--device", default="auto", help="Compute device (e.g. 'auto', 'cuda:0', 'cpu').")
    p.add_argument("--max-docs", dest="cal_docs", type=int, default=256, help="Number of corpus documents to sample (default: 256).")
    p.add_argument("--tokens-per-doc", dest="cal_len", type=int, default=1024, help="Token sequence length per document (default: 1024).")
    p.add_argument("--max-layers", type=int, default=None, help="Optional cap on number of decoder layers to tune.")
    p.add_argument(
        "--budget-seconds",
        type=float,
        default=None,
        help="Optional recorded advisory wall-clock metadata in seconds (not enforced as a timeout).",
    )
    p.add_argument("--target-vram-ceiling-gib", type=float, default=60.0, help="Advisory VRAM ceiling <= 60 GiB.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    add_discovery_approval_args(p)
    p.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to HF loader.")
    p.add_argument("--overwrite", action="store_true", help="Allow atomic overwrite of non-empty output directory.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and guards without running (pass --json for JSON plan).",
    )
    p.add_argument("--skip-stage1", action="store_true", help="Skip Stage-1 block PV and run Stage-2 E2E KL only.")
    p.add_argument("--optimize-router", action="store_true", help="Opt-in to unfreezing BF16 MoE router weights (default: frozen).")

    # Stage 1 knobs
    p.add_argument("--s1-lr", type=float, default=1e-4, help="Stage-1 continuous AdamW learning rate (default: 1e-4).")
    p.add_argument("--s1-anchor-weight", type=float, default=1e-4, help="Stage-1 L2 anchor penalty toward initial params.")
    p.add_argument("--s1-max-rkl-ratio", type=float, default=1.02, help="Max Stage-1 router KL regression ratio before rollback.")
    p.add_argument("--s1-continuous-steps", type=int, default=8, help="Stage-1 continuous AdamW steps per phase.")
    p.add_argument(
        "--s1-pv-cycles", type=int, default=None,
        help="Stage-1 interleaved discrete PV cycles per layer (overrides --pv-preset; default: 2).",
    )
    p.add_argument("--s1-discrete-eta", type=float, default=0.05, help="Stage-1 RMS-scaled discrete step eta.")
    p.add_argument("--s1-routing-kl-weight", type=float, default=0.1, help="Weight on MoE router KL loss in Stage-1.")
    p.add_argument("--s1-micro-batch", type=int, default=4, help="Stage-1 micro-batch size (default: 4).")
    p.add_argument(
        "--discrete-scope",
        default="dense_shared",
        choices=("dense_shared", "top_experts", "all"),
        help="Scope of discrete PV trellis updates (default: dense_shared).",
    )
    p.add_argument("--top-k-experts", type=int, default=16, help="Top-K experts per layer for top_experts scope.")
    p.add_argument(
        "--expert-rank-metric",
        default="grad_norm",
        choices=("grad_norm", "activation_energy"),
        help="Metric used to rank experts for top_experts scope.",
    )
    p.add_argument(
        "--layer-error-weighted",
        dest="layer_error_weighted",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Weight top_experts Viterbi budgets by per-layer validation MSE (default: enabled).",
    )
    p.add_argument("--no-lazy-layers", action="store_true", help="Disable lazy per-layer teacher streaming.")

    # Stage 2 knobs
    p.add_argument("--s2-lr", type=float, default=5e-5, help="Stage-2 E2E KL learning rate for projection scales (default: 5e-5).")
    p.add_argument("--s2-aux-lr", type=float, default=1e-5, help="Stage-2 LR for RMSNorm/embed/lm_head scales (default: 1e-5).")
    p.add_argument("--s2-router-lr", type=float, default=1e-6, help="Stage-2 LR for opt-in router weights (default: 1e-6).")
    p.add_argument("--s2-warmup-fraction", type=float, default=0.10, help="Stage-2 linear warmup fraction (default: 0.10).")
    p.add_argument("--s2-min-lr-ratio", type=float, default=0.10, help="Stage-2 cosine decay min LR ratio (default: 0.10).")
    p.add_argument("--s2-anchor-weight", type=float, default=1e-4, help="Stage-2 L2 anchor penalty toward initial params.")
    p.add_argument(
        "--s2-steps", type=int, default=None,
        help="Stage-2 optimization steps (overrides --pv-preset; default: 16).",
    )
    p.add_argument("--s2-micro-batch-size", type=int, default=4, help="Stage-2 micro-batch size (default: 4).")
    p.add_argument("--s2-grad-accum-steps", type=int, default=4, help="Stage-2 gradient accumulation steps (default: 4).")
    p.add_argument("--s2-eval-every", type=int, default=4, help="Stage-2 validation KL checkpoint interval.")
    p.add_argument("--s2-top-k-logits", type=int, default=64, help="Top-K vocab KL (default: 64; 0 for full-vocab fp16 cached logits on small models, guarded by 4 GiB cap).")
    p.add_argument("--s2-temperature", type=float, default=1.0, help="Logit distillation temperature.")
    p.add_argument("--s2-optimize-embed-head-scales", action="store_true", help="Also tune embed/lm_head row scales.")
    p.add_argument("--s2-no-grad-checkpointing", action="store_true", help="Disable gradient checkpointing.")
    p.add_argument("--s2-no-offload-frozen-layers", action="store_true", help="Disable frozen-layer CPU offload.")
    p.add_argument(
        "--teacher-logits-cache",
        default=None,
        help="Optional path to save/reuse cached Stage-2 teacher top-K logits across runs.",
    )
    p.add_argument(
        "--compressed-resident",
        dest="compressed_resident",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep compressed utq.v1 trellis resident on GPU during Stage-1/2 (default: enabled).",
    )
    p.add_argument("--deterministic", action="store_true", help="Enable deterministic PyTorch algorithms and fixed seeds.")
    add_tui_flags(p)
    p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    add_debug_flag(p)
    p.set_defaults(func=_cmd_tune_run)


def _add_tune_build_corpus_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--dataset",
        default=None,
        choices=("pv-mix",),
        help="Built-in 5-domain open HF corpus preset ('pv-mix').",
    )
    p.add_argument(
        "--source",
        action="append",
        default=[],
        help="Domain source as 'domain=path_or_hf_spec' (repeatable; mutually exclusive with --dataset).",
    )
    p.add_argument(
        "--eval-scrub",
        "--eval-split",
        dest="eval_scrub",
        action="append",
        nargs="+",
        required=True,
        help="Eval split path(s) (`path` or `name=path`) to scrub against fail-closed.",
    )
    p.add_argument("-o", "--output", "--out-jsonl", dest="output", required=True, help="Output JSONL path.")
    p.add_argument(
        "--out-manifest",
        default=None,
        help="Optional provenance manifest JSON path (default: <output>.manifest.json).",
    )
    p.add_argument("--target-docs", type=int, default=4000, help="Target document count (default: 4000).")
    p.add_argument("--ngram-size", type=int, default=12, help="Normalized token N-gram overlap window (default: 12).")
    p.add_argument("--substring-chars", type=int, default=64, help="Normalized substring overlap length (default: 64).")
    p.add_argument("--min-chars", type=int, default=16, help="Minimum normalized document length (default: 16).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed (default: 42).")
    p.add_argument("--strict-balance", action="store_true", help="Fail if fewer than --target-docs clean docs exist.")
    p.add_argument(
        "--no-strip-tool-boilerplate",
        action="store_true",
        help="Disable boilerplate-aware Qwen/ChatML tool-call framing strip during overlap fingerprinting.",
    )
    add_tui_flags(p)
    p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    add_debug_flag(p)
    p.set_defaults(func=_cmd_tune_build_corpus)


def _add_tune_gate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--corpus-manifest", required=True, help="PV corpus provenance manifest JSON (`zero_overlap: true`).")
    p.add_argument("--baseline-xood", required=True, help="Baseline blind `xood` eval JSON.")
    p.add_argument("--candidate-xood", required=True, help="Candidate blind `xood` eval JSON.")
    p.add_argument("--baseline-fast-core", default=None, help="Baseline `fast_core` eval JSON (required for 3-way gate).")
    p.add_argument("--candidate-fast-core", default=None, help="Candidate `fast_core` eval JSON (required for 3-way gate).")
    p.add_argument("--baseline-wt2", default=None, help="Baseline `wt2` eval JSON (required for 3-way gate).")
    p.add_argument("--candidate-wt2", default=None, help="Candidate `wt2` eval JSON (required for 3-way gate).")
    p.add_argument("--baseline-dec20-panel", default=None, help="Optional baseline `dec20_panel` eval JSON.")
    p.add_argument("--candidate-dec20-panel", default=None, help="Optional candidate `dec20_panel` eval JSON.")
    p.add_argument(
        "--min-rel-improvement",
        type=float,
        default=0.0,
        help="Minimum relative KL reduction in [0.0, 1.0) (default: 0.0 => strict '<').",
    )
    p.add_argument("--expected-corpus-sha256", default=None, help="Optional expected 64-hex corpus SHA-256.")
    p.add_argument("--candidate-manifest", default=None, help="Candidate pv_tuning_manifest.json binding corpus_sha256 (required unless --allow-unbound).")
    p.add_argument("--allow-unbound", action="store_true", help="Allow evaluating gate without --candidate-manifest corpus_sha256 binding.")
    p.add_argument("--ple-mode", default=None, help="Optional PLE mode key when reading bundled eval JSONs.")
    p.add_argument(
        "-o", "--output", "--output-json", dest="out_json", default=None,
        metavar="FILE", help="Optional path to write JSON gate report.",
    )
    add_tui_flags(p)
    p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    add_debug_flag(p)
    p.set_defaults(func=_cmd_tune_gate)


def register_tune_parser(sub: argparse._SubParsersAction[Any]) -> None:
    """Register `utq tune` (`run`, `build-corpus`, `gate`) subcommands."""
    s_tune = sub.add_parser(
        "tune",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Hybrid `utq.v1` PV-Tuning (Stage-1 block PV, Stage-2 E2E KL polish, corpus builder, 3-way gate).",
        epilog=(
            "Examples:\n"
            "  utq tune build-corpus --dataset pv-mix --eval-scrub xood.jsonl fast_core.jsonl wt2.jsonl -o pv_corpus.jsonl\n"
            "  utq tune run ./model-utq --base-model ./model-bf16 -o ./model-utq-pv --corpus pv_corpus.jsonl\n"
            "  utq tune gate --corpus-manifest pv_corpus.jsonl.manifest.json "
            "--candidate-manifest ./model-utq-pv/pv_tuning_manifest.json "
            "--baseline-xood b_xood.json --candidate-xood c_xood.json "
            "--baseline-fast-core b_fc.json --candidate-fast-core c_fc.json "
            "--baseline-wt2 b_wt2.json --candidate-wt2 c_wt2.json"
        ),
    )
    add_debug_flag(s_tune)
    tsub = s_tune.add_subparsers(
        dest="tune_cmd",
        required=True,
        metavar="ACTION",
        help="PV-Tuning action (run, build-corpus, gate)",
    )
    p_run = tsub.add_parser(
        "run",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Run Hybrid Stage-1 + Stage-2 PV-Tuning.",
        epilog=(
            "Examples:\n"
            "  utq tune run ./model-utq --base-model ./model -o ./out --corpus pv.jsonl "
            "--trust-remote-code --discovery-report signed.json --discovery-key-file ./operator.key\n"
            "  utq tune run ./model-utq --base-model ./model-bf16 -o ./out --corpus pv.jsonl --pv-preset balanced\n"
            "  utq tune run ./model-utq --base-model ./model-bf16 -o ./out --corpus pv.jsonl --dry-run --json"
        ),
    )
    _add_tune_run_args(p_run)

    p_corp = tsub.add_parser(
        "build-corpus",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Build a deterministic eval-disjoint multi-domain PV-Tuning corpus JSONL.",
        epilog=(
            "Examples:\n"
            "  utq tune build-corpus --dataset pv-mix --eval-scrub xood.jsonl fast_core.jsonl wt2.jsonl -o pv.jsonl\n"
            "  utq tune build-corpus --source code=./code.jsonl --eval-scrub xood.jsonl -o pv_local.jsonl"
        ),
    )
    _add_tune_build_corpus_args(p_corp)

    p_gate = tsub.add_parser(
        "gate",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Evaluate the fail-closed 3-way anti-overfitting PV-Tuning promotion gate.",
        epilog=(
            "Examples:\n"
            "  utq tune gate --corpus-manifest pv.jsonl.manifest.json "
            "--candidate-manifest ./out/pv_tuning_manifest.json "
            "--baseline-xood b_xood.json --candidate-xood c_xood.json "
            "--baseline-fast-core b_fc.json --candidate-fast-core c_fc.json "
            "--baseline-wt2 b_wt2.json --candidate-wt2 c_wt2.json -o ./gate.json"
        ),
    )
    _add_tune_gate_args(p_gate)


def add_pv_tune_flags(parser: argparse.ArgumentParser) -> None:
    """Attach optional post-quantization `--pv-tune` flags to `utq quantize` / `utq calibrate`."""
    grp = parser.add_argument_group("PV-Tuning (optional)")
    grp.add_argument("--pv-tune", action="store_true", default=False, help="Run post-quantization Hybrid PV-Tuning.")
    grp.add_argument("--pv-corpus", default=None, metavar="FILE", help="Eval-disjoint PV corpus JSONL for --pv-tune.")
    grp.add_argument(
        "--pv-preset",
        choices=("fast", "balanced", "thorough"),
        default=None,
        help="PV-Tuning preset for --pv-tune: fast (1/8), balanced (2/16), or thorough (3/32) (default: thorough for max, else balanced).",
    )
    grp.add_argument(
        "--pv-docs",
        type=int,
        default=None,
        metavar="N",
        help="Documents for PV-Tuning (default: 256, independent of --max-docs).",
    )
    grp.add_argument(
        "--pv-discrete-scope",
        choices=("dense_shared", "top_experts", "all"),
        default=None,
        help="Discrete refinement scope for PV-Tuning (default: dense_shared).",
    )
    grp.add_argument(
        "--pv-top-experts",
        type=int,
        default=None,
        metavar="K",
        help="Top-K experts per layer when --pv-discrete-scope top_experts is set.",
    )
    grp.add_argument(
        "--keep-pre-pv",
        action="store_true",
        default=False,
        help="Require sibling .pre-pv destination to be unused before encoding (pre-PV baseline is preserved by default when PV wins).",
    )
    grp.add_argument(
        "--pv-skip-gate",
        action="store_true",
        default=False,
        help="Skip inline PV promotion gate and promote PV output unconditionally.",
    )


__all__ = ["add_pv_tune_flags", "register_tune_parser"]
