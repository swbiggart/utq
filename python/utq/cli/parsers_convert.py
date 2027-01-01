# SPDX-License-Identifier: Apache-2.0
"""Argparse subparser builder for the single-command `utq convert` pipeline (stdlib-only)."""
from __future__ import annotations

import argparse
from typing import Any

from .._cli_util import add_discovery_approval_args, add_debug_flag, add_tui_flags, add_vram_budget_flags
from ..vision.cli_hooks import add_vision_option
from .cmd_convert import _cmd_convert
from .common import add_disk_stream_args
from .parsers_tune import add_pv_tune_flags


def register_convert_parser(sub: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register the end-to-end `utq convert` subparser."""
    p = sub.add_parser(
        "convert",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Convert a BF16 Hugging Face checkpoint into a verified utq.v1 checkpoint in one command "
            "(plan -> calibrate -> quantize -> finalize -> verify -> optional PV-Tuning -> optional evaluation)."
        ),
        epilog=(
            "Examples:\n"
            "  utq convert ./model -b 4 -o ./out --dry-run "
            "--trust-remote-code --discovery-report signed.json --discovery-key-file ./operator.key\n"
            "  utq convert ./source -b 4 -o ./out --stream-from-disk "
            "--activation-dir ./scratch --activation-cap-gib 128 --cal-len 2048\n"
            "  utq convert ./vlm -o ./vlm-utq -b 3 --vision-bpw 4 --hessian-dir ./hessians\n"
            "  utq convert org/Model -o ./tiers --tiers 12,16,24 --shard-pool ./pool --dry-run --encode-mweights-s 20\n"
            "  utq convert ./model-fp8 -o ./overlay -b 4 --source-format fp8 --hessian-dir ./h --low-disk\n"
            "  utq convert ./model-bf16 -o ./model-utq -b 4 --corpus chat.jsonl --chat-template on\n"
            "  utq convert ./model-bf16 -o ./model-utq --plan plan.toml --dry-run\n"
            "  utq convert ./model-bf16 -o ./model-utq -b 4 --eval --eval-panel ./panel.jsonl\n"
            "  utq convert ./model-bf16 -o ./model-utq -b 4 --exclude-proj self_attn.qkv_proj,mlp.gate_up_proj\n"
            "  utq convert ./model-bf16 -o ./model-utq --target-gib 16\n"
            "  utq convert ./model-bf16 -o ./model-utq --device-memory-gib 16 --max-model-len 16384 --dry-run\n"
            "  utq convert ./model-bf16 -o ./model-utq-16g --device-memory-gib 16 --preset quality "
            "--ple-quant int8_gs64 --passthrough-quant int8_gs64 --mtp-quant nf4_gs64"
        ),
    )
    p.add_argument("model_pos", nargs="?", default=None, metavar="MODEL", help="Source directory or Hub repo ID")
    p.add_argument("-m", "--model-dir", dest="model_dir", default=None, metavar="DIR",
                   help="Source checkpoint directory (alternative to positional MODEL)")
    p.add_argument("-o", "--output", dest="output", default=None, metavar="DIR",
                   help="Output directory for finalized utq.v1 checkpoint (required)")

    bgrp = p.add_mutually_exclusive_group(required=True)
    bgrp.add_argument("--tiers", metavar="GIB,...", help="Share Hessians and a shard pool across target GiB budgets")
    p.add_argument("--source-format", choices=("auto", "fp8", "mxfp4"), default="auto",
                   help="Require selected native compressed weights and dequantize on read (offline encoder)")
    p.add_argument("--encode-mweights-s", type=float, default=20.0,
                   help="Assumed million weights per second per GPU for estimates (default: 20)")
    bgrp.add_argument("-b", "--bpw", dest="bpw", default=None, metavar="SPEC",
                      help="Uniform half-bit bpw (1.0-8.0) or layer range map (e.g. 0-3:3.5,4-39:2.5)")
    bgrp.add_argument("--target-gib", type=float, default=None, metavar="GIB",
                      help="Target total resident memory footprint in GiB")
    bgrp.add_argument("--target-bpw", type=float, default=None, metavar="BPW",
                      help="Target average quantized bits per weight in bpw (1.0-8.0)")
    bgrp.add_argument("--plan", default=None, metavar="FILE", help="Existing JSON or TOML plan from `utq plan`")
    add_vram_budget_flags(
        p,
        device_memory_group=bgrp,
        target_conflict_help="mutually exclusive with --bpw/--target-gib/--target-bpw/--plan",
    )

    pgrp = p.add_argument_group("Planning options")
    pgrp.add_argument("--kv-gib", type=float, default=None, metavar="GIB",
                      help="Reserved KV-cache memory in GiB (for --target-gib)")
    pgrp.add_argument("--fixed-overhead-gib", type=float, default=None, metavar="GIB",
                      help="Extra fixed runtime overhead in GiB (for --target-gib)")
    pgrp.add_argument("--min-bpw", type=float, default=None, metavar="BPW",
                      help="Minimum half-bit bpw floor in 1.0-8.0 (default: 2.0 when planning)")
    pgrp.add_argument("--max-bpw", type=float, default=None, metavar="BPW",
                      help="Maximum half-bit bpw cap in 1.0-8.0 (default: 6.0 when planning)")
    pgrp.add_argument("--offload-pattern", action="append", default=None, metavar="REGEX",
                      help="Regex for tensors offloaded outside the resident budget (repeatable)")

    cgrp = p.add_argument_group("Calibration options")
    csrc = cgrp.add_mutually_exclusive_group()
    csrc.add_argument("--dataset", choices=["mix", "diverse"], default=None,
                      help="Calibration preset: mix (default) or diverse (eight domains)")
    csrc.add_argument("--corpus", default=None, metavar="FILE", help="Calibration corpus file (.jsonl or .txt)")
    csrc.add_argument("--hessian-dir", default=None, metavar="DIR",
                      help="Pre-captured per-layer Hessian directory (skips calibration)")
    cgrp.add_argument("--mix-corpus", action="append", default=None, metavar="FILE",
                      help="Additional calibration corpus file mixed with --corpus (repeatable)")
    cgrp.add_argument("--mix-weights", default=None, metavar="WEIGHTS",
                      help="Comma-separated positive corpus weights (default: equal)")
    cgrp.add_argument("--chat-template", choices=["off", "auto", "on"], default=None,
                      help="Render messages and optional tools (auto falls back to JSON/text, on fails closed; default: auto for presets, off otherwise)")
    cgrp.add_argument("--save-hessians-dir", default=None, metavar="DIR",
                      help="Persist captured FP64 Hessians to DIR (forces two-step mode)")
    cgrp.add_argument("--max-docs", type=int, default=None,
                      help="Documents to sample (default: 2048 for diverse, else 1568 on --preset max or 64)")
    cgrp.add_argument("--tokens-per-doc", "--cal-len", type=int, default=None,
                      help="Tokens per document (default: 2048 for diverse, 1024 otherwise)")
    cgrp.add_argument("--shuffle-seed", type=int, default=42, help="Corpus shuffle seed (default: 42)")
    cgrp.add_argument("--layers-per-batch", type=int, default=4, help="Decoder layers per forward wave (default: 4)")
    add_disk_stream_args(cgrp)
    cgrp.add_argument("--stream-layers", action="store_true", default=False,
                      help="Keep BF16 model on CPU and stream layers onto GPU wave-by-wave")
    cgrp.add_argument("--capture-lm-head-fisher", action="store_true", default=False,
                      help="Capture diagonal softmax Fisher weights for lm_head")
    cgrp.add_argument("--no-lm-head-fisher", action="store_true", default=False,
                      help="Disable auto-enabled softmax Fisher weighting for lm_head")

    qgrp = p.add_argument_group("Quantization options")
    qgrp.add_argument("--preset", choices=["fast", "balanced", "quality", "max"], default="balanced",
                      help="Encoder preset: fast, balanced, quality, or max (default: balanced)")
    qgrp.add_argument("--mode", choices=["standard", "sequential"], default=None,
                      help="Quantization mode (default: standard for all presets, sequential is experimental)")
    qgrp.add_argument("--aux-sim", choices=["auto", "int8", "none"], default="auto",
                      help="INT8 auxiliary simulation in sequential mode (default: auto from --passthrough-quant)")
    qgrp.add_argument("--deterministic", action="store_true", default=False,
                      help="Enforce deterministic algorithms, seeds, and reduction order")
    qgrp.add_argument("--scope", choices=["auto", "experts", "dense", "all"], default="auto",
                      help="Quantization scope (default: auto)")
    qgrp.add_argument("--dense-bpw", default=None, metavar="BPW",
                      help="Dense projection bpw in 1.0-8.0 for --scope all")
    qgrp.add_argument("--exclude-proj", default=None, metavar="NAMES",
                      help="Keep whole matrices in BF16, e.g. self_attn.qkv_proj,mlp.gate_up_proj. "
                           "Shared experts accept mlp.shared_experts.gate_proj. Fused targets require "
                           "standard mode without PV-Tuning. With --plan, only saved exclusions apply.")
    add_vision_option(qgrp)
    qgrp.add_argument("--embed-bpw", default=None, metavar="BPW",
                      help="Quantize embed_tokens at half-bit bpw in 1.0-8.0")
    qgrp.add_argument("--lm-head-bpw", default=None, metavar="BPW",
                      help="Quantize lm_head at half-bit bpw in 1.0-8.0")
    qgrp.add_argument("--codebook-id", type=int, default=None, choices=[0, 1, 2],
                      help="Override codebook ID (0=gauss128_i8, 1=gauss512_i8, 2=gauss1024_i8)")
    qgrp.add_argument("--gpus", default=None, metavar="GPUS", help="Comma-separated CUDA device indices (e.g. 0,1)")
    qgrp.add_argument("--device", default=None,
                      help="Backend: 'auto' (default), 'cuda', 'cuda:N', 'metal', or 'mps'")
    qgrp.add_argument("--layers", default=None, help="Subset of layer indices or ranges (e.g. 0-3,19)")
    qgrp.add_argument("--shard-pool", default=None, metavar="DIR",
                      help="Content-addressed shard pool directory for hardlink reuse")
    qgrp.add_argument("--hessian-damping", type=float, default=1e-3, help="Hessian damping ratio (default: 1e-3)")
    qgrp.add_argument("--expert-shrinkage", type=float, default=50.0,
                      help="Per-expert Hessian shrinkage weight alpha (default: 50.0)")
    qgrp.add_argument("--ldlq-block-size", type=int, default=None, choices=[1, 8],
                      help="LDLQ block size override (1 or 8)")
    qgrp.add_argument("--viterbi-warmup-steps", type=int, default=None,
                      help="Viterbi tail-biting warmup step override")
    qgrp.add_argument("--chunk-experts", type=int, default=32, help="Experts per streaming chunk (default: 32)")
    qgrp.add_argument("--seed", type=lambda x: int(x, 0), default=0x55545131,
                      help="Deterministic Rademacher sign seed (default: 0x55545131)")
    qgrp.add_argument("--antithetic-mlp", action="store_true", default=False,
                      help="Enable 128-col antithetic MLP permutation on dense layers")
    add_discovery_approval_args(qgrp)
    qgrp.add_argument("--trust-remote-code", action="store_true", default=False,
                      help="Allow executing custom modeling/tokenizer Python from the checkpoint")
    qgrp.add_argument("--no-resume", action="store_true", default=False,
                      help="Re-encode all layers, ignoring existing shards and pool hits")
    qgrp.add_argument("--allow-rtn-fallback", action="store_true", default=False,
                      help="Allow RTN quantization without Hessians (degrades KL quality)")
    qgrp.add_argument("--allow-missing-license", action="store_true", default=False,
                      help="Allow output without an upstream LICENSE file")

    fgrp = p.add_argument_group("Finalize and packaging options")
    packaging = fgrp.add_mutually_exclusive_group()
    packaging.add_argument("--low-disk", action="store_const", dest="packaging_mode", const="overlay",
                           default="complete", help="Write an overlay and retain the source separately")
    packaging.add_argument("--packaging-mode", choices=["complete", "overlay"], default="complete",
                      help="Final checkpoint packaging mode (default: complete)")
    fgrp.add_argument("--ple-dir", default=None, metavar="DIR",
                      help="Optional directory supplying replacement PLE shards (official FP8, NF4, or INT8)")
    fgrp.add_argument("--ple-quant", choices=["none", "nf4_gs64", "int8_gs64"], default="none",
                      help="Optional additive group-64 NF4 or signed INT8 PLE quantization")
    fgrp.add_argument("--passthrough-quant", choices=["none", "int8_gs64"], default="none",
                      help="Optional additive group-64 INT8 passthrough projection quantization")
    fgrp.add_argument("--mtp-quant", choices=["none", "nf4_gs64"], default="none",
                      help="Optional additive group-64 NF4 MTP drafter quantization")
    fgrp.add_argument("--exclude-prefix", action="append", default=None, metavar="PREFIX",
                      help="Omit passthrough tensors (repeatable). With --vision-bpw, omit only non-visual prefixes")
    fgrp.add_argument("--base-revision", default=None, help="Pinned upstream revision SHA for metadata")

    add_pv_tune_flags(p)
    evaluation = p.add_argument_group("Post-conversion evaluation options")
    evaluation.add_argument("--eval", action="store_true", default=False,
                            help="Evaluate the verified checkpoint against MODEL after optional PV-Tuning")
    evaluation.add_argument("--eval-wikitext", metavar="FILE", help="WikiText evaluation file")
    evaluation.add_argument("--eval-panel", metavar="FILE", help="Evaluation panel in JSONL format")
    evaluation.add_argument("--eval-teacher-cache", metavar="DIR", help="Reuse or capture teacher states")
    evaluation.add_argument("--eval-max-docs", type=int, metavar="INT", help="Maximum documents per evaluation track")
    evaluation.add_argument("--eval-output-json", metavar="FILE", help="Full evaluation report outside the checkpoint")

    p.add_argument("--dry-run", action="store_true", default=False,
                   help="Validate flags, compute allocation plan, and exit without loading weights or writing files")
    p.add_argument("--check-sha256", action="store_true", default=False,
                   help="Stream-verify shard SHA-256 digests during final verification")
    p.add_argument("--json", action="store_true", default=False, help="Output structured JSON summary on stdout")
    add_tui_flags(p)
    add_debug_flag(p)
    p.set_defaults(func=_cmd_convert)
    return p


__all__ = ["register_convert_parser"]
