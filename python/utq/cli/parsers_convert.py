# SPDX-License-Identifier: Apache-2.0
"""Argparse subparser builder for the single-command `utq convert` pipeline (stdlib-only)."""
from __future__ import annotations

import argparse
from typing import Any

from .._cli_util import add_debug_flag, add_tui_flags, add_vram_budget_flags
from .cmd_convert import _cmd_convert
from .parsers_tune import add_pv_tune_flags


def register_convert_parser(sub: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register the end-to-end `utq convert` subparser."""
    p = sub.add_parser(
        "convert",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Convert a BF16 Hugging Face checkpoint into a verified utq.v1 checkpoint in one command "
            "(plan -> calibrate -> quantize -> finalize -> verify -> optional PV-Tuning)."
        ),
        epilog=(
            "Examples:\n"
            "  utq convert ./model-bf16 -o ./model-utq -b 4.0\n"
            "  utq convert ./model-bf16 -o ./model-utq --target-gib 16\n"
            "  utq convert ./model-bf16 -o ./model-utq --device-memory-gib 16 --max-model-len 16384 --dry-run\n"
            "  utq convert ./model-bf16 -o ./model-utq-16g --device-memory-gib 16 --preset quality "
            "--ple-quant nf4_gs64 --passthrough-quant int8_gs64 --mtp-quant nf4_gs64"
        ),
    )
    p.add_argument("model_pos", nargs="?", default=None, metavar="MODEL", help="Source HF checkpoint directory")
    p.add_argument("-m", "--model-dir", dest="model_dir", default=None, metavar="DIR",
                   help="Source checkpoint directory (alternative to positional MODEL)")
    p.add_argument("-o", "--output", dest="output", default=None, metavar="DIR",
                   help="Output directory for finalized utq.v1 checkpoint (required)")

    bgrp = p.add_mutually_exclusive_group(required=True)
    bgrp.add_argument("-b", "--bpw", dest="bpw", default=None, metavar="SPEC",
                      help="Uniform half-bit bpw (1.0-6.0) or layer range map (e.g. 0-3:3.5,4-39:2.5)")
    bgrp.add_argument("--target-gib", type=float, default=None, metavar="GIB",
                      help="Target total resident memory footprint in GiB")
    bgrp.add_argument("--target-bpw", type=float, default=None, metavar="BPW",
                      help="Target average quantized bits per weight in bpw (1.0-6.0)")
    bgrp.add_argument("--plan", default=None, metavar="FILE", help="Existing utq_plan.json from `utq plan`")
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
                      help="Minimum half-bit bpw floor in 1.0-6.0 (default: 2.0 when planning)")
    pgrp.add_argument("--max-bpw", type=float, default=None, metavar="BPW",
                      help="Maximum half-bit bpw cap in 1.0-6.0 (default: 6.0 when planning)")
    pgrp.add_argument("--offload-pattern", action="append", default=None, metavar="REGEX",
                      help="Regex for tensors offloaded outside the resident budget (repeatable)")

    cgrp = p.add_argument_group("Calibration options")
    csrc = cgrp.add_mutually_exclusive_group()
    csrc.add_argument("--dataset", choices=["mix"], default=None,
                      help="Built-in 3-way mix calibration preset (default when no corpus/Hessians/RTN)")
    csrc.add_argument("--corpus", default=None, metavar="FILE", help="Calibration corpus file (.jsonl or .txt)")
    csrc.add_argument("--hessian-dir", default=None, metavar="DIR",
                      help="Pre-captured per-layer Hessian directory (skips calibration)")
    cgrp.add_argument("--mix-corpus", action="append", default=None, metavar="FILE",
                      help="Additional calibration corpus file mixed with --corpus (repeatable)")
    cgrp.add_argument("--mix-weights", default=None, metavar="WEIGHTS",
                      help="Comma-separated positive corpus weights (default: equal)")
    cgrp.add_argument("--chat-template", choices=["off", "auto"], default=None,
                      help="Render JSONL 'messages' rows (default: auto for --dataset mix, else off)")
    cgrp.add_argument("--save-hessians-dir", default=None, metavar="DIR",
                      help="Persist captured FP64 Hessians to DIR (forces two-step mode)")
    cgrp.add_argument("--max-docs", type=int, default=64, help="Calibration documents to sample (default: 64)")
    cgrp.add_argument("--tokens-per-doc", type=int, default=1024, help="Tokens per document (default: 1024)")
    cgrp.add_argument("--shuffle-seed", type=int, default=42, help="Corpus shuffle seed (default: 42)")
    cgrp.add_argument("--layers-per-batch", type=int, default=4, help="Decoder layers per forward wave (default: 4)")
    cgrp.add_argument("--stream-layers", action="store_true", default=False,
                      help="Keep BF16 model on CPU and stream layers onto GPU wave-by-wave")
    cgrp.add_argument("--capture-lm-head-fisher", action="store_true", default=False,
                      help="Capture diagonal softmax Fisher weights for lm_head")
    cgrp.add_argument("--no-lm-head-fisher", action="store_true", default=False,
                      help="Disable auto-enabled softmax Fisher weighting for lm_head")

    qgrp = p.add_argument_group("Quantization options")
    qgrp.add_argument("--preset", choices=["fast", "balanced", "quality"], default="balanced",
                      help="Encoder preset: fast, balanced, or quality (default: balanced)")
    qgrp.add_argument("--mode", choices=["standard", "sequential"], default=None,
                      help="Quantization mode (default: sequential on --preset quality, else standard)")
    qgrp.add_argument("--deterministic", action="store_true", default=False,
                      help="Enforce deterministic algorithms, seeds, and reduction order")
    qgrp.add_argument("--scope", choices=["auto", "experts", "dense", "all"], default="auto",
                      help="Quantization scope (default: auto)")
    qgrp.add_argument("--dense-bpw", default=None, metavar="BPW",
                      help="Dense projection bpw in 1.0-6.0 for --scope all")
    qgrp.add_argument("--exclude-proj", default=None, metavar="NAMES",
                      help="Comma-separated dense projection short names to keep BF16")
    qgrp.add_argument("--embed-bpw", default=None, metavar="BPW",
                      help="Quantize embed_tokens at half-bit bpw in 1.0-6.0")
    qgrp.add_argument("--lm-head-bpw", default=None, metavar="BPW",
                      help="Quantize lm_head at half-bit bpw in 1.0-6.0")
    qgrp.add_argument("--codebook-id", type=int, default=None, choices=[0, 1, 2],
                      help="Override codebook ID (0=gauss128_i8, 1=gauss512_i8, 2=gauss1024_i8)")
    qgrp.add_argument("--gpus", default=None, metavar="GPUS", help="Comma-separated CUDA device indices (e.g. 0,1)")
    qgrp.add_argument("--device", default=None,
                      help="Backend: 'auto' (default), 'cuda', 'cuda:N', 'metal', or 'mps'")
    qgrp.add_argument("--layers", default=None, help="Subset of layer indices or ranges (e.g. 0-3,19)")
    qgrp.add_argument("--shard-pool", default=None, metavar="DIR",
                      help="Content-addressed shard pool directory for hardlink reuse")
    qgrp.add_argument("--hessian-damping", type=float, default=1e-3, help="Hessian damping ratio (default: 1e-3)")
    qgrp.add_argument("--expert-shrinkage", type=float, default=200.0,
                      help="Per-expert Hessian shrinkage weight alpha (default: 200.0)")
    qgrp.add_argument("--ldlq-block-size", type=int, default=None, choices=[1, 8],
                      help="LDLQ block size override (1 or 8)")
    qgrp.add_argument("--viterbi-warmup-steps", type=int, default=None,
                      help="Viterbi tail-biting warmup step override")
    qgrp.add_argument("--chunk-experts", type=int, default=32, help="Experts per streaming chunk (default: 32)")
    qgrp.add_argument("--seed", type=lambda x: int(x, 0), default=0x55545131,
                      help="Deterministic Rademacher sign seed (default: 0x55545131)")
    qgrp.add_argument("--antithetic-mlp", action="store_true", default=False,
                      help="Enable 128-col antithetic MLP permutation on dense layers")
    qgrp.add_argument("--trust-remote-code", action="store_true", default=False,
                      help="Allow executing custom modeling/tokenizer Python from the checkpoint")
    qgrp.add_argument("--no-resume", action="store_true", default=False,
                      help="Re-encode all layers, ignoring existing shards and pool hits")
    qgrp.add_argument("--allow-rtn-fallback", action="store_true", default=False,
                      help="Allow RTN quantization without Hessians (degrades KL quality)")
    qgrp.add_argument("--allow-missing-license", action="store_true", default=False,
                      help="Allow output without an upstream LICENSE file")

    fgrp = p.add_argument_group("Finalize and packaging options")
    fgrp.add_argument("--packaging-mode", choices=["complete", "overlay"], default="complete",
                      help="Final checkpoint packaging mode (default: complete)")
    fgrp.add_argument("--ple-dir", default=None, metavar="DIR",
                      help="Optional directory supplying replacement PLE shards (official FP8 or NF4)")
    fgrp.add_argument("--ple-quant", choices=["none", "nf4_gs64"], default="none",
                      help="Optional additive group-64 NF4 PLE quantization")
    fgrp.add_argument("--passthrough-quant", choices=["none", "int8_gs64"], default="none",
                      help="Optional additive group-64 INT8 passthrough projection quantization")
    fgrp.add_argument("--mtp-quant", choices=["none", "nf4_gs64"], default="none",
                      help="Optional additive group-64 NF4 MTP drafter quantization")
    fgrp.add_argument("--exclude-prefix", action="append", default=None, metavar="PREFIX",
                      help="Base tensor prefix to omit from passthrough shards (repeatable)")
    fgrp.add_argument("--base-revision", default=None, help="Pinned upstream revision SHA for metadata")

    add_pv_tune_flags(p)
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
