# SPDX-License-Identifier: Apache-2.0
"""Argparse subparser builders for `plan`, `finalize`, `inspect`, `verify`, `codebooks`, and `build-encoder`."""
from __future__ import annotations

import argparse
from typing import Any

from .._cli_util import add_debug_flag, add_vram_budget_flags
from .cmd_inspect import (
    _cmd_build_encoder,
    _cmd_finalize,
    _cmd_inspect,
    _cmd_lut_hashes,
    _cmd_plan,
    _cmd_verify,
)


def register_plan_parser(sub: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register the `utq plan` subparser."""
    s_pl = sub.add_parser(
        "plan",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Compute an optimal utq.v1 half-bit allocation from safetensors headers "
            "(stdlib-only, zero weight loading)."
        ),
        epilog=(
            "Examples:\n"
            "  utq plan org/Model --target-gib 16\n"
            "  utq plan --config utq.toml\n"
            "  utq plan ./model --target-gib 16 -o plan.toml\n"
            "  utq plan ./model --scope all --target-bpw 3 --plan-profile balanced\n"
            "  utq plan ./model --device-memory-gib 24 --max-model-len 16384 -tp 1 -o plan-24g.json\n"
            "  utq plan ./model --targets 16,24,32 --kv-gib 2.0"
        ),
    )
    s_pl.add_argument(
        "model_pos",
        nargs="?",
        default=None,
        metavar="MODEL",
        help="Source checkpoint directory or Hub repo ID",
    )
    s_pl.add_argument(
        "-m",
        "--model-dir",
        dest="model_dir",
        default=None,
        metavar="DIR",
        help="Source checkpoint directory (alternative to positional MODEL)",
    )
    budget_grp = s_pl.add_mutually_exclusive_group(required=False)
    budget_grp.add_argument(
        "--target-gib",
        type=float,
        default=None,
        metavar="GIB",
        help="Target total resident memory footprint in GiB",
    )
    budget_grp.add_argument(
        "--target-bpw",
        type=float,
        default=None,
        metavar="BPW",
        help="Target average quantized bits per weight in bpw (1.0-8.0)",
    )
    budget_grp.add_argument(
        "--targets",
        default=None,
        metavar="LIST",
        help="Comma-separated multi-target budgets for shard-pool planning (e.g. 16,24,32)",
    )
    add_vram_budget_flags(
        s_pl,
        device_memory_group=budget_grp,
        target_conflict_help="mutually exclusive with --target-gib/--target-bpw/--targets",
    )
    s_pl.add_argument(
        "--targets-mode",
        choices=["gib", "bpw"],
        default="gib",
        help="Units for --targets values (default: gib)",
    )
    s_pl.add_argument(
        "--kv-gib",
        type=float,
        default=0.0,
        metavar="GIB",
        help="Reserved KV-cache memory in GiB (default: 0.0)",
    )
    s_pl.add_argument(
        "--fixed-overhead-gib",
        type=float,
        default=0.0,
        metavar="GIB",
        help="Extra fixed runtime overhead in GiB (default: 0.0)",
    )
    s_pl.add_argument(
        "--scope",
        default="auto",
        choices=["auto", "experts", "dense", "all"],
        help="Quantization scope (default: auto)",
    )
    s_pl.add_argument(
        "--plan-profile",
        choices=["quality", "balanced", "speed"],
        default=None,
        help="[experimental] Prioritize sensitive projections, balance quality and active bytes, "
             "or minimize active bytes at the precision floor (checkpoint headers only)",
    )
    s_pl.add_argument(
        "--granularity",
        default=None,
        choices=["layer", "projection", "expert"],
        help="Allocation granularity (default: layer, projection with --plan-profile; expert requires --index)",
    )
    s_pl.add_argument(
        "--min-bpw",
        type=float,
        default=None,
        metavar="BPW",
        help="Minimum precision in half-bit steps from 1.0-8.0 bpw "
             "(default: 2.0 for local models; unconstrained for --index)",
    )
    s_pl.add_argument(
        "--max-bpw",
        type=float,
        default=None,
        metavar="BPW",
        help="Maximum precision in half-bit steps from 1.0-8.0 bpw "
             "(default: 6.0 for local models; unconstrained for --index)",
    )
    s_pl.add_argument(
        "-o",
        "--output",
        dest="output",
        default=None,
        metavar="FILE",
        help="Write a JSON or TOML plan (or JSON source recipe) to FILE",
    )
    s_pl.add_argument("-v", "--verbose", action="store_true", help="Show per-layer allocation details")
    s_pl.add_argument("--json", action="store_true", help="Output plan as JSON")

    pl_adv = s_pl.add_argument_group("Advanced options")
    pl_adv.add_argument(
        "--sensitivity",
        default="uniform",
        help="Sensitivity source: 'uniform', a .json/.jsonl file, or comma-separated files (default: uniform)",
    )
    pl_adv.add_argument(
        "--sensitivity-combine",
        choices=["max", "mean"],
        default="max",
        help="Combine rule for comma-separated multi-domain --sensitivity files (default: max)",
    )
    pl_idx = s_pl.add_argument_group("UTQ Index mixing options")
    pl_idx.add_argument("--index", default=None, help="UTQ Index utq_index.json path or HF repo (owner/repo[@rev])")
    pl_idx.add_argument(
        "--source",
        action="append",
        default=None,
        help="Raw source checkpoint dir or HF repo (repeatable, zero-index fallback)",
    )
    pl_idx.add_argument("--domain", default="general", help="Domain profile or blend (e.g. 0.6:tool_calling,0.4:code)")
    pl_idx.add_argument("--router-profile", default=None, help="Optional custom utq.router_profile.v1 JSON file")
    pl_idx.add_argument(
        "--budget-component",
        dest="budget_component",
        action="append",
        default=None,
        help="Planning-only base component variant override NAME=VARIANT (e.g. dense=bf16)",
    )
    pl_idx.add_argument(
        "--allow-cross-author",
        action="store_true",
        help="Allow combining source checkpoints across multiple authors",
    )
    pl_adv.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Per-+0.5 bpw KL decay factor in (0, 1) (default: 0.53)",
    )
    pl_adv.add_argument(
        "--distortion-curve",
        dest="distortion_curve",
        choices=["power", "empirical"],
        default="power",
        help="Distortion model: 'power' (gamma^(r-5)) or 'empirical' (measured UTQ curve; default: power)",
    )
    pl_adv.add_argument(
        "--embed-bpw",
        dest="embed_bpw",
        default=None,
        metavar="BPW",
        help="Account for quantized embed_tokens at BPW bpw (1.0-8.0) when budgeting --target-gib",
    )
    pl_adv.add_argument(
        "--lm-head-bpw",
        dest="lm_head_bpw",
        default=None,
        metavar="BPW",
        help="Account for quantized lm_head at BPW bpw (1.0-8.0) when budgeting --target-gib (reinvests saved bytes)",
    )
    pl_adv.add_argument(
        "--pin",
        default=None,
        help="Pin layer or projection bpw (e.g. 0-2:4.5,39:3.5)",
    )
    pl_adv.add_argument(
        "--offload-pattern",
        action="append",
        default=None,
        metavar="REGEX",
        help="Regex for tensors offloaded outside the resident memory budget (repeatable)",
    )
    pl_adv.add_argument(
        "--min-predicted-gain",
        type=float,
        default=5.0,
        metavar="PCT",
        help="Minimum predicted KL reduction (%%) to recommend mixed precision (default: 5.0)",
    )
    pl_adv.add_argument(
        "--codebook-id",
        dest="codebook_id",
        type=int,
        default=None,
        choices=[0, 1, 2],
        help="Override codebook ID (0=gauss128_i8, 1=gauss512_i8, 2=gauss1024_i8; default: auto)",
    )
    pl_adv.add_argument(
        "--mode",
        choices=["standard", "sequential"],
        default="standard",
        help="Quantization mode for projection selection (default: standard; sequential excludes linear_attn.out_proj)",
    )
    pl_adv.add_argument(
        "--exclude-proj",
        dest="exclude_proj",
        default=None,
        metavar="NAMES",
        help="Comma-separated dense projection short names kept lossless BF16 (e.g. linear_attn.out_proj)",
    )
    add_debug_flag(s_pl)
    s_pl.set_defaults(func=_cmd_plan)
    return s_pl


def register_finalize_parser(sub: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register the `utq finalize` subparser."""
    s_fin = sub.add_parser(
        "finalize",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Verify quantized layer shards, write utq_config.json and model.safetensors.index.json, "
            "and optionally assemble a self-contained complete checkpoint."
        ),
        epilog=(
            "Examples:\n"
            "  utq finalize ./model-utq --base-dir ./model-bf16\n"
            "  utq finalize ./model-utq --repackage-ple -o ./model-int8 --ple-quant int8_gs64\n"
            "  utq finalize ./model-utq --base-dir ./model-bf16 --ple-dir ./model-fp8\n"
            "  utq finalize ./model-utq --base-dir ./model-bf16 --mode overlay --base-revision main"
        ),
    )
    s_fin.add_argument(
        "dir_pos",
        nargs="?",
        default=None,
        metavar="DIR",
        help="Directory containing quantized model-utq-*.safetensors shards",
    )
    s_fin.add_argument(
        "--base-dir",
        dest="base_dir",
        default=None,
        metavar="DIR",
        help=(
            "Base checkpoint directory for complete assembly (copies config/tokenizer/LICENSE "
            "and streams unquantized passthrough tensors) or overlay provenance and LICENSE bundling"
        ),
    )
    s_fin.add_argument(
        "--ple-dir",
        dest="ple_dir",
        default=None,
        metavar="DIR",
        help=(
            "Optional checkpoint directory supplying replacement PLE N-gram embedding tensors "
            "(official F8_E4M3 or pre-packed NF4 or INT8 PLE shards; preserves pure PLE files verbatim)"
        ),
    )
    s_fin.add_argument(
        "--passthrough-quant",
        dest="passthrough_quant",
        choices=["none", "int8_gs64"],
        default="none",
        help="Optional additive passthrough linear quantization (int8_gs64 for HC and GDN out_proj weights)",
    )
    s_fin.add_argument(
        "--ple-quant",
        dest="ple_quant",
        choices=["none", "nf4_gs64", "int8_gs64"],
        default="none",
        help="Optional additive group-64 PLE N-gram quantization (NF4 or signed INT8)",
    )
    s_fin.add_argument(
        "--mtp-quant",
        dest="mtp_quant",
        choices=["none", "nf4_gs64"],
        default="none",
        help="Optional additive 4-bit NormalFloat group-64 MTP head quantization (nf4_gs64)",
    )
    s_fin.add_argument(
        "--mode",
        dest="mode",
        choices=["complete", "overlay"],
        default=None,
        help="Packaging mode: complete or overlay (defaults to complete when --base-dir is supplied, overlay otherwise)",
    )
    s_fin.add_argument(
        "--base-revision",
        default=None,
        help="Pinned upstream revision string (e.g. git or Hugging Face commit SHA)",
    )
    s_fin.add_argument(
        "--exclude-prefix",
        action="append",
        default=None,
        metavar="PREFIX",
        help="Base tensor prefix to omit from the passthrough shard (repeatable, e.g. mtp., model.visual.)",
    )
    s_fin.add_argument(
        "--plan",
        default=None,
        metavar="FILE",
        help="Validate shards against a JSON or TOML plan and embed it in utq_config.json",
    )
    s_fin.add_argument(
        "--expected-layers",
        default=None,
        help="Expected layer indices or ranges (e.g. 0-39 or 0,1,2)",
    )
    s_fin.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow partial or non-contiguous layer ranges without --expected-layers",
    )
    s_fin.add_argument(
        "--allow-missing-license",
        action="store_true",
        help="Allow finalizing without an upstream LICENSE file",
    )
    s_fin.add_argument(
        "--allow-empty-passthrough",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    s_fin.add_argument(
        "--repackage-ple",
        dest="repackage_ple",
        action="store_true",
        default=False,
        help="Repackage only PLE N-gram shards of an existing complete checkpoint into -o/--output",
    )
    s_fin.add_argument(
        "-o",
        "--output",
        dest="output",
        default=None,
        metavar="DIR",
        help="Destination directory for --repackage-ple",
    )
    s_fin.add_argument(
        "--check-sha256",
        dest="check_sha256",
        action="store_true",
        default=False,
        help="Verify SHA-256 digests after --repackage-ple",
    )
    s_fin.add_argument("--json", action="store_true", help="Output finalization summary as JSON")
    add_debug_flag(s_fin)
    s_fin.set_defaults(func=_cmd_finalize)
    return s_fin


def register_inspect_verify_parsers(sub: argparse._SubParsersAction[Any]) -> None:
    """Register `inspect` and `verify` subparsers."""
    s_ins = sub.add_parser(
        "inspect",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Inspect a utq.v1 shard header, bpw and alignment, or model active bytes for a UTQ directory.",
        epilog=(
            "Examples:\n"
            "  utq inspect ./model-utq --json\n"
            "  utq inspect ./model-utq/model-utq-L000.safetensors\n"
            "  utq inspect ./model-utq/model-utq-L000.safetensors --sha256 --json"
        ),
    )
    s_ins.add_argument("path", metavar="PATH", help="Path to a utq.v1 .safetensors shard or checkpoint directory")
    s_ins.add_argument(
        "--sha256",
        action="store_true",
        help="Stream the file payload to compute and display its SHA-256 digest",
    )
    s_ins.add_argument("--json", action="store_true", help="Output shard metadata as JSON")
    add_debug_flag(s_ins)
    s_ins.set_defaults(func=_cmd_inspect)

    s_ver = sub.add_parser(
        "verify",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Verify a utq.v1 .safetensors shard or complete/overlay checkpoint directory.",
        epilog=(
            "Examples:\n"
            "  utq verify org/Model-UTQ --check-sha256\n"
            "  utq verify ./model-utq --check-sha256\n"
            "  utq verify ./model-utq/model-utq-L000.safetensors --strict-align"
        ),
    )
    s_ver.add_argument("path", metavar="PATH", help="Shard file, checkpoint directory or Hub repo ID")
    s_ver.add_argument(
        "--strict-align",
        action="store_true",
        help="Fail if any shard data_start is not 16 KiB aligned",
    )
    s_ver.add_argument(
        "--check-sha256",
        action="store_true",
        help="Stream-verify shard SHA-256 digests against utq_config.json (checkpoint directory only)",
    )
    s_ver.add_argument("-v", "--verbose", action="store_true", help="Print per-shard verification details")
    s_ver.add_argument("--json", action="store_true", help="Output verification result as JSON")
    s_ver.add_argument("--allow-empty-passthrough", action="store_true", help=argparse.SUPPRESS)
    add_debug_flag(s_ver)
    s_ver.set_defaults(func=_cmd_verify)


def register_dev_parsers(sub: argparse._SubParsersAction[Any]) -> None:
    """Register `codebooks` and `build-encoder` subparsers."""
    s_lut = sub.add_parser(
        "codebooks",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Verify and print frozen canonical codebook LUT SHA-256 digests.",
        epilog=(
            "Examples:\n"
            "  utq codebooks\n"
            "  utq codebooks --json"
        ),
    )
    s_lut.add_argument("--json", action="store_true", help="Output verified codebook LUT hashes as JSON")
    add_debug_flag(s_lut)
    s_lut.set_defaults(func=_cmd_lut_hashes)

    s_bld = sub.add_parser(
        "build-encoder",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Locate the CUDA encoder or build and cache it from source with nvcc.",
        epilog=(
            "Examples:\n"
            "  utq build-encoder --device cuda:0\n"
            "  utq build-encoder --arch sm_120a"
        ),
    )
    s_bld.add_argument(
        "--device",
        default="0",
        help="CUDA GPU device index or 'cuda:N' for SM auto-detection (default: 0)",
    )
    s_bld.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Explicit CUDA SM architecture override (e.g. sm_89, sm_90a, sm_120a)",
    )
    s_bld.add_argument("--json", action="store_true", help="Output compiled library path as JSON")
    add_debug_flag(s_bld)
    s_bld.set_defaults(func=_cmd_build_encoder)


__all__ = [
    "register_dev_parsers",
    "register_finalize_parser",
    "register_inspect_verify_parsers",
    "register_plan_parser",
]
