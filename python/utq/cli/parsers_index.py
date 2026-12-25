# SPDX-License-Identifier: Apache-2.0
"""Argparse subparsers for `search`, `index`, `trace-router`, and `mix`."""
from __future__ import annotations

import argparse
from typing import Any

from .._cli_util import add_debug_flag, add_tui_flags, add_vram_budget_flags
from .cmd_index import (
    _cmd_index_build,
    _cmd_index_plan,
    _cmd_index_stats,
    _cmd_index_verify,
    _cmd_mix,
    _cmd_search,
    _cmd_trace_router,
)


def _add_joint_mix_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--joint-dense",
        action="store_true",
        help="Jointly allocate per-layer dense carriers, embed_tokens, lm_head, and MoE experts under one exact byte cap",
    )
    parser.add_argument(
        "--dense-donor",
        "--dense-donors",
        dest="dense_donor",
        action="append",
        default=None,
        metavar="DIR",
        help="Candidate dense-carrier UTQ donor directory for joint allocation (repeatable)",
    )
    parser.add_argument(
        "--embed-donor",
        dest="embed_donor",
        action="append",
        default=None,
        metavar="PATH",
        help="Candidate model-utq-embed.safetensors file or donor directory for joint allocation (repeatable)",
    )
    parser.add_argument(
        "--lm-head-donor",
        dest="lm_head_donor",
        action="append",
        default=None,
        metavar="PATH",
        help="Candidate model-utq-lm_head.safetensors file or donor directory for joint allocation (repeatable)",
    )
    parser.add_argument(
        "--max-rates",
        dest="max_rates",
        type=int,
        default=None,
        metavar="K",
        help="Optional cap on distinct expert bpw tiers used across the mixed model",
    )


def register_index_parsers(sub: argparse._SubParsersAction[Any]) -> None:
    """Register decentralized search, UTQ Index, router trace, and unified mix subcommands."""
    # 1. utq search
    s_srch = sub.add_parser(
        "search",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Read-only search for UTQ Indexes and source checkpoints on Hugging Face Hub (grouped by author).",
        epilog=(
            "Examples:\n"
            "  utq search org/Model\n"
            "  utq search org/Model --author publisher --json\n"
            "  utq search org/Model --config-dir ./model-bf16 --device-memory-gib 24 --max-model-len 16384"
        ),
    )
    s_srch.add_argument("base_model", nargs="?", default=None, help="Optional Hub base model repo filter (e.g. org/Model)")
    s_srch.add_argument(
        "--config-dir",
        dest="config_dir",
        default=None,
        metavar="DIR",
        help="Optional local model directory with config.json for --device-memory-gib geometry resolution",
    )
    s_srch.add_argument("--author", default=None, help="Filter to a specific Hugging Face author/org")
    s_srch.add_argument("--compat-id", default=None, help="Filter by utq_compat_id tag")
    s_srch.add_argument("--limit", type=int, default=50, help="Maximum repos to inspect (default: 50)")
    add_vram_budget_flags(s_srch, target_conflict_help="annotates search results with a safe weight budget")
    add_tui_flags(s_srch)
    s_srch.add_argument("--json", action="store_true", help="Output JSON")
    add_debug_flag(s_srch)
    s_srch.set_defaults(func=_cmd_search)

    # 2. utq index {build,verify,stats,plan}
    s_idx = sub.add_parser(
        "index",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Build, verify, score, or plan exact mixes for UTQ Indexes (`utq.index.v1`) and `utq.stats.v1`.",
        epilog=(
            "Examples:\n"
            "  utq index stats ./model-utq-3.5bpw --ref-dir ./model-utq-5.0bpw\n"
            "  utq index build --source ./model-utq-3.5bpw --source ./model-utq-5.0bpw -o ./utq_index.json\n"
            "  utq index verify ./utq_index.json --remote"
        ),
    )
    add_debug_flag(s_idx)
    isub = s_idx.add_subparsers(
        dest="index_cmd",
        required=True,
        metavar="ACTION",
        help="UTQ Index subcommand (build, verify, stats, plan)",
    )

    si_build = isub.add_parser(
        "build",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Build utq_index.json from pinned source checkpoints.",
        epilog=(
            "Examples:\n"
            "  utq index build --source ./model-utq-3.5bpw --source ./model-utq-4.5bpw -o ./utq_index.json\n"
            "  utq index build --source ./src-a --source ./src-b --base-dir ./model-bf16 -o ./utq_index.json"
        ),
    )
    si_build.add_argument(
        "--source",
        action="append",
        required=True,
        help="Local source checkpoint dir or HF owner/repo[@rev] (repeatable)",
    )
    si_build.add_argument("-o", "--output", dest="output", required=True, help="Output utq_index.json path")
    si_build.add_argument("--base-model", default=None, help="Explicit base model ID")
    si_build.add_argument("--base-dir", default=None, help="Optional unquantized base checkpoint dir to compute base_manifest_sha256")
    si_build.add_argument("--author", default=None, help="Override publisher/author label")
    si_build.add_argument("--base-components", default=None, help="Optional JSON file defining selectable base_components")
    si_build.add_argument("--domain-profiles", default=None, help="Optional JSON file defining preset domain_profiles")
    si_build.add_argument("--allow-cross-author", action="store_true", help="Allow combining source checkpoints from multiple authors")
    add_tui_flags(si_build)
    si_build.add_argument("--json", action="store_true", help="Output JSON")
    add_debug_flag(si_build)
    si_build.set_defaults(func=_cmd_index_build)

    si_ver = isub.add_parser(
        "verify",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Verify a utq_index.json file.",
        epilog="Examples:\n  utq index verify ./utq_index.json\n  utq index verify ./utq_index.json --remote --json",
    )
    si_ver.add_argument("index_path", help="Path to utq_index.json")
    si_ver.add_argument("--remote", action="store_true", help="Verify remote HF commit SHAs and shard sizes")
    si_ver.add_argument("--json", action="store_true", help="Output JSON")
    add_debug_flag(si_ver)
    si_ver.set_defaults(func=_cmd_index_verify)

    si_st = isub.add_parser(
        "stats",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Compute utq_stats.json for an existing source checkpoint dir.",
        epilog=(
            "Examples:\n"
            "  utq index stats ./model-utq-3.5bpw -o ./model-utq-3.5bpw/utq_stats.json\n"
            "  utq index stats ./model-utq-3.5bpw --ref-dir ./model-utq-5.0bpw --hessian-dir ./hessians --device auto"
        ),
    )
    si_st.add_argument("source_dir", help="Local source checkpoint directory")
    si_st.add_argument("--ref-dir", default=None, help="Optional compatible higher-bpw UTQ reference source dir for dequant-diff SNR/H_err")
    si_st.add_argument("--hessian-dir", default=None, help="Optional Hessian dir for Hessian-weighted error (requires --ref-dir)")
    si_st.add_argument(
        "-o",
        "--output",
        dest="output",
        default=None,
        help="Output utq_stats.json path (default: <source_dir>/utq_stats.json)",
    )
    si_st.add_argument("--base-model", default=None, help="Optional base model ID")
    si_st.add_argument(
        "--device",
        default="cpu",
        help="Compute device for --ref-dir dequant-diff stats: cpu, auto, cuda[:N], or mps (default: cpu)",
    )
    add_tui_flags(si_st)
    si_st.add_argument("--json", action="store_true", help="Output JSON")
    add_debug_flag(si_st)
    si_st.set_defaults(func=_cmd_index_stats)

    si_pl = isub.add_parser(
        "plan",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Plan an exact K=2/K=3 fused-gate_up, role-normalized per-expert DP mix (`utq.recipe.v1`).",
        epilog=(
            "Examples:\n"
            "  utq index plan --index ./utq_index.json --target-gib 16 --tie-mode gud --max-k 2 -o ./recipe.json\n"
            "  utq index plan --index ./utq_index.json --target-gib 12 --joint-dense --dense-donor ./d35 -o ./r12.json"
        ),
    )
    si_pl.add_argument("--index", default=None, help="Path to utq_index.json or HF repo (owner/repo[@rev])")
    si_pl.add_argument("--source", action="append", default=None, help="Raw source checkpoint dir or HF repo (repeatable)")
    si_pl.add_argument("--target-bytes", type=int, default=None, help="Exact integer total byte budget cap")
    si_pl.add_argument("--target-gib", type=float, default=None, help="Target total resident memory in GiB")
    si_pl.add_argument("--fixed-non-routed-bytes", type=int, default=0, help="Exact integer fixed non-routed text/dense bytes (default: 0)")
    si_pl.add_argument("--tie-mode", choices=["gu", "gud"], default="gu", help="Projection tying mode: gu (gate==up) or gud (gate==up==down) (default: gu)")
    si_pl.add_argument("--max-k", type=int, choices=[1, 2, 3], default=2, help="Max distinct (bpw, codebook) tiers per layer (default: 2)")
    si_pl.add_argument("--min-bpw", type=float, default=None, help="Minimum source bpw floor")
    si_pl.add_argument("--max-bpw", type=float, default=None, help="Maximum source bpw cap")
    si_pl.add_argument("--rare-prior", type=float, default=0.0, help="Uniform traffic shrinkage in [0.0, 1.0] protecting rare experts (default: 0.0)")
    si_pl.add_argument("--domain", default="general", help="Domain profile or weighted blend (default: general)")
    si_pl.add_argument("--router-profile", default=None, help="Optional custom utq.router_profile.v1 JSON path")
    si_pl.add_argument("--budget-component", dest="budget_component", action="append", default=None, help="Base component variant override NAME=VARIANT (repeatable)")
    si_pl.add_argument("--kv-gib", type=float, default=0.0, help="Reserved KV-cache memory in GiB (default: 0.0)")
    si_pl.add_argument("--fixed-overhead-gib", type=float, default=0.0, help="Extra fixed runtime overhead in GiB (default: 0.0)")
    si_pl.add_argument(
        "--local-checkpoint", default=None, metavar="DIR",
        help="Optional local complete utq.v1 checkpoint dir for carrier overhead and --minimize-diff planning",
    )
    si_pl.add_argument(
        "--minimize-diff", action="store_true",
        help="Opt-in bounded sticky-expert planning (<= 0.5%% loss budget) to reduce delta bytes",
    )
    si_pl.add_argument(
        "--expert-hashes", default=None, metavar="FILE",
        help="Optional pinned utq_expert_hashes.bin sidecar verifying reusable local experts",
    )
    si_pl.add_argument("--allow-cross-author", action="store_true", help="Allow combining source checkpoints across multiple authors")
    _add_joint_mix_args(si_pl)
    si_pl.add_argument("-o", "--output", dest="output", default=None, help="Output utq_recipe.json path")
    si_pl.add_argument("--json", action="store_true", help="Output JSON")
    add_debug_flag(si_pl)
    si_pl.set_defaults(func=_cmd_index_plan)

    # 3. utq trace-router
    s_tr = sub.add_parser(
        "trace-router",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Run a 1-pass forward pass over prompts to record per-expert router traffic (`utq.router_profile.v1`).",
        epilog=(
            "Examples:\n"
            "  utq trace-router ./model-bf16 --prompts prompts.jsonl -o ./router_profile.json --name code"
        ),
    )
    s_tr.add_argument("model_dir", help="Model directory or HF repo ID")
    s_tr.add_argument("--prompts", required=True, help="JSONL or text prompts file")
    s_tr.add_argument("-o", "--output", dest="output", required=True, help="Output router_profile.json path")
    s_tr.add_argument("--name", default="custom", help="Profile label (default: custom)")
    s_tr.add_argument("--max-docs", type=int, default=None, help="Optional max prompt documents (default: all)")
    s_tr.add_argument("--max-tokens-per-doc", dest="max_tokens_per_doc", type=int, default=1024, help="Max tokens per document (default: 1024)")
    s_tr.add_argument("--device", default="auto", help="Torch device (default: auto)")
    s_tr.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to transformers")
    add_tui_flags(s_tr)
    s_tr.add_argument("--json", action="store_true", help="Output JSON")
    add_debug_flag(s_tr)
    s_tr.set_defaults(func=_cmd_trace_router)

    # 4. utq mix (unified 2-step `--recipe` or 1-shot `--index`/`--source` + `--target-gib`)
    s_mix = sub.add_parser(
        "mix",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Combine compatible utq.v1 source checkpoints into a verified local overlay or HF Hub repo "
            "from either a saved utq_recipe.json (--recipe) or directly from a UTQ Index / sources + --target-gib."
        ),
        epilog=(
            "Examples:\n"
            "  utq mix --recipe ./utq_recipe.json -o ./model-utq-custom\n"
            "  utq mix --recipe ./utq_recipe.json --to-hf owner/Model-UTQ-3.6bpw-20G\n"
            "  utq mix --index ./utq_index.json --target-gib 20 --domain 0.7:code,0.3:tools -o ./custom\n"
            "  utq mix --index owner/Model-UTQ-Sources --target-gib 20 --to-hf owner/Model-UTQ-20G"
        ),
    )
    s_mix.add_argument("--recipe", default=None, metavar="FILE", help="Saved utq_recipe.json (`utq.recipe.v1`) to execute (2-step mode)")
    s_mix.add_argument("--index", default=None, help="Path to utq_index.json or HF repo (owner/repo[@rev]) (1-shot mode)")
    s_mix.add_argument("--source", action="append", default=None, help="Raw source checkpoint dir or HF repo (repeatable, zero-index 1-shot mode)")
    s_mix.add_argument("--target-gib", type=float, default=None, help="Target total resident memory in GiB (required for 1-shot mode)")
    s_mix.add_argument("--kv-gib", type=float, default=None, help="Reserved KV-cache memory in GiB (default: 0.0)")
    s_mix.add_argument("--fixed-overhead-gib", type=float, default=None, help="Extra fixed runtime overhead in GiB (default: 0.0)")
    s_mix.add_argument("--granularity", choices=["layer", "projection", "expert"], default=None, help="Mixing granularity (default: layer, matching 'utq plan --index')")
    s_mix.add_argument("--domain", default=None, help="Domain profile or weighted blend (e.g. 0.7:code,0.3:tools; default: general)")
    s_mix.add_argument("--router-profile", default=None, help="Optional custom utq.router_profile.v1 JSON path")
    s_mix.add_argument(
        "--budget-component",
        dest="budget_component",
        action="append",
        default=None,
        help="Planning-only base component variant override NAME=VARIANT (repeatable, e.g. dense=bf16)",
    )
    s_mix.add_argument("--min-bpw", type=float, default=None, help="Optional minimum source checkpoint bits per weight (bpw) floor")
    s_mix.add_argument("--max-bpw", type=float, default=None, help="Optional maximum source checkpoint bits per weight (bpw) cap")
    s_mix.add_argument("--target-bytes", type=int, default=None, help="Exact integer total byte budget cap (invokes exact K-subset DP when --granularity expert)")
    s_mix.add_argument("--fixed-non-routed-bytes", type=int, default=None, help="Exact integer fixed non-routed text/dense bytes for exact DP planning")
    s_mix.add_argument("--tie-mode", choices=["gu", "gud"], default=None, help="Exact DP projection tying mode: gu (gate==up) or gud (gate==up==down)")
    s_mix.add_argument("--max-k", type=int, choices=[1, 2, 3], default=None, help="Exact DP max distinct (bpw, codebook) tiers per layer")
    s_mix.add_argument("--rare-prior", type=float, default=None, help="Exact DP uniform traffic shrinkage in [0.0, 1.0]")
    s_mix.add_argument("--dense-carrier", default=None, metavar="DIR", help="Optional hybrid dense carrier UTQ dir whose 3D dense/lm_head/embed projections are preserved")
    _add_joint_mix_args(s_mix)
    s_mix.add_argument(
        "--local-checkpoint", default=None, metavar="DIR",
        help="Local complete utq.v1 checkpoint dir to delta-shrink, expand, or re-mix without a BF16 base",
    )
    s_mix.add_argument(
        "--minimize-diff", action="store_true",
        help="Opt-in bounded sticky-expert planning (<= 0.5%% loss budget) to reduce remote delta bytes",
    )
    s_mix.add_argument(
        "--expert-hashes", default=None, metavar="FILE",
        help="Optional pinned utq_expert_hashes.bin sidecar proving per-expert byte identity in mixed local shards",
    )
    s_mix.add_argument("--allow-cross-author", action="store_true", help="Explicitly allow combining source checkpoints across multiple authors")
    s_mix.add_argument("-o", "--output", dest="output", default=None, help="Output local checkpoint directory (mutually exclusive with --to-hf)")
    s_mix.add_argument("--to-hf", default=None, help="Publish directly to HF Hub repo (owner/repo, private by default; mutually exclusive with -o/--output)")
    s_mix.add_argument("--base-dir", default=None, help="Optional unquantized base checkpoint dir to compute overlay base_manifest_sha256")
    s_mix.add_argument("--public", action="store_true", help="Create public HF repo (requires --to-hf; default: private)")
    s_mix.add_argument("--no-resume", action="store_true", help="Re-combine local shards even if already verified on disk (local -o only)")
    s_mix.add_argument("--no-finalize", action="store_true", help="Skip finalize_utq_dir after local shard combining (local -o only)")
    s_mix.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate plan/recipe and inspect metadata headers without downloading weight payloads or uploading",
    )
    add_vram_budget_flags(s_mix, target_conflict_help="mutually exclusive with --target-gib/--target-bytes")
    add_tui_flags(s_mix)
    s_mix.add_argument("--json", action="store_true", help="Output JSON")
    add_debug_flag(s_mix)
    s_mix.set_defaults(func=_cmd_mix)
