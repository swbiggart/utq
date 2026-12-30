# SPDX-License-Identifier: Apache-2.0
"""CLI registration and handler for `utq card` (stdlib-only)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .._cli_util import add_debug_flag
from .render import generate_model_card
from .summary import DEFAULT_SPEC_REPO_URL, DEFAULT_X_HANDLE, _fmt_gib


def _cmd_card(args: argparse.Namespace) -> int:
    from .._checkpoint import checkpoint_path, repo_id

    out_path = getattr(args, "output", None)
    markdown, summary = generate_model_card(
        checkpoint_path(args.dir),
        repo_id=repo_id(args.repo_id),
        out_path=out_path,
        license_id=args.license,
        license_name=args.license_name,
        license_link=args.license_link,
        base_model=args.base_model,
        title=args.title,
        spec_repo_url=args.spec_repo_url,
        x_handle=args.x_handle,
        collection_url=args.collection_url,
        family_table_path=args.family_table,
        eval_report_path=args.eval_report,
        measured_vram_gib=args.measured_vram_gib, gpu=args.gpu, tok_s=args.tok_s, kv_context=args.kv_context,
        strict_align=args.strict_align,
        check_sha256=args.check_sha256,
        allow_empty_passthrough=args.allow_empty_passthrough,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    elif out_path:
        print(
            f"utq: wrote model card to {out_path} "
            f"({summary['packaging_mode']}, {_fmt_gib(int(summary['total_bytes']))} all-in)",
            file=sys.stderr,
        )
    else:
        print(markdown, end="")
    return 0


def register_cli(subparsers: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register the `utq card` subcommand onto the UTQ CLI parser."""
    s_card = subparsers.add_parser(
        "card",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Verify a complete utq.v1 checkpoint directory and generate a Hugging Face README.md model card."
        ),
        epilog=(
            "Examples:\n"
            '  utq card ./model-utq --repo-id org/Model-UTQ --gpu "NVIDIA GeForce RTX 4090" '
            "--tok-s 42 --kv-context 8192\n"
            "  utq card ./model-utq --repo-id org/Model-UTQ -o ./model-utq/README.md\n"
            "  utq card ./model-utq --repo-id org/Model-UTQ --base-model org/Model --eval-report eval.json\n"
            "  utq card ./model-utq --repo-id org/Model-UTQ "
            "--collection-url https://huggingface.co/collections/org/utq --family-table ./sizes.md"
        ),
    )
    s_card.add_argument("dir", metavar="DIR", help="Complete checkpoint directory or Hub repo ID")
    s_card.add_argument("--repo-id", required=True, help="Hugging Face repository ID (e.g. org/Model-UTQ)")
    s_card.add_argument(
        "-o",
        "--output",
        dest="output",
        default=None,
        metavar="FILE",
        help="Write README.md atomically to FILE (default: print Markdown to stdout)",
    )
    s_card.add_argument(
        "--base-model",
        default=None,
        help="Upstream base_model repository ID for YAML frontmatter",
    )
    s_card.add_argument(
        "--license",
        default="auto",
        help="YAML frontmatter SPDX license ID (default: auto-detect from LICENSE*, falling back to 'other')",
    )
    s_card.add_argument(
        "--license-name",
        default=None,
        help="Custom license_name in YAML frontmatter when --license resolves to 'other'",
    )
    s_card.add_argument(
        "--license-link",
        default=None,
        help="Custom license_link in YAML frontmatter when --license resolves to 'other' (default: ./LICENSE)",
    )
    s_card.add_argument(
        "--title",
        default=None,
        help="Markdown heading override (default: --repo-id)",
    )
    s_card.add_argument(
        "--spec-repo-url",
        default=DEFAULT_SPEC_REPO_URL,
        help=argparse.SUPPRESS,
    )
    s_card.add_argument(
        "--x-handle",
        default=DEFAULT_X_HANDLE,
        help=argparse.SUPPRESS,
    )
    s_card.add_argument(
        "--collection-url",
        default=None,
        metavar="URL",
        help="Optional Hugging Face collection URL badge to display in the model card header",
    )
    s_card.add_argument(
        "--family-table",
        default=None,
        metavar="FILE",
        help="Optional Markdown file containing a model-family size comparison table to embed",
    )
    s_card.add_argument(
        "--eval-report",
        default=None,
        metavar="FILE",
        help="Path to a utq.eval_report.v1 JSON report to embed under Evaluation results",
    )
    s_card.add_argument("--gpu", help="Exact GPU name for context and throughput measurements")
    s_card.add_argument("--tok-s", type=float, help="Measured decode tokens per second on --gpu")
    s_card.add_argument("--kv-context", type=int, help="Usable KV context in tokens on --gpu")
    s_card.add_argument(
        "--measured-vram-gib",
        type=float,
        default=None,
        metavar="GIB",
        help="Measured peak GPU VRAM in GiB (omitted when not supplied; never estimated)",
    )
    s_card.add_argument(
        "--strict-align",
        action="store_true",
        help="Fail if any shard is not 16 KiB aligned",
    )
    s_card.add_argument(
        "--check-sha256",
        action="store_true",
        help="Verify shard SHA-256 digests against utq_config.json before generating the card",
    )
    s_card.add_argument(
        "--allow-empty-passthrough",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    s_card.add_argument(
        "--json",
        action="store_true",
        help="Output verified checkpoint summary as JSON instead of Markdown",
    )
    add_debug_flag(s_card)
    s_card.set_defaults(func=_cmd_card)
    return s_card


__all__ = ["_cmd_card", "register_cli"]
