# SPDX-License-Identifier: Apache-2.0
"""Local header discovery and approval CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .._cli_util import CliUsageError, add_global_flags
from .._core.paths import write_json_atomic
from ..discover import build_discovery_report, init_operator_key, sign_discovery_report, verify_discovery_report


def register_discover_parser(sub):
    parser = sub.add_parser(
        "discover", allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Review tensor decisions and local Python files without loading weights or executing model code.",
        epilog=(
            "Examples:\n"
            "  utq discover ./model --scope all --json\n"
            "  utq discover --init-key ./operator.key\n"
            "  utq discover ./model --sign-key-file ./operator.key --operator alex "
            "--approve-remote-code -o signed.json\n"
            "  utq discover ./model --verify-report signed.json --verify-key-file ./operator.key"
        ),
    )
    parser.add_argument("model", nargs="?", metavar="MODEL", help="Local checkpoint directory")
    parser.add_argument("--scope", choices=("auto", "experts", "dense", "all"), default="auto",
                        help="Projection selection for new reports (default: auto)")
    parser.add_argument("-o", "--output", metavar="FILE", help="Write the complete JSON report atomically")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init-key", metavar="FILE", help="Create a new private operator key and exit")
    mode.add_argument("--sign-key-file", metavar="FILE", help="Sign the new report with this private key")
    parser.add_argument("--operator", help="Operator identity to include in the approval")
    parser.add_argument("--approve-remote-code", action="store_true", help="Explicitly approve local checkpoint code")
    mode.add_argument("--verify-report", metavar="FILE", help="Verify a signed report and repeat discovery")
    parser.add_argument("--verify-key-file", metavar="FILE", help="Operator key used to verify the report")
    parser.add_argument("--json", action="store_true", help="Print the complete result as JSON")
    add_global_flags(parser)
    parser.set_defaults(func=_cmd_discover)


def _run(args):
    if (args.operator is not None or args.approve_remote_code) and not args.sign_key_file:
        raise CliUsageError("--operator and --approve-remote-code require --sign-key-file")
    if bool(args.verify_key_file) != bool(args.verify_report):
        raise CliUsageError("Use --verify-report and --verify-key-file together")
    if args.init_key:
        if args.model or args.output:
            raise CliUsageError("Use --init-key without MODEL or --output")
        return {"ok": True, "key_file": str(init_operator_key(args.init_key))}
    if not args.model:
        raise CliUsageError("Specify a local checkpoint directory or --init-key FILE")
    if args.output:
        key = args.sign_key_file or args.verify_key_file
        if key and Path(args.output).expanduser().resolve() == Path(key).expanduser().resolve():
            raise CliUsageError("Use separate report and key files")
    if args.verify_report:
        return verify_discovery_report(args.verify_report, model_dir=args.model, key_file=args.verify_key_file)
    report = build_discovery_report(args.model, scope=args.scope, for_approval=bool(args.sign_key_file))
    if args.sign_key_file:
        if not args.operator:
            raise CliUsageError("--sign-key-file requires --operator")
        return sign_discovery_report(
            report, key_file=args.sign_key_file, operator=args.operator, allow_remote_code=args.approve_remote_code
        )
    return report


def _cmd_discover(args):
    try:
        result = _run(args)
        if args.output:
            write_json_atomic(Path(args.output).expanduser(), result)
    except (OSError, ValueError) as exc:
        raise CliUsageError(str(exc)) from exc
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    elif args.init_key:
        print(f"Created private operator key {result['key_file']}")
    else:
        if args.verify_report:
            print("Verified discovery approval")
        print(f"{result['model_dir_name']}  {result['checkpoint_fingerprint_sha256']}")
        for decision, bucket in sorted(result["summary"]["by_decision"].items()):
            print(f"{decision:12} {bucket['count']} tensors, {bucket['bytes']} bytes")
        if args.output:
            print(f"Wrote {args.output}")
        else:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0
