# SPDX-License-Identifier: Apache-2.0
"""utq.cli — Unified CLI for UTQ (`utq.v1`) Planning, Inspection, Verification & Quantization."""
from __future__ import annotations

import argparse
import contextlib
import importlib.resources
import importlib.util  # noqa: F401 — preserved attribute for tests patching `cli.importlib.util.find_spec`
import io
import re
import sys
from typing import Any

from .. import __version__
from .._cli_util import CliUsageError
from .._core.enc_common import MetalToolchainError
from .cmd_bench import register_bench_parser
from .cmd_doctor import register_doctor_parser
from .cmd_inspect import (  # noqa: F401
    _cmd_build_encoder,
    _cmd_finalize,
    _cmd_inspect,
    _cmd_lut_hashes,
    _cmd_plan,
    _cmd_verify,
    _dir_has_existing_complete_checkpoint,
    _format_inspect_bitrate_and_cb,
)
from .cmd_quant import _cmd_calibrate, _cmd_quantize  # noqa: F401
from .cmd_serve import register_serve_parser
from .common import (  # noqa: F401
    PRESET_DEFAULTS,
    _CANONICAL_CMD_MAP,
    _INSTALL_HINTS,
    _METAL_TOOLCHAIN_ERR_RX,
    _ROOT_EPILOG,
    _canonical_cmd,
    _emit_cli_error,
    _format_missing_dep_error,
    _parse_calibrate_targets,
    _parse_gpus_arg,
    _parse_layer_spec,
    _resolve_preset,
    _validate_rate_spec_syntax,
)
from .parsers_index import register_index_parsers
from .parsers_plan_fin import (
    register_dev_parsers,
    register_finalize_parser,
    register_inspect_verify_parsers,
    register_plan_parser,
)
from .parsers_quant import (
    register_calibrate_parser,
    register_quantize_parser,
)


def _load_agent_guide() -> str:
    guide = importlib.resources.files("utq.cli").joinpath("agent_guide.md").read_text(encoding="utf-8")
    return f"<!-- utq {__version__} -->\n{guide}"


class _AgentGuideAction(argparse.Action):
    """Print the bundled operator guide for coding agents and exit 0."""

    def __init__(
        self,
        option_strings: list[str],
        dest: str = argparse.SUPPRESS,
        default: Any = argparse.SUPPRESS,
        help: str | None = None,
    ) -> None:
        super().__init__(option_strings=option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        sys.stdout.write(_load_agent_guide())
        parser.exit(0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="utq",
        usage="utq [-h] [-V] [--agent-guide] [--debug] COMMAND ...",
        description="UTQ (Unified Trellis Quantization, utq.v1) command-line interface.",
        epilog=_ROOT_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "--agent-guide",
        action=_AgentGuideAction,
        help="Print the bundled operator guide for coding agents and exit",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Show full Python tracebacks on error",
    )
    sub = p.add_subparsers(
        dest="cmd",
        required=True,
        prog="utq",
        metavar="COMMAND",
        title=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )

    # --- Create ---
    register_plan_parser(sub)
    register_quantize_parser(sub)
    register_calibrate_parser(sub)
    register_finalize_parser(sub)

    # --- Index & Mix ---
    register_index_parsers(sub)

    # --- Inspect & Verify ---
    register_inspect_verify_parsers(sub)

    from ..card import register_cli as register_card_cli
    from ..eval import register_cli as register_eval_cli
    from ..mlx import register_cli as register_mlx_cli

    register_card_cli(sub)
    register_eval_cli(sub)
    register_mlx_cli(sub)

    from ..mlx.omlx import serve

    omlx = sub.add_parser(
        "omlx",
        allow_abbrev=False,
        description="Serve UTQ checkpoints through oMLX. Arguments after serve pass directly to oMLX.",
        epilog="Examples:\n  utq omlx serve --help\n  utq omlx serve --model-dir ./models --host 127.0.0.1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    omlx.add_argument("action", choices=("serve",))
    omlx.add_argument("arguments", nargs=argparse.REMAINDER, help="oMLX serve arguments")
    omlx.set_defaults(func=serve)

    # --- Serve & Hardware ---
    register_doctor_parser(sub)
    register_serve_parser(sub)
    register_bench_parser(sub)

    # --- Developer ---
    register_dev_parsers(sub)

    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json_parse = "--json" in raw_argv and "--help" not in raw_argv and "-h" not in raw_argv
    parser = build_parser()
    if wants_json_parse:
        err_buf = io.StringIO()
        try:
            with contextlib.redirect_stderr(err_buf):
                args = parser.parse_args(raw_argv)
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
            if code == 0:
                return 0
            raw_err = err_buf.getvalue().strip()
            msg = raw_err.splitlines()[-1] if raw_err else "invalid command-line arguments"
            if ": error: " in msg:
                msg = msg.split(": error: ", 1)[1]
            _emit_cli_error("", msg, use_json=True)
            return code
    else:
        args = parser.parse_args(raw_argv)
    cmd_name = _canonical_cmd(getattr(args, "cmd", ""))
    if cmd_name == "omlx":
        # argparse consumes a leading option terminator even with REMAINDER.
        args.arguments = raw_argv[raw_argv.index("serve") + 1:]
    if cmd_name == "mlx" and getattr(args, "mlx_cmd", None):
        cmd_name = f"mlx {args.mlx_cmd}"
    use_json = bool(getattr(args, "json", False))
    debug = bool(getattr(args, "debug", False))
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        if debug:
            raise
        _emit_cli_error(cmd_name, "interrupted", use_json=use_json)
        return 130
    except (CliUsageError, re.error, OverflowError) as exc:
        if debug:
            raise
        _emit_cli_error(cmd_name, str(exc), use_json=use_json)
        return 2
    except (ModuleNotFoundError, ImportError) as exc:
        if debug:
            raise
        _emit_cli_error(cmd_name, _format_missing_dep_error(cmd_name, exc), use_json=use_json)
        return 2
    except FileNotFoundError as exc:
        if debug:
            raise
        msg = str(exc)
        low_msg = msg.lower()
        if "nvcc" in low_msg and cmd_name in ("quantize", "build-encoder", "calibrate"):
            hint = _INSTALL_HINTS.get(cmd_name, "")
            full = f"{msg} {hint}".strip() if hint and "pip install" not in msg else msg
            _emit_cli_error(cmd_name, full, use_json=use_json)
            return 2
        if cmd_name == "quantize" and _METAL_TOOLCHAIN_ERR_RX.search(low_msg):
            metal_hint = (
                "Install Apple Command Line Tools with: xcode-select --install "
                "(and optionally Xcode Metal Toolchain for offline metallib caching)."
            )
            full = msg if "xcode-select" in low_msg else f"{msg} {metal_hint}".strip()
            _emit_cli_error(cmd_name, full, use_json=use_json)
            return 2
        _emit_cli_error(cmd_name, msg, use_json=use_json)
        return 1
    except RuntimeError as exc:
        if debug:
            raise
        msg = str(exc).strip() or type(exc).__name__
        if cmd_name == "quantize" and isinstance(exc, MetalToolchainError):
            metal_hint = (
                "Verify Apple Command Line Tools (`xcode-select --install`) "
                "and optionally Xcode Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`)."
            )
            full = msg if "xcode-select" in msg.lower() else f"{msg}\n{metal_hint}"
            _emit_cli_error(cmd_name, full, use_json=use_json)
            return 2
        _emit_cli_error(cmd_name, msg, use_json=use_json)
        return 1
    except Exception as exc:
        if debug:
            raise
        msg = str(exc).strip() or type(exc).__name__
        _emit_cli_error(cmd_name, msg, use_json=use_json)
        return 1


__all__ = ["PRESET_DEFAULTS", "build_parser", "main"]
