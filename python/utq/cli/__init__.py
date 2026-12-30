# SPDX-License-Identifier: Apache-2.0
"""utq.cli — Unified CLI for UTQ (`utq.v1`) Planning, Inspection, Verification & Quantization."""
from __future__ import annotations

import argparse
import contextlib
import importlib.resources
import importlib.util  # noqa: F401 — preserved attribute for tests patching `cli.importlib.util.find_spec`
import io
import os
import re
import select
import signal
import stat
import sys
import threading
from typing import Any

from .. import __version__
from .._cli_util import VALID_COLOR_MODES, CliUsageError, add_global_flags
from .._core.enc_common import MetalToolchainError
from .._core.term import cli_display_prefs, restore_all_cursors
from .cmd_bench import register_bench_parser
from .cmd_completion import register_completion_parser
from .cmd_discover import register_discover_parser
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
from .parsers_convert import register_convert_parser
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
from .parsers_tune import register_tune_parser
from .toml_config import expand_toml_config_argv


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
        usage=("utq [-h] [-V] [--agent-guide] [-q] [--color {auto,always,never}] [--debug] "
               "[--config FILE] [COMMAND ...]"),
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
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress progress output and informational stderr diagnostics",
    )
    p.add_argument(
        "--color",
        choices=VALID_COLOR_MODES,
        default="auto",
        help="ANSI color mode: auto (default), always (static output only), or never",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Show full Python tracebacks on error",
    )
    p.add_argument("--config", metavar="FILE", help="Load a TOML job or plan. CLI options take precedence.")
    sub = p.add_subparsers(
        dest="cmd",
        required=False,
        prog="utq",
        metavar="COMMAND",
        title=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )

    # --- Create ---
    register_convert_parser(sub)
    register_plan_parser(sub)
    register_quantize_parser(sub)
    register_calibrate_parser(sub)
    register_tune_parser(sub)
    register_finalize_parser(sub)

    # --- Index & Mix ---
    register_index_parsers(sub)

    # --- Inspect & Verify ---
    register_discover_parser(sub)
    register_inspect_verify_parsers(sub)

    from ..card import register_cli as register_card_cli
    from ..eval import register_cli as register_eval_cli
    from ..mlx import register_cli as register_mlx_cli

    from .cmd_publish import register_publish_parsers

    register_card_cli(sub)
    register_publish_parsers(sub)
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
    add_global_flags(omlx)
    omlx.add_argument("action", choices=("serve",))
    omlx.add_argument("arguments", nargs=argparse.REMAINDER, help="oMLX serve arguments")
    omlx.set_defaults(func=serve)

    # --- Serve & Hardware ---
    register_doctor_parser(sub)
    register_serve_parser(sub)
    register_bench_parser(sub)

    # --- Developer ---
    register_dev_parsers(sub)
    register_completion_parser(sub)

    return p


def _resolve_nested_cmd_name(args: argparse.Namespace) -> str:
    cmd_name = _canonical_cmd(getattr(args, "cmd", ""))
    for parent, attr in (("mlx", "mlx_cmd"), ("tune", "tune_cmd"), ("index", "index_cmd"), ("omlx", "action")):
        sub_val = getattr(args, attr, None)
        if cmd_name == parent and sub_val:
            return f"{parent} {sub_val}"
    return cmd_name


_NETWORK_PIPE_MARKERS = ("_http_keepalive", "socket.py", "ssl.py", "http/", "urllib")


def _silence_broken_stdout() -> None:
    """Redirect fd 1 to /dev/null so Python shutdown flush does not exit 120 or print stderr noise."""
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, OSError, io.UnsupportedOperation):
        return
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return
    try:
        os.dup2(devnull, fd)
    except OSError:
        pass
    finally:
        os.close(devnull)


def _is_stdout_broken_pipe(exc: BaseException) -> bool:
    """Return True iff `BrokenPipeError` came from a closed stdout pipe rather than a network/backend socket."""
    tb = exc.__traceback__
    last_fn = ""
    last_co = ""
    while tb is not None:
        last_fn = tb.tb_frame.f_code.co_filename.replace("\\", "/")
        last_co = tb.tb_frame.f_code.co_name
        tb = tb.tb_next
    if any(m in last_fn for m in _NETWORK_PIPE_MARKERS):
        return False
    try:
        fd = sys.stdout.fileno()
        mode = os.fstat(fd).st_mode
        if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
            if hasattr(select, "poll"):
                p = select.poll()
                p.register(fd, select.POLLOUT)
                ev = p.poll(0)
                return bool(ev and (ev[0][1] & (select.POLLERR | select.POLLHUP)))
            return True
        return False
    except (AttributeError, OSError, io.UnsupportedOperation):
        pass
    return last_co in ("write", "flush", "writelines")


@contextlib.contextmanager
def _scoped_sigterm_cursor_restore() -> Any:
    """Install a scoped SIGTERM handler on the main thread that restores hidden cursors."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTERM"):
        yield
        return
    prev = signal.getsignal(signal.SIGTERM)
    if prev is signal.SIG_IGN:
        yield
        return

    def _on_sigterm(signum: int, frame: Any) -> None:
        restore_all_cursors()
        if callable(prev):
            prev(signum, frame)
            return
        signal.signal(signal.SIGTERM, signal.SIG_DFL if prev is None else prev)
        os.kill(os.getpid(), signal.SIGTERM)

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except (OSError, ValueError):
        yield
        return
    try:
        yield
    finally:
        try:
            signal.signal(signal.SIGTERM, signal.SIG_DFL if prev is None else prev)
        except (OSError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        raw_argv = expand_toml_config_argv(raw_argv, parser)
        if "--json" in raw_argv and "--help" not in raw_argv and "-h" not in raw_argv:
            err_buf = io.StringIO()
            try:
                with contextlib.redirect_stderr(err_buf):
                    args = parser.parse_args(raw_argv)
            except SystemExit as exc:
                code = int(exc.code) if isinstance(exc.code, int) else 1
                if code == 0:
                    try:
                        sys.stdout.flush()
                    except BrokenPipeError:
                        _silence_broken_stdout()
                    return 0
                raw_err = err_buf.getvalue().strip()
                msg = raw_err.splitlines()[-1] if raw_err else "invalid command-line arguments"
                if ": error: " in msg:
                    msg = msg.split(": error: ", 1)[1]
                _emit_cli_error("", msg, use_json=True, code="ERR_INVALID_ARGS")
                return code
        else:
            try:
                args = parser.parse_args(raw_argv)
            except SystemExit as exc:
                code = int(exc.code) if isinstance(exc.code, int) else 1
                if code == 0:
                    try:
                        sys.stdout.flush()
                    except BrokenPipeError:
                        _silence_broken_stdout()
                raise
        if not args.cmd:
            raise CliUsageError("specify a command or --config FILE")
    except CliUsageError as exc:
        _emit_cli_error("", str(exc), use_json="--json" in raw_argv, code="ERR_INVALID_ARGS")
        return 2
    except BrokenPipeError:
        _silence_broken_stdout()
        return 0
    cmd_name = _resolve_nested_cmd_name(args)
    if getattr(args, "cmd", "") == "omlx":
        # argparse consumes a leading option terminator even with REMAINDER.
        args.arguments = raw_argv[raw_argv.index("serve") + 1 :]
    args._raw_argv = list(raw_argv)
    use_json = bool(getattr(args, "json", False))
    debug = bool(getattr(args, "debug", False))
    quiet = bool(getattr(args, "quiet", False))
    color_mode = str(getattr(args, "color", "auto") or "auto")
    with cli_display_prefs(color_mode=color_mode, quiet=quiet), _scoped_sigterm_cursor_restore():
        try:
            rc = int(args.func(args))
            try:
                sys.stdout.flush()
            except BrokenPipeError:
                _silence_broken_stdout()
                return rc
            return rc
        except BrokenPipeError as exc:
            if _is_stdout_broken_pipe(exc):
                _silence_broken_stdout()
                return 0
            if debug:
                raise
            msg = str(exc).strip() or type(exc).__name__
            _emit_cli_error(cmd_name, msg, use_json=use_json, code="ERR_RUNTIME")
            return 1
        except KeyboardInterrupt:
            restore_all_cursors()
            if debug:
                raise
            _emit_cli_error(cmd_name, "interrupted", use_json=use_json, code="ERR_INTERRUPTED")
            return 130
        except (CliUsageError, re.error, OverflowError) as exc:
            if debug:
                raise
            _emit_cli_error(cmd_name, str(exc), use_json=use_json, code="ERR_INVALID_ARGS")
            return 2
        except (ModuleNotFoundError, ImportError) as exc:
            if debug:
                raise
            _emit_cli_error(
                cmd_name,
                _format_missing_dep_error(cmd_name, exc),
                use_json=use_json,
                code="ERR_MISSING_DEPENDENCY",
                hint=_INSTALL_HINTS.get(cmd_name),
            )
            return 2
        except FileNotFoundError as exc:
            if debug:
                raise
            msg = str(exc)
            low_msg = msg.lower()
            if "nvcc" in low_msg and cmd_name in ("quantize", "build-encoder", "calibrate"):
                hint = _INSTALL_HINTS.get(cmd_name, "")
                full = f"{msg} {hint}".strip() if hint and "pip install" not in msg else msg
                _emit_cli_error(cmd_name, full, use_json=use_json, code="ERR_TOOLCHAIN", hint=hint or None)
                return 2
            if cmd_name == "quantize" and _METAL_TOOLCHAIN_ERR_RX.search(low_msg):
                metal_hint = (
                    "Install Apple Command Line Tools with: xcode-select --install "
                    "(and optionally Xcode Metal Toolchain for offline metallib caching)."
                )
                full = msg if "xcode-select" in low_msg else f"{msg} {metal_hint}".strip()
                _emit_cli_error(cmd_name, full, use_json=use_json, code="ERR_TOOLCHAIN", hint=metal_hint)
                return 2
            _emit_cli_error(cmd_name, msg, use_json=use_json, code="ERR_NOT_FOUND")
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
                _emit_cli_error(cmd_name, full, use_json=use_json, code="ERR_TOOLCHAIN", hint=metal_hint)
                return 2
            _emit_cli_error(cmd_name, msg, use_json=use_json, code="ERR_RUNTIME")
            return 1
        except Exception as exc:
            if debug:
                raise
            msg = str(exc).strip() or type(exc).__name__
            _emit_cli_error(cmd_name, msg, use_json=use_json, code="ERR_RUNTIME")
            return 1


__all__ = ["PRESET_DEFAULTS", "build_parser", "main"]
