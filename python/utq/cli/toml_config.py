# SPDX-License-Identifier: Apache-2.0
"""Translate TOML jobs to CLI arguments and bridge TOML plans to JSON-only backends."""
from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from .._cli_util import CliUsageError
from .._core.paths import write_json_atomic
from ._toml import loads_toml, write_toml_atomic

_SCHEMA = "utq.plan.v1"
# These describe the saved allocation. In particular, layers is a table, and
# replaying planning-only options alongside --plan would invalidate conversion.
_PLAN_FIELDS = frozenset("""
    schema_version model_dir_name source_repo_id source_revision layer_prefix scope granularity
    requires_per_proj_runtime budget_mode target_gib target_bpw device_memory_gib bpw kv_reserve_gib
    fixed_overhead_gib weights_gib checkpoint_gib estimated_resident_gib headroom_gib min_bpw max_bpw
    budget_breakdown_bytes avg_quant_bpw sensitivity_source decay_gamma predicted_kl_reduction_vs_uniform_pct
    recommendation rate_spec layers distortion_curve aux_quant_adjustments memory_budget
    plan_format byte_breakdown convert_params provenance
    experimental_profile active_bytes_per_token active_gib_per_token active_bytes_breakdown
""".split())


_COMMA_LIST_KEYS = frozenset({
    "gpus", "targets", "layers", "exclude_proj", "carriers", "tiers",
    "prompt_tokens", "mix_weights", "role_weights", "pin", "rates", "bpw",
})
_ROOT_ZERO_FLAGS = frozenset({"-q", "--quiet", "--debug", "-V", "--version", "-h", "--help"})


def _validate_plan(data: dict, path: pathlib.Path) -> None:
    if data.get("schema_version") != _SCHEMA:
        raise ValueError(f"{path}: unsupported plan schema_version={data.get('schema_version')!r}")
    if not isinstance(data.get("layers"), dict) or not data["layers"]:
        raise ValueError(f"{path}: plan contains no layers")
    params = data.get("convert_params")
    if isinstance(params, dict) and params.get("vision_bpw") is not None:
        from ..vision.plan import parse_vision_bpw

        parse_vision_bpw(params["vision_bpw"])
    # Reject dates and non-finite numbers before handing the plan to a JSON consumer.
    try:
        json.dumps(data, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid plan value: {exc}") from exc


def load_plan_file(plan_path: str | pathlib.Path) -> dict[str, Any]:
    path = pathlib.Path(plan_path)
    try:
        if path.suffix.lower() == ".toml":
            data = loads_toml(path.read_text(encoding="utf-8"))
            _validate_plan(data, path)
            return data
        from ..allocate import load_utq_plan
        try:
            return load_utq_plan(path)
        except json.JSONDecodeError:
            text = path.read_text(encoding="utf-8")
            if text.lstrip().startswith("{"):
                raise
            data = loads_toml(text)
            _validate_plan(data, path)
            return data
    except RecursionError as exc:
        raise ValueError(f"{path}: plan nesting too deep") from exc


def restore_calibrate_plan_dirs(
    target_names: Mapping[str, str],
    out_dirs: Mapping[str, pathlib.Path],
    *, best_effort: bool = False,
) -> None:
    """Rewrite temp JSON mirror target names in finalized calibrate metadata."""
    for backend_key, orig_key in target_names.items():
        if orig_key == backend_key:
            continue
        odir = out_dirs.get(orig_key)
        if odir is None:
            continue
        for name in ("utq_config.json", "utq_quant_summary.json"):
            meta_path = pathlib.Path(odir) / name
            try:
                if not meta_path.is_file():
                    continue
                doc = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(doc, dict) and doc.get("rate_spec") == backend_key:
                    doc["rate_spec"] = orig_key
                    write_json_atomic(meta_path, doc)
            except (OSError, ValueError):
                if best_effort:
                    continue
                raise


def restore_calibrate_plan_names(
    summaries: dict[str, Any],
    target_names: Mapping[str, str],
    out_dirs: Mapping[str, pathlib.Path],
) -> dict[str, Any]:
    """Rewrite temp JSON mirror target names back to original `.toml` plan specs."""
    restore_calibrate_plan_dirs(target_names, out_dirs)
    restored: dict[str, Any] = {}
    for backend_key, summary in summaries.items():
        orig_key = target_names.get(backend_key, backend_key)
        if orig_key != backend_key and isinstance(summary, dict) and summary.get("rate_spec") == backend_key:
            summary = dict(summary, rate_spec=orig_key)
        restored[orig_key] = summary
    return restored


def write_plan_file(out_path: str | pathlib.Path, result: Mapping[str, Any]) -> None:
    path = pathlib.Path(out_path)
    if path.suffix.lower() == ".toml":
        write_toml_atomic(path, result)
    else:
        write_json_atomic(path, result)


@contextmanager
def materialize_json_plan_path(plan_path: pathlib.Path | None) -> Iterator[pathlib.Path | None]:
    if plan_path is None or plan_path.suffix.lower() != ".toml":
        yield plan_path
        return
    try:
        data = load_plan_file(plan_path)
    except (OSError, ValueError) as exc:
        raise CliUsageError(f"invalid plan file {plan_path}: {exc}") from exc
    with tempfile.TemporaryDirectory(prefix="utq-plan-") as folder:
        mirror = pathlib.Path(folder) / "utq_plan.json"
        write_json_atomic(mirror, data)
        try:
            yield mirror
        except (ValueError, RuntimeError, CliUsageError) as exc:
            msg = str(exc)
            if str(mirror) in msg:
                raise type(exc)(msg.replace(str(mirror), str(plan_path))) from None
            raise
        except KeyError as exc:
            if any(isinstance(arg, str) and str(mirror) in arg for arg in exc.args):
                new_args = tuple(
                    arg.replace(str(mirror), str(plan_path)) if isinstance(arg, str) else arg
                    for arg in exc.args
                )
                raise type(exc)(*new_args) from None
            raise
        except OSError as exc:
            if str(mirror) in str(exc) or any(isinstance(arg, str) and str(mirror) in arg for arg in exc.args):
                if isinstance(exc.filename, str) and str(mirror) in exc.filename:
                    exc.filename = exc.filename.replace(str(mirror), str(plan_path))
                if isinstance(exc.filename2, str) and str(mirror) in exc.filename2:
                    exc.filename2 = exc.filename2.replace(str(mirror), str(plan_path))
                if isinstance(exc.strerror, str) and str(mirror) in exc.strerror:
                    exc.strerror = exc.strerror.replace(str(mirror), str(plan_path))
                exc.args = tuple(
                    arg.replace(str(mirror), str(plan_path)) if isinstance(arg, str) else arg
                    for arg in exc.args
                )
            raise


def _children(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    return next((a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction)), {})


def _extract(argv: list[str], parser: argparse.ArgumentParser) -> tuple[str | None, list[str], list[str]]:
    """Remove the config option and command words, leaving all overrides in order."""
    path = None
    command: list[str] = []
    rest = []
    seen_non_root = False
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--" or (command == ["omlx"] and token == "serve"):
            rest.extend(argv[i:])
            break
        name, sep, value = token.partition("=")
        if name == "--config":
            if path is not None:
                raise CliUsageError("duplicate --config")
            if not sep:
                i += 1
                if i >= len(argv) or argv[i].startswith("-"):
                    raise CliUsageError("--config requires a file")
                value = argv[i]
            if not value:
                raise CliUsageError("--config requires a file")
            path = value
        elif name == "--color":
            if sep:
                rest.append(token)
            elif i + 1 < len(argv):
                rest.extend(argv[i:i + 2])
                i += 1
            else:
                rest.append(token)
        elif (not seen_non_root or command) and token in _children(parser):
            command.append(token)
            parser = _children(parser)[token]
        elif not seen_non_root and token in _ROOT_ZERO_FLAGS:
            rest.append(token)
        else:
            seen_non_root = True
            rest.append(token)
        i += 1
    return path, command, rest


def _command(value: Any) -> list[str]:
    if isinstance(value, str):
        value = value.split()
    if not isinstance(value, list) or not value or not all(isinstance(s, str) and s for s in value):
        raise CliUsageError("command must be a command name or a list of command words")
    return value


def _reject_config(data: Any) -> None:
    if isinstance(data, dict):
        for key, value in data.items():
            if key.lstrip("-") == "config":
                raise CliUsageError("nested config is not permitted")
            _reject_config(value)
    elif isinstance(data, list):
        for item in data:
            _reject_config(item)


def _merge_unique(dst: dict[str, tuple[str, Any]], src: Mapping[str, Any]) -> None:
    seen: set[str] = set()
    for key, value in src.items():
        norm = key.replace("-", "_")
        if norm in seen:
            raise CliUsageError(f"duplicate normalized config key {key!r}")
        seen.add(norm)
        dst[norm] = (key, value)


def _settings(data: dict, command: list[str], root: argparse.ArgumentParser, plan: bool) -> dict:
    """Merge flat defaults and the selected table. Validate table names even when inactive."""
    defaults: dict[str, tuple[str, Any]] = {}
    active: dict[str, tuple[str, Any]] = {}
    flat_seen: set[str] = set()
    choices = _children(root)
    for key, value in data.items():
        if key == "command" or (plan and key in _PLAN_FIELDS):
            continue
        if not isinstance(value, dict):
            norm = key.replace("-", "_")
            if norm in flat_seen:
                raise CliUsageError(f"duplicate normalized config key {key!r}")
            flat_seen.add(norm)
            defaults[norm] = (key, value)
            continue
        words = key.split()
        if not words or words[0] not in choices:
            raise CliUsageError(f"unknown config table [{key}]")
        nested = _children(choices[words[0]])
        if nested and len(words) == 1:
            for sub, table in value.items():
                if sub not in nested or not isinstance(table, dict):
                    raise CliUsageError(f"unknown config table [{key}.{sub}]")
                if command == [key, sub]:
                    _merge_unique(active, table)
        elif len(words) == 1 or (len(words) == 2 and words[1] in nested):
            if command == words:
                _merge_unique(active, value)
        else:
            raise CliUsageError(f"unknown config table [{key}]")
    merged = {**defaults, **active}
    return {raw: val for raw, val in merged.values()}


def _scan(parser: argparse.ArgumentParser, argv: list[str]) -> tuple[set[str], list[int]]:
    """Identify explicit destinations without parsing an incomplete command."""
    options = parser._option_string_actions
    seen: set[str] = set()
    indices = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--":
            indices.extend(range(i + 1, len(argv)))
            break
        flag, sep, _ = token.partition("=")
        action = options.get(flag)
        attached = False
        if action is None and token.startswith("-") and not token.startswith("--"):
            action = options.get(token[:2])
            attached = True
        if action is None:
            if not token.startswith("-") or token == "-":
                indices.append(i)
        else:
            seen.add(action.dest)
            if action.nargs != 0 and not sep and not attached:
                i += 1
                if action.nargs in ("+", "*"):
                    while i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                        i += 1
        i += 1
    for group in parser._mutually_exclusive_groups:
        members = {a.dest for a in group._group_actions}
        if members & seen:
            seen.update(members)
    return seen, indices


def _scalar(value: Any) -> str:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return str(value)
    raise CliUsageError(f"expected a string or number, got {value!r}")


def _option(options: Mapping[str, argparse.Action], flag: str, value: Any) -> list[str]:
    action = options[flag]
    if action.nargs == 0:
        if not isinstance(value, bool):
            raise CliUsageError(f"{flag} requires a TOML boolean")
        if value:
            return [flag]
        opposite = "--" + flag[5:] if flag.startswith("--no-") else "--no-" + flag[2:]
        return [opposite] if opposite in options and options[opposite].dest == action.dest else []
    values = value if isinstance(value, list) else [value]
    if action.nargs == "+":
        return [f"{flag}={_scalar(item)}" for item in values]
    if not isinstance(action, argparse._AppendAction):
        if isinstance(value, list):
            if not value:
                raise CliUsageError(f"{flag} list must not be empty")
            if action.dest not in _COMMA_LIST_KEYS:
                raise CliUsageError(f"{flag} does not accept a TOML list")
        values = [",".join(map(_scalar, values))]
    result = []
    for item in values:
        arg = _scalar(item)
        result.extend([f"{flag}={arg}"] if arg.startswith("-") else [flag, arg])
    return result


def _expand(parser: argparse.ArgumentParser, settings: dict, rest: list[str], plan_path: str | None) -> list[str]:
    seen, indices = _scan(parser, rest)
    positions = [a for a in parser._actions if not a.option_strings]
    options = parser._option_string_actions
    flags = {opt[2:].replace("-", "_"): (act, opt) for opt, act in options.items()
             if opt.startswith("--") and opt not in ("--help", "--config")}
    positional = {}
    for index, action in enumerate(positions):
        key = action.dest.removesuffix("_pos")
        positional[key] = positional[action.dest] = index
        if action.metavar:
            positional[action.metavar.lower()] = index
        # MODEL and -m/--model-dir are mutually exclusive in command handlers.
        aliases = {key, action.dest}
        if key == "model":
            aliases.add("model_dir")
        if index < len(indices) or aliases & seen:
            seen.update(aliases)

    args: list[str] = []
    supplied = {}
    if plan_path and "--plan" in options and "plan" not in seen:
        args.extend(["--plan", plan_path])
        seen.update(("plan", "bpw", "target_bpw", "target_gib", "device_memory_gib", "tiers"))
    for raw, value in settings.items():
        key = raw.replace("-", "_")
        if key in positional:
            if key not in seen and positions[positional[key]].dest not in seen:
                arg = _scalar(value)
                if arg.startswith("-"):
                    raise CliUsageError(f"invalid positional {raw} in config")
                supplied[positional[key]] = arg
        elif key in flags:
            action, flag = flags[key]
            if action.dest not in seen:
                args.extend(_option(options, flag, value))
        else:
            raise CliUsageError(f"unknown config key {raw!r} for {parser.prog}")

    # With two positionals (compare), a CLI first argument overrides just the first.
    tail = []
    for index in sorted(supplied):
        if index != len(indices) + len(tail):
            raise CliUsageError(f"missing positional argument {positions[len(indices) + len(tail)].dest}")
        tail.append(supplied[index])
    if indices:
        after = indices[-1] + 1
        rest = [*rest[:after], *tail, *rest[after:]]
    else:
        rest = [*tail, *rest]
    return [*args, *rest]


def expand_toml_config_argv(raw_argv: list[str], parser: argparse.ArgumentParser) -> list[str]:
    if not any(arg.partition("=")[0] == "--config" for arg in raw_argv):
        return raw_argv
    path, command, rest = _extract(raw_argv, parser)
    if path is None:
        return raw_argv
    try:
        source = pathlib.Path(path)
        data = loads_toml(source.read_text(encoding="utf-8"))
        _reject_config(data)
        plan = data.get("schema_version") == _SCHEMA
        if plan:
            _validate_plan(data, source)
    except (OSError, ValueError, RecursionError) as exc:
        raise CliUsageError(f"invalid --config {path}: {exc}") from exc

    if "command" in data:
        configured = _command(data["command"])
        if command and command != configured:
            raise CliUsageError("config command conflicts with CLI command")
        command = configured
    if not command and plan:
        command = ["convert"]
    if not command:
        if any(tok in ("-h", "--help", "-V", "--version") for tok in (rest[:rest.index("--")] if "--" in rest else rest)):
            return raw_argv
        raise CliUsageError("--config requires a command in the file or on the command line")
    target = parser
    for name in command:
        children = _children(target)
        if name not in children:
            raise CliUsageError(f"unknown config command: {' '.join(command)}")
        target = children[name]
    if _children(target):
        raise CliUsageError(f"missing subcommand for {target.prog}")
    if plan and "--plan" not in target._option_string_actions:
        if command == ["calibrate"]:
            raise CliUsageError(
                f"{path} is a {_SCHEMA} plan; pass it via --target plan:{path}=<OUT_DIR> instead of --config"
            )
        raise CliUsageError(
            f"{path} is a {_SCHEMA} plan and cannot be passed to '{target.prog}' via --config "
            "(supported commands: convert, quantize, finalize)"
        )
    settings = _settings(data, command, parser, plan)
    return [*command, *_expand(target, settings, rest, path if plan else None)]
