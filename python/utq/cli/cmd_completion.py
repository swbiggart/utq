# SPDX-License-Identifier: Apache-2.0
"""Shell completion script generator (`utq completion {bash,zsh,fish}`, pure stdlib)."""
from __future__ import annotations

import argparse
from typing import Any

from .._cli_util import VALID_COLOR_MODES, add_global_flags

_PATH_METAVARS = frozenset({"DIR", "FILE", "PATH", "MODEL", "REPORT_A", "REPORT_B"})
_GLOBAL_FLAGS = ("-h", "--help", "-q", "--quiet", "--color", "--debug")
_EXTRA_POS_FLAGS: dict[tuple[str, str], tuple[str, ...]] = {
    ("omlx", "serve"): ("--engram-dir", "--model-dir", "--host", "--port"),
}


def _collect_parser_spec(parser: argparse.ArgumentParser, *, is_root: bool = False) -> dict[str, Any]:
    """Introspect an argparse parser into visible flags, choices, path/pos metadata, and subcommands."""
    flags: list[str] = []
    flag_choices: dict[str, list[str]] = {}
    path_flags: set[str] = set()
    pos_choices: list[str] = []
    subcommands: dict[str, dict[str, Any]] = {}

    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction):
            seen_ids: set[int] = set()
            for name, sp in sorted(act.choices.items()):
                if id(sp) in seen_ids:
                    continue
                seen_ids.add(id(sp))
                subcommands[name] = _collect_parser_spec(sp, is_root=False)
            continue
        opts = [o for o in act.option_strings if o.startswith("-")]
        is_allowed_global = (not is_root) and any(o in _GLOBAL_FLAGS for o in opts)
        if act.help is argparse.SUPPRESS and not is_allowed_global:
            continue
        if not opts:
            if act.choices is not None:
                for c in act.choices:
                    cs = str(c)
                    if cs not in pos_choices:
                        pos_choices.append(cs)
            continue
        for o in opts:
            if o not in flags:
                flags.append(o)
        if act.choices is not None:
            ch = [str(c) for c in act.choices]
            for o in opts:
                flag_choices[o] = ch
        mv = str(act.metavar or "").upper()
        takes_value = act.nargs != 0
        if takes_value and (
            mv in _PATH_METAVARS
            or any(
                o.endswith(("-dir", "-file", "-path", "-jsonl", "-json", "-md", "-corpus", "-plan", "-recipe"))
                for o in opts
            )
        ):
            path_flags.update(opts)

    if not is_root:
        for gf in _GLOBAL_FLAGS:
            if gf not in flags:
                flags.append(gf)
        flag_choices.setdefault("--color", list(VALID_COLOR_MODES))

    return {
        "flags": flags,
        "flag_choices": flag_choices,
        "path_flags": sorted(path_flags),
        "pos_choices": pos_choices,
        "subcommands": subcommands,
    }


def _gen_bash(spec: dict[str, Any]) -> str:
    top_cmds = " ".join(sorted(spec["subcommands"].keys()))
    root_flags = " ".join(spec["flags"])
    root_color = " ".join(spec["flag_choices"].get("--color", VALID_COLOR_MODES))
    cases: list[str] = []
    for cmd, cspec in sorted(spec["subcommands"].items()):
        subs = cspec["subcommands"]
        cflags = " ".join(cspec["flags"])
        pos_ch = cspec["pos_choices"]
        if subs:
            sub_names = " ".join(sorted(subs.keys()))
            inner = [
                f"      {cmd})",
                '        if [[ -z "${subcmd}" || ( "${cur_idx}" -eq "${sub_idx}" ) ]]; then',
                f'          COMPREPLY=( $(compgen -W "{sub_names} {cflags}" -- "${{cur}}") )',
                "          return 0",
                "        fi",
                '        case "${subcmd}" in',
            ]
            for sname, sspec in sorted(subs.items()):
                sflags = " ".join(sspec["flags"])
                inner.append(f"          {sname})")
                if sspec["flag_choices"]:
                    inner.append('            case "${prev}" in')
                    for opt, ch in sorted(sspec["flag_choices"].items()):
                        w_ch = " ".join(ch)
                        inner.append(
                            f'              {opt}) COMPREPLY=( $(compgen -W "{w_ch}" -- "${{cur}}") ); return 0 ;;'
                        )
                    inner.append("            esac")
                if sspec["path_flags"]:
                    pat = "|".join(sspec["path_flags"])
                    inner.append(
                        f'            case "${{prev}}" in {pat}) '
                        'COMPREPLY=( $(compgen -f -- "${cur}") ); return 0 ;; esac'
                    )
                inner.append(f'            COMPREPLY=( $(compgen -W "{sflags}" -- "${{cur}}") )')
                inner.append("            return 0 ;;")
            inner.extend(["        esac", "        ;;"])
            cases.extend(inner)
        else:
            inner = [f"      {cmd})"]
            if cspec["flag_choices"]:
                inner.append('        case "${prev}" in')
                for opt, ch in sorted(cspec["flag_choices"].items()):
                    w_ch = " ".join(ch)
                    inner.append(
                        f'          {opt}) COMPREPLY=( $(compgen -W "{w_ch}" -- "${{cur}}") ); return 0 ;;'
                    )
                inner.append("        esac")
            if cspec["path_flags"]:
                pat = "|".join(cspec["path_flags"])
                inner.append(
                    f'        case "${{prev}}" in {pat}) '
                    'COMPREPLY=( $(compgen -f -- "${cur}") ); return 0 ;; esac'
                )
            if pos_ch:
                w_pos = " ".join(pos_ch)
                extras = " ".join(
                    sorted({fl for pc in pos_ch for fl in _EXTRA_POS_FLAGS.get((cmd, pc), ())})
                )
                inner.append(
                    '        if [[ -z "${subcmd}" || "${cur_idx}" -eq "${sub_idx}" ]]; then'
                )
                inner.append(f'          COMPREPLY=( $(compgen -W "{w_pos} {cflags}" -- "${{cur}}") )')
                inner.append("          return 0")
                inner.append("        fi")
                if extras:
                    inner.append(f'        COMPREPLY=( $(compgen -W "{extras} {cflags}" -- "${{cur}}") )')
                else:
                    inner.append(f'        COMPREPLY=( $(compgen -W "{cflags}" -- "${{cur}}") )')
            else:
                inner.append(f'        COMPREPLY=( $(compgen -W "{cflags}" -- "${{cur}}") )')
            inner.append("        return 0 ;;")
            cases.extend(inner)

    body = "\n".join(cases)
    return (
        "# bash completion for utq (generated by utq completion bash)\n"
        "_utq_complete() {\n"
        '  local cur prev cur_idx i tok cmd="" cmd_idx=0 subcmd="" sub_idx=0 skip_next=0\n'
        '  cur_idx="${COMP_CWORD}"\n'
        '  cur="${COMP_WORDS[COMP_CWORD]}"\n'
        '  prev="${COMP_WORDS[COMP_CWORD-1]}"\n'
        '  if [[ "${prev}" == "--color" ]]; then\n'
        f'    COMPREPLY=( $(compgen -W "{root_color}" -- "${{cur}}") )\n'
        "    return 0\n"
        "  fi\n"
        '  for (( i = 1; i < COMP_CWORD; i++ )); do\n'
        '    tok="${COMP_WORDS[i]}"\n'
        '    if (( skip_next )); then skip_next=0; continue; fi\n'
        '    case "${tok}" in\n'
        "      --color) skip_next=1; continue ;;\n"
        "      --color=*|-q|--quiet|--debug|-h|--help) continue ;;\n"
        "    esac\n"
        '    if [[ -z "${cmd}" ]]; then\n'
        '      cmd="${tok}"; cmd_idx="${i}"\n'
        '    elif [[ -z "${subcmd}" && "${tok}" != -* ]]; then\n'
        '      subcmd="${tok}"; sub_idx="${i}"\n'
        "    fi\n"
        "  done\n"
        '  if [[ -z "${cmd}" ]]; then\n'
        f'    COMPREPLY=( $(compgen -W "{top_cmds} {root_flags}" -- "${{cur}}") )\n'
        "    return 0\n"
        "  fi\n"
        '  case "${cmd}" in\n'
        f"{body}\n"
        "  esac\n"
        '  COMPREPLY=( $(compgen -f -- "${cur}") )\n'
        "}\n"
        "complete -o default -F _utq_complete utq\n"
    )


def _gen_zsh(spec: dict[str, Any]) -> str:
    top_cmds = " ".join(sorted(spec["subcommands"].keys()))
    root_flags = " ".join(spec["flags"])
    root_color = " ".join(spec["flag_choices"].get("--color", VALID_COLOR_MODES))
    cases: list[str] = []
    for cmd, cspec in sorted(spec["subcommands"].items()):
        subs = cspec["subcommands"]
        cflags = " ".join(cspec["flags"])
        pos_ch = cspec["pos_choices"]
        if subs:
            sub_names = " ".join(sorted(subs.keys()))
            cases.append(f"    {cmd})")
            cases.append('      if [[ -z "${subcmd}" ]]; then')
            cases.append(f"        compadd -- {sub_names} {cflags}")
            cases.append("        return")
            cases.append("      fi")
            cases.append('      case "${subcmd}" in')
            for sname, sspec in sorted(subs.items()):
                sflags = " ".join(sspec["flags"])
                cases.append(f"        {sname})")
                if sspec["flag_choices"]:
                    cases.append('          case "${prev}" in')
                    for opt, ch in sorted(sspec["flag_choices"].items()):
                        cases.append(f"            {opt}) compadd -- {' '.join(ch)}; return ;;")
                    cases.append("          esac")
                if sspec["path_flags"]:
                    pat = "|".join(sspec["path_flags"])
                    cases.append(f'          case "${{prev}}" in {pat}) _files; return ;; esac')
                cases.append(f"          compadd -- {sflags}; _files ;;")
            cases.append("      esac")
            cases.append("      ;;")
        else:
            cases.append(f"    {cmd})")
            if cspec["flag_choices"]:
                cases.append('      case "${prev}" in')
                for opt, ch in sorted(cspec["flag_choices"].items()):
                    cases.append(f"        {opt}) compadd -- {' '.join(ch)}; return ;;")
                cases.append("      esac")
            if cspec["path_flags"]:
                pat = "|".join(cspec["path_flags"])
                cases.append(f'      case "${{prev}}" in {pat}) _files; return ;; esac')
            if pos_ch:
                w_pos = " ".join(pos_ch)
                extras = " ".join(
                    sorted({fl for pc in pos_ch for fl in _EXTRA_POS_FLAGS.get((cmd, pc), ())})
                )
                cases.append('      if [[ -z "${subcmd}" ]]; then')
                cases.append(f"        compadd -- {w_pos} {cflags}")
                cases.append("        return")
                cases.append("      fi")
                all_f = f"{extras} {cflags}".strip()
                cases.append(f"      compadd -- {all_f}; _files ;;")
            else:
                cases.append(f"      compadd -- {cflags}; _files ;;")
    body = "\n".join(cases)
    return (
        "#compdef utq\n"
        "# zsh completion for utq (generated by utq completion zsh)\n"
        "_utq() {\n"
        '  local prev="${words[CURRENT-1]-}" cmd="" subcmd="" tok skip_next=0 i\n'
        '  if [[ "${prev}" == "--color" ]]; then\n'
        f"    compadd -- {root_color}\n"
        "    return\n"
        "  fi\n"
        "  for (( i = 2; i < CURRENT; i++ )); do\n"
        '    tok="${words[i]}"\n'
        "    if (( skip_next )); then skip_next=0; continue; fi\n"
        '    case "${tok}" in\n'
        "      --color) skip_next=1; continue ;;\n"
        "      --color=*|-q|--quiet|--debug|-h|--help) continue ;;\n"
        "    esac\n"
        '    if [[ -z "${cmd}" ]]; then\n'
        '      cmd="${tok}"\n'
        '    elif [[ -z "${subcmd}" && "${tok}" != -* ]]; then\n'
        '      subcmd="${tok}"\n'
        "    fi\n"
        "  done\n"
        '  if [[ -z "${cmd}" ]]; then\n'
        f"    compadd -- {top_cmds} {root_flags}\n"
        "    return\n"
        "  fi\n"
        '  case "${cmd}" in\n'
        f"{body}\n"
        "    *) _files ;;\n"
        "  esac\n"
        "}\n"
        'if [[ "${funcstack[1]-}" == "_utq" ]]; then\n'
        '  _utq "$@"\n'
        "else\n"
        "  compdef _utq utq\n"
        "fi\n"
    )


def _fish_flag_parts(opt: str) -> str:
    if opt.startswith("--"):
        return f"-l {opt[2:]}"
    if len(opt) == 2:
        return f"-s {opt[1:]}"
    return f"-o {opt[1:]}"


def _fish_emit_flags(lines: list[str], cond: str, fspec: dict[str, Any], extra_flags: tuple[str, ...] = ()) -> None:
    emitted: set[str] = set()
    for opt in [*fspec["flags"], *extra_flags]:
        if opt in emitted:
            continue
        emitted.add(opt)
        ch = fspec["flag_choices"].get(opt)
        if ch:
            lines.append(f'complete -c utq -n {cond} {_fish_flag_parts(opt)} -xa "{" ".join(ch)}"')
        elif opt in fspec["path_flags"] or opt.endswith("-dir"):
            lines.append(f"complete -c utq -n {cond} {_fish_flag_parts(opt)} -rF")
        else:
            lines.append(f"complete -c utq -n {cond} {_fish_flag_parts(opt)}")


def _gen_fish(spec: dict[str, Any]) -> str:
    lines = ["# fish completion for utq (generated by utq completion fish)"]
    for opt in spec["flags"]:
        ch = spec["flag_choices"].get(opt)
        extra = f' -xa "{" ".join(ch)}"' if ch else ""
        lines.append(f'complete -c utq -n "__fish_use_subcommand" {_fish_flag_parts(opt)}{extra}')
    for cmd, cspec in sorted(spec["subcommands"].items()):
        lines.append(f'complete -c utq -f -n "__fish_use_subcommand" -a "{cmd}"')
        subs = cspec["subcommands"]
        pos_ch = cspec["pos_choices"]
        if subs:
            sub_list = " ".join(sorted(subs.keys()))
            g_cond = f'"__fish_seen_subcommand_from {cmd}; and not __fish_seen_subcommand_from {sub_list}"'
            _fish_emit_flags(lines, g_cond, cspec)
            for sname, sspec in sorted(subs.items()):
                lines.append(f"complete -c utq -f -n {g_cond} -a \"{sname}\"")
                s_cond = f'"__fish_seen_subcommand_from {cmd}; and __fish_seen_subcommand_from {sname}"'
                _fish_emit_flags(lines, s_cond, sspec)
        elif pos_ch:
            p_list = " ".join(pos_ch)
            pre_cond = f'"__fish_seen_subcommand_from {cmd}; and not __fish_seen_subcommand_from {p_list}"'
            for pc in pos_ch:
                lines.append(f'complete -c utq -f -n {pre_cond} -a "{pc}"')
                pc_cond = f'"__fish_seen_subcommand_from {cmd}; and __fish_seen_subcommand_from {pc}"'
                _fish_emit_flags(lines, pc_cond, cspec, _EXTRA_POS_FLAGS.get((cmd, pc), ()))
            _fish_emit_flags(lines, pre_cond, cspec)
        else:
            cond = f'"__fish_seen_subcommand_from {cmd}"'
            _fish_emit_flags(lines, cond, cspec)
    return "\n".join(lines) + "\n"


def generate_completion_script(shell: str) -> str:
    """Build a completion script for `bash`, `zsh`, or `fish` from the live UTQ CLI parser."""
    from . import build_parser

    spec = _collect_parser_spec(build_parser(), is_root=True)
    sh = str(shell).strip().lower()
    if sh == "bash":
        return _gen_bash(spec)
    if sh == "zsh":
        return _gen_zsh(spec)
    if sh == "fish":
        return _gen_fish(spec)
    raise ValueError(f"Unsupported shell {shell!r}: expected bash, zsh, or fish")


def _cmd_completion(args: argparse.Namespace) -> int:
    print(generate_completion_script(str(args.shell)), end="")
    return 0


def register_completion_parser(sub: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register the `utq completion` subparser (pure stdout, no --json or -o)."""
    s_comp = sub.add_parser(
        "completion",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Generate shell completion scripts for bash, zsh, or fish on stdout.",
        epilog=(
            "Examples:\n"
            "  utq completion bash\n"
            "  utq completion zsh\n"
            "  utq completion fish"
        ),
    )
    s_comp.add_argument(
        "shell",
        choices=("bash", "zsh", "fish"),
        help="Target shell (bash, zsh, or fish)",
    )
    add_global_flags(s_comp)
    s_comp.set_defaults(func=_cmd_completion)
    return s_comp


__all__ = ["generate_completion_script", "register_completion_parser"]
