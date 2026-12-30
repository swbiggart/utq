#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Programmatic CLI & Terminology Contract Guardrails (stdlib-only)."""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq.cli import build_parser  # noqa: E402
from utq.cli.common import _ROOT_EPILOG  # noqa: E402

DOCS_CLI_MD = UTQ_ROOT / "docs" / "cli.md"
README_MD = UTQ_ROOT / "README.md"
SPEC_MD = UTQ_ROOT / "SPEC.md"
INTEGRATING_MD = UTQ_ROOT / "INTEGRATING.md"
SHARD_ANATOMY_SVG = UTQ_ROOT / "docs" / "img" / "shard-anatomy.svg"

ALLOWED_SCOPES: frozenset[str] = frozenset({"auto", "experts", "dense", "all"})
ALLOWED_RATE_FLAGS: frozenset[str] = frozenset()

BANNED_LEGACY_STRINGS: tuple[str, ...] = (
    "wrl128_i8",
    "wrl512_i8",
    "wrl1024_i8",
    "Wave 1",
    "Track A",
    "Track B",
    "mlx-generate",
    "mlx-serve",
    "--complete-from",
    "--license-from",
    "--exclude-dense",
    "calibrate-quant",
    "dump-lut-hashes",
    "lut-hashes",
    "build-enc",
    "base_non_experts",
    "--wikitext-n-ctx",
    "--rate-curve",
    "*.s_u",
    "*.s_row",
    ".s_u",
    ".s_row",
    "s_u_alias",
    "s_u_dtype",
    "s_row_scale_factor",
    "rate_x2",
    "rate_map_json",
    "packed_1bit_u32_su",
    "vllm_plugin",
    "mlx_plugin",
    "hf_quantizer",
    "--arm-name",
    "--arm-a",
    "--arm-b",
    "--out-json",
    "--out-md",
    "--enable-thinking",
    "--no-enable-thinking",
    "--system",
    "--temp",
    "--no-chat-template",
    "--cors-origin",
    "--cb-id",
    "--rate-out",
    "--cal-path",
    "--mix-cal-path",
    "--cal-docs",
    "--cal-shuffle-seed",
    "--max-len",
    "--damp",
    "--shrink-alpha",
    "--block-ldl",
    "--warm-steps",
    "--allow-no-hessian",
    "--layers-per-wave",
    "UTQ_DECODE_SK",
    "UTQ_DEQUANT_WS_MIB",
    "UTQ_ENC_SLOTS",
    "UTQ_ENC_LIB",
    "UTQ_ENC_TG_SIZE",
    "UTQ_MLX_STREAM_LM_HEAD",
    "c_abi_minimal.cpp",
)

ALLOWED_SUPPRESSED_OPTIONS: frozenset[str] = frozenset({
    "--config",
    "--debug",
    "-q",
    "--quiet",
    "--color",
    "--allow-empty-passthrough",
    "--spec-repo-url",
    "--x-handle",
})


def _iter_subparsers(
    parser: argparse.ArgumentParser, prefix: str = ""
) -> list[tuple[str, argparse.ArgumentParser]]:
    """Return `(command_path, subparser)` pairs recursively for all registered subcommands."""
    results: list[tuple[str, argparse.ArgumentParser]] = []
    seen_ids: set[int] = set()
    for act in parser._actions:
        if not isinstance(act, argparse._SubParsersAction):
            continue
        for name, sp in act.choices.items():
            if id(sp) in seen_ids:
                continue
            seen_ids.add(id(sp))
            full_name = f"{prefix} {name}".strip()
            results.append((full_name, sp))
            results.extend(_iter_subparsers(sp, prefix=full_name))
    return results


def _top_level_subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    out: dict[str, argparse.ArgumentParser] = {}
    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction):
            for name, sp in act.choices.items():
                out[name] = sp
    return out


class TestCliTerminologyContract(unittest.TestCase):
    """Enforce locked-in UTQ CLI structure, flags, scopes, and terminology."""

    def test_every_top_level_subcommand_in_epilog_and_docs_cli(self) -> None:
        parser = build_parser()
        top = _top_level_subcommands(parser)
        cli_md = DOCS_CLI_MD.read_text(encoding="utf-8")

        for cmd in sorted(top):
            self.assertRegex(
                _ROOT_EPILOG,
                rf"(?m)^\s+{re.escape(cmd)}\b",
                f"Top-level subcommand {cmd!r} missing from _ROOT_EPILOG",
            )
            self.assertRegex(
                cli_md,
                rf"(?m)^### `utq {re.escape(cmd)}`$",
                f"Top-level subcommand {cmd!r} missing '### `utq {cmd}`' heading in docs/cli.md",
            )

        # Verify Apple Silicon subcommands are nested under `utq mlx`
        self.assertIn("mlx", top)
        mlx_nested = _top_level_subcommands(top["mlx"])
        self.assertEqual(sorted(mlx_nested.keys()), ["generate", "serve"])
        for sub_name in ("generate", "serve"):
            self.assertRegex(
                cli_md,
                rf"(?m)^### `utq mlx {sub_name}`$",
                f"Nested subcommand 'utq mlx {sub_name}' missing from docs/cli.md",
            )

    def test_disk_calibration_and_expert_statistics(self):
        from utq.calibrate.data import CalibrationConfig

        parser = build_parser()
        commands = dict(_iter_subparsers(parser))
        self.assertEqual({k for k, p in commands.items() if "--cal-len" in p._option_string_actions},
                         {"calibrate", "convert"})
        for argv in (["calibrate", "src", "--corpus", "docs"], ["convert", "src", "-b", "4"]):
            args = parser.parse_args([*argv, "--stream-from-disk", "--activation-dir", "scratch",
                                      "--activation-cap-gib", "2.5", "--cal-len", "257"])
            self.assertEqual((args.stream_from_disk, args.activation_dir, args.activation_cap_gib),
                             (True, pathlib.Path("scratch"), 2.5))
            self.assertEqual(args.tokens_per_doc, 257)
            self.assertEqual(parser.parse_args([*argv, "--tokens-per-doc", "257"]).tokens_per_doc, 257)
        for opts in (dict(stream_layers=True, stream_from_disk=True), dict(activation_dir="tmp"),
                     dict(stream_from_disk=True, activation_cap_gib=float("nan"))):
            with self.assertRaises(ValueError):
                CalibrationConfig(pathlib.Path("src"), **opts)
        for argv in (["index", "plan"], ["mix"]):
            args = parser.parse_args([*argv, "--sensitivity-file", "weights.json", "--sensitivity-blend", ".25",
                                      "--traffic-power", "0"])
            self.assertEqual((args.sensitivity_file, args.sensitivity_blend, args.traffic_power),
                             (pathlib.Path("weights.json"), .25, 0))
        for path in (DOCS_CLI_MD, UTQ_ROOT / "AGENTS.md", pathlib.Path(UTQ_PY) / "utq/cli/agent_guide.md"):
            for term in ("--stream-from-disk", "--activation-dir", "--activation-cap-gib", "--cal-len",
                         "--sensitivity-file", "--sensitivity-blend", "--traffic-power 0", 'ref_mode="source"',
                         "H_err", "moe_hits", "h_err_f16_b64", "expert_hits_u32_b64"):
                self.assertIn(term, path.read_text(), f"{path.name} missing {term}")

    def test_short_o_always_uses_long_output(self) -> None:
        parser = build_parser()
        violations: list[str] = []
        for cmd_name, sp in [("<root>", parser), *_iter_subparsers(parser)]:
            for act in sp._actions:
                opts = list(act.option_strings)
                if "-o" in opts:
                    if "--output" not in opts:
                        violations.append(f"utq {cmd_name}: -o paired with {opts} instead of --output")
                for bad in ("--out", "--out-dir", "--output-dir"):
                    if bad in opts:
                        violations.append(f"utq {cmd_name}: disallowed output flag {bad} in {opts}")
        self.assertEqual(violations, [], "Disallowed -o/output flag names:\n" + "\n".join(violations))

    def test_no_rate_cli_flags_only_bpw(self) -> None:
        parser = build_parser()
        violations: list[str] = []
        for cmd_name, sp in [("<root>", parser), *_iter_subparsers(parser)]:
            for act in sp._actions:
                if act.help is argparse.SUPPRESS:
                    continue
                for opt in act.option_strings:
                    if opt in ALLOWED_RATE_FLAGS:
                        continue
                    if opt in ("-r", "--rate") or opt.endswith("-rate") or "-rate-" in opt or opt.startswith("--rate-"):
                        violations.append(f"utq {cmd_name}: disallowed rate flag {opt!r} (use --bpw / --*-bpw)")
        self.assertEqual(violations, [], "Disallowed --*-rate flags:\n" + "\n".join(violations))

    def test_projection_exclusion_names(self):
        from utq._core.discovery import normalize_exclude_proj

        top = _top_level_subcommands(build_parser())
        for name in ("mlp.gate_up_proj", "self_attn.qkv_proj", "mlp.shared_experts.gate_proj"):
            self.assertEqual(normalize_exclude_proj(name), (name,))
            for command in ("convert", "quantize", "calibrate"):
                self.assertIn(name, top[command].format_help())

    def test_scope_choices_match_canonical_set(self) -> None:
        parser = build_parser()
        checked = 0
        for cmd_name, sp in _iter_subparsers(parser):
            for act in sp._actions:
                if "--scope" in act.option_strings:
                    checked += 1
                    self.assertIsNotNone(act.choices, f"utq {cmd_name}: --scope must declare explicit choices")
                    got = set(act.choices)
                    self.assertTrue(
                        got.issubset(ALLOWED_SCOPES),
                        f"utq {cmd_name}: --scope choices {sorted(got)} not subset of {sorted(ALLOWED_SCOPES)}",
                    )
        self.assertGreaterEqual(checked, 3, "Expected --scope on plan, quantize, and calibrate")

    def test_finalize_uses_base_dir_and_mode(self) -> None:
        parser = build_parser()
        fin = _top_level_subcommands(parser)["finalize"]
        opts = {opt for act in fin._actions for opt in act.option_strings}
        self.assertIn("--base-dir", opts)
        self.assertIn("--mode", opts)
        mode_act = next(act for act in fin._actions if "--mode" in act.option_strings)
        self.assertEqual(set(mode_act.choices or ()), {"complete", "overlay"})

    def test_no_banned_legacy_or_lab_strings_in_help_and_docs(self) -> None:
        parser = build_parser()
        surfaces: list[tuple[str, str]] = [
            ("utq --help", parser.format_help()),
            ("README.md", README_MD.read_text(encoding="utf-8")),
            ("SPEC.md", SPEC_MD.read_text(encoding="utf-8")),
            ("INTEGRATING.md", INTEGRATING_MD.read_text(encoding="utf-8")),
            ("docs/cli.md", DOCS_CLI_MD.read_text(encoding="utf-8")),
            ("docs/img/shard-anatomy.svg", SHARD_ANATOMY_SVG.read_text(encoding="utf-8")),
        ]
        for cmd_name, sp in _iter_subparsers(parser):
            surfaces.append((f"utq {cmd_name} --help", sp.format_help()))

        hits: list[str] = []
        for label, text in surfaces:
            for banned in BANNED_LEGACY_STRINGS:
                pat = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(banned)}(?![A-Za-z0-9_-])")
                if pat.search(text):
                    hits.append(f"{label}: contains banned string {banned!r}")
        self.assertEqual(hits, [], "Banned terminology found:\n" + "\n".join(hits))

    def test_no_hidden_legacy_flag_aliases_and_removed_flags_absent(self) -> None:
        parser = build_parser()
        banned_opts = {s for s in BANNED_LEGACY_STRINGS if s.startswith("-")}
        violations: list[str] = []
        for cmd_name, sp in [("<root>", parser), *_iter_subparsers(parser)]:
            for act in sp._actions:
                for opt in act.option_strings:
                    if opt in banned_opts:
                        violations.append(f"utq {cmd_name}: removed/banned option {opt!r} still registered")
                    if act.help is argparse.SUPPRESS and opt not in ALLOWED_SUPPRESSED_OPTIONS:
                        violations.append(f"utq {cmd_name}: unexpected hidden SUPPRESS option {opt!r}")
        self.assertEqual(violations, [], "Hidden/removed CLI flag violations:\n" + "\n".join(violations))

    def test_no_magic_suffix_slices_in_prod_or_tools(self) -> None:
        magic_slice_rx = re.compile(r"\[:-(?:3|4|6|8|15|19)\]")
        violations: list[str] = []
        for scan_root in (UTQ_ROOT / "python" / "utq", UTQ_ROOT / "tools"):
            for path in sorted(scan_root.rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                rel = path.relative_to(UTQ_ROOT).as_posix()
                for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    if magic_slice_rx.search(line):
                        violations.append(f"{rel}:{lineno}: {line.strip()}")
        self.assertEqual(
            violations,
            [],
            "Replace magic suffix slices with .removesuffix() or named suffix constants:\n" + "\n".join(violations),
        )

    def test_repacker_cli_contract(self) -> None:
        tools_dir = str(UTQ_ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import repack_wire_names as rwn

        rp = rwn.build_parser()
        opts = [opt for act in rp._actions for opt in act.option_strings]
        self.assertIn("-o", opts)
        self.assertIn("--output", opts)
        self.assertNotIn("--out", opts)
        self.assertNotIn("--out-dir", opts)
        help_text = rp.format_help()
        self.assertIn("--output", help_text)
        self.assertNotRegex(help_text, r"(?<![A-Za-z0-9_-])--out(?![A-Za-z0-9_-])")


if __name__ == "__main__":
    unittest.main()
