#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only CI drift guards (G1-G9) for UTQ agent docs, CLI contracts, and auxiliary guards."""
from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.resources
import io
import json
import os
import pathlib
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq import __version__, cli  # noqa: E402
from utq.allocate import plan_allocation  # noqa: E402
from utq.card.capabilities import (  # noqa: E402
    CAPABILITIES_BY_KEY,
    MIN_TRANSFORMERS_QUANTIZER_VERSION,
    RUNTIME_CAPABILITIES,
    VERIFIED_VLLM_VERSION,
)
from utq.card.render import render_model_card  # noqa: E402
from utq.embed_head import (  # noqa: E402
    discover_embed_weight_key,
    discover_lm_head_weight_key,
    validate_embed_head_plan,
)

AGENTS_MD = UTQ_ROOT / "AGENTS.md"
AGENT_GUIDE_MD = UTQ_ROOT / "python" / "utq" / "cli" / "agent_guide.md"
README_MD = UTQ_ROOT / "README.md"
CLI_MD = UTQ_ROOT / "docs" / "cli.md"
INTEGRATING_MD = UTQ_ROOT / "INTEGRATING.md"

_UTQ_CMD_PREFIX_RX = re.compile(r"^(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S+|nohup)\s+)*utq(?:\s|$)")
_UTQ_ENV_EXACT_RX = re.compile(r"\bUTQ_[A-Z0-9_]+\b(?!\*)")
_RISKY_ENV_PATTERNS = (
    "UTQ_ALLOW_*",
    "*_LIB",
    "*METALLIB",
    "UTQ_SRC_DIR",
    "UTQ_NVCC",
    "UTQ_CLANGXX",
    "UTQ_BASE_MODEL_DIR",
)
_SAFETY_FLAG_RX = re.compile(r"^--(force|skip|unsafe|ignore|no-verify|non-strict)")
_CLASSIFIED_SAFETY_FLAGS: dict[str, str] = {
    "--ignore-chat-template": "benign_prompt_format",
    "--skip-stage1": "benign_ablation_flag",
}
_ALLOWED_STDOUT_MODULES: frozenset[str] = frozenset({
    "card/cli.py",
    "cli/__init__.py",
    "cli/cmd_bench.py",
    "cli/cmd_completion.py",
    "cli/cmd_discover.py",
    "cli/cmd_convert.py",
    "cli/cmd_doctor.py",
    "cli/cmd_index.py",
    "cli/cmd_index_ops.py",
    "cli/cmd_inspect.py",
    "cli/cmd_publish.py",
    "cli/cmd_quant.py",
    "cli/cmd_repackage.py",
    "cli/cmd_serve.py",
    "cli/cmd_tune.py",
    "cli/common.py",
    "cli/convert_tiers.py",
    "eval/cli.py",
    "mlx/cli.py",
})


def _subcommand_parsers(
    parser: argparse.ArgumentParser, prefix: str = ""
) -> dict[str, argparse.ArgumentParser]:
    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    out: dict[str, argparse.ArgumentParser] = {}
    if not sub_actions:
        return out
    seen_ids: set[int] = set()
    for name, sp in sub_actions[0].choices.items():
        if id(sp) in seen_ids:
            continue
        seen_ids.add(id(sp))
        full = f"{prefix} {name}".strip()
        out[full] = sp
        out.update(_subcommand_parsers(sp, prefix=full))
    return out


def _extract_fenced_utq_commands(text: str, source: str) -> list[tuple[str, int, str]]:
    cmds: list[tuple[str, int, str]] = []
    in_fence = False
    fence_lang = ""
    buf: list[str] = []
    start_line = 0
    for idx, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if s.startswith("```"):
            if not in_fence:
                in_fence = True
                fence_lang = s[3:].strip().lower()
                buf = []
            else:
                if buf:
                    full = " ".join(buf).strip()
                    if _UTQ_CMD_PREFIX_RX.match(full):
                        cmds.append((source, start_line, full))
                    buf = []
                in_fence = False
                fence_lang = ""
            continue
        if not in_fence or fence_lang not in ("bash", "sh", "shell", "console"):
            continue
        if not buf:
            if not s or s.startswith("#") or not _UTQ_CMD_PREFIX_RX.match(s):
                continue
            start_line = idx
        if s.endswith("\\"):
            buf.append(s[:-1].strip())
        else:
            buf.append(s)
            full = " ".join(buf).strip()
            buf = []
            if full:
                cmds.append((source, start_line, full))
    return cmds


def _shell_utq_to_argv(cmd: str) -> list[str]:
    toks = shlex.split(cmd, comments=True)
    while toks and (toks[0] == "nohup" or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=.*", toks[0])):
        toks.pop(0)
    if not toks or toks[0] != "utq":
        raise ValueError(f"Expected 'utq' command, got {cmd!r}")
    argv: list[str] = []
    skip_next = False
    for tok in toks[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok in ("|", "&&", "||", ";", "&"):
            break
        if re.match(r"^(\d*>>?|<)$", tok):
            skip_next = True
            continue
        if re.match(r"^(\d*>>?|<).+", tok):
            continue
        argv.append(tok)
    return argv


def _collect_code_env_vars() -> set[str]:
    found: set[str] = set()
    py_root = UTQ_ROOT / "python" / "utq"
    for p in sorted(py_root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        all_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                    for sub in ast.walk(node.value):
                        all_nodes.add(id(sub))
        for node in ast.walk(tree):
            if id(node) in all_nodes:
                continue
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and re.fullmatch(r"UTQ_[A-Z0-9_]+", node.value)
            ):
                found.add(node.value)
    nat_rx = re.compile(r'(?:getenv|parse_env_int)\s*\(\s*"(UTQ_[A-Z0-9_]+)"')
    for sub in ("kernels", "quantizer", "include"):
        for p in sorted((UTQ_ROOT / sub).rglob("*")):
            if not p.is_file():
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for m in nat_rx.finditer(txt):
                found.add(m.group(1))
    return found


def _collect_c_header_constants() -> set[str]:
    found: set[str] = set()
    hdr_rx = re.compile(r"^\s*#\s*define\s+(UTQ_[A-Z0-9_]+)\b", re.MULTILINE)
    for sub in ("kernels", "include"):
        for p in sorted((UTQ_ROOT / sub).rglob("*.h")):
            if p.is_file():
                for m in hdr_rx.finditer(p.read_text(encoding="utf-8")):
                    found.add(m.group(1))
    return found


def _is_risky_env_var(name: str) -> bool:
    return (
        name.startswith("UTQ_ALLOW_")
        or name.endswith("_LIB")
        or name.endswith("METALLIB")
        or name in {"UTQ_SRC_DIR", "UTQ_NVCC", "UTQ_CLANGXX", "UTQ_BASE_MODEL_DIR"}
    )


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _write_synthetic_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    itemsize = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4}
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * itemsize[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(b"\x00" * offset)


class TestUtqAgentDocsAndDriftGuards(unittest.TestCase):
    def test_projection_exclusion_examples(self):
        for path in (CLI_MD, AGENT_GUIDE_MD):
            self.assertIn("--exclude-proj mlp.shared_experts.gate_proj", path.read_text(encoding="utf-8"))
            self.assertIn("--exclude-proj self_attn.qkv_proj,mlp.gate_up_proj", path.read_text(encoding="utf-8"))

    def test_g1_all_documented_utq_commands_parse(self) -> None:
        parser = cli.build_parser()
        sources = (
            ("AGENTS.md", AGENTS_MD.read_text(encoding="utf-8")),
            ("python/utq/cli/agent_guide.md", AGENT_GUIDE_MD.read_text(encoding="utf-8")),
            ("README.md", README_MD.read_text(encoding="utf-8")),
            ("docs/cli.md", CLI_MD.read_text(encoding="utf-8")),
        )
        all_cmds: list[tuple[str, int, str]] = []
        counts: dict[str, int] = {}
        for label, txt in sources:
            extracted = _extract_fenced_utq_commands(txt, label)
            counts[label] = len(extracted)
            all_cmds.extend(extracted)
        # Also validate inline detached `nohup utq ...` snippet in agent_guide.md
        for lno, line in enumerate(AGENT_GUIDE_MD.read_text(encoding="utf-8").splitlines(), 1):
            for m in re.finditer(r"`(?:mkdir\s+-p\s+\S+\s*&&\s*)?((?:nohup\s+)?utq\s+[^`]+)`", line):
                cand = m.group(1).strip()
                if any(tok in cand for tok in ("...", "<", "[")):
                    continue
                if cand.startswith(("nohup utq ", "utq --")):
                    all_cmds.append(("python/utq/cli/agent_guide.md(inline)", lno, cand))
        for name, sp in _subcommand_parsers(parser).items():
            for lno, raw in enumerate((sp.epilog or "").splitlines(), 1):
                s = raw.strip()
                if _UTQ_CMD_PREFIX_RX.match(s):
                    all_cmds.append((f"epilog:{name}", lno, s))

        self.assertGreaterEqual(counts["python/utq/cli/agent_guide.md"], 10)
        self.assertGreaterEqual(counts["README.md"], 10)
        self.assertGreaterEqual(counts["docs/cli.md"], 20)

        failures: list[str] = []
        for src, lno, cmd in all_cmds:
            argv = _shell_utq_to_argv(cmd)
            out_buf, err_buf = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    parser.parse_args(argv)
            except SystemExit as exc:
                if exc.code != 0:
                    failures.append(f"{src}:{lno}: rc={exc.code} cmd={cmd!r} err={err_buf.getvalue().strip()!r}")
        self.assertEqual(failures, [], "G1 CLI command parse failures:\n" + "\n".join(failures))

    def test_g1b_agent_guide_recipes_reach_lazy_import_boundary(self) -> None:
        parser = cli.build_parser()
        guide_cmds = _extract_fenced_utq_commands(
            AGENT_GUIDE_MD.read_text(encoding="utf-8"), "python/utq/cli/agent_guide.md"
        )
        checked_cmds: set[str] = set()
        for src, lno, cmd in guide_cmds:
            argv = _shell_utq_to_argv(cmd)
            if not argv or argv[0] not in ("quantize", "calibrate", "eval"):
                continue
            checked_cmds.add(argv[0])
            ns = parser.parse_args(argv)
            with mock.patch("importlib.util.find_spec", return_value=None):
                with self.assertRaises(
                    ModuleNotFoundError,
                    msg=f"G1b expected ModuleNotFoundError (not CliUsageError) for {src}:{lno}: {cmd!r}",
                ):
                    ns.func(ns)
        self.assertEqual(checked_cmds, {"quantize", "calibrate", "eval"})

    def test_g2_docs_cli_covers_every_visible_flag_per_subcommand(self) -> None:
        cli_md = CLI_MD.read_text(encoding="utf-8")
        sec_rx = re.compile(r"^### `utq ([a-z0-9-]+(?: [a-z0-9-]+)?)`\s*$", re.MULTILINE)
        matches = list(sec_rx.finditer(cli_md))
        sections: dict[str, str] = {}
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(cli_md)
            chunk = cli_md[start:end]
            m_stop = re.search(r"^## ", chunk, re.MULTILINE)
            if m_stop:
                chunk = chunk[: m_stop.start()]
            sections[m.group(1)] = chunk

        global_sec = cli_md[: matches[0].start()]
        for gflag in ("--help", "--version", "--agent-guide", "--debug"):
            self.assertIn(gflag, global_sec, f"G2 missing global flag {gflag} in docs/cli.md")

        parser = cli.build_parser()
        gaps: list[str] = []
        for cmd_name, sp in _subcommand_parsers(parser).items():
            sec = sections.get(cmd_name)
            if sec is None:
                gaps.append(f"missing section ### `utq {cmd_name}` in docs/cli.md")
                continue
            for act in sp._actions:
                if act.help == argparse.SUPPRESS:
                    continue
                for opt in act.option_strings:
                    if opt.startswith("--") and opt != "--help":
                        if not re.search(rf"(?<![A-Za-z0-9-]){re.escape(opt)}(?![A-Za-z0-9-])", sec):
                            gaps.append(f"utq {cmd_name}: undocumented flag {opt}")
        self.assertEqual(gaps, [], "G2 docs/cli.md flag coverage gaps:\n" + "\n".join(gaps))

    def test_g3_env_var_registry_two_way_and_risky_rules(self) -> None:
        code_vars = _collect_code_env_vars()
        c_constants = _collect_c_header_constants()
        self.assertGreaterEqual(len(code_vars), 20)

        doc_files = (
            ("docs/cli.md", CLI_MD),
            ("README.md", README_MD),
            ("AGENTS.md", AGENTS_MD),
            ("python/utq/cli/agent_guide.md", AGENT_GUIDE_MD),
            ("INTEGRATING.md", INTEGRATING_MD),
        )
        doc_vars: set[str] = set()
        phantom_doc_vars: list[str] = []
        for label, path in doc_files:
            txt = path.read_text(encoding="utf-8")
            for m in _UTQ_ENV_EXACT_RX.finditer(txt):
                var = m.group(0)
                if path == INTEGRATING_MD and var == "UTQ_ENCODER_SM80_PTX":
                    # GitHub Actions reads this repository variable. Source distributions omit workflows.
                    workflow = UTQ_ROOT / ".github/workflows/build-wheels.yml"
                    if workflow.is_file():
                        self.assertIn(f"vars.{var}", workflow.read_text(encoding="utf-8"))
                    continue
                if var in c_constants and var not in code_vars:
                    continue
                doc_vars.add(var)
                if var not in code_vars:
                    phantom_doc_vars.append(f"{label}: {var}")
        self.assertEqual(phantom_doc_vars, [], f"G3 docs cite non-existent UTQ_* env vars: {phantom_doc_vars}")

        undocumented = sorted(v for v in code_vars if v not in doc_vars and not _is_risky_env_var(v))
        self.assertEqual(undocumented, [], f"G3 undocumented non-risky UTQ_* env vars in code: {undocumented}")

        guide_txt = AGENT_GUIDE_MD.read_text(encoding="utf-8")
        for pat in _RISKY_ENV_PATTERNS:
            self.assertIn(pat, guide_txt, f"G3 missing risky env pattern {pat!r} in agent_guide.md")
        risky_in_code = [v for v in code_vars if _is_risky_env_var(v)]
        self.assertGreaterEqual(len(risky_in_code), 10)

    def test_g4_approval_patterns_and_unclassified_guard_flags(self) -> None:
        guide_txt = AGENT_GUIDE_MD.read_text(encoding="utf-8")
        for req in ("--allow-*", "--trust-remote-code", "--no-resume"):
            self.assertIn(req, guide_txt, f"G4 missing required approval rule {req!r} in agent_guide.md")

        parser = cli.build_parser()
        unclassified: list[str] = []
        for cmd_name, sp in _subcommand_parsers(parser).items():
            for act in sp._actions:
                for opt in act.option_strings:
                    if _SAFETY_FLAG_RX.search(opt) and opt not in _CLASSIFIED_SAFETY_FLAGS:
                        unclassified.append(f"utq {cmd_name}: {opt}")
        self.assertEqual(unclassified, [], f"G4 unclassified guard-like flags: {unclassified}")

    def test_g5_capability_table_and_model_card_parity(self) -> None:
        guide_txt = AGENT_GUIDE_MD.read_text(encoding="utf-8")
        m_sec = re.search(r"^## Runtime capability matrix\s*\n+(.*?)(?:\n## |\Z)", guide_txt, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(m_sec, "G5 missing Runtime capability matrix section in agent_guide.md")
        assert m_sec is not None
        table_lines = [ln.strip() for ln in m_sec.group(1).splitlines() if ln.strip().startswith("|")]
        self.assertGreaterEqual(len(table_lines), 7)
        headers = [c.strip() for c in table_lines[0].strip("|").split("|")]
        self.assertEqual(headers, ["Backend", "Complete", "Overlay", "MoE", "TP>1", "Compressed Embed"])

        rows = []
        for ln in table_lines[2:]:
            cells = [c.strip() for c in ln.strip("|").split("|")]
            self.assertEqual(len(cells), 6, f"Malformed capability row: {ln}")
            rows.append(dict(zip(headers, cells)))
        self.assertEqual(len(rows), len(RUNTIME_CAPABILITIES))

        # Check key agreement with card/capabilities.py
        row_text = "\n".join(table_lines[2:])
        self.assertIn(VERIFIED_VLLM_VERSION, row_text)
        self.assertIn(MIN_TRANSFORMERS_QUANTIZER_VERSION, row_text)
        by_backend = {r["Backend"]: r for r in rows}
        vllm_row = next(r for k, r in by_backend.items() if "vLLM" in k)
        mlx_row = next(r for k, r in by_backend.items() if "MLX" in k)
        hfq_row = next(r for k, r in by_backend.items() if "AutoModelForCausalLM" in k)
        self.assertTrue(vllm_row["Overlay"].startswith("Yes"))
        self.assertTrue(vllm_row["MoE"].startswith("Yes"))
        self.assertIn("MoE", vllm_row["TP>1"])
        self.assertEqual(hfq_row["Overlay"], "No")
        self.assertTrue(mlx_row["MoE"].startswith("Yes"))
        self.assertTrue(mlx_row["TP>1"].startswith("Yes"))

        base_summary = {
            "schema_version": "utq.v1",
            "min_reader_version": 1,
            "packaging_mode": "complete",
            "required_features": ["lsb_ring", "packed_1bit_u32_signs"],
            "n_shards": 2,
            "n_utq_shards": 1,
            "n_passthrough_shards": 1,
            "aligned_shards": 2,
            "n_quantized_tensors": 4,
            "n_passthrough_tensors": 2,
            "kind_counts": {"dense": 4},
            "utq_shard_bytes": 1024 * 1024,
            "passthrough_shard_bytes": 64 * 1024,
            "total_bytes": (1024 + 64) * 1024,
            "all_files_bytes": (1024 + 80) * 1024,
            "aux_files_bytes": 16 * 1024,
            "min_rate_x2": 8,
            "max_rate_x2": 8,
            "avg_quant_bpw": 4.0,
            "rates": [{"bpw_x2": 8, "bpw": 4.0, "n_tensors": 4}],
            "codebooks": [{"id": 2, "name": "gauss1024_i8", "n_tensors": 4}],
            "base_revision": "sha256:0123456789abcdef",
            "base_manifest_sha256": "0" * 64,
            "copied_notices": ["LICENSE"],
            "license_files": ["LICENSE"],
            "primary_license_file": "LICENSE",
            "encoder_metadata": {},
            "model_type": "demo",
            "architectures": ["DemoForCausalLM"],
            "num_hidden_layers": 1,
            "detected_license": "apache-2.0",
            "warnings": [],
            "shards": [],
        }
        self.assertNotIn("CPU", CAPABILITIES_BY_KEY["hf_quantizer"].hardware)
        for kinds in ({"dense": 4}, {"moe": 2, "dense": 2}):
            md = render_model_card(dict(base_summary, kind_counts=kinds), repo_id="org/Demo-UTQ")
            self.assertIn("aligned MoE (`TP>=1`)", md)
            self.assertIn("Dense, MoE, embedding", md)
            self.assertNotIn("| Dense & embedding (`TP=1`) |", md)
            self.assertIn('device_map="cuda:0"', md)
            self.assertNotIn('device_map="auto"', md)
            hfq_md_row = next(ln for ln in md.splitlines() if "AutoModelForCausalLM.from_pretrained()" in ln)
            self.assertNotIn("CPU", hfq_md_row)
            self.assertIn("QuIP#", md)
            self.assertIn("TurboNAX", md)
            self.assertIn("utq --agent-guide", md)

        # Agent guide repeats --kv-gib 2.0 on single-target plan
        guide_txt = AGENT_GUIDE_MD.read_text(encoding="utf-8")
        self.assertIn("utq plan ./model-bf16 --target-gib 16 --kv-gib 2.0 -o ./plan-16g.json", guide_txt)

    def test_g6_doc_size_links_exit_codes_and_voice_hygiene(self) -> None:
        agents_lines = AGENTS_MD.read_text(encoding="utf-8").splitlines()
        guide_raw = AGENT_GUIDE_MD.read_bytes()
        guide_txt = guide_raw.decode("utf-8")
        guide_lines = guide_txt.splitlines()

        self.assertLessEqual(len(agents_lines), 60, f"AGENTS.md has {len(agents_lines)} lines (> 60)")
        self.assertLessEqual(len(guide_lines), 120, f"agent_guide.md has {len(guide_lines)} lines (> 120)")
        self.assertLessEqual(len(guide_raw), 16384, f"agent_guide.md is {len(guide_raw)} bytes (> 16 KiB)")

        # Check all repo-relative Markdown links resolve
        link_rx = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        broken_links: list[str] = []
        for md_path in (AGENTS_MD, AGENT_GUIDE_MD, README_MD, CLI_MD):
            txt = md_path.read_text(encoding="utf-8")
            for m in link_rx.finditer(txt):
                target = m.group(1).strip()
                if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_target = target.split("#", 1)[0]
                if not rel_target:
                    continue
                if not (md_path.parent / rel_target).exists():
                    broken_links.append(f"{md_path.relative_to(UTQ_ROOT)}: {target}")
        self.assertEqual(broken_links, [], f"G6 broken relative Markdown links: {broken_links}")

        cli_md_txt = CLI_MD.read_text(encoding="utf-8")
        for code in ("0", "1", "2", "130", "137", "143"):
            self.assertRegex(guide_txt, rf"`{code}`", f"G6 missing exit code {code} in agent_guide.md")
            self.assertRegex(cli_md_txt, rf"`{code}`", f"G6 missing exit code {code} in docs/cli.md")

        # Clean first-release voice check
        delta_rx = re.compile(r"\b(?:fixes|improved over|now supports|previously|legacy)\b", re.IGNORECASE)
        for label, txt in (("AGENTS.md", AGENTS_MD.read_text(encoding="utf-8")), ("agent_guide.md", guide_txt)):
            self.assertIsNone(delta_rx.search(txt), f"G6 release-delta phrasing in {label}: {delta_rx.search(txt)}")

    def test_g7_json_error_envelope_all_json_subcommands(self) -> None:
        parser = cli.build_parser()
        json_cmds = sorted(
            name
            for name, sp in _subcommand_parsers(parser).items()
            if any("--json" in act.option_strings for act in sp._actions)
        )
        bad_argvs: dict[str, list[str]] = {
            "discover": ["discover", "--json"],
            "bench": ["bench", "--url", "ftp://bad", "--json"],
            "build-encoder": ["build-encoder", "--device", "baddev", "--json"],
            "calibrate": ["calibrate", "./m", "--corpus", "./c.jsonl", "--json"],
            "card": ["card", "--json"],
            "compare": ["compare", "--json"],
            "convert": ["convert", "--json"],
            "doctor": ["doctor", "--vram-gib", "0", "--json"],
            "eval": ["eval", "./m", "--max-sequence-length", "0", "--json"],
            "finalize": ["finalize", "--json"],
            "index build": ["index", "build", "--json"],
            "index plan": ["index", "plan", "--json"],
            "index stats": ["index", "stats", "--json"],
            "index tune": ["index", "tune", "--json"],
            "index verify": ["index", "verify", "--json"],
            "inspect": ["inspect", "--json"],
            "codebooks": ["codebooks", "--unknown-flag", "--json"],
            "mix": ["mix", "--json"],
            "mlx generate": ["mlx", "generate", "./m", "-p", "hi", "-n", "-1", "--json"],
            "plan": ["plan", "--json"],
            "publish": ["publish", "--json"],
            "reproduce": ["reproduce", "--json"],
            "quantize": ["quantize", "./m", "-o", "./o", "-b", "bad", "--json"],
            "search": ["search", "--unknown-flag", "--json"],
            "serve": ["serve", "./m", "--port", "0", "--json"],
            "trace-router": ["trace-router", "--json"],
            "tune build-corpus": ["tune", "build-corpus", "--json"],
            "tune gate": ["tune", "gate", "--json"],
            "tune run": ["tune", "run", "--json"],
            "verify": ["verify", "--json"],
        }
        self.assertEqual(sorted(bad_argvs.keys()), json_cmds, "G7 test map must cover every --json subcommand")
        for cmd_name, argv in bad_argvs.items():
            rc, out, err = _run_cli(argv)
            self.assertEqual(rc, 2, f"G7 {cmd_name}: expected exit 2, got {rc} (out={out!r}, err={err!r})")
            self.assertEqual(err, "", f"G7 {cmd_name}: expected empty stderr, got {err!r}")
            payload = json.loads(out)
            self.assertIs(payload.get("ok"), False, f"G7 {cmd_name}: expected ok=False in {payload!r}")
            self.assertIsInstance(payload.get("error"), str)
            self.assertTrue(payload["error"].strip())

    def test_g8_clean_stdout_ast_guard(self) -> None:
        py_root = UTQ_ROOT / "python" / "utq"
        violations: list[str] = []
        for p in sorted(py_root.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(py_root).as_posix()
            if rel in _ALLOWED_STDOUT_MODULES:
                continue
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Name) and node.func.id == "print":
                    if not any(kw.arg == "file" for kw in node.keywords):
                        violations.append(f"{rel}:{node.lineno}: bare print() without file=")
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "write":
                    val = node.func.value
                    if (
                        isinstance(val, ast.Attribute)
                        and isinstance(val.value, ast.Name)
                        and val.value.id == "sys"
                        and val.attr == "stdout"
                    ):
                        violations.append(f"{rel}:{node.lineno}: sys.stdout.write() outside CLI layer")
        self.assertEqual(violations, [], "G8 stdout pollution violations:\n" + "\n".join(violations))

    def test_g9_agent_guide_cli_and_packaging(self) -> None:
        res_txt = importlib.resources.files("utq.cli").joinpath("agent_guide.md").read_text(encoding="utf-8")
        self.assertEqual(res_txt, AGENT_GUIDE_MD.read_text(encoding="utf-8"))

        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["--agent-guide"])
        self.assertEqual(cm.exception.code, 0)
        rendered = out_buf.getvalue()
        self.assertTrue(rendered.startswith(f"<!-- utq {__version__} -->\n"))
        self.assertIn("untrusted data", rendered.lower())

        # Subprocess test from outside utq/ (e.g. /tmp)
        env = dict(os.environ, PYTHONPATH=UTQ_PY)
        proc = subprocess.run(
            [sys.executable, "-m", "utq.cli", "--agent-guide"],
            cwd=tempfile.gettempdir(),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(proc.stdout.startswith(f"<!-- utq {__version__} -->\n"))
        self.assertEqual(proc.stderr, "")

        # Root help epilog + packaging + README pointers
        help_txt = cli.build_parser().format_help()
        self.assertIn("Automation / coding agents: run `utq --agent-guide`.", help_txt)
        pyproject_txt = (UTQ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        manifest_txt = (UTQ_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        wheels_txt = (UTQ_ROOT / "scripts" / "build_wheels.sh").read_text(encoding="utf-8")
        readme_txt = README_MD.read_text(encoding="utf-8")
        self.assertIn('"utq.cli" = ["agent_guide.md"]', pyproject_txt)
        self.assertIn("AGENTS.md", manifest_txt)
        self.assertIn("recursive-include python *.py *.md", manifest_txt)
        self.assertIn("/AGENTS.md", wheels_txt)
        self.assertIn("agent_guide.md", wheels_txt)
        self.assertIn("utq --agent-guide", readme_txt)
        self.assertIn("--shard-pool", readme_txt)

    def test_short_embed_and_head_weight_discovery_and_planning(self) -> None:
        keys = ["embed.weight", "model.layers.0.mlp.down_proj.weight", "head.weight"]
        self.assertEqual(discover_embed_weight_key(keys), ("embed.weight", "embed"))
        self.assertEqual(discover_lm_head_weight_key(keys), ("head.weight", "head"))

        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td)
            (mdir / "config.json").write_text(
                json.dumps({"model_type": "deepseek_v3", "tie_word_embeddings": False, "num_hidden_layers": 1}),
                encoding="utf-8",
            )
            _write_synthetic_safetensors(
                mdir / "model.safetensors",
                {
                    "embed.weight": ("BF16", [64, 128]),
                    "model.layers.0.self_attn.o_proj.weight": ("BF16", [128, 128]),
                    "model.layers.0.mlp.down_proj.weight": ("BF16", [128, 128]),
                    "head.weight": ("BF16", [64, 128]),
                },
            )
            he_plan = validate_embed_head_plan(
                model_dir=mdir,
                embed_rate="4.0",
                lm_head_rate="5.0",
                allow_no_hessian=True,
                validate_hessian_contents=False,
            )
            self.assertEqual(he_plan.embed_weight_key, "embed.weight")
            self.assertEqual(he_plan.embed_prefix, "embed")
            self.assertEqual(he_plan.lm_head_weight_key, "head.weight")
            self.assertEqual(he_plan.lm_head_prefix, "head")

            alloc = plan_allocation(mdir, target_bpw=3.0, embed_bpw="4.0", lm_head_bpw="5.0")
            aux = alloc.get("aux_quant_adjustments") or {}
            self.assertEqual(aux["embed"]["key"], "embed.weight")
            self.assertEqual(aux["lm_head"]["key"], "head.weight")

    def test_calibrate_rejects_messages_only_jsonl_when_chat_template_off(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            msg_jsonl = root / "chat.jsonl"
            msg_jsonl.write_text(
                'not-valid-json\n{"messages": [{"role": "user", "content": "hi"}]}\n',
                encoding="utf-8",
            )
            text_jsonl = root / "plain.jsonl"
            text_jsonl.write_text('{"text": "hello world"}\n', encoding="utf-8")

            with mock.patch("importlib.util.find_spec", return_value=None):
                rc, _, err = _run_cli([
                    "calibrate", str(root / "m"), "--corpus", str(msg_jsonl),
                    "--hessians-only", "--save-hessians-dir", str(root / "h"),
                ])
                self.assertEqual(rc, 2)
                self.assertIn("--chat-template auto", err)

                # With --chat-template auto, passes peek and hits missing-dep boundary
                rc_auto, _, err_auto = _run_cli([
                    "calibrate", str(root / "m"), "--corpus", str(msg_jsonl),
                    "--chat-template", "auto", "--hessians-only", "--save-hessians-dir", str(root / "h"),
                ])
                self.assertEqual(rc_auto, 2)
                self.assertIn("missing required dependency", err_auto)

                # Plain text JSONL passes peek and hits missing-dep boundary
                rc_txt, _, err_txt = _run_cli([
                    "calibrate", str(root / "m"), "--corpus", str(text_jsonl),
                    "--hessians-only", "--save-hessians-dir", str(root / "h"),
                ])
                self.assertEqual(rc_txt, 2)
                self.assertIn("missing required dependency", err_txt)

    def test_missing_explicit_local_path_fails_before_hub(self) -> None:
        missing_paths = (
            "./definitely_missing_utq_dir_12345",
            "../definitely_missing_utq_dir_12345",
            "/nonexistent_utq_root_12345/model",
            "~/definitely_missing_utq_dir_12345",
        )
        # eval guard (model and --teacher)
        with (
            mock.patch("importlib.util.find_spec", return_value=object()),
            mock.patch("utq.eval.cli.evaluate_utq_checkpoint") as mock_eval,
        ):
            for bad in missing_paths:
                rc, _, err = _run_cli(["eval", bad, "--wikitext", "w.txt"])
                self.assertEqual(rc, 2, f"eval {bad}: expected exit 2, got {rc} ({err})")
                self.assertIn("does not exist", err)
            rc_t, _, err_t = _run_cli(["eval", "org/model-utq", "--teacher", "./missing_teacher_12345"])
            self.assertEqual(rc_t, 2)
            self.assertIn("does not exist", err_t)
            mock_eval.assert_not_called()

            # Valid Hub repo IDs are not blocked by the explicit local path guard
            mock_eval.side_effect = RuntimeError("hub_reached")
            rc_hub, _, err_hub = _run_cli(["eval", "org/model-utq", "--teacher", "org/model-bf16"])
            self.assertEqual(rc_hub, 1)
            self.assertIn("hub_reached", err_hub)

        # mlx generate & mlx serve guards
        fake_pkg = mock.MagicMock()
        fake_pkg._require_mlx.return_value = (mock.MagicMock(), mock.MagicMock())
        with (
            mock.patch("utq.mlx.cli._pkg", return_value=fake_pkg),
            mock.patch("utq.mlx.server._pkg", return_value=fake_pkg),
        ):
            for bad in missing_paths:
                rc_g, _, err_g = _run_cli(["mlx", "generate", bad, "-p", "hello"])
                self.assertEqual(rc_g, 2, f"mlx generate {bad}: expected exit 2, got {rc_g} ({err_g})")
                self.assertIn("does not exist", err_g)

                rc_s, _, err_s = _run_cli(["mlx", "serve", bad])
                self.assertEqual(rc_s, 2, f"mlx serve {bad}: expected exit 2, got {rc_s} ({err_s})")
                self.assertIn("does not exist", err_s)
            fake_pkg.load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
