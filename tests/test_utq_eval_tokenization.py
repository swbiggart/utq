# SPDX-License-Identifier: Apache-2.0
"""UTQ eval tokenization tests."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock
import warnings

from test_utq_eval import (
    HAS_TORCH,
    UTQ_ROOT,
    _FakeChatTokenizer,
)


class TestTokenizationAndBosHygiene(unittest.TestCase):
    """Verify `apply_chat_template` span masking and strict `BOS <= 1` enforcement."""

    def test_wikitext_and_bos_invariant(self) -> None:
        from utq.eval import tokenize_wikitext_sequences

        tok = _FakeChatTokenizer()
        with tempfile.TemporaryDirectory() as td:
            wt = pathlib.Path(td) / "wt.txt"
            wt.write_text(" ".join(f"w{i}" for i in range(40)), encoding="utf-8")
            seqs = tokenize_wikitext_sequences(wt, tok, n_ctx=16, add_bos=True)
            self.assertEqual(len(seqs), 2)
            self.assertEqual(seqs[0]["bos_count"], 1)
            self.assertEqual(seqs[0]["input_ids"][0], tok.bos_token_id)
            self.assertEqual(seqs[0]["scored_positions"], list(range(8, 15)))

            # Duplicate BOS tokens in stream MUST fail closed
            bad_tok = _FakeChatTokenizer(inject_double_bos=True)
            with self.assertRaisesRegex(ValueError, "BOS invariant violated"):
                tokenize_wikitext_sequences(wt, bad_tok, n_ctx=16)

    def test_panel_apply_chat_template_and_trailing_newline_mask(self) -> None:
        from utq.eval import tokenize_panel_sequences

        tok = _FakeChatTokenizer()
        with tempfile.TemporaryDirectory() as td:
            panel = pathlib.Path(td) / "panel.jsonl"
            row = {
                "doc_id": "p-001",
                "domain": "code",
                "messages": [
                    {"role": "user", "content": "write add"},
                    {"role": "assistant", "content": "def add return"},
                ],
            }
            panel.write_text(json.dumps(row) + "\n", encoding="utf-8")
            seqs = tokenize_panel_sequences(panel, tok, max_len=256, enable_thinking=False)
            self.assertEqual(tok.last_enable_thinking, False)
            self.assertEqual(len(seqs), 1)
            s = seqs[0]
            self.assertEqual(s["doc_id"], "p-001")
            self.assertEqual(s["domain"], "code")
            self.assertEqual(s["bos_count"], 0)
            # Scored target tokens must be ["def", "add", "return", "<|im_end|>"] (excluding trailing "\n")
            scored_targets = [s["input_ids"][p + 1] for p in s["scored_positions"]]
            expected_targets = [
                tok._tok_id("def"),
                tok._tok_id("add"),
                tok._tok_id("return"),
                tok._tok_id("<|im_end|>"),
            ]
            self.assertEqual(scored_targets, expected_targets)

    def test_panel_chat_template_guard_and_dropped_empty_assistant_docs(self) -> None:
        from utq.eval import tokenize_panel_sequences

        class _NoTemplateTokenizer(_FakeChatTokenizer):
            chat_template = None

        with tempfile.TemporaryDirectory() as td:
            panel = pathlib.Path(td) / "panel.jsonl"
            rows = [
                {
                    "doc_id": "p-empty",
                    "domain": "chat",
                    "messages": [{"role": "user", "content": "only user turn"}],
                },
                {
                    "doc_id": "p-ok",
                    "domain": "code",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello world"},
                    ],
                },
            ]
            panel.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            # Missing chat_template fails closed by default
            no_tpl_tok = _NoTemplateTokenizer()
            with self.assertRaisesRegex(ValueError, "no `chat_template`"):
                tokenize_panel_sequences(panel, no_tpl_tok, max_len=256)

            # Explicit allow_fallback_chat_template emits warning & records dropped_empty_assistant_docs
            stats: dict[str, Any] = {}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                seqs = tokenize_panel_sequences(
                    panel, no_tpl_tok, max_len=256, allow_fallback_chat_template=True, stats_out=stats
                )
            self.assertEqual(len(seqs), 1)
            self.assertEqual(seqs[0]["doc_id"], "p-ok")
            self.assertEqual(stats["dropped_empty_assistant_docs"], 1)
            self.assertEqual(stats["dropped_doc_ids"], ["p-empty"])
            self.assertTrue(stats["used_fallback_chat_template"])
            self.assertGreaterEqual(len(caught), 2)


class TestUtqEvalCliDispatch(unittest.TestCase):
    """CLI help, argument parsing, missing-torch error, and zero-dependency lazy import verification."""

    def test_cli_help_subcommands_pure_stdlib(self) -> None:
        env = {"PYTHONPATH": str(UTQ_ROOT / "python"), "PATH": "/usr/bin:/bin"}
        for subcmd, expected_flags in (
            ("eval", ("--model", "--teacher", "--teacher-revision", "--wikitext", "--panel", "--label", "--output-json", "--output-md")),
            ("compare", ("REPORT_A", "REPORT_B", "--min-docs", "--bootstrap", "--seed", "--output-json", "--output-md")),
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "utq", subcmd, "--help"],
                capture_output=True,
                text=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, f"{subcmd} --help failed:\n{proc.stderr}")
            for flag in expected_flags:
                self.assertIn(flag, proc.stdout, f"{subcmd} --help missing {flag}")

    def test_eval_without_torch_exits_2_cleanly(self) -> None:
        from utq import cli
        from utq.eval import _collect_installed_versions

        vers = _collect_installed_versions()
        self.assertIn("python", vers)
        self.assertIn("utq", vers)
        self.assertTrue(vers["utq"])

        stderr_buf = io.StringIO()
        with (
            mock.patch.object(importlib.util, "find_spec", side_effect=lambda name: None if name == "torch" else object()),
            contextlib.redirect_stderr(stderr_buf),
        ):
            rc = cli.main(["eval", "--model", "org/M-UTQ", "--teacher", "org/M", "--wikitext", "wt.txt"])
        self.assertEqual(rc, 2)
        err = stderr_buf.getvalue()
        self.assertIn("missing required dependency 'torch'", err)
        self.assertIn('pip install "utq[hf]"', err)
        self.assertNotIn("Traceback", err)

    def test_importing_eval_and_cli_loads_no_ml_deps(self) -> None:
        from utq import cli, eval as utq_eval

        self.assertTrue(callable(utq_eval.register_cli))
        parser = cli.build_parser()
        ns_eval = parser.parse_args(["eval", "--model", "org/M-UTQ", "--teacher", "org/M", "--wikitext", "wt.txt"])
        self.assertEqual(ns_eval.cmd, "eval")
        self.assertEqual(ns_eval.model, "org/M-UTQ")
        ns_cmp = parser.parse_args(["compare", "a.json", "b.json"])
        self.assertEqual(ns_cmp.cmd, "compare")
        self.assertEqual(ns_cmp.min_docs, 10)
        for forbidden in ("torch", "transformers", "safetensors"):
            if not HAS_TORCH:
                self.assertNotIn(forbidden, sys.modules)


if __name__ == "__main__":
    unittest.main()
