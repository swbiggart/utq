# SPDX-License-Identifier: Apache-2.0
"""Offline calibration chat rendering and CLI tests."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from utq import cli
from utq.calibrate import CalibrationConfig, load_calibration_tokens
from utq.calibrate.data import _extract_jsonl_text


class CalibrationToolTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {"role": "user", "content": "Who wrote this?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "author_of", "arguments": {"book": "Emma"}}}
            ]},
            {"role": "tool", "content": "Jane Austen"},
        ]
        self.tools = [{"type": "function", "function": {"name": "author_of", "description": "Look up a book"}}]
        self.row = {"messages": self.messages, "tools": self.tools}
        self.native = "<|im_start|>system\nauthor_of<|im_end|>\n<|im_start|>assistant\nauthor_of(Emma)"
        self.tok = Mock(chat_template="chat")
        self.tok.apply_chat_template.return_value = self.native

    def test_native_tools_and_off(self):
        for mode in ("auto", "on"):
            self.assertEqual(_extract_jsonl_text(self.row, self.tok, mode), self.native)
            self.tok.apply_chat_template.assert_called_once_with(
                self.messages, tools=self.tools, tokenize=False, add_generation_prompt=False
            )
            self.tok.reset_mock()
        self.assertEqual(_extract_jsonl_text(self.row, self.tok, "off"), "")
        self.assertEqual(_extract_jsonl_text(dict(self.row, text="plain"), self.tok, "off"), "plain")
        self.tok.apply_chat_template.assert_not_called()
        with self.assertRaisesRegex(ValueError, "tools"):
            _extract_jsonl_text(dict(self.row, tools="invalid"), self.tok, "auto")

    def test_system_instructions_survive_tool_preamble(self):
        self.messages.insert(0, {"role": "system", "content": "Be brief."})
        self.tok.apply_chat_template.return_value = "<|im_start|>system\nBe brief.<|im_end|>\n" + self.native
        rendered = _extract_jsonl_text(self.row, self.tok, "auto")
        self.assertEqual(rendered.count("<|im_start|>system"), 1)
        self.assertIn("Be brief.", rendered)
        self.assertIn("author_of(Emma)", rendered)
        self.assertEqual(self.messages[0]["role"], "system")
        plain_chat = {"messages": [{"role": "system", "content": "A"}, {"role": "user", "content": "Hi"}]}
        self.tok.apply_chat_template.return_value = (
            "<|im_start|>system\nA<|im_end|>\n<|im_start|>system\nB<|im_end|>\n<|im_start|>user\nHi"
        )
        merged = _extract_jsonl_text(plain_chat, self.tok, "auto")
        self.assertEqual(merged.count("<|im_start|>system"), 1)
        self.assertIn("A\nB<|im_end|>", merged)
        literal_marker = (
            "<|im_start|>system\nRules author_of<|im_end|>\n<|im_start|>user\nQuote <|im_start|>system literally<|im_end|>\n"
            "<|im_start|>assistant\nauthor_of(Emma)"
        )
        self.tok.apply_chat_template.return_value = literal_marker
        kept = _extract_jsonl_text(self.row, self.tok, "on")
        self.assertEqual(kept, literal_marker)

    def test_openai_json_string_arguments_render_natively(self):
        row = {
            "messages": [
                {"role": "user", "content": "Who wrote this?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "author_of", "arguments": '{"book":"Emma"}'}}
                ]},
                {"role": "tool", "content": "Jane Austen"},
            ],
            "tools": self.tools,
        }
        self.assertEqual(_extract_jsonl_text(row, self.tok, "on"), self.native)
        passed_msgs = self.tok.apply_chat_template.call_args.args[0]
        self.assertEqual(passed_msgs[1]["tool_calls"][0]["function"]["arguments"], {"book": "Emma"})
        self.assertIsInstance(row["messages"][1]["tool_calls"][0]["function"]["arguments"], str)

    def test_fallback_retains_calls_arguments_results_and_definitions(self):
        no_template = Mock(chat_template=None)
        for failure in (TypeError("tools"), RuntimeError("template error"), None):
            tok = Mock(chat_template="chat")
            tok.apply_chat_template.side_effect = failure
            tok.apply_chat_template.return_value = "Who wrote this? Jane Austen"
            for candidate in (tok, no_template):
                with contextlib.redirect_stderr(io.StringIO()):
                    first = _extract_jsonl_text(self.row, candidate, "auto")
                self.assertEqual(json.loads(first), self.row)
                with self.assertRaisesRegex(ValueError, "chat_template='on' failed"):
                    _extract_jsonl_text(self.row, candidate, "on")
        no_template.apply_chat_template.assert_not_called()

    def test_jsonl_loading(self):
        self.tok.encode.return_value = list(range(2500))
        fake_torch = types.SimpleNamespace(tensor=lambda ids, dtype: ids, long=int)
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, torch=fake_torch):
            path = pathlib.Path(td) / "input.jsonl"
            path.write_text(json.dumps(self.row) + '\n{"text":"plain"}\n')
            docs = load_calibration_tokens(path, self.tok, n_docs=2, seq_len=2048, chat_template="on")
            self.assertEqual([len(doc[0]) for doc in docs], [2048, 2048])
            self.assertEqual([c.args[0] for c in self.tok.encode.call_args_list], [self.native, "plain"])
            self.tok.apply_chat_template.assert_called_once()

    def test_limits_and_cli(self):
        for dataset, expected in (("diverse", (2048, 2048)), ("mix", (64, 1024)), (None, (64, 1024))):
            cfg = CalibrationConfig(pathlib.Path("."), dataset=dataset)
            self.assertEqual((cfg.cal_docs, cfg.cal_len), expected)
        cfg = CalibrationConfig(pathlib.Path("."), dataset="diverse", cal_docs=128, cal_len=512)
        self.assertEqual((cfg.cal_docs, cfg.cal_len), (128, 512))
        for cmd, opts in (("calibrate", ["--target", "3.5=out"]), ("convert", ["-b", "3.5", "-o", "out"])):
            args = [cmd, ".", "--dataset", "diverse", "--chat-template", "on", *opts]
            self.assertEqual(cli.build_parser().parse_args(args).chat_template, "on")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = cli.main([*args, "--tokens-per-doc", "2049"])
            self.assertEqual(rc, 2)
            self.assertIn("2048 tokens", err.getvalue())
