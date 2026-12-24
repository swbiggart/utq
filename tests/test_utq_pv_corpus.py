# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.pv_tuning.corpus`: boilerplate-aware tool-call scrubbing, fail-closed audit, `--dataset pv-mix`."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from utq.pv_tuning.corpus import (
    CANONICAL_DOMAINS,
    PV_MIX_DATASET_SPECS,
    CorpusContaminationError,
    CorpusGuardError,
    build_pv_corpus,
    sha256_file,
    strip_tool_call_boilerplate,
)

_QWEN_TOOLS_HEADER = (
    "<|im_start|>system\n"
    "You are a helpful assistant.\n\n"
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    '{"type": "function", "function": {"name": "get_weather", "description": "Get forecast", '
    '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}\n'
    "</tools>\n\n"
    "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
    "<|im_end|>\n"
)


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> pathlib.Path:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


class TestUtqPvCorpus(unittest.TestCase):
    def test_boilerplate_aware_tool_scrubbing_keeps_clean_agentic_and_catches_payload_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Eval split uses the exact same Qwen/ChatML # Tools + <tools>...</tools> framing header!
            eval_tool_payload = (
                "Inspect satellite telemetry orbit delta parameters alpha beta gamma delta epsilon zeta eta theta iota kappa."
            )
            sub64_tok = "tok_" + ("abcdef0123456789" * 4) + "_end"
            eval_xood = _write_jsonl(
                root / "eval_xood.jsonl",
                [
                    {
                        "text": (
                            _QWEN_TOOLS_HEADER
                            + f"<|im_start|>user\n{eval_tool_payload}<|im_end|>\n"
                            + "<|im_start|>assistant\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</tool_call><|im_end|>"
                        )
                    },
                    {"text": f"Held-out token string: {sub64_tok} end."},
                ],
            )

            # Candidate agentic_tools docs share the EXACT SAME >200-char Qwen/ChatML # Tools boilerplate,
            # plus 3 contaminated docs testing SHA-256, 12-gram, and 64-char payload overlap!
            clean_agentic = [
                {
                    "text": (
                        _QWEN_TOOLS_HEADER
                        + f"<|im_start|>user\nCompute shipping tariff for port number {i} in winter.<|im_end|>\n"
                        + f"<|im_start|>assistant\n<tool_call>{{\"name\":\"tariff\",\"arguments\":{{\"port\":{i}}}}}</tool_call><|im_end|>"
                    )
                }
                for i in range(6)
            ]
            # 1. Exact payload match (same user/assistant body)
            leak_exact = {
                "text": (
                    _QWEN_TOOLS_HEADER
                    + f"<|im_start|>user\n{eval_tool_payload}<|im_end|>\n"
                    + "<|im_start|>assistant\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</tool_call><|im_end|>"
                )
            }
            # 2. 12-gram user payload leak inside different conversation
            leak_ngram = {
                "text": (
                    _QWEN_TOOLS_HEADER
                    + f"<|im_start|>user\nPrefix question: {eval_tool_payload} Extra words.<|im_end|>\n"
                    + "<|im_start|>assistant\nAcknowledged.<|im_end|>"
                )
            }
            # 3. 64-char substring payload leak
            leak_sub64 = {
                "text": (
                    _QWEN_TOOLS_HEADER
                    + f"<|im_start|>user\nCheck reference id {sub64_tok}.<|im_end|>\n"
                    + "<|im_start|>assistant\nDone.<|im_end|>"
                )
            }
            src_agentic = _write_jsonl(root / "agentic.jsonl", [*clean_agentic, leak_exact, leak_ngram, leak_sub64])
            src_code = _write_jsonl(
                root / "code.jsonl",
                [{"text": f"def hash_block_{i}(x):\n    return (x * {i + 3} + 17) % 997\n"} for i in range(6)],
            )

            out_jsonl = root / "pv.jsonl"
            manifest = build_pv_corpus(
                sources=[("agentic_tools", str(src_agentic)), ("code", str(src_code))],
                eval_splits=[("xood", eval_xood)],
                out_jsonl=out_jsonl,
                target_docs=12,
                strip_tool_boilerplate=True,
                seed=7,
            )

            self.assertTrue(manifest["zero_overlap"])
            self.assertTrue(manifest["strip_tool_boilerplate"])
            self.assertEqual(manifest["domain_counts"]["agentic_tools"], 6)
            self.assertEqual(manifest["domain_counts"]["code"], 6)
            self.assertEqual(manifest["dropped_counts"]["exact_sha256"], 1)
            self.assertEqual(manifest["dropped_counts"]["ngram_overlap"], 1)
            self.assertEqual(manifest["dropped_counts"]["substring_overlap"], 1)
            # Raw output JSONL still retains the full unstripped trajectory text.
            raw_out = out_jsonl.read_text(encoding="utf-8")
            self.assertIn("# Tools", raw_out)
            self.assertNotIn(sub64_tok, raw_out)
            self.assertNotIn("orbit delta parameters alpha beta gamma", raw_out.lower())

            # Sanity check: stripping Tekken framing also preserves user payload.
            tekken = "[AVAILABLE_TOOLS][{\"name\":\"calc\"}][/AVAILABLE_TOOLS][INST]Solve 19 * 23 carefully.[/INST]"
            stripped = strip_tool_call_boilerplate(tekken)
            self.assertIn("solve 19 * 23 carefully", stripped)
            self.assertNotIn("available_tools", stripped)

    def test_post_write_audit_fails_closed_and_deletes_output_on_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            secret = "Blind xood evaluation sentence that must never survive post write audit!"
            eval_p = _write_jsonl(root / "xood.jsonl", [{"text": secret}])
            src_p = _write_jsonl(
                root / "prose.jsonl",
                [{"text": f"Distinct astronomy note number {i} documenting telescope mirror alignment."} for i in range(5)],
            )
            out_jsonl = root / "out.jsonl"
            out_man = root / "out.manifest.json"

            def _inject(p: pathlib.Path) -> None:
                with p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"id": "bad", "domain": "prose", "text": secret}) + "\n")

            with self.assertRaises(CorpusContaminationError):
                build_pv_corpus(
                    sources=[("prose", str(src_p))],
                    eval_splits=[("xood", eval_p)],
                    out_jsonl=out_jsonl,
                    out_manifest=out_man,
                    target_docs=4,
                    post_write_hook=_inject,
                )
            self.assertFalse(out_jsonl.exists())
            self.assertFalse(out_man.exists())

    def test_dataset_pv_mix_offline_loader_determinism_and_overlap_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            eval_p = _write_jsonl(
                root / "fast_core.jsonl",
                [{"text": "Unrelated fast core eval passage omega psi chi phi upsilon tau sigma rho."}],
            )
            seen_specs: list[str] = []

            def _offline_loader(spec: str) -> list[dict[str, str]]:
                seen_specs.append(spec)
                return [{"text": f"Offline pv-mix sample {i} from {spec} payload {i * 37}."} for i in range(6)]

            out1 = root / "mix1.jsonl"
            out2 = root / "mix2.jsonl"
            m1 = build_pv_corpus(
                dataset="pv-mix",
                eval_splits=[("fast_core", eval_p)],
                out_jsonl=out1,
                target_docs=25,
                seed=55,
                hf_loader=_offline_loader,
            )
            m2 = build_pv_corpus(
                dataset="pv-mix",
                eval_splits=[("fast_core", eval_p)],
                out_jsonl=out2,
                target_docs=25,
                seed=55,
                hf_loader=_offline_loader,
            )
            self.assertEqual(len(PV_MIX_DATASET_SPECS), 5)
            self.assertEqual(set(m1["domain_counts"].keys()), set(CANONICAL_DOMAINS))
            self.assertTrue(all(v == 5 for v in m1["domain_counts"].values()))
            self.assertEqual(m1["corpus_sha256"], m2["corpus_sha256"])
            self.assertEqual(m1["corpus_sha256"], sha256_file(out1))
            self.assertEqual(out1.read_bytes(), out2.read_bytes())

            # Refuses overwriting an eval input file.
            with self.assertRaises(CorpusGuardError):
                build_pv_corpus(
                    dataset="pv-mix",
                    eval_splits=[("fast_core", eval_p)],
                    out_jsonl=eval_p,
                    target_docs=10,
                    hf_loader=_offline_loader,
                )

    def test_extract_text_aya_and_alpaca_and_openmath_no_duplication(self) -> None:
        from utq.pv_tuning._corpus_io import extract_text_from_record

        aya = extract_text_from_record({"inputs": "Bonjour", "targets": "Salut!"})
        self.assertEqual(aya, "Bonjour\n\nSalut!")
        alpaca = extract_text_from_record({
            "instruction": "Write add(a, b).",
            "input": "a=2, b=3",
            "output": "def add(a, b): return a + b",
            "prompt": "Below is an instruction... Write add(a, b).",
        })
        self.assertEqual(alpaca, "Write add(a, b).\n\na=2, b=3\n\ndef add(a, b): return a + b")
        om = extract_text_from_record({"problem": "1+1?", "generated_solution": "2"})
        self.assertEqual(om, "1+1?\n\n2")
        glaive = extract_text_from_record({"system": "SYSTEM: Helper.", "chat": "USER: Hi\nASSISTANT: Hello!"})
        self.assertEqual(glaive, "SYSTEM: Helper.\n\nUSER: Hi\nASSISTANT: Hello!")

    def test_unparseable_eval_record_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            eval_p = _write_jsonl(
                root / "bad_eval.jsonl",
                [{"text": "Valid evaluation sentence alpha beta gamma delta."}, {"query": "Secret question?", "gold": "42"}],
            )
            src_p = _write_jsonl(root / "src.jsonl", [{"text": "Clean prose document for scrubbing test."}])
            with self.assertRaisesRegex(ValueError, "Unparseable eval record"):
                build_pv_corpus(sources=[("prose", str(src_p))], eval_splits=[("xood", eval_p)], out_jsonl=root / "out.jsonl", target_docs=4)

            miss_p = root / "missing_ref.json"
            miss_p.write_text(
                json.dumps({"docs": ["An ordinary visible evaluation sample."], "splits": {"other": "missing-docs.jsonl"}}),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                build_pv_corpus(sources=[("prose", str(src_p))], eval_splits=[("xood", miss_p)], out_jsonl=root / "out2.jsonl", target_docs=4)

            bad_cont = root / "bad_container.json"
            bad_cont.write_text(json.dumps({"docs": ["Visible valid eval doc."], "prompts": {"bad": 1}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Malformed eval container"):
                build_pv_corpus(sources=[("prose", str(src_p))], eval_splits=[("xood", bad_cont)], out_jsonl=root / "out3.jsonl", target_docs=4)

            # Mixed path + inline docs in splits must scrub BOTH; empty splits fail closed
            _write_jsonl(root / "ext.jsonl", [{"text": "External split text one two three four five six."}])
            mixed_p = root / "mixed_split.json"
            mixed_p.write_text(
                json.dumps({"splits": {"a": {"path": "ext.jsonl", "docs": ["Inline sibling secret phrase alpha beta gamma delta."]}}}),
                encoding="utf-8",
            )
            src_mix = _write_jsonl(
                root / "src_mix.jsonl",
                [
                    {"text": "Inline sibling secret phrase alpha beta gamma delta."},
                    {"text": "Completely clean non-overlapping training paragraph for test."},
                ],
            )
            rep_mix = build_pv_corpus(sources=[("prose", str(src_mix))], eval_splits=[("xood", mixed_p)], out_jsonl=root / "out_mix.jsonl", target_docs=4)
            self.assertEqual(rep_mix["eval_splits"]["xood"]["doc_count"], 2)
            self.assertEqual(rep_mix["domain_counts"]["prose"], 1)
            self.assertTrue(rep_mix["zero_overlap"])

            for empty_name, payload in (("empty_splits.json", {"splits": {}}), ("empty_entry.json", {"splits": {"a": []}})):
                ep = root / empty_name
                ep.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "empty"):
                    build_pv_corpus(sources=[("prose", str(src_p))], eval_splits=[("xood", ep)], out_jsonl=root / f"o_{empty_name}.jsonl", target_docs=4)


if __name__ == "__main__":
    unittest.main()
