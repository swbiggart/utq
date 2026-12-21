# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for `utq.eval` (`utq eval` and `utq compare`).

Runs completely in pure Python 3.9+ stdlib with zero GPU/PyTorch/NumPy required.
Any optional PyTorch or NumPy parity test skips cleanly when the package is absent.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(UTQ_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(UTQ_ROOT / "python"))

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class _FakeChatTokenizer:
    """Pure-stdlib mock tokenizer supporting `encode` and `apply_chat_template`."""

    bos_token_id = 1
    unk_token_id = 0
    add_bos_token = False
    chat_template = "fake_chatml"

    def __init__(self, *, inject_double_bos: bool = False) -> None:
        self._vocab: dict[str, int] = {"<unk>": 0, "<bos>": 1, "\n": 2, "<|im_start|>": 3, "<|im_end|>": 4}
        self._inject_double_bos = inject_double_bos
        self.last_enable_thinking: bool | None = None

    def _tok_id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab)
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text == "\n":
            return [2]
        out: list[int] = []
        if self._inject_double_bos:
            out.extend([1, 1])
        for piece in text.split():
            if piece == "<bos>":
                out.append(1)
            else:
                out.append(self._tok_id(piece))
        return out

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
    ) -> list[int]:
        assert tokenize is True
        self.last_enable_thinking = enable_thinking
        ids: list[int] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            ids.append(self._tok_id("<|im_start|>"))
            ids.append(self._tok_id(role))
            ids.append(2)
            if role == "assistant" and enable_thinking is False:
                ids.append(self._tok_id("<think></think>"))
            ids.extend(self.encode(content, add_special_tokens=False))
            ids.append(self._tok_id("<|im_end|>"))
            ids.append(2)
        if add_generation_prompt:
            ids.append(self._tok_id("<|im_start|>"))
            ids.append(self._tok_id("assistant"))
            ids.append(2)
            if enable_thinking is False:
                ids.append(self._tok_id("<think></think>"))
        return ids


def _make_synthetic_report(
    arm_name: str,
    doc_kls: list[tuple[str, str, int, float, float, int, int, int]],
    *,
    panel_sha256: str | None = "a" * 64,
    track: str = "panel",
    disk_gib: float = 14.31,
    peak_vram_gib: float = 16.30,
) -> dict[str, Any]:
    """Build a valid `utq.eval_report.v1` JSON payload for `utq compare` tests."""
    doc_stats: list[dict[str, Any]] = []
    tot_tok = 0
    tot_kl = 0.0
    tot_rkl = 0.0
    tot_t1 = 0
    tot_ct = 0
    tot_cf = 0
    for did, dom, n_tok, kl_mean, rkl_mean, t1_cnt, conf_tok, conf_flip in doc_kls:
        doc_stats.append({
            "doc_id": did,
            "domain": dom,
            "tokens": n_tok,
            "sum_kl": kl_mean * n_tok,
            "sum_rev_kl": rkl_mean * n_tok,
            "top1_matches": t1_cnt,
            "top5_matches": n_tok,
            "confident_tokens": conf_tok,
            "confident_flips": conf_flip,
        })
        tot_tok += n_tok
        tot_kl += kl_mean * n_tok
        tot_rkl += rkl_mean * n_tok
        tot_t1 += t1_cnt
        tot_ct += conf_tok
        tot_cf += conf_flip

    return {
        "schema": "utq.eval_report.v1",
        "arm_name": arm_name,
        "engine_kind": "utq_hf_native",
        "kl_precision": "fp64_unclamped",
        "clamped": False,
        "track": track,
        "panel_sha256": panel_sha256,
        "footprint": {
            "disk_total_gib": disk_gib,
            "device_vram_post_load_gib": disk_gib + 0.9,
            "peak_vram_gib": peak_vram_gib,
        },
        "summary": {
            "n_docs": len(doc_stats),
            "scored_tokens": tot_tok,
            "mean_kl": tot_kl / max(tot_tok, 1),
            "median_doc_kl": sorted(x[3] for x in doc_kls)[len(doc_kls) // 2],
            "kl_ci95": [0.0, 0.0],
            "mean_rev_kl": tot_rkl / max(tot_tok, 1),
            "min_token_kl": 0.0,
            "neg_kl_token_count": 0,
            "teacher_ppl": 3.0,
            "student_ppl": 3.05,
            "delta_ppl": 0.05,
            "delta_ppl_pct": 1.67,
            "top1_pct": 100.0 * tot_t1 / max(tot_tok, 1),
            "top5_pct": 100.0,
            "confident_threshold": 0.90,
            "confident_tokens": tot_ct,
            "confident_flips": tot_cf,
            "confident_flip_pct": (100.0 * tot_cf / tot_ct) if tot_ct else 0.0,
        },
        "doc_stats": doc_stats,
    }


class TestUnclampedFp64Metrics(unittest.TestCase):
    """Exact unclamped FP64 Forward KL, Reverse KL, Top-1, confident-flip, and ΔPPL."""

    def test_closed_form_kl_top1_confident_flip_and_ppl(self) -> None:
        from utq.eval import kl_metrics_fp64_py

        # Construct exact log-probability logits for 3 tokens (V=3):
        # Token 0: p_T = [0.95, 0.03, 0.02] (confident >=0.90), p_S = [0.20, 0.70, 0.10] -> top1 MISS & confident FLIP
        # Token 1: p_T = [0.92, 0.05, 0.03] (confident >=0.90), p_S = [0.85, 0.10, 0.05] -> top1 HIT  & confident AGREE
        # Token 2: p_T = [0.60, 0.25, 0.15] (not confident),    p_S = [0.30, 0.50, 0.20] -> top1 MISS & NOT confident
        p_t = [
            [0.95, 0.03, 0.02],
            [0.92, 0.05, 0.03],
            [0.60, 0.25, 0.15],
        ]
        p_s = [
            [0.20, 0.70, 0.10],
            [0.85, 0.10, 0.05],
            [0.30, 0.50, 0.20],
        ]
        t_logits = [[math.log(p) + 12.5 for p in row] for row in p_t]
        s_logits = [[math.log(q) - 7.25 for q in row] for row in p_s]
        targets = [0, 0, 1]

        res = kl_metrics_fp64_py(t_logits, s_logits, targets, confident_threshold=0.90)

        exp_fwd = [
            sum(pt * math.log(pt / ps) for pt, ps in zip(rt, rs))
            for rt, rs in zip(p_t, p_s)
        ]
        exp_rev = [
            sum(ps * math.log(ps / pt) for pt, ps in zip(rt, rs))
            for rt, rs in zip(p_t, p_s)
        ]

        self.assertEqual(res["n_tokens"], 3)
        self.assertEqual(res["neg_kl_token_count"], 0)
        self.assertEqual(res["neg_rev_kl_token_count"], 0)
        self.assertGreaterEqual(res["min_token_kl"], 0.0)
        for got, exp in zip(res["kl_tok"], exp_fwd):
            self.assertAlmostEqual(got, exp, places=12)
        for got, exp in zip(res["rev_kl_tok"], exp_rev):
            self.assertAlmostEqual(got, exp, places=12)

        self.assertEqual(res["top1_hit"], [False, True, False])
        self.assertAlmostEqual(res["top1_pct"], 100.0 / 3.0, places=9)
        self.assertEqual(res["confident_mask"], [True, True, False])
        self.assertEqual(res["confident_flip_mask"], [True, False, False])
        self.assertEqual(res["confident_tokens"], 2)
        self.assertEqual(res["confident_flips"], 1)
        self.assertAlmostEqual(res["confident_flip_rate"], 0.5, places=12)
        self.assertAlmostEqual(res["confident_flip_pct"], 50.0, places=12)

        exp_t_ppl = math.exp(sum(-math.log(p_t[i][targets[i]]) for i in range(3)) / 3.0)
        exp_s_ppl = math.exp(sum(-math.log(p_s[i][targets[i]]) for i in range(3)) / 3.0)
        self.assertAlmostEqual(res["teacher_ppl"], exp_t_ppl, places=12)
        self.assertAlmostEqual(res["student_ppl"], exp_s_ppl, places=12)
        self.assertAlmostEqual(res["delta_ppl"], exp_s_ppl - exp_t_ppl, places=12)

    def test_zero_swap_identity_and_extreme_logit_stability(self) -> None:
        from utq.eval import kl_metrics_fp64_py

        logits = [
            [500.0, -500.0, 0.0, 499.5],
            [-1000.0, -999.0, -1001.0, -998.5],
            [0.123456789, -2.5, 4.25, 1.75],
        ]
        res = kl_metrics_fp64_py(logits, logits, [0, 3, 2])
        self.assertEqual(res["neg_kl_token_count"], 0)
        self.assertEqual(res["neg_rev_kl_token_count"], 0)
        self.assertAlmostEqual(res["mean_kl"], 0.0, places=15)
        self.assertAlmostEqual(res["mean_rev_kl"], 0.0, places=15)
        self.assertEqual(res["top1_pct"], 100.0)
        self.assertEqual(res["confident_flips"], 0)
        self.assertAlmostEqual(res["delta_ppl"], 0.0, places=15)

    def test_unclamped_behavior_does_not_hide_negative_kl(self) -> None:
        """Verify NO clamp(min=0) exists: corrupt unnormalized teacher_logprobs produce negative KL."""
        from utq.eval import kl_metrics_fp64_py

        # Unnormalized teacher logprobs where log p < log q everywhere -> strictly negative sum
        bad_t_lp = [[-2.0, -2.0]]
        s_logits = [[0.0, 0.0]]  # s_lp = [-ln 2, -ln 2] ~= [-0.693, -0.693]
        res = kl_metrics_fp64_py(bad_t_lp, s_logits, teacher_is_logprobs=True)
        self.assertLess(res["min_token_kl"], 0.0)
        self.assertEqual(res["neg_kl_token_count"], 1)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_numpy_matches_python_fp64_reference(self) -> None:
        from utq.eval import kl_metrics_fp64_numpy, kl_metrics_fp64_py

        t_logits = [[3.2, -0.4, 0.1, -1.7], [0.2, 0.5, -0.3, 0.1]]
        s_logits = [[2.8, 0.2, 0.0, -1.5], [0.6, 0.3, -0.2, 0.0]]
        targets = [0, 1]
        ref = kl_metrics_fp64_py(t_logits, s_logits, targets)
        got = kl_metrics_fp64_numpy(t_logits, s_logits, targets)
        self.assertAlmostEqual(got["mean_kl"], ref["mean_kl"], places=12)
        self.assertAlmostEqual(got["mean_rev_kl"], ref["mean_rev_kl"], places=12)
        self.assertEqual(got["confident_tokens"], ref["confident_tokens"])
        self.assertEqual(got["confident_flips"], ref["confident_flips"])
        self.assertEqual(got["neg_kl_token_count"], 0)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_torch_matches_python_fp64_reference(self) -> None:
        import torch
        from utq.eval import kl_metrics_fp64_py, kl_metrics_fp64_torch

        t_logits = [[3.2, -0.4, 0.1, -1.7], [0.2, 0.5, -0.3, 0.1]]
        s_logits = [[2.8, 0.2, 0.0, -1.5], [0.6, 0.3, -0.2, 0.0]]
        targets = [0, 1]
        ref = kl_metrics_fp64_py(t_logits, s_logits, targets)
        got = kl_metrics_fp64_torch(
            torch.tensor(t_logits, dtype=torch.float64),
            torch.tensor(s_logits, dtype=torch.float64),
            torch.tensor(targets, dtype=torch.long),
            chunk_tokens=1,
        )
        self.assertAlmostEqual(got["mean_kl"], ref["mean_kl"], places=12)
        self.assertAlmostEqual(got["mean_rev_kl"], ref["mean_rev_kl"], places=12)
        self.assertEqual(got["confident_tokens"], ref["confident_tokens"])
        self.assertEqual(got["confident_flips"], ref["confident_flips"])
        self.assertEqual(got["neg_kl_token_count"], 0)
        self.assertAlmostEqual(got["delta_ppl"], ref["delta_ppl"], places=12)


    def test_non_finite_logits_fail_closed(self) -> None:
        from utq.eval import kl_metrics_fp64_py

        for bad in (float("nan"), float("-inf"), float("inf")):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                kl_metrics_fp64_py([[0.0, 1.0]], [[bad, 1.0]])
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                kl_metrics_fp64_py([[bad, 1.0]], [[0.0, 1.0]])
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                kl_metrics_fp64_py([[bad, -1.0]], [[0.0, 1.0]], teacher_is_logprobs=True)

        if HAS_NUMPY:
            from utq.eval import kl_metrics_fp64_numpy

            for bad in (float("nan"), float("-inf"), float("inf")):
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    kl_metrics_fp64_numpy([[0.0, 1.0]], [[bad, 1.0]])
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    kl_metrics_fp64_numpy([[bad, 1.0]], [[0.0, 1.0]])

        if HAS_TORCH:
            import torch
            from utq.eval import kl_metrics_fp64_torch

            for bad in (float("nan"), float("-inf"), float("inf")):
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    kl_metrics_fp64_torch(
                        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
                        torch.tensor([[bad, 1.0]], dtype=torch.float64),
                    )
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    kl_metrics_fp64_torch(
                        torch.tensor([[bad, 1.0]], dtype=torch.float64),
                        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
                    )


class TestPairedBootstrapAndCompareCli(unittest.TestCase):
    """Deterministic paired-document bootstrap CI and `utq compare` CLI round-trips."""

    def test_significant_separation_and_cli_round_trip(self) -> None:
        from utq import cli
        from utq.eval import paired_doc_bootstrap

        docs_a = []
        docs_b = []
        for i in range(40):
            dom = "code" if i < 20 else "math"
            base = 0.006 + 0.0002 * (i % 10)
            kl_a = base
            kl_b = base + 0.014 + 0.0003 * (i % 5)
            docs_a.append((f"doc-{i:03d}", dom, 100, kl_a, kl_a * 1.1, 97, 60, 1))
            docs_b.append((f"doc-{i:03d}", dom, 100, kl_b, kl_b * 1.1, 94, 60, 3))

        rep_a = _make_synthetic_report("utq_4p5bpw", docs_a)
        rep_b = _make_synthetic_report("baseline_q4", docs_b)

        # Determinism check
        p1 = paired_doc_bootstrap(rep_a["doc_stats"], rep_b["doc_stats"], n_bootstrap=2000, seed=12345)
        p2 = paired_doc_bootstrap(rep_a["doc_stats"], rep_b["doc_stats"], n_bootstrap=2000, seed=12345)
        self.assertEqual(p1, p2)

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            fa = tdir / "arm_a.json"
            fb = tdir / "arm_b.json"
            out_json = tdir / "cmp.json"
            out_md = tdir / "cmp.md"
            fa.write_text(json.dumps(rep_a), encoding="utf-8")
            fb.write_text(json.dumps(rep_b), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main([
                    "compare",
                    str(fa),
                    str(fb),
                    "--bootstrap", "2000",
                    "--seed", "20261215",
                    "--output-json", str(out_json),
                    "--output-md", str(out_md),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            cmp_data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(cmp_data["schema"], "utq.eval_comparison.v1")
            paired = cmp_data["paired"]
            self.assertEqual(paired["n_paired_docs"], 40)
            self.assertEqual(paired["scored_tokens"], 4000)
            self.assertEqual(paired["status"], "SIGNIFICANT_SEPARATION")
            self.assertEqual(paired["winner"], "arm_a")
            self.assertEqual(paired["arm_a_doc_wins"], 40)
            self.assertEqual(paired["arm_a_doc_win_pct"], 100.0)
            self.assertLess(paired["delta_a_minus_b"], -0.013)
            self.assertLess(paired["median_doc_delta_a_minus_b"], -0.013)
            self.assertLess(paired["ci95"][1], 0.0)
            self.assertLess(paired["p_value_bootstrap"], 0.01)
            self.assertLess(paired["sign_test_p_value"], 1e-10)

            # Secondary metrics and per-domain breakdowns automatically populated
            self.assertIn("reverse_kl", cmp_data["secondary_metrics"])
            self.assertIn("top1", cmp_data["secondary_metrics"])
            self.assertIn("confident_flip", cmp_data["secondary_metrics"])
            self.assertEqual(sorted(cmp_data["by_domain"].keys()), ["code", "math"])

            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("# UTQ Paired Evaluation Comparison: `utq_4p5bpw` vs `baseline_q4`", md_text)
            self.assertIn("| `utq_4p5bpw` |", md_text)
            self.assertIn("| `baseline_q4` |", md_text)
            self.assertIn("SIGNIFICANT_SEPARATION", md_text)
            self.assertIn("40/40", md_text)
            self.assertIn("### Per-Domain Paired Breakdown", md_text)

            summary_out = buf.getvalue()
            self.assertIn("Compare:    utq_4p5bpw vs baseline_q4", summary_out)
            self.assertIn("SIGNIFICANT_SEPARATION", summary_out)
            self.assertIn("40/40", summary_out)
            self.assertIn(f"Saved:      {out_json}", summary_out)
            self.assertIn(f"Saved:      {out_md}", summary_out)

    def test_statistical_tie_classification(self) -> None:
        from utq import cli

        docs_a = []
        docs_b = []
        for i in range(40):
            base = 0.012 + 0.0005 * (i % 8)
            sign = 1.0 if (i % 2 == 0) else -1.0
            kl_a = base + 0.0004 * sign
            kl_b = base - 0.0004 * sign
            docs_a.append((f"doc-{i:03d}", "general", 100, kl_a, kl_a, 95, 50, 2))
            docs_b.append((f"doc-{i:03d}", "general", 100, kl_b, kl_b, 95, 50, 2))

        rep_a = _make_synthetic_report("arm_alpha", docs_a)
        rep_b = _make_synthetic_report("arm_beta", docs_b)

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            fa = tdir / "a.json"
            fb = tdir / "b.json"
            fa.write_text(json.dumps(rep_a), encoding="utf-8")
            fb.write_text(json.dumps(rep_b), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main([
                    "compare",
                    str(fa),
                    str(fb),
                    "--bootstrap", "2000",
                    "--seed", "42",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            cmp_data = json.loads(buf.getvalue())
            paired = cmp_data["paired"]
            self.assertEqual(paired["status"], "STATISTICAL_TIE")
            self.assertEqual(paired["winner"], "TIE")
            self.assertAlmostEqual(paired["delta_a_minus_b"], 0.0, places=12)
            self.assertAlmostEqual(paired["median_doc_delta_a_minus_b"], 0.0, places=12)
            self.assertLessEqual(paired["ci95"][0], 0.0)
            self.assertGreaterEqual(paired["ci95"][1], 0.0)
            self.assertEqual(paired["arm_a_doc_wins"], 20)
            self.assertEqual(paired["arm_b_doc_wins"], 20)
            self.assertAlmostEqual(paired["sign_test_p_value"], 1.0, places=12)

    def test_compare_hardening_guards_and_min_docs(self) -> None:
        from utq.eval import compare_reports

        docs_1_a = [("d0", "code", 100, 0.005, 0.005, 97, 50, 0)]
        docs_1_b = [("d0", "code", 100, 0.050, 0.050, 85, 50, 8)]
        rep_a = _make_synthetic_report("a", docs_1_a, panel_sha256="1" * 64)
        rep_b = _make_synthetic_report("b", docs_1_b, panel_sha256="2" * 64)

        # Mismatched panel_sha256 fails closed
        with self.assertRaisesRegex(ValueError, "mismatched panel_sha256"):
            compare_reports(rep_a, rep_b, n_bootstrap=200)

        # Missing panel_sha256 on either or both reports fails closed unless overridden
        rep_no_sha_a = _make_synthetic_report("a", docs_1_a, panel_sha256=None)
        rep_no_sha_b = _make_synthetic_report("b", docs_1_b, panel_sha256=None)
        with self.assertRaisesRegex(ValueError, "panel_sha256 is required"):
            compare_reports(rep_no_sha_a, rep_b, n_bootstrap=200)
        with self.assertRaisesRegex(ValueError, "panel_sha256 is required"):
            compare_reports(rep_a, rep_no_sha_b, n_bootstrap=200)
        with self.assertRaisesRegex(ValueError, "panel_sha256 is required"):
            compare_reports(rep_no_sha_a, rep_no_sha_b, n_bootstrap=200)

        # Explicitly allowing mismatch succeeds, but 1 doc MUST return INSUFFICIENT_DOCUMENTS!
        ok_1 = compare_reports(rep_a, rep_b, n_bootstrap=200, allow_panel_mismatch=True)
        self.assertEqual(ok_1["paired"]["n_paired_docs"], 1)
        self.assertEqual(ok_1["paired"]["status"], "INSUFFICIENT_DOCUMENTS")
        self.assertEqual(ok_1["paired"]["winner"], "NONE")

        # 5 docs with huge separation STILL returns INSUFFICIENT_DOCUMENTS under default min_docs=10
        docs_5_a = [(f"d{i}", "code", 100, 0.005, 0.005, 97, 50, 0) for i in range(5)]
        docs_5_b = [(f"d{i}", "code", 100, 0.050, 0.050, 85, 50, 8) for i in range(5)]
        r5_a = _make_synthetic_report("a", docs_5_a, panel_sha256="c" * 64)
        r5_b = _make_synthetic_report("b", docs_5_b, panel_sha256="c" * 64)
        res_5_default = compare_reports(r5_a, r5_b, n_bootstrap=500)
        self.assertEqual(res_5_default["paired"]["status"], "INSUFFICIENT_DOCUMENTS")
        self.assertEqual(res_5_default["paired"]["winner"], "NONE")
        self.assertEqual(res_5_default["paired"]["min_docs"], 10)
        # With explicit min_docs=5, separation is allowed
        res_5_override = compare_reports(r5_a, r5_b, n_bootstrap=500, min_docs=5)
        self.assertEqual(res_5_override["paired"]["status"], "SIGNIFICANT_SEPARATION")
        self.assertEqual(res_5_override["paired"]["winner"], "arm_a")

        # Duplicate doc_id fails closed
        dup_a = _make_synthetic_report(
            "a",
            [("d0", "code", 100, 0.01, 0.01, 95, 50, 1), ("d0", "code", 100, 0.01, 0.01, 95, 50, 1)],
            panel_sha256="1" * 64,
        )
        with self.assertRaisesRegex(ValueError, "Duplicate doc_id"):
            compare_reports(dup_a, rep_a, n_bootstrap=100)

        # Mismatched doc_id sets fail closed (never silently dropped)
        extra_b = _make_synthetic_report(
            "b",
            [("d0", "code", 100, 0.02, 0.02, 94, 50, 2), ("d1", "code", 100, 0.02, 0.02, 94, 50, 2)],
            panel_sha256="1" * 64,
        )
        with self.assertRaisesRegex(ValueError, "Mismatched doc_id sets"):
            compare_reports(rep_a, extra_b, n_bootstrap=100)

        # Token count mismatch on matched doc_id always fails closed
        rep_b_bad = _make_synthetic_report("b", [("d0", "code", 99, 0.02, 0.02, 94, 50, 2)], panel_sha256="1" * 64)
        with self.assertRaisesRegex(ValueError, "tokens mismatch"):
            compare_reports(rep_a, rep_b_bad, n_bootstrap=100)


class TestModuleCountingCacheAndGuards(unittest.TestCase):
    """MoE/tied module counting, teacher-cache validation, VRAM monitor, and edge guards."""

    def test_verify_loaded_utq_modules_dense_moe_and_tied_embed(self) -> None:
        from utq.eval import verify_loaded_utq_modules

        class _FakeLinear:
            pass

        class _FakeMoE:
            pass

        class _FakeEmbed:
            pass

        class _FakeModel:
            def __init__(self, mods: list[Any], lm_head: Any = None) -> None:
                self._mods = mods
                self.lm_head = lm_head

            def modules(self) -> list[Any]:
                return list(self._mods)

        # 1. Dense + separate lm_head + embed_tokens
        dense_cfg = {
            "tensors": {
                "model.layers.0.self_attn.q_proj": {"kind": "dense"},
                "model.layers.0.self_attn.v_proj": {"kind": "dense"},
                "lm_head": {"kind": "dense"},
                "model.embed_tokens": {"kind": "embedding"},
            }
        }
        m_dense = _FakeModel([_FakeLinear(), _FakeLinear(), _FakeLinear(), _FakeEmbed()])
        res_d = verify_loaded_utq_modules(
            m_dense, dense_cfg, linear_cls=_FakeLinear, moe_cls=_FakeMoE, embed_cls=_FakeEmbed
        )
        self.assertEqual(res_d["utq_linear_modules"], 3)
        self.assertEqual(res_d["utq_moe_modules"], 0)
        self.assertEqual(res_d["utq_embedding_modules"], 1)
        self.assertFalse(res_d["tied_lm_head_linear"])

        # 2. MoE: 3*L tensors -> L UTQMoE modules + dense + embed
        moe_tensors: dict[str, Any] = {
            "model.embed_tokens": {"kind": "embedding"},
            "lm_head": {"kind": "dense"},
        }
        for li in range(4):
            moe_tensors[f"model.layers.{li}.self_attn.q_proj"] = {"kind": "dense"}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                moe_tensors[f"model.layers.{li}.mlp.experts.{proj}"] = {"kind": "moe"}
        moe_cfg = {"tensors": moe_tensors}
        m_moe = _FakeModel([_FakeLinear() for _ in range(5)] + [_FakeMoE() for _ in range(4)] + [_FakeEmbed()])
        res_m = verify_loaded_utq_modules(
            m_moe, moe_cfg, linear_cls=_FakeLinear, moe_cls=_FakeMoE, embed_cls=_FakeEmbed
        )
        self.assertEqual(res_m["utq_linear_modules"], 5)
        self.assertEqual(res_m["utq_moe_modules"], 4)
        self.assertEqual(res_m["manifest_tensors_by_kind"]["moe"], 12)

        # Missing 1 UTQMoE fails closed
        m_moe_bad = _FakeModel([_FakeLinear() for _ in range(5)] + [_FakeMoE() for _ in range(3)] + [_FakeEmbed()])
        with self.assertRaisesRegex(RuntimeError, "moe UTQMoE"):
            verify_loaded_utq_modules(
                m_moe_bad, moe_cfg, linear_cls=_FakeLinear, moe_cls=_FakeMoE, embed_cls=_FakeEmbed
            )

        # 3. Tied embedding: embed_tokens has tied_weights=True, no lm_head in manifest -> +1 UTQLinear
        tied_cfg = {
            "tensors": {
                "model.layers.0.self_attn.q_proj": {"kind": "dense"},
                "model.embed_tokens": {"kind": "embedding", "tied_weights": True},
            }
        }
        lm_head_lin = _FakeLinear()
        m_tied = _FakeModel([_FakeLinear(), lm_head_lin, _FakeEmbed()], lm_head=lm_head_lin)
        res_t = verify_loaded_utq_modules(
            m_tied,
            tied_cfg,
            passthrough_keys=set(),
            linear_cls=_FakeLinear,
            moe_cls=_FakeMoE,
            embed_cls=_FakeEmbed,
        )
        self.assertEqual(res_t["utq_linear_modules"], 2)
        self.assertTrue(res_t["tied_lm_head_linear"])

        # Tied embedding where lm_head was NOT swapped despite not being passthrough MUST fail closed
        m_tied_unswapped = _FakeModel([_FakeLinear(), _FakeEmbed()], lm_head=object())
        with self.assertRaisesRegex(RuntimeError, "includes \\+1 tied lm_head"):
            verify_loaded_utq_modules(
                m_tied_unswapped,
                tied_cfg,
                passthrough_keys=set(),
                linear_cls=_FakeLinear,
                moe_cls=_FakeMoE,
                embed_cls=_FakeEmbed,
            )

    def test_teacher_cache_manifest_validation_and_track_scoping(self) -> None:
        from utq.eval import (
            SCHEMA_TEACHER_CACHE,
            _resolve_track_cache_dir,
            sha256_file,
            validate_teacher_cache_manifest,
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            p_panel = root / "panel.jsonl"
            p_panel_alt = root / "panel_alt.jsonl"
            p_wt = root / "wt.txt"
            p_panel.write_text('{"doc_id":"d0","messages":[]}\n', encoding="utf-8")
            p_panel_alt.write_text('{"doc_id":"d9","messages":[]}\n', encoding="utf-8")
            p_wt.write_text("hello world\n", encoding="utf-8")

            panel_manifest = {
                "schema": SCHEMA_TEACHER_CACHE,
                "track": "panel",
                "panel_sha256": sha256_file(p_panel),
                "teacher": "org/Teacher-BF16",
                "teacher_revision": "rev123",
                "max_len": 4096,
                "wikitext_n_ctx": None,
                "max_docs": 360,
                "enable_thinking": False,
                "add_bos": None,
                "fp32_lm_head": True,
            }
            # Exact match passes
            validate_teacher_cache_manifest(
                panel_manifest,
                expected_track="panel",
                panel_path=p_panel,
                teacher_spec="org/Teacher-BF16",
                teacher_revision="rev123",
                max_len=4096,
                max_docs=360,
                enable_thinking=False,
                fp32_lm_head=True,
            )

            # Every single parameter mismatch fails closed with ValueError
            bad_cases = [
                ("track mismatch", {"expected_track": "wikitext2", "panel_path": p_wt, "wikitext_n_ctx": 512}),
                ("panel_sha256 mismatch", {"expected_track": "panel", "panel_path": p_panel_alt, "max_len": 4096, "max_docs": 360, "enable_thinking": False}),
                ("teacher mismatch", {"expected_track": "panel", "panel_path": p_panel, "teacher_spec": "org/Other", "max_len": 4096, "max_docs": 360, "enable_thinking": False}),
                ("teacher_revision mismatch", {"expected_track": "panel", "panel_path": p_panel, "teacher_spec": "org/Teacher-BF16", "teacher_revision": "rev999", "max_len": 4096, "max_docs": 360, "enable_thinking": False}),
                ("max_len mismatch", {"expected_track": "panel", "panel_path": p_panel, "max_len": 2048, "max_docs": 360, "enable_thinking": False}),
                ("max_docs mismatch", {"expected_track": "panel", "panel_path": p_panel, "max_len": 4096, "max_docs": 50, "enable_thinking": False}),
                ("enable_thinking mismatch", {"expected_track": "panel", "panel_path": p_panel, "max_len": 4096, "max_docs": 360, "enable_thinking": True}),
                ("fp32_lm_head mismatch", {"expected_track": "panel", "panel_path": p_panel, "max_len": 4096, "max_docs": 360, "enable_thinking": False, "fp32_lm_head": False}),
            ]
            for regex, kw in bad_cases:
                with self.assertRaisesRegex(ValueError, regex):
                    validate_teacher_cache_manifest(panel_manifest, **kw)

            # WikiText track checks wikitext_n_ctx & add_bos
            wt_manifest = {
                "schema": SCHEMA_TEACHER_CACHE,
                "track": "wikitext2",
                "panel_sha256": sha256_file(p_wt),
                "teacher": "org/Teacher-BF16",
                "teacher_revision": None,
                "max_len": None,
                "wikitext_n_ctx": 512,
                "max_docs": None,
                "enable_thinking": None,
                "add_bos": False,
                "fp32_lm_head": True,
            }
            validate_teacher_cache_manifest(
                wt_manifest, expected_track="wikitext2", panel_path=p_wt, wikitext_n_ctx=512, add_bos=False
            )
            with self.assertRaisesRegex(ValueError, "wikitext_n_ctx mismatch"):
                validate_teacher_cache_manifest(
                    wt_manifest, expected_track="wikitext2", panel_path=p_wt, wikitext_n_ctx=1024, add_bos=False
                )
            with self.assertRaisesRegex(ValueError, "add_bos mismatch"):
                validate_teacher_cache_manifest(
                    wt_manifest, expected_track="wikitext2", panel_path=p_wt, wikitext_n_ctx=512, add_bos=True
                )

            # Root-level WikiText cache MUST NEVER be silently reused under 'panel'!
            root_cache = root / "legacy_wt_cache"
            root_cache.mkdir()
            (root_cache / "teacher_cache_manifest.json").write_text(json.dumps(wt_manifest), encoding="utf-8")
            self.assertEqual(_resolve_track_cache_dir(root_cache, "wikitext2"), root_cache)
            with self.assertRaisesRegex(ValueError, "belongs to track 'wikitext2', not requested track 'panel'"):
                _resolve_track_cache_dir(root_cache, "panel")

            # Track-scoped cache root cleanly isolates wikitext2 vs panel
            scoped_root = root / "scoped_cache"
            scoped_root.mkdir()
            self.assertEqual(_resolve_track_cache_dir(scoped_root, "wikitext2"), scoped_root / "wikitext2")
            self.assertEqual(_resolve_track_cache_dir(scoped_root, "panel"), scoped_root / "panel")

    def test_vram_monitor_uses_mem_get_info_and_uuid_only(self) -> None:
        from utq import eval as utq_eval

        total_b = 96 * (1024**3)
        samples = iter([
            (total_b - 20 * (1024**3), total_b),
            (total_b - 26 * (1024**3), total_b),
            (total_b - 22 * (1024**3), total_b),
        ])
        last_val = (total_b - 22 * (1024**3), total_b)

        def _fake_mem_get_info(dev: str) -> tuple[int, int]:
            nonlocal last_val
            self.assertEqual(dev, "cuda:1")
            try:
                last_val = next(samples)
            except StopIteration:
                pass
            return last_val

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            init=lambda: None,
            mem_get_info=_fake_mem_get_info,
            get_device_properties=lambda _d: types.SimpleNamespace(uuid="11223344-5566-7788-99aa-bbccddeeff00"),
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda)
        captured_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            captured_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="26624\n", stderr="")

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(utq_eval.subprocess, "run", side_effect=_fake_run),
        ):
            baseline_b = 4 * (1024**3)
            with utq_eval._VramMonitor(
                device="cuda:1", used_before_bytes=baseline_b, interval_s=0.01, enable_nvidia_smi=True
            ) as mon:
                mon._sample_once()
                mon._sample_once()

            self.assertEqual(mon.gpu_uuid, "GPU-11223344-5566-7788-99aa-bbccddeeff00")
            self.assertEqual(mon.peak_used_bytes, 26 * (1024**3))
            self.assertEqual(mon.peak_delta_bytes, 22 * (1024**3))
            self.assertEqual(mon.nvidia_smi_peak_mib, 26624.0)
            self.assertTrue(captured_cmds)
            for cmd in captured_cmds:
                self.assertIn("--id=GPU-11223344-5566-7788-99aa-bbccddeeff00", cmd)
                self.assertNotIn("--id=0", cmd)
                self.assertNotIn("--id=1", cmd)


if __name__ == "__main__":
    unittest.main()
