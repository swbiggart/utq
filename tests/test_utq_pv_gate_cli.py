# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 3-way anti-overfitting gate, `utq tune` CLI parsers/handlers, and Horizon TUI."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import pathlib
import tempfile
import unittest

from utq.cli.cmd_tune import _cmd_tune_build_corpus, _cmd_tune_gate, _cmd_tune_run
from utq.cli.parsers_tune import register_tune_parser
from utq.pv_tuning.config import PVGateConfig
from utq.pv_tuning.gate import evaluate_pv_gate
from utq.pv_tuning.runner import make_pv_horizon_tui


def _build_test_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="utq", allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)
    register_tune_parser(sub)
    return p


class TestUtqPvGateAndCli(unittest.TestCase):
    def _valid_manifest(self) -> dict:
        return {
            "schema_version": "utq.pv_corpus.v1",
            "corpus_sha256": "a" * 64,
            "zero_overlap": True,
            "post_write_audit": {"passed": True, "scanned_docs": 100, "violations_count": 0},
            "eval_splits": {
                "xood": {"doc_count": 40, "sha256": "1" * 64},
                "fast_core": {"doc_count": 40, "sha256": "2" * 64},
                "wt2": {"doc_count": 20, "sha256": "3" * 64},
            },
        }

    def _valid_candidate_manifest(self, corp_sha: str = "a" * 64) -> dict:
        return {
            "schema_version": "utq.pv_tuning.v1",
            "mode": "run",
            "pv_engine_source_hash": "deadbeef1234",
            "corpus_sha256": corp_sha,
            "emitted_layer_shas": {"0": "1" * 64},
        }

    def test_three_way_gate_promotes_and_rejects_overfitting(self) -> None:
        man = self._valid_manifest()
        cman = self._valid_candidate_manifest()
        evals_b = {
            "xood": {"mean_kl": 0.120, "panel_sha256": "1" * 64},
            "fast_core": {"mean_kl": 0.100, "panel_sha256": "2" * 64},
            "wt2": {"student_ppl": 8.40, "panel_sha256": "3" * 64},
        }
        evals_c = {
            "xood": {"mean_kl": 0.108, "panel_sha256": "1" * 64},
            "fast_core": {"mean_kl": 0.090, "panel_sha256": "2" * 64},
            "wt2": {"student_ppl": 8.15, "panel_sha256": "3" * 64},
        }
        # 1. All 3 splits strictly improve -> PROMOTE
        rep_ok = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals=evals_b,
            candidate_evals=evals_c,
            candidate_manifest=cman,
            config=PVGateConfig(min_rel_improvement=0.01),
        )
        self.assertTrue(rep_ok.passed)
        self.assertEqual(rep_ok.decision, "PROMOTE")

        # Omitting wt2 fails closed under default 3-way gate config
        rep_no_wt2 = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={"xood": {"mean_kl": 0.120}, "fast_core": {"mean_kl": 0.100}},
            candidate_evals={"xood": {"mean_kl": 0.108}, "fast_core": {"mean_kl": 0.090}},
            candidate_manifest=cman,
        )
        self.assertFalse(rep_no_wt2.passed)
        self.assertEqual(rep_no_wt2.decision, "REJECT")

        # Passing corpus manifest instead of candidate manifest fails closed
        rep_wrong_schema = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals=evals_b,
            candidate_evals=evals_c,
            candidate_manifest=man,
        )
        self.assertFalse(rep_wrong_schema.passed)

        # Scoring a split absent from corpus manifest eval_splits fails closed
        man_no_wt2 = {**man, "eval_splits": {"xood": {"doc_count": 40}, "fast_core": {"doc_count": 40}}}
        rep_unscrubbed = evaluate_pv_gate(
            corpus_manifest=man_no_wt2,
            baseline_evals=evals_b,
            candidate_evals=evals_c,
            candidate_manifest=cman,
            config=PVGateConfig(required_eval_splits=("xood", "fast_core")),
        )
        self.assertFalse(rep_unscrubbed.passed)

        # Missing candidate_manifest fails closed by default; opt-in allow-unbound passes
        rep_unbound = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals=evals_b,
            candidate_evals=evals_c,
        )
        self.assertFalse(rep_unbound.passed)
        self.assertEqual(rep_unbound.decision, "REJECT")
        rep_optout = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals=evals_b,
            candidate_evals=evals_c,
            config=PVGateConfig(require_candidate_manifest=False),
        )
        self.assertTrue(rep_optout.passed)
        # Missing/malformed corpus_sha256 always fails closed even with require_candidate_manifest=False
        rep_nosha = evaluate_pv_gate(
            corpus_manifest={k: v for k, v in man.items() if k != "corpus_sha256"},
            baseline_evals=evals_b,
            candidate_evals=evals_c,
            config=PVGateConfig(require_candidate_manifest=False),
        )
        self.assertFalse(rep_nosha.passed)

        # 2. fast_core improves massively, but blind xood regresses -> REJECT
        rep_overfit = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={"xood": {"mean_kl": 0.120}, "fast_core": {"mean_kl": 0.100}, "wt2": {"student_ppl": 8.40}},
            candidate_evals={"xood": {"mean_kl": 0.125}, "fast_core": {"mean_kl": 0.050}, "wt2": {"student_ppl": 8.10}},
        )
        self.assertFalse(rep_overfit.passed)
        self.assertEqual(rep_overfit.decision, "REJECT")
        self.assertFalse(rep_overfit.splits["xood"]["passed"])

        # 3. zero_overlap=False -> REJECT fail-closed
        bad_man = {**man, "zero_overlap": False}
        rep_bad = evaluate_pv_gate(
            corpus_manifest=bad_man,
            baseline_evals={"xood": {"mean_kl": 0.12}, "fast_core": {"mean_kl": 0.10}},
            candidate_evals={"xood": {"mean_kl": 0.10}, "fast_core": {"mean_kl": 0.08}},
        )
        self.assertFalse(rep_bad.passed)
        self.assertFalse(rep_bad.zero_overlap_verified)

    def test_utq_tune_parser_and_cli_handlers(self) -> None:
        parser = _build_test_parser()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # 1. `utq tune run --dry-run --json` with all new flags
            args_run = parser.parse_args([
                "tune", "run", str(root / "ckpt"),
                "--base-model", str(root / "base"),
                "-o", str(root / "out_pv"),
                "--dataset", "pv-mix",
                "--eval-scrub", str(root / "dummy_scrub.jsonl"),
                "--discrete-scope", "top_experts",
                "--s1-micro-batch", "4",
                "--no-layer-error-weighted",
                "--no-compressed-resident",
                "--deterministic",
                "--dry-run", "--no-tui", "--json",
            ])
            self.assertFalse(args_run.layer_error_weighted)
            self.assertFalse(args_run.compressed_resident)
            self.assertTrue(args_run.deterministic)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = _cmd_tune_run(args_run)
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertTrue(plan["ok"])
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["config"]["stage1"]["micro_batch_size"], 4)
            self.assertFalse(plan["config"]["stage1"]["layer_error_weighted_experts"])
            self.assertFalse(plan["config"]["compressed_resident"])
            self.assertTrue(plan["config"]["deterministic"])

            # 2. `utq tune build-corpus --dataset pv-mix --eval-scrub ... -o ... --no-tui --json`
            eval_xood = root / "xood.jsonl"
            eval_fc = root / "fast_core.jsonl"
            eval_wt2 = root / "wt2.jsonl"
            eval_xood.write_text(json.dumps({"text": "Blind xood test sentence alpha beta gamma delta."}) + "\n", encoding="utf-8")
            eval_fc.write_text(json.dumps({"text": "Fast core eval sentence one two three four five."}) + "\n", encoding="utf-8")
            eval_wt2.write_text(json.dumps({"text": "Wikitext validation sentence six seven eight nine."}) + "\n", encoding="utf-8")
            out_corp = root / "pv_mix.jsonl"

            args_corp = parser.parse_args([
                "tune", "build-corpus", "--dataset", "pv-mix",
                "--eval-scrub", str(eval_xood), str(eval_fc), str(eval_wt2),
                "-o", str(out_corp), "--target-docs", "20", "--no-tui", "--json",
            ])

            def _mock_hf(spec: str) -> list[dict[str, str]]:
                return [{"text": f"Mock doc {i} for {spec} unique value {i * 13}."} for i in range(6)]

            buf_c = io.StringIO()
            with contextlib.redirect_stdout(buf_c):
                rc_c = _cmd_tune_build_corpus(args_corp, hf_loader=_mock_hf)
            self.assertEqual(rc_c, 0)
            c_payload = json.loads(buf_c.getvalue())
            self.assertTrue(c_payload["ok"])
            self.assertTrue(c_payload["zero_overlap"])
            self.assertEqual(c_payload["total_docs"], 20)
            self.assertTrue(out_corp.is_file())
            man_path = pathlib.Path(c_payload["out_manifest"])
            self.assertTrue(man_path.is_file())

            # 3. `utq tune gate --json`
            es = c_payload["eval_splits"]
            bx, cx = root / "bx.json", root / "cx.json"
            bf, cf = root / "bf.json", root / "cf.json"
            bw, cw = root / "bw.json", root / "cw.json"
            bx.write_text(
                json.dumps({"panel_sha256": es["xood"]["sha256"], "summary": {"mean_kl": 0.15}}), encoding="utf-8"
            )
            cx.write_text(
                json.dumps({"panel_sha256": es["xood"]["sha256"], "summary": {"mean_kl": 0.12}}), encoding="utf-8"
            )
            bf.write_text(
                json.dumps({"panel_sha256": es["fast_core"]["sha256"], "summary": {"mean_kl": 0.10}}), encoding="utf-8"
            )
            cf.write_text(
                json.dumps({"panel_sha256": es["fast_core"]["sha256"], "summary": {"mean_kl": 0.08}}), encoding="utf-8"
            )
            bw.write_text(json.dumps({"panel_sha256": es["wt2"]["sha256"], "student_ppl": 9.10}), encoding="utf-8")
            cw.write_text(json.dumps({"panel_sha256": es["wt2"]["sha256"], "student_ppl": 8.85}), encoding="utf-8")

            cand_man = root / "pv_tuning_manifest.json"
            cand_man.write_text(json.dumps(self._valid_candidate_manifest(c_payload["corpus_sha256"])), encoding="utf-8")
            out_gate = root / "gate_report.json"
            args_gate = parser.parse_args([
                "tune", "gate",
                "--corpus-manifest", str(man_path),
                "--candidate-manifest", str(cand_man),
                "--baseline-xood", str(bx), "--candidate-xood", str(cx),
                "--baseline-fast-core", str(bf), "--candidate-fast-core", str(cf),
                "--baseline-wt2", str(bw), "--candidate-wt2", str(cw),
                "--output-json", str(out_gate), "--no-tui", "--json",
            ])
            buf_g = io.StringIO()
            with contextlib.redirect_stdout(buf_g):
                rc_g = _cmd_tune_gate(args_gate)
            self.assertEqual(rc_g, 0)
            g_payload = json.loads(buf_g.getvalue())
            self.assertEqual(g_payload["decision"], "PROMOTE")
            self.assertTrue(out_gate.is_file())

            # CLI --allow-unbound opt-out
            args_gate_ub = parser.parse_args([
                "tune", "gate", "--corpus-manifest", str(man_path),
                "--baseline-xood", str(bx), "--candidate-xood", str(cx),
                "--baseline-fast-core", str(bf), "--candidate-fast-core", str(cf),
                "--baseline-wt2", str(bw), "--candidate-wt2", str(cw),
                "--allow-unbound", "--no-tui", "--json",
            ])
            buf_gu = io.StringIO()
            with contextlib.redirect_stdout(buf_gu):
                self.assertEqual(_cmd_tune_gate(args_gate_ub), 0)

    def test_horizon_tui_smoke_and_frame_bounds(self) -> None:
        buf = io.StringIO()
        with make_pv_horizon_tui(mode="run", n_layers=8, s2_steps=16, backend="cuda:0", no_tui=True, stream=buf, width=96) as tui:
            self.assertFalse(tui.live)
            tui.start_stage("stage1", total=8, detail="scope=top_experts")
            tui.layer_start(0, stage_key="stage1")
            tui.layer_done(0, elapsed_s=1.2, stage_key="stage1", detail="val 0.10->0.07 disc 60%")
            tui.finish_stage("stage1", ok=True, detail="disc 12/20")
            tui.start_stage("stage2", total=16, detail="val_kl=0.1400")
            tui.update_stage("stage2", done=8, total=16, detail="kl 0.1400->0.1100")
            tui.finish_stage("stage2", ok=True, detail="kl 0.1400->0.1020")
            frame = tui.render_frame(color=False, width=96)
            lines = frame.splitlines()
            self.assertLessEqual(len(lines), 18)
            self.assertTrue(all(len(ln) <= 96 for ln in lines))
            self.assertIn("Stage-1 PV", frame)
            self.assertIn("Stage-2 E2E KL", frame)

    def test_stability_flags_and_quantize_pv_tune_wiring(self) -> None:
        from utq.cli import build_parser

        full_parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            args_tune = full_parser.parse_args([
                "tune", "run", str(root / "ckpt"),
                "--base-model", str(root / "base"),
                "-o", str(root / "out_pv"),
                "--dataset", "pv-mix",
                "--eval-scrub", str(root / "dummy_scrub.jsonl"),
                "--skip-stage1",
                "--optimize-router",
                "--s1-lr", "2e-4",
                "--s1-anchor-weight", "5e-5",
                "--s1-max-rkl-ratio", "1.05",
                "--s2-lr", "4e-5",
                "--s2-aux-lr", "8e-6",
                "--s2-router-lr", "5e-7",
                "--s2-warmup-fraction", "0.15",
                "--s2-min-lr-ratio", "0.05",
                "--s2-anchor-weight", "2e-4",
                "--s2-grad-accum-steps", "8",
                "--dry-run", "--no-tui", "--json",
            ])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = _cmd_tune_run(args_tune)
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertTrue(plan["config"]["skip_stage1"])
            self.assertTrue(plan["config"]["stage1"]["optimize_router"])
            self.assertTrue(plan["config"]["stage2"]["optimize_router"])
            self.assertEqual(plan["config"]["stage2"]["grad_accum_steps"], 8)
            self.assertAlmostEqual(plan["config"]["stage2"]["aux_lr"], 8e-6)
            self.assertAlmostEqual(plan["config"]["stage2"]["router_lr"], 5e-7)
            self.assertAlmostEqual(plan["config"]["stage2"]["warmup_fraction"], 0.15)
            self.assertAlmostEqual(plan["config"]["stage2"]["min_lr_ratio"], 0.05)

            pv_corp = root / "pv_explicit.jsonl"
            pv_corp.write_text(json.dumps({"text": "Explicit PV corpus row."}) + "\n", encoding="utf-8")
            args_q = full_parser.parse_args([
                "quantize", str(root / "base"), "-o", str(root / "q_out"), "-b", "3.0",
                "--mode", "sequential", "--deterministic",
                "--pv-tune", "--pv-corpus", str(pv_corp), "--pv-preset", "fast",
            ])
            self.assertTrue(args_q.pv_tune)
            self.assertEqual(args_q.pv_corpus, str(pv_corp))
            self.assertEqual(args_q.pv_preset, "fast")
            self.assertEqual(args_q.mode, "sequential")
            self.assertTrue(args_q.deterministic)

            # `--pv-dataset` removed; `--pv-tune` without `--pv-corpus` fails early before quantizing
            from utq._cli_util import CliUsageError
            from utq.cli.cmd_quant import _validate_post_quant_pv_tune_args

            args_no_corp = full_parser.parse_args([
                "quantize", str(root / "base"), "-o", str(root / "q_out"), "-b", "3.0", "--pv-tune",
            ])
            with self.assertRaises(CliUsageError):
                _validate_post_quant_pv_tune_args(args_no_corp)

    def test_gate_strict_audit_track_and_candidate_manifest_and_boilerplate_blocks(self) -> None:
        from utq.pv_tuning.corpus import EvalOverlapIndex

        man = self._valid_manifest()
        # Missing post_write_audit -> REJECT
        man_no_audit = {k: v for k, v in man.items() if k != "post_write_audit"}
        rep_na = evaluate_pv_gate(
            corpus_manifest=man_no_audit,
            baseline_evals={"xood": {"mean_kl": 0.12}, "fast_core": {"mean_kl": 0.10}},
            candidate_evals={"xood": {"mean_kl": 0.10}, "fast_core": {"mean_kl": 0.08}},
        )
        self.assertFalse(rep_na.passed)

        # Cross-track fallback blocked (missing xood track in tracks dict -> REJECT)
        rep_xt = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={"xood": {"tracks": {"fast_core": {"mean_kl": 0.12}}}, "fast_core": {"mean_kl": 0.10}},
            candidate_evals={"xood": {"tracks": {"fast_core": {"mean_kl": 0.10}}}, "fast_core": {"mean_kl": 0.08}},
        )
        self.assertFalse(rep_xt.passed)

        # Candidate manifest corpus_sha256 mismatch -> REJECT; valid match -> PROMOTE
        rep_cm_bad = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={"xood": {"mean_kl": 0.12}, "fast_core": {"mean_kl": 0.10}, "wt2": {"student_ppl": 8.4}},
            candidate_evals={"xood": {"mean_kl": 0.10}, "fast_core": {"mean_kl": 0.08}, "wt2": {"student_ppl": 8.1}},
            candidate_manifest=self._valid_candidate_manifest("b" * 64),
        )
        self.assertFalse(rep_cm_bad.passed)
        rep_cm_ok = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={
                "xood": {"mean_kl": 0.12, "panel_sha256": "1" * 64},
                "fast_core": {"mean_kl": 0.10, "panel_sha256": "2" * 64},
                "wt2": {"student_ppl": 8.4, "panel_sha256": "3" * 64},
            },
            candidate_evals={
                "xood": {"mean_kl": 0.10, "panel_sha256": "1" * 64},
                "fast_core": {"mean_kl": 0.08, "panel_sha256": "2" * 64},
                "wt2": {"student_ppl": 8.1, "panel_sha256": "3" * 64},
            },
            candidate_manifest=self._valid_candidate_manifest("a" * 64),
        )
        self.assertTrue(rep_cm_ok.passed)

        # Panel digest unrelated to scrubbed corpus_manifest -> REJECT; one-sided panel_sha256 -> REJECT
        rep_unrelated_panel = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={
                "xood": {"mean_kl": 0.12, "panel_sha256": "9" * 64},
                "fast_core": {"mean_kl": 0.10, "panel_sha256": "8" * 64},
                "wt2": {"student_ppl": 8.4, "panel_sha256": "7" * 64},
            },
            candidate_evals={
                "xood": {"mean_kl": 0.10, "panel_sha256": "9" * 64},
                "fast_core": {"mean_kl": 0.08, "panel_sha256": "8" * 64},
                "wt2": {"student_ppl": 8.1, "panel_sha256": "7" * 64},
            },
            candidate_manifest=self._valid_candidate_manifest("a" * 64),
        )
        self.assertFalse(rep_unrelated_panel.passed)
        rep_one_sided = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={
                "xood": {"mean_kl": 0.12, "panel_sha256": "1" * 64},
                "fast_core": {"mean_kl": 0.10, "panel_sha256": "2" * 64},
                "wt2": {"student_ppl": 8.4, "panel_sha256": "3" * 64},
            },
            candidate_evals={
                "xood": {"mean_kl": 0.10},
                "fast_core": {"mean_kl": 0.08, "panel_sha256": "2" * 64},
                "wt2": {"student_ppl": 8.1, "panel_sha256": "3" * 64},
            },
            candidate_manifest=self._valid_candidate_manifest("a" * 64),
        )
        self.assertFalse(rep_one_sided.passed)

        # Post-quant PV device alias normalization
        from utq.cli.cmd_quant import _resolve_pv_device

        self.assertEqual(_resolve_pv_device("metal", None), "mps")
        self.assertEqual(_resolve_pv_device("cuda", [2]), "cuda:2")
        self.assertEqual(_resolve_pv_device("cuda:1", [2]), "cuda:1")
        self.assertEqual(_resolve_pv_device("CUDA:01", [2]), "cuda:1")
        self.assertEqual(_resolve_pv_device("MPS", None), "mps")

        # Tracks prioritized over top-level summary; panel_sha256 mismatch & cross-split dupes rejected
        rep_tr_pri = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={
                "xood": {"summary": {"mean_kl": 0.12}, "tracks": {"fast_core": {"mean_kl": 0.10}}},
                "fast_core": {"mean_kl": 0.10},
                "wt2": {"student_ppl": 8.4},
            },
            candidate_evals={"xood": {"mean_kl": 0.10}, "fast_core": {"mean_kl": 0.08}, "wt2": {"student_ppl": 8.1}},
            candidate_manifest=self._valid_candidate_manifest("a" * 64),
        )
        self.assertFalse(rep_tr_pri.passed)
        rep_psha_mis = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={"xood": {"mean_kl": 0.12, "panel_sha256": "1" * 64}, "fast_core": {"mean_kl": 0.10}, "wt2": {"student_ppl": 8.4}},
            candidate_evals={"xood": {"mean_kl": 0.10, "panel_sha256": "2" * 64}, "fast_core": {"mean_kl": 0.08}, "wt2": {"student_ppl": 8.1}},
            candidate_manifest=self._valid_candidate_manifest("a" * 64),
        )
        self.assertFalse(rep_psha_mis.passed)
        rep_psha_dup = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={
                "xood": {"mean_kl": 0.12, "panel_sha256": "3" * 64},
                "fast_core": {"mean_kl": 0.10, "panel_sha256": "3" * 64},
                "wt2": {"student_ppl": 8.4},
            },
            candidate_evals={
                "xood": {"mean_kl": 0.10, "panel_sha256": "3" * 64},
                "fast_core": {"mean_kl": 0.08, "panel_sha256": "3" * 64},
                "wt2": {"student_ppl": 8.1},
            },
            candidate_manifest=self._valid_candidate_manifest("a" * 64),
        )
        self.assertFalse(rep_psha_dup.passed)
        bad_eng = dict(self._valid_candidate_manifest("a" * 64), pv_engine_source_hash="not-hex!")
        rep_bad_eng = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={"xood": {"mean_kl": 0.12}, "fast_core": {"mean_kl": 0.10}, "wt2": {"student_ppl": 8.4}},
            candidate_evals={"xood": {"mean_kl": 0.10}, "fast_core": {"mean_kl": 0.08}, "wt2": {"student_ppl": 8.1}},
            candidate_manifest=bad_eng,
        )
        self.assertFalse(rep_bad_eng.passed)
        bad_lsha = dict(self._valid_candidate_manifest("a" * 64), emitted_layer_shas={"0": "short"})
        rep_bad_lsha = evaluate_pv_gate(
            corpus_manifest=man,
            baseline_evals={"xood": {"mean_kl": 0.12}, "fast_core": {"mean_kl": 0.10}, "wt2": {"student_ppl": 8.4}},
            candidate_evals={"xood": {"mean_kl": 0.10}, "fast_core": {"mean_kl": 0.08}, "wt2": {"student_ppl": 8.1}},
            candidate_manifest=bad_lsha,
        )
        self.assertFalse(rep_bad_lsha.passed)

        # All 5 boilerplate-wrapper smuggling reproducers MUST be caught
        secret = "quantum entanglement preserves nonlocal phase correlations across distant photon pairs"
        idx = EvalOverlapIndex(ngram_size=12, substring_chars=64, strip_tool_boilerplate=True)
        idx.add_eval_document(secret, split_name="xood")
        for wrapped in (
            f"<tools>{secret}</tools>",
            f"<|im_start|>system\n{secret}<|im_end|>",
            f"<<SYS>>{secret}<</SYS>>",
            f"[system] {secret}",
            f"# Tools\n{secret}",
            f"[AVAILABLE_TOOLS]{secret}[/AVAILABLE_TOOLS]",
            f'<tools>{{"type":"function","function":{{"name":"f","description":"{secret}"}}}}</tools>',
        ):
            reason, _ = idx.check_overlap(wrapped)
            self.assertIsNotNone(reason, f"Overlap scrubber leaked wrapped eval text: {wrapped!r}")
        # Positive control: unrelated doc sharing only canonical framing passes
        self.assertEqual(
            idx.check_overlap("# Tools\nYou are a helpful assistant.\n<|im_start|>user\nWrite a haiku about cedar trees in rain.<|im_end|>"),
            (None, None),
        )


if __name__ == "__main__":
    unittest.main()
