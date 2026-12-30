# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for UTQ 0.2.0 CLI, PV gate, search budget, and completion audit fixes."""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq.cli import build_parser, main as cli_main  # noqa: E402
from utq.cli.cmd_completion import generate_completion_script  # noqa: E402
from utq.pv_tuning.gate import evaluate_pv_gate, extract_eval_kl_and_domains  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli_main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class TestUtq020CliAuditFixes(unittest.TestCase):
    def test_inline_pv_tune_uses_full_output_dir_from_different_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            nested_out = root / "deep" / "nested" / "model-utq"
            nested_out.mkdir(parents=True)
            other_cwd = root / "other_cwd"
            other_cwd.mkdir()
            pv_corp = root / "pv.jsonl"
            pv_corp.write_text(json.dumps({"text": "sample row"}) + "\n", encoding="utf-8")
            seen: list[pathlib.Path] = []

            def _fake_pv(**kw: object) -> dict[str, object]:
                seen.append(pathlib.Path(str(kw["checkpoint"])))
                out_cand = pathlib.Path(str(kw["out_dir"]))
                out_cand.mkdir(parents=True, exist_ok=True)
                return {"out_dir": str(out_cand), "before_kl": 0.2, "after_kl": 0.1}

            fake_pipe = mock.MagicMock()
            fake_pipe.QuantizeConfig = lambda **kw: type("C", (), kw)()
            fake_pipe.quantize_model.return_value = {"out_dir": nested_out.name, "encoded_layers": 1}

            old_cwd = pathlib.Path.cwd()
            try:
                os.chdir(other_cwd)
                with (
                    mock.patch("importlib.util.find_spec", return_value=object()),
                    mock.patch.dict(sys.modules, {"utq.pipeline": fake_pipe}),
                    mock.patch("utq.cli.cmd_tune.run_pv_pipeline", side_effect=_fake_pv),
                    mock.patch("utq.cli.convert_pv.verify_utq_dir", return_value={"ok": True}),
                ):
                    rc, out, err = _run_cli([
                        "quantize", "./m", "-o", str(nested_out), "-b", "3.0", "--allow-rtn-fallback",
                        "--pv-tune", "--pv-corpus", str(pv_corp), "--pv-preset", "fast",
                    ])
            finally:
                os.chdir(old_cwd)
            self.assertEqual(rc, 0, err)
            self.assertEqual(seen, [nested_out])
            self.assertIn("PV-Tuned ->", out)

    def test_gate_accepts_single_track_eval_panel_reports(self) -> None:
        sha_x = "a" * 64
        sha_f = "b" * 64
        sha_w = "c" * 64
        corpus_sha = "d" * 64
        manifest = {
            "schema_version": "utq.pv_corpus.v1",
            "zero_overlap": True,
            "corpus_sha256": corpus_sha,
            "eval_splits": {
                "xood": {"doc_count": 40, "sha256": sha_x},
                "fast_core": {"doc_count": 40, "sha256": sha_f},
                "wt2": {"doc_count": 20, "sha256": sha_w},
            },
            "post_write_audit": {"passed": True, "scanned_docs": 100, "violations_count": 0},
        }
        cand_man = {
            "schema_version": "utq.pv_tuning.v1",
            "mode": "run",
            "pv_engine_source_hash": "deadbeef1234",
            "corpus_sha256": corpus_sha,
            "emitted_layer_shas": {"0": sha_x},
        }
        mk_panel = lambda kl, psha: {  # noqa: E731
            "tracks": {"panel": {"mean_kl": kl, "panel_sha256": psha, "by_domain": {"code": kl}}}
        }
        mk_wt2 = lambda kl: {"tracks": {"wt2": {"mean_kl": kl, "panel_sha256": sha_w}}}  # noqa: E731
        _, val, _ = extract_eval_kl_and_domains(mk_panel(0.12, sha_x), split_name="xood")
        self.assertAlmostEqual(val, 0.12)
        with self.assertRaises(ValueError):
            extract_eval_kl_and_domains(mk_panel(0.12, sha_x), split_name="wt2")
        rep = evaluate_pv_gate(
            corpus_manifest=manifest,
            baseline_evals={"xood": mk_panel(0.20, sha_x), "fast_core": mk_panel(0.15, sha_f), "wt2": mk_wt2(0.18)},
            candidate_evals={"xood": mk_panel(0.18, sha_x), "fast_core": mk_panel(0.13, sha_f), "wt2": mk_wt2(0.16)},
            candidate_manifest=cand_man,
        )
        self.assertTrue(rep.passed, rep.reasons)
        # Duplicate digest across xood and fast_core must still fail closed.
        dup_splits = {
            "xood": {"doc_count": 40, "sha256": sha_x},
            "fast_core": {"doc_count": 40, "sha256": sha_x},
            "wt2": {"doc_count": 20, "sha256": sha_w},
        }
        rep_dup = evaluate_pv_gate(
            corpus_manifest={**manifest, "eval_splits": dup_splits},
            baseline_evals={"xood": mk_panel(0.20, sha_x), "fast_core": mk_panel(0.15, sha_x), "wt2": mk_wt2(0.18)},
            candidate_evals={"xood": mk_panel(0.18, sha_x), "fast_core": mk_panel(0.13, sha_x), "wt2": mk_wt2(0.16)},
            candidate_manifest=cand_man,
        )
        self.assertFalse(rep_dup.passed)

    def test_search_config_dir_and_local_dir_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_dir = pathlib.Path(td) / "model"
            cfg_dir.mkdir()
            (cfg_dir / "config.json").write_text(json.dumps({
                "model_type": "llama", "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 4, "hidden_size": 128, "head_dim": 32,
            }), encoding="utf-8")
            rc_local, _, err_local = _run_cli(["search", str(cfg_dir), "--device-memory-gib", "24"])
            self.assertEqual(rc_local, 2)
            self.assertIn("--config-dir", err_local)
            rc_noconf, _, err_noconf = _run_cli(["search", "org/Model", "--config-dir", str(cfg_dir)])
            self.assertEqual(rc_noconf, 2)
            self.assertIn("--device-memory-gib", err_noconf)
            with mock.patch("utq.cli.cmd_index_ops.search_utq_models", return_value={"total_repos": 0, "authors": []}):
                rc_ok, out_ok, err_ok = _run_cli([
                    "search", "org/Model", "--config-dir", str(cfg_dir), "--device-memory-gib", "24", "--json",
                ])
            self.assertEqual(rc_ok, 0, err_ok)
            payload = json.loads(out_ok)
            self.assertIn("memory_budget", payload)

    def test_pv_tune_orphan_incompatible_and_sequential_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corp = pathlib.Path(td) / "c.jsonl"
            corp.write_text('{"text":"hi"}\n', encoding="utf-8")
            for argv in (
                ["quantize", "./m", "-o", "./o", "-b", "3.0", "--pv-corpus", str(corp)],
                ["quantize", "./m", "-o", "./o", "-b", "3.0", "--pv-preset", "fast"],
                ["quantize", "./m", "-o", "./o", "-b", "3.0", "--no-finalize", "--pv-tune", "--pv-corpus", str(corp)],
                ["calibrate", "./m", "--dataset", "mix", "--hessians-only", "--save-hessians-dir", "./h",
                 "--pv-tune", "--pv-corpus", str(corp)],
                ["calibrate", "./m", "--dataset", "mix", "--target", "3.0=./o", "--mode", "sequential",
                 "--embed-bpw", "4.0"],
            ):
                rc, _, _ = _run_cli(argv)
                self.assertEqual(rc, 2, f"expected exit 2 for {argv}")

    def test_tune_run_dry_run_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = pathlib.Path(td) / "ckpt"
            ckpt.mkdir()
            corp = pathlib.Path(td) / "c.jsonl"
            corp.write_text('{"text":"hi"}\n', encoding="utf-8")
            rc1, _, err1 = _run_cli([
                "tune", "run", str(ckpt), "--base-model", "./b", "-o", str(pathlib.Path(td) / "out"),
                "--dataset", "pv-mix", "--dry-run",
            ])
            self.assertEqual(rc1, 2)
            self.assertIn("--eval-scrub", err1)
            rc2, _, err2 = _run_cli([
                "tune", "run", str(ckpt), "--base-model", "./b", "-o", str(pathlib.Path(td) / "out"),
                "--corpus", str(corp), "--mode", "stage1", "--skip-stage1", "--dry-run",
            ])
            self.assertEqual(rc2, 2)
            self.assertIn("--skip-stage1", err2)

    def test_vram_budget_help_is_command_specific(self) -> None:
        p = build_parser()
        sub = next(a for a in p._actions if hasattr(a, "choices") and isinstance(a.choices, dict)).choices
        self.assertNotIn("--target-bytes", sub["plan"].format_help())
        self.assertNotIn("--target-gib", sub["search"].format_help())
        self.assertNotIn("--target-bytes", sub["search"].format_help())

    def test_shell_completions_global_flags_and_positional_choices(self) -> None:
        bash_s = generate_completion_script("bash")
        zsh_s = generate_completion_script("zsh")
        fish_s = generate_completion_script("fish")
        if shutil.which("bash"):
            self.assertEqual(subprocess.run(["bash", "-n"], input=bash_s, text=True, check=False).returncode, 0)
        if shutil.which("zsh"):
            self.assertEqual(subprocess.run(["zsh", "-n"], input=zsh_s, text=True, check=False).returncode, 0)
        for text in (bash_s, zsh_s, fish_s):
            self.assertIn("serve", text)
            self.assertIn("engram-dir", text)
            self.assertIn("fish", text)
        probe = (
            f"{bash_s}\n"
            "COMP_WORDS=(utq -q tune ''); COMP_CWORD=3; _utq_complete; echo \"A:${COMPREPLY[*]}\"\n"
            "COMP_WORDS=(utq omlx ''); COMP_CWORD=2; _utq_complete; echo \"B:${COMPREPLY[*]}\"\n"
            "COMP_WORDS=(utq completion ''); COMP_CWORD=2; _utq_complete; echo \"C:${COMPREPLY[*]}\"\n"
        )
        res = subprocess.run(["bash", "-c", probe], capture_output=True, text=True, check=True)
        self.assertIn("run", res.stdout)
        self.assertIn("B:serve", res.stdout)
        self.assertIn("bash zsh fish", res.stdout)


if __name__ == "__main__":
    unittest.main()
