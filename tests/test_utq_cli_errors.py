#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for shared capability matrix, wheel headers, eval Hub/footprint, and CLI guards."""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq import _native, cli  # noqa: E402
from utq._cli_util import CliUsageError, parse_layer_spec  # noqa: E402
from utq.card.capabilities import (  # noqa: E402
    MIN_TRANSFORMERS_QUANTIZER_VERSION,
    RUNTIME_CAPABILITIES,
    VERIFIED_VLLM_VERSION,
)
from utq.card.render import render_model_card  # noqa: E402
from utq.eval.footprint import measure_disk_footprint  # noqa: E402
from utq.eval.ppl import compare_reports  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


class TestCapabilityMatrixAndPackagingHeaders(unittest.TestCase):
    def test_model_card_pinned_to_shared_capability_constants(self) -> None:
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
        for kinds in ({"dense": 4}, {"moe": 2, "dense": 2}):
            summ = dict(base_summary, kind_counts=kinds)
            md = render_model_card(summ, repo_id="org/Demo-UTQ")
            self.assertIn(VERIFIED_VLLM_VERSION, md)
            self.assertIn(MIN_TRANSFORMERS_QUANTIZER_VERSION, md)
            for cap in RUNTIME_CAPABILITIES:
                self.assertIn(cap.runtime, md)
                self.assertIn(cap.packaging, md)
                self.assertIn(cap.status, md)

    def test_packaging_stages_all_three_headers_and_build_script(self) -> None:
        pyproject_txt = (UTQ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        manifest_txt = (UTQ_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        build_sh_txt = (UTQ_ROOT / "scripts/build_wheels.sh").read_text(encoding="utf-8")

        self.assertIn('"utq._native_metal"', pyproject_txt)
        for ver in ("3.9", "3.10", "3.11", "3.12"):
            self.assertIn(f"Programming Language :: Python :: {ver}", pyproject_txt)
        self.assertIn("scripts/build_wheels.sh", manifest_txt)
        self.assertIn("include/utq_cuda_runtime.h", build_sh_txt)
        self.assertIn("include/utq_metal_runtime.h", build_sh_txt)

        hdrs = _native.locate_runtime_headers()
        self.assertEqual(set(hdrs.keys()), {"utq_v1.h", "utq_cuda_runtime.h", "utq_metal_runtime.h"})
        for p in hdrs.values():
            self.assertTrue(p.is_file())


class TestEvalHubSnapshotFootprintAndCompareGuards(unittest.TestCase):
    def test_footprint_counts_checkpoint_inside_dot_cache_parent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            snap = pathlib.Path(td) / ".cache" / "huggingface" / "hub" / "models--org--demo" / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            (snap / "model-utq-L000.safetensors").write_bytes(b"\x01" * 4096)
            (snap / "config.json").write_text('{"model_type":"demo"}\n', encoding="utf-8")
            nested_cache = snap / ".cache"
            nested_cache.mkdir()
            (nested_cache / "ignored.safetensors").write_bytes(b"\x02" * 8192)

            fp = measure_disk_footprint(snap)
            self.assertEqual(fp["weight_files_bytes"], 4096)
            self.assertGreater(fp["disk_total_bytes"], 4096)
            self.assertLess(fp["disk_total_bytes"], 8192)

    def test_eval_resolves_hub_snapshot_once_and_preverifies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            snap = pathlib.Path(td) / ".cache" / "huggingface" / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            # Write corrupt utq_config.json so verify_utq_dir MUST reject before loading student!
            (snap / "utq_config.json").write_text('{"schema_version":"utq.v1","packaging_mode":"complete"}\n')
            wikitext = pathlib.Path(td) / "wt.txt"
            wikitext.write_text("hello world\n", encoding="utf-8")

            from utq.eval.harness import evaluate_utq_checkpoint

            fake_torch = mock.MagicMock()
            fake_transformers = mock.MagicMock()
            fake_hf = mock.MagicMock()
            fake_skel = mock.MagicMock()
            fake_skel._resolve_utq_model_dir.return_value = snap
            with mock.patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "torch.nn": mock.MagicMock(),
                    "torch.nn.functional": mock.MagicMock(),
                    "transformers": fake_transformers,
                    "utq.hf": fake_hf,
                    "utq.hf.skeleton": fake_skel,
                },
            ):
                with self.assertRaisesRegex(ValueError, "UTQ directory verification failed"):
                    evaluate_utq_checkpoint(
                        model_spec="org/demo-utq",
                        wikitext_path=wikitext,
                        device="cpu",
                    )
                fake_skel._resolve_utq_model_dir.assert_called_once_with("org/demo-utq")
                fake_hf.load.assert_not_called()

    def test_compare_rejects_mismatched_teacher_metadata(self) -> None:
        docs = [
            {
                "doc_id": f"d{i}",
                "domain": "code",
                "tokens": 10,
                "confident_tokens": 5,
                "sum_kl": 0.1 * i,
                "sum_rev_kl": 0.1 * i,
                "top1_matches": 9,
                "confident_flips": 0,
            }
            for i in range(12)
        ]
        rep_a = {
            "arm_name": "a",
            "track": "panel",
            "panel_sha256": "a" * 64,
            "metadata": {"teacher": "org/Model-A", "fp32_lm_head": True},
            "doc_stats": docs,
        }
        rep_b = {
            "arm_name": "b",
            "track": "panel",
            "panel_sha256": "a" * 64,
            "metadata": {"teacher": "org/Model-B", "fp32_lm_head": True},
            "doc_stats": docs,
        }
        with self.assertRaisesRegex(ValueError, "mismatched metadata.teacher"):
            compare_reports(rep_a, rep_b, n_bootstrap=100)
        with self.assertRaisesRegex(ValueError, "mismatched metadata.teacher"):
            compare_reports(rep_a, rep_b, n_bootstrap=100, allow_panel_mismatch=True)
        res = compare_reports(rep_a, rep_b, n_bootstrap=100, allow_teacher_mismatch=True)
        self.assertEqual(res["arm_a"]["arm_name"], "a")


class TestCliPolishGuards(unittest.TestCase):
    def test_calibrate_rejects_inline_aux_plan_before_ml_imports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            plan_p = root / "aux_plan.json"
            plan_p.write_text(
                json.dumps({
                    "schema_version": "utq.plan.v1",
                    "layers": {"0": {"bpw_x2": 7, "codebook_id": 0}},
                    "aux_quant_adjustments": {
                        "embed": {"key": "model.embed_tokens.weight", "bpw_x2": 8, "bpw": 4.0},
                    },
                }),
                encoding="utf-8",
            )
            rc, _, err = _run_cli([
                "calibrate",
                str(root / "model"),
                "--corpus",
                str(root / "cal.jsonl"),
                "--target",
                f"plan:{plan_p}={root / 'out'}",
            ])
            self.assertEqual(rc, 2)
            self.assertIn("--hessians-only", err)
            self.assertIn("utq quantize", err)

    def test_duplicate_gpus_and_overlapping_layers_rejected(self) -> None:
        for bad_gpus in ("0,cuda:0", "1,1"):
            rc_q, _, err_q = _run_cli(["quantize", "./m", "-o", "./o", "-b", "3.5", "--gpus", bad_gpus])
            self.assertEqual(rc_q, 2)
            self.assertIn("duplicate GPU index", err_q)

            rc_c, _, err_c = _run_cli([
                "calibrate", "./m", "--corpus", "./c.jsonl", "--target", "3.5=./o", "--gpus", bad_gpus
            ])
            self.assertEqual(rc_c, 2)
            self.assertIn("duplicate GPU index", err_c)

        for bad_layers in ("0-3,2-4", "1,1", "0-2,0"):
            with self.assertRaisesRegex(CliUsageError, "overlapping/duplicate"):
                parse_layer_spec(bad_layers, "--layers")
            rc_l, _, err_l = _run_cli(["quantize", "./m", "-o", "./o", "-b", "3.5", "--layers", bad_layers])
            self.assertEqual(rc_l, 2)
            self.assertIn("overlapping/duplicate", err_l)

    def test_eval_and_compare_reject_same_output_json_and_md_and_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            same = str(pathlib.Path(td) / "report.out")
            rc_e, _, err_e = _run_cli(["eval", "./m", "--output-json", same, "--output-md", same])
            self.assertEqual(rc_e, 2)
            self.assertIn("must be distinct paths", err_e)

            rc_c, _, err_c = _run_cli(["compare", "./a.json", "./b.json", "--output-json", same, "--output-md", same])
            self.assertEqual(rc_c, 2)
            self.assertIn("must be distinct paths", err_c)

            rc_miss_c, _, err_miss_c = _run_cli(["compare", str(pathlib.Path(td) / "missing_a.json"), same])
            self.assertEqual(rc_miss_c, 2)
            self.assertIn("report file does not exist", err_miss_c)
            self.assertNotIn("Traceback", err_miss_c)

            rc_plan, _, err_plan = _run_cli(["plan", str(pathlib.Path(td) / "no_such_model"), "--target-gib", "16"])
            self.assertEqual(rc_plan, 2)
            self.assertIn("model directory does not exist", err_plan)
            self.assertNotIn("Traceback", err_plan)

    def test_calibrate_human_summary_exposes_encoded_resumed_pool_hit(self) -> None:
        fake_summaries = {
            "3.5": {
                "out_dir": "out_3p5",
                "total_bytes": 1024 * 1024,
                "encoded_layers": 3,
                "skipped_resumed_layers": [0, 1],
                "reused_pool_layers": [2],
            }
        }
        fake_mod = mock.MagicMock()
        fake_mod.CalibrationConfig = mock.MagicMock()
        fake_mod.run_calibration.return_value = fake_summaries
        with (
            mock.patch("importlib.util.find_spec", return_value=object()),
            mock.patch.dict(sys.modules, {"utq.calibrate": fake_mod}),
        ):
            rc, out, err = _run_cli([
                "calibrate", "./m", "--corpus", "./c.jsonl", "--target", "3.5=./out_3p5"
            ])
        self.assertEqual(rc, 0, err)
        self.assertIn("encoded=3 resumed=2 pool_hit=1", out)

    def test_quantize_requires_explicit_shard_pool_flag(self) -> None:
        captured: list[object] = []

        def _fake_q(cfg: object) -> dict[str, object]:
            captured.append(cfg)
            return {"out_dir": "out", "encoded_layers": 0, "skipped_resumed_layers": [], "reused_pool_layers": []}

        fake_pipe = mock.MagicMock()
        fake_pipe.QuantizeConfig = lambda **kw: kw
        fake_pipe.quantize_model.side_effect = _fake_q
        with (
            mock.patch.dict(os.environ, {"UTQ_SHARD_POOL": "/tmp/should_not_auto_enable"}, clear=False),
            mock.patch("importlib.util.find_spec", return_value=object()),
            mock.patch.dict(sys.modules, {"utq.pipeline": fake_pipe}),
        ):
            rc, _, err = _run_cli(["quantize", "./m", "-o", "./out", "-b", "3.5"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(captured), 1)
        self.assertIsNone(captured[0]["shard_pool_dir"])  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
