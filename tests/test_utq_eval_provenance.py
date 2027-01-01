# SPDX-License-Identifier: Apache-2.0
"""CPU-only provenance tests for `utq.eval` (`active_ple_dtype` and `evaluation_identity`)."""
from __future__ import annotations

import pathlib
import sys
import unittest
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(UTQ_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(UTQ_ROOT / "python"))

from utq.eval.ppl import compare_reports  # noqa: E402
from utq.eval.scoring import (  # noqa: E402
    build_evaluation_identity,
    detect_active_ple_dtype,
    detect_ple_precision,
)

EVAL_REPORT_SCHEMA_VERSION = "utq.eval_report.v1"


def _make_report(name: str, active_ple_dtype: str, identity: dict[str, Any]) -> dict[str, Any]:
    doc_stats = [
        {
            "doc_id": f"d{i}",
            "domain": "code",
            "tokens": 100,
            "sum_kl": 2.0,
            "sum_rev_kl": 2.0,
            "sum_student_nll": 100.0,
            "sum_teacher_nll": 98.0,
            "top1_matches": 95,
            "top5_matches": 99,
            "confident_tokens": 50,
            "confident_flips": 1,
        }
        for i in range(12)
    ]
    return {
        "schema_version": EVAL_REPORT_SCHEMA_VERSION,
        "arm_name": name,
        "kl_precision": "fp64_unclamped",
        "clamped": False,
        "active_ple_dtype": active_ple_dtype,
        "evaluation_identity": identity,
        "metadata": {
            "teacher": "Qwen/Qwen4-35B-A3B",
            "teacher_revision": "849378c8db0d4537b7c6731738147378729d8920",
            "active_ple_dtype": active_ple_dtype,
        },
        "tracks": {
            "panel": {
                "track": "panel",
                "panel_sha256": "a" * 64,
                "doc_stats": doc_stats,
                "summary": {"n_docs": 12, "scored_tokens": 1200, "mean_kl": 0.02},
            }
        },
    }


class TestUtqEvalProvenance(unittest.TestCase):
    def test_active_ple_dtype_and_evaluation_identity_guard(self) -> None:
        """Emit active_ple_dtype + evaluation_identity and reject silent BF16/FP8 PLE mixing."""

        class _FakeTensor:
            def __init__(self, dtype: str) -> None:
                self.dtype = dtype

        class _FakeModel:
            def __init__(self, dtype: str | None) -> None:
                self._dt = dtype

            def named_parameters(self) -> list[tuple[str, Any]]:
                if self._dt is None:
                    return [("model.embed_tokens.weight", _FakeTensor("torch.bfloat16"))]
                return [
                    ("model.layers.0.ple.ple_embedding.ngram_embedding.weight", _FakeTensor(self._dt)),
                    ("model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale", _FakeTensor("torch.float32")),
                ]

            def named_buffers(self) -> list[tuple[str, Any]]:
                return []

            def named_modules(self) -> list[tuple[str, Any]]:
                return []

        self.assertEqual(detect_active_ple_dtype(_FakeModel("torch.bfloat16")), "bfloat16")
        self.assertEqual(detect_active_ple_dtype(_FakeModel("torch.float8_e4m3fn")), "float8_e4m3fn")
        self.assertEqual(detect_active_ple_dtype(_FakeModel(None)), "none")

        common = dict(
            teacher="Qwen/Qwen4-35B-A3B",
            teacher_revision="849378c8db0d4537b7c6731738147378729d8920",
            cached_manifests={"panel": {"lm_head": {"weight_fp32_sha256": "1" * 64}}},
            track_reports={"panel": {"panel_sha256": "a" * 64}},
            utq_config_sha256="2" * 64,
            cuda_runtime_sha256="3" * 64,
            engine_kind="utq_hf_native",
            fp32_lm_head=True,
            enable_thinking=False,
            add_bos=None,
        )
        id_bf16 = build_evaluation_identity(active_ple_dtype="bfloat16", **common)
        id_fp8 = build_evaluation_identity(active_ple_dtype="float8_e4m3fn", **common)
        self.assertEqual(id_bf16["active_ple_dtype"], "bfloat16")
        self.assertEqual(id_fp8["active_ple_dtype"], "float8_e4m3fn")
        self.assertNotEqual(id_bf16["identity_sha256"], id_fp8["identity_sha256"])

        rep_bf16 = _make_report("arm_bf16", "bfloat16", id_bf16)
        rep_fp8 = _make_report("arm_fp8", "float8_e4m3fn", id_fp8)

        with self.assertRaisesRegex(ValueError, "mismatched active_ple_dtype"):
            compare_reports(rep_bf16, rep_fp8, n_bootstrap=50, seed=1)

        cmp_ok = compare_reports(rep_bf16, rep_fp8, n_bootstrap=50, seed=1, allow_teacher_mismatch=True)
        self.assertEqual(cmp_ok["track"], "panel")

    def test_nf4_ple_materialized_distinguished_and_int64_index_ignored(self) -> None:
        """Exclude int64 index buffers and distinguish materialized NF4 PLE from BF16 PLE."""

        class _FakeTensor:
            def __init__(self, dtype: str) -> None:
                self.dtype = dtype

        class _FakeQwen4Model:
            def named_parameters(self) -> list[tuple[str, Any]]:
                return [
                    ("model.layers.0.ple.ple_embedding.ngram_embedding.weight", _FakeTensor("torch.bfloat16")),
                ]

            def named_buffers(self) -> list[tuple[str, Any]]:
                return [
                    ("model.layers.0.ple.ple_embedding.ngram_embedding.hash_primes", _FakeTensor("torch.int64")),
                    ("model.layers.0.ple.ple_embedding.lookup", _FakeTensor("torch.uint8")),
                ]

            def named_modules(self) -> list[tuple[str, Any]]:
                return []

        m = _FakeQwen4Model()
        self.assertEqual(detect_ple_precision(m), ("bfloat16", "bfloat16"))
        self.assertEqual(detect_active_ple_dtype(m), "bfloat16")

        class _FakePackedNf4Model:
            def named_parameters(self) -> list[tuple[str, Any]]:
                return []

            def named_buffers(self) -> list[tuple[str, Any]]:
                return [
                    ("model.layers.0.ple.ple_embedding.ngram_embedding.weight", _FakeTensor("torch.uint8")),
                    ("model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale", _FakeTensor("torch.float16")),
                ]

            def named_modules(self) -> list[tuple[str, Any]]:
                return []

        self.assertEqual(detect_ple_precision(_FakePackedNf4Model()), ("uint8", "uint8"))

        from utq.eval.scoring import detect_source_ple_encoding

        i8_cfg = {"required_features": ["int8_ple_gs64"]}
        self.assertEqual(detect_source_ple_encoding(i8_cfg), "int8_gs64")
        self.assertIsNone(detect_source_ple_encoding({"required_features": ["int8_gs64"]}))
        self.assertEqual(detect_source_ple_encoding({"ple_embedding_dtype": "int8_ple_gs64"}), "int8_gs64")
        self.assertEqual(detect_ple_precision(m, utq_cfg=i8_cfg), ("int8_gs64", "bfloat16"))

        nf4_cfg = {"required_features": ["nf4_ple_gs64"], "ple_embedding_dtype": "nf4_gs64"}
        self.assertEqual(detect_ple_precision(m, utq_cfg=nf4_cfg), ("nf4_gs64", "bfloat16"))
        self.assertEqual(detect_active_ple_dtype(m, utq_cfg=nf4_cfg), "nf4_gs64->materialized:bfloat16")

        common = dict(
            teacher="Qwen/Qwen4-35B-A3B",
            teacher_revision="849378c8db0d4537b7c6731738147378729d8920",
            cached_manifests={"panel": {"lm_head": {"weight_fp32_sha256": "1" * 64}}},
            track_reports={"panel": {"panel_sha256": "a" * 64}},
            utq_config_sha256="2" * 64,
            cuda_runtime_sha256="3" * 64,
            engine_kind="utq_hf_native",
            fp32_lm_head=True,
            enable_thinking=False,
            add_bos=None,
        )
        id_bf16 = build_evaluation_identity(
            active_ple_dtype="bfloat16", source_ple_encoding="bfloat16", runtime_ple_dtype="bfloat16", **common
        )
        id_nf4 = build_evaluation_identity(
            active_ple_dtype="nf4_gs64->materialized:bfloat16",
            source_ple_encoding="nf4_gs64",
            runtime_ple_dtype="bfloat16",
            **common,
        )
        self.assertNotEqual(id_bf16["identity_sha256"], id_nf4["identity_sha256"])

        rep_bf16 = _make_report("arm_bf16", "bfloat16", id_bf16)
        rep_nf4 = _make_report("arm_nf4", "nf4_gs64->materialized:bfloat16", id_nf4)
        with self.assertRaisesRegex(ValueError, "mismatched active_ple_dtype"):
            compare_reports(rep_bf16, rep_nf4, n_bootstrap=50, seed=1)

        # Legacy BF16-control report omitting active_ple_dtype / evaluation_identity MUST NOT pair silently!
        rep_legacy_bf16 = {
            "model": "arm_bf16_control",
            "ple_control": "bf16",
            "tracks": rep_bf16["tracks"],
        }
        with self.assertRaisesRegex(ValueError, "incomplete active_ple_dtype"):
            compare_reports(rep_legacy_bf16, rep_nf4, n_bootstrap=50, seed=1)
        ok_override = compare_reports(
            rep_legacy_bf16, rep_nf4, n_bootstrap=50, seed=1, allow_teacher_mismatch=True
        )
        self.assertEqual(ok_override["track"], "panel")

    def test_compare_reports_identity_hardening_edge_cases(self) -> None:
        """Reject partial, contradictory, malformed, or tampered evaluation identities while allowing valid pairs."""
        import copy

        common_a = dict(
            teacher="Qwen/Qwen4-35B-A3B",
            teacher_revision="849378c8db0d4537b7c6731738147378729d8920",
            cached_manifests={"panel": {"lm_head": {"weight_fp32_sha256": "1" * 64}}},
            track_reports={"panel": {"panel_sha256": "a" * 64}},
            utq_config_sha256="2" * 64,
            cuda_runtime_sha256="3" * 64,
            engine_kind="utq_hf_native",
            fp32_lm_head=True,
            enable_thinking=False,
            add_bos=None,
        )
        common_b = dict(common_a, utq_config_sha256="9" * 64, cuda_runtime_sha256="8" * 64)
        id_a = build_evaluation_identity(
            active_ple_dtype="bfloat16", source_ple_encoding="bfloat16", runtime_ple_dtype="bfloat16", **common_a
        )
        id_b = build_evaluation_identity(
            active_ple_dtype="bfloat16", source_ple_encoding="bfloat16", runtime_ple_dtype="bfloat16", **common_b
        )
        rep_a = _make_report("arm_a", "bfloat16", id_a)
        rep_b = _make_report("arm_b", "bfloat16", id_b)
        # Valid pair across distinct student checkpoints (different utq_config_sha256 & identity_sha256) passes.
        ok = compare_reports(rep_a, rep_b, n_bootstrap=50, seed=1)
        self.assertEqual(ok["track"], "panel")

        # 1) Runtime-only bfloat16 vs float16
        rt_a = {"arm_name": "a", "runtime_ple_dtype": "bfloat16", "tracks": rep_a["tracks"]}
        rt_b = {"arm_name": "b", "runtime_ple_dtype": "float16", "tracks": rep_b["tracks"]}
        with self.assertRaisesRegex(ValueError, "mismatched runtime_ple_dtype"):
            compare_reports(rt_a, rt_b, n_bootstrap=50, seed=1)

        # 2) One-sided metadata-only source_ple_encoding
        ms_a = {"arm_name": "a", "metadata": {"source_ple_encoding": "nf4_gs64"}, "tracks": rep_a["tracks"]}
        ms_b = {"arm_name": "b", "metadata": {}, "tracks": rep_b["tracks"]}
        with self.assertRaisesRegex(ValueError, "incomplete source_ple_encoding"):
            compare_reports(ms_a, ms_b, n_bootstrap=50, seed=1)

        # 3) Empty or malformed evaluation_identity vs absent identity
        for bad_eid in ({}, "bad", [], None):
            bad_a = {"arm_name": "a", "evaluation_identity": bad_eid, "tracks": rep_a["tracks"]}
            min_b = {"arm_name": "b", "tracks": rep_b["tracks"]}
            with self.assertRaisesRegex(ValueError, "evaluation_identity"):
                compare_reports(bad_a, min_b, n_bootstrap=50, seed=1)

        # 4) Contradictory identity and metadata teacher_revision
        contra = copy.deepcopy(rep_a)
        contra["metadata"]["teacher_revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "contradictory teacher_revision"):
            compare_reports(contra, rep_b, n_bootstrap=50, seed=1)

        # 5) Missing teacher_lm_head_sha256 on one side
        id_no_lm = build_evaluation_identity(
            active_ple_dtype="bfloat16",
            source_ple_encoding="bfloat16",
            runtime_ple_dtype="bfloat16",
            **dict(common_b, cached_manifests={"panel": {}}),
        )
        rep_no_lm = _make_report("arm_no_lm", "bfloat16", id_no_lm)
        with self.assertRaisesRegex(ValueError, "missing teacher_lm_head_sha256"):
            compare_reports(rep_a, rep_no_lm, n_bootstrap=50, seed=1)

        # 6) Contradictory evaluation_identity.panel_sha256_by_track
        id_bad_panel = build_evaluation_identity(
            active_ple_dtype="bfloat16",
            source_ple_encoding="bfloat16",
            runtime_ple_dtype="bfloat16",
            **dict(common_b, track_reports={"panel": {"panel_sha256": "f" * 64}}),
        )
        rep_bad_panel = _make_report("arm_bad_panel", "bfloat16", id_bad_panel)
        with self.assertRaisesRegex(ValueError, "contradictory evaluation_identity.panel_sha256_by_track"):
            compare_reports(rep_a, rep_bad_panel, n_bootstrap=50, seed=1)

        # 7) Changed identity_sha256 digest
        tampered = copy.deepcopy(rep_b)
        tampered["evaluation_identity"]["identity_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "tampered evaluation_identity.identity_sha256"):
            compare_reports(rep_a, tampered, n_bootstrap=50, seed=1)

        # 8) Explicit null in evaluation_identity contradicted by non-null in metadata
        for null_key, non_null_val in (
            ("teacher_revision", "849378c8db0d4537b7c6731738147378729d8920"),
            ("enable_thinking", False),
            ("add_bos", False),
        ):
            id_null = build_evaluation_identity(
                active_ple_dtype="bfloat16",
                source_ple_encoding="bfloat16",
                runtime_ple_dtype="bfloat16",
                **dict(common_b, **{null_key: None}),
            )
            rep_null = _make_report("arm_null", "bfloat16", id_null)
            rep_null["metadata"][null_key] = non_null_val
            with self.assertRaisesRegex(ValueError, f"contradictory {null_key}"):
                compare_reports(rep_a, rep_null, n_bootstrap=50, seed=1)


if __name__ == "__main__":
    unittest.main()
