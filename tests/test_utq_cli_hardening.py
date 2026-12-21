# SPDX-License-Identifier: Apache-2.0
"""CLI correctness, backend resolution, and public API export hardening tests."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import cli  # noqa: E402
from utq._cli_util import CliUsageError  # noqa: E402
from utq.eval.ppl import compare_reports  # noqa: E402
from utq.mlx.vlm import run_mlx_vlm_server  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_FEATURE_PER_EXPERT,
    TensorWriteSpec,
    finalize_utq_dir,
    write_aligned_safetensors_streaming,
)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out_buf.getvalue(), err_buf.getvalue()


class TestCliHardeningAndPublicApi(unittest.TestCase):
    def test_public_all_cleanliness_and_codebooks_json_schema(self) -> None:
        import utq.hf as utq_hf
        import utq.mlx as utq_mlx
        import utq.pack as utq_pack

        self.assertEqual([n for n in utq_pack.__all__ if n.startswith("_")], [])
        self.assertEqual([n for n in utq_hf.__all__ if n.startswith("_")], [])
        self.assertIn("load", utq_hf.__all__)
        self.assertNotIn("load_utq_model", utq_hf.__all__)
        self.assertIn("load", utq_mlx.__all__)
        self.assertIn("transcode_to_lane_major", utq_mlx.__all__)
        self.assertNotIn("load_mlx_model", utq_mlx.__all__)
        self.assertNotIn("load_mlx_vlm_model", utq_mlx.__all__)

        rc, out, err = _run_cli(["codebooks", "--json"])
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertTrue(doc["ok"])
        for cid_s in ("0", "1", "2"):
            entry = doc["codebooks"][cid_s]
            self.assertEqual(entry["codebook_id"], int(cid_s))
            self.assertIn("entries", entry)
            self.assertNotIn("full", entry)

    def test_plan_and_mix_validation_mutex_and_kv_guards(self) -> None:
        bad_cmds = [
            (["plan", "./m", "--index", "idx.json", "--target-gib", "16", "--json"], "cannot combine"),
            (["plan", "--index", "idx.json", "--source", "./s1", "--target-gib", "16", "--json"], "cannot combine"),
            (["plan", "--index", "idx.json", "--target-gib", "16", "--kv-gib", "-1", "--json"], "--kv-gib"),
            (["plan", "--index", "idx.json", "--target-gib", "16", "--fixed-overhead-gib", "-0.5", "--json"], "--fixed-overhead-gib"),
            (["mix", "--index", "idx.json", "--source", "./s1", "--target-gib", "16", "-o", "./out", "--json"], "cannot combine"),
            (["mix", "--recipe", "r.json", "--target-gib", "16", "-o", "./out", "--json"], "cannot be combined with --recipe"),
            (["mix", "--recipe", "r.json", "--granularity", "expert", "-o", "./out", "--json"], "cannot be combined with --recipe"),
            (["mix", "--recipe", "r.json", "--budget-component", "dense=bf16", "-o", "./out", "--json"], "cannot be combined with --recipe"),
            (["mix", "--recipe", "r.json", "-o", "./out", "--to-hf", "org/repo", "--json"], "cannot combine -o/--output and --to-hf"),
            (["mix", "--recipe", "r.json", "-o", "./out", "--public", "--json"], "--public requires --to-hf"),
            (["mix", "--recipe", "r.json", "--to-hf", "org/repo", "--no-finalize", "--json"], "not --to-hf"),
            (["mix", "--recipe", "r.json", "--to-hf", "org/repo", "--no-resume", "--json"], "not --to-hf"),
            (["mix", "--index", "idx.json", "--target-gib", "16", "--kv-gib", "-2", "-o", "./out", "--json"], "--kv-gib"),
        ]
        for argv, expected in bad_cmds:
            rc, out, _ = _run_cli(argv)
            self.assertEqual(rc, 2, f"{argv} -> rc={rc} out={out!r}")
            payload = json.loads(out)
            self.assertFalse(payload["ok"])
            self.assertIn(expected, payload["error"])

    def test_inspect_recognizes_all_flat_per_expert_shard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shard = pathlib.Path(td) / "model-utq-L000.safetensors"
            e_dim, n_dim, k_dim = 3, 32, 128
            rates, cbs = [4, 6, 8], [0, 0, 1]
            total_words = sum((n_dim // 32) * (k_dim // 8) * 4 * r for r in rates)
            pfx = "model.layers.0.mlp.experts.gate_proj"
            specs = [
                TensorWriteSpec(f"{pfx}.trellis_flat", "U32", [total_words], b"\x00" * (total_words * 4)),
                TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, n_dim], struct.pack(f"<{e_dim * n_dim}f", *([1.0] * (e_dim * n_dim)))),
                TensorWriteSpec(f"{pfx}.signs", "U32", [k_dim // 32], b"\x00" * ((k_dim // 32) * 4)),
                TensorWriteSpec(f"{pfx}.expert_bpw_x2", "U8", [e_dim], bytes(rates)),
                TensorWriteSpec(f"{pfx}.expert_codebook_id", "U8", [e_dim], bytes(cbs)),
            ]
            meta = {
                "schema_version": "utq.v1",
                "format": "utq.v1",
                "min_reader_version": "1",
                "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs", UTQ_FEATURE_PER_EXPERT]),
                "mul_const": "0x6B859E4D",
                "bit_order": "lsb_ring",
            }
            write_aligned_safetensors_streaming(shard, specs, metadata=meta)
            rc, out, err = _run_cli(["inspect", str(shard)])
            self.assertEqual(rc, 0, err)
            self.assertNotIn("unquantized", out.lower())
            self.assertIn("per-expert (2.0-4.0 bpw)", out)
            self.assertIn("gauss128_i8", out)
            self.assertIn("gauss512_i8", out)

    def test_finalize_rejects_overlay_mode_on_existing_complete_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base"
            out_dir = root / "out"
            base_dir.mkdir()
            out_dir.mkdir()
            (base_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            write_aligned_safetensors_streaming(
                base_dir / "model.safetensors",
                [
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
                    TensorWriteSpec("model.norm.weight", "F32", [32], b"\x00" * (32 * 4)),
                ],
                metadata={"format": "pt"},
            )
            write_aligned_safetensors_streaming(
                out_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.trellis", "U32", [1, 16, 20], b"\x00" * (16 * 20 * 4)),
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.scales", "F32", [32], b"\x00" * (32 * 4)),
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.signs", "U32", [4], b"\x00" * 16),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": "0x6B859E4D",
                    "bit_order": "lsb_ring",
                    "bpw_x2": "5",
                    "codebook_id": "0",
                },
            )
            finalize_utq_dir(out_dir, complete_from=base_dir, base_revision="r1")
            rc, out, _ = _run_cli(["finalize", str(out_dir), "--mode", "overlay", "--json"])
            self.assertEqual(rc, 2)
            self.assertIn("--mode overlay", json.loads(out)["error"])

    def test_mlx_backend_image_guard_and_vlm_server_option_guard(self) -> None:
        rc, out, _ = _run_cli([
            "mlx", "generate", "./m", "-p", "describe", "--image", "a.png", "--backend", "mlx_lm", "--json"
        ])
        self.assertEqual(rc, 2)
        self.assertIn("mlx_vlm", json.loads(out)["error"])

        fake_args = SimpleNamespace(
            allowed_origins=["http://localhost:3000"],
            chat_template="",
            use_default_chat_template=False,
        )
        with self.assertRaisesRegex(CliUsageError, "--allowed-origins"):
            run_mlx_vlm_server(fake_args, model_ref="./m", port=8080)

    def test_compare_rejects_eval_summary_schema_with_actionable_error(self) -> None:
        summary_doc = {"schema_version": "utq.eval_summary.v1", "doc_stats_omitted": True, "summary": {"mean_kl": 0.01}}
        with self.assertRaisesRegex(ValueError, "--output-json"):
            compare_reports(summary_doc, summary_doc)

    def test_metal_toolchain_error_matched_by_isinstance(self) -> None:
        from utq._core.enc_common import MetalToolchainError

        class CustomSubToolchainError(MetalToolchainError):
            pass

        with (
            mock.patch.object(cli.importlib.util, "find_spec", return_value=object()),
            mock.patch("utq.pipeline.quantize_model", side_effect=CustomSubToolchainError("no metal compiler")),
        ):
            rc, out, _ = _run_cli(["quantize", "./m", "-o", "./out", "-b", "2.5", "--allow-rtn-fallback", "--json"])
        self.assertEqual(rc, 2)
        self.assertIn("xcode-select", json.loads(out)["error"])


if __name__ == "__main__":
    unittest.main()
