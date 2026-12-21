# SPDX-License-Identifier: Apache-2.0
"""Regression tests for UTQ Sections 12-16 hardening (card tags/digest guard, finalize mixed summary, clean __all__)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

import utq.cli as utq_cli  # noqa: E402
import utq.pack as utq_pack  # noqa: E402
from utq._core.enc_common import MetalToolchainError  # noqa: E402
from utq.card.render import render_model_card  # noqa: E402


def _minimal_card_summary(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "utq.v1",
        "min_reader_version": 1,
        "packaging_mode": "complete",
        "required_features": ["lsb_ring", "packed_1bit_u32_signs"],
        "n_shards": 1,
        "n_utq_shards": 1,
        "n_passthrough_shards": 0,
        "aligned_shards": 1,
        "n_quantized_tensors": 2,
        "n_passthrough_tensors": 0,
        "kind_counts": {"dense": 2},
        "utq_shard_bytes": 4096,
        "passthrough_shard_bytes": 0,
        "total_bytes": 4096,
        "total_gib": 0.000004,
        "weights_gib": 0.000004,
        "utq_shard_gib": 0.000004,
        "passthrough_shard_gib": 0.0,
        "aux_files_bytes": 256,
        "all_files_bytes": 4352,
        "all_files_gib": 0.000004,
        "checkpoint_gib": 0.000004,
        "estimated_resident_gib": 0.000004,
        "min_rate_x2": 6,
        "max_rate_x2": 6,
        "avg_quant_bpw": 3.0,
        "effective_weight_bpw": 3.12,
        "utq_config_sha256": "a" * 64,
        "compat_fingerprint": "f" * 64,
        "rates": [{"bpw_x2": 6, "bpw": 3.0, "n_tensors": 2}],
        "codebooks": [{"id": 0, "name": "gauss128_i8", "n_tensors": 2}],
        "base_revision": None,
        "base_manifest_sha256": None,
        "copied_notices": [],
        "license_files": ["LICENSE"],
        "primary_license_file": "LICENSE",
        "encoder_metadata": {},
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 1,
        "detected_license": "apache-2.0",
        "warnings": [],
        "shards": [],
    }
    base.update(overrides)
    return base


class TestUtqHardeningContract(unittest.TestCase):
    def test_card_tags_and_eval_report_digest_guard(self) -> None:
        summ = _minimal_card_summary()
        md = render_model_card(summ, repo_id="org/Demo-UTQ")
        for tag in ("  - utq", "  - quantization", "  - utq_source", "  - utq_bpw:3.0", f"  - utq_compat_id:{'f' * 64}"):
            self.assertIn(tag, md)

        report_ok = {
            "schema": "utq.eval_report.v1",
            "arm_name": "Demo-UTQ",
            "metadata": {"utq_config_sha256": "a" * 64},
            "summary": {"n_docs": 10, "scored_tokens": 1000, "mean_kl": 0.01},
        }
        md_ok = render_model_card(summ, repo_id="org/Demo-UTQ", eval_report=report_ok)
        self.assertIn("0.01000", md_ok)

        # Missing or mismatched metadata.utq_config_sha256 MUST fail closed!
        report_missing = {k: v for k, v in report_ok.items() if k != "metadata"}
        with self.assertRaisesRegex(ValueError, "utq_config_sha256"):
            render_model_card(summ, repo_id="org/Demo-UTQ", eval_report=report_missing)

        report_bad = {**report_ok, "metadata": {"utq_config_sha256": "0" * 64}}
        with self.assertRaisesRegex(ValueError, "utq_config_sha256"):
            render_model_card(summ, repo_id="org/Demo-UTQ", eval_report=report_bad)

    def test_public_all_exports_omit_private_helpers(self) -> None:
        import utq.hf as utq_hf

        for mod_name, mod in (("utq.pack", utq_pack), ("utq.hf", utq_hf)):
            private_exported = [s for s in getattr(mod, "__all__", ()) if s.startswith("_")]
            self.assertEqual(private_exported, [], f"{mod_name}.__all__ leaks private helpers: {private_exported}")

    def test_finalize_omits_conflicting_scalar_bpw_codebook_on_mixed_layer(self) -> None:
        import array

        from utq.pack import TensorWriteSpec, finalize_utq_dir, write_aligned_safetensors_streaming

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            odir = root / "utq_out"
            odir.mkdir()
            (odir / "LICENSE").write_text("Apache License\nVersion 2.0\n", encoding="utf-8")
            p0 = "model.layers.0.self_attn.q_proj"
            p1 = "model.layers.0.mlp.down_proj"
            tw0 = array.array("I", [0] * (1 * 16 * 4 * 5)).tobytes()
            tw1 = array.array("I", [0] * (1 * 16 * 4 * 8)).tobytes()
            sr = array.array("f", [0.125] * 32).tobytes()
            su = array.array("I", [0] * 4).tobytes()
            specs = [
                TensorWriteSpec(f"{p0}.trellis", "U32", [1, 16, 20], tw0),
                TensorWriteSpec(f"{p0}.scales", "F32", [32], sr),
                TensorWriteSpec(f"{p0}.signs", "U32", [4], su),
                TensorWriteSpec(f"{p1}.trellis", "U32", [1, 16, 32], tw1),
                TensorWriteSpec(f"{p1}.scales", "F32", [32], sr),
                TensorWriteSpec(f"{p1}.signs", "U32", [4], su),
            ]
            meta = {
                "format": "utq.v1",
                "min_reader_version": "1",
                "bit_order": "lsb_ring",
                "mul_const": "0x6B859E4D",
                "tile_shape": "32x8",
                "tail_bite": "true",
                "hadamard_block": "128",
                "rot_out": "false",
                "signs_dtype": "packed_1bit_u32",
                "scale_factor": "128.0",
                "layer_idx": "0",
                "bpw_x2_map_json": json.dumps({p0: 5, p1: 8}),
                "codebook_map_json": json.dumps({p0: 0, p1: 2}),
            }
            write_aligned_safetensors_streaming(odir / "model-utq-L000.safetensors", specs, meta)
            finalize_utq_dir(odir, require_license=True)
            ucfg = json.loads((odir / "utq_config.json").read_text(encoding="utf-8"))
            l0 = ucfg["layers"]["0"]
            self.assertTrue(l0["mixed_projection_bpw"])
            self.assertNotIn("bpw_x2", l0)
            self.assertNotIn("codebook_id", l0)
            self.assertEqual(l0["projection_bpw_x2"], {p0: 5, p1: 8})
            self.assertEqual(l0["projection_codebooks"], {p0: 0, p1: 2})

    def test_cli_catches_real_metal_toolchain_error_subclass(self) -> None:
        class _SubMetalErr(MetalToolchainError):
            pass

        with (
            mock.patch("utq.cli.parsers_quant._cmd_quantize", side_effect=_SubMetalErr("xcrun metal failed")),
            mock.patch("sys.stderr"),
        ):
            rc = utq_cli.main(["quantize", "dummy_model", "-o", "dummy_out", "-b", "3.0"])
        self.assertEqual(rc, 2)

    def test_mlx_backend_image_guard_and_vlm_server_unsupported_options(self) -> None:
        import contextlib
        import io
        from utq._cli_util import CliUsageError
        from utq.mlx.vlm import run_mlx_vlm_server

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = utq_cli.main(["mlx", "generate", "./m", "-p", "hi", "--backend", "mlx_lm", "--image", "a.png"])
        self.assertEqual(rc, 2)
        self.assertIn("mlx_vlm", err_buf.getvalue())

        import types
        with self.assertRaisesRegex(CliUsageError, "--allowed-origins"):
            run_mlx_vlm_server(types.SimpleNamespace(allowed_origins=["http://localhost:3000"]), model_ref="./m", port=8080)
        with self.assertRaisesRegex(CliUsageError, "--chat-template"):
            run_mlx_vlm_server(types.SimpleNamespace(allowed_origins=None, chat_template="tpl"), model_ref="./m", port=8080)

    def test_codebooks_json_schema_and_eval_summary_compare_guard(self) -> None:
        import contextlib
        import io
        from utq.eval.ppl import compare_reports

        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            rc = utq_cli.main(["codebooks", "--json"])
        self.assertEqual(rc, 0)
        cb_payload = json.loads(out_buf.getvalue())
        self.assertEqual(sorted(cb_payload["codebooks"].keys()), ["0", "1", "2"])
        for cid_str, info in cb_payload["codebooks"].items():
            self.assertEqual(info["codebook_id"], int(cid_str))
            self.assertIn("entries", info)
            self.assertNotIn("cb", info)
            self.assertNotIn("full", info)

        compact_summary = {
            "schema": "utq.eval_summary.v1",
            "schema_version": "utq.eval_summary.v1",
            "arm_name": "a",
            "summary": {"mean_kl": 0.01},
        }
        with self.assertRaisesRegex(ValueError, "--output-json"):
            compare_reports(compact_summary, compact_summary, n_bootstrap=10)

    def test_native_runtime_contracts_p0_p1(self) -> None:
        cuda_src = (UTQ_ROOT / "kernels/cuda/utq_cuda_runtime.cu").read_text(encoding="utf-8")
        self.assertNotIn("sf->f64", cuda_src)
        self.assertIn("sf->num", cuda_src)
        self.assertIn("valid_moe_exec_mode(execution_mode)", cuda_src)
        self.assertIn("valid_dense_exec_mode(execution_mode)", cuda_src)

        metal_hdr = (UTQ_ROOT / "kernels/metal/utq_metal_runtime.h").read_text(encoding="utf-8")
        self.assertIn("UTQ_METAL_MOE_PREFILL", metal_hdr)
        self.assertNotIn("UTQ_METAL_MOE_PREFILL_INT8", metal_hdr)

        metal_src = (UTQ_ROOT / "kernels/metal/utq_metal_runtime.mm").read_text(encoding="utf-8")
        self.assertNotIn("su_fallback", metal_src)
        self.assertIn("Conflicting direct signs and signs_alias_json", metal_src)
        self.assertIn("execution_mode != UTQ_EXEC_DECODE && execution_mode != UTQ_METAL_MOE_PREFILL", metal_src)

    def test_mlx_server_backend_propagation_lm_vlm_auto(self) -> None:
        import argparse
        import types

        from utq.mlx import server as mlx_server_mod

        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td) / "vlm_ckpt"
            mdir.mkdir()
            (mdir / "utq_config.json").write_text("{}", encoding="utf-8")
            (mdir / "config.json").write_text(
                json.dumps({"model_type": "qwen3_vl", "vision_config": {"hidden_size": 128}}),
                encoding="utf-8",
            )

            def _make_args(backend: str) -> argparse.Namespace:
                return argparse.Namespace(
                    model=str(mdir),
                    base_dir=None,
                    allow_unverified_base=False,
                    revision=None,
                    host="127.0.0.1",
                    port=8080,
                    max_tokens=16,
                    temperature=0.0,
                    top_p=1.0,
                    decode_concurrency=1,
                    prompt_concurrency=1,
                    prefill_step_size=64,
                    prompt_cache_size=0,
                    chat_template="",
                    use_default_chat_template=False,
                    chat_template_args="{}",
                    allowed_origins=None,
                    trust_remote_code=False,
                    materialize_embedding=False,
                    log_level="INFO",
                    backend=backend,
                )

            # 1. Forced mlx_vlm routes directly to run_mlx_vlm_server
            with (
                mock.patch.object(mlx_server_mod, "_pkg") as mp,
                mock.patch.object(mlx_server_mod, "run_mlx_vlm_server", return_value=77) as mvlm,
            ):
                mp.return_value._require_mlx.return_value = (mock.MagicMock(), mock.MagicMock())
                rc = mlx_server_mod._cmd_mlx_serve(_make_args("mlx_vlm"))
            self.assertEqual(rc, 77)
            mvlm.assert_called_once()

            # 2. Auto on vision-capable checkpoint routes to run_mlx_vlm_server
            with (
                mock.patch.object(mlx_server_mod, "_pkg") as mp,
                mock.patch.object(mlx_server_mod, "should_use_mlx_vlm", return_value=True),
                mock.patch.object(mlx_server_mod, "run_mlx_vlm_server", return_value=88) as mvlm,
            ):
                mp.return_value._require_mlx.return_value = (mock.MagicMock(), mock.MagicMock())
                rc = mlx_server_mod._cmd_mlx_serve(_make_args("auto"))
            self.assertEqual(rc, 88)
            mvlm.assert_called_once()

            # 3. Forced mlx_lm on a vision-capable checkpoint MUST pass backend="mlx_lm" into pkg.load
            load_calls: list[dict[str, Any]] = []

            class _FakeModelProvider:
                def __init__(self, cli_args: Any) -> None:
                    self.cli_args = cli_args
                    self.pipeline_group = None
                    self.tensor_group = None
                    self.is_distributed = False
                    self._tokenizer_config: dict[str, Any] = {}

                def reset(self) -> None:
                    pass

            def _fake_run(host: str, port: int, provider: Any, **kwargs: Any) -> None:
                provider._load(str(mdir))

            fake_mlx_lm_server = types.SimpleNamespace(
                ModelProvider=_FakeModelProvider,
                APIHandler=object,
                run=_fake_run,
            )
            fake_mlx_lm_cache = types.SimpleNamespace(make_prompt_cache=lambda _m: [])
            fake_mlx_lm_proc = types.SimpleNamespace(load_processor=lambda _m, _c: None)
            fake_mlx_lm_utils = types.SimpleNamespace(maybe_set_recommended_wired_limit=lambda: None)
            fake_pkg = types.SimpleNamespace(
                _require_mlx=lambda: (mock.MagicMock(), mock.MagicMock()),
                load=lambda path, **kw: (load_calls.append(kw) or (object(), types.SimpleNamespace(chat_template="t"), {})),
            )
            fake_modules = {
                "mlx_lm": types.SimpleNamespace(server=fake_mlx_lm_server),
                "mlx_lm.server": fake_mlx_lm_server,
                "mlx_lm.models": types.SimpleNamespace(cache=fake_mlx_lm_cache),
                "mlx_lm.models.cache": fake_mlx_lm_cache,
                "mlx_lm.processors": fake_mlx_lm_proc,
                "mlx_lm.utils": fake_mlx_lm_utils,
            }
            with (
                mock.patch.dict(sys.modules, fake_modules),
                mock.patch.object(mlx_server_mod, "_pkg", return_value=fake_pkg),
            ):
                rc = mlx_server_mod._cmd_mlx_serve(_make_args("mlx_lm"))
            self.assertEqual(rc, 0)
            self.assertEqual(len(load_calls), 1)
            self.assertEqual(load_calls[0].get("backend"), "mlx_lm")

            # 4. Auto on text-only checkpoint also passes backend="mlx_lm" explicitly into pkg.load
            (mdir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
            load_calls.clear()
            with (
                mock.patch.dict(sys.modules, fake_modules),
                mock.patch.object(mlx_server_mod, "should_use_mlx_vlm", return_value=False),
                mock.patch.object(mlx_server_mod, "_pkg", return_value=fake_pkg),
            ):
                rc = mlx_server_mod._cmd_mlx_serve(_make_args("auto"))
            self.assertEqual(rc, 0)
            self.assertEqual(len(load_calls), 1)
            self.assertEqual(load_calls[0].get("backend"), "mlx_lm")

    def test_hf_moe_prefill_env_resolution_and_overrides(self) -> None:
        import os

        try:
            import torch
        except Exception:
            self.skipTest("torch unavailable")

        from utq.hf.moe import UTQMoE

        fake_rt = mock.MagicMock()
        fake_rt.device_id = 0
        fake_rt.load_moe_shard.return_value = (4, 128, 128)
        real_empty = torch.empty

        def _cpu_empty(*shape: Any, **kw: Any) -> Any:
            kw["device"] = "cpu"
            return real_empty(*shape, **kw)

        with (
            mock.patch.object(torch, "empty", side_effect=_cpu_empty),
            mock.patch.dict(
                os.environ,
                {"UTQ_MOE_PREFILL_THRESHOLD": "24", "UTQ_MOE_PREFILL_MODE": "int8"},
                clear=False,
            ),
        ):
            m_env = UTQMoE.from_cuda_shard(fake_rt, 0, "dummy.safetensors")
            self.assertEqual(m_env.prefill_threshold, 24)
            self.assertEqual(m_env.prefill_mode, 1)

            m_override = UTQMoE.from_cuda_shard(
                fake_rt, 0, "dummy.safetensors", prefill_threshold=32, prefill_mode=2
            )
            self.assertEqual(m_override.prefill_threshold, 32)
            self.assertEqual(m_override.prefill_mode, 2)

    def test_finalize_and_card_canonical_compat_fingerprint_and_planner_footprints(self) -> None:
        import array

        from utq._core.compat import compute_model_compat_fingerprint
        from utq.allocate.planner import plan_allocation_from_headers
        from utq.card import render_model_card, summarize_utq_dir
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            base_manifest_sha256,
            finalize_utq_dir,
            write_aligned_safetensors_streaming,
        )

        # 1. Canonical compat_fingerprint persisted by finalize and verified by card
        with tempfile.TemporaryDirectory() as td:
            bdir = pathlib.Path(td) / "base_bf16"
            bdir.mkdir()
            (bdir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (bdir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}), encoding="utf-8")
            (bdir / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer"}), encoding="utf-8")
            write_aligned_safetensors_streaming(
                bdir / "model.safetensors",
                [TensorWriteSpec("model.norm.weight", "F32", [16], array.array("f", [1.0] * 16).tobytes())],
                {},
            )
            model_fp = base_manifest_sha256(bdir)[:16]

            odir = pathlib.Path(td) / "moe_utq"
            odir.mkdir()
            tw = array.array("I", [0] * (2 * 4 * 16 * 24)).tobytes()
            sr = array.array("f", [0.125] * (2 * 128)).tobytes()
            su = array.array("I", [0] * 4).tobytes()
            hdrs_for_check: list[tuple[str, dict[str, Any]]] = []
            for lid in (0, 1):
                base = f"model.layers.{lid}.mlp.experts."
                specs = [
                    TensorWriteSpec(f"{base}gate_proj.trellis", "U32", [2, 4, 16, 24], tw),
                    TensorWriteSpec(f"{base}gate_proj.scales", "F32", [2, 128], sr),
                    TensorWriteSpec(f"{base}gate_proj.signs", "U32", [4], su),
                    TensorWriteSpec(f"{base}up_proj.trellis", "U32", [2, 4, 16, 24], tw),
                    TensorWriteSpec(f"{base}up_proj.scales", "F32", [2, 128], sr),
                    TensorWriteSpec(f"{base}down_proj.trellis", "U32", [2, 4, 16, 24], tw),
                    TensorWriteSpec(f"{base}down_proj.scales", "F32", [2, 128], sr),
                    TensorWriteSpec(f"{base}down_proj.signs", "U32", [4], su),
                ]
                sp = odir / f"model-utq-L{lid:03d}.safetensors"
                meta = {
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "bit_order": UTQ_BIT_ORDER,
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "tile_shape": "32x8",
                    "tail_bite": "true",
                    "hadamard_block": "128",
                    "rot_out": "false",
                    "signs_dtype": "packed_1bit_u32",
                    "scale_factor": "128.0",
                    "layer_idx": str(lid),
                    "bpw_x2": "6",
                    "codebook_id": "0",
                    "model_fingerprint": model_fp,
                    "seed": "0x55545131",
                    "signs_alias_json": json.dumps({f"{base}up_proj": f"{base}gate_proj.signs"}),
                }
                write_aligned_safetensors_streaming(sp, specs, meta)
                hdr, _, _ = utq_pack.read_safetensors_header(sp)
                hdrs_for_check.append((sp.name, hdr))

            finalize_utq_dir(odir, complete_from=bdir, require_license=True)
            expected_fp = compute_model_compat_fingerprint(hdrs_for_check)
            self.assertIsNotNone(expected_fp)
            assert expected_fp is not None
            ucfg = json.loads((odir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(ucfg.get("compat_fingerprint"), expected_fp)

            summ = summarize_utq_dir(odir)
            self.assertEqual(summ["compat_fingerprint"], expected_fp)
            md = render_model_card(summ, repo_id="org/MoE-UTQ")
            self.assertIn(f"  - utq_compat_id:{expected_fp}", md)

            # finalize_utq_dir MUST refuse extra_config attempting to overwrite canonical compat_fingerprint
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                finalize_utq_dir(
                    odir,
                    complete_from=bdir,
                    require_license=True,
                    extra_config={"compat_fingerprint": "f" * 64},
                )

            # Matching extra_config compat_fingerprint succeeds and preserves canonical digest
            finalize_utq_dir(
                odir,
                complete_from=bdir,
                require_license=True,
                extra_config={"compat_fingerprint": expected_fp},
            )
            self.assertTrue(utq_pack.verify_utq_dir(odir, verify_hashes=True)["ok"])

            # Tampered utq_config.json compat_fingerprint (valid 64-hex substitute) MUST fail closed
            # in BOTH summarize_utq_dir and verify_utq_dir(..., verify_hashes=True)
            ucfg["compat_fingerprint"] = "0" * 64
            (odir / "utq_config.json").write_text(json.dumps(ucfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                summarize_utq_dir(odir)
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                utq_pack.verify_utq_dir(odir, verify_hashes=True)

            # Non-hex64 compat_fingerprint MUST also fail closed in verify_utq_dir
            ucfg["compat_fingerprint"] = "not-valid-hex"
            (odir / "utq_config.json").write_text(json.dumps(ucfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                utq_pack.verify_utq_dir(odir, verify_hashes=False)

        # 2. Normalized planner footprint fields
        headers = {
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [256, 256]),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [256, 512]),
            "model.embed_tokens.weight": ("BF16", [1024, 256]),
        }
        plan = plan_allocation_from_headers(headers, "demo_model", scope="all", target_bpw=3.0)
        for field in ("weights_gib", "checkpoint_gib", "estimated_resident_gib"):
            self.assertIn(field, plan)
            self.assertGreater(plan[field], 0.0)


if __name__ == "__main__":
    unittest.main()
