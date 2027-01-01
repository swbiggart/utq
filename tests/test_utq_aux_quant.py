# SPDX-License-Identifier: Apache-2.0
"""Unit tests for additive `utq.v1` auxiliary quantization (`int8_gs64`, `nf4_ple_gs64`, `nf4_mtp_gs64`)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq.index.aux_repack import (  # noqa: E402
    build_aux_passthrough_transformer,
    dequantize_int8_gs64_np,
    dequantize_nf4_gs64_np,
    quantize_int8_gs64_np,
    quantize_nf4_gs64_np,
    stage_nf4_ple_shards,
)
from utq.pack import (  # noqa: E402
    NF4_LUT_F32,
    UTQ_FEATURE_INT8_GS64,
    UTQ_FEATURE_NF4_MTP_GS64,
    UTQ_FEATURE_NF4_PLE_GS64,
    TensorWriteSpec,
    aux_scale_key_for_weight,
    checkpoint_fingerprint,
    finalize_utq_dir,
    is_int8_gs64_candidate,
    is_nf4_mtp_candidate,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)


def _bytes_src(data: bytes):
    def _w(fh) -> int:
        fh.write(data)
        return len(data)

    return _w


@unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "requires numpy")
class TestAuxQuantCore(unittest.TestCase):
    def test_int8_and_nf4_roundtrip_and_zero_rows(self) -> None:
        import numpy as np

        rng = np.random.default_rng(42)
        w = rng.normal(0.0, 0.25, size=(16, 128)).astype(np.float32)
        w[3, :] = 0.0
        w[7, :64] = 0.0

        qb, sb, qsh, ssh = quantize_int8_gs64_np(w)
        self.assertEqual(qsh, [16, 128])
        self.assertEqual(ssh, [16, 2])
        q = np.frombuffer(qb, dtype=np.int8).reshape(qsh)
        s = np.frombuffer(sb, dtype="<f2").reshape(ssh)
        w_hat = dequantize_int8_gs64_np(q, s)
        self.assertTrue(np.allclose(w[3], 0.0))
        self.assertLess(float(np.sqrt(np.mean((w - w_hat) ** 2))), 0.004)

        pb, nsb, psh, nssh = quantize_nf4_gs64_np(w)
        self.assertEqual(psh, [16, 64])
        self.assertEqual(nssh, [16, 2])
        p = np.frombuffer(pb, dtype=np.uint8).reshape(psh)
        ns = np.frombuffer(nsb, dtype="<f2").reshape(nssh)
        self.assertEqual(len(NF4_LUT_F32), 16)
        self.assertEqual(NF4_LUT_F32[7], 0.0)
        # Zero group encodes to index 7 in both nibbles (0x77)
        self.assertTrue(np.all(p[3] == 0x77))
        w_nf4 = dequantize_nf4_gs64_np(p, ns)
        self.assertTrue(np.allclose(w_nf4[3], 0.0))
        self.assertLess(float(np.sqrt(np.mean((w - w_nf4) ** 2))), 0.03)

        # Signed halfway tie-to-even check: amax=889 -> F16 scale=7.0; ±45.5 / 7.0 = ±6.5 -> ±6 (even)
        tie_row = np.zeros((1, 64), dtype=np.float32)
        tie_row[0, 0] = 889.0
        tie_row[0, 1] = 45.5
        tie_row[0, 2] = -45.5
        tie_row[0, 3] = 52.5  # 7.5 -> 8 (even)
        tie_row[0, 4] = -52.5
        t_qb, t_sb, _, _ = quantize_int8_gs64_np(tie_row)
        t_q = np.frombuffer(t_qb, dtype=np.int8)
        t_s = np.frombuffer(t_sb, dtype="<f2")
        self.assertEqual(float(t_s[0]), 7.0)
        self.assertEqual(t_q[:5].tolist(), [127, 6, -6, 8, -8])

    def test_int8_ple_feature_and_scale_ownership(self) -> None:
        from utq.pack.aux_quant import validate_aux_quant_invariants
        from utq.pack.ple_fp8 import _validate_ple_group_headers

        for suffix in ("", ".shard_0"):
            prefix = "model.layers.0.ple.ple_embedding.ngram_embedding" + suffix
            weight = prefix + ".weight"
            scale = weight + "_scale"
            valid = {weight: {"dtype": "I8", "shape": [3, 128]}, scale: {"dtype": "F16", "shape": [3, 2]}}
            features = ["int8_ple_gs64"]

            def check(header, feats, cfg):
                errors = []
                result = validate_aux_quant_invariants(
                    cfg=cfg, cfg_req_features=feats, qcfg_req_features=feats, passthrough_set={"pt"},
                    shard_headers={"pt": header}, errors=errors,
                )
                self.assertEqual(result["int8_gs64_tensors"], [])
                self.assertEqual(result["int8_ple_gs64_tensors"], [weight])
                return errors

            self.assertEqual(check(valid, features, {}), [])
            self.assertTrue(check(valid, [], {}))
            self.assertTrue(check(valid, features, {"int8_gs64_tensors": [weight]}))
            self.assertIn("competing PLE", str(check(valid, features + ["nf4_ple_gs64"], {})))
            for header in (
                {weight: valid[weight]},
                {**valid, scale: {"dtype": "F16", "shape": [3, 1]}},
                {**valid, scale: {"dtype": "F32", "shape": [3, 2]}},
                {**valid, weight: {"dtype": "I8", "shape": [3, 96]}},
                {**valid, scale + "_inv": valid[scale]},
            ):
                self.assertTrue(check(header, features, {}))
                errors = []
                _validate_ple_group_headers(
                    header, expected_split_parts=None, declared_ple_dtype="int8_gs64", errors=errors,
                )
                self.assertTrue(errors, header)

    def test_scale_ownership_allows_fp8_mtp_and_rejects_orphans(self) -> None:
        from utq.pack.aux_quant import validate_aux_quant_invariants

        # Legitimate FP8 MTP weight + weight_scale_inv and shared non-PLE sharded FP8 scale must be allowed
        errs: list[str] = []
        validate_aux_quant_invariants(
            cfg={},
            cfg_req_features=[],
            qcfg_req_features=[],
            passthrough_set={"pt.safetensors"},
            shard_headers={
                "pt.safetensors": {
                    "mtp.fc.weight": {"dtype": "F8_E4M3", "shape": [16, 64]},
                    "mtp.fc.weight_scale_inv": {"dtype": "F32", "shape": [1]},
                    "proj.shard_0.weight": {"dtype": "F8_E4M3", "shape": [16, 64]},
                    "proj.weight_scale": {"dtype": "F32", "shape": [1]},
                }
            },
            errors=errs,
        )
        self.assertEqual(errs, [])

        # Orphan INT8-style weight_scale without owning quantized weight must fail
        errs_orphan: list[str] = []
        validate_aux_quant_invariants(
            cfg={},
            cfg_req_features=[],
            qcfg_req_features=[],
            passthrough_set={"pt.safetensors"},
            shard_headers={
                "pt.safetensors": {
                    "model.layers.0.linear_attn.out_proj.weight": {"dtype": "BF16", "shape": [16, 64]},
                    "model.layers.0.linear_attn.out_proj.weight_scale": {"dtype": "F16", "shape": [16, 1]},
                }
            },
            errors=errs_orphan,
        )
        self.assertTrue(errs_orphan)

    def test_candidate_predicates_and_scale_keys(self) -> None:
        self.assertTrue(is_int8_gs64_candidate("model.language_model.layers.0.linear_attn.out_proj.weight", [64, 128], "BF16"))
        self.assertTrue(
            is_int8_gs64_candidate("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", [32, 256], "BF16")
        )
        self.assertFalse(is_int8_gs64_candidate("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", [256], "BF16"))
        self.assertFalse(is_int8_gs64_candidate("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", [32, 256], "BF16"))

        self.assertTrue(is_nf4_mtp_candidate("mtp.fc_embedding.weight", [128, 128], "BF16"))
        self.assertTrue(is_nf4_mtp_candidate("mtp.layers.0.mlp.experts.gate_up_proj", [4, 64, 128], "BF16"))
        self.assertFalse(is_nf4_mtp_candidate("mtp.layers.0.mlp.gate.weight", [256, 128], "BF16"))
        self.assertFalse(is_nf4_mtp_candidate("mtp.layers.0.mlp.shared_expert_gate.weight", [1, 128], "BF16"))
        self.assertFalse(is_nf4_mtp_candidate("mtp.pre_fc_norm_embedding.weight", [128], "BF16"))

        self.assertEqual(aux_scale_key_for_weight("mtp.fc_embedding.weight"), "mtp.fc_embedding.weight_scale")
        self.assertEqual(
            aux_scale_key_for_weight("mtp.layers.0.mlp.experts.gate_up_proj"),
            "mtp.layers.0.mlp.experts.gate_up_proj.weight_scale",
        )

    def test_finalize_and_verify_all_three_aux_features_and_negatives(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base_dir = root / "base"
            utq_dir = root / "utq"
            base_dir.mkdir()
            utq_dir.mkdir()

            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (base_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4",
                        "architectures": ["Qwen4ForConditionalGeneration"],
                        "text_config": {"split_ngram_parts": 2},
                    }
                ),
                encoding="utf-8",
            )

            rng = np.random.default_rng(123)

            def f32_w(sh):
                return np.ascontiguousarray(rng.normal(0.0, 0.1, size=sh).astype(np.float32)).tobytes()

            base_specs = [
                TensorWriteSpec("model.language_model.layers.0.self_attn.q_proj.weight", "F32", [32, 128], _bytes_src(f32_w((32, 128)))),
                TensorWriteSpec("model.language_model.layers.0.linear_attn.out_proj.weight", "F32", [32, 128], _bytes_src(f32_w((32, 128)))),
                TensorWriteSpec("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "F32", [16, 128], _bytes_src(f32_w((16, 128)))),
                TensorWriteSpec("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", "F32", [32, 128], _bytes_src(f32_w((32, 128)))),
                TensorWriteSpec("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight", "F32", [32, 128], _bytes_src(f32_w((32, 128)))),
                TensorWriteSpec("mtp.fc_embedding.weight", "F32", [32, 128], _bytes_src(f32_w((32, 128)))),
                TensorWriteSpec("mtp.layers.0.mlp.experts.gate_up_proj", "F32", [2, 32, 128], _bytes_src(f32_w((2, 32, 128)))),
                TensorWriteSpec("mtp.layers.0.mlp.gate.weight", "F32", [2, 128], _bytes_src(f32_w((2, 128)))),
                TensorWriteSpec("model.language_model.norm.weight", "F32", [128], _bytes_src(f32_w((128,)))),
            ]
            write_aligned_safetensors_streaming(base_dir / "model.safetensors", base_specs)

            # Minimal valid utq.v1 quantized shard replacing q_proj
            tr = np.zeros((1, 16, 32), dtype=np.uint32)
            sc = np.ones((32,), dtype=np.float32)
            su = np.zeros((4,), dtype=np.uint32)
            utq_meta = {
                "schema_version": "utq.v1",
                "min_reader_version": "1",
                "bit_order": "lsb_ring",
                "mul_const": "0x6B859E4D",
                "tile_shape": "32x8",
                "hadamard_block": "128",
                "rot_out": "false",
                "tail_bite": "true",
                "signs_dtype": "packed_1bit_u32",
                "scale_factor": "128.0",
                "bpw_x2": "8",
                "codebook_id": "2",
                "model_fingerprint": checkpoint_fingerprint(base_dir),
                "seed": "0x12345678",
                "layer_idx": "0",
            }
            write_aligned_safetensors_streaming(
                utq_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec("model.language_model.layers.0.self_attn.q_proj.trellis", "U32", [1, 16, 32], _bytes_src(tr.tobytes())),
                    TensorWriteSpec("model.language_model.layers.0.self_attn.q_proj.scales", "F32", [32], _bytes_src(sc.tobytes())),
                    TensorWriteSpec("model.language_model.layers.0.self_attn.q_proj.signs", "U32", [4], _bytes_src(su.tobytes())),
                ],
                metadata=utq_meta,
            )

            aux_xform, aux_rec = build_aux_passthrough_transformer(
                passthrough_quant="int8_gs64", mtp_quant="nf4_gs64"
            )
            finalize_utq_dir(
                utq_dir,
                complete_from=base_dir,
                aux_transform_fn=aux_xform,
                aux_recorded_out=aux_rec,
                aux_ple_stage_fn=stage_nf4_ple_shards,
            )
            res = verify_utq_dir(utq_dir, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(res["ok"])

            ucfg = json.loads((utq_dir / "utq_config.json").read_text(encoding="utf-8"))
            mcfg = json.loads((utq_dir / "config.json").read_text(encoding="utf-8"))
            for feat in (UTQ_FEATURE_INT8_GS64, UTQ_FEATURE_NF4_PLE_GS64, UTQ_FEATURE_NF4_MTP_GS64):
                self.assertIn(feat, ucfg["required_features"])
                self.assertIn(feat, mcfg["quantization_config"]["required_features"])
            self.assertEqual(mcfg["text_config"]["ple_embedding_dtype"], "nf4_gs64")
            self.assertEqual(len(ucfg["int8_gs64_tensors"]), 2)
            self.assertEqual(len(ucfg["nf4_mtp_gs64_tensors"]), 2)

            # Negative 1: strip int8_gs64 from config.json required_features -> must fail closed
            mcfg_bad = json.loads((utq_dir / "config.json").read_text(encoding="utf-8"))
            mcfg_bad["quantization_config"]["required_features"].remove(UTQ_FEATURE_INT8_GS64)
            (utq_dir / "config.json").write_text(json.dumps(mcfg_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_utq_dir(utq_dir, strict_utq=True)

            # Restore config.json, strip int8_gs64_tensors from utq_config.json -> must fail closed
            (utq_dir / "config.json").write_text(json.dumps(mcfg), encoding="utf-8")
            ucfg_bad = dict(ucfg)
            ucfg_bad["int8_gs64_tensors"] = []
            (utq_dir / "utq_config.json").write_text(json.dumps(ucfg_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_utq_dir(utq_dir, strict_utq=True)


if __name__ == "__main__":
    unittest.main()
