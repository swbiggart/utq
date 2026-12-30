# SPDX-License-Identifier: Apache-2.0
"""UTQ Metal encoder live tests."""
from __future__ import annotations

import array
import json
import pathlib
import tempfile
import unittest

from test_utq_metal_enc import (
    ALL_VALID_MODES,
    CAN_RUN_LIVE_METAL,
    HAS_SAFETENSORS,
    HAS_TORCH,
    _compile_cpp_fma_viterbi_ref,
    _run_cli_inproc,
    _run_cpp_fma_viterbi_matrix,
    np,
    torch,
)
from utq.pack import CB_SPECS, DEFAULT_CB_SCALE, build_signed_i8_lut, valid_bpw_codebook, verify_utq_dir
from utq.encode.metal import UtqMetalEncoder


@unittest.skipUnless(
    CAN_RUN_LIVE_METAL,
    "Opt-in live Metal GPU tests disabled (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon with NumPy)",
)
class TestUtqMetalEncoderLive(unittest.TestCase):
    """Opt-in live Apple Silicon Metal 3.2+ encoder bit-exact parity, LDLQ, and end-to-end shard tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._ref_tmpdir = tempfile.TemporaryDirectory(prefix="utq_fma_ref_")
        cls.ref_lib = _compile_cpp_fma_viterbi_ref(pathlib.Path(cls._ref_tmpdir.name))
        cls.enc = UtqMetalEncoder(n_slots=16)

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "enc", None) is not None:
            cls.enc.close()
        if getattr(cls, "_ref_tmpdir", None) is not None:
            cls._ref_tmpdir.cleanup()

    def test_high_precision_gaussian_snr(self) -> None:
        import utq_decode_ref

        weights = np.random.default_rng(20260416).standard_normal((1, 1024, 128)).astype(np.float32)
        lut, rms = build_signed_i8_lut(2)
        previous = 0.0
        for r in range(12, 17):
            scale = DEFAULT_CB_SCALE[r] / rms
            positive = np.frombuffer(lut, np.int8)[:CB_SPECS[2][1]].astype(np.float64) * scale
            quantized, words, _, _ = self.enc.quantize_numpy_ldlq(
                weights, None, False, positive.astype(np.float32), 2, r, warm_steps=64, collect_stats=True,
            )
            _, raw = utq_decode_ref.decode_codes_and_wrot_bytes(
                words.astype("<u4").tobytes(), list(words.shape[1:]), np.full(1024, scale * 128, "<f4").tobytes(),
                2, luts=utq_decode_ref.load_canonical_luts(),
            )
            decoded = np.frombuffer(raw, "<f4").reshape(weights.shape)
            np.testing.assert_allclose(quantized, decoded, atol=1e-6, rtol=0)
            snr = 10 * np.log10(np.sum(weights ** 2) / np.sum((weights - decoded) ** 2))
            if r <= 14:
                self.assertGreater(snr, previous, f"{r / 2} bpw")
            else:
                self.assertGreaterEqual(snr - previous, -0.05, f"{r / 2} bpw")
            previous = snr

    def test_all_valid_modes_exact_viterbi_and_decode_ref_parity(self) -> None:
        import utq_decode_ref

        rng = np.random.default_rng(20260416)
        E, N, K = 1, 32, 128
        W = rng.standard_normal((E, N, K)).astype(np.float32)
        luts_ref = utq_decode_ref.load_canonical_luts()

        for cb_id, rate_x2 in ALL_VALID_MODES:
            self.assertTrue(valid_bpw_codebook(rate_x2, cb_id))
            raw_lut, rms = build_signed_i8_lut(cb_id)
            _, half, _ = CB_SPECS[cb_id]
            signed = array.array("b")
            signed.frombytes(raw_lut)
            sc = DEFAULT_CB_SCALE[rate_x2]
            lut_pos = np.array([float(signed[j]) * (sc / rms) for j in range(half)], dtype=np.float32)

            wq_m, words_m, closed, fb = self.enc.quantize_numpy_ldlq(
                W, None, False, lut_pos, cb_id, rate_x2, warm_steps=64, collect_stats=True
            )
            self.assertEqual(closed + fb, (N // 32) * (K // 8))
            self.assertEqual(words_m.shape, (E, N // 32, K // 8, 4 * rate_x2))

            # 1. Exact bit-equality (0 word diffs, 0 Wq diffs, exact closure counts) vs C++ std::fmaf reference
            wq_ref, words_ref, closed_ref, fb_ref = _run_cpp_fma_viterbi_matrix(
                self.ref_lib, W, lut_pos, cb_id, rate_x2, warm_steps=64
            )
            word_diffs = int(np.count_nonzero(words_m != words_ref))
            wq_max_diff = float(np.max(np.abs(wq_m - wq_ref)))
            self.assertEqual(
                word_diffs,
                0,
                f"Exact FMA word mismatch at cb={cb_id} rate_x2={rate_x2}: {word_diffs} diffs",
            )
            self.assertEqual(
                wq_max_diff,
                0.0,
                f"Exact FMA Wq mismatch at cb={cb_id} rate_x2={rate_x2}: max_diff={wq_max_diff}",
            )
            self.assertEqual((closed, fb), (closed_ref, fb_ref))

            # 2. Exact bit-roundtrip against normative reference decoder (`utq_decode_ref.py`)
            srow_eff = np.full((E, N), float((sc / rms) * 128.0), dtype=np.float32)
            _, wrot_ref_bytes = utq_decode_ref.decode_codes_and_wrot_bytes(
                words_m[0].astype("<u4").tobytes(),
                [N // 32, K // 8, 4 * rate_x2],
                srow_eff[0].astype("<f4").tobytes(),
                cb_id,
                luts=luts_ref,
            )
            wrot_ref = np.frombuffer(wrot_ref_bytes, dtype="<f4").reshape(N, K)
            max_rt_err = float(np.max(np.abs(wq_m[0] - wrot_ref)))
            self.assertLess(
                max_rt_err,
                1e-6,
                f"Decode roundtrip mismatch for cb={cb_id} rate_x2={rate_x2}: {max_rt_err}",
            )

        # Verify invalid (cb_id, rate_x2) pairs and mismatched LUT lengths fail closed before C memcpy
        lut_dummy = np.ones(512, dtype=np.float32)
        for bad_cb, bad_rx2 in ((1, 5), (2, 7), (0, 8), (0, 12), (0, 2), (2, 17)):
            with self.assertRaises(ValueError):
                self.enc.quantize_numpy_ldlq(W, None, False, lut_dummy, bad_cb, bad_rx2, warm_steps=64)
        with self.assertRaises(ValueError):
            self.enc.quantize_numpy_ldlq(W, None, False, np.ones(16, dtype=np.float32), 0, 5, warm_steps=64)

    def test_odd_warmup_steps_and_pack_su_parity(self) -> None:
        import utq_decode_ref

        rng = np.random.default_rng(777)
        W = rng.standard_normal((1, 32, 128)).astype(np.float32)
        raw_lut, rms = build_signed_i8_lut(0)
        signed = array.array("b")
        signed.frombytes(raw_lut)
        lut_pos = np.array([float(signed[j]) * (DEFAULT_CB_SCALE[5] / rms) for j in range(64)], dtype=np.float32)

        # Odd warm_steps exercises the odd leading/trailing warmup step paths in fused 2-step Viterbi
        for ws in (33, 65, 256):
            wq, words, closed, fb = self.enc.quantize_numpy_ldlq(W, None, False, lut_pos, 0, 5, warm_steps=ws)
            self.assertEqual(closed + fb, 16)
            wq_ref, words_ref, closed_ref, fb_ref = _run_cpp_fma_viterbi_matrix(
                self.ref_lib, W, lut_pos, 0, 5, warm_steps=ws
            )
            self.assertEqual(int(np.count_nonzero(words != words_ref)), 0)
            self.assertEqual(float(np.max(np.abs(wq - wq_ref))), 0.0)
            self.assertEqual((closed, fb), (closed_ref, fb_ref))

        # 1-bit s_u packer parity vs normative utq_decode_ref.unpack_su_signs
        su = np.where(rng.integers(0, 2, size=(3, 256)) == 1, -1.0, 1.0).astype(np.float32)
        packed = self.enc.pack_su_numpy(su)
        self.assertEqual(packed.shape, (3, 8))
        unpacked = np.array(utq_decode_ref.unpack_su_signs(packed.astype("<u4").tobytes(), [3, 8]), dtype=np.float32)
        self.assertTrue(np.array_equal(su, unpacked))

    @unittest.skipUnless(HAS_TORCH and HAS_SAFETENSORS, "Requires PyTorch + safetensors for LDLQ & pipeline tests")
    def test_block8_ldlq_and_end_to_end_dense_and_moe_pipeline(self) -> None:
        import utq_decode_ref
        from safetensors.torch import save_file  # type: ignore[import-not-found]
        from utq.decode import dequantize_utq_tensor, load_utq_shard_dequant
        from utq.encode.math_ops import make_rademacher_su, quantize_weight_utq
        from utq.pipeline import QuantizeConfig, quantize_model

        g = torch.Generator().manual_seed(2026)

        # 1. Block-8 LDLQ with correlated Hessian must reduce H_err vs RTN and support padded orig_shape
        orig_N, orig_K = 50, 160
        W = torch.randn((orig_N, orig_K), generator=g, dtype=torch.float32) * 0.2
        A = torch.randn((256, orig_K), generator=g, dtype=torch.float64)
        # Strong low-rank correlation so Block-8 LDLQ yields a clear H_err win over RTN
        scales = torch.logspace(0.0, -2.0, orig_K, dtype=torch.float64)
        H = (A * scales).T @ (A * scales) / 256.0 + 1e-3 * torch.eye(orig_K, dtype=torch.float64)
        su = make_rademacher_su(256, 0x12345678, device="cpu")

        q_rtn = quantize_weight_utq(
            enc=self.enc, W=W, H=None, su_f32=su, rate_x2=5, cb_id=0, warm_steps=64, return_wq=True
        )
        q_ldlq = quantize_weight_utq(
            enc=self.enc, W=W, H=H, su_f32=su, rate_x2=5, cb_id=0, block_ldl=8, warm_steps=64, return_wq=True
        )
        self.assertEqual(q_ldlq.orig_shape, [orig_N, orig_K])
        self.assertEqual(q_ldlq.padded_shape, [64, 256])
        self.assertEqual(float(q_ldlq.s_row_eff_f32[orig_N:].abs().max().item()), 0.0)
        self.assertGreater(q_ldlq.snr_db, 10.0)

        # Compare Hessian-weighted error of RTN vs Block-8 LDLQ in original space
        w_deq_rtn = dequantize_utq_tensor(
            q_rtn.trellis_i32, q_rtn.s_row_eff_f32, q_rtn.su_i32, cb_id=0, orig_shape=q_rtn.orig_shape, device="cpu"
        )
        w_deq_ldlq = dequantize_utq_tensor(
            q_ldlq.trellis_i32, q_ldlq.s_row_eff_f32, q_ldlq.su_i32, cb_id=0, orig_shape=q_ldlq.orig_shape, device="cpu"
        )
        self.assertLess(float((w_deq_ldlq - q_ldlq.Wq_orig).abs().max().item()), 1e-5)
        d_rtn = (W - w_deq_rtn).double()
        d_ldlq = (W - w_deq_ldlq).double()
        herr_rtn = float(((d_rtn @ H) * d_rtn).sum().item())
        herr_ldlq = float(((d_ldlq @ H) * d_ldlq).sum().item())
        self.assertLess(herr_ldlq, herr_rtn, f"Expected LDLQ H_err {herr_ldlq:.6f} < RTN {herr_rtn:.6f}")

        # 2. End-to-end `quantize_model` -> `utq verify --strict-align --check-sha256` -> `decode` + `utq_decode_ref`
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 2a. Dense model checkpoint (2 layers, with Hessians + auto Metal backend selection)
            dense_src = root / "dense_src"
            dense_h = root / "dense_h"
            dense_out = root / "dense_out"
            dense_src.mkdir()
            dense_h.mkdir()
            (dense_src / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
            (dense_src / "config.json").write_text(
                json.dumps({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "num_hidden_layers": 1, "hidden_size": 128}),
                encoding="utf-8",
            )
            dense_tensors = {
                "model.layers.0.self_attn.q_proj.weight": (torch.randn((64, 128), generator=g) * 0.1).to(torch.bfloat16),
                "model.layers.0.self_attn.k_proj.weight": (torch.randn((32, 128), generator=g) * 0.1).to(torch.bfloat16),
                "model.layers.0.self_attn.v_proj.weight": (torch.randn((32, 128), generator=g) * 0.1).to(torch.bfloat16),
                "model.layers.0.self_attn.o_proj.weight": (torch.randn((128, 64), generator=g) * 0.1).to(torch.bfloat16),
                "model.layers.0.mlp.gate_proj.weight": (torch.randn((128, 128), generator=g) * 0.1).to(torch.bfloat16),
                "model.layers.0.mlp.up_proj.weight": (torch.randn((128, 128), generator=g) * 0.1).to(torch.bfloat16),
                "model.layers.0.mlp.down_proj.weight": (torch.randn((128, 128), generator=g) * 0.1).to(torch.bfloat16),
            }
            save_file(dense_tensors, str(dense_src / "model.safetensors"))
            torch.save(
                {
                    "self_attn.qkv": torch.eye(128, dtype=torch.float64),
                    "self_attn.o_proj": torch.eye(64, dtype=torch.float64),
                    "mlp.gate_up": torch.eye(128, dtype=torch.float64),
                    "mlp.down": torch.eye(128, dtype=torch.float64),
                },
                dense_h / "layer_000.pt",
            )

            summary_dense = quantize_model(
                QuantizeConfig(
                    model_dir=dense_src,
                    out_dir=dense_out,
                    bpw_spec="2.5",
                    hessian_dir=dense_h,
                    block_ldl=8,
                    warm_steps=64,
                    device="metal",
                )
            )
            self.assertEqual(summary_dense["n_shards"], 1)
            ver_dense = verify_utq_dir(dense_out, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver_dense["ok"])
            rc_cli, _, err_cli = _run_cli_inproc(["verify", str(dense_out), "--strict-align", "--check-sha256"])
            self.assertEqual(rc_cli, 0, err_cli)

            # Verify written shard decodes cleanly via both utq.decode and utq_decode_ref
            shard_p = dense_out / "model-utq-L000.safetensors"
            hdr_r, tens_r = utq_decode_ref.validate_and_load_shard(shard_p)
            deq_d = load_utq_shard_dequant(shard_p, device="cpu")
            self.assertEqual(len(deq_d), 7)
            for pfx, w_deq in deq_d.items():
                self.assertTrue(torch.isfinite(w_deq).all())
                tkey = f"{pfx}.trellis"
                _, wrot_b = utq_decode_ref.decode_codes_and_wrot_bytes(
                    tens_r[tkey], hdr_r[tkey]["shape"], tens_r[f"{pfx}.scales"], 0
                )
                self.assertEqual(len(wrot_b), hdr_r[tkey]["shape"][0] * 32 * hdr_r[tkey]["shape"][1] * 8 * 4)

            # Re-running with resume=True must reuse the encoded shard cleanly!
            summary_resume = quantize_model(
                QuantizeConfig(
                    model_dir=dense_src,
                    out_dir=dense_out,
                    bpw_spec="2.5",
                    hessian_dir=dense_h,
                    block_ldl=8,
                    warm_steps=64,
                    device="auto",
                )
            )
            self.assertEqual(summary_resume["skipped_resumed_layers"], [0])

            # 2b. MoE model checkpoint (E=4 experts, chunk_experts=2, per-expert Hessians, device="mps")
            moe_src = root / "moe_src"
            moe_h = root / "moe_h"
            moe_out = root / "moe_out"
            moe_src.mkdir()
            moe_h.mkdir()
            (moe_src / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
            (moe_src / "config.json").write_text(
                json.dumps({"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "num_hidden_layers": 1, "hidden_size": 128}),
                encoding="utf-8",
            )
            E_m, N_m, K_m = 4, 64, 128
            save_file(
                {
                    "model.layers.0.mlp.experts.gate_up_proj": (torch.randn((E_m, 2 * N_m, K_m), generator=g) * 0.1).to(torch.bfloat16),
                    "model.layers.0.mlp.experts.down_proj": (torch.randn((E_m, K_m, N_m), generator=g) * 0.1).to(torch.bfloat16),
                },
                str(moe_src / "model.safetensors"),
            )
            torch.save(
                {
                    "hits": torch.tensor([50.0, 20.0, 10.0, 0.0], dtype=torch.float64),
                    "gate_up": torch.eye(K_m, dtype=torch.float64).unsqueeze(0).repeat(E_m, 1, 1) * 50.0,
                    "down": torch.eye(N_m, dtype=torch.float64).unsqueeze(0).repeat(E_m, 1, 1) * 50.0,
                },
                moe_h / "layer_000.pt",
            )
            summary_moe = quantize_model(
                QuantizeConfig(
                    model_dir=moe_src,
                    out_dir=moe_out,
                    bpw_spec="3.0",
                    hessian_dir=moe_h,
                    block_ldl=8,
                    chunk_experts=2,
                    warm_steps=64,
                    device="mps",
                )
            )
            self.assertEqual(summary_moe["n_shards"], 1)
            ver_moe = verify_utq_dir(moe_out, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver_moe["ok"])
            moe_deq = load_utq_shard_dequant(moe_out / "model-utq-L000.safetensors", device="cpu")
            self.assertEqual(len(moe_deq), 3)
            for pfx, w_m in moe_deq.items():
                self.assertEqual(w_m.ndim, 3)
                self.assertEqual(w_m.shape[0], E_m)
                self.assertTrue(torch.isfinite(w_m).all())

            # 2c. Direct MPS tensor input roundtrip (if PyTorch MPS backend available)
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                w_mps = torch.randn((1, 32, 128), generator=g, dtype=torch.float32).to("mps")
                raw_lut, rms = build_signed_i8_lut(0)
                signed = array.array("b")
                signed.frombytes(raw_lut)
                lut_mps = torch.tensor([float(signed[j]) * (DEFAULT_CB_SCALE[5] / rms) for j in range(64)], dtype=torch.float32, device="mps")
                wq_mps, words_mps, cl_mps, fb_mps = self.enc.quantize_device_ldlq(
                    w_mps, None, False, lut_mps, 0, 5, warm_steps=64
                )
                self.assertEqual(wq_mps.device.type, "mps")
                self.assertEqual(words_mps.device.type, "mps")
                self.assertEqual(cl_mps + fb_mps, 16)
                # Verify MPS tensor input produces bit-identical packed words to CPU tensor input
                _, words_cpu, _, _ = self.enc.quantize_device_ldlq(
                    w_mps.cpu(), None, False, lut_mps.cpu(), 0, 5, warm_steps=64
                )
                self.assertTrue(torch.equal(words_mps.cpu(), words_cpu))


if __name__ == "__main__":
    unittest.main()
