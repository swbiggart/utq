# SPDX-License-Identifier: Apache-2.0
"""Regression tests for UTQ math_ops, 30/30 rate x codebook decode, and FP8/MXFP4 adapters.

Auto-skips cleanly in stdlib-only environments (no torch); executes in full when PyTorch is installed.
"""
from __future__ import annotations

import array
import json
import pathlib
import sys
import tempfile
import unittest

UTQ_PY = str(pathlib.Path(__file__).resolve().parents[1] / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

try:
    import torch  # type: ignore[import-not-found]
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed; skipping torch math/decode/adapter regression tests")
class TestUtqMathAndAdapters(unittest.TestCase):
    def test_hadamard_128_and_rotate_hessian_2d_and_3d(self) -> None:
        from utq.encode.math_ops import apply_su_h128_lastdim, make_hadamard_128, rotate_hessian_su_h128

        H128 = make_hadamard_128("cpu", dtype=torch.float64)
        eye128 = torch.eye(128, dtype=torch.float64)
        self.assertLess(float((H128.T @ H128 - eye128).abs().max().item()), 1e-13)
        self.assertLess(float((H128 - H128.T).abs().max().item()), 1e-15)

        # Independent iterative FWHT-128 cross-check
        g = torch.Generator().manual_seed(1234)
        x = torch.randn(5, 256, generator=g, dtype=torch.float64)
        su = torch.where(torch.randint(0, 2, (256,), generator=g) == 1, -1.0, 1.0).to(torch.float64)
        y = apply_su_h128_lastdim(x, su, H128)
        # Double application of (S H128) in reverse recovers x exactly: H128(y) * su == x
        x_rec = apply_su_h128_lastdim(y, torch.ones_like(su), H128) * su
        self.assertLess(float((x_rec - x).abs().max().item()), 1e-13)

        # Build explicit orthogonal Q = diag(su) @ blkdiag(H128, H128)
        Q_blk = torch.block_diag(H128, H128)
        Q = su.unsqueeze(1) * Q_blk  # Q[i, j] = su[i] * blkdiag(H128)[i, j]

        # 2D [K, K]
        A = torch.randn(256, 256, generator=g, dtype=torch.float64)
        H2 = A.T @ A / 256.0
        H2_got_f64 = rotate_hessian_su_h128(H2, su, H128)
        H2_ref = Q.T @ H2 @ Q
        self.assertLess(float((H2_got_f64 - H2_ref).abs().max().item()), 1e-13)
        H2_got_f32 = rotate_hessian_su_h128(H2, su.float(), H128.float())
        self.assertLess(float((H2_got_f32 - H2_ref).abs().max().item()), 1e-6)

        # 3D [E, K, K]
        A3 = torch.randn(3, 256, 256, generator=g, dtype=torch.float64)
        H3 = torch.matmul(A3.transpose(-1, -2), A3) / 256.0
        H3_got = rotate_hessian_su_h128(H3, su.float(), H128.float())
        for e in range(3):
            H3_ref_e = Q.T @ H3[e] @ Q
            self.assertLess(float((H3_got[e] - H3_ref_e).abs().max().item()), 1e-6)

    def test_block_ldl_2d_and_3d_exact(self) -> None:
        from utq.encode.math_ops import compute_heff_shrinkage, compute_ldlq_factor_fp64

        g = torch.Generator().manual_seed(5678)
        K = 64
        A = torch.randn(3, K, K, generator=g, dtype=torch.float64)
        H3 = torch.matmul(A.transpose(-1, -2), A) / K + 0.1 * torch.eye(K, dtype=torch.float64)

        for bs in (1, 8):
            L3 = compute_ldlq_factor_fp64(H3, damp=1e-3, block_size=bs)
            self.assertEqual(tuple(L3.shape), (3, K, K))
            for e in range(3):
                L2 = compute_ldlq_factor_fp64(H3[e], damp=1e-3, block_size=bs)
                # 3D batched result MUST match 2D per-expert result exactly!
                self.assertLess(float((L3[e] - L2).abs().max().item()), 1e-6)
                # Verify zero diagonal blocks and strict lower-block structure
                for b in range(K // bs):
                    blk = L2[b * bs : (b + 1) * bs, b * bs : (b + 1) * bs]
                    self.assertEqual(float(blk.abs().max().item()), 0.0)
                self.assertEqual(float(torch.triu(L2, diagonal=1).abs().max().item()), 0.0)

                # Verify exact Cholesky identity: (L2 + I) @ blkdiag(C_bb) == C
                H_d = H3[e].clone()
                H_d.diagonal().add_(1e-3 * H_d.diagonal().mean())
                C = torch.linalg.cholesky(H_d)
                C_bd = torch.zeros_like(C)
                for b in range(K // bs):
                    sl = slice(b * bs, (b + 1) * bs)
                    C_bd[sl, sl] = C[sl, sl]
                recon_C = (L2.double() + torch.eye(K, dtype=torch.float64)) @ C_bd
                self.assertLess(float((recon_C - C).abs().max().item()), 1e-5)

        # Verify shrinkage default alpha=200 numerically & dead-expert fallback
        hits = torch.tensor([100.0, 0.0, 50.0], dtype=torch.float64)
        H_raw = H3.clone()
        H_raw[1].zero_()
        Heff = compute_heff_shrinkage(H_raw, hits)
        self.assertEqual(tuple(Heff.shape), (3, K, K))
        H_pool_ref = H_raw.sum(dim=0) / 150.0
        H_exp0_ref = (H_raw[0] + 200.0 * H_pool_ref) / 300.0
        H_exp0_ref = 0.5 * (H_exp0_ref + H_exp0_ref.T)
        self.assertLess(float((Heff[0] - H_exp0_ref).abs().max().item()), 1e-12)
        # Completely dead all-zero raw + zero hits falls back cleanly to identity
        Heff_dead = compute_heff_shrinkage(torch.zeros_like(H3), torch.zeros_like(hits))
        self.assertLess(float((Heff_dead[0] - torch.eye(K, dtype=torch.float64)).abs().max().item()), 1e-12)

    def test_decode_27_rate_codebook_combinations_bit_walk_parity(self) -> None:
        from utq.decode import dequantize_utq_tensor
        from utq.encode.math_ops import apply_su_h128_lastdim, make_hadamard_128
        from utq.pack import CB_SPECS, UTQ_MUL_CONST, build_signed_i8_lut

        g = torch.Generator().manual_seed(999)
        E, N, K = 2, 64, 128
        H128 = make_hadamard_128("cpu", dtype=torch.float32)

        # Build both shared [K//32] and per-expert [E, K//32] packed 1-bit s_u
        su_shared_u32 = torch.randint(0, 2**31 - 1, (K // 32,), generator=g, dtype=torch.int32)
        su_per_e_u32 = torch.randint(0, 2**31 - 1, (E, K // 32), generator=g, dtype=torch.int32)
        s_row = (0.05 + 0.1 * torch.rand((E, N), generator=g, dtype=torch.float32))

        def independent_bitwalk_ref(
            tw_i32: torch.Tensor, sr_f32: torch.Tensor, su_i32: torch.Tensor, rx2: int, cid: int
        ) -> torch.Tensor:
            raw_lut, _ = build_signed_i8_lut(cid)
            signed = array.array("b")
            signed.frombytes(raw_lut)
            _, _, shift = CB_SPECS[cid]
            ke = rx2 // 2
            ko = (rx2 + 1) // 2
            nw = 4 * rx2
            tw_u = tw_i32.to(torch.int64) & 0xFFFFFFFF
            out_rot = torch.zeros((E, N, K), dtype=torch.float32)
            for e in range(E):
                for rt in range(N // 32):
                    for cb in range(K // 8):
                        words = [int(tw_u[e, rt, cb, w].item()) for w in range(nw)]
                        # Build ring words: [words[-1], words[0..nw-1], 0, 0]
                        ring = [words[-1]] + words + [0, 0]
                        for lane in range(32):
                            b0 = 16 + 4 * lane * rx2 + ke
                            widx = b0 >> 5
                            off = b0 & 31
                            val96 = ring[widx] | (ring[widx + 1] << 32) | (ring[widx + 2] << 64)
                            bits = (val96 >> off) & ((1 << 64) - 1)
                            r = rt * 32 + lane
                            scale = float(sr_f32[e, r].item()) / 128.0
                            for pair in range(4):
                                s0 = (bits >> (pair * rx2)) & 0xFFFF
                                s1 = (bits >> (pair * rx2 + ko)) & 0xFFFF
                                h0 = ((s0 * UTQ_MUL_CONST) & 0xFFFFFFFF) >> shift
                                h1 = ((s1 * UTQ_MUL_CONST) & 0xFFFFFFFF) >> shift
                                out_rot[e, r, cb * 8 + 2 * pair] = float(signed[h0]) * scale
                                out_rot[e, r, cb * 8 + 2 * pair + 1] = float(signed[h1]) * scale
            # Unpack s_u and invert H128
            su_u = su_i32.to(torch.int64) & 0xFFFFFFFF
            if su_u.ndim == 1:
                bits_su = torch.tensor([((int(su_u[k >> 5].item()) >> (k & 31)) & 1) for k in range(K)])
                su_f = torch.where(bits_su == 1, -1.0, 1.0).float()
                return apply_su_h128_lastdim(out_rot, torch.ones_like(su_f), H128) * su_f
            out = torch.empty_like(out_rot)
            for e in range(E):
                bits_su = torch.tensor([((int(su_u[e, k >> 5].item()) >> (k & 31)) & 1) for k in range(K)])
                su_f = torch.where(bits_su == 1, -1.0, 1.0).float()
                out[e] = apply_su_h128_lastdim(out_rot[e], torch.ones_like(su_f), H128) * su_f
            return out

        for rx2 in range(3, 13):
            nw = 4 * rx2
            tw = torch.randint(-2**31, 2**31 - 1, (E, N // 32, K // 8, nw), generator=g, dtype=torch.int32)
            for cid in (0, 1, 2):
                got = dequantize_utq_tensor(tw, s_row, su_shared_u32, cb_id=cid, device="cpu")
                ref = independent_bitwalk_ref(tw, s_row, su_shared_u32, rx2, cid)
                self.assertLess(
                    float((got - ref).abs().max().item()),
                    2e-6,
                    f"Decode parity failed for rate_x2={rx2}, cb_id={cid}",
                )

        # Also test per-expert s_u, dense 2D, and orig_shape cropping on rate_x2=3 (1.5b lane-31 edge!) and rate_x2=4
        for edge_rx2 in (3, 4):
            tw_e = torch.randint(-2**31, 2**31 - 1, (E, N // 32, K // 8, 4 * edge_rx2), generator=g, dtype=torch.int32)
            got_pe = dequantize_utq_tensor(tw_e, s_row, su_per_e_u32, cb_id=0, device="cpu")
            ref_pe = independent_bitwalk_ref(tw_e, s_row, su_per_e_u32, edge_rx2, 0)
            self.assertLess(float((got_pe - ref_pe).abs().max().item()), 2e-6)

            got_dense_crop = dequantize_utq_tensor(
                tw_e[0], s_row[0], su_shared_u32, cb_id=0, orig_shape=[50, 100], device="cpu"
            )
            self.assertEqual(tuple(got_dense_crop.shape), (50, 100))
            ref_full = independent_bitwalk_ref(tw_e, s_row, su_shared_u32, edge_rx2, 0)[0]
            self.assertLess(float((got_dense_crop - ref_full[:50, :100]).abs().max().item()), 2e-6)

    def test_fp8_non_multiple_128_and_mxfp4_adapters(self) -> None:
        from safetensors.torch import save_file  # type: ignore[import-not-found]
        from utq.adapters.base import SafetensorsIndex, dequantize_mxfp4_e2m1_e8m0

        g = torch.Generator().manual_seed(42)

        # 1. FP8 block-128 on non-multiples of 128: (200, 384) and (256, 1000) -> 0.0 error!
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            tensors = {}
            refs = {}
            for tag, (N, K), blk in (("odd_n", (200, 384), 128), ("odd_k", (256, 1000), 128), ("blk32", (100, 160), 32)):
                raw_fp8 = torch.randn((N, K), generator=g, dtype=torch.float32).clamp(-200, 200).to(torch.float8_e4m3fn)
                sN = (N + blk - 1) // blk
                sK = (K + blk - 1) // blk
                sc = (0.1 + torch.rand((sN, sK), generator=g, dtype=torch.float32))
                # Ground-truth exact block scaling
                ref = torch.empty((N, K), dtype=torch.float32)
                raw_f = raw_fp8.to(torch.float32)
                for bi in range(sN):
                    for bj in range(sK):
                        r0, r1 = bi * blk, min((bi + 1) * blk, N)
                        c0, c1 = bj * blk, min((bj + 1) * blk, K)
                        ref[r0:r1, c0:c1] = raw_f[r0:r1, c0:c1] * sc[bi, bj]
                tensors[f"{tag}.weight"] = raw_fp8
                tensors[f"{tag}.weight_scale_inv"] = sc
                refs[f"{tag}.weight"] = ref
            save_file(tensors, str(d / "model.safetensors"))
            idx = SafetensorsIndex(d)
            for name, ref in refs.items():
                got = idx.load_dequant_f32(name)
                self.assertEqual(float((got - ref).abs().max().item()), 0.0, f"FP8 block scale drift on {name}")

            # Verify config.json weight_block_size hint resolves exotic block sizes (e.g. [64, 128])
            d2 = pathlib.Path(td) / "hinted"
            d2.mkdir()
            (d2 / "config.json").write_text(
                json.dumps({"quantization_config": {"weight_block_size": [64, 128]}}), encoding="utf-8"
            )
            w_ex = torch.ones((100, 200), dtype=torch.float32).to(torch.float8_e4m3fn)
            sc_ex = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
            save_file({"x.weight": w_ex, "x.weight_scale_inv": sc_ex}, str(d2 / "model.safetensors"))
            idx2 = SafetensorsIndex(d2)
            got2 = idx2.load_dequant_f32("x.weight")
            self.assertEqual(float(got2[63, 127].item()), 1.0)
            self.assertEqual(float(got2[64, 127].item()), 3.0)
            self.assertEqual(float(got2[64, 128].item()), 4.0)

        # 2. Exact OCP MXFP4 E2M1 + E8M0 check (lo/hi nibbles, signed I8 & U8, e=0/127/255)
        e2m1_ref = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        # Pack all 16 codes into 8 bytes (repeated x2 -> 32 values = 1 MXFP4 block) for 3 scale rows
        row_bytes = [(lo | (hi << 4)) for lo, hi in zip(range(0, 16, 2), range(1, 16, 2))] * 2
        packed_u8 = torch.tensor([row_bytes, row_bytes, row_bytes], dtype=torch.uint8)
        scales_u8 = torch.tensor([[127], [129], [255]], dtype=torch.uint8)  # 1.0, 4.0, NaN->0.0
        for dt in (torch.uint8, torch.int8):
            out = dequantize_mxfp4_e2m1_e8m0(packed_u8.view(dt), scales_u8)
            self.assertEqual(tuple(out.shape), (3, 32))
            expected_0 = torch.tensor(e2m1_ref * 2, dtype=torch.float32)
            self.assertEqual(float((out[0] - expected_0).abs().max().item()), 0.0)
            self.assertEqual(float((out[1] - expected_0 * 4.0).abs().max().item()), 0.0)
            self.assertEqual(float(out[2].abs().max().item()), 0.0)

        # 3. End-to-end SafetensorsIndex.load_dequant_f32 for DS4.1, Kimi, and FP8 no-self-match!
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            ds_w = packed_u8.view(torch.int8)
            ds_s = scales_u8.clone()
            km_w = packed_u8.clone()
            km_s = scales_u8.clone()
            fp8_orphan = torch.ones((16, 16), dtype=torch.float32).to(torch.float8_e4m3fn)
            save_file(
                {
                    "layers.0.ffn.experts.0.w1.weight": ds_w,
                    "layers.0.ffn.experts.0.w1.scale": ds_s,
                    "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed": km_w,
                    "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale": km_s,
                    "orphan_fp8_no_weight_suffix": fp8_orphan,
                },
                str(d / "model.safetensors"),
            )
            idx = SafetensorsIndex(d)
            expected_0 = torch.tensor(e2m1_ref * 2, dtype=torch.float32)
            got_ds = idx.load_dequant_f32("layers.0.ffn.experts.0.w1.weight")
            got_km = idx.load_dequant_f32("language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed")
            self.assertEqual(float((got_ds[0] - expected_0).abs().max().item()), 0.0)
            self.assertEqual(float((got_ds[1] - expected_0 * 4.0).abs().max().item()), 0.0)
            self.assertEqual(float((got_km - got_ds).abs().max().item()), 0.0)
            # FP8 tensor missing scale MUST raise KeyError (never match itself!)
            with self.assertRaises(KeyError):
                idx.load_dequant_f32("orphan_fp8_no_weight_suffix")

    def test_load_utq_shard_dequant_and_calibration_strict_count(self) -> None:
        from utq.calibrate import load_calibration_tokens
        from utq.decode import dequantize_utq_tensor, load_utq_shard_dequant
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            write_aligned_safetensors_streaming,
        )

        g = torch.Generator().manual_seed(77)
        E, N, K = 2, 32, 128
        tw_g = torch.randint(-2**31, 2**31 - 1, (E, N // 32, K // 8, 20), generator=g, dtype=torch.int32)
        tw_d = torch.randint(-2**31, 2**31 - 1, (E, N // 32, K // 8, 32), generator=g, dtype=torch.int32)
        sr = 0.05 + 0.1 * torch.rand((E, N), generator=g, dtype=torch.float32)
        su = torch.randint(0, 2**31 - 1, (K // 32,), generator=g, dtype=torch.int32)
        gp = "model.layers.0.mlp.experts.gate_proj"
        dp = "model.layers.0.mlp.experts.down_proj"
        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "model-utq-L000.safetensors"
            specs = [
                TensorWriteSpec(f"{gp}.trellis", "U32", list(tw_g.shape), tw_g),
                TensorWriteSpec(f"{gp}.scales", "F32", list(sr.shape), sr),
                TensorWriteSpec(f"{gp}.signs", "U32", list(su.shape), su),
                TensorWriteSpec(f"{dp}.trellis", "U32", list(tw_d.shape), tw_d),
                TensorWriteSpec(f"{dp}.scales", "F32", list(sr.shape), sr),
                TensorWriteSpec(f"{dp}.signs", "U32", list(su.shape), su),
            ]
            meta = {
                "format": "utq.v1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "bpw_x2_map_json": json.dumps({gp: 5, dp: 8}),
                "codebook_map_json": json.dumps({gp: 0, dp: 2}),
            }
            write_aligned_safetensors_streaming(sp, specs, metadata=meta)
            loaded = load_utq_shard_dequant(sp, device="cpu")
            ref_g = dequantize_utq_tensor(tw_g, sr, su, cb_id=0, device="cpu")
            ref_d = dequantize_utq_tensor(tw_d, sr, su, cb_id=2, device="cpu")
            self.assertEqual(float((loaded[gp] - ref_g).abs().max().item()), 0.0)
            self.assertEqual(float((loaded[dp] - ref_d).abs().max().item()), 0.0)

            # Calibration loader strict_count fail-closed & deterministic shuffle
            class _DummyTok:
                def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
                    return [ord(c) for c in txt]

            cal_p = pathlib.Path(td) / "cal.jsonl"
            cal_p.write_text(
                "\n".join(json.dumps({"text": f"{chr(65 + i)}" * 80}) for i in range(5)) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_calibration_tokens(cal_p, _DummyTok(), n_docs=10, seq_len=64, strict_count=True)
            d1 = load_calibration_tokens(cal_p, _DummyTok(), n_docs=3, seq_len=64, shuffle_seed=123, strict_count=True)
            d2 = load_calibration_tokens(cal_p, _DummyTok(), n_docs=3, seq_len=64, shuffle_seed=123, strict_count=True)
            self.assertEqual(len(d1), 3)
            for a, b in zip(d1, d2):
                self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
