# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.encode.weighting` and `row_swt` pass-through in `utq.encode.math_ops`."""
from __future__ import annotations

import importlib.util
import unittest

from utq.encode.weighting import antithetic_interleave_order

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestUtqWeightingStdlib(unittest.TestCase):
    def test_antithetic_interleave_pairing_and_bijection(self) -> None:
        scores = [10.0, 1.0, 100.0, 2.0, 50.0, 5.0, 20.0, 0.5]
        perm = antithetic_interleave_order(scores)
        self.assertEqual(sorted(perm), list(range(len(scores))))
        # Adjacent pairs match rank i with rank N-1-i: (100, 0.5), (50, 1.0), (20, 2.0), (10, 5.0)
        ordered_vals = [scores[i] for i in perm]
        self.assertEqual(ordered_vals, [100.0, 0.5, 50.0, 1.0, 20.0, 2.0, 10.0, 5.0])

    def test_antithetic_interleave_odd_and_tiny(self) -> None:
        self.assertEqual(antithetic_interleave_order([]), [])
        self.assertEqual(antithetic_interleave_order([3.0]), [0])
        self.assertEqual(antithetic_interleave_order([1.0, 2.0, 3.0]), [2, 0, 1])

    def test_antithetic_interleave_strictly_block_local_no_block0_outlier_concentration(self) -> None:
        # 8 Hadamard blocks of 128 channels (1024 total); place 64 massive outliers exclusively in blocks 1..7.
        n_blocks = 8
        blk = 128
        scores = [1.0] * (n_blocks * blk)
        for b in range(1, n_blocks):
            for j in range(9):
                scores[b * blk + j * 13] = 1e6
        perm = antithetic_interleave_order(scores)
        self.assertEqual(sorted(perm), list(range(len(scores))))

        # Every 128-channel Hadamard block keeps its exact original channel set and exact energy sum/max.
        for b in range(n_blocks):
            lo, hi = b * blk, (b + 1) * blk
            self.assertEqual(set(perm[lo:hi]), set(range(lo, hi)))
            orig_sum = sum(scores[lo:hi])
            perm_sum = sum(scores[i] for i in perm[lo:hi])
            self.assertAlmostEqual(perm_sum, orig_sum, places=6)
            self.assertEqual(max(scores[i] for i in perm[lo:hi]), max(scores[lo:hi]))

        # Block 0 had zero outliers before -> MUST still have zero outliers and 1.0x energy after!
        self.assertEqual(max(scores[i] for i in perm[:blk]), 1.0)
        self.assertAlmostEqual(sum(scores[i] for i in perm[:blk]), float(blk), places=6)

        # Within a 128-block containing 4 outliers, each 32-row tile receives 1 outlier (never clustered in tile 0).
        block1_tiles = [perm[blk + t * 32 : blk + (t + 1) * 32] for t in range(4)]
        counts = [sum(1 for i in tile if scores[i] > 1e5) for tile in block1_tiles]
        self.assertEqual(max(counts) - min(counts), 1)  # 9 outliers across 4 tiles -> [3, 2, 2, 2]

        # Cross-block / non-divisor block_size values are rejected fail-closed.
        for bad_bs in (0, -32, 48, 100, 256, 1024):
            with self.assertRaises(ValueError):
                antithetic_interleave_order(scores, block_size=bad_bs)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestUtqWeightingTorch(unittest.TestCase):
    def test_antithetic_mlp_permutation_exact_output_invariance(self) -> None:
        import torch
        import torch.nn.functional as F
        from utq.encode.weighting import apply_antithetic_mlp_permutation

        torch.manual_seed(7)
        B, H, inter = 4, 64, 96
        x = torch.randn(B, H, dtype=torch.float64)
        wg = torch.randn(inter, H, dtype=torch.float64)
        wu = torch.randn(inter, H, dtype=torch.float64)
        wd = torch.randn(H, inter, dtype=torch.float64)
        A = torch.randn(inter, inter, dtype=torch.float64)
        h_dn = A.T @ A

        wg_p, wu_p, wd_p, h_dn_p, imp_p, perm = apply_antithetic_mlp_permutation(wg, wu, wd, h_dn)
        self.assertEqual(sorted(perm), list(range(inter)))
        y_ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
        y_perm = (F.silu(x @ wg_p.T) * (x @ wu_p.T)) @ wd_p.T
        self.assertLess(float((y_ref - y_perm).abs().max().item()), 1e-11)
        # Verify H_down quadratic form invariance: v^T H_down v == v_p^T H_down_p v_p
        v = torch.randn(inter, dtype=torch.float64)
        idx = torch.tensor(perm, dtype=torch.long)
        vp = v.index_select(0, idx)
        self.assertAlmostEqual(float((v @ h_dn @ v).item()), float((vp @ h_dn_p @ vp).item()), places=9)
        self.assertEqual(tuple(imp_p.shape), (inter,))

    def test_antithetic_mlp_permutation_preserves_h_down_block_energy(self) -> None:
        import torch
        from utq.encode.weighting import apply_antithetic_mlp_permutation

        torch.manual_seed(19)
        H, inter = 64, 512  # 4 Hadamard blocks of 128
        wg = torch.randn(inter, H, dtype=torch.float64)
        wu = torch.randn(inter, H, dtype=torch.float64)
        wd = torch.randn(H, inter, dtype=torch.float64)
        diag = torch.ones(inter, dtype=torch.float64)
        # Put 32 massive-activation Hessian spikes in blocks 1..3 (none in block 0)
        for b in (1, 2, 3):
            diag[b * 128 : b * 128 + 16] = 1e5
        h_dn = torch.diag(diag)

        _wg_p, _wu_p, _wd_p, h_dn_p, _imp_p, perm = apply_antithetic_mlp_permutation(wg, wu, wd, h_dn)
        assert h_dn_p is not None
        for b in range(4):
            sl = slice(b * 128, (b + 1) * 128)
            self.assertEqual(set(perm[sl]), set(range(b * 128, (b + 1) * 128)))
            self.assertAlmostEqual(
                float(h_dn_p[sl, sl].diagonal().sum().item()),
                float(h_dn[sl, sl].diagonal().sum().item()),
                places=6,
            )
            self.assertAlmostEqual(
                float(h_dn_p[sl, sl].diagonal().max().item()),
                float(h_dn[sl, sl].diagonal().max().item()),
                places=6,
            )
        # Block 0 Hessian energy remains strictly 1.0x (zero outlier bleed from blocks 1..3)
        self.assertAlmostEqual(float(h_dn_p[:128, :128].diagonal().max().item()), 1.0, places=6)

    def test_compute_unit_row_swt_clamping_and_pad_zeroing(self) -> None:
        import torch
        from utq.encode.weighting import compute_unit_row_swt

        imp = torch.tensor([1e-8, 1.0, 10.0, 1e6] * 10, dtype=torch.float64)
        rms = torch.full((40,), 0.25, dtype=torch.float32)
        swt = compute_unit_row_swt(imp, rms, pad_rows=64, floor_ratio=1e-4, clamp_lo=0.05, clamp_hi=20.0)
        self.assertEqual(tuple(swt.shape), (64,))
        self.assertGreaterEqual(float(swt[:40].min().item()), 0.05 - 1e-6)
        self.assertLessEqual(float(swt[:40].max().item()), 20.0 + 1e-6)
        # Tail padding rows receive exact 0.0 weight to donate trellis budget to real rows
        self.assertEqual(float(swt[40:].abs().sum().item()), 0.0)

    def test_quantize_weight_utq_forwards_row_swt_and_rejects_nan(self) -> None:
        import torch
        from utq.encode.math_ops import make_rademacher_su, quantize_weight_utq

        seen: list[object] = []

        class _StubEnc:
            torch_device = "cpu"

            def quantize_device_ldlq(self, w_unit, d_L, shared_H, d_lut_pos, cid, rate_x2, **kw):
                seen.append(kw.get("row_swt"))
                E, N, K = w_unit.shape
                words = torch.zeros((E, N // 32, K // 8, 4 * rate_x2), dtype=torch.int32)
                return torch.zeros_like(w_unit), words, 1, 0

            def pack_su_device(self, su):
                return torch.zeros((su.shape[-1] // 32,), dtype=torch.int32)

        enc = _StubEnc()
        W = torch.randn(48, 128, dtype=torch.float32)
        su = make_rademacher_su(128, seed=1, device="cpu")
        quantize_weight_utq(enc, W, None, su, rate_x2=6)
        self.assertEqual(seen[-1], None)

        swt = torch.linspace(0.5, 2.0, 48, dtype=torch.float32)
        quantize_weight_utq(enc, W, None, su, rate_x2=6, row_chunk=32, row_swt=swt)
        self.assertEqual(len(seen), 3)
        self.assertEqual(tuple(seen[1].shape), (1, 32))
        self.assertEqual(tuple(seen[2].shape), (1, 32))
        self.assertEqual(float(seen[2][0, 16:].abs().sum().item()), 0.0)

        bad_swt = swt.clone()
        bad_swt[3] = float("nan")
        with self.assertRaises(ValueError):
            quantize_weight_utq(enc, W, None, su, rate_x2=6, row_swt=bad_swt)

        zero_valid = swt.clone()
        zero_valid[0] = 0.0
        with self.assertRaises(ValueError):
            quantize_weight_utq(enc, W, None, su, rate_x2=6, row_swt=zero_valid)

        # Padded tail rows may carry 0.0 weight to donate trellis budget to valid rows
        padded_ok = torch.cat([swt, torch.zeros(16, dtype=torch.float32)], dim=0)
        quantize_weight_utq(enc, W, None, su, rate_x2=6, row_swt=padded_ok)


if __name__ == "__main__":
    unittest.main()
