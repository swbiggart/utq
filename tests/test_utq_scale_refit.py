# SPDX-License-Identifier: Apache-2.0
"""Unit tests for post-Viterbi closed-form FP64 Hessian row-scale refitting (`UTQ_SCALE_REFIT`)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

UTQ_PY = Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._core.env import temporary_env  # noqa: E402
from utq.encode.cuda import get_encoder_source_tag  # noqa: E402


class _MockEncoder:
    """Deterministic unit-scale mock Viterbi encoder returning rounded 1-bit signs."""

    torch_device = "cpu"

    def pack_su_device(self, su_dev):
        import torch

        return torch.zeros((int(su_dev.numel()) // 32,), dtype=torch.int32, device=su_dev.device)

    def quantize_device_ldlq(self, w_unit, d_L, shared_H, d_lut_pos, cid, rate_x2, **kwargs):
        import torch

        ec, pad_n, pad_k = w_unit.shape
        # Deliberately quantized unit weights whose optimal H-weighted scale differs from row RMS
        wq = torch.where(w_unit >= 0, torch.full_like(w_unit, 0.8), torch.full_like(w_unit, -0.8))
        words = torch.zeros((ec, pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=torch.int32, device=w_unit.device)
        return wq, words, ec * pad_n, 0


class TestUtqScaleRefit(unittest.TestCase):
    def test_encoder_tag_binds_scale_refit_toggle(self) -> None:
        with temporary_env({"UTQ_SCALE_REFIT": "1"}):
            t_on = get_encoder_source_tag()
        with temporary_env({"UTQ_SCALE_REFIT": "0"}):
            t_off = get_encoder_source_tag()
        self.assertNotEqual(t_on, t_off)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires torch")
    def test_fp64_scale_refit_monotonically_cuts_herr_and_respects_kill_switch(self) -> None:
        import torch
        from utq.encode.math_ops import make_rademacher_su, quantize_weight_utq

        torch.manual_seed(0)
        n_rows, k_cols = 32, 128
        w = torch.randn(n_rows, k_cols, dtype=torch.float32) * 0.5
        # Ill-conditioned PSD Hessian so optimal H-weighted s* != unweighted RMS
        diag = torch.linspace(0.05, 50.0, k_cols, dtype=torch.float64)
        h_mat = torch.diag(diag)
        su = make_rademacher_su(k_cols, seed=7, device=torch.device("cpu"))
        enc = _MockEncoder()

        with temporary_env({"UTQ_SCALE_REFIT": "0"}):
            r_off = quantize_weight_utq(enc, w, h_mat, su, rate_x2=8, cb_id=2, return_wq=True)
        with temporary_env({"UTQ_SCALE_REFIT": "1"}):
            r_on = quantize_weight_utq(enc, w, h_mat, su, rate_x2=8, cb_id=2, return_wq=True)

        self.assertTrue(torch.isfinite(r_on.s_row_eff_f32).all())
        self.assertTrue((r_on.s_row_eff_f32 > 0).all())
        self.assertLess(r_on.h_err_pct, r_off.h_err_pct)
        self.assertFalse(torch.allclose(r_on.s_row_eff_f32, r_off.s_row_eff_f32))

        # Degenerate zero Hessian safely falls back to finite row_rms without NaN/Inf
        h_zero = torch.zeros((k_cols, k_cols), dtype=torch.float64)
        with temporary_env({"UTQ_SCALE_REFIT": "1"}):
            r_zero = quantize_weight_utq(enc, w, h_zero, su, rate_x2=8, cb_id=2, return_wq=False)
        self.assertTrue(torch.isfinite(r_zero.s_row_eff_f32).all())
        self.assertTrue(torch.allclose(r_zero.s_row_eff_f32, r_off.s_row_eff_f32))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires torch")
    def test_fp64_scale_refit_guards_rank1_and_nearly_singular_hessians(self) -> None:
        import torch
        from utq.encode.math_ops import make_rademacher_su, quantize_weight_utq

        torch.manual_seed(13)
        n_rows, k_cols = 64, 128
        w = torch.randn(n_rows, k_cols, dtype=torch.float32) * 0.4
        v = torch.randn(k_cols, 1, dtype=torch.float64)
        h_rank1 = v @ v.T
        h_near_sing = h_rank1 + 1e-11 * torch.eye(k_cols, dtype=torch.float64)
        su = make_rademacher_su(k_cols, seed=9, device=torch.device("cpu"))
        enc = _MockEncoder()

        for label, h_bad in (("rank1", h_rank1), ("near_singular", h_near_sing)):
            with self.subTest(label=label):
                with temporary_env({"UTQ_SCALE_REFIT": "0"}):
                    r_off = quantize_weight_utq(enc, w, h_bad, su, rate_x2=8, cb_id=2, return_wq=False)
                with temporary_env({"UTQ_SCALE_REFIT": "1"}):
                    r_on = quantize_weight_utq(enc, w, h_bad, su, rate_x2=8, cb_id=2, return_wq=False)
                self.assertTrue(torch.isfinite(r_on.s_row_eff_f32).all())
                self.assertTrue((r_on.s_row_eff_f32 > 0).all())
                ratio = r_on.s_row_eff_f32 / r_off.s_row_eff_f32
                self.assertLessEqual(float(ratio.max().item()), 2.001)
                self.assertGreaterEqual(float(ratio.min().item()), 0.499)
                self.assertGreaterEqual(r_on.snr_db, r_off.snr_db - 1.8)


if __name__ == "__main__":
    unittest.main()
