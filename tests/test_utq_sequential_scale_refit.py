# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `QepHyperparams.scale_refit_mode` (`cross_gram`, `target_h`, `ref_h`)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest
from typing import Any

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq.sequential import (  # noqa: E402
    VALID_SCALE_REFIT_MODES,
    QepHyperparams,
    compute_cross_gram_scale_beta,
    compute_qep_target,
    encode_weight_qep,
    format_seq_hessian_fingerprint,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _MockEncoder:
    """Deterministic unit-scale mock Viterbi encoder for CPU unit tests."""

    torch_device = "cpu"

    def pack_su_device(self, su_dev: Any) -> Any:
        import torch

        bits = (su_dev.to(torch.float32) < 0).to(torch.int64).reshape(-1, 32)
        shifts = torch.arange(32, dtype=torch.int64, device=su_dev.device)
        return (bits << shifts).sum(dim=-1).to(torch.int32)

    def quantize_device_ldlq(
        self, w_unit: Any, d_L: Any, shared_H: bool, d_lut_pos: Any, cid: int, rate_x2: int, **kw: Any
    ):
        import torch

        ec, pad_n, pad_k = w_unit.shape
        wq = torch.where(w_unit >= 0, torch.full_like(w_unit, 0.75), torch.full_like(w_unit, -0.75))
        words = torch.zeros((ec, pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=torch.int32, device=w_unit.device)
        return wq, words, ec * pad_n, 0


class TestUtqSequentialScaleRefit(unittest.TestCase):
    def test_valid_modes_and_fingerprint_differentiation(self) -> None:
        self.assertEqual(VALID_SCALE_REFIT_MODES, frozenset({"cross_gram", "target_h", "ref_h"}))
        for mode in ("cross_gram", "target_h", "ref_h"):
            self.assertEqual(QepHyperparams(scale_refit_mode=mode).scale_refit_mode, mode)
        with self.assertRaises(ValueError):
            QepHyperparams(scale_refit_mode="invalid_mode")

        fps = {
            format_seq_hessian_fingerprint(
                "cal:sr", hyperparams=QepHyperparams(scale_refit_mode=m), mode="sequential"
            )
            for m in ("cross_gram", "target_h", "ref_h")
        }
        self.assertEqual(len(fps), 3)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_ref_h_target_h_and_mse_guard(self) -> None:
        import torch
        from utq.encode.math_ops import make_rademacher_su, quantize_weight_utq

        torch.manual_seed(31)
        enc = _MockEncoder()
        w_dense = torch.randn(20, 128, dtype=torch.float32)
        x_d = torch.randn(64, 128, dtype=torch.float64)
        h_d = (x_d.T @ x_d) / 64.0
        noise = torch.randn(64, 128, dtype=torch.float64) * 0.15
        c_d = -0.10 * h_d + (noise.T @ x_d) / 64.0
        su = make_rademacher_su(128, seed=29, device=torch.device("cpu"))

        q_leg, _ = encode_weight_qep(enc, w_dense, h_d, c_d, su, rate_x2=8, cb_id=2, legacy_parity=True)
        q_cg0, _ = encode_weight_qep(
            enc, w_dense, h_d, c_d, su, rate_x2=8, cb_id=2,
            hyperparams=QepHyperparams(alpha=0.0, scale_refit_mode="cross_gram"),
        )
        q_rh0, _ = encode_weight_qep(
            enc, w_dense, h_d, c_d, su, rate_x2=8, cb_id=2,
            hyperparams=QepHyperparams(alpha=0.0, scale_refit_mode="ref_h"),
        )
        self.assertTrue(torch.equal(q_rh0.trellis_i32, q_leg.trellis_i32))
        self.assertTrue(torch.allclose(q_rh0.s_row_eff_f32, q_leg.s_row_eff_f32, atol=1e-4, rtol=1e-4))
        self.assertLess(
            float(q_cg0.s_row_eff_f32[:20].mean().item()),
            float(q_rh0.s_row_eff_f32[:20].mean().item()) * 0.95,
        )

        q_cg, _ = encode_weight_qep(
            enc, w_dense, h_d, c_d, su, rate_x2=8, cb_id=2,
            hyperparams=QepHyperparams(alpha=0.5, scale_refit_mode="cross_gram"),
        )
        q_rh, _ = encode_weight_qep(
            enc, w_dense, h_d, c_d, su, rate_x2=8, cb_id=2,
            hyperparams=QepHyperparams(alpha=0.5, scale_refit_mode="ref_h"),
        )
        ref_norm = float(w_dense.norm().item())
        self.assertGreater(
            float(q_rh.Wq_orig.norm().item()) / ref_norm,
            float(q_cg.Wq_orig.norm().item()) / ref_norm,
        )
        self.assertEqual(float(q_rh.s_row_eff_f32[20:].abs().max().item()), 0.0)

        hp_th = QepHyperparams(alpha=0.5, scale_refit_mode="target_h")
        w_tgt, _, _ = compute_qep_target(
            w_dense, h_d, c_d, alpha=0.5, lambda_rel=hp_th.lambda_rel, n0=hp_th.n0,
            max_step_rel=hp_th.max_step_rel, scale_n0_with_k=True,
        )
        q_th_ref = quantize_weight_utq(enc, w_tgt, h_d, su, rate_x2=8, cb_id=2, return_wq=True, scale_refit=True)
        q_th, m_th = encode_weight_qep(enc, w_dense, h_d, c_d, su, rate_x2=8, cb_id=2, hyperparams=hp_th)
        self.assertTrue(torch.equal(q_th.trellis_i32, q_th_ref.trellis_i32))
        self.assertTrue(torch.equal(q_th.s_row_eff_f32, q_th_ref.s_row_eff_f32))
        self.assertEqual(m_th["scale_beta_clip_rate"], 0.0)

        dummy_act = torch.ones((4, 20), dtype=torch.float32)
        for bad_mode in ("ref_h", "target_h"):
            with self.assertRaises(ValueError):
                encode_weight_qep(
                    enc, w_dense, h_d, c_d, su, rate_x2=8, cb_id=2,
                    hyperparams=QepHyperparams(post_act_up_refit=True, scale_refit_mode=bad_mode),
                    post_act_clean=dummy_act, post_act_quant=dummy_act,
                )

        h_ill = torch.diag(torch.tensor([1e4, 1.0, 1.0, 1.0], dtype=torch.float64))
        w_r = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
        w_q = torch.tensor([[0.6, 1.0, 0.0, 0.0], [0.99, 1.0, 0.0, 0.0]], dtype=torch.float64)
        beta_no_guard, _, _, _ = compute_cross_gram_scale_beta(w_r, w_q, h_ill, None, scale_shrink_n0=0.0)
        beta_guarded, _, _, _ = compute_cross_gram_scale_beta(
            w_r, w_q, h_ill, None, scale_shrink_n0=0.0, max_mse_ratio=1.5
        )
        self.assertGreater(float(beta_no_guard[0].item()), 1.5)
        self.assertAlmostEqual(float(beta_guarded[0].item()), 1.0, places=6)
        self.assertGreater(float(beta_guarded[1].item()), 1.005)
        with self.assertRaises(ValueError):
            compute_cross_gram_scale_beta(w_r, w_q, h_ill, None, max_mse_ratio=0.9)


if __name__ == "__main__":
    unittest.main()
