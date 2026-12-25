# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.pv_tuning.compressed_ops` (`RowScaledLinear`, `UTQCompressedLinearFn`, `UTQCompressedMoEFn`)."""
from __future__ import annotations

import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"torch not installed: {exc}") from exc

from utq.pack import default_codebook_for_bpw_x2
from utq.pv_tuning.compressed_ops import (
    RowScaledLinear,
    UTQCompressedLinear,
    UTQCompressedLinearFn,
    UTQCompressedMoEFn,
    default_trellis_dequant_fn,
    eager_row_scaled_linear_reference,
    eager_row_scaled_moe_reference,
    unwrap_all_row_scaled_linears,
    utq_compressed_linear,
    utq_compressed_moe,
    wrap_linear_output_row_scale,
)


def _make_fake_trellis(n_out: int, k_in: int, rate_x2: int = 8, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    gen = torch.Generator().manual_seed(seed)
    n_rt, n_cb, nw = n_out // 32, k_in // 8, 4 * rate_x2
    tr = torch.randint(0, 2**31 - 1, (n_rt, n_cb, nw), generator=gen, dtype=torch.int64).to(torch.int32)
    sc = (0.15 + 0.1 * torch.rand((n_out,), generator=gen, dtype=torch.float32)).contiguous()
    su = torch.randint(0, 2**31 - 1, (k_in // 32,), generator=gen, dtype=torch.int64).to(torch.int32)
    return tr, sc, su, default_codebook_for_bpw_x2(rate_x2)


class TestUtqPvCompressedOps(unittest.TestCase):
    def test_row_scaled_linear_forward_backward_and_w_eff_grad_parity(self) -> None:
        torch.manual_seed(11)
        w = torch.randn(32, 64, dtype=torch.float32) * 0.1
        b = torch.randn(32, dtype=torch.float32) * 0.05
        x_ref = torch.randn(3, 5, 64, dtype=torch.float32, requires_grad=True)
        x_out = x_ref.detach().clone().requires_grad_(True)
        log_s_ref = (torch.randn(32, dtype=torch.float32) * 0.15).requires_grad_(True)

        # Reference eager weight-scaled autograd: W_eff = W * exp(log_s)
        x_ref_w = x_ref.detach().clone().requires_grad_(True)
        w_eff_ref = (w * torch.exp(log_s_ref).unsqueeze(-1)).detach().requires_grad_(True)
        y_ref_w = torch.nn.functional.linear(x_ref_w, w_eff_ref, b)
        y_ref_s = eager_row_scaled_linear_reference(x_ref, w, log_s_ref, b)

        mod = RowScaledLinear(w, b, use_log_scale=True)
        with torch.no_grad():
            mod.log_scale_mult.copy_(log_s_ref.detach())
        mod.enable_grad_capture()
        y_out = mod(x_out)

        self.assertLess((y_out - y_ref_s).abs().max().item(), 1e-5)

        grad_y = torch.randn_like(y_out)
        y_ref_s.backward(grad_y)
        y_out.backward(grad_y)
        y_ref_w.backward(grad_y)

        self.assertLess((x_out.grad - x_ref.grad).abs().max().item(), 1e-5)
        self.assertLess((mod.log_scale_mult.grad - log_s_ref.grad).abs().max().item(), 1e-5)
        self.assertEqual(len(mod.captured_w_eff_grads), 1)
        self.assertLess((mod.captured_w_eff_grads[0] - w_eff_ref.grad).abs().max().item(), 1e-5)

    def test_wrap_and_unwrap_row_scaled_linear_bakes_scales(self) -> None:
        torch.manual_seed(13)
        block = torch.nn.Sequential(torch.nn.Linear(32, 16, bias=False))
        wrapped = wrap_linear_output_row_scale(block, "0", device="cpu", use_log_scale=False)
        with torch.no_grad():
            wrapped.scale_mult.fill_(1.25)
        x = torch.randn(2, 32)
        y_before = block(x)
        unwrap_all_row_scaled_linears(block, leave_scaled=True)
        self.assertIsInstance(block[0], torch.nn.Linear)
        y_after = block(x)
        self.assertLess((y_before - y_after).abs().max().item(), 1e-6)

    def test_compressed_linear_fn_fp32_and_bf16_parity_and_transient_dequant(self) -> None:
        torch.manual_seed(17)
        tr, sc, su, cb_id = _make_fake_trellis(64, 128, rate_x2=8, seed=19)
        dequant_calls = {"n": 0}

        def _counting_dequant(*args, **kwargs):
            dequant_calls["n"] += 1
            return default_trellis_dequant_fn(*args, **kwargs)

        w_base_f32 = default_trellis_dequant_fn(tr, sc, su, cb_id, (64, 128), device="cpu", out_dtype=torch.float32)
        bias = torch.randn(64, dtype=torch.float32) * 0.05
        x_ref = torch.randn(2, 4, 128, dtype=torch.float32, requires_grad=True)
        ls_ref = (torch.randn(64, dtype=torch.float32) * 0.1).requires_grad_(True)
        x_cmp = x_ref.detach().clone().requires_grad_(True)
        ls_cmp = ls_ref.detach().clone().requires_grad_(True)

        y_ref = eager_row_scaled_linear_reference(x_ref, w_base_f32, ls_ref, bias)
        y_cmp = utq_compressed_linear(
            x_cmp, ls_cmp, tr, sc, su, cb_id, (64, 128),
            bias=bias, dequant_fn=_counting_dequant, compute_dtype=torch.float32,
        )
        self.assertEqual(dequant_calls["n"], 1)
        self.assertLess((y_cmp - y_ref).abs().max().item(), 1e-5)

        grad_y = torch.randn_like(y_ref)
        y_ref.backward(grad_y)
        y_cmp.backward(grad_y)
        # Backward re-dequantizes on demand instead of holding W_q across layers.
        self.assertEqual(dequant_calls["n"], 2)
        self.assertLess((x_cmp.grad - x_ref.grad).abs().max().item(), 1e-4)
        self.assertLess((ls_cmp.grad - ls_ref.grad).abs().max().item(), 1e-4)
        self.assertTrue(hasattr(UTQCompressedLinearFn, "apply"))

        # Verify BF16 compute path stays finite and accurate.
        mod = UTQCompressedLinear(tr, sc, su, cb_id, (64, 128), bias=bias, compute_dtype=torch.bfloat16)
        with torch.no_grad():
            mod.log_scale_mult.copy_(ls_ref.detach())
        x_bf16 = x_ref.detach().to(torch.bfloat16).requires_grad_(True)
        y_bf16 = mod(x_bf16)
        self.assertEqual(y_bf16.dtype, torch.bfloat16)
        self.assertLess((y_bf16.float() - y_ref.detach()).abs().max().item(), 2e-2)
        y_bf16.float().sum().backward()
        self.assertTrue(torch.isfinite(x_bf16.grad).all().item())
        self.assertTrue(torch.isfinite(mod.log_scale_mult.grad).all().item())

    def test_compressed_moe_fn_forward_and_backward_parity(self) -> None:
        torch.manual_seed(23)
        n_exp, h_dim, i_dim = 4, 128, 128
        tr_g, s_g, su_g, cb_g = [], [], None, []
        tr_u, s_u, su_u, cb_u = [], [], None, []
        tr_d, s_d, su_d, cb_d = [], [], None, []
        wg_list, wu_list, wd_list = [], [], []
        for e in range(n_exp):
            tg, sg, sug, cbg = _make_fake_trellis(i_dim, h_dim, rate_x2=8, seed=100 + e)
            tu, su, suu, cbu = _make_fake_trellis(i_dim, h_dim, rate_x2=8, seed=200 + e)
            td, sd, sud, cbd = _make_fake_trellis(h_dim, i_dim, rate_x2=8, seed=300 + e)
            tr_g.append(tg)
            s_g.append(sg)
            cb_g.append(cbg)
            tr_u.append(tu)
            s_u.append(su)
            cb_u.append(cbu)
            tr_d.append(td)
            s_d.append(sd)
            cb_d.append(cbd)
            if e == 0:
                su_g, su_u, su_d = sug, suu, sud
            wg_list.append(default_trellis_dequant_fn(tg, sg, su_g, cbg, (i_dim, h_dim), device="cpu", out_dtype=torch.float32))
            wu_list.append(default_trellis_dequant_fn(tu, su, su_u, cbu, (i_dim, h_dim), device="cpu", out_dtype=torch.float32))
            wd_list.append(default_trellis_dequant_fn(td, sd, su_d, cbd, (h_dim, i_dim), device="cpu", out_dtype=torch.float32))

        wg = torch.stack(wg_list, dim=0)
        wu = torch.stack(wu_list, dim=0)
        wd = torch.stack(wd_list, dim=0)

        x_ref = torch.randn(6, h_dim, dtype=torch.float32, requires_grad=True)
        # Leave expert 3 unrouted to test sparse skip handling too!
        top_k_idx = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 0], [1, 0], [0, 1]], dtype=torch.long)
        tw_ref = torch.softmax(torch.randn(6, 2, dtype=torch.float32), dim=-1).requires_grad_(True)
        gls_ref = (torch.randn(n_exp, i_dim) * 0.1).requires_grad_(True)
        uls_ref = (torch.randn(n_exp, i_dim) * 0.1).requires_grad_(True)
        dls_ref = (torch.randn(n_exp, h_dim) * 0.1).requires_grad_(True)

        x_cmp = x_ref.detach().clone().requires_grad_(True)
        tw_cmp = tw_ref.detach().clone().requires_grad_(True)
        gls_cmp = gls_ref.detach().clone().requires_grad_(True)
        uls_cmp = uls_ref.detach().clone().requires_grad_(True)
        dls_cmp = dls_ref.detach().clone().requires_grad_(True)

        y_ref = eager_row_scaled_moe_reference(x_ref, top_k_idx, tw_ref, wg, wu, wd, gls_ref, uls_ref, dls_ref)
        y_cmp = utq_compressed_moe(
            x_cmp, top_k_idx, tw_cmp, gls_cmp, uls_cmp, dls_cmp,
            trellis_gate=tr_g, s_gate=s_g, su_gate=su_g, cb_gate=cb_g,
            trellis_up=tr_u, s_up=s_u, su_up=su_u, cb_up=cb_u,
            trellis_down=tr_d, s_down=s_d, su_down=su_d, cb_down=cb_d,
            orig_shapes=((i_dim, h_dim), (i_dim, h_dim), (h_dim, i_dim)),
            compute_dtype=torch.float32,
        )
        self.assertTrue(hasattr(UTQCompressedMoEFn, "apply"))
        self.assertLess((y_cmp - y_ref).abs().max().item(), 1e-5)

        grad_y = torch.randn_like(y_ref)
        y_ref.backward(grad_y)
        y_cmp.backward(grad_y)

        self.assertLess((x_cmp.grad - x_ref.grad).abs().max().item(), 1e-4)
        self.assertLess((tw_cmp.grad - tw_ref.grad).abs().max().item(), 1e-4)
        self.assertLess((gls_cmp.grad - gls_ref.grad).abs().max().item(), 1e-4)
        self.assertLess((uls_cmp.grad - uls_ref.grad).abs().max().item(), 1e-4)
        self.assertLess((dls_cmp.grad - dls_ref.grad).abs().max().item(), 1e-4)
        # Unrouted expert 3 must have exact zero grad.
        self.assertEqual(gls_cmp.grad[3].abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
