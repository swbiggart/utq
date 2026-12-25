# SPDX-License-Identifier: Apache-2.0
"""Tests for early-stop subblock capture and MPS FP64 two-step conversions in `utq.sequential`."""
from __future__ import annotations

import pathlib
import sys
import unittest
from typing import Any

_UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(_UTQ_PY) not in sys.path:
    sys.path.insert(0, str(_UTQ_PY))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
    HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
except ImportError:
    HAS_TORCH = False
    HAS_MPS = False


if HAS_TORCH:
    class _StubStackedExperts(nn.Module):
        def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.hidden_dim = hidden_dim
            self.intermediate_dim = inter_dim
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_dim, hidden_dim) * 0.05)
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, inter_dim) * 0.05)
            self.calls = 0

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            self.calls += 1
            out = torch.zeros_like(hidden_states)
            for e_i in range(self.num_experts):
                kp, ti = torch.where(top_k_index.T == e_i)
                if ti.numel() == 0:
                    continue
                g, u = F.linear(hidden_states[ti], self.gate_up_proj[e_i]).chunk(2, dim=-1)
                h = F.linear(F.silu(g) * u, self.down_proj[e_i]) * top_k_weights[ti, kp, None]
                out.index_add_(0, ti, h.to(out.dtype))
            return out

    class _StubMoeLayer(nn.Module):
        def __init__(self, num_experts: int = 4, hidden_dim: int = 8, inter_dim: int = 4, top_k: int = 2) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.mlp = nn.Module()
            self.mlp.top_k = top_k
            self.mlp.gate = nn.Linear(hidden_dim, num_experts, bias=False)
            self.mlp.shared_expert = nn.Module()
            self.mlp.shared_expert.gate_proj = nn.Linear(hidden_dim, inter_dim, bias=False)
            self.mlp.shared_expert.up_proj = nn.Linear(hidden_dim, inter_dim, bias=False)
            self.mlp.shared_expert.down_proj = nn.Linear(inter_dim, hidden_dim, bias=False)
            self.mlp.experts = _StubStackedExperts(num_experts, hidden_dim, inter_dim)
            self.top_k = top_k

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            q = self.self_attn.q_proj(hidden_states)
            x = hidden_states + self.self_attn.o_proj(q)
            b, s, h = x.shape
            x2 = x.reshape(-1, h)
            sh = self.mlp.shared_expert.down_proj(
                F.silu(self.mlp.shared_expert.gate_proj(x2)) * self.mlp.shared_expert.up_proj(x2)
            )
            probs = torch.softmax(self.mlp.gate(x2).float(), dim=-1)
            wt, idx = torch.topk(probs, k=self.top_k, dim=-1)
            ex = self.mlp.experts(x2, idx, wt.to(x2.dtype))
            return x + (ex + sh).reshape(b, s, h)

    class _StubModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.layers = nn.ModuleList([_StubMoeLayer()])

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            return self.layers[0](self.emb(input_ids))


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestUtqSequentialFastpath(unittest.TestCase):
    def test_early_stop_matches_full_passes_bit_exact_and_cuts_moe_calls(self) -> None:
        from utq.sequential.config import SequentialConfig
        from utq.sequential.dual_stream import run_dual_stream_layers, run_ordered_layer_subblocks
        from utq.sequential.hooks import (
            capture_linear_and_moe_pass,
            capture_stage_linear_inputs,
            discover_sequential_layer_targets,
        )

        def _run(use_early_stop: bool) -> tuple[int, dict[str, Any]]:
            torch.manual_seed(123)
            model = _StubModel()
            docs = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[5, 6, 7, 8]])]
            out: dict[str, Any] = {}

            def _on_layer(ctx: Any) -> dict[str, Any]:
                targets = discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx)
                if use_early_stop:
                    run_ordered_layer_subblocks(
                        ctx,
                        targets,
                        on_attn_in=lambda c, q: (
                            out.update({"c_ai": c, "q_ai": q})
                            or {"self_attn.q_proj": ctx.layer_mod.self_attn.q_proj.weight.detach() * 0.9}
                        ),
                        on_attn_out=lambda c, q: (
                            out.update({"c_ao": c, "q_ao": q})
                            or {"self_attn.o_proj": ctx.layer_mod.self_attn.o_proj.weight.detach() * 0.85}
                        ),
                        on_mlp_in=lambda c, q, cm, qm: (
                            out.update({"c_mi": c, "q_mi": q, "c_moe": cm, "q_moe": qm})
                            or {"mlp.shared_expert.gate_proj": ctx.layer_mod.mlp.shared_expert.gate_proj.weight.detach() * 0.8}
                        ),
                        on_mlp_out=lambda c, q, _cm, _qm: (
                            out.update({"c_mo": c, "q_mo": q}) or {}
                        ),
                        apply_int8_aux_in_student=False,
                        top_k=2,
                        advance_streams=True,
                    )
                else:
                    c_ai = capture_stage_linear_inputs(targets.attn_in_linears, ctx.run_clean_pass, early_stop=False)
                    q_ai = capture_stage_linear_inputs(targets.attn_in_linears, ctx.run_student_pass, early_stop=False)
                    out.update({"c_ai": c_ai, "q_ai": q_ai})
                    ctx.stage_student_weights({"self_attn.q_proj": ctx.layer_mod.self_attn.q_proj.weight.detach() * 0.9})
                    c_ao = capture_stage_linear_inputs(targets.attn_out_linears, ctx.run_clean_pass, early_stop=False)
                    q_ao = capture_stage_linear_inputs(targets.attn_out_linears, ctx.run_student_pass, early_stop=False)
                    out.update({"c_ao": c_ao, "q_ao": q_ao})
                    ctx.stage_student_weights({"self_attn.o_proj": ctx.layer_mod.self_attn.o_proj.weight.detach() * 0.85})
                    c_mlp, c_moe = capture_linear_and_moe_pass(
                        (*targets.mlp_in_linears, *targets.mlp_out_linears), targets.moe_spec,
                        ctx.advance_clean_inplace, top_k=2, early_stop=False,
                    )
                    q_mi, q_moe = capture_linear_and_moe_pass(
                        targets.mlp_in_linears, targets.moe_spec, ctx.run_student_pass, top_k=2, early_stop=False
                    )
                    mi_keys = {t.hessian_key for t in targets.mlp_in_linears}
                    mo_keys = {t.hessian_key for t in targets.mlp_out_linears}
                    out.update({
                        "c_mi": {k: v for k, v in c_mlp.items() if k in mi_keys},
                        "c_mo": {k: v for k, v in c_mlp.items() if k in mo_keys},
                        "q_mi": q_mi, "c_moe": c_moe, "q_moe": q_moe,
                    })
                    ctx.stage_student_weights(
                        {"mlp.shared_expert.gate_proj": ctx.layer_mod.mlp.shared_expert.gate_proj.weight.detach() * 0.8}
                    )
                    out["q_mo"] = capture_stage_linear_inputs(
                        targets.mlp_out_linears, ctx.run_student_pass, early_stop=False
                    )
                    ctx.advance_streams_inplace()
                out["clean_out"] = [d.clean_hidden_cpu.clone() for d in ctx.docs]
                out["quant_out"] = [d.quant_hidden_cpu.clone() for d in ctx.docs]
                return {"ok": True}

            run_dual_stream_layers(
                model=model,
                layers_mod=model.layers,
                layer_pfx="layers",
                cal_docs=docs,
                device=torch.device("cpu"),
                on_layer=_on_layer,
                config=SequentialConfig(apply_int8_aux_in_student=False, forward_batch_size=2),
            )
            return model.layers[0].mlp.experts.calls, out

        calls_fast, r_fast = _run(True)
        calls_ref, r_ref = _run(False)

        self.assertEqual(calls_fast, 2)
        self.assertEqual(calls_ref, 8)
        for key in ("c_ai", "q_ai", "c_ao", "q_ao", "c_mi", "q_mi", "c_mo", "q_mo"):
            self.assertEqual(set(r_fast[key].keys()), set(r_ref[key].keys()))
            for hk in r_fast[key]:
                self.assertEqual(len(r_fast[key][hk]), len(r_ref[key][hk]))
                for a, b in zip(r_fast[key][hk], r_ref[key][hk]):
                    self.assertTrue(torch.equal(a, b), f"Mismatch in {key}[{hk}]")
        for mkey in ("c_moe", "q_moe"):
            self.assertEqual(len(r_fast[mkey]), len(r_ref[mkey]))
            for a, b in zip(r_fast[mkey], r_ref[mkey]):
                self.assertTrue(torch.equal(a.hidden_2d, b.hidden_2d))
                self.assertTrue(torch.equal(a.top_k_idx, b.top_k_idx))
                self.assertTrue(torch.equal(a.top_k_weights, b.top_k_weights))
        for okey in ("clean_out", "quant_out"):
            for a, b in zip(r_fast[okey], r_ref[okey]):
                self.assertTrue(torch.equal(a, b), f"Mismatch in {okey}")

    def test_early_stop_rejects_inplace_advance(self) -> None:
        from utq.sequential.config import SequentialConfig
        from utq.sequential.dual_stream import run_dual_stream_layers
        from utq.sequential.hooks import capture_stage_linear_inputs, discover_sequential_layer_targets

        model = _StubModel()

        def _on_layer(ctx: Any) -> dict[str, Any]:
            targets = discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx)
            with self.assertRaises(RuntimeError):
                capture_stage_linear_inputs(targets.attn_in_linears, ctx.advance_clean_inplace, early_stop=True)
            return {"ok": True}

        run_dual_stream_layers(
            model=model,
            layers_mod=model.layers,
            layer_pfx="layers",
            cal_docs=[torch.tensor([[1, 2, 3]])],
            device=torch.device("cpu"),
            on_layer=_on_layer,
            config=SequentialConfig(apply_int8_aux_in_student=False),
        )

    @unittest.skipUnless(HAS_MPS, "requires Apple Silicon MPS")
    def test_mps_fp64_two_step_helpers(self) -> None:
        from utq.sequential.accumulators import DenseDualGramAccumulator, compute_routing_diagnostics
        from utq.sequential.gram_free import (
            accumulate_gram_free_linear_scales,
            accumulate_gram_free_moe_scales,
            compute_weight_row_norm2,
        )
        from utq.sequential.qep_math import (
            compute_cross_gram_scale_beta,
            compute_gram_free_scale_beta,
            compute_qep_target,
            normalize_and_shrink_gram_and_cross,
        )

        torch.manual_seed(7)
        dev = torch.device("mps")
        w = (torch.randn(16, 32) * 0.05).to(dev)
        wq = w * 0.98
        xc = torch.randn(12, 32, device=dev)
        xq = xc + 0.05 * torch.randn(12, 32, device=dev)

        acc = DenseDualGramAccumulator(32, device=dev, compute_device=dev)
        acc.update(xc, xq)
        h_n, c_n = normalize_and_shrink_gram_and_cross(acc.H_raw, acc.C_raw, acc.n_tokens, shrink_alpha=10.0)
        w_t, step_rel, _ = compute_qep_target(w, h_n, c_n, alpha=0.25, lambda_rel=0.05, solve_device=dev)
        self.assertEqual(w_t.device.type, "mps")
        self.assertGreater(step_rel, 0.0)
        beta_cg, *_ = compute_cross_gram_scale_beta(w, wq, h_n, None, solve_device=dev, max_mse_ratio=1.5)
        self.assertEqual(beta_cg.device.type, "mps")

        a_n, b_d, n_tok, x_en = accumulate_gram_free_linear_scales([(xc, xq)], w, wq, compute_device=dev, return_energy=True)
        wn2 = compute_weight_row_norm2(wq)
        beta_gf, *_ = compute_gram_free_scale_beta(a_n, b_d, weight_norm2=wn2, mean_diag_h=x_en, hits=n_tok)
        self.assertEqual(tuple(beta_gf.shape), (16,))

        wm = (torch.randn(2, 8, 32) * 0.05).to(dev)
        idx = torch.randint(0, 2, (12, 1), device=dev)
        wt = torch.ones(12, 1, device=dev)
        am, bm, hm = accumulate_gram_free_moe_scales([(xc, xq, idx)], wm, wm * 0.99, role="gate", compute_device=dev)
        self.assertEqual(tuple(am.shape), (2, 8))
        self.assertEqual(tuple(bm.shape), (2, 8))
        self.assertEqual(float(hm.sum().item()), 12.0)

        rdiag = compute_routing_diagnostics(idx, wt, idx, wt, num_experts=2)
        self.assertEqual(rdiag["token_route_change_rate"], 0.0)

    @unittest.skipUnless(HAS_MPS, "requires Apple Silicon MPS")
    def test_mps_storage_span_distinct_buffers_and_views(self) -> None:
        from utq.sequential.engine import _tensor_storage_span, transactional_weight_swap
        from utq.sequential.qep_math import _buffers_overlap

        dev = torch.device("mps")
        a = torch.randn(64, 64, device=dev, dtype=torch.bfloat16)
        b = a.clone()
        self.assertFalse(_buffers_overlap(a, b))
        self.assertTrue(_buffers_overlap(a, a[10:20, :]))
        self.assertFalse(_buffers_overlap(a[10:20, :], a[30:40, :]))
        sp_a, sp_b = _tensor_storage_span(a), _tensor_storage_span(b)
        assert sp_a is not None and sp_b is not None
        self.assertNotEqual(sp_a[1], sp_b[1])

        mod = nn.Module()
        mod.p1 = nn.Parameter(torch.randn(64, 64, device=dev, dtype=torch.bfloat16))
        mod.p2 = nn.Parameter(torch.randn(64, 64, device=dev, dtype=torch.bfloat16))
        with transactional_weight_swap(mod, {"p1": mod.p1.detach() * 0.5, "p2": mod.p2.detach() * 0.25}):
            pass

    def test_gram_free_ref_h_uses_student_input_and_reject_rate(self) -> None:
        from utq.sequential.gram_free import (
            accumulate_gram_free_linear_scales,
            accumulate_gram_free_moe_scales,
            accumulate_gram_free_post_act_up_scales,
        )
        from utq.sequential.qep_math import compute_cross_gram_scale_beta

        torch.manual_seed(11)
        w_ref = torch.randn(16, 32) * 0.1
        w_q = w_ref * 0.3
        xc = torch.randn(20, 32)
        xq = torch.randn(20, 32) * 2.0 + 0.5
        a_cg, b_cg, _ = accumulate_gram_free_linear_scales([(xc, xq)], w_ref, w_q, scale_refit_mode="cross_gram")
        a_rh, b_rh, _ = accumulate_gram_free_linear_scales([(xc, xq)], w_ref, w_q, scale_refit_mode="ref_h")
        a_eq, b_eq, _ = accumulate_gram_free_linear_scales([(xq, xq)], w_ref, w_q, scale_refit_mode="cross_gram")
        self.assertTrue(torch.allclose(a_rh, a_eq, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(b_rh, b_eq, atol=1e-12, rtol=1e-12))
        self.assertFalse(torch.allclose(a_rh, a_cg))

        with self.assertRaises(ValueError):
            accumulate_gram_free_linear_scales([(xc, xq)], w_ref, w_q, scale_refit_mode="invalid")

        wm = torch.randn(2, 8, 32) * 0.1
        idx = torch.randint(0, 2, (20, 2))
        am_rh, bm_rh, _ = accumulate_gram_free_moe_scales([(xc, xq, idx)], wm, wm * 0.9, role="gate", scale_refit_mode="ref_h")
        am_eq, bm_eq, _ = accumulate_gram_free_moe_scales([(xq, xq, idx)], wm, wm * 0.9, role="gate", scale_refit_mode="cross_gram")
        self.assertTrue(torch.allclose(am_rh, am_eq, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(bm_rh, bm_eq, atol=1e-12, rtol=1e-12))

        ap_rh, bp_rh, _ = accumulate_gram_free_post_act_up_scales(
            [(xc, xq, idx)], wm, wm, wm * 0.9, wm * 0.9, scale_refit_mode="ref_h"
        )
        ap_eq, bp_eq, _ = accumulate_gram_free_post_act_up_scales(
            [(xq, xq, idx)], wm, wm, wm * 0.9, wm * 0.9, scale_refit_mode="cross_gram"
        )
        self.assertTrue(torch.allclose(ap_rh, ap_eq, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(bp_rh, bp_eq, atol=1e-12, rtol=1e-12))

        h = (xq.T @ xq) / 20.0
        beta, cr, _bmin, _bmax, rej = compute_cross_gram_scale_beta(
            w_ref, w_q, h, None, max_mse_ratio=1.5, return_reject_rate=True
        )
        self.assertGreater(rej, 0.5)
        self.assertEqual(cr, 0.0)
        self.assertEqual(tuple(beta.shape), (16,))

    def test_hyperparams_role_alphas_and_routing_weighted_accum(self) -> None:
        from utq.sequential.accumulators import MoeDualGramAccumulator
        from utq.sequential.config import QepHyperparams

        hp = QepHyperparams(alpha=0.5, alpha_gdn=0.25, alpha_moe=0.1, alpha_down=0.0, pool_moe_c=True)
        self.assertEqual(hp.effective_alpha(is_gdn=False), 0.5)
        self.assertEqual(hp.effective_alpha(is_gdn=True), 0.25)
        self.assertEqual(hp.effective_alpha(is_gdn=False, role="gate"), 0.1)
        self.assertEqual(hp.effective_alpha(is_gdn=True, role="up"), 0.1)
        self.assertEqual(hp.effective_alpha(is_gdn=False, role="down"), 0.0)

        torch.manual_seed(17)
        xc = torch.randn(10, 16)
        xq = xc + 0.1 * torch.randn(10, 16)
        idx = torch.randint(0, 3, (10, 2))
        wt = torch.rand(10, 2) + 0.1
        acc_u = MoeDualGramAccumulator(3, 16, 8, accum_device="cpu", compute_device="cpu", allocate_down=False)
        acc_w = MoeDualGramAccumulator(
            3, 16, 8, accum_device="cpu", compute_device="cpu", allocate_down=False, weight_by_routing=True
        )
        acc_u.accumulate_gate_up_doc(xc, xq, idx, student_top_k_weights=wt)
        acc_w.accumulate_gate_up_doc(xc, xq, idx, student_top_k_weights=wt)
        self.assertAlmostEqual(float(acc_u.hits.sum().item()), 20.0, places=6)
        self.assertAlmostEqual(float(acc_w.hits.sum().item()), float((wt * wt).sum().item()), places=5)
        self.assertFalse(torch.allclose(acc_u.H_gu, acc_w.H_gu))

        mask0 = idx == 0
        tok0, slot0 = torch.nonzero(mask0, as_tuple=True)
        xq0 = xq[tok0] * wt[tok0, slot0].unsqueeze(-1)
        self.assertTrue(torch.allclose(acc_w.H_gu[0], (xq0.T @ xq0).double(), atol=1e-5, rtol=1e-5))

    def test_gram_free_down_ref_h_is_projection_local(self) -> None:
        from utq.sequential.gram_free import accumulate_gram_free_moe_scales
        from utq.sequential.qep_math import compute_gram_free_scale_beta

        torch.manual_seed(23)
        w_gc = torch.randn(2, 6, 12) * 0.1
        w_uc = torch.randn(2, 6, 12) * 0.1
        w_dn = torch.randn(2, 8, 6) * 0.1
        xc = torch.randn(10, 12)
        xq = torch.randn(10, 12) * 1.7 + 0.3
        idx = torch.tensor([[0, 1]] * 10, dtype=torch.long)
        a_n, b_d, hits = accumulate_gram_free_moe_scales(
            [(xc, xq, idx)], w_dn, w_dn, role="down",
            W_gate_clean=w_gc, W_up_clean=w_uc, W_gate_quant=w_gc * 0.7, W_up_quant=w_uc * 1.2,
            scale_refit_mode="ref_h",
        )
        self.assertTrue(torch.allclose(a_n, b_d, atol=1e-12, rtol=1e-12))
        beta, *_ = compute_gram_free_scale_beta(a_n, b_d, hits=hits, scale_shrink_n0=0.0)
        self.assertTrue(torch.allclose(beta, torch.ones_like(beta), atol=1e-6, rtol=1e-6))

    def test_down_routing_weighted_accum_and_validation(self) -> None:
        from utq.sequential.accumulators import MoeDualGramAccumulator
        from utq.sequential.config import QepHyperparams

        hp = QepHyperparams(0.5, 0.25, 0.05, 100.0, 150.0, 40.0, 0.5, 2.0, True, "pipeline", "ref_h")
        self.assertFalse(hp.pool_moe_c)
        self.assertFalse(hp.weight_by_routing)
        with self.assertRaises(ValueError):
            QepHyperparams(pool_moe_c=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            QepHyperparams(weight_by_routing="yes")  # type: ignore[arg-type]

        torch.manual_seed(29)
        xc = torch.randn(8, 12)
        xq = xc + 0.15 * torch.randn(8, 12)
        idx = torch.randint(0, 3, (8, 2))
        wt = torch.rand(8, 2) + 0.1
        w_gc = torch.randn(3, 6, 12) * 0.1
        w_uc = torch.randn(3, 6, 12) * 0.1
        w_gq, w_uq = w_gc * 0.9, w_uc * 1.05
        acc = MoeDualGramAccumulator(3, 12, 6, accum_device="cpu", compute_device="cpu", weight_by_routing=True)
        with self.assertRaises(ValueError):
            acc.accumulate_down_doc(xc, xq, idx, w_gc, w_uc, w_gq, w_uq)
        with self.assertRaises(ValueError):
            acc.accumulate_down_doc(xc, xq, idx, w_gc, w_uc, w_gq, w_uq, student_top_k_weights=wt[:, :1])
        bad_wt = wt.clone()
        bad_wt[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            acc.accumulate_down_doc(xc, xq, idx, w_gc, w_uc, w_gq, w_uq, student_top_k_weights=bad_wt)
        with self.assertRaises(ValueError):
            acc.accumulate_down_doc(xc, xq, idx, w_gc, w_uc, w_gq, w_uq, student_top_k_weights=wt.long())

        acc.accumulate_down_docs([(xc, xq, idx, wt)], w_gc, w_uc, w_gq, w_uq, chunk_experts=1)
        assert acc.H_dn is not None and acc.C_dn is not None
        for e_i in range(3):
            tok, slot = torch.nonzero(idx == e_i, as_tuple=True)
            if tok.numel() == 0:
                continue
            we = wt[tok, slot].unsqueeze(-1)
            ac = F.silu(xc[tok] @ w_gc[e_i].T) * (xc[tok] @ w_uc[e_i].T)
            aq = F.silu(xq[tok] @ w_gq[e_i].T) * (xq[tok] @ w_uq[e_i].T)
            aq_w, d_w = aq * we, (ac - aq) * we
            self.assertTrue(torch.allclose(acc.H_dn[e_i], (aq_w.T @ aq_w).double(), atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(acc.C_dn[e_i], (d_w.T @ aq_w).double(), atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
