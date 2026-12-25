# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage-1 block PV: micro-batching, layer-error-weighted batched top_experts, and 35B regressions."""
from __future__ import annotations

import copy
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise unittest.SkipTest(f"numpy/torch not installed: {exc}") from exc

from utq.pack import (
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_FEATURE_PER_EXPERT,
    UTQ_FORMAT_VERSION,
    UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST,
    UTQ_SCALE_FACTOR,
    TensorWriteSpec,
    default_codebook_for_bpw_x2,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq.pv_tuning.config import Stage1Config
from utq.pv_tuning.shard_write import apply_scale_multipliers_to_shard, scan_shard_proj_meta_header_only
from utq.pv_tuning.stage1_core import run_stage1_block_pv
from utq.pv_tuning.stage1_discrete import (
    DiscreteProjectionRequest,
    DiscreteProjectionResult,
    _reduce_hessian_diag_to_matrix,
    allocate_layer_error_weighted_expert_budgets,
    preconditioned_discrete_target,
)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class _StackedExperts(nn.Module):
    def __init__(self, n_exp: int, h_dim: int, i_dim: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * i_dim, h_dim) * 0.08)
        self.down_proj = nn.Parameter(torch.randn(n_exp, h_dim, i_dim) * 0.08)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        out = torch.zeros_like(x)
        inter = self.gate_up_proj.shape[1] // 2
        for e in range(int(self.gate_up_proj.shape[0])):
            pos = (top_k_index == e).nonzero(as_tuple=False)
            if pos.numel() == 0:
                continue
            tids, kids = pos[:, 0], pos[:, 1]
            gu = F.linear(x.index_select(0, tids), self.gate_up_proj[e])
            act = F.silu(gu[:, :inter]) * gu[:, inter:]
            out.index_add_(0, tids, F.linear(act, self.down_proj[e]) * top_k_weights[tids, kids].unsqueeze(-1))
        return out.reshape_as(hidden_states)


class _TinyMoeLayer(nn.Module):
    def __init__(self, h_dim: int, i_dim: int, n_exp: int) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(h_dim)
        self.post_attention_layernorm = _RMSNorm(h_dim)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(h_dim, h_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(h_dim, h_dim, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(h_dim, n_exp, bias=False)
        self.mlp.experts = _StackedExperts(n_exp, h_dim, i_dim)
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.gate_proj = nn.Linear(h_dim, i_dim, bias=False)
        self.mlp.shared_expert.up_proj = nn.Linear(h_dim, i_dim, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(i_dim, h_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hn = self.input_layernorm(hidden_states)
        h = hidden_states + 0.2 * self.self_attn.o_proj(self.self_attn.q_proj(hn))
        m_in = self.post_attention_layernorm(h)
        x2 = m_in.reshape(-1, m_in.shape[-1])
        probs = torch.softmax(self.mlp.gate(x2), dim=-1)
        wt, idx = torch.topk(probs, k=2, dim=-1)
        se = self.mlp.shared_expert.down_proj(
            F.silu(self.mlp.shared_expert.gate_proj(m_in)) * self.mlp.shared_expert.up_proj(m_in)
        )
        return h + 0.2 * (self.mlp.experts(x2, idx, wt).reshape_as(m_in) + 0.25 * se)


class _TinyModel(nn.Module):
    def __init__(self, n_layers: int = 2, h_dim: int = 32, i_dim: int = 32, n_exp: int = 4) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, h_dim)
        self.model.layers = nn.ModuleList([_TinyMoeLayer(h_dim, i_dim, n_exp) for _ in range(n_layers)])
        self.model.norm = _RMSNorm(h_dim)
        self.lm_head = nn.Linear(h_dim, 32, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(self.model.norm(h))


def _make_teacher_student(seed: int = 31) -> tuple[_TinyModel, _TinyModel]:
    torch.manual_seed(seed)
    teacher = _TinyModel(n_layers=2, h_dim=32, i_dim=32, n_exp=4)
    student = copy.deepcopy(teacher)
    g = torch.Generator().manual_seed(seed + 50)
    with torch.no_grad():
        for name, p in student.named_parameters():
            if name.startswith("model.layers."):
                if "norm" in name:
                    p.mul_(0.85)
                elif ".mlp.gate." in name:
                    p.add_(torch.randn(p.shape, generator=g) * 0.2)
                elif p.ndim >= 2:
                    err = 0.75 + 0.1 * torch.rand((p.shape[0],) + (1,) * (p.ndim - 1), generator=g)
                    p.copy_(p * err + torch.randn(p.shape, generator=g) * 0.02)
    return teacher.eval(), student.eval()


class TestUtqPvStage1(unittest.TestCase):
    def test_layer_error_weighted_expert_budget_allocation(self) -> None:
        budgets = allocate_layer_error_weighted_expert_budgets(
            {0: 0.01, 1: 0.03, 2: 0.06, 3: 0.10},
            base_top_k=4,
            total_experts=8,
            min_k=1,
        )
        self.assertEqual(sum(budgets.values()), 16)
        self.assertGreater(budgets[3], budgets[0])
        self.assertGreaterEqual(budgets[3], budgets[2])
        self.assertTrue(all(1 <= v <= 8 for v in budgets.values()))

    def test_stage1_micro_batch_batched_top_experts_and_eviction(self) -> None:
        teacher, student_mb1 = _make_teacher_student(seed=41)
        student_mb4 = copy.deepcopy(student_mb1)
        torch.manual_seed(91)
        cal_docs = [torch.randint(0, 32, (1, 6)) for _ in range(6)]

        batch_sizes_seen: list[int] = []
        teacher_params = dict(teacher.named_parameters())

        def _batched_proj(reqs: list[DiscreteProjectionRequest]) -> list[DiscreteProjectionResult]:
            batch_sizes_seen.append(len(reqs))
            out: list[DiscreteProjectionResult] = []
            for req in reqs:
                if req.expert_idx is not None:
                    base, leaf = req.full_prefix.rsplit(".", 1)
                    if leaf in ("gate_proj", "up_proj"):
                        gu = teacher_params[f"{base}.gate_up_proj"]
                        inter = gu.shape[1] // 2
                        tw = gu[req.expert_idx, :inter, :] if leaf == "gate_proj" else gu[req.expert_idx, inter:, :]
                    else:
                        tw = teacher_params[f"{base}.down_proj"][req.expert_idx]
                else:
                    tw = teacher_params[f"{req.full_prefix}.weight"]
                out.append(DiscreteProjectionResult(w_quant=0.5 * req.w_current + 0.5 * tw))
            return out

        evicted: list[int] = []
        res_mb4 = run_stage1_block_pv(
            teacher_model=teacher,
            student_model=student_mb4,
            cal_docs=cal_docs,
            config=Stage1Config(
                lr_continuous=3e-2,
                continuous_steps=5,
                pv_cycles=1,
                discrete_scope="top_experts",
                top_k_experts=2,
                layer_error_weighted_experts=True,
                micro_batch_size=4,
                deterministic=True,
            ),
            device="cpu",
            batched_discrete_projector=_batched_proj,
            layer_mse_hints={0: 0.01, 1: 0.09},
            evict_layer=lambda lid, _m: evicted.append(lid),
        )
        self.assertEqual(evicted, [0, 1])
        # Layer 1 (9x higher MSE) gets strictly more experts than Layer 0 (3 vs 1 out of 4 total).
        self.assertGreater(res_mb4.layers[1].expert_budget_used, res_mb4.layers[0].expert_budget_used)
        # Batched projector received multi-expert batches (>= 2) in a single call!
        self.assertTrue(any(bs >= 2 for bs in batch_sizes_seen))
        for lr in res_mb4.layers:
            self.assertEqual(lr.effective_micro_batch_size, 4)
            self.assertLess(lr.val_loss_after, lr.val_loss_before)

        # Micro-batch 1 run also reduces loss cleanly.
        res_mb1 = run_stage1_block_pv(
            teacher_model=teacher,
            student_model=student_mb1,
            cal_docs=cal_docs,
            config=Stage1Config(lr_continuous=3e-2, continuous_steps=5, pv_cycles=0, micro_batch_size=1),
            device="cpu",
        )
        for lr in res_mb1.layers:
            self.assertLess(lr.val_loss_after, lr.val_loss_before)

    def test_35b_regressions_hessian_diag_rms_step_passthrough_and_ragged_writeback(self) -> None:
        # 1. Fix 1: 2D [M, K] hessian_diag reduces column-wise -> [K, K] diag matrix.
        h2d = torch.arange(1, 1 + 16 * 32, dtype=torch.float32).reshape(16, 32)
        h_mat = _reduce_hessian_diag_to_matrix(h2d, k_dim=32, device=torch.device("cpu"), target_name="proj")
        self.assertEqual(tuple(h_mat.shape), (32, 32))
        self.assertAlmostEqual(float(h_mat.diag().mean().item()), 1.0, places=5)

        # 2. Fix 2: RMS-scaled discrete step preserves scale proportionality (default eta=0.05).
        self.assertAlmostEqual(Stage1Config().discrete_eta, 0.05)
        v_sm: dict[str, Any] = {}
        cnt: dict[str, int] = {}
        w_small = torch.ones((8, 16), dtype=torch.float32) * 0.02
        g_unit = torch.ones((8, 16), dtype=torch.float32) * 0.1
        w_tgt = preconditioned_discrete_target(
            "p", w_small, g_unit, v_second_moment=v_sm, pv_step_counter=cnt, beta2=0.99, eps=1e-6, discrete_eta=0.05
        )
        delta_max = (w_tgt - w_small).abs().max().item()
        self.assertAlmostEqual(delta_max, 0.05 * 0.02, delta=1e-4)

        # 3. Fix 3: proj_meta prefix filter excludes passthrough linears from row-scaling.
        teacher, student = _make_teacher_student(seed=51)
        cal_docs = [torch.randint(0, 32, (1, 4)) for _ in range(4)]
        res_filt = run_stage1_block_pv(
            teacher_model=teacher,
            student_model=student,
            cal_docs=cal_docs,
            config=Stage1Config(continuous_steps=2, pv_cycles=0),
            device="cpu",
            max_layers=1,
            proj_meta_by_layer={0: {"model.layers.0.self_attn.q_proj": {"rate_x2": 8, "codebook_id": 6}}},
        )
        self.assertEqual(set(res_filt.layers[0].scale_multipliers.keys()), {"model.layers.0.self_attn.q_proj"})

        # 4. Fix 4 & 5: Ragged `.trellis_flat` header-only per-expert rate/cb lookup + single-expert atomic writeback.
        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "model-utq-L000.safetensors"
            dp = pathlib.Path(td) / "model-utq-L000.patched.safetensors"
            pfx = "model.layers.0.mlp.experts.down_proj"
            rates = [4, 6, 8, 6]
            cbs = [default_codebook_for_bpw_x2(r) for r in rates]
            n_rt, n_cb = 1, 16  # N=32, K=128
            chunks = [bytes([0x10 + e]) * (n_rt * n_cb * 4 * r * 4) for e, r in enumerate(rates)]
            flat_b = b"".join(chunks)
            specs = [
                TensorWriteSpec(f"{pfx}.trellis_flat", "U32", [len(flat_b) // 4], flat_b),
                TensorWriteSpec(f"{pfx}.scales", "F32", [4, 32], np.full((4, 32), 0.25, dtype=np.float32)),
                TensorWriteSpec(f"{pfx}.signs", "U32", [4], np.full((4,), 0x55555555, dtype=np.uint32)),
                TensorWriteSpec(f"{pfx}.expert_bpw_x2", "U8", [4], np.asarray(rates, dtype=np.uint8)),
                TensorWriteSpec(f"{pfx}.expert_codebook_id", "U8", [4], np.asarray(cbs, dtype=np.uint8)),
            ]
            meta = {
                "schema_version": "utq.v1", "format": "utq.v1",
                "format_version": str(UTQ_FORMAT_VERSION), "min_reader_version": str(UTQ_MIN_READER_VERSION),
                "required_features_json": f'["lsb_ring","packed_1bit_u32_signs","{UTQ_FEATURE_PER_EXPERT}"]',
                "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER, "scale_factor": str(UTQ_SCALE_FACTOR),
                "layer_idx": "0", "model_dir_name": "synth", "model_fingerprint": "mfp", "weight_content_fp": "wfp",
                "seed": "0x0", "encoder_tag": "synth", "scope": "all",
                "kind_map_json": f'{{"{pfx}":"moe"}}',
            }
            write_aligned_safetensors_streaming(sp, specs, metadata=meta, align=UTQ_ALIGN)
            scanned = scan_shard_proj_meta_header_only(sp)
            self.assertEqual(scanned[pfx]["expert_bpw_x2"], rates)
            self.assertEqual(scanned[pfx]["expert_codebook_id"], cbs)

            new_tr = torch.full((n_rt, n_cb, 4 * rates[2]), 0x22222222, dtype=torch.int32)
            qres_e2 = SimpleNamespace(
                trellis_i32=new_tr,
                s_row_eff_f32=torch.full((32,), 0.5, dtype=torch.float32),
                su_i32=torch.full((4,), 0x55555555, dtype=torch.int32),
                rate_x2=rates[2], cb_id=cbs[2],
            )
            apply_scale_multipliers_to_shard(
                src_shard=sp, dst_shard=dp,
                scale_multipliers={pfx: torch.full((4, 32), 1.2, dtype=torch.float32)},
                discrete_payloads={f"{pfx}[2]": SimpleNamespace(qres=qres_e2)},
                pv_sig="sig0001", corp_sig="corp0001", mode_tag="pv_stage1",
            )
            verify_utq_safetensors(dp, strict_utq=True, strict_align=True)
            from safetensors import safe_open

            with safe_open(str(dp), framework="pt", device="cpu") as fh:
                sc_new = fh.get_tensor(f"{pfx}.scales")
                # Expert 2 gets qres_e2.s_row_eff (0.5) * resolved_mult (1.2) = 0.6!
                self.assertAlmostEqual(float(sc_new[2, 0].item()), 0.6, places=4)
                # Expert 0 gets orig (0.25) * 1.2 = 0.3!
                self.assertAlmostEqual(float(sc_new[0, 0].item()), 0.3, places=4)

    def test_router_frozen_by_default_and_rkl_rollback_guard(self) -> None:
        cfg_default = Stage1Config()
        self.assertFalse(cfg_default.optimize_router)
        self.assertAlmostEqual(cfg_default.lr_continuous, 1e-4)
        self.assertAlmostEqual(cfg_default.anchor_weight, 1e-4)
        self.assertAlmostEqual(cfg_default.max_rkl_regression_ratio, 1.02)

        teacher, student = _make_teacher_student(seed=71)
        router_before = student.model.layers[0].mlp.gate.weight.detach().clone()
        cal_docs = [torch.randint(0, 32, (1, 5)) for _ in range(4)]
        run_stage1_block_pv(
            teacher_model=teacher,
            student_model=student,
            cal_docs=cal_docs,
            config=Stage1Config(lr_continuous=2e-2, continuous_steps=4, pv_cycles=0, micro_batch_size=2),
            device="cpu",
            max_layers=1,
        )
        # Router weights stay bit-identical when optimize_router=False (default).
        self.assertTrue(torch.equal(student.model.layers[0].mlp.gate.weight, router_before))

        # Tight rkl ceiling (1.0) with huge opt-in router LR must roll back steps that regress router KL.
        teacher2, student2 = _make_teacher_student(seed=71)
        res_tight = run_stage1_block_pv(
            teacher_model=teacher2,
            student_model=student2,
            cal_docs=cal_docs,
            config=Stage1Config(
                lr_continuous=1e-2,
                router_lr=5.0,
                optimize_router=True,
                max_rkl_regression_ratio=1.0,
                continuous_steps=4,
                pv_cycles=0,
                micro_batch_size=2,
            ),
            device="cpu",
            max_layers=1,
        )
        lr0 = res_tight.layers[0]
        self.assertLessEqual(lr0.routing_kl_after, max(lr0.routing_kl_before * 1.0, lr0.routing_kl_before + 1e-4) + 1e-6)

    def test_shared_teacher_norms_and_weights_immutable_after_stage1(self) -> None:
        teacher, student_ref = _make_teacher_student(seed=89)
        teacher_snaps = {k: v.detach().clone() for k, v in teacher.named_parameters()}
        init_w = {
            k: v.detach().clone()
            for k, v in student_ref.model.layers[0].named_parameters()
            if "norm" not in k and "gate.weight" not in k
        }
        cal_docs = [torch.randint(0, 32, (1, 5)) for _ in range(4)]
        res = run_stage1_block_pv(
            teacher_model=teacher,
            student_model=None,
            cal_docs=cal_docs,
            config=Stage1Config(lr_continuous=5e-2, continuous_steps=4, pv_cycles=0, micro_batch_size=2),
            device="cpu",
            max_layers=1,
            student_weights_by_layer={0: init_w},
        )
        self.assertEqual(len(res.layers), 1)
        for name, param in teacher.named_parameters():
            self.assertTrue(
                torch.equal(param.detach(), teacher_snaps[name]),
                f"Shared teacher parameter mutated by Stage-1: {name}",
            )


if __name__ == "__main__":
    unittest.main()
