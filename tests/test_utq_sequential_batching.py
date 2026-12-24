# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for safe micro-batch collation & execution in `utq.sequential.batching`."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest
from typing import Any

_UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(_UTQ_PY) not in sys.path:
    sys.path.insert(0, str(_UTQ_PY))

HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from utq.calibrate.stream import _CapturedLayerCall, _TensorRef
    from utq.sequential import (
        DenseDualGramAccumulator,
        DualStreamDocState,
        MoeDualGramAccumulator,
        SequentialConfig,
        accumulate_gram_free_linear_scales,
        accumulate_gram_free_moe_scales,
        compute_routing_diagnostics,
        compute_stream_bytes_cpu,
        discover_sequential_layer_targets,
        forward_one_stream_pass,
        plan_stream_batches,
        run_dual_stream_layers,
        run_ordered_layer_subblocks,
    )

    class _DummySelfAttn(nn.Module):
        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
            cos, sin = position_embeddings
            c0 = cos[0].to(dtype=q.dtype, device=q.device)
            s0 = sin[0].to(dtype=q.dtype, device=q.device)
            ctx = (q * c0 + k * s0) + v
            if attention_mask is not None:
                m = attention_mask[:, : hidden_states.shape[1]].unsqueeze(-1).to(dtype=ctx.dtype, device=ctx.device)
                ctx = ctx * (1.0 + 0.01 * m)
            return self.o_proj(ctx)

    class _DummyRouter(nn.Module):
        def __init__(self, hidden_dim: int, num_experts: int, top_k: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim) * 0.1)
            self.top_k = top_k

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits = F.linear(x, self.weight)
            probs = torch.softmax(logits.float(), dim=-1)
            wt, idx = torch.topk(probs, k=self.top_k, dim=-1)
            return wt.to(dtype=x.dtype), idx

    class _DummyExpert(nn.Module):
        def __init__(self, hidden_dim: int, inter_dim: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden_dim, inter_dim, bias=False)
            self.up_proj = nn.Linear(hidden_dim, inter_dim, bias=False)
            self.down_proj = nn.Linear(inter_dim, hidden_dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DummyMoe(nn.Module):
        def __init__(self, hidden_dim: int, inter_dim: int, num_experts: int, top_k: int) -> None:
            super().__init__()
            self.gate = _DummyRouter(hidden_dim, num_experts, top_k)
            self.experts = nn.ModuleList([_DummyExpert(hidden_dim, inter_dim) for _ in range(num_experts)])
            self.top_k = top_k

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            wt, idx = self.gate(x)
            out = torch.zeros_like(x)
            for e_i, exp in enumerate(self.experts):
                mask = idx == e_i
                if bool(mask.any().item()):
                    w_e = (wt * mask.to(dtype=wt.dtype)).sum(dim=-1, keepdim=True)
                    out = out + exp(x) * w_e
            return out

    class _DummyHybridLayer(nn.Module):
        def __init__(self, hidden_dim: int, inter_dim: int, num_experts: int, top_k: int) -> None:
            super().__init__()
            self.self_attn = _DummySelfAttn(hidden_dim)
            self.mlp = _DummyMoe(hidden_dim, inter_dim, num_experts, top_k)
            self.ple_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            ple_input_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            h = hidden_states
            if ple_input_ids is not None:
                tok_scale = ((ple_input_ids % 7).to(dtype=h.dtype, device=h.device) - 3.0) * 0.01
                h = h + self.ple_proj(h * tok_scale.unsqueeze(-1))
            h = h + self.self_attn(h, position_embeddings=position_embeddings, attention_mask=attention_mask)
            h = h + self.mlp(h)
            return h

    class _DummyBackbone(nn.Module):
        def __init__(self, layers: list[nn.Module], hidden_dim: int, seq_len_by_doc: dict[int, int] | None = None) -> None:
            super().__init__()
            self.layers = nn.ModuleList(layers)
            self.hidden_dim = hidden_dim
            self._seq_len_by_doc = seq_len_by_doc

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            del use_cache
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            h = torch.randn((bsz, seq_len, self.hidden_dim), generator=torch.Generator().manual_seed(int(input_ids[0, 0].item()) + 1))
            pos = torch.arange(seq_len, dtype=torch.float32).view(1, 1, seq_len, 1)
            cos = torch.cos(pos).expand(3, bsz, seq_len, self.hidden_dim).contiguous()
            sin = torch.sin(pos).expand(3, bsz, seq_len, self.hidden_dim).contiguous()
            attn_mask = torch.arange(seq_len + 1, dtype=torch.long).view(1, seq_len + 1).expand(bsz, -1).contiguous()
            for layer in self.layers:
                h = layer(h, position_embeddings=(cos, sin), attention_mask=attn_mask, ple_input_ids=input_ids)
            return h

    def _make_doc(
        *,
        seq_len: int,
        hidden_dim: int,
        seed: int,
        is_kwarg: bool = False,
        extra_kw: dict[str, Any] | None = None,
        use_3_pos: bool = True,
        token_offset: int = 0,
    ) -> DualStreamDocState:
        g = torch.Generator(device="cpu").manual_seed(seed)
        h = torch.randn((1, seq_len, hidden_dim), generator=g, dtype=torch.float32)
        pos_grid = torch.arange(seq_len, dtype=torch.float32).view(1, 1, seq_len, 1)
        if use_3_pos:
            cos = torch.cos(pos_grid * 0.1).expand(3, 1, seq_len, hidden_dim).contiguous()
            sin = torch.sin(pos_grid * 0.1).expand(3, 1, seq_len, hidden_dim).contiguous()
        else:
            cos = torch.cos(pos_grid.squeeze(0) * 0.1).expand(1, seq_len, hidden_dim).contiguous()
            sin = torch.sin(pos_grid.squeeze(0) * 0.1).expand(1, seq_len, hidden_dim).contiguous()
        attn_mask = torch.arange(seq_len + 1, dtype=torch.long).view(1, seq_len + 1)
        ple_ids = (torch.arange(seq_len, dtype=torch.long) + token_offset).view(1, seq_len)
        pool: dict[int, Any] = {1: cos, 2: sin, 3: attn_mask, 4: ple_ids}
        kwargs: dict[str, Any] = {
            "position_embeddings": (_TensorRef(1), _TensorRef(2)),
            "attention_mask": _TensorRef(3),
            "ple_input_ids": _TensorRef(4),
        }
        if extra_kw:
            kwargs.update(extra_kw)
        call = _CapturedLayerCall(is_kwarg=is_kwarg, args=(), kwargs=kwargs)
        return DualStreamDocState(clean_hidden_cpu=h, quant_hidden_cpu=h, tensor_pool=pool, layer_calls={0: call})


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestSequentialBatching(unittest.TestCase):
    def test_config_validation_rejects_invalid_batch_size(self) -> None:
        self.assertEqual(SequentialConfig().forward_batch_size, 1)
        self.assertEqual(SequentialConfig(forward_batch_size=8).forward_batch_size, 8)
        for bad in (0, -2, True, False):
            with self.assertRaises(ValueError):
                SequentialConfig(forward_batch_size=bad)  # type: ignore[arg-type]

    def test_plan_stream_batches_grouping_and_fallbacks(self) -> None:
        d0 = _make_doc(seq_len=6, hidden_dim=8, seed=10, token_offset=0)
        d1 = _make_doc(seq_len=6, hidden_dim=8, seed=11, token_offset=3)
        d2 = _make_doc(seq_len=6, hidden_dim=8, seed=12, token_offset=7)
        d_len = _make_doc(seq_len=5, hidden_dim=8, seed=13, token_offset=9)
        d_kw = _make_doc(seq_len=6, hidden_dim=8, seed=14, is_kwarg=True)
        d_obj = _make_doc(seq_len=6, hidden_dim=8, seed=15, extra_kw={"cache": object()})
        d_scalar = _make_doc(seq_len=6, hidden_dim=8, seed=16, extra_kw={"flag": True})
        d_scalar2 = _make_doc(seq_len=6, hidden_dim=8, seed=17, extra_kw={"flag": False})

        self.assertEqual(plan_stream_batches([d0, d1, d2], 0, stream="clean", batch_size=1), [[0], [1], [2]])
        self.assertEqual(plan_stream_batches([d0, d1, d2], 0, stream="clean", batch_size=2), [[0, 1], [2]])

        d_len2 = _make_doc(seq_len=5, hidden_dim=8, seed=19, token_offset=11)
        all_docs = [d0, d_len, d1, d_len2, d_kw, d_obj, d_scalar, d_scalar2]
        self.assertEqual(
            plan_stream_batches(all_docs, 0, stream="clean", batch_size=4),
            [[0, 2], [1, 3], [4], [5], [6], [7]],
        )

        d_diff_pos = _make_doc(seq_len=6, hidden_dim=8, seed=18)
        d_diff_pos.tensor_pool[1] = d_diff_pos.tensor_pool[1] + 0.5
        self.assertEqual(plan_stream_batches([d0, d_diff_pos], 0, stream="clean", batch_size=4), [[0], [1]])

    def test_bucketed_non_contiguous_outputs_preserve_doc_order(self) -> None:
        torch.manual_seed(7)
        layer = _DummyHybridLayer(hidden_dim=8, inter_dim=6, num_experts=4, top_k=2)
        docs = [
            _make_doc(seq_len=6, hidden_dim=8, seed=200, token_offset=0),
            _make_doc(seq_len=5, hidden_dim=8, seed=201, token_offset=3),
            _make_doc(seq_len=6, hidden_dim=8, seed=202, token_offset=5),
            _make_doc(seq_len=5, hidden_dim=8, seed=203, token_offset=8),
        ]
        self.assertEqual(plan_stream_batches(docs, 0, stream="clean", batch_size=4), [[0, 2], [1, 3]])
        out1 = forward_one_stream_pass(layer, 0, docs, stream="clean", device="cpu", inplace_advance=False, batch_size=1)
        out4 = forward_one_stream_pass(layer, 0, docs, stream="clean", device="cpu", inplace_advance=False, batch_size=4)
        self.assertEqual((len(out1), len(out4)), (4, 4))
        for i, (t1, t4) in enumerate(zip(out1, out4)):
            self.assertEqual(tuple(t1.shape), tuple(t4.shape), msg=f"doc {i} shape")
            self.assertTrue(torch.allclose(t1, t4, atol=1e-5, rtol=1e-5), msg=f"doc {i} values")

    def test_inplace_advance_releases_independent_storages(self) -> None:
        torch.manual_seed(0)
        layer = _DummyHybridLayer(hidden_dim=8, inter_dim=6, num_experts=4, top_k=2)
        docs = [_make_doc(seq_len=5, hidden_dim=8, seed=100 + i, token_offset=i) for i in range(4)]

        forward_one_stream_pass(
            layer, 0, docs, stream="clean", device="cpu", inplace_advance=True, release_layer_call=True, batch_size=4,
        )
        ptrs = set()
        for doc in docs:
            self.assertNotIn(0, doc.layer_calls)
            self.assertEqual(tuple(doc.clean_hidden_cpu.shape), (1, 5, 8))
            ptrs.add(int(doc.clean_hidden_cpu.untyped_storage().data_ptr()))
        self.assertEqual(len(ptrs), 4)
        expected_bytes = sum(
            int(d.clean_hidden_cpu.untyped_storage().nbytes()) + int(d.quant_hidden_cpu.untyped_storage().nbytes())
            for d in docs
        )
        self.assertEqual(compute_stream_bytes_cpu(docs), expected_bytes)

    def test_bs1_vs_bs4_parity_across_subblocks_and_accumulators(self) -> None:
        torch.manual_seed(42)
        hidden_dim, inter_dim, num_experts, top_k = 8, 6, 4, 2
        layer0 = _DummyHybridLayer(hidden_dim, inter_dim, num_experts, top_k)
        layer1 = _DummyHybridLayer(hidden_dim, inter_dim, num_experts, top_k)
        backbone = _DummyBackbone([layer0, layer1], hidden_dim=hidden_dim)
        cal_docs = [torch.randint(1, 30, (1, 6), generator=torch.Generator().manual_seed(500 + i)) for i in range(8)]

        def _collect(bs: int) -> dict[str, Any]:
            captured: dict[str, Any] = {}

            def _on_layer(ctx: Any) -> dict[str, Any]:
                lid = ctx.layer_idx
                targets = discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx, sign_seed_mode="pipeline")
                pert = {
                    t.rel_name + ".weight": (t.module.weight.detach() * 0.95).clone()
                    for t in (*targets.attn_in_linears, *targets.attn_out_linears)
                }
                ctx.stage_student_weights(pert)

                def _cap_dense(linears: Any, c_in: dict[str, list[Any]], q_in: dict[str, list[Any]]) -> dict[str, Any]:
                    for tgt in linears:
                        in_d = int(tgt.module.weight.shape[1])
                        acc = DenseDualGramAccumulator(in_d, device="cpu", compute_device="cpu")
                        for xc, xq in zip(c_in[tgt.hessian_key], q_in[tgt.hessian_key]):
                            acc.update(xc, xq)
                        captured[f"L{lid}:H:{tgt.hessian_key}"] = acc.H_raw.clone()
                        captured[f"L{lid}:C:{tgt.hessian_key}"] = acc.C_raw.clone()
                        paired = list(zip(c_in[tgt.hessian_key], q_in[tgt.hessian_key]))
                        a_n, b_d, n_tok = accumulate_gram_free_linear_scales(
                            paired, tgt.module.weight.detach(), tgt.module.weight.detach() * 0.95, compute_device="cpu"
                        )
                        captured[f"L{lid}:gf:{tgt.rel_name}"] = (a_n, b_d, n_tok)
                    return {}

                def _cap_moe_in(
                    c_mi: dict[str, list[Any]], q_mi: dict[str, list[Any]], c_moe: list[Any], q_moe: list[Any]
                ) -> dict[str, Any]:
                    _cap_dense(targets.mlp_in_linears, c_mi, q_mi)
                    mspec = targets.moe_spec
                    assert mspec is not None
                    m_acc = MoeDualGramAccumulator(
                        mspec.num_experts, mspec.hidden_dim, mspec.intermediate_dim, accum_device="cpu", compute_device="cpu",
                    )
                    paired_6 = [
                        (cd.hidden_2d, qd.hidden_2d, qd.top_k_idx, cd.top_k_idx, cd.top_k_weights, qd.top_k_weights)
                        for cd, qd in zip(c_moe, q_moe)
                    ]
                    m_acc.accumulate_gate_up_docs(paired_6, chunk_experts=2)
                    captured[f"L{lid}:H_gu"] = m_acc.H_gu.clone()
                    captured[f"L{lid}:C_gu"] = m_acc.C_gu.clone()
                    captured[f"L{lid}:hits"] = m_acc.hits.clone()
                    captured[f"L{lid}:routing"] = m_acc.routing_summary()

                    w_g = torch.stack([e.gate_proj.weight.detach() for e in mspec.experts_mod])
                    paired_3 = [(cd.hidden_2d, qd.hidden_2d, qd.top_k_idx) for cd, qd in zip(c_moe, q_moe)]
                    ag, bg, hg = accumulate_gram_free_moe_scales(
                        paired_3, w_g, w_g * 0.95, role="gate", compute_device="cpu"
                    )
                    captured[f"L{lid}:moe_gf"] = (ag, bg, hg)

                    c_idx_all = torch.cat([cd.top_k_idx for cd in c_moe], dim=0)
                    s_idx_all = torch.cat([qd.top_k_idx for qd in q_moe], dim=0)
                    c_wt_all = torch.cat([cd.top_k_weights for cd in c_moe], dim=0)
                    s_wt_all = torch.cat([qd.top_k_weights for qd in q_moe], dim=0)
                    captured[f"L{lid}:direct_routing"] = compute_routing_diagnostics(
                        c_idx_all, c_wt_all, s_idx_all, s_wt_all, num_experts=mspec.num_experts
                    )
                    return {}

                run_ordered_layer_subblocks(
                    ctx, targets,
                    on_attn_in=lambda c, q: _cap_dense(targets.attn_in_linears, c, q),
                    on_attn_out=lambda c, q: _cap_dense(targets.attn_out_linears, c, q),
                    on_mlp_in=_cap_moe_in,
                    on_mlp_out=lambda c, q, _cm, _qm: _cap_dense(targets.mlp_out_linears, c, q),
                    apply_int8_aux_in_student=False, advance_streams=True,
                )
                captured[f"L{lid}:clean_out"] = torch.cat([d.clean_hidden_cpu for d in ctx.docs], dim=0)
                captured[f"L{lid}:quant_out"] = torch.cat([d.quant_hidden_cpu for d in ctx.docs], dim=0)
                return {"layer_idx": lid}

            run_dual_stream_layers(
                model=backbone, layers_mod=backbone.layers, layer_pfx="layers", cal_docs=cal_docs,
                device="cpu", on_layer=_on_layer,
                config=SequentialConfig(apply_int8_aux_in_student=False, forward_batch_size=bs),
            )
            return captured

        r1, r4 = _collect(1), _collect(4)
        self.assertEqual(set(r1.keys()), set(r4.keys()))
        for k in sorted(r1.keys()):
            v1, v4 = r1[k], r4[k]
            if isinstance(v1, dict):
                for dk in v1:
                    self.assertAlmostEqual(v1[dk], v4[dk], places=10, msg=f"{k}.{dk}")
            elif isinstance(v1, tuple):
                self.assertEqual(v1[2], v4[2]) if isinstance(v1[2], int) else self.assertTrue(torch.equal(v1[2], v4[2]))
                for idx in (0, 1):
                    self.assertTrue(torch.allclose(v1[idx], v4[idx], atol=1e-5, rtol=1e-5), msg=f"{k}[{idx}]")
            else:
                self.assertTrue(torch.allclose(v1, v4, atol=1e-5, rtol=1e-5), msg=k)


if __name__ == "__main__":
    unittest.main()
