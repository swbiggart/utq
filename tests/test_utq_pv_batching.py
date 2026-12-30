# SPDX-License-Identifier: Apache-2.0
"""Unit tests for batched Stage-1 PV kwargs collation, warm PLE cache, and encoder reuse."""
from __future__ import annotations

import copy
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch
    import torch.nn as nn
    from safetensors.numpy import save_file as save_np_safetensors
except ImportError as exc:
    raise unittest.SkipTest(f"numpy/torch/safetensors not installed: {exc}") from exc

from utq._core.enc_common import _OPTIONAL_PROVENANCE_PACKAGES
from utq.encode.cuda import get_encoder_source_tag
from utq.calibrate.stream import _CapturedLayerCall, _TensorRef
from utq.pv_tuning._lazy_teacher import _get_shared_memmap_ple_class
from utq.pv_tuning._seq_compat import DualStreamDocState
from utq.pv_tuning.config import Stage1Config
from utq.pv_tuning._stage1_cache import PreparedStage1Chunk
from utq.pv_tuning.runner import _pack_uniform_cal_docs
from utq.pv_tuning.stage1_core import _resolve_eval_micro_batch, run_stage1_block_pv
from utq.pv_tuning.stage1_discrete import _CACHED_ENCODERS, _resolve_encoder
from utq.pv_tuning.stage1_helpers import (
    advance_layer_stream,
    can_micro_batch_docs,
    capture_teacher_targets,
    collate_layer_call,
    eval_layer_subset,
    find_layer_router,
    group_batchable_chunks,
)
from utq.pv_tuning.stage2_runtime import _SAFE_LAYER_TENSOR_KWARGS


class _KwargMoeLayer(nn.Module):
    """Synthetic Qwen4-like decoder layer accepting kwargs and emitting 2D or 3D router logits."""

    def __init__(self, dim: int = 16, n_exp: int = 4, *, flat_router: bool = True) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(dim)
        self.ple_emb = nn.Embedding(64, dim)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(dim, dim, bias=False)
        self.self_attn.o_proj = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(dim, n_exp, bias=False)
        self.mlp.down_proj = nn.Linear(dim, dim, bias=False)
        self.flat_router = flat_router

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        cache: object | None = None,
        ple_input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del conv_mask, cache
        cos, sin = position_embeddings
        h = self.input_layernorm(hidden_states)
        h = h * (1.0 + 0.05 * cos[..., : h.shape[-1]] - 0.03 * sin[..., : h.shape[-1]])
        if ple_input_ids is not None:
            h = h + 0.1 * self.ple_emb(ple_input_ids)
        if attention_mask is not None:
            h = h * attention_mask[:, : h.shape[1]].to(dtype=h.dtype).unsqueeze(-1)
        x_r = h.reshape(-1, h.shape[-1]) if self.flat_router else h
        r_logits = self.mlp.gate(x_r)
        r_bias = torch.softmax(r_logits, dim=-1).mean(dim=-1, keepdim=True)
        r_bias = r_bias.reshape(hidden_states.shape[0], hidden_states.shape[1], 1)
        return hidden_states + 0.2 * self.self_attn.o_proj(self.self_attn.q_proj(h)) + 0.1 * self.mlp.down_proj(h) + 0.01 * r_bias


class _TinyKwargModel(nn.Module):
    def __init__(self, n_layers: int = 2, dim: int = 16, *, flat_router: bool = True) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, dim)
        self.model.layers = nn.ModuleList([_KwargMoeLayer(dim=dim, flat_router=flat_router) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        del use_cache
        b, t = input_ids.shape
        cos = torch.linspace(0.1, 0.5, t, device=input_ids.device).view(1, t, 1).expand(1, t, 16)
        sin = torch.linspace(-0.3, 0.4, t, device=input_ids.device).view(1, t, 1).expand(1, t, 16)
        mask = torch.ones((b, t), dtype=torch.int64, device=input_ids.device)
        ple_ids = (input_ids + 3) % 64
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(
                h,
                position_embeddings=(cos, sin),
                attention_mask=mask,
                conv_mask=None,
                cache=None,
                ple_input_ids=ple_ids,
            )
        return h


def _make_kwarg_doc(seq_len: int, dim: int, seed: int, *, n_layers: int = 1, shared_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None) -> DualStreamDocState:
    g = torch.Generator().manual_seed(seed)
    h = torch.randn((1, seq_len, dim), generator=g, dtype=torch.float32)
    if shared_cos_sin is None:
        cos = torch.linspace(0.1, 0.5, seq_len).view(1, seq_len, 1).expand(1, seq_len, dim).clone()
        sin = torch.linspace(-0.3, 0.4, seq_len).view(1, seq_len, 1).expand(1, seq_len, dim).clone()
    else:
        cos, sin = shared_cos_sin
    mask = torch.ones((1, seq_len), dtype=torch.int64)
    if seq_len >= 4 and (seed % 2 == 1):
        mask[0, -1] = 0
    ple_ids = torch.randint(0, 64, (1, seq_len), generator=g, dtype=torch.int64)
    pool = {1: cos, 2: sin, 3: mask, 4: ple_ids}
    lc = _CapturedLayerCall(
        is_kwarg=False,
        args=(),
        kwargs={
            "position_embeddings": (_TensorRef(1), _TensorRef(2)),
            "attention_mask": _TensorRef(3),
            "conv_mask": None,
            "cache": None,
            "ple_input_ids": _TensorRef(4),
        },
    )
    return DualStreamDocState(
        clean_hidden_cpu=h.clone(),
        quant_hidden_cpu=h.clone(),
        tensor_pool=pool,
        layer_calls={lid: copy.copy(lc) for lid in range(n_layers)},
    )


class TestUtqPvBatchingAndPleCache(unittest.TestCase):
    def test_stage2_safe_kwargs_include_qwen4_fields(self) -> None:
        self.assertIn("ple_input_ids", _SAFE_LAYER_TENSOR_KWARGS)
        self.assertIn("conv_mask", _SAFE_LAYER_TENSOR_KWARGS)

    def test_group_batchable_chunks_and_collate_mixed_lengths(self) -> None:
        docs = [
            _make_kwarg_doc(6, 16, 10),
            _make_kwarg_doc(4, 16, 11),
            _make_kwarg_doc(6, 16, 12),
            _make_kwarg_doc(6, 16, 13),
        ]
        self.assertTrue(can_micro_batch_docs(docs, [0, 2, 3], 0))
        self.assertFalse(can_micro_batch_docs(docs, [0, 1], 0))
        chunks = group_batchable_chunks(docs, [0, 1, 2, 3], 0, 2)
        self.assertEqual(chunks, [[0, 2], [3], [1]])

        col = collate_layer_call(docs, [0, 2, 3], 0, torch.device("cpu"))
        self.assertIsNotNone(col)
        assert col is not None
        is_kw, kw = col
        self.assertFalse(is_kw)
        self.assertEqual(tuple(kw["position_embeddings"][0].shape), (1, 6, 16))
        self.assertEqual(tuple(kw["attention_mask"].shape), (3, 6))
        self.assertEqual(tuple(kw["ple_input_ids"].shape), (3, 6))
        self.assertIsNone(kw["conv_mask"])
        self.assertIsNone(kw["cache"])

        # Non-equal cos/sin falls back to per-doc concatenation cleanly.
        alt_cos = docs[2].tensor_pool[1] + 0.5
        docs[2].tensor_pool[1] = alt_cos
        col_cat = collate_layer_call(docs, [0, 2], 0, torch.device("cpu"))
        self.assertIsNotNone(col_cat)
        assert col_cat is not None
        self.assertEqual(tuple(col_cat[1]["position_embeddings"][0].shape), (2, 6, 16))

        # Non-empty positional args remain unbatchable.
        docs_pos = copy.deepcopy(docs)
        docs_pos[0].layer_calls[0] = _CapturedLayerCall(is_kwarg=False, args=(_TensorRef(3),), kwargs={})
        self.assertFalse(can_micro_batch_docs(docs_pos, [0, 2], 0))
        self.assertEqual(group_batchable_chunks(docs_pos, [0, 2, 3], 0, 4), [[0], [2, 3]])

    def test_batched_vs_b1_parity_for_2d_and_3d_router_logits(self) -> None:
        for flat_router in (True, False):
            with self.subTest(flat_router=flat_router):
                torch.manual_seed(7)
                teacher = _KwargMoeLayer(dim=16, n_exp=4, flat_router=flat_router).eval()
                student = copy.deepcopy(teacher)
                with torch.no_grad():
                    student.mlp.down_proj.weight.mul_(0.8)
                docs = [_make_kwarg_doc(6, 16, 20 + i) for i in range(4)]
                t_out_1, t_rl_1 = capture_teacher_targets(teacher, docs, 0, torch.device("cpu"), batch_size=1)
                t_out_b, t_rl_b = capture_teacher_targets(teacher, docs, 0, torch.device("cpu"), batch_size=4)
                for i in range(4):
                    self.assertTrue(torch.allclose(t_out_1[i], t_out_b[i], atol=1e-5, rtol=1e-5))
                    assert t_rl_1[i] is not None and t_rl_b[i] is not None
                    self.assertEqual(tuple(t_rl_1[i].shape), tuple(t_rl_b[i].shape))
                    self.assertTrue(torch.allclose(t_rl_1[i], t_rl_b[i], atol=1e-5, rtol=1e-5))

                r_info = find_layer_router(student)
                loss_b, rkl_b = eval_layer_subset(
                    layer_mod=student, layer_idx=0, docs=docs, indices=[0, 1, 2, 3],
                    teacher_outputs_cpu=t_out_b, teacher_router_logits_cpu=t_rl_b,
                    s_router_info=r_info, routing_kl_weight=0.2, device=torch.device("cpu"), with_grad=False,
                )
                l_sum, r_sum = 0.0, 0.0
                for i in range(4):
                    li, ri = eval_layer_subset(
                        layer_mod=student, layer_idx=0, docs=docs, indices=[i],
                        teacher_outputs_cpu=t_out_1, teacher_router_logits_cpu=t_rl_1,
                        s_router_info=r_info, routing_kl_weight=0.2, device=torch.device("cpu"), with_grad=False,
                    )
                    l_sum += float(li.item())
                    r_sum += float(ri)
                self.assertAlmostEqual(float(loss_b.item()), l_sum / 4.0, places=5)
                self.assertAlmostEqual(float(rkl_b), r_sum / 4.0, places=5)

                docs_adv_1 = copy.deepcopy(docs)
                docs_adv_b = copy.deepcopy(docs)
                advance_layer_stream(student, docs_adv_1, 0, torch.device("cpu"), attr="quant_hidden_cpu", batch_size=1, pop_call=True)
                advance_layer_stream(student, docs_adv_b, 0, torch.device("cpu"), attr="quant_hidden_cpu", batch_size=4, pop_call=True)
                for i in range(4):
                    self.assertNotIn(0, docs_adv_b[i].layer_calls)
                    self.assertTrue(torch.allclose(docs_adv_1[i].quant_hidden_cpu, docs_adv_b[i].quant_hidden_cpu, atol=1e-5, rtol=1e-5))

    def test_run_stage1_block_pv_with_kwargs_converges(self) -> None:
        torch.manual_seed(13)
        teacher = _TinyKwargModel(n_layers=2, dim=16, flat_router=True).eval()
        student = copy.deepcopy(teacher)
        with torch.no_grad():
            for p in student.model.layers.parameters():
                if p.ndim == 2:
                    p.mul_(0.8)
        cal_docs = [torch.randint(0, 64, (1, 6)) for _ in range(6)]
        res = run_stage1_block_pv(
            teacher_model=teacher, student_model=student, cal_docs=cal_docs,
            config=Stage1Config(lr_continuous=5e-2, continuous_steps=5, pv_cycles=0, micro_batch_size=3, deterministic=True),
            device="cpu",
        )
        self.assertEqual(len(res.layers), 2)
        for lr in res.layers:
            self.assertLess(lr.val_loss_after, lr.val_loss_before)

    def test_shared_memmap_ple_warm_id_cache_exact_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            arr0 = np.arange(0, 16 * 8, dtype=np.float32).reshape(16, 8)
            arr1 = np.arange(16 * 8, 32 * 8, dtype=np.float32).reshape(16, 8)
            save_np_safetensors({"model.ple.ngram_embedding.shard_0.weight": arr0}, str(d / "s0.safetensors"))
            save_np_safetensors({"model.ple.ngram_embedding.shard_1.weight": arr1}, str(d / "s1.safetensors"))
            ple_cls = _get_shared_memmap_ple_class()
            ple = ple_cls(d)
            try:
                q_hit = torch.tensor([[0, 5, 16, 23, 5]], dtype=torch.long)
                q_miss = torch.tensor([[0, 31]], dtype=torch.long)
                ref_hit = ple(q_hit).clone()
                ref_miss = ple(q_miss).clone()

                self.assertEqual(ple.warm_id_cache([q_hit], max_rows=32), 4)
                self.assertTrue(torch.equal(ple(q_hit), ref_hit))
                # Oversized cache request skips without clobbering existing cache.
                self.assertEqual(ple.warm_id_cache([torch.arange(32)], max_rows=4), 0)
                self.assertIsNotNone(ple._cache_ids_cpu)
                # Unseen token ID transparently falls back to memmap.
                self.assertTrue(torch.equal(ple(q_miss), ref_miss))
            finally:
                ple.close()
            self.assertIsNone(ple._cache_ids_cpu)
            self.assertIsNone(ple._cache_rows_cpu)

    def test_resolve_encoder_caches_by_device(self) -> None:
        _CACHED_ENCODERS.clear()
        fake_enc = SimpleNamespace(tag="fake")
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "utq.encode.UtqCudaEncoder", return_value=fake_enc
        ) as ctor:
            _d1, e1 = _resolve_encoder("cuda:0", None)
            _d2, e2 = _resolve_encoder("cuda:0", None)
            self.assertIs(e1, fake_enc)
            self.assertIs(e2, fake_enc)
            self.assertEqual(ctor.call_count, 1)
        _CACHED_ENCODERS.clear()

    def test_pack_uniform_cal_docs_mixed_and_passthrough(self) -> None:
        # Uniform-length input passes through verbatim.
        uni = [torch.arange(i, i + 8, dtype=torch.long).unsqueeze(0) for i in range(3)]
        out_uni = _pack_uniform_cal_docs(uni, target_docs=2, seq_len=8, sep_id=99)
        self.assertEqual(len(out_uni), 2)
        self.assertTrue(torch.equal(out_uni[0], uni[0]))
        self.assertTrue(torch.equal(out_uni[1], uni[1]))

        # Mixed-length input preserves full-length docs and packs short docs with sep_id.
        d_full = torch.full((1, 8), 10, dtype=torch.long)
        d_s1 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        d_s2 = torch.tensor([[5, 6, 7]], dtype=torch.long)
        d_s3 = torch.tensor([[8, 9]], dtype=torch.long)
        out_mix = _pack_uniform_cal_docs([d_full, d_s1, d_s2, d_s3], target_docs=4, seq_len=8, sep_id=99)
        self.assertEqual(len(out_mix), 2)
        self.assertTrue(all(tuple(x.shape) == (1, 8) for x in out_mix))
        self.assertTrue(torch.equal(out_mix[0], d_full))
        self.assertEqual(out_mix[1][0].tolist(), [1, 2, 3, 4, 99, 5, 6, 7])

        # Tiny corpus (< 2 full chunks) falls back cleanly to original docs.
        tiny = [torch.tensor([[1, 2, 3]], dtype=torch.long), torch.tensor([[4, 5]], dtype=torch.long)]
        out_tiny = _pack_uniform_cal_docs(tiny, target_docs=2, seq_len=8, sep_id=99)
        self.assertEqual(len(out_tiny), 2)
        self.assertTrue(torch.equal(out_tiny[0], tiny[0]))

    def test_prepared_chunk_parity_and_native_teacher_dtype(self) -> None:
        torch.manual_seed(17)
        teacher = _KwargMoeLayer(dim=16, n_exp=4, flat_router=True).to(dtype=torch.bfloat16).eval()
        student = copy.deepcopy(teacher)
        with torch.no_grad():
            student.mlp.down_proj.weight.mul_(0.85)
        docs = [_make_kwarg_doc(6, 16, 40 + i) for i in range(2)]
        for d in docs:
            d.clean_hidden_cpu = d.clean_hidden_cpu.to(dtype=torch.bfloat16)
            d.quant_hidden_cpu = d.quant_hidden_cpu.to(dtype=torch.bfloat16)
            d.tensor_pool[1] = d.tensor_pool[1].to(dtype=torch.bfloat16)
            d.tensor_pool[2] = d.tensor_pool[2].to(dtype=torch.bfloat16)

        t_out, t_rl = capture_teacher_targets(teacher, docs, 0, torch.device("cpu"), batch_size=2)
        self.assertEqual(t_out[0].dtype, torch.bfloat16)
        self.assertEqual(t_out[1].dtype, torch.bfloat16)

        ri = find_layer_router(student)
        loss_ref, rkl_ref = eval_layer_subset(
            layer_mod=student, layer_idx=0, docs=docs, indices=[0, 1],
            teacher_outputs_cpu=t_out, teacher_router_logits_cpu=t_rl,
            s_router_info=ri, routing_kl_weight=0.15, device=torch.device("cpu"), with_grad=False,
        )
        col = collate_layer_call(docs, [0, 1], 0, torch.device("cpu"))
        assert col is not None
        prep = PreparedStage1Chunk(
            h_dev=torch.cat([docs[0].quant_hidden_cpu, docs[1].quant_hidden_cpu], dim=0),
            y_t_dev=torch.cat([t_out[0], t_out[1]], dim=0),
            t_rl_dev=torch.cat([t_rl[0], t_rl[1]], dim=0),
            is_kw=bool(col[0]),
            kw_dev=dict(col[1]),
        )
        loss_prep, rkl_prep = eval_layer_subset(
            layer_mod=student, layer_idx=0, docs=docs, indices=[0, 1],
            teacher_outputs_cpu=t_out, teacher_router_logits_cpu=t_rl,
            s_router_info=ri, routing_kl_weight=0.15, device=torch.device("cpu"),
            with_grad=False, prepared_chunk=prep,
        )
        self.assertAlmostEqual(float(loss_ref.item()), float(loss_prep.item()), places=6)
        self.assertAlmostEqual(float(rkl_ref), float(rkl_prep), places=6)

    def test_encoder_tag_unaffected_by_pv_tuning_changes(self) -> None:
        self.assertNotIn("pv_tuning", _OPTIONAL_PROVENANCE_PACKAGES)
        tag = get_encoder_source_tag()
        self.assertIsInstance(tag, str)
        self.assertGreaterEqual(len(tag), 8)

    def test_non_none_tensor_cache_is_unbatchable(self) -> None:
        docs = [_make_kwarg_doc(6, 16, 50), _make_kwarg_doc(6, 16, 51)]
        docs[0].tensor_pool[9] = torch.zeros((1, 6, 16))
        docs[0].layer_calls[0].kwargs["cache"] = _TensorRef(9)
        self.assertFalse(can_micro_batch_docs(docs, [0, 1], 0))
        self.assertEqual(group_batchable_chunks(docs, [0, 1], 0, 4), [[0], [1]])

    def test_resolve_eval_micro_batch_honors_explicit_small_and_live_free_vram(self) -> None:
        dev = torch.device("cuda:0")
        props = SimpleNamespace(total_memory=96 * (1024**3))
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=props),
            mock.patch("torch.cuda.mem_get_info", return_value=(90 * (1024**3), 96 * (1024**3))),
            mock.patch("torch.cuda.memory_allocated", return_value=0),
        ):
            self.assertEqual(_resolve_eval_micro_batch(1, 1, dev, 60.0), 1)
            self.assertEqual(_resolve_eval_micro_batch(2, 2, dev, 60.0), 2)
            self.assertEqual(_resolve_eval_micro_batch(4, 4, dev, 60.0), 16)
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=props),
            mock.patch("torch.cuda.mem_get_info", return_value=(10 * (1024**3), 96 * (1024**3))),
            mock.patch("torch.cuda.memory_allocated", return_value=0),
        ):
            self.assertEqual(_resolve_eval_micro_batch(4, 4, dev, 60.0), 4)

    def test_stage1_chunk_cache_budget_accounts_for_allocated_vram(self) -> None:
        from utq.pv_tuning._stage1_cache import resolve_stage1_chunk_cache_budgets

        dev = torch.device("cuda:0")
        # 60 GiB free on device, but ceiling=48 GiB with 30 GiB already allocated -> 18 GiB headroom (< 20 GiB).
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.mem_get_info", return_value=(60 * (1024**3), 96 * (1024**3))),
            mock.patch("torch.cuda.memory_allocated", return_value=30 * (1024**3)),
        ):
            self.assertEqual(resolve_stage1_chunk_cache_budgets(dev, 48.0), (1, 0, 0))
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.mem_get_info", return_value=(60 * (1024**3), 96 * (1024**3))),
            mock.patch("torch.cuda.memory_allocated", return_value=4 * (1024**3)),
        ):
            self.assertEqual(resolve_stage1_chunk_cache_budgets(dev, 48.0), (8, 6 * (1 << 30), 12 * (1 << 30)))


if __name__ == "__main__":
    unittest.main()
