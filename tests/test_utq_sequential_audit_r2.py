# SPDX-License-Identifier: Apache-2.0
"""Regression tests for sequential QEP storage safety, host/VRAM budgeting, geometry locks, and atomic I/O."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._core.paths import read_safetensors_header  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    default_codebook_for_bpw_x2,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq.sequential import (  # noqa: E402
    HEAL_META_SIG,
    DualStreamDocState,
    MoeDualGramAccumulator,
    QepHyperparams,
    SequentialConfig,
    capture_dual_stream_docs,
    capture_moe_routing_pass,
    compute_stream_bytes_cpu,
    discover_sequential_layer_targets,
    encode_weight_qep,
    group_student_moe_tokens,
    normalize_and_shrink_gram_and_cross,
    replay_dual_stream_with_weights,
    run_ordered_layer_subblocks,
    select_dual_moe_accum_device,
    swap_layer_weights_inplace,
    transactional_weight_swap,
    write_healed_shard_atomic,
)
from utq.sequential.hooks import _parse_router_output  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_dense_shard(
    path: pathlib.Path, *, prefix: str = "model.layers.0.self_attn.q_proj",
    orig_rows: int = 48, pad_rows: int = 64, cols: int = 128, rate_x2: int = 8, scale_val: float = 0.25,
) -> pathlib.Path:
    import torch

    cid = default_codebook_for_bpw_x2(rate_x2)
    trellis = torch.zeros((pad_rows // 32, cols // 8, 4 * rate_x2), dtype=torch.int32).view(torch.uint32)
    scales = torch.zeros((pad_rows,), dtype=torch.float32)
    scales[:orig_rows] = float(scale_val)
    signs = torch.zeros((cols // 32,), dtype=torch.int32).view(torch.uint32)
    orig_shapes = {prefix: [orig_rows, cols]} if orig_rows != pad_rows else {}
    meta = {
        "schema_version": "utq.v1", "format": "utq.v1", "format_version": "1", "min_reader_version": "1",
        "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
        "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": "lsb_ring", "layer_idx": "0",
        "model_dir_name": "dense-test", "model_fingerprint": "mfp-dense", "weight_content_fp": "wfp-dense",
        "scope": "all", "adapter": "hf_generic", "seed": "0x55545131", "damp": "0.001", "block_ldl": "8",
        "warm_steps": "64", "used_hessian": "true", "used_hessian_all": "true", "hessian_mode": "per_expert",
        "hessian_fingerprint": "wave:base123", "encoder_tag": "180aba4c4653",
        "bpw_x2": str(rate_x2), "codebook_id": str(cid),
        "codebook_map_json": json.dumps({prefix: cid}), "bpw_x2_map_json": json.dumps({prefix: rate_x2}),
        "kind_map_json": json.dumps({prefix: "dense"}),
        "targets_json": json.dumps([{
            "prefix": prefix, "orig_shape": [orig_rows, cols], "padded_shape": [pad_rows, cols],
            "bpw_x2": rate_x2, "codebook_id": cid, "snr_db": 20.0, "h_err_pct": 1.0,
            "tb_closed": 10, "tb_fallback": 0, "used_hessian": True, "hessian_mode": "per_expert",
        }]),
    }
    if orig_shapes:
        meta["orig_shapes_json"] = json.dumps(orig_shapes)
    specs = [
        TensorWriteSpec(f"{prefix}.trellis", "U32", list(trellis.shape), trellis),
        TensorWriteSpec(f"{prefix}.scales", "F32", list(scales.shape), scales),
        TensorWriteSpec(f"{prefix}.signs", "U32", list(signs.shape), signs),
    ]
    write_aligned_safetensors_streaming(path, specs, metadata=meta, align=UTQ_ALIGN)
    verify_utq_safetensors(path, strict_utq=True, strict_align=True)
    return path


def _build_two_layer_attn_model() -> tuple[object, object]:
    import torch
    import torch.nn as nn

    class _AttnLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.out_proj = nn.Linear(d, d, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
            return hidden_states + self.out_proj(self.o_proj(torch.tanh(q + k) * v))

    class _TinyModel(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, d)
            self.layers = nn.ModuleList([_AttnLayer(d), _AttnLayer(d)])

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            del use_cache
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h

    torch.manual_seed(11)
    model = _TinyModel()
    return model, model.layers


class TestUtqSequentialAuditR2(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_overlapping_storage_rejected_disjoint_allowed_and_snapshot_first(self) -> None:
        import torch
        import torch.nn as nn

        class _ViewLayer(nn.Module):
            def __init__(self, p1: nn.Parameter, p2: nn.Parameter) -> None:
                super().__init__()
                self.a, self.b = p1, p2

        base = torch.arange(6.0).reshape(3, 2)
        orig = base.clone()
        layer_ov = _ViewLayer(nn.Parameter(base[:2]), nn.Parameter(base[1:]))
        with self.assertRaisesRegex(ValueError, "Overlapping parameter storage"):
            with transactional_weight_swap(layer_ov, {"a": torch.full((2, 2), 11.0), "b": torch.full((2, 2), 22.0)}):
                pass
        self.assertTrue(torch.equal(base, orig))

        disjoint_base = torch.arange(8.0).reshape(4, 2)
        disjoint_orig = disjoint_base.clone()
        layer_dj = _ViewLayer(nn.Parameter(disjoint_base[:2]), nn.Parameter(disjoint_base[2:]))
        with transactional_weight_swap(layer_dj, {"a": torch.full((2, 2), 11.0), "b": torch.full((2, 2), 22.0)}):
            self.assertEqual(float(layer_dj.a[0, 0].item()), 11.0)
            self.assertEqual(float(layer_dj.b[0, 0].item()), 22.0)
        self.assertTrue(torch.equal(disjoint_base, disjoint_orig))

        class _SnapCheckLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p0 = nn.Parameter(torch.full((2, 2), 3.0))
                self.p1 = nn.Parameter(torch.full((2, 2), 5.0))

        slayer = _SnapCheckLayer()
        events: list[str] = []
        orig_copy, orig_clone = torch.Tensor.copy_, torch.Tensor.clone

        def _track_clone(self_t: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            events.append("clone")
            return orig_clone(self_t, *args, **kwargs)

        def _track_copy(self_t: torch.Tensor, src: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            events.append("copy")
            return orig_copy(self_t, src, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "clone", _track_clone), mock.patch.object(torch.Tensor, "copy_", _track_copy):
            snaps = swap_layer_weights_inplace(slayer, {"p0": torch.full((2, 2), 7.0), "p1": torch.full((2, 2), 9.0)})
        self.assertEqual(events[:4], ["clone", "clone", "copy", "copy"])
        self.assertEqual((float(snaps["p0"][0, 0].item()), float(snaps["p1"][0, 0].item())), (3.0, 5.0))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_callback_staging_never_leaks_student_weights_into_teacher(self) -> None:
        import torch

        model, layers_mod = _build_two_layer_attn_model()
        cal_docs = [torch.randint(0, 32, (1, 5), dtype=torch.long) for _ in range(2)]
        orig_q0, orig_k0 = layers_mod[0].q_proj.weight.detach().clone(), layers_mod[0].k_proj.weight.detach().clone()
        pert_q0, zero_k0 = -2.0 * orig_q0, torch.zeros_like(orig_k0)
        observed: dict[str, bool] = {}

        def _on_done(lid: int, ctx: object, nc: list[object], _nq: list[object]) -> None:
            if lid != 0:
                return
            ctx.stage_student_weights({"k_proj": zero_k0})
            st_out = ctx.run_student_pass()
            observed["student_saw_zero_k"] = bool(torch.equal(ctx.layer_mod.k_proj.weight, orig_k0)) and any(
                float((a - b).abs().max().item()) > 1e-4 for a, b in zip(st_out, nc)
            )
            cl1, cl2 = ctx.run_clean_pass(), ctx.run_clean_pass()
            observed["clean1_exact"] = all(torch.allclose(a, b) for a, b in zip(cl1, nc))
            observed["clean2_exact"] = all(torch.allclose(a, b) for a, b in zip(cl2, nc))
            ctx.set_student_weights({})
            id_out = ctx.run_student_pass()
            observed["empty_student_runs_clean"] = (
                all(torch.allclose(a, b) for a, b in zip(id_out, nc))
                and bool(torch.equal(ctx.layer_mod.q_proj.weight, pert_q0))
                and bool(torch.equal(ctx.layer_mod.k_proj.weight, orig_k0))
            )
            ctx.stage_student_weights({"k_proj": zero_k0})
            raise RuntimeError("abort inside callback")

        with self.assertRaisesRegex(RuntimeError, "abort inside callback"):
            replay_dual_stream_with_weights(
                model=model, layers_mod=layers_mod, layer_pfx="layers", cal_docs=cal_docs,
                device=torch.device("cpu"), student_weights_by_layer={0: {"q_proj": pert_q0}},
                config=SequentialConfig(apply_int8_aux_in_student=False),
                on_layer_done=_on_done, allow_extra_stream_copies=True,
            )
        self.assertTrue(all(observed.values()), observed)
        self.assertTrue(torch.equal(layers_mod[0].q_proj.weight, orig_q0))
        self.assertTrue(torch.equal(layers_mod[0].k_proj.weight, orig_k0))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_stream_memory_bounds_individual_advancement_and_detach(self) -> None:
        import torch

        model, layers_mod = _build_two_layer_attn_model()
        cal_docs = [torch.randint(0, 32, (1, 5), dtype=torch.long) for _ in range(2)]
        docs = capture_dual_stream_docs(
            model=model, layers_mod=layers_mod, layer_pfx="layers", max_stream_lid=1, cal_docs=cal_docs
        )
        single_bytes = sum(int(d.clean_hidden_cpu.numel() * d.clean_hidden_cpu.element_size()) for d in docs)
        self.assertIs(docs[0].clean_hidden_cpu, docs[0].quant_hidden_cpu)
        self.assertEqual(compute_stream_bytes_cpu(docs), single_bytes)

        seen_ready: list[int] = []
        replay_dual_stream_with_weights(
            model=model, layers_mod=layers_mod, layer_pfx="layers", cal_docs=cal_docs,
            device=torch.device("cpu"), student_weights_by_layer={},
            config=SequentialConfig(apply_int8_aux_in_student=False),
            on_layer_ready=lambda lid, ctx: (
                seen_ready.append(ctx.stream_bytes_cpu()) if lid == 0 else None,
                ctx.advance_clean_inplace() if lid == 0 else ctx.advance_student_inplace(),
                ctx.advance_student_inplace() if lid == 0 else ctx.advance_clean_inplace(),
            ),
        )
        self.assertEqual(seen_ready, [single_bytes])

        with self.assertRaisesRegex(MemoryError, "4 simultaneous stream copies"):
            replay_dual_stream_with_weights(
                model=model, layers_mod=layers_mod, layer_pfx="layers", cal_docs=cal_docs,
                device=torch.device("cpu"), student_weights_by_layer={},
                config=SequentialConfig(apply_int8_aux_in_student=False),
                max_callback_stream_bytes=1, on_layer_done=lambda *_args: None,
            )

        with self.assertRaisesRegex(RuntimeError, "already advanced"):
            replay_dual_stream_with_weights(
                model=model, layers_mod=layers_mod, layer_pfx="layers", cal_docs=cal_docs,
                device=torch.device("cpu"), student_weights_by_layer={},
                config=SequentialConfig(apply_int8_aux_in_student=False),
                on_layer_ready=lambda lid, ctx: (ctx.advance_clean_inplace(), ctx.advance_clean_inplace()) if lid == 0 else None,
            )

        grad_docs: list[object] = []

        def _commit_with_grad(lid: int, ctx: object, nc: list[object], nq: list[object]) -> None:
            if lid == 0:
                nc[0] = nc[0].detach().requires_grad_(True) * 2.0
                nq[0] = nq[0].detach().requires_grad_(True) * 3.0
                grad_docs.append(ctx.docs[0])

        replay_dual_stream_with_weights(
            model=model, layers_mod=layers_mod, layer_pfx="layers", cal_docs=cal_docs,
            device=torch.device("cpu"), student_weights_by_layer={},
            config=SequentialConfig(apply_int8_aux_in_student=False),
            allow_extra_stream_copies=True, on_layer_done=_commit_with_grad,
        )
        self.assertIsNone(grad_docs[0].clean_hidden_cpu.grad_fn)
        self.assertIsNone(grad_docs[0].quant_hidden_cpu.grad_fn)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_vram_selector_inplace_norm_chunked_accum_and_nan_hits(self) -> None:
        import torch

        fake_param = SimpleNamespace(device=torch.device("cuda", 0))
        fake_mod = SimpleNamespace(parameters=lambda: iter([fake_param]))
        mspec = SimpleNamespace(num_experts=256, hidden_dim=2048, intermediate_dim=512)
        with mock.patch("torch.cuda.is_available", return_value=True):
            dev_27 = select_dual_moe_accum_device(fake_mod, mspec, free_vram_by_dev={0: 27 * (1024**3)})
            dev_48 = select_dual_moe_accum_device(fake_mod, mspec, free_vram_by_dev={0: 48 * (1024**3)})
            dev_27_ip = select_dual_moe_accum_device(
                fake_mod, mspec, free_vram_by_dev={0: 27 * (1024**3)}, staged_phases=True, in_place_normalize=True,
            )
        self.assertEqual((dev_27, dev_48, dev_27_ip), (torch.device("cpu"), torch.device("cuda", 0), torch.device("cuda", 0)))

        torch.manual_seed(3)
        x = torch.randn(4, 10, 6)
        h_raw = torch.einsum("eti,etj->eij", x, x).to(torch.float64)
        c_raw = (h_raw * 0.1).clone()
        hits = torch.tensor([10.0, 0.0, 5.0, 2.0], dtype=torch.float64)
        h_ref, c_ref = normalize_and_shrink_gram_and_cross(h_raw, c_raw, hits, chunk_experts=2)
        h_buf, c_buf = h_raw.clone(), c_raw.clone()
        h_ptr, c_ptr = h_buf.data_ptr(), c_buf.data_ptr()
        h_ip, c_ip = normalize_and_shrink_gram_and_cross(h_buf, c_buf, hits, chunk_experts=2, in_place=True)
        self.assertEqual((h_ip.data_ptr(), c_ip.data_ptr()), (h_ptr, c_ptr))
        self.assertTrue(torch.allclose(h_ip, h_ref, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(c_ip, c_ref, atol=1e-12, rtol=1e-12))

        with self.assertRaisesRegex(ValueError, "non-finite"):
            normalize_and_shrink_gram_and_cross(h_raw[0], c_raw[0], float("nan"))
        with self.assertRaisesRegex(ValueError, "hits must be >= 0"):
            normalize_and_shrink_gram_and_cross(h_raw[0], c_raw[0], -1.0)
        with self.assertRaisesRegex(ValueError, "hits must be >= 0"):
            normalize_and_shrink_gram_and_cross(h_raw, c_raw, torch.tensor([1.0, -1.0, 2.0, 3.0]))

        acc1, acc2 = MoeDualGramAccumulator(4, 6, 4), MoeDualGramAccumulator(4, 6, 4)
        docs = [
            (torch.randn(5, 6), torch.randn(5, 6), torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3], [1, 3]])),
            (torch.randn(4, 6), torch.randn(4, 6), torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3]])),
        ]
        wg_c, wu_c, wg_q, wu_q = torch.randn(4, 4, 6), torch.randn(4, 4, 6), torch.randn(4, 4, 6), torch.randn(4, 4, 6)
        for xc, xq, si in docs:
            acc1.accumulate_gate_up_doc(xc, xq, si)
        acc1.accumulate_down_docs(docs, wg_c, wu_c, wg_q, wu_q, chunk_experts=2)
        acc2.accumulate_gate_up_docs(docs, chunk_experts=2)
        acc2.accumulate_down_docs(docs, wg_c, wu_c, wg_q, wu_q, chunk_experts=2)
        for a, b in ((acc1.H_gu, acc2.H_gu), (acc1.C_gu, acc2.C_gu), (acc1.H_dn, acc2.H_dn), (acc1.C_dn, acc2.C_dn)):
            self.assertTrue(torch.allclose(a, b, atol=1e-12, rtol=1e-12))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_dense_geometry_lock_heal_sig_validation_and_real_hardlink_atomic_replace(self) -> None:
        import torch

        pfx = "model.layers.0.self_attn.q_proj"
        with tempfile.TemporaryDirectory() as td:
            src_p = _make_dense_shard(pathlib.Path(td) / "L000.safetensors", prefix=pfx, orig_rows=48, pad_rows=64)
            link_p = pathlib.Path(td) / "L000.hardlink.safetensors"
            os.link(src_p, link_p)
            orig_inode, orig_sha = os.stat(src_p).st_ino, _sha256_file(link_p)

            for bad_sig in (None, 123, "   "):
                with self.assertRaisesRegex(ValueError, HEAL_META_SIG):
                    write_healed_shard_atomic(
                        src_p, pathlib.Path(td) / "bad.safetensors", scale_updates={}, heal_meta={HEAL_META_SIG: bad_sig},
                    )

            bad_shrink = SimpleNamespace(
                trellis_i32=torch.zeros((2, 16, 32), dtype=torch.int32).view(torch.uint32),
                s_row_eff_f32=torch.ones((64,), dtype=torch.float32),
                su_i32=torch.zeros((4,), dtype=torch.int32).view(torch.uint32),
                orig_shape=[32, 128], padded_shape=[64, 128], cb_id=default_codebook_for_bpw_x2(8), rate_x2=8,
            )
            with self.assertRaisesRegex(ValueError, "orig_shape mismatch"):
                write_healed_shard_atomic(
                    src_p, pathlib.Path(td) / "shrink.safetensors", scale_updates={},
                    dense_tensor_updates={pfx: bad_shrink}, heal_meta={HEAL_META_SIG: "sig1234567890abcd"},
                )

            bad_expand = SimpleNamespace(**{**bad_shrink.__dict__, "orig_shape": [64, 128]})
            with self.assertRaisesRegex(ValueError, "orig_shape mismatch"):
                write_healed_shard_atomic(
                    src_p, pathlib.Path(td) / "expand.safetensors", scale_updates={},
                    dense_tensor_updates={pfx: bad_expand}, heal_meta={HEAL_META_SIG: "sig1234567890abcd"},
                )

            cid_12 = default_codebook_for_bpw_x2(12)
            rate_change = SimpleNamespace(
                trellis_i32=torch.zeros((2, 16, 48), dtype=torch.int32).view(torch.uint32),
                s_row_eff_f32=torch.cat([torch.full((48,), 0.5), torch.zeros((16,))]).to(torch.float32),
                su_i32=torch.zeros((4,), dtype=torch.int32).view(torch.uint32),
                orig_shape=[48, 128], padded_shape=[64, 128], cb_id=cid_12, rate_x2=12,
            )
            res = write_healed_shard_atomic(
                src_p, src_p, scale_updates={},
                dense_tensor_updates={pfx: rate_change}, heal_meta={HEAL_META_SIG: "sig_rate_12345678"},
            )
            self.assertEqual(res["path"], str(src_p))
            self.assertNotEqual(os.stat(src_p).st_ino, orig_inode)
            self.assertEqual(_sha256_file(link_p), orig_sha)
            verify_utq_safetensors(src_p, strict_utq=True, strict_align=True)
            hdr, _, _ = read_safetensors_header(src_p)
            self.assertEqual(hdr["__metadata__"]["bpw_x2_map_json"], json.dumps({pfx: 12}, separators=(",", ":")))
            self.assertEqual(list(pathlib.Path(td).glob("*.heal.tmp")), [])

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_aux_policy_consistency_router_bounds_and_legacy_post_act_rejection(self) -> None:
        import torch

        model, layers_mod = _build_two_layer_attn_model()
        cal_docs = [torch.randint(0, 32, (1, 5), dtype=torch.long) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "disagrees with config"):
            replay_dual_stream_with_weights(
                model=model, layers_mod=layers_mod, layer_pfx="layers", cal_docs=cal_docs,
                device=torch.device("cpu"), student_weights_by_layer={},
                apply_int8_aux_in_student=True, config=SequentialConfig(apply_int8_aux_in_student=False),
            )

        out_no_aux: list[torch.Tensor] = []
        replay_dual_stream_with_weights(
            model=model, layers_mod=layers_mod, layer_pfx="layers", cal_docs=cal_docs,
            device=torch.device("cpu"), student_weights_by_layer={},
            config=SequentialConfig(apply_int8_aux_in_student=False), allow_extra_stream_copies=True,
            on_layer_done=lambda lid, _c, nc, nq: out_no_aux.append((nc[0] - nq[0]).abs().max()) if lid == 0 else None,
        )
        self.assertEqual(float(out_no_aux[0].item()), 0.0)

        bad_idx = torch.tensor([[[0, 1, 2, 3, 999]]], dtype=torch.int64)
        bad_wt = torch.ones_like(bad_idx, dtype=torch.float32)
        logits = torch.zeros((1, 1, 4), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "invalid slot count|slots"):
            _parse_router_output((bad_wt, bad_idx), num_experts=4, top_k=2)
        with self.assertRaisesRegex(ValueError, "invalid slot count|slots"):
            _parse_router_output((logits, bad_wt, bad_idx), num_experts=4, top_k=2)
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            _parse_router_output((bad_wt[..., :2], torch.tensor([[[0, 999]]])), num_experts=4, top_k=2)
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            group_student_moe_tokens(torch.randn(2, 4), torch.randn(2, 4), torch.tensor([[0, 999], [1, 2]]), 4, 4)

        class _FakeStacked(torch.nn.Module):
            def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                return x

        fake_st = _FakeStacked()
        mspec = SimpleNamespace(
            layout="stacked", experts_pfx="mlp.experts", experts_mod=fake_st,
            parent_mod=SimpleNamespace(top_k=2), num_experts=4, hidden_dim=4,
        )
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            capture_moe_routing_pass(mspec, lambda: fake_st(torch.randn(1, 4), torch.tensor([[0, 999]])), top_k=2)

        with self.assertRaisesRegex(ValueError, "legacy_parity=True cannot be combined with post_act_up_refit=True"):
            encode_weight_qep(
                enc=object(), W_ref=torch.randn(4, 4), H_tilde=torch.eye(4), C=None, su_f32=torch.ones(4),
                rate_x2=8, hyperparams=QepHyperparams(post_act_up_refit=True), legacy_parity=True,
            )

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_r3_regressions_abs_spans_storage_bytes_streaming_and_policy(self) -> None:
        import gc
        import weakref
        import torch
        import torch.nn as nn
        from utq.sequential import accumulators as acc_mod

        class _BufLayer(nn.Module):
            def __init__(self, p1: nn.Parameter, p2: nn.Parameter) -> None:
                super().__init__()
                self.a, self.b = p1, p2

        raw_buf = bytearray(24)
        p_a = nn.Parameter(torch.frombuffer(raw_buf, dtype=torch.float32, count=4, offset=0))
        p_b = nn.Parameter(torch.frombuffer(raw_buf, dtype=torch.float32, count=4, offset=8))
        orig_raw = bytes(raw_buf)
        with self.assertRaisesRegex(ValueError, "Overlapping parameter storage"):
            with transactional_weight_swap(_BufLayer(p_a, p_b), {"a": torch.full((4,), 11.0), "b": torch.full((4,), 22.0)}):
                pass
        self.assertEqual(bytes(raw_buf), orig_raw)

        t_pair = torch.stack([torch.zeros((1, 2, 32)), torch.ones((1, 2, 32))]).unbind()
        full_nbytes = int(t_pair[0].untyped_storage().nbytes())
        d_view = DualStreamDocState(clean_hidden_cpu=t_pair[0], quant_hidden_cpu=t_pair[1], tensor_pool={}, layer_calls={})
        self.assertEqual(compute_stream_bytes_cpu([d_view]), full_nbytes)
        model, layers_mod = _build_two_layer_attn_model()
        cal_docs = [torch.randint(0, 32, (1, 5), dtype=torch.long) for _ in range(1)]
        with self.assertRaisesRegex(MemoryError, "4 simultaneous stream copies"):
            replay_dual_stream_with_weights(
                model=model, layers_mod=layers_mod, layer_pfx="layers", cal_docs=cal_docs,
                device=torch.device("cpu"), student_weights_by_layer={},
                config=SequentialConfig(apply_int8_aux_in_student=False),
                max_callback_stream_bytes=full_nbytes - 1, on_layer_done=lambda *_a: None,
            )

        fake_param = SimpleNamespace(device=torch.device("cuda", 0))
        fake_mod = SimpleNamespace(parameters=lambda: iter([fake_param]))
        mspec = SimpleNamespace(num_experts=256, hidden_dim=2048, intermediate_dim=512)
        with mock.patch("torch.cuda.is_available", return_value=True):
            dev_0 = select_dual_moe_accum_device(
                fake_mod, mspec, free_vram_by_dev={0: 27 * (1024**3)}, chunk_experts=0, staged_phases=True, in_place_normalize=True,
            )
            dev_256 = select_dual_moe_accum_device(
                fake_mod, mspec, free_vram_by_dev={0: 27 * (1024**3)}, chunk_experts=256, staged_phases=True, in_place_normalize=True,
            )
        self.assertEqual((dev_0, dev_0), (torch.device("cpu"), dev_256))

        orig_group = acc_mod.group_student_moe_tokens
        m_docs = [(torch.randn(3, 4), torch.randn(3, 4), torch.tensor([[0, 1], [1, 2], [2, 3]])) for _ in range(5)]
        wg, wu = torch.randn(4, 4, 4), torch.randn(4, 4, 4)

        def _measure_max_live_docs(fn: object) -> int:
            live_pairs: list[tuple[object, object]] = []
            peak = 0

            def _counting_group(*args: object, **kwargs: object):
                nonlocal peak
                out = orig_group(*args, **kwargs)
                gc.collect()
                alive = sum(1 for r0, r1 in live_pairs if r0() is not None or r1() is not None)
                peak = max(peak, alive + 1)
                live_pairs.append((weakref.ref(out[0]), weakref.ref(out[1])))
                return out

            with mock.patch.object(acc_mod, "group_student_moe_tokens", _counting_group):
                fn()
            return peak

        acc_x = MoeDualGramAccumulator(4, 4, 4, accum_device=torch.device("cpu"), compute_device=torch.device("cpu:0"))
        acc_x.accum_device, acc_x.compute_device = torch.device("cpu"), torch.device("cpu:0")
        acc_s = MoeDualGramAccumulator(4, 4, 4, accum_device=torch.device("cpu"), compute_device=torch.device("cpu"))
        for label, fn in (
            ("x_gu", lambda: acc_x.accumulate_gate_up_docs(m_docs, chunk_experts=2)),
            ("x_dn", lambda: acc_x.accumulate_down_docs(m_docs, wg, wu, wg, wu, chunk_experts=2)),
            ("s_gu", lambda: acc_s.accumulate_gate_up_docs(m_docs, chunk_experts=2)),
            ("s_dn", lambda: acc_s.accumulate_down_docs(m_docs, wg, wu, wg, wu, chunk_experts=2)),
        ):
            self.assertLessEqual(_measure_max_live_docs(fn), 1, label)

        pfx = "model.layers.0.self_attn.q_proj"
        with tempfile.TemporaryDirectory() as td:
            src_p = _make_dense_shard(pathlib.Path(td) / "L000.safetensors", prefix=pfx, orig_rows=48, pad_rows=64)
            bad_spec = TensorWriteSpec(f"{pfx}.trellis", "U32", [2, 16, 48], torch.zeros((2, 16, 48), dtype=torch.int32).view(torch.uint32))
            with self.assertRaisesRegex(ValueError, "shape change rejected"):
                write_healed_shard_atomic(
                    src_p, pathlib.Path(td) / "bad_w.safetensors", scale_updates={},
                    dense_tensor_updates={f"{pfx}.trellis": bad_spec}, heal_meta={HEAL_META_SIG: "sig_bad_w_1234"},
                )
            cid_12 = default_codebook_for_bpw_x2(12)
            qres_12 = SimpleNamespace(
                trellis_i32=torch.zeros((2, 16, 48), dtype=torch.int32).view(torch.uint32),
                s_row_eff_f32=torch.cat([torch.full((48,), 0.5), torch.zeros((16,))]).to(torch.float32),
                su_i32=torch.zeros((4,), dtype=torch.int32).view(torch.uint32),
                orig_shape=[48, 128], padded_shape=[64, 128], cb_id=cid_12, rate_x2=12,
            )
            out_12 = pathlib.Path(td) / "out_12.safetensors"
            write_healed_shard_atomic(
                src_p, out_12, scale_updates={}, dense_tensor_updates={pfx: qres_12}, heal_meta={HEAL_META_SIG: "sig_sync_12345"},
            )
            hdr12, _, _ = read_safetensors_header(out_12)
            trec12 = json.loads(hdr12["__metadata__"]["targets_json"])[0]
            self.assertEqual((trec12["bpw_x2"], trec12["codebook_id"]), (12, cid_12))

            bad_tgt_p = pathlib.Path(td) / "bad_tgt.safetensors"
            _make_dense_shard(bad_tgt_p, prefix=pfx, orig_rows=48, pad_rows=64)
            bhdr, bd0, _ = read_safetensors_header(bad_tgt_p)
            bt = json.loads(bhdr["__metadata__"]["targets_json"])
            with bad_tgt_p.open("rb") as sf:
                sf.seek(bd0)
                raw_data = sf.read()
            for bad_psh in ([32, 128], "32x128"):
                bt[0]["padded_shape"] = bad_psh
                bhdr["__metadata__"]["targets_json"] = json.dumps(bt)
                hb = json.dumps(bhdr, separators=(",", ":")).encode("utf-8")
                hb_p = hb + b" " * ((8 - ((len(hb) + 8) % 8)) % 8)
                bad_tgt_p.write_bytes(struct.pack("<Q", len(hb_p)) + hb_p + raw_data)
                with self.assertRaisesRegex(ValueError, "padded geometry"):
                    write_healed_shard_atomic(
                        bad_tgt_p, pathlib.Path(td) / "bad_tgt_out.safetensors", scale_updates={},
                        dense_tensor_updates={pfx: qres_12}, heal_meta={HEAL_META_SIG: "sig_pad_12345"},
                    )

        class _GdnLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn, self.linear_attn = nn.Module(), nn.Module()
                self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
                self.self_attn.k_proj = nn.Linear(64, 64, bias=False)
                self.self_attn.v_proj = nn.Linear(64, 64, bias=False)
                self.self_attn.o_proj = nn.Linear(64, 64, bias=False)
                self.linear_attn.out_proj = nn.Linear(64, 64, bias=False)

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                qkv = self.self_attn.q_proj(hidden_states) + self.self_attn.k_proj(hidden_states) + self.self_attn.v_proj(hidden_states)
                return hidden_states + self.linear_attn.out_proj(self.self_attn.o_proj(qkv))

        class _GdnModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(32, 64)
                self.layers = nn.ModuleList([_GdnLayer()])

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                del use_cache
                return self.layers[0](self.embed(input_ids))

        gm = _GdnModel()
        gdocs = [torch.randint(0, 32, (1, 4), dtype=torch.long)]
        staged_out: list[str] = []
        replay_dual_stream_with_weights(
            model=gm, layers_mod=gm.layers, layer_pfx="model.layers", cal_docs=gdocs,
            device=torch.device("cpu"), student_weights_by_layer={},
            config=SequentialConfig(apply_int8_aux_in_student=False),
            on_layer_ready=lambda _lid, ctx: staged_out.extend(
                run_ordered_layer_subblocks(
                    ctx, discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx), advance_streams=False
                )["staged_keys"]
            ),
        )
        self.assertEqual(staged_out, [])

        pert_q = gm.layers[0].self_attn.q_proj.weight.detach().clone() * 0.5
        clone_q = 0
        orig_clone = torch.Tensor.clone

        def _count_q_clone(self_t: torch.Tensor, *a: object, **kw: object) -> torch.Tensor:
            nonlocal clone_q
            if tuple(self_t.shape) == (64, 64) and self_t.untyped_storage().data_ptr() == (
                gm.layers[0].self_attn.q_proj.weight.untyped_storage().data_ptr()
            ):
                clone_q += 1
            return orig_clone(self_t, *a, **kw)

        with mock.patch.object(torch.Tensor, "clone", _count_q_clone):
            replay_dual_stream_with_weights(
                model=gm, layers_mod=gm.layers, layer_pfx="model.layers", cal_docs=gdocs,
                device=torch.device("cpu"), student_weights_by_layer={0: {"self_attn.q_proj": pert_q}},
                config=SequentialConfig(apply_int8_aux_in_student=False),
                on_layer_done=lambda _lid, ctx, _nc, _nq: ctx.run_student_pass(), allow_extra_stream_copies=True,
            )
        self.assertEqual(clone_q, 1)

        with self.assertRaisesRegex(ValueError, "integer dtype"):
            group_student_moe_tokens(torch.randn(1, 4), torch.randn(1, 4), torch.tensor([[-0.5, 1.9]]), 4, 4)

        h_alias = torch.eye(4, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            normalize_and_shrink_gram_and_cross(h_alias, h_alias, 1.0, in_place=True)


if __name__ == "__main__":
    unittest.main()
