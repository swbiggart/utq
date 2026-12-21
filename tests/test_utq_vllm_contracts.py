# SPDX-License-Identifier: Apache-2.0
"""UTQ vLLM contracts tests."""
from __future__ import annotations

import array
import json
import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

from test_utq_vllm import (
    HAS_TORCH,
    _build_synthetic_complete_dense_dir,
    torch,
)


@unittest.skipUnless(HAS_TORCH, "torch not installed; skipping fused custom-op contract tests")
class TestUtqVllmRooflineContracts(unittest.TestCase):
    """CPU-safe contract tests for `utq::dense_fused_forward_bf16` and `utq::embed_lookup_bf16`."""

    def test_fused_custom_op_fake_tensor_and_dispatch_contracts(self) -> None:
        import threading

        from torch._subclasses.fake_tensor import FakeTensorMode

        from utq.vllm import (
            _assert_cuda_device_match,
            _utq_dense_fused_forward_bf16_cuda,
            _utq_embed_lookup_bf16_cuda,
            ensure_utq_embed_custom_op,
            ensure_utq_fused_custom_op,
        )

        fused_op = ensure_utq_fused_custom_op()
        embed_op = ensure_utq_embed_custom_op()
        with FakeTensorMode():
            fake_x = torch.empty((11, 190), dtype=torch.bfloat16)
            fake_y = fused_op(fake_x, 0, [0, 1], [0, 45], [64, 64], [45, 64], [0, 0], 256, 128, 64, 4)
            self.assertEqual(tuple(fake_y.shape), (11, 128))
            self.assertEqual(fake_y.dtype, torch.bfloat16)

            fake_ids = torch.empty((2, 9), dtype=torch.long)
            fake_emb = embed_op(fake_ids, 0, 0, 128, 190, 0)
            self.assertEqual(tuple(fake_emb.shape), (2, 9, 190))
            self.assertEqual(fake_emb.dtype, torch.bfloat16)

        # Device-index mismatch guard must fail closed on mismatched CUDA device index
        fake_cuda1 = types.SimpleNamespace(is_cuda=True, device=types.SimpleNamespace(index=1))
        with self.assertRaises(RuntimeError):
            _assert_cuda_device_match(fake_cuda1, 0)

        decode_calls: list[tuple[object, ...]] = []
        prep_calls: list[tuple[object, ...]] = []
        dequant_calls: list[tuple[object, ...]] = []
        embed_calls: list[tuple[object, ...]] = []
        ws_lock_held_during_dequant: list[bool] = []

        class _TrackingLock:
            def __init__(self) -> None:
                self._lock = threading.RLock()
                self.depth = 0

            def __enter__(self) -> None:
                self._lock.acquire()
                self.depth += 1

            def __exit__(self, *args: object) -> None:
                self.depth -= 1
                self._lock.release()

        class _MockRooflineRt:
            has_roofline_dense_api = True
            has_embed_lookup_api = True

            def __init__(self) -> None:
                self._ws = torch.zeros((64 * 128,), dtype=torch.bfloat16)
                self.dequant_ws_lock = _TrackingLock()

            def get_dequant_workspace(self, min_elems: int = 0):
                if int(self._ws.numel()) < min_elems:
                    self._ws = torch.zeros((min_elems,), dtype=torch.bfloat16)
                return self._ws

            def dense_multi_decode_dev_bf16(
                self, stream_ptr, handles, col_offsets, orig_ns, x_ptr, orig_k, m, out_stride, y_ptr
            ) -> None:
                decode_calls.append((list(handles), list(col_offsets), list(orig_ns), orig_k, m, out_stride))

            def prep_dense_bf16(self, stream_ptr, handle, x_ptr, orig_k, m, xrot_ptr) -> None:
                prep_calls.append((handle, orig_k, m))

            def dequant_dense_bf16(self, stream_ptr, handle, row0, cur_rows, apply_srow, ws_ptr) -> None:
                ws_lock_held_during_dequant.append(self.dequant_ws_lock.depth > 0)
                dequant_calls.append((handle, row0, cur_rows, apply_srow))

            def embed_lookup_bf16(
                self, stream_ptr, handle, ids_ptr, id_is_i64, n_tokens, orig_v, orig_k, out_ptr
            ) -> None:
                embed_calls.append((handle, id_is_i64, n_tokens, orig_v, orig_k))

        mock_rt = _MockRooflineRt()
        with (
            mock.patch("utq.vllm._get_cuda_runtime", return_value=mock_rt),
            mock.patch.object(torch.cuda, "current_stream", return_value=types.SimpleNamespace(cuda_stream=0)),
        ):
            # 1. Decode path (M < 48): routes to ONE dense_multi_decode_dev_bf16 call, zero prep/dequant!
            y_dec = _utq_dense_fused_forward_bf16_cuda(
                torch.zeros((8, 128), dtype=torch.bfloat16),
                0,
                [10, 11],
                [0, 45],
                [64, 32],
                [45, 32],
                [0, 0],
                128,
                96,
                48,
                4,
            )
            self.assertEqual(tuple(y_dec.shape), (8, 96))
            self.assertEqual(y_dec.dtype, torch.bfloat16)
            self.assertEqual(len(decode_calls), 1)
            self.assertEqual(decode_calls[-1], ([10, 11], [0, 45], [45, 32], 128, 8, 96))
            self.assertEqual(len(prep_calls), 0)
            self.assertEqual(len(dequant_calls), 0)
            # Tail columns [77..96) must be zeroed cleanly
            self.assertEqual(float(y_dec[:, 77:].abs().max().item()), 0.0)

            # 2. Prefill path (M >= 48) with shared su_group_ids=[0, 0]: prep runs ONCE, locked strip-tiled dequant!
            y_pre = _utq_dense_fused_forward_bf16_cuda(
                torch.zeros((64, 128), dtype=torch.bfloat16),
                0,
                [10, 11],
                [0, 96],
                [96, 64],
                [96, 45],
                [0, 0],
                128,
                144,
                48,
                4,
            )
            self.assertEqual(tuple(y_pre.shape), (64, 144))
            self.assertEqual(len(prep_calls), 1)
            self.assertEqual(prep_calls[0], (10, 128, 64))
            self.assertEqual(dequant_calls, [(10, 0, 64, 1), (10, 64, 32, 1), (11, 0, 45, 1)])
            self.assertTrue(all(ws_lock_held_during_dequant) and len(ws_lock_held_during_dequant) == 3)

            # 3. Distinct su_group_ids=[0, 1] triggers prep for EACH sibling!
            prep_calls.clear()
            dequant_calls.clear()
            _utq_dense_fused_forward_bf16_cuda(
                torch.zeros((48, 128), dtype=torch.bfloat16),
                0,
                [10, 11],
                [0, 64],
                [64, 64],
                [64, 64],
                [0, 1],
                128,
                128,
                48,
                4,
            )
            self.assertEqual(prep_calls, [(10, 128, 48), (11, 128, 48)])

            # 4. Native embed lookup op dispatches int32 & int64 without extra casting and handles M=0
            e0 = _utq_embed_lookup_bf16_cuda(torch.empty((0,), dtype=torch.long), 0, 5, 77, 190, 0)
            self.assertEqual(tuple(e0.shape), (0, 190))
            self.assertEqual(len(embed_calls), 0)
            e32 = _utq_embed_lookup_bf16_cuda(torch.tensor([1, 2, 3], dtype=torch.int32), 0, 5, 77, 190, 0)
            self.assertEqual(tuple(e32.shape), (3, 190))
            self.assertEqual(e32.dtype, torch.bfloat16)
            e64 = _utq_embed_lookup_bf16_cuda(torch.tensor([[1, 2], [3, 4]], dtype=torch.int64), 0, 5, 77, 190, 1)
            self.assertEqual(tuple(e64.shape), (2, 2, 190))
            self.assertEqual(e64.dtype, torch.float16)
            self.assertEqual(embed_calls, [(5, 0, 3, 77, 190), (5, 1, 4, 77, 190)])

        # 5. Stale-.so fallback MUST use exact padded_outs (not ceil32(orig_n)) and legacy_prefill_threshold!
        legacy_calls: list[tuple[int, int, int, int]] = []

        class _MockStaleRt:
            has_roofline_dense_api = False

            def dense_forward_dev_bf16(self, stream_ptr, handle, x_ptr, m, is_prefill, y_ptr) -> None:
                legacy_calls.append((int(handle), int(m), int(is_prefill), int(y_ptr)))

        orig_empty = torch.empty
        recorded_f32_cols: list[int] = []

        def _spy_empty(shape, *args, **kwargs):
            if kwargs.get("dtype") == torch.float32 and len(shape) == 2:
                recorded_f32_cols.append(int(shape[1]))
            return orig_empty(shape, *args, **kwargs)

        with (
            mock.patch("utq.vllm._get_cuda_runtime", return_value=_MockStaleRt()),
            mock.patch.object(torch.cuda, "current_stream", return_value=types.SimpleNamespace(cuda_stream=0)),
            mock.patch.object(torch, "empty", side_effect=_spy_empty),
        ):
            # M=8 < 64 (roofline) but >= 4 (legacy) -> MUST pass is_prefill=1 and allocate exact pad_n=128 (not 64)!
            _utq_dense_fused_forward_bf16_cuda(
                torch.zeros((8, 128), dtype=torch.bfloat16),
                0,
                [20],
                [0],
                [128],  # pad_n=128 > ceil32(45)=64!
                [45],
                [0],
                128,
                45,
                64,
                4,
            )
            self.assertEqual(len(legacy_calls), 1)
            self.assertEqual(legacy_calls[0][2], 1)  # legacy threshold=4 triggered is_prefill=1 at M=8!
            self.assertEqual(recorded_f32_cols, [128])  # exact pad_n used, zero buffer overflow!

    def test_moe_custom_op_fake_tensor_and_dispatch_contracts(self) -> None:
        from torch._subclasses.fake_tensor import FakeTensorMode

        from utq.vllm import (
            UTQConfig,
            UTQMoEMethod,
            _utq_moe_forward_bf16_cuda,
            ensure_utq_moe_custom_op,
            resolve_utq_moe_triplet,
        )

        # 1. FakeTensorMode shape & dtype propagation for torch.compile / CUDA Graphs
        moe_op = ensure_utq_moe_custom_op()
        with FakeTensorMode():
            fx = torch.empty((9, 190), dtype=torch.bfloat16)
            fids = torch.empty((9, 2), dtype=torch.int32)
            fwts = torch.empty((9, 2), dtype=torch.float32)
            fy = moe_op(fx, fids, fwts, 0, 3, 16, 256, 190, 1, 10.0, 0.0, 8, 2)
            self.assertEqual(tuple(fy.shape), (9, 190))
            self.assertEqual(fy.dtype, torch.bfloat16)

        # 2. _utq_moe_forward_bf16_cuda threshold & prefill_mode dispatch + M=0 + orig_hidden trimming
        moe_calls: list[tuple[object, ...]] = []

        class _MockMoeRt:
            def load_moe_shard(self, layer_idx, shard_path, rate_x2=0, cb_id=0xFFFFFFFF):
                return (2, 128, 32)

            def moe_forward_dev_bf16(
                self,
                stream_ptr,
                layer_idx,
                x_ptr,
                eids_ptr,
                wts_ptr,
                m,
                topk,
                is_prefill,
                act_mode,
                swiglu_limit,
                linear_beta,
                y_ptr,
            ) -> None:
                moe_calls.append((layer_idx, m, topk, is_prefill, act_mode, swiglu_limit, linear_beta))

        mock_rt = _MockMoeRt()
        with (
            mock.patch("utq.vllm._get_cuda_runtime", return_value=mock_rt),
            mock.patch.object(torch.cuda, "current_stream", return_value=types.SimpleNamespace(cuda_stream=0)),
        ):
            y0 = _utq_moe_forward_bf16_cuda(
                torch.empty((0, 96), dtype=torch.bfloat16),
                torch.empty((0, 2), dtype=torch.int32),
                torch.empty((0, 2), dtype=torch.float32),
                0,
                0,
                16,
                128,
                96,
                0,
                0.0,
                0.0,
                8,
                2,
            )
            self.assertEqual(tuple(y0.shape), (0, 96))
            self.assertEqual(len(moe_calls), 0)

            for m_tok, pre_mode, exp_is_pre in ((1, 2, 0), (7, 2, 0), (8, 2, 2), (16, 1, 1)):
                y = _utq_moe_forward_bf16_cuda(
                    torch.zeros((m_tok, 96), dtype=torch.bfloat16),
                    torch.full((m_tok, 2), -1, dtype=torch.int64),  # masked padding slots (-1)
                    torch.ones((m_tok, 2), dtype=torch.bfloat16),
                    0,
                    5,
                    16,
                    128,
                    96,
                    1,
                    7.5,
                    0.0,
                    8,
                    pre_mode,
                )
                self.assertEqual(tuple(y.shape), (m_tok, 96))
                self.assertEqual(y.dtype, torch.bfloat16)
                self.assertEqual(moe_calls[-1], (5, m_tok, 2, exp_is_pre, 1, 7.5, 0.0))

        # 3. UTQMoEMethod lifecycle: create_weights, TP/EP fail-closed, process_weights_after_loading, apply conventions
        with tempfile.TemporaryDirectory() as td:
            moe_dir = _build_synthetic_complete_dense_dir(pathlib.Path(td), with_embed=False, with_moe=True)
            cfg = UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1})
            cfg.maybe_update_config(
                str(moe_dir),
                hf_config=types.SimpleNamespace(text_config=types.SimpleNamespace(swiglu_limit=10.0)),
            )
            triplet = resolve_utq_moe_triplet("model.layers.0.mlp.experts", cfg.tensors)
            self.assertIsNotNone(triplet)
            qm = UTQMoEMethod(cfg, "model.layers.0.mlp.experts", triplet)
            self.assertFalse(qm.is_monolithic)
            self.assertEqual(qm.topk_indices_dtype, torch.int32)
            self.assertIsNone(qm.get_fused_moe_quant_config(None))
            self.assertEqual(qm.maybe_roundup_sizes(128, 32, torch.bfloat16, None), (128, 32))

            class _FakeMoeLayer(torch.nn.Module):
                def __init__(self, tp_size: int = 1, ep_size: int = 1) -> None:
                    super().__init__()
                    self.prefix = "model.layers.0.mlp.experts"
                    self.tp_size = tp_size
                    self.ep_size = ep_size
                    self.moe_config = types.SimpleNamespace(tp_size=tp_size, ep_size=ep_size)
                    self.top_k = 1
                    self.activation = "silu"

            # Fail closed on TP > 1 when I % (128 * tp_world) != 0 (fixture has I=32) and on EP > 1
            with self.assertRaises(ValueError):
                qm.create_weights(_FakeMoeLayer(tp_size=2), 2, 128, 16, torch.bfloat16)
            with self.assertRaises(NotImplementedError):
                qm.create_weights(_FakeMoeLayer(ep_size=2), 2, 128, 32, torch.bfloat16)

            layer = _FakeMoeLayer(tp_size=1, ep_size=1)
            qm.create_weights(layer, 2, 128, 32, torch.bfloat16)
            self.assertEqual(int(layer._utq_device_anchor.numel()), 0)

            cfg._state().expected_utq_layers = 1
            cfg._state().stream_completed = True
            with (
                mock.patch("utq.vllm._get_cuda_runtime", return_value=mock_rt),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
            ):
                qm.process_weights_after_loading(layer)
            self.assertTrue(layer._utq_moe_loaded)
            self.assertTrue(cfg._state().completeness_verified)

            # Verify apply() handles vLLM 0.35 keyword, positional, and vLLM 0.8-0.10 router_logits conventions
            op_calls: list[tuple[object, ...]] = []

            def _stub_moe_op(x2d, idx2d, wt2d, dev_id, lidx, num_exp, pad_h, orig_h, am, slim, lbeta, thr, pmode):
                op_calls.append((tuple(x2d.shape), tuple(idx2d.shape), tuple(wt2d.shape), lidx, num_exp, am, slim))
                return torch.zeros((x2d.shape[0], orig_h), dtype=x2d.dtype)

            layer._utq_moe_op = _stub_moe_op
            x_in = torch.zeros((2, 3, 128), dtype=torch.bfloat16)
            w_in = torch.ones((6, 1), dtype=torch.float32)
            i_in = torch.zeros((6, 1), dtype=torch.int32)

            # (a) vLLM 0.35 MoERunner style with shared_experts + shared_experts_input
            y_a = qm.apply(
                layer, x_in, topk_weights=w_in, topk_ids=i_in, shared_experts=object(), shared_experts_input=x_in
            )
            self.assertEqual(tuple(y_a.shape), (2, 3, 128))
            self.assertEqual(op_calls[-1], ((6, 128), (6, 1), (6, 1), 0, 2, 1, 10.0))

            # (b) Positional (layer, x, topk_weights, topk_ids)
            y_b = qm.apply(layer, x_in, w_in, i_in)
            self.assertEqual(tuple(y_b.shape), (2, 3, 128))

            # (c) vLLM 0.8-0.10 router_logits
            y_c = qm.apply(layer, x_in, router_logits=torch.randn((6, 2)), top_k=1)
            self.assertEqual(tuple(y_c.shape), (2, 3, 128))

            # Fail closed on unsupported flags
            with self.assertRaises(NotImplementedError):
                qm.apply(layer, x_in, topk_weights=w_in, topk_ids=i_in, apply_router_weight_on_input=True)
            with self.assertRaises(NotImplementedError):
                qm.apply(layer, x_in, topk_weights=w_in, topk_ids=i_in, expert_map=torch.zeros(2))
            with self.assertRaises(NotImplementedError):
                qm.apply(layer, x_in, topk_weights=w_in, topk_ids=i_in, enable_eplb=True)
            with self.assertRaises(NotImplementedError):
                qm.apply(layer, x_in, topk_weights=w_in, topk_ids=i_in, activation="gelu")

    def test_moe_tp2_slicing_and_overlay_stream_torch(self) -> None:
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            finalize_utq_dir,
            write_aligned_safetensors_streaming,
        )
        from utq.vllm import UTQConfig, UTQMoEMethod, resolve_utq_moe_triplet

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ov_dir = root / "ov_tp2"
            ov_dir.mkdir()
            epfx = "model.language_model.layers.0.mlp.experts"
            su_128 = array.array("I", [0x55AA55AA] * 4).tobytes()
            su_256 = array.array("I", [0xAA55AA55] * 8).tobytes()
            tw_gu = array.array("I", [0x11223344] * (2 * 8 * 16 * 20)).tobytes()
            sr_gu = array.array("f", [0.1] * (2 * 256)).tobytes()
            tw_dn = array.array("I", [0x11223344] * (2 * 4 * 32 * 20)).tobytes()
            sr_dn = array.array("f", [0.1] * (2 * 128)).tobytes()
            write_aligned_safetensors_streaming(
                ov_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", [2, 8, 16, 20], tw_gu),
                    TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", [2, 256], sr_gu),
                    TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", [4], su_128),
                    TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", [2, 8, 16, 20], tw_gu),
                    TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", [2, 256], sr_gu),
                    TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", [2, 4, 32, 20], tw_dn),
                    TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", [2, 128], sr_dn),
                    TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", [8], su_256),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_id": "0",
                    "bpw_x2": "5",
                    "signs_alias_json": json.dumps({f"{epfx}.up_proj": f"{epfx}.gate_proj.signs"}),
                },
            )
            finalize_utq_dir(
                ov_dir,
                base_revision="rev-tp2",
                extra_config={"base_manifest_sha256": "b" * 64},
                require_license=False,
            )
            bne = ov_dir / "base_weights"
            bne.mkdir()
            (bne / "config.json").write_text(
                json.dumps(
                    {
                        "text_config": {"hidden_size": 128, "moe_intermediate_size": 256},
                        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
                    }
                ),
                encoding="utf-8",
            )
            write_aligned_safetensors_streaming(
                bne / "non_expert-00001-of-00001.safetensors",
                [
                    TensorWriteSpec("model.language_model.norm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
                    TensorWriteSpec(f"{epfx}.gate_up_proj.weight", "BF16", [2, 512, 128], b"\x00" * (2 * 512 * 128 * 2)),
                ],
            )
            from utq.pack import base_manifest_sha256

            ucfg_p = ov_dir / "utq_config.json"
            ucfg_d = json.loads(ucfg_p.read_text(encoding="utf-8"))
            ucfg_d["base_weights_manifest_sha256"] = base_manifest_sha256(bne)
            ucfg_p.write_text(json.dumps(ucfg_d, indent=2) + "\n", encoding="utf-8")

            cfg = UTQConfig.from_config(
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
            )
            with (
                mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": ""}, clear=False),
                mock.patch("utq.vllm._get_tp_rank_and_size", return_value=(1, 2)),
            ):
                cfg.maybe_update_config(str(ov_dir))

            # Overlay weight transform strips UTQ raw tensors AND replaced base experts, while streaming base non-experts!
            xform = cfg._make_weights_transform()
            streamed = dict(
                xform(
                    [
                        (f"{epfx}.gate_proj.trellis", torch.zeros(1)),
                        (f"{epfx}.gate_proj.scales", torch.zeros(1)),
                        (f"{epfx}.gate_proj.signs", torch.zeros(1)),
                    ]
                )
            )
            self.assertIn("model.language_model.norm.weight", streamed)
            self.assertNotIn(f"{epfx}.gate_up_proj.weight", streamed)
            self.assertTrue(cfg._state().stream_completed)

            # UTQMoEMethod at TP=2 dispatches load_moe_shard_tp(tp_rank=1, tp_world=2)
            tp_calls: list[tuple[int, int, int]] = []

            class _MockTpRt:
                has_moe_tp_api = True

                def load_moe_shard_tp(self, layer_idx, shard_path, *, tp_rank=0, tp_world=1, rate_x2=0, cb_id=0xFFFFFFFF):
                    tp_calls.append((int(layer_idx), int(tp_rank), int(tp_world)))
                    return (2, 128, 256 // int(tp_world))

            triplet = resolve_utq_moe_triplet("model.layers.0.mlp.experts", cfg.tensors)
            self.assertIsNotNone(triplet)
            qm = UTQMoEMethod(cfg, "model.layers.0.mlp.experts", triplet)

            class _FakeTpLayer(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.prefix = "model.layers.0.mlp.experts"
                    self.moe_config = types.SimpleNamespace(tp_rank=1, tp_size=2, ep_size=1)

            lay = _FakeTpLayer()
            qm.create_weights(lay, 2, 128, 128, torch.bfloat16)
            cfg._state().expected_utq_layers = 1
            with (
                mock.patch("utq.vllm._get_cuda_runtime", return_value=_MockTpRt()),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
            ):
                qm.process_weights_after_loading(lay)
            self.assertEqual(tp_calls, [(0, 1, 2)])
            self.assertTrue(lay._utq_moe_loaded)

            # Regression: swigluoai activation with zero swiglu_limit defaults to 7.0 (never clamps to 0.0)
            captured_ops: list[tuple[object, ...]] = []
            lay._utq_moe_op = lambda *args: (captured_ops.append(args), torch.zeros_like(args[0]))[1]
            lay._utq_act_mode = 0
            lay._utq_swiglu_limit = 0.0
            x_bf = torch.zeros((2, 128), dtype=torch.bfloat16)
            tw_k = torch.ones((2, 1), dtype=torch.float32)
            ti_k = torch.zeros((2, 1), dtype=torch.int32)
            qm.apply(lay, x_bf, topk_weights=tw_k, topk_ids=ti_k, activation="swigluoai")
            self.assertEqual(captured_ops[-1][8], 2)
            self.assertAlmostEqual(float(captured_ops[-1][9]), 7.0)


if __name__ == "__main__":
    unittest.main()
