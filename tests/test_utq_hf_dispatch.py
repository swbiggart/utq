# SPDX-License-Identifier: Apache-2.0
"""UTQ Hugging Face dispatch tests."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

from test_utq_hf import (
    HAS_HF,
    _make_utq_dense_triplet,
    _tensor_le_f32_bytes,
    _tensor_le_u32_bytes,
    save_file,
    torch,
    transformers,
)


@unittest.skipUnless(HAS_HF, "PyTorch + transformers not installed; skipping utq.hf tests")
class TestUtqHfDispatch(unittest.TestCase):
    def test_moe_bf16_output_and_fp32_fallback(self) -> None:
        from utq.hf import UTQMoE

        for dtype, capability, hidden, rows, direct in (
            (torch.bfloat16, "has_moe_bf16_io_api", 128, 32, True),
            (torch.bfloat16, "has_moe_bf16_io_api", 123, 33, True),
            (torch.bfloat16, "has_moe_bf16_io_api", 123, 0, False),
            (torch.bfloat16, None, 123, 2, False),
            (torch.float32, "has_moe_bf16_io_api", 123, 2, False),
        ):
            with self.subTest(dtype=dtype, capability=capability, hidden=hidden, rows=rows):
                rt = mock.Mock(spec=["device_id", "moe_forward_dev_bf16", "moe_forward_dev_bf16_io"], device_id=0)
                if capability:
                    setattr(rt, capability, True)
                with mock.patch.object(torch, "device", return_value=torch.device("cpu")):
                    moe = UTQMoE(3, 8, hidden, 64, runtime=rt, padded_hidden=128, prefill_threshold=33, prefill_mode=2)
                x = torch.ones((1, rows, hidden), dtype=dtype)
                ids = torch.zeros((rows, 2), dtype=torch.long)
                weights = torch.ones((rows, 2))
                with mock.patch.object(torch.cuda, "current_stream") as stream, mock.patch.object(
                    torch, "empty", side_effect=torch.zeros
                ) as alloc:
                    stream.return_value.cuda_stream = 42
                    y = moe(x, ids, weights)
                self.assertEqual((y.shape, y.dtype), (x.shape, dtype))
                if not rows:
                    stream.assert_not_called()
                    rt.moe_forward_dev_bf16_io.assert_not_called()
                    rt.moe_forward_dev_bf16.assert_not_called()
                    continue
                width, out_dtype = (hidden, torch.bfloat16) if direct else (128, torch.float32)
                alloc.assert_called_once_with((rows, width), dtype=out_dtype, device=x.device)
                if direct:
                    rt.moe_forward_dev_bf16.assert_not_called()
                    rt.moe_forward_dev_bf16_io.assert_called_once()
                    args = rt.moe_forward_dev_bf16_io.call_args.args
                    self.assertEqual(args[-2:], (hidden, y.data_ptr()))
                else:
                    rt.moe_forward_dev_bf16_io.assert_not_called()
                    rt.moe_forward_dev_bf16.assert_called_once()
                    args = rt.moe_forward_dev_bf16.call_args.args
                    self.assertEqual(len(args), 12)
                self.assertEqual(args[:2], (42, 3))
                self.assertEqual(args[5:11], (rows, 2, 2 if rows >= 33 else 0, 0, 0.0, 0.0))

    def test_utq_embedding_capture_safe_fixed_shape_parity(self) -> None:
        from utq.hf import UTQEmbedding

        g = torch.Generator().manual_seed(5150)
        orig_v, orig_d = 170, 128
        tw_e, sr_e, su_e, _ = _make_utq_dense_triplet(g, orig_v, orig_d, 8)
        emb_cap = UTQEmbedding(
            tw_e,
            sr_e,
            su_e,
            cb_id=2,
            orig_shape=[orig_v, orig_d],
            padding_idx=0,
            device="cpu",
            dtype=torch.float32,
            materialize=False,
            capture_safe=True,
            chunk_tiles=2,
        )
        emb_mat = UTQEmbedding(
            tw_e,
            sr_e,
            su_e,
            cb_id=2,
            orig_shape=[orig_v, orig_d],
            padding_idx=0,
            device="cpu",
            dtype=torch.float32,
            materialize_embedding=True,
        )
        self.assertTrue(emb_mat.materialized)
        self.assertFalse(emb_cap.materialized)

        def _forbid_unique(*args, **kwargs):
            raise AssertionError("capture_safe UTQEmbedding must never call torch.unique")

        with mock.patch.object(torch, "unique", side_effect=_forbid_unique):
            for id_list in ([7], [0, 31, 32, 65, 100, 130, 169, 7, 0]):
                ids = torch.tensor([id_list], dtype=torch.long)
                out_cap = emb_cap(ids)
                out_mat = emb_mat(ids)
                self.assertEqual(tuple(out_cap.shape), (1, len(id_list), orig_d))
                self.assertEqual(float((out_cap - out_mat).abs().max().item()), 0.0)

    def test_utq_moe_fail_closed_and_dispatch_contracts(self) -> None:
        from utq.hf import UTQMoE, load
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            finalize_utq_dir,
            write_aligned_safetensors_streaming,
        )

        # Fail closed when CUDA runtime is unavailable (no OOM PyTorch fallback!)
        with self.assertRaises(RuntimeError):
            UTQMoE(0, num_experts=4, hidden_dim=128, intermediate_dim=64, runtime=None)
        with self.assertRaises(RuntimeError):
            UTQMoE.from_cuda_shard(None, 0, "dummy.safetensors")

        # Verify CPU stub guards (device mismatch, hidden_dim mismatch, routing mismatch)
        class _FakeCudaRt:
            device_id = 0

            def __init__(self) -> None:
                self.calls: list[tuple[object, ...]] = []

            def moe_forward_dev_bf16(self, *args) -> None:
                self.calls.append(args)

        fake_rt = _FakeCudaRt()
        moe = UTQMoE.__new__(UTQMoE)
        torch.nn.Module.__init__(moe)
        moe.layer_idx = 3
        moe.num_experts = 8
        moe.hidden_dim = 128
        moe.intermediate_dim = 64
        moe.padded_hidden = 128
        moe.padded_intermediate = 64
        moe.act_mode = 0
        moe.swiglu_limit = 0.0
        moe.linear_beta = 0.0
        moe.prefill_threshold = 4
        moe.prefill_mode = 2
        moe._runtime = fake_rt
        moe._cuda_device = torch.device("cuda:0")

        with self.assertRaises(RuntimeError):
            moe(
                torch.zeros((2, 128), dtype=torch.bfloat16),
                torch.zeros((2, 2), dtype=torch.long),
                torch.ones((2, 2), dtype=torch.float32),
            )

        # Synthetic MoE complete checkpoint MUST fail closed on CPU / materialize=True
        g = torch.Generator().manual_seed(6060)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base_moe"
            base_dir.mkdir()
            (base_dir / "config.json").write_text(
                json.dumps({"num_hidden_layers": 1, "hidden_size": 128}), encoding="utf-8"
            )
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
            save_file(
                {"model.norm.weight": torch.ones((128,), dtype=torch.bfloat16)},
                str(base_dir / "model.safetensors"),
            )
            utq_dir = root / "utq_moe_complete"
            utq_dir.mkdir()
            e_cnt = 4
            tw_gu = torch.randint(-2**31, 2**31 - 1, (e_cnt, 2, 16, 20), generator=g, dtype=torch.int32)
            sr_gu = 0.1 * torch.ones((e_cnt, 64), dtype=torch.float32)
            su_gu = torch.randint(-2**31, 2**31 - 1, (4,), generator=g, dtype=torch.int32)
            tw_dn = torch.randint(-2**31, 2**31 - 1, (e_cnt, 4, 16, 20), generator=g, dtype=torch.int32)
            sr_dn = 0.1 * torch.ones((e_cnt, 128), dtype=torch.float32)
            su_dn = torch.randint(-2**31, 2**31 - 1, (4,), generator=g, dtype=torch.int32)
            epfx = "model.layers.0.mlp.experts"
            write_aligned_safetensors_streaming(
                utq_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", list(tw_gu.shape), tw_gu),
                    TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", list(sr_gu.shape), sr_gu),
                    TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", list(su_gu.shape), su_gu),
                    TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", list(tw_gu.shape), tw_gu),
                    TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", list(sr_gu.shape), sr_gu),
                    TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", list(tw_dn.shape), tw_dn),
                    TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", list(sr_dn.shape), sr_dn),
                    TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", list(su_dn.shape), su_dn),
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
            finalize_utq_dir(utq_dir, complete_from=base_dir, require_license=True)
            with self.assertRaises(RuntimeError):
                load(utq_dir, device="cpu", materialize=True, return_tokenizer=False)

    def test_modulelist_moe_parent_patching_and_keyword_aliases(self) -> None:
        from utq.hf import _patch_modulelist_moe_parent

        recorded: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

        class _StubUtqMoe(torch.nn.Module):
            def forward(self, hidden_states, top_k_index, top_k_weights):
                recorded.append(
                    (tuple(hidden_states.shape), tuple(top_k_index.shape), tuple(top_k_weights.shape))
                )
                return hidden_states * 2.0

        class _FakeQwen3MoeBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate = torch.nn.Linear(16, 4, bias=False)
                self.top_k = 2
                self.norm_topk_prob = True
                self.experts = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(4)])

            def forward(self, hidden_states: torch.Tensor):
                router_logits = self.gate(hidden_states)
                return hidden_states, router_logits

        blk = _FakeQwen3MoeBlock()
        stub_moe = _StubUtqMoe()
        blk.experts = stub_moe
        _patch_modulelist_moe_parent(blk, stub_moe)
        x = torch.ones((2, 3, 16), dtype=torch.float32)
        out, rlogits = blk(x)
        self.assertEqual(tuple(out.shape), (2, 3, 16))
        self.assertEqual(tuple(rlogits.shape), (6, 4))
        self.assertTrue(torch.allclose(out, x * 2.0))
        self.assertEqual(recorded[-1], ((6, 16), (6, 2), (6, 2)))

        # Regression: MixtralSparseMoeBlock without norm_topk_prob must renormalize top-k weights to sum to 1.0.
        mixtral_weights: list[torch.Tensor] = []

        class _CaptureWeightsMoe(torch.nn.Module):
            def forward(self, hidden_states, topk_idx, topk_weights):
                mixtral_weights.append(topk_weights.detach().clone())
                return hidden_states

        class MixtralSparseMoeBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.top_k = 2
                self.gate = torch.nn.Linear(16, 4, bias=False)
                torch.nn.init.constant_(self.gate.weight, 0.25)
                self.experts = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(4)])

            def forward(self, hidden_states):
                return hidden_states, self.gate(hidden_states)

        m_blk = MixtralSparseMoeBlock()
        self.assertFalse(hasattr(m_blk, "norm_topk_prob"))
        cap_moe = _CaptureWeightsMoe()
        m_blk.experts = cap_moe
        _patch_modulelist_moe_parent(m_blk, cap_moe)
        _m_out, _m_logits = m_blk(torch.randn((2, 3, 16), dtype=torch.float32))
        self.assertTrue(
            torch.allclose(mixtral_weights[-1].sum(dim=-1), torch.ones((6,), dtype=torch.float32), atol=1e-5)
        )

    def test_load_utq_model_overlay_base_weights_and_fp8_dequant(self) -> None:
        from utq.hf import _dequantize_fp8_passthrough_tensor, load
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            base_manifest_sha256,
            finalize_utq_dir,
            write_aligned_safetensors_streaming,
        )

        # 1. FP8 block-scale, 1-D per-channel, UE8M0 scale parity, and fail-closed on missing scale
        if hasattr(torch, "float8_e4m3fn"):
            w_f32 = torch.full((64, 64), 2.0, dtype=torch.float32)
            w_fp8 = w_f32.to(torch.float8_e4m3fn)
            with self.assertRaises(ValueError):
                _dequantize_fp8_passthrough_tensor(w_fp8, None, out_dtype=torch.float32, weight_name="test.weight")

            s_blk = torch.tensor([[0.5, 1.5], [2.0, 0.25]], dtype=torch.float32)
            deq = _dequantize_fp8_passthrough_tensor(w_fp8, s_blk, out_dtype=torch.float32)
            self.assertEqual(tuple(deq.shape), (64, 64))
            self.assertAlmostEqual(float(deq[0, 0].item()), 1.0, places=3)
            self.assertAlmostEqual(float(deq[0, 40].item()), 3.0, places=3)
            self.assertAlmostEqual(float(deq[40, 0].item()), 4.0, places=3)
            self.assertAlmostEqual(float(deq[40, 40].item()), 0.5, places=3)

            # 1-D per-output-channel scale [N] on non-square [N, K] broadcasts along dim=0!
            w_rect = torch.full((32, 64), 2.0, dtype=torch.float32).to(torch.float8_e4m3fn)
            s_ch = torch.arange(1, 33, dtype=torch.float32) * 0.5
            deq_ch = _dequantize_fp8_passthrough_tensor(w_rect, s_ch, out_dtype=torch.float32)
            self.assertEqual(tuple(deq_ch.shape), (32, 64))
            self.assertAlmostEqual(float(deq_ch[0, 0].item()), 1.0, places=3)
            self.assertAlmostEqual(float(deq_ch[31, 63].item()), 32.0, places=3)
            with self.assertRaises(ValueError):
                _dequantize_fp8_passthrough_tensor(w_rect, torch.ones((17,), dtype=torch.float32), out_dtype=torch.float32)

            # UE8M0 uint8 exponent scale: 128 -> 2^(128-127) = 2.0
            s_ue8m0 = torch.full((2, 2), 128, dtype=torch.uint8)
            deq_u = _dequantize_fp8_passthrough_tensor(w_fp8, s_ue8m0, out_dtype=torch.float32)
            self.assertAlmostEqual(float(deq_u[0, 0].item()), 4.0, places=3)

        # 2. Overlay checkpoint fails closed without base_weights/, verifies manifest pin, rejects symlink/evil cfg!
        g = torch.Generator().manual_seed(7070)
        vocab, hidden, inter = 64, 128, 256
        cfg = transformers.LlamaConfig(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            tie_word_embeddings=False,
        )
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ov_dir = root / "llama_overlay"
            ov_dir.mkdir()
            (ov_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            tw, sr, su, _ = _make_utq_dense_triplet(g, hidden, inter, 8)
            dpfx = "model.layers.0.mlp.down_proj"
            write_aligned_safetensors_streaming(
                ov_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{dpfx}.trellis", "U32", list(tw.shape), tw),
                    TensorWriteSpec(f"{dpfx}.scales", "F32", list(sr.shape), sr),
                    TensorWriteSpec(f"{dpfx}.signs", "U32", list(su.shape), su),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_id": "2",
                    "bpw_x2": "8",
                },
            )
            finalize_utq_dir(
                ov_dir,
                base_revision="rev-ov",
                extra_config={"base_manifest_sha256": "c" * 64},
                require_license=False,
            )

            # Without base_weights/ -> fail closed!
            with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": ""}, clear=False):
                with self.assertRaises(ValueError):
                    load(ov_dir, device="cpu", materialize=True, return_tokenizer=False)

            # Add bundled base_weights/ holding all remaining weights (including an FP8 linear + scale!)
            bne = ov_dir / "base_weights"
            bne.mkdir()
            cfg.save_pretrained(str(bne))
            ref_m = transformers.LlamaForCausalLM(cfg).eval()
            base_sd: dict[str, torch.Tensor] = {}
            for k, v in ref_m.state_dict().items():
                if k == f"{dpfx}.weight":
                    continue
                if k == "model.layers.0.self_attn.o_proj.weight" and hasattr(torch, "float8_e4m3fn"):
                    base_sd[k] = v.detach().to(torch.float8_e4m3fn)
                    base_sd["model.layers.0.self_attn.o_proj.weight_scale_inv"] = torch.ones((1, 1), dtype=torch.float32)
                else:
                    base_sd[k] = v.detach().to(torch.bfloat16)
            save_file(base_sd, str(bne / "non_expert-00001-of-00001.safetensors"))

            # Security: Mismatched "c"*64 pin MUST fail closed by default, and succeed with allow_unverified_base=True
            with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": ""}, clear=False):
                with self.assertRaises(ValueError):
                    load(ov_dir, device="cpu", dtype=torch.float32, materialize=True, return_tokenizer=False)
                loaded_unv = load(
                    ov_dir,
                    device="cpu",
                    dtype=torch.float32,
                    materialize=True,
                    return_tokenizer=False,
                    allow_unverified_base=True,
                )
                self.assertIsNotNone(loaded_unv)

            # Stamp REAL base_weights_manifest_sha256 -> succeeds under strict default verification!
            ucfg_p = ov_dir / "utq_config.json"
            ucfg_raw = json.loads(ucfg_p.read_text(encoding="utf-8"))
            ucfg_raw["base_weights_manifest_sha256"] = base_manifest_sha256(bne)
            ucfg_p.write_text(json.dumps(ucfg_raw, indent=2) + "\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": ""}, clear=False):
                loaded = load(ov_dir, device="cpu", dtype=torch.float32, materialize=True, return_tokenizer=False)
            ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
            with torch.no_grad():
                logits = loaded(input_ids=ids).logits
            self.assertEqual(tuple(logits.shape), (1, 3, vocab))
            self.assertTrue(torch.isfinite(logits).all())

            # Security: utq_config.json base_model_dir must fail closed even with allow_unverified_base=True.
            ucfg_ok_txt = ucfg_p.read_text(encoding="utf-8")
            try:
                ucfg_p.write_text(json.dumps(dict(ucfg_raw, base_model_dir="/outside")), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load(
                        ov_dir,
                        device="cpu",
                        dtype=torch.float32,
                        materialize=True,
                        return_tokenizer=False,
                        allow_unverified_base=True,
                    )
            finally:
                ucfg_p.write_text(ucfg_ok_txt, encoding="utf-8")

            # Security: Symlinked base_weights/ outside root must fail closed even with allow_unverified_base=True.
            ext_bne = root / "external_bne"
            shutil.move(str(bne), str(ext_bne))
            os.symlink(str(ext_bne), bne)
            try:
                with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": ""}, clear=False):
                    with self.assertRaises(ValueError):
                        load(
                            ov_dir,
                            device="cpu",
                            dtype=torch.float32,
                            materialize=True,
                            return_tokenizer=False,
                            allow_unverified_base=True,
                        )
            finally:
                bne.unlink()
                shutil.move(str(ext_bne), str(bne))

    def test_build_empty_skeleton_unwraps_composite_text_config_for_causal_lm(self) -> None:
        from utq.hf import _build_empty_skeleton

        text_cfg = transformers.LlamaConfig(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )

        class _CompositeVlmConfig:
            architectures = ["LlamaForCausalLM"]

            def get_text_config(self):
                return text_cfg

        # Calling LlamaForCausalLM(_CompositeVlmConfig()) directly fails (no vocab_size);
        # _build_empty_skeleton MUST unwrap get_text_config() for *ForCausalLM architectures.
        skel = _build_empty_skeleton(_CompositeVlmConfig(), prefer_causal_lm=False)
        self.assertIsInstance(skel, transformers.LlamaForCausalLM)

    @unittest.skipUnless(torch is not None, "torch not installed")
    def test_utq_linear_prefill_threshold_defaults_preserve_legacy_4(self) -> None:
        from utq.hf import UTQLinear

        w = torch.zeros((32, 128), dtype=torch.bfloat16)
        lin_default = UTQLinear(128, 32, weight=w)
        self.assertEqual(lin_default.prefill_threshold, 64)
        self.assertEqual(lin_default.legacy_prefill_threshold, 4)

        lin_explicit = UTQLinear(128, 32, weight=w, prefill_threshold=16)
        self.assertEqual(lin_explicit.prefill_threshold, 16)
        self.assertEqual(lin_explicit.legacy_prefill_threshold, 16)

    @unittest.skipUnless(
        HAS_HF and bool(torch is not None and torch.cuda.is_available()),
        "CUDA GPU required for live UTQLinear roofline decode/prefill parity test",
    )
    def test_utq_linear_cuda_roofline_decode_prefill_parity(self) -> None:
        from utq.hf import UTQLinear, UtqCudaRuntime
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            write_aligned_safetensors_streaming,
        )
        import utq_decode_ref as uref

        g = torch.Generator().manual_seed(9090)
        luts = uref.load_canonical_luts()
        orig_n, orig_k, rx2, cid = 45, 190, 9, 2
        tw, sr, su, _ = _make_utq_dense_triplet(g, orig_n, orig_k, rx2)
        tw_b = _tensor_le_u32_bytes(tw)
        sr_b = _tensor_le_f32_bytes(sr)
        su_b = _tensor_le_u32_bytes(su)
        bias = torch.randn((orig_n,), generator=g, dtype=torch.float32).to(device="cuda:0", dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory() as td:
            shard_p = pathlib.Path(td) / "linear_cuda.safetensors"
            write_aligned_safetensors_streaming(
                shard_p,
                [
                    TensorWriteSpec("proj.trellis", "U32", list(tw.shape), tw_b),
                    TensorWriteSpec("proj.scales", "F32", list(sr.shape), sr_b),
                    TensorWriteSpec("proj.signs", "U32", list(su.shape), su_b),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "codebook_id": str(cid),
                    "bpw_x2": str(rx2),
                    "orig_shapes_json": json.dumps({"proj": [orig_n, orig_k]}),
                },
            )
            rt = UtqCudaRuntime(device_id=0, auto_build=True)
            try:
                lin = UTQLinear.from_cuda_shard(
                    rt,
                    shard_p,
                    "proj",
                    rate_x2=rx2,
                    cb_id=cid,
                    orig_shape=[orig_n, orig_k],
                    bias=bias,
                    prefill_threshold=48,
                )
                bias_f32 = bias.float().cpu()
                for m_tok in (1, 2, 4, 8, 16, 48, 64, 128):
                    x_bf16 = torch.randn((m_tok, orig_k), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    y_got = lin(x_bf16)
                    self.assertEqual(tuple(y_got.shape), (m_tok, orig_n))
                    self.assertEqual(y_got.dtype, torch.bfloat16)
                    for row_i in sorted({0, m_tok - 1}):
                        ref_y = uref.ref_matvec_f64(
                            tw_b,
                            list(tw.shape),
                            sr_b,
                            su_b,
                            list(su.shape),
                            cid,
                            x_bf16[row_i].float().cpu().tolist(),
                            orig_shape=[orig_n, orig_k],
                            luts=luts,
                            use_numpy=False,
                        )
                        ref_t = torch.tensor(ref_y, dtype=torch.float32) + bias_f32
                        rel = float((y_got[row_i].float().cpu() - ref_t).norm() / ref_t.norm().clamp(min=1e-6))
                        self.assertLess(rel, 1.5e-2, f"UTQLinear CUDA M={m_tok} row={row_i} rel={rel}")
            finally:
                rt.close()

    @unittest.skipUnless(
        HAS_HF and bool(torch is not None and torch.cuda.is_available()),
        "CUDA GPU required for live UTQEmbedding native CUDA lookup parity test",
    )
    def test_utq_embedding_cuda_native_parity_oob_and_cuda_graph(self) -> None:
        from utq.hf import UTQEmbedding, UtqCudaRuntime
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            write_aligned_safetensors_streaming,
        )

        g = torch.Generator().manual_seed(9191)
        orig_v, orig_d = 77, 190
        tw, sr, su, _ = _make_utq_dense_triplet(g, orig_v, orig_d, 9)
        tw_b = _tensor_le_u32_bytes(tw)
        sr_b = _tensor_le_f32_bytes(sr)
        su_b = _tensor_le_u32_bytes(su)

        with tempfile.TemporaryDirectory() as td:
            shard_p = pathlib.Path(td) / "embed_cuda.safetensors"
            write_aligned_safetensors_streaming(
                shard_p,
                [
                    TensorWriteSpec("emb.trellis", "U32", list(tw.shape), tw_b),
                    TensorWriteSpec("emb.scales", "F32", list(sr.shape), sr_b),
                    TensorWriteSpec("emb.signs", "U32", list(su.shape), su_b),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "codebook_id": "2",
                    "bpw_x2": "9",
                    "orig_shapes_json": json.dumps({"emb": [orig_v, orig_d]}),
                },
            )
            emb_ref = UTQEmbedding.from_shard(
                shard_p, "emb", cb_id=2, orig_shape=[orig_v, orig_d], device="cpu", dtype=torch.float32, materialize=True
            )
            rt = UtqCudaRuntime(device_id=0, auto_build=True)
            try:
                emb_cuda = UTQEmbedding.from_cuda_shard(
                    rt, shard_p, "emb", rate_x2=9, cb_id=2, orig_shape=[orig_v, orig_d], dtype=torch.bfloat16
                )
                self.assertIn("mode=cuda_native", emb_cuda.extra_repr())
                ids = torch.tensor([[0, 1, 31, 32, 76]], dtype=torch.long, device="cuda:0")
                out_got = emb_cuda(ids)
                out_ref = emb_ref(ids.cpu())
                rel = float((out_got.float().cpu() - out_ref).norm() / out_ref.norm().clamp(min=1e-6))
                self.assertLess(rel, 5e-3, f"UTQEmbedding CUDA native rel={rel}")

                # Eager mode MUST reject negative, padded (>= orig_v), and >2^32 int64 token IDs with IndexError!
                with self.assertRaises(IndexError):
                    emb_cuda(torch.tensor([-1], dtype=torch.long, device="cuda:0"))
                with self.assertRaises(IndexError):
                    emb_cuda(torch.tensor([orig_v], dtype=torch.long, device="cuda:0"))
                with self.assertRaises(IndexError):
                    emb_cuda(torch.tensor([1 << 33], dtype=torch.int64, device="cuda:0"))

                # CUDA Graph capture (no host sync!) + OOB NaN guard (including int64 ID > 2^32!)
                emb_cg = UTQEmbedding.from_cuda_shard(
                    rt,
                    shard_p,
                    "emb",
                    rate_x2=9,
                    cb_id=2,
                    orig_shape=[orig_v, orig_d],
                    dtype=torch.bfloat16,
                    capture_safe=True,
                )
                static_ids = torch.tensor([0, 31, 76, orig_v, 1 << 33], dtype=torch.int64, device="cuda:0")
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    eager_out = emb_cg(static_ids)
                torch.cuda.current_stream().wait_stream(s)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    graph_out = emb_cg(static_ids)
                cg.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(graph_out[:3], eager_out[:3]))
                self.assertTrue(bool(torch.isnan(graph_out[3:]).all().item()))
            finally:
                rt.close()


if __name__ == "__main__":
    unittest.main()
