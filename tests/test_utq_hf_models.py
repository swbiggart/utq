# SPDX-License-Identifier: Apache-2.0
"""UTQ Hugging Face models tests."""
from __future__ import annotations

import json
import os
import pathlib
import sys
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
class TestUtqHf(unittest.TestCase):
    def test_utq_linear_independent_ref_and_multi_m_shapes(self) -> None:
        from utq.hf import UTQLinear
        import utq_decode_ref as uref

        g = torch.Generator().manual_seed(2026)
        luts = uref.load_canonical_luts()

        # Non-aligned orig_shape=[45, 190] + bias compared against independent FP64 utq_decode_ref!
        orig_n, orig_k, rx2, cid = 45, 190, 9, 2
        tw, sr, su, _ = _make_utq_dense_triplet(g, orig_n, orig_k, rx2)
        bias = torch.randn((orig_n,), generator=g, dtype=torch.float32)
        lin = UTQLinear.from_tensors(
            tw, sr, su, cb_id=cid, orig_shape=[orig_n, orig_k], bias=bias, device="cpu", dtype=torch.float32
        )

        tw_b = _tensor_le_u32_bytes(tw)
        sr_b = _tensor_le_f32_bytes(sr)
        su_b = _tensor_le_u32_bytes(su)
        tshape = list(tw.shape)
        su_shape = list(su.shape)
        bias_list = bias.tolist()

        # Test multi-M shapes: M=0, M=1, M=3, M=4, M=7, and 3D [2, 5, orig_k]
        for shape in ((0, orig_k), (1, orig_k), (3, orig_k), (4, orig_k), (7, orig_k), (2, 5, orig_k)):
            x = torch.randn(shape, generator=g, dtype=torch.float32)
            y_got = lin(x)
            self.assertEqual(tuple(y_got.shape), (*shape[:-1], orig_n))
            if x.numel() == 0:
                continue
            x2d = x.reshape(-1, orig_k)
            y2d = y_got.reshape(-1, orig_n)
            for row_i in range(int(x2d.shape[0])):
                y_ref = uref.ref_matvec_f64(
                    tw_b,
                    tshape,
                    sr_b,
                    su_b,
                    su_shape,
                    cid,
                    x2d[row_i].tolist(),
                    orig_shape=[orig_n, orig_k],
                    luts=luts,
                    use_numpy=False,
                )
                y_ref_b = [yr + b for yr, b in zip(y_ref, bias_list)]
                max_err = max(abs(a - b) for a, b in zip(y2d[row_i].tolist(), y_ref_b))
                self.assertLess(max_err, 5e-4, f"shape={shape} row={row_i} max_err={max_err}")

        # Verify exact device mismatch guard on CUDA-runtime UTQLinear without needing a live GPU
        class _DummyRuntime:
            device_id = 1

        lin_cuda_stub = UTQLinear.__new__(UTQLinear)
        torch.nn.Module.__init__(lin_cuda_stub)
        lin_cuda_stub.in_features = orig_k
        lin_cuda_stub.out_features = orig_n
        lin_cuda_stub.padded_in = 256
        lin_cuda_stub.padded_out = 64
        lin_cuda_stub.rate_x2 = rx2
        lin_cuda_stub.codebook_id = cid
        lin_cuda_stub.prefill_threshold = 4
        lin_cuda_stub._runtime = _DummyRuntime()
        lin_cuda_stub._proj_handle = 0
        lin_cuda_stub._cuda_device = torch.device("cuda:1")
        lin_cuda_stub.weight = None
        lin_cuda_stub.bias = None
        with self.assertRaises(RuntimeError):
            lin_cuda_stub(torch.zeros((1, orig_k), dtype=torch.float32))

    def test_utq_embedding_ref_parity_bounds_chunking_and_dtype_casts(self) -> None:
        from utq.hf import UTQEmbedding
        import utq_decode_ref as uref

        g = torch.Generator().manual_seed(2027)
        luts = uref.load_canonical_luts()

        # 170 rows -> 6 padded 32-row tiles (pad_V=192), orig_D=128
        orig_v, orig_d = 170, 128
        tw_e, sr_e, su_e, _ = _make_utq_dense_triplet(g, orig_v, orig_d, 8)
        tw_b = _tensor_le_u32_bytes(tw_e)
        sr_b = _tensor_le_f32_bytes(sr_e)
        su_b = _tensor_le_u32_bytes(su_e)

        # chunk_tiles=2 forces multi-chunk path across 6 unique tiles!
        emb_tile = UTQEmbedding(
            tw_e,
            sr_e,
            su_e,
            cb_id=2,
            orig_shape=[orig_v, orig_d],
            device="cpu",
            dtype=torch.float32,
            materialize=False,
            chunk_tiles=2,
        )
        emb_mat = UTQEmbedding(
            tw_e,
            sr_e,
            su_e,
            cb_id=2,
            orig_shape=[orig_v, orig_d],
            device="cpu",
            dtype=torch.float32,
            materialize=True,
        )

        # Compare both tile (M=1 & chunked M>1) and materialized against independent utq_decode_ref
        for id_list in ([7], [0, 31, 32, 65, 100, 130, 169, 7, 0]):
            ids = torch.tensor([id_list], dtype=torch.long)
            out_tile = emb_tile(ids)
            out_mat = emb_mat(ids)
            ref_rows = uref.embedding_lookup_f64(
                tw_b,
                list(tw_e.shape),
                sr_b,
                su_b,
                list(su_e.shape),
                2,
                id_list,
                orig_shape=[orig_v, orig_d],
                luts=luts,
                use_numpy=False,
            )
            ref_t = torch.tensor([ref_rows], dtype=torch.float32)
            self.assertEqual(tuple(out_tile.shape), (1, len(id_list), orig_d))
            self.assertLess(float((out_tile - ref_t).abs().max().item()), 1e-4)
            self.assertEqual(float((out_tile - out_mat).abs().max().item()), 0.0)

        # Strict bounds checks: negative IDs AND padded rows [orig_v, pad32(orig_v)) MUST raise IndexError!
        for bad_ids in (
            torch.tensor([-1]),
            torch.tensor([orig_v]),
            torch.tensor([orig_v + 5]),
            torch.tensor([192]),
            torch.tensor([[0, orig_v]]),
            torch.tensor([[5, -3]]),
        ):
            with self.assertRaises(IndexError, msg=f"Expected IndexError for bad_ids={bad_ids.tolist()}"):
                emb_tile(bad_ids)

        # .half() / .bfloat16() / .float() / .to(dtype=...) must update out_dtype while preserving
        # internal decode buffer dtypes (int32 / float32 / int64)!
        for cast_fn, exp_dt in (
            (lambda m: m.half(), torch.float16),
            (lambda m: m.bfloat16(), torch.bfloat16),
            (lambda m: m.to(dtype=torch.float16), torch.float16),
            (lambda m: m.float(), torch.float32),
        ):
            cast_fn(emb_tile)
            self.assertEqual(emb_tile.out_dtype, exp_dt)
            self.assertEqual(emb_tile._trellis.dtype, torch.int32)
            self.assertEqual(emb_tile._s_row.dtype, torch.float32)
            self.assertEqual(emb_tile._su_f32.dtype, torch.float32)
            self.assertEqual(emb_tile._H128.dtype, torch.float32)
            self.assertEqual(emb_tile._lut_f32.dtype, torch.float32)
            self.assertEqual(emb_tile._lanes.dtype, torch.int64)
            y_cast = emb_tile(torch.tensor([[0, 32, 169]], dtype=torch.long))
            self.assertEqual(y_cast.dtype, exp_dt)
            self.assertTrue(torch.isfinite(y_cast).all())

    def test_hf_fail_closed_meta_buffers_and_passthrough_shapes(self) -> None:
        from utq.hf import _materialize_meta_buffers, _set_param_or_buffer

        class _ToyMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty((4, 8), device="meta"))
                self.register_buffer("unknown_state", torch.empty((4,), device="meta"))

        m = _ToyMod()
        with self.assertRaises(ValueError):
            _set_param_or_buffer(m, "weight", torch.zeros((4, 16)))
        with self.assertRaises(ValueError):
            _set_param_or_buffer(m, "unknown_state", torch.zeros((8,)))
        with self.assertRaises(RuntimeError):
            _materialize_meta_buffers(m, torch.device("cpu"))

        # Known non-persistent buffer (`inv_freq`) on a buffer-only module whose constructor does NOT
        # accept `(config, device)` and whose model `_init_weights` is a no-op MUST fail closed!
        class _BadCtorRotaryMod(torch.nn.Module):
            def __init__(self, required_dim: int) -> None:
                super().__init__()
                self.config = {"dim": required_dim}
                self.register_buffer("inv_freq", torch.empty((4,), device="meta"), persistent=False)

        class _WrapperNoopInit(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.rotary = _BadCtorRotaryMod(8)

            def _init_weights(self, _mod: torch.nn.Module) -> None:
                return None

        w_noop = _WrapperNoopInit()
        with self.assertRaises(RuntimeError):
            _materialize_meta_buffers(w_noop, torch.device("cpu"))
        self.assertEqual(w_noop.rotary._buffers["inv_freq"].device.type, "meta")

        # Deterministic in-place `_init_weights` (e.g. NGram prime/multiplier table) MUST succeed!
        class _WrapperDetInit(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.rotary = _BadCtorRotaryMod(8)

            def _init_weights(self, mod: torch.nn.Module) -> None:
                if isinstance(mod, _BadCtorRotaryMod):
                    mod.inv_freq.copy_(torch.tensor([1.0, 0.5, 0.25, 0.125], device=mod.inv_freq.device))

        w_det = _WrapperDetInit()
        _materialize_meta_buffers(w_det, torch.device("cpu"))
        self.assertEqual(w_det.rotary.inv_freq.device.type, "cpu")
        self.assertTrue(torch.equal(w_det.rotary.inv_freq, torch.tensor([1.0, 0.5, 0.25, 0.125])))

    def test_load_utq_model_complete_tiny_llama_cpu_and_optional_cuda(self) -> None:
        from utq.hf import UTQEmbedding, UTQLinear, load
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            finalize_utq_dir,
            verify_utq_dir,
            write_aligned_safetensors_streaming,
        )

        g = torch.Generator().manual_seed(31415)
        vocab, hidden, inter = 64, 128, 256
        cfg = transformers.LlamaConfig(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            tie_word_embeddings=True,
            rms_norm_eps=1e-6,
        )
        cfg.architectures = ["LlamaForCausalLM"]

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base_tiny_llama"
            base_dir.mkdir()
            cfg.save_pretrained(str(base_dir))
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "LlamaTokenizer"}\n', encoding="utf-8")

            # Build real reference state dict for norms + dummy base weights (omit tied lm_head alias like HF)
            ref_model = transformers.LlamaForCausalLM(cfg).eval()
            sd = {k: v.clone() for k, v in ref_model.state_dict().items() if k != "lm_head.weight"}
            save_file(sd, str(base_dir / "model.safetensors"))

            # Quantize layer 0 linears + embed_tokens (tied_weights=True) into UTQ shards
            utq_dir = root / "tiny_llama_utq_complete"
            utq_dir.mkdir()
            l0_specs: list[TensorWriteSpec] = []
            l0_cb: dict[str, int] = {}
            l0_rm: dict[str, int] = {}
            l0_aliases: dict[str, str] = {}

            # Shared s_u across q/k/v and across gate/up
            su_qkv = torch.randint(-2**31, 2**31 - 1, (hidden // 32,), generator=g, dtype=torch.int32)
            su_mlp = torch.randint(-2**31, 2**31 - 1, (hidden // 32,), generator=g, dtype=torch.int32)
            projs = [
                ("model.layers.0.self_attn.q_proj", hidden, hidden, 9, 2, su_qkv, None),
                ("model.layers.0.self_attn.k_proj", hidden // 2, hidden, 9, 2, su_qkv, "model.layers.0.self_attn.q_proj.signs"),
                ("model.layers.0.self_attn.v_proj", hidden // 2, hidden, 9, 2, su_qkv, "model.layers.0.self_attn.q_proj.signs"),
                ("model.layers.0.self_attn.o_proj", hidden, hidden, 9, 2, None, None),
                ("model.layers.0.mlp.gate_proj", inter, hidden, 8, 2, su_mlp, None),
                ("model.layers.0.mlp.up_proj", inter, hidden, 8, 2, su_mlp, "model.layers.0.mlp.gate_proj.signs"),
                ("model.layers.0.mlp.down_proj", hidden, inter, 8, 2, None, None),
            ]
            for pfx, n_dim, k_dim, rx2, cid, su_ov, alias in projs:
                tw, sr, su, _ = _make_utq_dense_triplet(g, n_dim, k_dim, rx2, su_override=su_ov)
                l0_specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", list(tw.shape), tw))
                l0_specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", list(sr.shape), sr))
                if alias is None:
                    l0_specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", list(su.shape), su))
                else:
                    l0_aliases[pfx] = alias
                l0_cb[pfx] = cid
                l0_rm[pfx] = rx2

            write_aligned_safetensors_streaming(
                utq_dir / "model-utq-L000.safetensors",
                l0_specs,
                metadata={
                    "schema_version": "utq.v1",
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_map_json": json.dumps(l0_cb),
                    "bpw_x2_map_json": json.dumps(l0_rm),
                    "signs_alias_json": json.dumps(l0_aliases),
                },
            )

            # Embedding shard (kind="embedding", tied_weights=True -> lm_head ties cleanly!)
            epfx = "model.embed_tokens"
            tw_e, sr_e, su_e, _ = _make_utq_dense_triplet(g, vocab, hidden, 8)
            write_aligned_safetensors_streaming(
                utq_dir / "model-utq-embed.safetensors",
                [
                    TensorWriteSpec(f"{epfx}.trellis", "U32", list(tw_e.shape), tw_e),
                    TensorWriteSpec(f"{epfx}.scales", "F32", list(sr_e.shape), sr_e),
                    TensorWriteSpec(f"{epfx}.signs", "U32", list(su_e.shape), su_e),
                ],
                metadata={
                    "schema_version": "utq.v1",
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "codebook_id": "2",
                    "bpw_x2": "8",
                    "kind_map_json": json.dumps({epfx: "embedding"}),
                    "tied_weights_json": json.dumps({epfx: True}),
                },
            )

            # Empty complete passthrough MUST fail closed by default!
            with self.assertRaises(ValueError):
                finalize_utq_dir(
                    utq_dir, complete_from=base_dir, exclude_prefixes=["model."], require_license=True
                )

            # Finalize self-contained complete checkpoint & remove base_dir to prove zero base-cache dependency!
            finalize_utq_dir(utq_dir, complete_from=base_dir, require_license=True)
            for p in list(base_dir.iterdir()):
                p.unlink()
            base_dir.rmdir()

            ver = verify_utq_dir(utq_dir, strict_align=True, verify_hashes=True)
            self.assertEqual(ver["packaging_mode"], "complete")

            # Load on CPU with ZERO base_dir present!
            m_cpu = load(
                utq_dir, device="cpu", dtype=torch.float32, materialize=True, return_tokenizer=False
            )
            self.assertIsInstance(m_cpu.model.embed_tokens, UTQEmbedding)
            self.assertIsInstance(m_cpu.lm_head, UTQLinear)
            self.assertIsInstance(m_cpu.model.layers[0].self_attn.q_proj, UTQLinear)
            ids = torch.tensor([[1, 5, 17, 42]], dtype=torch.long)
            with torch.no_grad():
                logits_cpu = m_cpu(input_ids=ids).logits
            self.assertEqual(tuple(logits_cpu.shape), (1, 4, vocab))
            self.assertTrue(torch.isfinite(logits_cpu).all())

            # Path traversal in utq_config.json MUST be rejected by verify_utq_dir / load!
            cfg_path = utq_dir / "utq_config.json"
            orig_cfg_txt = cfg_path.read_text(encoding="utf-8")
            bad_cfg = json.loads(orig_cfg_txt)
            bad_cfg["passthrough_shards"] = ["../escape.safetensors"]
            cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_utq_dir(utq_dir)
            cfg_path.write_text(orig_cfg_txt, encoding="utf-8")

            # Optional live CUDA native runtime parity check (skipped cleanly when CUDA is unavailable)
            if torch.cuda.is_available() and (
                os.environ.get("UTQ_CUDA_RUNTIME_LIB")
                and pathlib.Path(os.environ["UTQ_CUDA_RUNTIME_LIB"]).is_file()
            ):
                m_cuda = load(
                    utq_dir,
                    device="cuda",
                    dtype=torch.bfloat16,
                    materialize=False,
                    materialize_embedding=False,
                    return_tokenizer=False,
                )
                self.assertIsNotNone(m_cuda._utq_cuda_runtime)
                self.assertIsInstance(m_cuda.model.layers[0].self_attn.q_proj, UTQLinear)
                self.assertIsNotNone(m_cuda.model.layers[0].self_attn.q_proj._runtime)
                ids_gpu = ids.to("cuda")
                with torch.no_grad():
                    logits_pre = m_cuda(input_ids=ids_gpu).logits.float().cpu()
                    logits_dec = m_cuda(input_ids=ids_gpu[:, :1]).logits.float().cpu()
                self.assertTrue(torch.isfinite(logits_pre).all())
                self.assertTrue(torch.isfinite(logits_dec).all())
                rel_pre = float((logits_pre - logits_cpu).norm() / logits_cpu.norm().clamp_min(1e-6))
                self.assertLess(rel_pre, 2e-2, f"CUDA BF16 vs CPU FP32 prefill drift too high: {rel_pre}")
                with torch.no_grad():
                    logits_cpu_1 = m_cpu(input_ids=ids[:, :1]).logits
                rel_dec = float((logits_dec - logits_cpu_1).norm() / logits_cpu_1.norm().clamp_min(1e-6))
                self.assertLess(rel_dec, 2e-2, f"CUDA BF16 vs CPU FP32 decode drift too high: {rel_dec}")
                m_cuda._utq_cuda_runtime.close()

    def test_pack_output_only_config_stamp_and_text_only_causal_lm(self) -> None:
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            base_manifest_sha256,
            complete_base_manifest_sha256,
            finalize_utq_dir,
            inspect_utq_safetensors,
            verify_utq_dir,
            write_aligned_safetensors_streaming,
        )

        g = torch.Generator().manual_seed(4040)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base_vlm"
            base_dir.mkdir()
            raw_cfg = {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "language_model_only": False,
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": 128,
                    "num_hidden_layers": 1,
                    "tie_word_embeddings": False,
                },
                "vision_config": {"depth": 2, "hidden_size": 64},
            }
            (base_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")
            src_cfg_bytes = (base_dir / "config.json").read_bytes()
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
            save_file(
                {
                    "model.language_model.layers.0.mlp.gate_proj.weight": torch.zeros((64, 128), dtype=torch.bfloat16),
                    "model.language_model.norm.weight": torch.ones((128,), dtype=torch.bfloat16),
                    "model.visual.blocks.0.weight": torch.zeros((64, 64), dtype=torch.bfloat16),
                },
                str(base_dir / "model.safetensors"),
            )
            expected_base_hdr_sha = base_manifest_sha256(base_dir)

            utq_dir = root / "utq_text_only_complete"
            utq_dir.mkdir()
            pfx = "model.language_model.layers.0.mlp.gate_proj"
            tw, sr, su, _ = _make_utq_dense_triplet(g, 64, 128, 9)
            write_aligned_safetensors_streaming(
                utq_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{pfx}.trellis", "U32", list(tw.shape), tw),
                    TensorWriteSpec(f"{pfx}.scales", "F32", list(sr.shape), sr),
                    TensorWriteSpec(f"{pfx}.signs", "U32", list(su.shape), su),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_id": "2",
                    "bpw_x2": "9",
                },
            )

            # Source dir MUST NEVER be mutated in place
            with self.assertRaises(ValueError):
                finalize_utq_dir(base_dir, complete_from=base_dir)

            finalize_utq_dir(
                utq_dir,
                complete_from=base_dir,
                exclude_prefixes=["model.visual."],
                require_license=True,
            )

            # Unmodified source config.json bytes
            self.assertEqual((base_dir / "config.json").read_bytes(), src_cfg_bytes)

            # Output config.json carries exact UTQ stamp + clean text-only CausalLM arch
            out_cfg = json.loads((utq_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                out_cfg["quantization_config"],
                {
                    "quant_method": "utq",
                    "format": "utq.v1",
                    "min_reader_version": 1,
                    "packaging_mode": "complete",
                },
            )
            self.assertEqual(out_cfg["architectures"], ["Qwen3_5ForCausalLM"])
            self.assertTrue(out_cfg["language_model_only"])

            # base_manifest_sha256 was computed on the UNMODIFIED source config.json!
            utq_cfg = json.loads((utq_dir / "utq_config.json").read_text(encoding="utf-8"))
            pt_sha = inspect_utq_safetensors(utq_dir / "model-utq-passthrough.safetensors", compute_sha256=True)["sha256"]
            self.assertEqual(
                utq_cfg["base_manifest_sha256"],
                complete_base_manifest_sha256(expected_base_hdr_sha, {"model-utq-passthrough.safetensors": pt_sha}),
            )

            # verify_utq_dir accepts stamped config cleanly with zero warnings
            ver = verify_utq_dir(utq_dir, strict_align=True, verify_hashes=True)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["warnings"], [])

            # Tampering quantization_config.format MUST fail verify_utq_dir
            bad_cfg = dict(out_cfg)
            bad_cfg["quantization_config"] = dict(out_cfg["quantization_config"], format="utq.v99")
            (utq_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_utq_dir(utq_dir)

    def test_hf_hub_auto_download_and_offline_env(self) -> None:
        from utq.hf import _resolve_utq_model_dir

        with tempfile.TemporaryDirectory() as td:
            snap_dir = pathlib.Path(td) / "hub_snap"
            snap_dir.mkdir()
            calls: list[dict[str, object]] = []

            def _fake_snapshot_download(**kwargs):
                calls.append(dict(kwargs))
                return str(snap_dir)

            fake_mod = mock.MagicMock()
            fake_mod.snapshot_download.side_effect = _fake_snapshot_download

            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_mod}):
                # Local directory bypasses Hub download
                self.assertEqual(_resolve_utq_model_dir(snap_dir), snap_dir)
                self.assertEqual(len(calls), 0)

                # Non-existent local paths fail closed without hitting Hub
                with self.assertRaises(FileNotFoundError):
                    _resolve_utq_model_dir(pathlib.Path(td) / "does_not_exist")
                with self.assertRaises(FileNotFoundError):
                    _resolve_utq_model_dir("./relative_nonexistent_dir")
                self.assertEqual(len(calls), 0)

                # HF repo ID delegates to snapshot_download and honors HF_HUB_OFFLINE=1
                with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}, clear=False):
                    got = _resolve_utq_model_dir("org/demo-utq", revision="rev42")
                    self.assertEqual(got, snap_dir)
                    self.assertEqual(calls[-1]["repo_id"], "org/demo-utq")
                    self.assertEqual(calls[-1]["revision"], "rev42")
                    self.assertFalse(calls[-1]["local_files_only"])

                with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=False):
                    got2 = _resolve_utq_model_dir("org/demo-utq")
                    self.assertEqual(got2, snap_dir)
                    self.assertTrue(calls[-1]["local_files_only"])


if __name__ == "__main__":
    unittest.main()
