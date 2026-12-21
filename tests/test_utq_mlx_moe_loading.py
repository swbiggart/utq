# SPDX-License-Identifier: Apache-2.0
"""UTQ MLX moe_loading tests."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from utq_mlx_fixtures import (
    HAS_MLX_LM,
    _FakeDistGroup,
    _rel_rms,
)


@unittest.skipUnless(HAS_MLX_LM, "Requires Apple Silicon MLX + mlx-lm")
class TestUtqMlxLoadTinyMoE(unittest.TestCase):
    """End-to-end `load` & `utq mlx generate` tests on tiny complete MoE checkpoints."""

    def _build_tiny_complete_qwen3_moe(
        self, root: pathlib.Path, *, complete: bool = True, drop_down_moe: bool = False
    ) -> pathlib.Path:
        import numpy as np
        from safetensors.numpy import save_file
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_FORMAT_VERSION,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            finalize_utq_dir,
            write_aligned_safetensors_streaming,
        )

        base_dir = root / "base"
        out_dir = root / "utq"
        base_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)

        H, I, E, top_k, V = 128, 128, 8, 2, 64  # noqa: E741
        num_layers = 2
        cfg = {
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "dtype": "bfloat16",
            "hidden_size": H,
            "num_hidden_layers": num_layers,
            "intermediate_size": 256,
            "moe_intermediate_size": I,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "num_experts": E,
            "num_experts_per_tok": top_k,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "rms_norm_eps": 1e-6,
            "vocab_size": V,
            "rope_theta": 10000.0,
            "tie_word_embeddings": False,
            "max_position_embeddings": 512,
            "norm_topk_prob": True,
        }
        (base_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
        vocab = {f"tok{i}": i for i in range(V)}
        vocab["<|endoftext|>"] = 0
        tok_json = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {
                    "id": 0,
                    "content": "<|endoftext|>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
            ],
            "normalizer": None,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": None,
            "decoder": None,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<|endoftext|>"},
        }
        (base_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
        (base_dir / "tokenizer_config.json").write_text(
            json.dumps({"eos_token": "<|endoftext|>", "tokenizer_class": "PreTrainedTokenizerFast"}),
            encoding="utf-8",
        )

        rng = np.random.default_rng(202606)

        def _pack_shard(
            dense_in: list[tuple[str, int, int, int, int, str | None]],
            moe_in: list[tuple[str, int, int, int, int, int, str | None]],
        ) -> tuple[list[TensorWriteSpec], dict[str, str]]:
            specs: list[TensorWriteSpec] = []
            cb_map: dict[str, int] = {}
            rate_map: dict[str, int] = {}
            su_aliases: dict[str, str] = {}
            orig_shapes: dict[str, list[int]] = {}
            kind_map: dict[str, str] = {}
            for pfx, n, k, rx2, cid, alias in dense_in:
                pad_n = ((n + 31) // 32) * 32
                pad_k = ((k + 127) // 128) * 128
                tw = rng.integers(0, 2**32, size=(pad_n // 32, pad_k // 8, 4 * rx2), dtype=np.uint32)
                sr = (0.02 + 0.02 * rng.random(pad_n)).astype(np.float32)
                specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", list(tw.shape), tw.tobytes()))
                specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", list(sr.shape), sr.tobytes()))
                if alias is None:
                    su = rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32)
                    specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", list(su.shape), su.tobytes()))
                else:
                    su_aliases[pfx] = alias
                cb_map[pfx] = cid
                rate_map[pfx] = rx2
                orig_shapes[pfx] = [n, k]
                kind_map[pfx] = "embedding" if pfx.endswith("embed_tokens") else "dense"
            for pfx, e_cnt, n, k, rx2, cid, alias in moe_in:
                pad_n = ((n + 31) // 32) * 32
                pad_k = ((k + 127) // 128) * 128
                tw = rng.integers(0, 2**32, size=(e_cnt, pad_n // 32, pad_k // 8, 4 * rx2), dtype=np.uint32)
                sr = (0.02 + 0.02 * rng.random((e_cnt, pad_n))).astype(np.float32)
                specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", list(tw.shape), tw.tobytes()))
                specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", list(sr.shape), sr.tobytes()))
                if alias is None:
                    su = rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32)
                    specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", list(su.shape), su.tobytes()))
                else:
                    su_aliases[pfx] = alias
                cb_map[pfx] = cid
                rate_map[pfx] = rx2
                orig_shapes[pfx] = [e_cnt, n, k]
                kind_map[pfx] = "moe"
            meta = {
                "format": "utq.v1",
                "format_version": str(UTQ_FORMAT_VERSION),
                "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "codebook_map_json": json.dumps(cb_map, separators=(",", ":")),
                "bpw_x2_map_json": json.dumps(rate_map, separators=(",", ":")),
                "orig_shapes_json": json.dumps(orig_shapes, separators=(",", ":")),
                "kind_map_json": json.dumps(kind_map, separators=(",", ":")),
            }
            if su_aliases:
                meta["signs_alias_json"] = json.dumps(su_aliases, separators=(",", ":"))
            return specs, meta

        base_tensors: dict[str, np.ndarray] = {
            "model.norm.weight": np.ones((H,), dtype=np.float32),
            "model.embed_tokens.weight": np.zeros((V, H), dtype=np.float32),
            "lm_head.weight": np.zeros((V, H), dtype=np.float32),
        }
        eh_specs, eh_meta = _pack_shard(
            [("model.embed_tokens", V, H, 8, 2, None), ("lm_head", V, H, 8, 2, None)],
            [],
        )
        write_aligned_safetensors_streaming(out_dir / "model-utq-embed_head.safetensors", eh_specs, eh_meta)

        for li in range(num_layers):
            lp = f"model.layers.{li}"
            base_tensors[f"{lp}.input_layernorm.weight"] = np.ones((H,), dtype=np.float32)
            base_tensors[f"{lp}.post_attention_layernorm.weight"] = np.ones((H,), dtype=np.float32)
            base_tensors[f"{lp}.self_attn.q_norm.weight"] = np.ones((64,), dtype=np.float32)
            base_tensors[f"{lp}.self_attn.k_norm.weight"] = np.ones((64,), dtype=np.float32)
            base_tensors[f"{lp}.mlp.gate.weight"] = (rng.standard_normal((E, H)) * 0.1).astype(np.float32)
            for ei in range(E):
                base_tensors[f"{lp}.mlp.experts.{ei}.gate_proj.weight"] = np.zeros((I, H), dtype=np.float32)
                base_tensors[f"{lp}.mlp.experts.{ei}.up_proj.weight"] = np.zeros((I, H), dtype=np.float32)
                base_tensors[f"{lp}.mlp.experts.{ei}.down_proj.weight"] = np.zeros((H, I), dtype=np.float32)

            dense_projs = [
                (f"{lp}.self_attn.q_proj", 128, H, 8, 2, None),
                (f"{lp}.self_attn.k_proj", 128, H, 8, 2, f"{lp}.self_attn.q_proj.signs"),
                (f"{lp}.self_attn.v_proj", 128, H, 8, 2, f"{lp}.self_attn.q_proj.signs"),
                (f"{lp}.self_attn.o_proj", H, 128, 8, 2, None),
            ]
            moe_projs = [
                (f"{lp}.mlp.experts.gate_proj", E, I, H, 7, 0, None),
                (f"{lp}.mlp.experts.up_proj", E, I, H, 7, 0, f"{lp}.mlp.experts.gate_proj.signs"),
            ]
            if not (drop_down_moe and li == 0):
                moe_projs.append((f"{lp}.mlp.experts.down_proj", E, H, I, 7, 0, None))
            lspecs, lmeta = _pack_shard(dense_projs, moe_projs)
            write_aligned_safetensors_streaming(out_dir / f"model-utq-L{li:03d}.safetensors", lspecs, lmeta)

        save_file(base_tensors, str(base_dir / "model.safetensors"))
        if complete:
            finalize_utq_dir(out_dir, complete_from=base_dir, expected_layers=list(range(num_layers)))
        else:
            finalize_utq_dir(out_dir, model_dir=base_dir, expected_layers=list(range(num_layers)))
        return out_dir

    def test_load_forward_and_cli_generate_tiny_qwen3_moe(self) -> None:
        import io
        from contextlib import redirect_stdout
        import mlx.core as mx
        import numpy as np
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.models.switch_layers import SwitchGLU
        from utq import cli
        from utq.mlx import (
            UTQMLXEmbedding,
            UTQMLXLinear,
            UTQMLXSwitchGLU,
            dequantize_utq_mlx,
            load,
        )

        with tempfile.TemporaryDirectory() as td:
            utq_dir = self._build_tiny_complete_qwen3_moe(pathlib.Path(td))
            model, tokenizer = load(utq_dir)

            self.assertIsInstance(model.model.embed_tokens, UTQMLXEmbedding)
            self.assertIsInstance(model.lm_head, UTQMLXLinear)
            for li in range(2):
                sw = model.model.layers[li].mlp.switch_mlp
                self.assertIsInstance(sw, UTQMLXSwitchGLU)
                self.assertIs(sw.up_s_u, sw.gate_s_u)

            # Build exact dequantized SwitchGLU reference for layer 0 & compare direct SwitchGLU forward
            sw0 = model.model.layers[0].mlp.switch_mlp
            ref_sw0 = SwitchGLU(128, 128, 8)
            ref_sw0.gate_proj.weight = dequantize_utq_mlx(
                sw0.gate_trellis, sw0.gate_s_row, sw0.gate_s_u, sw0.gate_codebook_id, out_dtype=mx.float32
            )
            ref_sw0.up_proj.weight = dequantize_utq_mlx(
                sw0.up_trellis, sw0.up_s_row, sw0.up_s_u, sw0.up_codebook_id, out_dtype=mx.float32
            )
            ref_sw0.down_proj.weight = dequantize_utq_mlx(
                sw0.down_trellis, sw0.down_s_row, sw0.down_s_u, sw0.down_codebook_id, out_dtype=mx.float32
            )
            mx.eval(ref_sw0.parameters())

            rng = np.random.default_rng(7001)
            for m in (1, 4, 24):
                x = mx.array((rng.standard_normal((1, m, 128)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
                inds = mx.array(rng.integers(0, 8, size=(1, m, 2), dtype=np.uint32))
                y_utq = sw0(x, inds).astype(mx.float32)
                y_ref = ref_sw0(x.astype(mx.float32), inds)
                mx.eval(y_utq, y_ref)
                rel = _rel_rms(
                    np.array(y_utq, dtype=np.float64).ravel().tolist(),
                    np.array(y_ref, dtype=np.float64).ravel().tolist(),
                )
                self.assertLess(rel, 1.5e-2, f"qwen3_moe SwitchGLU M={m} rel={rel}")

            # End-to-end model prefill (M=20) + decode (M=1) with KV cache
            cache = make_prompt_cache(model)
            logits_pre = model(mx.array([list(range(1, 21))], dtype=mx.int32), cache=cache)
            logits_dec = model(mx.array([[5]], dtype=mx.int32), cache=cache)
            mx.eval(logits_pre, logits_dec)
            self.assertEqual(tuple(logits_pre.shape), (1, 20, 64))
            self.assertEqual(tuple(logits_dec.shape), (1, 1, 64))
            self.assertTrue(bool(mx.all(mx.isfinite(logits_pre)).item()))
            self.assertTrue(bool(mx.all(mx.isfinite(logits_dec)).item()))
            self.assertIsNotNone(tokenizer)

            # End-to-end `utq mlx generate` CLI smoke test on the MoE checkpoint
            parser = cli.build_parser()
            ns = parser.parse_args([
                "mlx", "generate",
                str(utq_dir),
                "--prompt",
                "tok1 tok2",
                "--max-tokens",
                "4",
                "--ignore-chat-template",
                "--json",
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ns.func(ns)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["generation_tokens"], 4)

    def test_moe_loader_fails_closed_on_incomplete_triplet_and_overlay(self) -> None:
        from utq.mlx import load

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            bad_triplet = self._build_tiny_complete_qwen3_moe(root / "bad_triplet", complete=True, drop_down_moe=True)
            with self.assertRaises(ValueError):
                load(bad_triplet)

            overlay_dir = self._build_tiny_complete_qwen3_moe(root / "overlay", complete=False)
            with self.assertRaises(ValueError):
                load(overlay_dir)

    def test_moe_module_path_resolution_variants(self) -> None:
        from mlx_lm.utils import _get_classes
        from utq.mlx import _resolve_mlx_moe_module_path

        # Verify Qwen3.5-MoE multimodal prefix remap: model.language_model.layers.0.mlp.experts -> language_model.model.layers.0.mlp.switch_mlp
        cfg_q35m = {
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {
                "attention_bias": False,
                "dtype": "bfloat16",
                "full_attention_interval": 2,
                "head_dim": 64,
                "hidden_size": 128,
                "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 32,
                "max_position_embeddings": 256,
                "model_type": "qwen3_5_moe_text",
                "num_attention_heads": 2,
                "num_hidden_layers": 2,
                "num_key_value_heads": 2,
                "partial_rotary_factor": 0.25,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 100000.0,
                    "rope_type": "default",
                },
                "tie_word_embeddings": False,
                "vocab_size": 64,
            },
        }
        cls, args_cls = _get_classes(cfg_q35m)
        m35 = cls(args_cls.from_dict(cfg_q35m))
        self.assertEqual(
            _resolve_mlx_moe_module_path(m35, "model.language_model.layers.0.mlp.experts"),
            "language_model.model.layers.0.mlp.switch_mlp",
        )
        self.assertEqual(
            _resolve_mlx_moe_module_path(m35, "language_model.model.layers.1.mlp.switch_mlp"),
            "language_model.model.layers.1.mlp.switch_mlp",
        )
        self.assertIsNone(_resolve_mlx_moe_module_path(m35, "model.language_model.layers.99.mlp.experts"))

        # Verify DeepSeek-V4.1 path remap, DeepseekV41SwiGLU activation inference, and TP=2 sharding
        try:
            ds_cls, ds_args_cls = _get_classes({"model_type": "deepseek_v41"})
        except ValueError:
            ds_cls = None
        if ds_cls is not None:
            import mlx.core as mx
            from utq.mlx import (
                UTQMLXSwitchGLU,
                _infer_switch_glu_activation,
                shard_utq_mlx_model,
            )

            cfg_ds41 = {
                "model_type": "deepseek_v41",
                "vocab_size": 64,
                "hidden_size": 256,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "head_dim": 128,
                "q_lora_rank": 64,
                "qk_rope_head_dim": 64,
                "o_groups": 2,
                "o_lora_rank": 64,
                "moe_intermediate_size": 256,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "swiglu_limit": 10.0,
                "compress_ratios": [1],
                "kv_source_layer_ids": [0],
                "index_source_layer_ids": [0],
                "index_n_heads": 2,
                "index_head_dim": 64,
                "hc_mult": 2,
            }
            m_ds41 = ds_cls(ds_args_cls.from_dict(cfg_ds41))
            self.assertEqual(
                _resolve_mlx_moe_module_path(m_ds41, "layers.0.ffn.experts"),
                "model.layers.0.mlp.experts.switch_mlp",
            )
            self.assertEqual(
                _resolve_mlx_moe_module_path(m_ds41, "model.layers.0.mlp.experts"),
                "model.layers.0.mlp.experts.switch_mlp",
            )
            sw_orig = m_ds41.model.layers[0].mlp.experts.switch_mlp
            self.assertEqual(_infer_switch_glu_activation(sw_orig), (1, 10.0, 0.0, None))
            # Swap in UTQMLXSwitchGLU and verify deepseek_v41.Model.shard(TP=2) shards it cleanly!
            su_h = mx.zeros((256 // 32,), dtype=mx.uint32)
            utq_sw = UTQMLXSwitchGLU(
                mx.zeros((8, 256 // 32, 256 // 8, 28), dtype=mx.uint32),
                mx.ones((8, 256), dtype=mx.float32),
                su_h,
                0,
                mx.zeros((8, 256 // 32, 256 // 8, 28), dtype=mx.uint32),
                mx.ones((8, 256), dtype=mx.float32),
                su_h,
                0,
                mx.zeros((8, 256 // 32, 256 // 8, 28), dtype=mx.uint32),
                mx.ones((8, 256), dtype=mx.float32),
                mx.zeros((256 // 32,), dtype=mx.uint32),
                0,
                act_mode=1,
                swiglu_limit=10.0,
            )
            m_ds41.model.layers[0].mlp.experts.switch_mlp = utq_sw
            shard_utq_mlx_model(m_ds41, _FakeDistGroup(0, 2))
            self.assertEqual(utq_sw.hidden_dims, 128)
            self.assertIsNotNone(utq_sw._validated_geom)
            self.assertIsNotNone(m_ds41.model.layers[0].mlp.sharding_group)


if __name__ == "__main__":
    unittest.main()
