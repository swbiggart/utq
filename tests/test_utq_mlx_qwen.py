# SPDX-License-Identifier: Apache-2.0
"""UTQ MLX Qwen tests."""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest

from utq_mlx_fixtures import (
    HAS_MLX_LM,
)


@unittest.skipUnless(HAS_MLX_LM, "Requires Apple Silicon MLX + mlx-lm")
class TestUtqMlxLoadTinyQwen35(unittest.TestCase):
    """End-to-end `load` test on a tiny complete `qwen3_5` checkpoint (GDN + full attn)."""

    def _build_tiny_complete_qwen35(self, root: pathlib.Path, *, tied: bool = False) -> pathlib.Path:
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

        # Tiny 4-layer Qwen3.5 config: 3 GDN layers (0,1,2) + 1 full-attention layer (3)
        H, inter_dim, V = 128, 256, 64
        num_layers = 4
        cfg = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "tie_word_embeddings": tied,
            "text_config": {
                "attention_bias": False,
                "dtype": "float32",
                "full_attention_interval": 4,
                "head_dim": 64,
                "hidden_size": H,
                "intermediate_size": inter_dim,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 32,
                "max_position_embeddings": 1024,
                "model_type": "qwen3_5_text",
                "num_attention_heads": 2,
                "num_hidden_layers": num_layers,
                "num_key_value_heads": 2,
                "partial_rotary_factor": 0.25,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 100000.0,
                    "rope_type": "default",
                },
                "tie_word_embeddings": tied,
                "vocab_size": V,
            },
        }
        (base_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
        vocab = {f"<tok_{i}>": i for i in range(V)}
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

        rng = np.random.default_rng(2026)

        def _utq_specs(
            specs_in: list[tuple[str, int, int, int, int, str | None]],
            *,
            tied_pfx: str | None = None,
        ) -> tuple[list[TensorWriteSpec], dict[str, str]]:
            specs: list[TensorWriteSpec] = []
            cb_map: dict[str, int] = {}
            rate_map: dict[str, int] = {}
            su_aliases: dict[str, str] = {}
            orig_shapes: dict[str, list[int]] = {}
            for pfx, n, k, rx2, cid, alias in specs_in:
                pad_n = ((n + 31) // 32) * 32
                pad_k = ((k + 127) // 128) * 128
                tw = rng.integers(0, 2**32, size=(pad_n // 32, pad_k // 8, 4 * rx2), dtype=np.uint32)
                sr = (0.02 + 0.03 * rng.random(pad_n)).astype(np.float32)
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
            meta = {
                "format": "utq.v1",
                "format_version": str(UTQ_FORMAT_VERSION),
                "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "codebook_map_json": json.dumps(cb_map, separators=(",", ":")),
                "bpw_x2_map_json": json.dumps(rate_map, separators=(",", ":")),
                "orig_shapes_json": json.dumps(orig_shapes, separators=(",", ":")),
            }
            if su_aliases:
                meta["signs_alias_json"] = json.dumps(su_aliases, separators=(",", ":"))
            if tied_pfx is not None:
                meta["tied_weights_json"] = json.dumps({tied_pfx: True}, separators=(",", ":"))
            return specs, meta

        base_tensors: dict[str, np.ndarray] = {
            "model.language_model.norm.weight": np.zeros((H,), dtype=np.float32),
            "model.language_model.embed_tokens.weight": np.zeros((V, H), dtype=np.float32),
        }
        if not tied:
            base_tensors["lm_head.weight"] = np.zeros((V, H), dtype=np.float32)

        eh_list: list[tuple[str, int, int, int, int, str | None]] = [
            ("model.language_model.embed_tokens", V, H, 9, 2, None),
        ]
        if not tied:
            eh_list.append(("lm_head", V, H, 10, 2, None))
        eh_specs, eh_meta = _utq_specs(eh_list, tied_pfx="model.language_model.embed_tokens" if tied else None)
        write_aligned_safetensors_streaming(out_dir / "model-utq-embed_head.safetensors", eh_specs, eh_meta)

        for li in range(num_layers):
            lp = f"model.language_model.layers.{li}"
            base_tensors[f"{lp}.input_layernorm.weight"] = np.zeros((H,), dtype=np.float32)
            base_tensors[f"{lp}.post_attention_layernorm.weight"] = np.zeros((H,), dtype=np.float32)
            layer_projs: list[tuple[str, int, int, int, int, str | None]] = [
                (f"{lp}.mlp.gate_proj", inter_dim, H, 9, 2, None),
                (f"{lp}.mlp.up_proj", inter_dim, H, 9, 2, f"{lp}.mlp.gate_proj.signs"),
                (f"{lp}.mlp.down_proj", H, inter_dim, 9, 2, None),
            ]
            if (li + 1) % 4 != 0:
                layer_projs.extend([
                    (f"{lp}.linear_attn.in_proj_qkv", 256, H, 9, 2, None),
                    (f"{lp}.linear_attn.in_proj_z", 128, H, 9, 2, f"{lp}.linear_attn.in_proj_qkv.signs"),
                    (f"{lp}.linear_attn.out_proj", H, 128, 9, 2, None),
                ])
                base_tensors[f"{lp}.linear_attn.conv1d.weight"] = (rng.standard_normal((256, 1, 4)) * 0.05).astype(np.float32)
                base_tensors[f"{lp}.linear_attn.in_proj_a.weight"] = (rng.standard_normal((4, H)) * 0.05).astype(np.float32)
                base_tensors[f"{lp}.linear_attn.in_proj_b.weight"] = (rng.standard_normal((4, H)) * 0.05).astype(np.float32)
                base_tensors[f"{lp}.linear_attn.dt_bias"] = np.ones((4,), dtype=np.float32)
                base_tensors[f"{lp}.linear_attn.A_log"] = np.zeros((4,), dtype=np.float32)
                base_tensors[f"{lp}.linear_attn.norm.weight"] = np.ones((32,), dtype=np.float32)
            else:
                layer_projs.extend([
                    (f"{lp}.self_attn.q_proj", 256, H, 9, 2, None),
                    (f"{lp}.self_attn.k_proj", 128, H, 9, 2, f"{lp}.self_attn.q_proj.signs"),
                    (f"{lp}.self_attn.v_proj", 128, H, 9, 2, f"{lp}.self_attn.q_proj.signs"),
                    (f"{lp}.self_attn.o_proj", H, 128, 9, 2, None),
                ])
                base_tensors[f"{lp}.self_attn.q_norm.weight"] = np.zeros((64,), dtype=np.float32)
                base_tensors[f"{lp}.self_attn.k_norm.weight"] = np.zeros((64,), dtype=np.float32)

            lspecs, lmeta = _utq_specs(layer_projs)
            write_aligned_safetensors_streaming(out_dir / f"model-utq-L{li:03d}.safetensors", lspecs, lmeta)

        save_file(base_tensors, str(base_dir / "model.safetensors"))
        finalize_utq_dir(out_dir, complete_from=base_dir, expected_layers=list(range(num_layers)))
        return out_dir

    def test_load_and_forward_tiny_qwen35(self) -> None:
        import mlx.core as mx
        from utq.mlx import UTQMLXEmbedding, UTQMLXLinear, load

        with tempfile.TemporaryDirectory() as td:
            utq_dir = self._build_tiny_complete_qwen35(pathlib.Path(td))
            model, tokenizer = load(utq_dir)
            model_mat, _ = load(utq_dir, materialize_embedding=True)

            # Verify quantized linear & native embedding modules were swapped cleanly
            self.assertIsInstance(model.language_model.model.embed_tokens, UTQMLXEmbedding)
            self.assertIsInstance(model.language_model.lm_head, UTQMLXLinear)
            self.assertIsInstance(model.language_model.model.layers[0].linear_attn.in_proj_qkv, UTQMLXLinear)
            self.assertIsInstance(model.language_model.model.layers[3].self_attn.q_proj, UTQMLXLinear)
            # Verify s_u_alias shares the underlying array AND wires sibling fusion groups
            l0_mlp = model.language_model.model.layers[0].mlp
            l0_gdn = model.language_model.model.layers[0].linear_attn
            l3_attn = model.language_model.model.layers[3].self_attn
            self.assertIs(l0_mlp.up_proj.s_u, l0_mlp.gate_proj.s_u)
            self.assertIsNotNone(l0_mlp.gate_proj._fused_group)
            self.assertIs(l0_mlp.gate_proj._fused_group, l0_mlp.up_proj._fused_group)
            self.assertIs(l0_gdn.in_proj_qkv._fused_group, l0_gdn.in_proj_z._fused_group)
            self.assertIs(l3_attn.q_proj._fused_group, l3_attn.k_proj._fused_group)
            self.assertIs(l3_attn.q_proj._fused_group, l3_attn.v_proj._fused_group)

            # Verify Qwen3_5.sanitize +1.0 zero-centered norm & conv1d transpose happened
            self.assertEqual(tuple(l0_gdn.conv1d.weight.shape), (256, 4, 1))
            norm0 = model.language_model.model.layers[0].input_layernorm.weight
            mx.eval(norm0)
            self.assertAlmostEqual(float(norm0[0].item()), 1.0, places=5)

            # Run batched prefill (M=5), roofline prefill (M=20), and decode (M=1) with cache
            for ids_list in ([1, 2, 3, 4, 5], list(range(1, 21))):
                cache = model.make_cache()
                cache_mat = model_mat.make_cache()
                ids_pre = mx.array([ids_list], dtype=mx.int32)
                logits_pre = model(ids_pre, cache=cache)
                logits_pre_mat = model_mat(ids_pre, cache=cache_mat)
                mx.eval(logits_pre, logits_pre_mat)
                self.assertEqual(tuple(logits_pre.shape), (1, len(ids_list), 64))
                self.assertTrue(bool(mx.all(mx.isfinite(logits_pre)).item()))
                self.assertTrue(bool(mx.array_equal(logits_pre, logits_pre_mat).item()))

                ids_dec = mx.array([[6]], dtype=mx.int32)
                logits_dec = model(ids_dec, cache=cache)
                logits_dec_mat = model_mat(ids_dec, cache=cache_mat)
                mx.eval(logits_dec, logits_dec_mat)
                self.assertEqual(tuple(logits_dec.shape), (1, 1, 64))
                self.assertTrue(bool(mx.all(mx.isfinite(logits_dec)).item()))
                self.assertTrue(bool(mx.array_equal(logits_dec, logits_dec_mat).item()))
            # Native embedding on Qwen3.5 must NEVER trigger lazy .weight materialization
            self.assertIsNone(model.language_model.model.embed_tokens._lazy_weight.value)
            # In-place mutation between direct sibling calls on loaded model must stay fresh
            x_mut = mx.ones((1, 1, 128), dtype=mx.float32)
            _ = l0_mlp.gate_proj(x_mut)
            x_mut += 2.0
            got_up = l0_mlp.up_proj(x_mut)
            exp_up = model_mat.language_model.model.layers[0].mlp.up_proj(x_mut)
            mx.eval(got_up, exp_up)
            self.assertTrue(bool(mx.array_equal(got_up, exp_up).item()))
            self.assertIsNotNone(tokenizer)

    def test_load_and_forward_tiny_qwen35_tied_embeddings(self) -> None:
        import mlx.core as mx
        from utq.mlx import UTQMLXEmbedding, load

        with tempfile.TemporaryDirectory() as td:
            utq_dir = self._build_tiny_complete_qwen35(pathlib.Path(td), tied=True)
            model, _ = load(utq_dir)
            self.assertIsInstance(model.language_model.model.embed_tokens, UTQMLXEmbedding)
            cache = model.make_cache()
            logits = model(mx.array([[1, 2, 3]], dtype=mx.int32), cache=cache)
            logits_dec = model(mx.array([[4]], dtype=mx.int32), cache=cache)
            mx.eval(logits, logits_dec)
            self.assertEqual(tuple(logits.shape), (1, 3, 64))
            self.assertEqual(tuple(logits_dec.shape), (1, 1, 64))
            self.assertTrue(bool(mx.all(mx.isfinite(logits_dec)).item()))

    def test_strict_passthrough_validation_fails_closed(self) -> None:
        import numpy as np
        from safetensors.numpy import load_file, save_file
        from utq.mlx import load

        with tempfile.TemporaryDirectory() as td:
            utq_dir = self._build_tiny_complete_qwen35(pathlib.Path(td))
            pt_shard = utq_dir / "model-passthrough-00001.safetensors"
            if not pt_shard.is_file():
                pt_candidates = sorted(p for p in utq_dir.glob("*.safetensors") if "passthrough" in p.name)
                self.assertTrue(pt_candidates)
                pt_shard = pt_candidates[0]
            orig = load_file(str(pt_shard))

            # 1. Corrupt shape of a passthrough norm tensor -> must raise ValueError
            bad_shape = dict(orig)
            bad_shape["model.language_model.norm.weight"] = np.zeros((16,), dtype=np.float32)
            save_file(bad_shape, str(pt_shard))
            with self.assertRaises(ValueError):
                load(utq_dir)

            # 2. Drop a required passthrough tensor -> must raise ValueError
            missing = dict(orig)
            missing.pop("model.language_model.norm.weight")
            save_file(missing, str(pt_shard))
            with self.assertRaises(ValueError):
                load(utq_dir)


@unittest.skipUnless(
    HAS_MLX_LM and bool(os.environ.get("UTQ_MLX_TEST_MODEL_DIR")),
    "Set UTQ_MLX_TEST_MODEL_DIR to run optional live full-model MLX smoke test",
)
class TestUtqMlxLiveEnvModel(unittest.TestCase):
    def test_live_env_model_generation(self) -> None:
        from mlx_lm.generate import stream_generate
        from mlx_lm.sample_utils import make_sampler
        from utq.mlx import load

        model_dir = pathlib.Path(os.environ["UTQ_MLX_TEST_MODEL_DIR"])
        self.assertTrue(model_dir.is_dir(), f"UTQ_MLX_TEST_MODEL_DIR does not exist: {model_dir}")
        model, tokenizer = load(model_dir)
        out = "".join(
            r.text
            for r in stream_generate(
                model,
                tokenizer,
                prompt="The capital of France is",
                max_tokens=16,
                sampler=make_sampler(temp=0.0),
            )
        )
        self.assertTrue(len(out.strip()) > 0)


if __name__ == "__main__":
    unittest.main()
