# SPDX-License-Identifier: Apache-2.0
"""UTQ MLX overlay tests."""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from typing import Any

from utq_mlx_fixtures import (
    HAS_MLX_LM,
    _FakeDistGroup,
    _ShardFixtures,
    _rel_rms,
)


@unittest.skipUnless(HAS_MLX_LM, "Requires Apple Silicon MLX + mlx-lm")
class TestUtqMlxModelShardAndOverlay(_ShardFixtures, unittest.TestCase):
    def test_shard_utq_mlx_model_e2e_qwen3_moe_tp2_logits_parity(self) -> None:
        import mlx.core as mx
        import numpy as np
        from mlx_lm.models.cache import make_prompt_cache
        from unittest import mock
        from utq.mlx import UTQMLXLinear, UTQMLXSwitchGLU, load

        with tempfile.TemporaryDirectory() as td:
            utq_dir, _ = self._build_qwen3_moe_tp_ckpt(pathlib.Path(td), complete=True, utq_experts_only=False)
            model_tp1, _ = load(utq_dir)
            model_r0, _ = load(utq_dir, distributed_group=_FakeDistGroup(0, 2))
            model_r1, _ = load(utq_dir, distributed_group=_FakeDistGroup(1, 2))

            # Verify UTQ modules sharded cleanly AND sibling fusion re-wired post-sharding!
            for m_sh in (model_r0, model_r1):
                for li in range(2):
                    layer = m_sh.model.layers[li]
                    attn = layer.self_attn
                    sw = layer.mlp.switch_mlp
                    self.assertIsInstance(attn.q_proj, UTQMLXLinear)
                    self.assertIsInstance(attn.o_proj, UTQMLXLinear)
                    self.assertIsInstance(sw, UTQMLXSwitchGLU)
                    self.assertEqual((attn.q_proj.out_features, attn.q_proj.in_features), (128, 256))
                    self.assertEqual((attn.k_proj.out_features, attn.k_proj.in_features), (64, 256))
                    self.assertEqual((attn.o_proj.out_features, attn.o_proj.in_features), (256, 128))
                    self.assertIsNotNone(attn.o_proj._all_reduce_group)
                    self.assertIs(attn.q_proj._fused_group, attn.k_proj._fused_group)
                    self.assertIs(attn.q_proj._fused_group, attn.v_proj._fused_group)
                    self.assertEqual(sw.hidden_dims, 128)
                    self.assertIs(sw.up_s_u, sw.gate_s_u)
                    self.assertIsNone(sw._all_reduce_group)  # MoE parent owns all_sum
                    self.assertIsNotNone(layer.mlp.sharding_group)

            steps = [list(range(1, 21)), [5], [9]]  # Prefill M=20 + 2 decode steps M=1
            # Test both default roofline BF16 and exact FP32 accumulation
            for env_exact, tol in (("1", 3e-3), ("0", 2e-2)):
                with mock.patch.dict(os.environ, {"UTQ_MLX_EXACT_FP32": env_exact}, clear=False):
                    cache_ref = make_prompt_cache(model_tp1)
                    ref_outs = []
                    for toks in steps:
                        y = model_tp1(mx.array([toks], dtype=mx.int32), cache=cache_ref)
                        mx.eval(y)
                        ref_outs.append(y)

                    r0_outs, r1_outs = self._run_two_rank_forward(model_r0, model_r1, steps)
                    for step_i, (y_ref, y0, y1) in enumerate(zip(ref_outs, r0_outs, r1_outs)):
                        self.assertTrue(bool(mx.array_equal(y0, y1).item()), f"rank0 != rank1 at step {step_i}")
                        rel = _rel_rms(
                            np.array(y0.astype(mx.float32), dtype=np.float64).ravel().tolist(),
                            np.array(y_ref.astype(mx.float32), dtype=np.float64).ravel().tolist(),
                        )
                        self.assertLess(rel, tol, f"qwen3_moe TP=2 exact={env_exact} step={step_i} rel={rel}")

    def test_shard_utq_mlx_model_e2e_qwen35_gdn_segments_tp2(self) -> None:
        import mlx.core as mx
        import numpy as np
        from safetensors.numpy import save_file
        from utq.mlx import UTQMLXLinear, load
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_FORMAT_VERSION,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            finalize_utq_dir,
            write_aligned_safetensors_streaming,
        )

        # Build a TP=2-aligned tiny Qwen3.5 (GDN segments=[kd, 2*kd] on UTQ in_proj_qkv + UTQ lm_head)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base"
            out_dir = root / "utq"
            base_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)

            H, I, V = 256, 256, 64  # noqa: E741
            kd, vd = 128, 256  # linear_num_key_heads=2 * 64, linear_num_value_heads=4 * 64
            cfg = {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {
                    "attention_bias": False,
                    "dtype": "bfloat16",
                    "full_attention_interval": 2,
                    "head_dim": 64,
                    "hidden_size": H,
                    "intermediate_size": I,
                    "linear_conv_kernel_dim": 4,
                    "linear_key_head_dim": 64,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_value_head_dim": 64,
                    "max_position_embeddings": 256,
                    "model_type": "qwen3_5_text",
                    "num_attention_heads": 4,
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
                    "vocab_size": V,
                },
            }
            (base_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base_dir / "tokenizer.json").write_text(
                json.dumps({
                    "version": "1.0",
                    "truncation": None,
                    "padding": None,
                    "added_tokens": [
                        {
                            "id": 0,
                            "content": "<unk>",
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
                    "model": {"type": "WordLevel", "vocab": {"<unk>": 0, "a": 1, "b": 2}, "unk_token": "<unk>"},
                }),
                encoding="utf-8",
            )
            (base_dir / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<unk>", "tokenizer_class": "PreTrainedTokenizerFast"}),
                encoding="utf-8",
            )

            rng = np.random.default_rng(202615)

            def _utq_specs(
                projs: list[tuple[str, int, int, int, int, str | None]],
            ) -> tuple[list[TensorWriteSpec], dict[str, str]]:
                specs: list[TensorWriteSpec] = []
                cb_map, rate_map, su_aliases, orig_shapes, kind_map = {}, {}, {}, {}, {}
                for pfx, n, k, rx2, cid, alias in projs:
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
                "model.language_model.norm.weight": np.zeros((H,), dtype=np.float32),
                "model.language_model.embed_tokens.weight": np.zeros((V, H), dtype=np.float32),
                "lm_head.weight": np.zeros((V, H), dtype=np.float32),
            }
            eh_specs, eh_meta = _utq_specs([
                ("model.language_model.embed_tokens", V, H, 8, 2, None),
                ("lm_head", V, H, 8, 2, None),
            ])
            write_aligned_safetensors_streaming(out_dir / "model-utq-embed_head.safetensors", eh_specs, eh_meta)

            for li in range(2):
                lp = f"model.language_model.layers.{li}"
                base_tensors[f"{lp}.input_layernorm.weight"] = np.zeros((H,), dtype=np.float32)
                base_tensors[f"{lp}.post_attention_layernorm.weight"] = np.zeros((H,), dtype=np.float32)
                layer_projs: list[tuple[str, int, int, int, int, str | None]] = [
                    (f"{lp}.mlp.gate_proj", I, H, 8, 2, None),
                    (f"{lp}.mlp.up_proj", I, H, 8, 2, f"{lp}.mlp.gate_proj.signs"),
                    (f"{lp}.mlp.down_proj", H, I, 8, 2, None),
                ]
                if li == 0:
                    # GDN layer: in_proj_qkv has 2*kd + vd = 512 rows, segments=[128, 256]
                    layer_projs.extend([
                        (f"{lp}.linear_attn.in_proj_qkv", 2 * kd + vd, H, 8, 2, None),
                        (f"{lp}.linear_attn.in_proj_z", vd, H, 8, 2, f"{lp}.linear_attn.in_proj_qkv.signs"),
                        (f"{lp}.linear_attn.out_proj", H, vd, 8, 2, None),
                    ])
                    base_tensors[f"{lp}.linear_attn.conv1d.weight"] = (
                        rng.standard_normal((2 * kd + vd, 1, 4)) * 0.05
                    ).astype(np.float32)
                    base_tensors[f"{lp}.linear_attn.in_proj_a.weight"] = (
                        rng.standard_normal((4, H)) * 0.05
                    ).astype(np.float32)
                    base_tensors[f"{lp}.linear_attn.in_proj_b.weight"] = (
                        rng.standard_normal((4, H)) * 0.05
                    ).astype(np.float32)
                    base_tensors[f"{lp}.linear_attn.dt_bias"] = np.ones((4,), dtype=np.float32)
                    base_tensors[f"{lp}.linear_attn.A_log"] = np.zeros((4,), dtype=np.float32)
                    base_tensors[f"{lp}.linear_attn.norm.weight"] = np.ones((64,), dtype=np.float32)
                else:
                    # Softmax attention layer: q_proj out = 4*64*2 = 512, k/v = 2*64 = 128, o_proj in = 256
                    layer_projs.extend([
                        (f"{lp}.self_attn.q_proj", 512, H, 8, 2, None),
                        (f"{lp}.self_attn.k_proj", 128, H, 8, 2, f"{lp}.self_attn.q_proj.signs"),
                        (f"{lp}.self_attn.v_proj", 128, H, 8, 2, f"{lp}.self_attn.q_proj.signs"),
                        (f"{lp}.self_attn.o_proj", H, 256, 8, 2, None),
                    ])
                    base_tensors[f"{lp}.self_attn.q_norm.weight"] = np.zeros((64,), dtype=np.float32)
                    base_tensors[f"{lp}.self_attn.k_norm.weight"] = np.zeros((64,), dtype=np.float32)
                lspecs, lmeta = _utq_specs(layer_projs)
                write_aligned_safetensors_streaming(out_dir / f"model-utq-L{li:03d}.safetensors", lspecs, lmeta)

            save_file(base_tensors, str(base_dir / "model.safetensors"))
            finalize_utq_dir(out_dir, complete_from=base_dir, expected_layers=[0, 1])

            m_tp1, _ = load(out_dir)
            m_r0, _ = load(out_dir, distributed_group=_FakeDistGroup(0, 2))
            m_r1, _ = load(out_dir, distributed_group=_FakeDistGroup(1, 2))

            gdn0 = m_r0.language_model.model.layers[0].linear_attn
            self.assertIsInstance(gdn0.in_proj_qkv, UTQMLXLinear)
            self.assertEqual((gdn0.in_proj_qkv.out_features, gdn0.in_proj_qkv.in_features), (256, 256))
            self.assertEqual((gdn0.out_proj.out_features, gdn0.out_proj.in_features), (256, 128))
            self.assertEqual(m_r0.language_model.lm_head.out_features, 32)
            self.assertIs(gdn0.in_proj_qkv._fused_group, gdn0.in_proj_z._fused_group)

            steps = [[1, 2, 1, 2, 1], [2]]
            cache_ref = m_tp1.make_cache()
            ref_outs = []
            for toks in steps:
                y = m_tp1(mx.array([toks], dtype=mx.int32), cache=cache_ref)
                mx.eval(y)
                ref_outs.append(y)

            r0_outs, r1_outs = self._run_two_rank_forward(m_r0, m_r1, steps)
            for step_i, (y_ref, y0, y1) in enumerate(zip(ref_outs, r0_outs, r1_outs)):
                self.assertTrue(bool(mx.array_equal(y0, y1).item()))
                rel = _rel_rms(
                    np.array(y0.astype(mx.float32), dtype=np.float64).ravel().tolist(),
                    np.array(y_ref.astype(mx.float32), dtype=np.float64).ravel().tolist(),
                )
                self.assertLess(rel, 2e-2, f"qwen3_5 GDN TP=2 step={step_i} rel={rel}")

    def test_overlay_base_weights_bf16_and_mlx_quantized_and_base_dir(self) -> None:
        import io
        import shutil
        from contextlib import redirect_stdout
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        from mlx.utils import tree_flatten
        from mlx_lm.models.cache import make_prompt_cache
        from safetensors.numpy import load_file, save_file
        from utq import cli
        from utq.mlx import UTQMLXSwitchGLU, load

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Build overlay UTQ checkpoint (UTQ MoE experts only) + full base dir (with dummy unquantized experts)
            overlay_dir, full_base_dir = self._build_qwen3_moe_tp_ckpt(
                root / "ov", complete=False, utq_experts_only=True
            )

            # 1. Fail closed when neither bundled base_weights/ nor explicit base_dir is present
            with self.assertRaises(ValueError):
                load(overlay_dir)
            with self.assertRaises(ValueError):
                load(overlay_dir, base_dir=root / "does_not_exist")

            # 2. Explicit base_dir pointing to a full base checkpoint (must skip unquantized experts cleanly)
            m_explicit, tok_explicit = load(overlay_dir, base_dir=full_base_dir)
            self.assertIsInstance(m_explicit.model.layers[0].mlp.switch_mlp, UTQMLXSwitchGLU)
            self.assertIsInstance(m_explicit.model.layers[0].self_attn.q_proj, nn.Linear)
            self.assertIsNotNone(tok_explicit)

            # 3. Bundled <overlay_dir>/base_weights/ (BF16 non-experts ONLY, zero expert weights!)
            from utq.pack import base_manifest_sha256

            bne_dir = overlay_dir / "base_weights"
            bne_dir.mkdir()
            for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE"):
                shutil.copy2(full_base_dir / fn, bne_dir / fn)
            full_tensors = load_file(str(full_base_dir / "model.safetensors"))
            non_expert_tensors = {k: v for k, v in full_tensors.items() if ".mlp.experts." not in k}
            save_file(non_expert_tensors, str(bne_dir / "model.safetensors"))

            # Stripped base_weights/ has a different manifest from full_base_dir -> MUST fail closed
            # until base_weights_manifest_sha256 is pinned or allow_unverified_base=True is passed!
            with self.assertRaises(ValueError):
                load(overlay_dir)

            # Stamp base_weights_manifest_sha256 into utq_config.json -> verified default load succeeds!
            utq_cfg_path = overlay_dir / "utq_config.json"
            utq_cfg_data = json.loads(utq_cfg_path.read_text(encoding="utf-8"))
            utq_cfg_data["base_weights_manifest_sha256"] = base_manifest_sha256(bne_dir)
            utq_cfg_path.write_text(json.dumps(utq_cfg_data, indent=2), encoding="utf-8")

            m_bundled, tok_bundled = load(overlay_dir)
            self.assertIsInstance(m_bundled.model.layers[0].mlp.switch_mlp, UTQMLXSwitchGLU)
            self.assertIsNotNone(tok_bundled)

            ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
            y_exp = m_explicit(ids, cache=make_prompt_cache(m_explicit))
            y_bun = m_bundled(ids, cache=make_prompt_cache(m_bundled))
            mx.eval(y_exp, y_bun)
            self.assertTrue(bool(mx.array_equal(y_exp, y_bun).item()))

            # CLI `utq mlx generate` on bundled base_weights/ overlay checkpoint
            parser = cli.build_parser()
            ns = parser.parse_args([
                "mlx", "generate",
                str(overlay_dir),
                "--prompt",
                "tok1 tok2",
                "--max-tokens",
                "3",
                "--ignore-chat-template",
                "--json",
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ns.func(ns)
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["generation_tokens"], 3)

            # 4. Re-quantized MLX 4-bit affine base_weights + TP=2 sharding!
            q_bne_dir = root / "quant_base_weights"
            q_bne_dir.mkdir()
            for fn in ("tokenizer.json", "tokenizer_config.json", "LICENSE"):
                shutil.copy2(full_base_dir / fn, q_bne_dir / fn)
            q_cfg = json.loads((full_base_dir / "config.json").read_text(encoding="utf-8"))
            q_cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
            (q_bne_dir / "config.json").write_text(json.dumps(q_cfg, indent=2), encoding="utf-8")

            # Build MLX-quantized non-expert weights from m_bundled's non-UTQ layers
            from mlx_lm.utils import _get_classes

            m_cls, a_cls = _get_classes(q_cfg)
            q_ref = m_cls(a_cls.from_dict(q_cfg))
            q_ref.load_weights(
                [(k, mx.array(v).astype(mx.bfloat16)) for k, v in non_expert_tensors.items()],
                strict=False,
            )
            nn.quantize(
                q_ref,
                group_size=64,
                bits=4,
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and ".switch_mlp." not in p,
            )
            mx.eval(q_ref.parameters())
            q_weights = {
                k: v for k, v in tree_flatten(q_ref.parameters()) if ".switch_mlp." not in k
            }
            mx.save_safetensors(str(q_bne_dir / "model.safetensors"), q_weights)

            # Re-quantized base differs from pinned BF16 base_manifest_sha256 -> fails closed by default!
            with self.assertRaises(ValueError):
                load(overlay_dir, base_dir=q_bne_dir)

            # Explicit allow_unverified_base=True allows loading the re-quantized MLX non-expert base
            m_q_tp1, _ = load(overlay_dir, base_dir=q_bne_dir, allow_unverified_base=True)
            self.assertIsInstance(m_q_tp1.model.layers[0].self_attn.q_proj, nn.QuantizedLinear)
            self.assertIsInstance(m_q_tp1.model.layers[0].mlp.switch_mlp, UTQMLXSwitchGLU)

            m_q_r0, _ = load(
                overlay_dir, base_dir=q_bne_dir, allow_unverified_base=True, distributed_group=_FakeDistGroup(0, 2)
            )
            m_q_r1, _ = load(
                overlay_dir, base_dir=q_bne_dir, allow_unverified_base=True, distributed_group=_FakeDistGroup(1, 2)
            )
            self.assertEqual(m_q_r0.model.layers[0].mlp.switch_mlp.hidden_dims, 128)
            self.assertEqual(m_q_r1.model.layers[0].mlp.switch_mlp.hidden_dims, 128)

            y_q_tp1 = m_q_tp1(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=make_prompt_cache(m_q_tp1))
            mx.eval(y_q_tp1)
            q_r0_outs, q_r1_outs = self._run_two_rank_forward(m_q_r0, m_q_r1, [[1, 2, 3, 4]])
            self.assertTrue(bool(mx.array_equal(q_r0_outs[0], q_r1_outs[0]).item()))
            rel_q = _rel_rms(
                np.array(q_r0_outs[0].astype(mx.float32), dtype=np.float64).ravel().tolist(),
                np.array(y_q_tp1.astype(mx.float32), dtype=np.float64).ravel().tolist(),
            )
            self.assertLess(rel_q, 2e-2, f"Quantized base_weights + UTQ MoE TP=2 rel={rel_q}")

    def test_overlay_rejects_path_traversal_symlink_and_manifest_mismatch(self) -> None:
        import shutil
        import numpy as np
        from safetensors.numpy import save_file
        from utq.mlx import load

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            overlay_dir, full_base_dir = self._build_qwen3_moe_tp_ckpt(
                root / "ov", complete=False, utq_experts_only=True
            )
            outside_dir = root / "outside"
            outside_dir.mkdir()
            evil_shard = outside_dir / "evil.safetensors"
            save_file({"dummy": np.zeros((4,), dtype=np.float32)}, str(evil_shard))

            # 1. Symlinked base_weights directory must be rejected (even with allow_unverified_base=True)
            (overlay_dir / "base_weights").symlink_to(full_base_dir, target_is_directory=True)
            with self.assertRaises(ValueError):
                load(overlay_dir, allow_unverified_base=True)
            (overlay_dir / "base_weights").unlink()

            # 2. Traversal in base model.safetensors.index.json (`../../../outside/evil.safetensors`)
            trav_base = root / "trav_base"
            shutil.copytree(full_base_dir, trav_base)
            (trav_base / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.norm.weight": "../outside/evil.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load(overlay_dir, base_dir=trav_base, allow_unverified_base=True)

            # 3. Absolute path in base model.safetensors.index.json (`/abs/path/evil.safetensors`)
            abs_base = root / "abs_base"
            shutil.copytree(full_base_dir, abs_base)
            (abs_base / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.norm.weight": str(evil_shard.resolve())}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load(overlay_dir, base_dir=abs_base, allow_unverified_base=True)

            # 4. Symlinked shard file inside base_dir escaping outside base_dir
            sym_base = root / "sym_base"
            shutil.copytree(full_base_dir, sym_base)
            (sym_base / "escaped.safetensors").symlink_to(evil_shard)
            with self.assertRaises(ValueError):
                load(overlay_dir, base_dir=sym_base, allow_unverified_base=True)

            # 5. Mismatched pinned base_manifest_sha256 fails closed by default
            tampered_base = root / "tampered_base"
            shutil.copytree(full_base_dir, tampered_base)
            cfg_p = tampered_base / "config.json"
            cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg_d["rope_theta"] = 20000.0
            cfg_p.write_text(json.dumps(cfg_d, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(overlay_dir, base_dir=tampered_base)

    def test_shard_utq_mlx_model_atomic_rollback_on_mid_model_misalignment(self) -> None:
        import mlx.core as mx
        import numpy as np
        from mlx_lm.models.cache import make_prompt_cache
        from utq.mlx import UTQMLXLinear, load, shard_utq_mlx_model

        with tempfile.TemporaryDirectory() as td:
            utq_dir, _ = self._build_qwen3_moe_tp_ckpt(pathlib.Path(td), complete=True, utq_experts_only=False)
            model, _ = load(utq_dir)

            # Capture baseline layer-0 output before injecting a mid-model misalignment on layer 1
            l0 = model.model.layers[0]
            l0_orig_q_out = l0.self_attn.q_proj.out_features
            l0_orig_heads = l0.self_attn.n_heads
            l0_orig_hidden = l0.mlp.switch_mlp.hidden_dims
            x0 = mx.ones((1, 3, 256), dtype=mx.bfloat16) * 0.1
            y0_before = l0(x0, mask=None, cache=make_prompt_cache(model)[0])
            mx.eval(y0_before)

            # Inject a misaligned UTQMLXLinear on layer 1's o_proj (K=192 -> 192/2=96 % 128 != 0)
            # Layer 0 shards cleanly first, then layer 1 fails -> MUST roll back layer 0 atomically!
            rng = np.random.default_rng(9801)
            bad_tw = mx.array(rng.integers(0, 2**32, size=(256 // 32, 256 // 8, 28), dtype=np.uint32))
            bad_sr = mx.ones((256,), dtype=mx.float32) * 0.02
            bad_su = mx.array(rng.integers(0, 2**32, size=(256 // 32,), dtype=np.uint32))
            model.model.layers[1].self_attn.o_proj = UTQMLXLinear(
                bad_tw, bad_sr, bad_su, codebook_id=0, orig_shape=(256, 192)
            )
            orig_l1_o_proj = model.model.layers[1].self_attn.o_proj

            with self.assertRaises(ValueError):
                shard_utq_mlx_model(model, _FakeDistGroup(0, 2))

            # Verify layer 0 and layer 1 were atomically rolled back with zero half-sharded state!
            self.assertEqual(l0.self_attn.n_heads, l0_orig_heads)
            self.assertEqual(l0.self_attn.q_proj.out_features, l0_orig_q_out)
            self.assertIsNone(l0.self_attn.o_proj._all_reduce_group)
            self.assertEqual(l0.mlp.switch_mlp.hidden_dims, l0_orig_hidden)
            self.assertIsNone(l0.mlp.sharding_group)
            self.assertIs(model.model.layers[1].self_attn.o_proj, orig_l1_o_proj)

            # Verify layer 0 still runs bit-identically at TP=1 after rollback
            y0_after = l0(x0, mask=None, cache=make_prompt_cache(model)[0])
            mx.eval(y0_after)
            self.assertTrue(bool(mx.array_equal(y0_before, y0_after).item()))

    def test_cli_mlx_generate_and_serve_distributed_autodetect(self) -> None:
        import io
        from contextlib import redirect_stdout
        import mlx.core as mx
        from unittest import mock
        from utq import cli
        from utq import mlx as mp

        # Verify --base-dir and --allow-unverified-base parse cleanly on both mlx generate and mlx serve
        parser = cli.build_parser()
        ns_gen = parser.parse_args([
            "mlx", "generate", "/tmp/m", "-p", "hi", "--base-dir", "/tmp/base", "--allow-unverified-base"
        ])
        self.assertEqual(ns_gen.base_dir, "/tmp/base")
        self.assertTrue(ns_gen.allow_unverified_base)
        ns_srv = parser.parse_args(["mlx", "serve", "/tmp/m", "--base-dir", "/tmp/base", "--allow-unverified-base"])
        self.assertEqual(ns_srv.base_dir, "/tmp/base")
        self.assertTrue(ns_srv.allow_unverified_base)

        # Verify _cmd_mlx_generate auto-detects distributed group (size=2), forwards distributed_group,
        # emits JSON with tp_size=2 on rank 0, and stays silent on rank 1.
        with tempfile.TemporaryDirectory() as td:
            utq_dir, _ = self._build_qwen3_moe_tp_ckpt(pathlib.Path(td), complete=True, utq_experts_only=False)
            seen_groups: list[Any] = []
            orig_load = mp.load_mlx_model

            def _spy_load(*args: Any, **kwargs: Any) -> Any:
                seen_groups.append(kwargs.get("distributed_group"))
                # Return TP=1 model so single-process smoke test executes without live collective hang
                kwargs["distributed_group"] = None
                return orig_load(*args, **kwargs)

            for rank in (0, 1):
                grp = _FakeDistGroup(rank, 2)
                ns = parser.parse_args([
                    "mlx", "generate",
                    str(utq_dir),
                    "--prompt",
                    "tok1",
                    "--max-tokens",
                    "2",
                    "--ignore-chat-template",
                    "--json",
                ])
                buf = io.StringIO()
                with (
                    mock.patch.object(mx.distributed, "init", return_value=grp),
                    mock.patch.object(mx.distributed, "all_sum", side_effect=lambda x, **kw: x),
                    mock.patch.object(mp, "load_mlx_model", side_effect=_spy_load),
                    redirect_stdout(buf),
                ):
                    rc = ns.func(ns)
                self.assertEqual(rc, 0)
                if rank == 0:
                    payload = json.loads(buf.getvalue())
                    self.assertEqual(payload["tp_size"], 2)
                    self.assertEqual(payload["generation_tokens"], 2)
                else:
                    self.assertEqual(buf.getvalue(), "")
            self.assertEqual([g.size() for g in seen_groups], [2, 2])


if __name__ == "__main__":
    unittest.main()
