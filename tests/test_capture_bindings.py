# SPDX-License-Identifier: Apache-2.0
"""Offline CPU capture with checkpoint-to-module conversions performed by Transformers."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from utq._core.target_coverage import selected_targets
from utq.calibrate.coverage import validate_bindings
from utq.calibrate.data import CalibrationConfig
from utq.calibrate.discovery import _discover_layer_moe_spec, _find_decoder_layers, _iter_layer_linear_groups
from utq.calibrate.runner import run_calibration

SMALL = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=128)


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers", "safetensors")),
                     "requires torch, transformers and safetensors")
class CaptureBindings(unittest.TestCase):
    def setUp(self):
        import transformers

        if int(transformers.__version__.split(".")[0]) < 5:
            self.skipTest("checkpoint conversion requires Transformers 5")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "model"
        self.corpus = self.root / "cal.jsonl"
        self.corpus.write_text(json.dumps({"text": "tiny " * 40}) + "\n")

    def capture(self, scope, exclude=()):
        import torch

        out = self.root / (scope + str(len(exclude)))
        cfg = CalibrationConfig(model_dir=self.model, out_dirs={}, cal_path=self.corpus, cal_docs=1, cal_len=16,
                                scope=scope, hessians_only=True, save_hessians_dir=out, device="cpu",
                                no_tui=True, exclude_proj=exclude)
        tok = SimpleNamespace(encode=lambda *a, **kw: list(range(4, 44)))
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok):
            result = run_calibration(cfg)
        self.assertEqual(result["mode"], "hessians_only")
        return torch.load(out / "layer_000.pt", map_location="cpu", weights_only=True)

    def test_mixtral(self):
        from transformers import MixtralConfig, MixtralForCausalLM

        model = MixtralForCausalLM(MixtralConfig(**SMALL, num_local_experts=2))
        model.save_pretrained(self.model)
        targets = selected_targets(self.model, "auto")
        self.assertTrue(targets[0][0].prefix.endswith("block_sparse_moe.experts.w1"))
        root, layers = _find_decoder_layers(model)
        specs = {0: _discover_layer_moe_spec(layers[0], root + ".0")}
        with self.assertRaisesRegex(ValueError, "live bindings.*block_sparse_moe.*mlp.experts"):
            validate_bindings(targets, layers, [0], root, specs, {})
        from dataclasses import replace

        wrong = {0: [replace(t, N=t.N + 1) for t in targets[0]]}
        with self.assertRaisesRegex(ValueError, "shape mismatch.*mlp.experts.*block_sparse_moe"):
            validate_bindings(wrong, layers, [0], root, specs, {}, capture_only=True)
        for scope in ("auto", "all", "experts"):
            with self.subTest(scope=scope):
                grams = self.capture(scope)
                self.assertEqual(tuple(grams["gate_up"].shape), (2, 32, 32))
                self.assertEqual(tuple(grams["down"].shape), (2, 64, 64))
                self.assertEqual("self_attn.qkv" in grams, scope == "all")

    def test_gemma3_vlm(self):
        from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig

        text = Gemma3TextConfig(**SMALL, head_dim=8)
        vision = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                    num_attention_heads=4, image_size=16, patch_size=4)
        model = Gemma3ForConditionalGeneration(Gemma3Config(text_config=text, vision_config=vision,
                                                           mm_tokens_per_image=4))
        model.save_pretrained(self.model)
        self.assertTrue(selected_targets(self.model, "auto")[0][0].prefix.startswith("language_model.model.layers."))
        self.assertEqual(_find_decoder_layers(model)[0], "model.language_model.layers")
        self.assertEqual(tuple(self.capture("auto")["mlp.gate_up"].shape), (32, 32))

    def test_glm4_shared_experts(self):
        from transformers import Glm4MoeConfig, Glm4MoeForCausalLM

        model = Glm4MoeForCausalLM(Glm4MoeConfig(**SMALL, first_k_dense_replace=0, n_routed_experts=2,
                                               num_experts_per_tok=2, moe_intermediate_size=64, num_mtp_layers=0))
        model.save_pretrained(self.model)
        prefix = "mlp.shared_experts."
        for exclude in ((), (prefix + "gate_proj",)):
            rows = selected_targets(self.model, "all", exclude_proj=exclude)[0]
            shared = {t.short_name: (t.hessian_key, t.su_group) for t in rows if t.short_name.startswith(prefix)}
            expected = {prefix + leaf + "_proj": (prefix + "gate_up", "L0_sh_gu") for leaf in ("gate", "up")}
            expected[prefix + "down_proj"] = (prefix + "down", "L0_sh_dn")
            for key in exclude:
                del expected[key]
            self.assertEqual(shared, expected)
            groups = _iter_layer_linear_groups(model.model.layers[0], "model.layers.0",
                                                allow_moe=True, exclude_proj=exclude)
            self.assertEqual({name.split(".0.")[1] for name, *rest in groups if prefix in name}, set(expected))
            self.assertIn(prefix + "gate_up", self.capture("all", exclude))
