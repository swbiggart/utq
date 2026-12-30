# SPDX-License-Identifier: Apache-2.0
"""Stock vLLM naming and binding contracts, with no vLLM or CUDA dependency."""
from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from utq.vllm import hooks, replay, resolve
from utq.vllm.config import _make_vllm_config_class
from utq.vllm.methods import _make_vllm_method_classes
from utq.vllm.moe_method import _make_vllm_moe_method_class


class Linear:
    pass


class Embedding:
    pass


class ParallelLMHead(Embedding):
    pass


class FusedMoE:
    pass


def dense(*names):
    return {name: {"kind": "dense"} for name in names}


def experts(*leaves):
    return {f"model.layers.0.mlp.experts.{leaf}": {"kind": "moe", "shard": "L0"} for leaf in leaves}


class StockBindings(unittest.TestCase):
    def setUp(self):
        linear, embedding = _make_vllm_method_classes(object, object)
        self.config = _make_vllm_config_class(
            object, has_vllm_bases=False, linear_cls=linear, embedding_cls=embedding,
            moe_cls=_make_vllm_moe_method_class(object, has_vllm_moe_base=False),
            install_hooks=lambda *_: None,
        )
        self.enter_patch(mock.patch.dict(sys.modules, {
            # Never install hooks on a real vLLM process, even if the package is already loaded.
            "vllm": None,
            "vllm.config": None,
            "vllm.models.qwen4_exp.nvidia.hyperconnection": None,
            "vllm.models.qwen4_exp.nvidia.ngram_embedding": None,
            "vllm.model_executor.layers.linear": SimpleNamespace(
                LinearBase=Linear, UnquantizedLinearMethod=object,
            ),
            "vllm.model_executor.layers.vocab_parallel_embedding": SimpleNamespace(
                VocabParallelEmbedding=Embedding, ParallelLMHead=ParallelLMHead,
                UnquantizedEmbeddingMethod=object,
            ),
            "vllm.model_executor.layers.fused_moe": SimpleNamespace(FusedMoE=FusedMoE),
        }))

    def enter_patch(self, patch):
        patch.start()
        self.addCleanup(patch.stop)

    def test_qwen3_split_dense_and_stacked_moe(self):
        attn = "model.layers.0.self_attn."
        names = [attn + leaf for leaf in ("q_proj", "k_proj", "v_proj")]
        moe = experts("gate_proj", "up_proj", "down_proj")
        cfg = self.config(tensors={**dense(*names), **moe})
        qkv = cfg.get_quant_method(Linear(), attn + "qkv_proj")
        self.assertEqual([p for p, _ in qkv.sub_specs], names)
        routed = cfg.get_quant_method(FusedMoE(), "model.layers.0.mlp")
        self.assertEqual([p for p, _ in routed.triplet_specs], list(moe))
        self.assertEqual(cfg._state().expected_utq_layers, 2)
        self.assertEqual(cfg._state().claimed_utq_prefixes, set(cfg.tensors))

    def test_phi3_intact_fused_weights_and_biases(self):
        names = ["model.layers.0.self_attn.qkv_proj", "model.layers.0.mlp.gate_up_proj"]
        stock = {"qkv_proj": ["qkv_proj"], "gate_up_proj": ["gate_up_proj"]}
        for mapping in (stock, {}):
            for quantized in (True, False):
                with self.subTest(mapping=mapping, quantized=quantized):
                    passthrough = [p + ".bias" for p in names]
                    if not quantized:
                        passthrough += [p + ".weight" for p in names]
                    cfg = self.config(tensors=dense(*names) if quantized else {}, passthrough_tensors=passthrough)
                    cfg.packed_modules_mapping = mapping
                    for name in names:
                        method = cfg.get_quant_method(Linear(), name)
                        if quantized:
                            self.assertEqual(method.sub_specs, [(name, cfg.tensors[name])])
                        else:
                            self.assertIn(name, cfg._state().unquantized_linear_prefixes)
                    stream = [(p, object()) for p in passthrough]
                    self.assertEqual(list(cfg._make_weights_transform()(stream)), stream)
                    cfg._verify_passthrough_completeness()
                    cfg._state().seen_passthrough_keys.clear()
                    with self.assertRaisesRegex(ValueError, "bias"):
                        cfg._verify_passthrough_completeness()

    def test_attention_gate_and_vision_mapper(self):
        ckpt = "model.language_model.layers.0.self_attn.gate_proj"
        stock = "language_model.model.layers.0.self_attn.output_gate_proj"
        for src, dst in ((ckpt, stock), (stock, ckpt)):
            cfg = self.config(tensors=dense(src))
            self.assertEqual(cfg.get_quant_method(Linear(), dst).sub_specs[0][0], src)
            self.assertIn(src + ".bias", resolve._canonical_weight_variants(dst + ".bias"))
        self.assertNotIn("mlp.output_gate_proj", resolve._prefix_candidates("mlp.gate_proj"))
        self.assertEqual(resolve._prefix_candidates("mtp." + stock), ["mtp." + stock])
        tower = "model.vision_tower.blocks.0.proj"
        encoder = "vision_encoder.blocks.0.proj"
        self.assertIn(tower, resolve._prefix_candidates(encoder))
        self.assertIn(encoder, resolve._prefix_candidates(tower))
        for root in ("", "model."):
            adapters = [root + p + ".weight" for p in ("vision_adapter", "vision_projection", "perception_emb_norm")]
            cfg = self.config(passthrough_tensors=[ckpt + ".weight", tower + ".weight", *adapters])
            cfg.get_quant_method(Linear(), stock)
            cfg._state().seen_passthrough_keys.add(stock + ".weight")
            cfg._verify_passthrough_completeness()  # Text only.
            cfg.get_quant_method(Linear(), encoder)
            cfg._state().seen_passthrough_keys.add(encoder + ".weight")
            with self.assertRaisesRegex(ValueError, "vision_adapter"):
                cfg._verify_passthrough_completeness()
            cfg._state().seen_passthrough_keys.update(k.removeprefix("model.") for k in adapters)
            cfg._verify_passthrough_completeness()

    def test_mla_defaults_and_partial_fusion(self):
        attn = "model.layers.0.self_attn."
        for fused, leaves in (
            ("fused_qkv_a_proj", ("q_a_proj", "kv_a_proj_with_mqa")),
            ("fused_wqa_wkv", ("wq_a", "wkv")),
            ("fused_wkv_wgate", ("wkv", "wgate")),
        ):
            names = [attn + leaf for leaf in leaves]
            for mapping in (None, {}):
                specs = resolve.resolve_utq_linear_specs(attn + fused, dense(*names), mapping)
                self.assertEqual([p for p, _ in specs], names)
                cfg = self.config()
                cfg.packed_modules_mapping = mapping
                cfg.get_quant_method(Linear(), attn + fused)
                cfg._state().seen_passthrough_keys.add(names[0] + ".weight")
                with self.assertRaisesRegex(ValueError, "uninitialized"):
                    cfg._verify_passthrough_completeness()
                cfg._state().seen_passthrough_keys.add(names[1] + ".weight")
                cfg._verify_passthrough_completeness()
        mapping = {"in_proj_qkvbfg_a": ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"]}
        with self.assertRaisesRegex(NotImplementedError, "in_proj_qkvbfg_a.*--exclude-proj.*--scope experts"):
            resolve.resolve_utq_linear_specs(attn + "in_proj_qkvbfg_a", dense(attn + "q_proj"), mapping)

    def test_visual_utq_required_when_vision_is_bound(self):
        text = "model.layers.0.self_attn.q_proj"
        visual = "model.vision_tower.blocks.0.proj"
        for vision in (False, True):
            cfg = self.config(tensors=dense(text, visual))
            specs = cfg.get_quant_method(Linear(), text).sub_specs
            cfg._state().stream_completed = True
            if vision:
                cfg.get_quant_method(Linear(), "vision_adapter.proj")
                with self.assertRaisesRegex(ValueError, "never loaded.*vision_tower"):
                    cfg._record_utq_layer_loaded(specs)
                self.assertFalse(cfg._state().completeness_verified)
            else:
                cfg._record_utq_layer_loaded(specs)
                self.assertTrue(cfg._state().completeness_verified)

    def test_caller_mapping_overrides_default(self):
        attn = "model.layers.0.self_attn."
        custom = ["v_proj", "q_proj", "k_proj"]
        names = [attn + leaf for leaf in custom]
        cfg = self.config(tensors=dense(*names))
        cfg.packed_modules_mapping = {"qkv_proj": custom}
        method = cfg.get_quant_method(Linear(), attn + "qkv_proj")
        self.assertEqual([key for key, _ in method.sub_specs], names)

    def test_overlay_vision_presence(self):
        visual = "model.vision_tower.blocks.0.proj"
        for present in (True, False):
            keys = [visual + ".weight"] if present else []
            cfg = self.config(packaging_mode="overlay", passthrough_tensors=keys)
            cfg.get_quant_method(Linear(), "vision_encoder.blocks.0.proj")
            if present:
                with self.assertRaisesRegex(ValueError, "vision_tower"):
                    cfg._verify_passthrough_completeness()
                list(cfg._make_weights_transform()([(keys[0], object())]))
            cfg._verify_passthrough_completeness()

    def test_model_head_and_empty_tied_head(self):
        cfg = self.config(tensors=dense("model.lm_head"))
        method = cfg.get_quant_method(ParallelLMHead(), "")
        self.assertEqual(method.sub_specs[0][0], "model.lm_head")
        self.assertTrue(method.is_lm_head)
        cfg = self.config(tensors={"model.embed_tokens": {"kind": "embedding", "tied_weights": True}})
        cfg.get_quant_method(ParallelLMHead(), "")
        self.assertEqual(cfg._state().unquantized_linear_prefixes, {"lm_head"})
        cfg._state().materialized_embeddings.add("model.embed_tokens")
        cfg._verify_passthrough_completeness()

    def test_shared_expert_gate_is_not_an_attention_gate(self):
        root = "model.layers.0.mlp.shared_expert."
        gate, output = root + "gate_proj", root + "output_gate_proj"
        self.assertNotIn(output, resolve._prefix_candidates(gate))
        self.assertIsNone(resolve.resolve_utq_linear_specs(gate, dense(output)))

    def test_empty_head_prefix(self):
        cfg = self.config(tensors=dense("language_model.lm_head"))
        method = cfg.get_quant_method(ParallelLMHead(), "")
        self.assertTrue(method.is_lm_head)
        self.assertEqual(method.vllm_prefix, "lm_head")
        self.assertEqual(cfg._state().claimed_utq_owners, {"language_model.lm_head": "lm_head"})
        cfg = self.config()
        cfg.get_quant_method(ParallelLMHead(), "")
        self.assertEqual(cfg._state().unquantized_linear_prefixes, {"lm_head"})
        cfg._state().seen_passthrough_keys.add("lm_head.weight")
        cfg._verify_passthrough_completeness()

    def test_ungated_vs_incomplete_experts(self):
        for check in (resolve._validate_moe_triplets,
                      lambda tensors: resolve.resolve_utq_moe_triplet("model.layers.0.mlp", tensors)):
            for pair in (("w1", "w2"), ("up_proj", "down_proj")):
                with self.assertRaisesRegex(NotImplementedError, "2-matrix.*3-matrix.*2-matrix MoE runtime.*--scope dense"):
                    check(experts(*pair))
            for leaves in (("w1",), ("gate_proj", "up_proj"), ("w1", "w3")):
                with self.assertRaises(ValueError):
                    check(experts(*leaves))

    def test_stock_aux_isolation_and_diagnostics(self):
        with mock.patch.object(replay, "version") as version, mock.patch.object(replay, "checked_module") as pin:
            cfg = self.config()
            with mock.patch("utq.vllm.qwen4_aux.prepare_qwen4_hooks") as prepare:
                hooks._ensure_utq_runtime_hooks(type(cfg), cfg)
                prepare.assert_not_called()
            self.assertFalse(replay.configure(["Qwen3ForCausalLM"]))
            version.assert_not_called()
            pin.assert_not_called()
            for raw, feature in (
                ({"required_features": ["nf4_ple_gs64"]}, "nf4_ple_gs64"),
                ({"int8_gs64_tensors": ["model.layers.0.hyper_connection.input_mix_weight_up.weight"]},
                 "hyper_connection"),
            ):
                cfg = self.config(aux_config=raw)
                cfg.use_int8_hc = True
                with self.assertRaisesRegex(RuntimeError, feature + r".*vllm\.models\.qwen4_exp"):
                    hooks._ensure_utq_runtime_hooks(type(cfg), cfg)

    def test_loader_hook_fallback_without_quant_weight_mapper(self):
        raw_name = "model.layers.0.self_attn.q_proj"
        pass_key = "model.layers.0.input_layernorm.weight"
        pass_val = object()
        raw_stream = [
            (f"{raw_name}.trellis", object()),
            (f"{raw_name}.scales", object()),
            (pass_key, pass_val),
        ]

        class _LoaderBase:
            def get_all_weights(self, model_config, model):
                return iter(raw_stream)

        def _make_modules(qcfg_base, vcfg_qcfg):
            vcfg_mod = SimpleNamespace(
                get_current_vllm_config_or_none=lambda: SimpleNamespace(quant_config=vcfg_qcfg)
                if vcfg_qcfg is not None
                else None
            )
            return {
                "vllm": SimpleNamespace(config=vcfg_mod),
                "vllm.config": vcfg_mod,
                "vllm.model_executor.model_loader.default_loader": SimpleNamespace(DefaultModelLoader=_LoaderBase),
                "vllm.model_executor.layers.quantization.base_config": SimpleNamespace(QuantizationConfig=qcfg_base),
            }

        class _NoMapperBase:
            pass

        class _WithMapperBase:
            def get_checkpoint_weight_mapper(self):
                return None

        # Without get_checkpoint_weight_mapper: complete checkpoint filters packed tensors and verifies passthrough.
        cfg = self.config(tensors=dense(raw_name), passthrough_tensors=[pass_key])
        with mock.patch.dict(sys.modules, _make_modules(_NoMapperBase, cfg)):
            plan = hooks._prepare_utq_overlay_loader_hook(type(cfg))
        self.assertIsNotNone(plan)
        loader_cls, _orig, wrapped = plan
        out = list(wrapped(loader_cls(), None, SimpleNamespace()))
        self.assertEqual(out, [(pass_key, pass_val)])
        self.assertTrue(cfg._state().stream_completed)

        # Also works when vllm config is absent and only model.quant_config is set.
        cfg_local = self.config(tensors=dense(raw_name), passthrough_tensors=[pass_key])
        with mock.patch.dict(sys.modules, _make_modules(_NoMapperBase, None)):
            plan = hooks._prepare_utq_overlay_loader_hook(type(cfg_local))
        self.assertIsNotNone(plan)
        out = list(plan[2](plan[0](), None, SimpleNamespace(quant_config=cfg_local)))
        self.assertEqual(out, [(pass_key, pass_val)])
        self.assertTrue(cfg_local._state().stream_completed)

        # Missing passthrough key fails closed through _verify_passthrough_completeness.
        cfg_missing = self.config(tensors=dense(raw_name), passthrough_tensors=[pass_key, "model.norm.weight"])
        with mock.patch.dict(sys.modules, _make_modules(_NoMapperBase, cfg_missing)):
            plan = hooks._prepare_utq_overlay_loader_hook(type(cfg_missing))
        with self.assertRaisesRegex(ValueError, "model.norm.weight"):
            list(plan[2](plan[0](), None, SimpleNamespace()))

        # With get_checkpoint_weight_mapper: hook must not double-wrap via _make_weights_transform.
        cfg_mapped = self.config(tensors=dense(raw_name), passthrough_tensors=[pass_key])
        with mock.patch.dict(sys.modules, _make_modules(_WithMapperBase, cfg_mapped)):
            plan = hooks._prepare_utq_overlay_loader_hook(type(cfg_mapped))
        with mock.patch.object(cfg_mapped, "_make_weights_transform") as mk:
            out = list(plan[2](plan[0](), None, SimpleNamespace()))
        mk.assert_not_called()
        self.assertEqual(out, raw_stream)
        self.assertFalse(cfg_mapped._state().stream_completed)

        # Overlay mode already runs _stream_overlay_weights and must not double-wrap.
        cfg_ov = self.config(
            packaging_mode="overlay",
            base_model_dir="/tmp/fake-base",
            base_safetensors_files=["model.safetensors"],
            tensors=dense(raw_name),
            passthrough_tensors=[pass_key],
        )
        with mock.patch.dict(sys.modules, _make_modules(_NoMapperBase, cfg_ov)):
            plan = hooks._prepare_utq_overlay_loader_hook(type(cfg_ov))
        with mock.patch.object(hooks, "_stream_overlay_weights", return_value=[(pass_key, pass_val)]) as ov, \
             mock.patch.object(cfg_ov, "_make_weights_transform") as mk:
            out = list(plan[2](plan[0](), None, SimpleNamespace()))
        ov.assert_called_once()
        mk.assert_not_called()
        self.assertEqual(out, [(pass_key, pass_val)])

        # Separate non-MTP UTQ draft while UTQ target is active uses draft's own config.
        cfg_target = self.config(tensors=dense("model.layers.9.mlp.down_proj"), passthrough_tensors=[])
        cfg_draft = self.config(tensors=dense(raw_name), passthrough_tensors=[pass_key])
        with mock.patch.dict(sys.modules, _make_modules(_NoMapperBase, cfg_target)):
            plan = hooks._prepare_utq_overlay_loader_hook(type(cfg_draft))
        out = list(plan[2](plan[0](), None, SimpleNamespace(quant_config=cfg_draft)))
        self.assertEqual(out, [(pass_key, pass_val)])
        self.assertTrue(cfg_draft._state().stream_completed)
        self.assertFalse(cfg_target._state().stream_completed)

        # Separate non-MTP UTQ draft while non-UTQ target is active still filters draft stream.
        cfg_draft2 = self.config(tensors=dense(raw_name), passthrough_tensors=[pass_key])
        with mock.patch.dict(sys.modules, _make_modules(_NoMapperBase, object())):
            plan = hooks._prepare_utq_overlay_loader_hook(type(cfg_draft2))
        out = list(plan[2](plan[0](), None, SimpleNamespace(quant_config=cfg_draft2)))
        self.assertEqual(out, [(pass_key, pass_val)])
        self.assertTrue(cfg_draft2._state().stream_completed)

        # Non-UTQ draft while UTQ target is active passes raw stream through untouched.
        cfg_target2 = self.config(tensors=dense(raw_name), passthrough_tensors=[pass_key])
        with mock.patch.dict(sys.modules, _make_modules(_NoMapperBase, cfg_target2)):
            plan = hooks._prepare_utq_overlay_loader_hook(type(cfg_target2))
        out = list(plan[2](plan[0](), None, SimpleNamespace(quant_config=object())))
        self.assertEqual(out, raw_stream)
        self.assertFalse(cfg_target2._state().stream_completed)
