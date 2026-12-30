# SPDX-License-Identifier: Apache-2.0
"""Offline Transformers model binding, including native loading with a CPU-backed runtime double."""
from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from test_utq_hf import HAS_HF, _make_utq_dense_triplet, save_file, torch, transformers

from utq import hf
from utq.hf import loader, quantizer, skeleton
from utq.hf.model_paths import _has_visual_submodule, _resolve_skeleton_submodule


class SkeletonTests(unittest.TestCase):
    def test_visual_roots_and_backbone_paths(self):
        for key in ("visual", "vision_tower", "vision_model", "vision_encoder"):
            root = SimpleNamespace(**{key: object()})
            self.assertTrue(_has_visual_submodule(root))
            self.assertTrue(_has_visual_submodule(SimpleNamespace(model=root)))
        self.assertFalse(_has_visual_submodule(SimpleNamespace(model=object())))
        roots = ("model.", "model.language_model.", "language_model.model.")
        for actual in roots:
            for leaf in ("embed_tokens", "layers.0.self_attn.gate_proj"):
                target = model = object()
                for part in reversed((actual + leaf).split(".")):
                    model = SimpleNamespace(**{part: model})
                for raw in roots:
                    resolved = _resolve_skeleton_submodule(model, raw + leaf, False)
                    self.assertEqual(resolved, (actual + leaf, target))

    def test_missing_causal_registration(self):
        for family in ("MuseGlimmer", "Glm5Next"):
            arch = family + "ForConditionalGeneration"
            text = object()
            config = SimpleNamespace(architectures=[arch], get_text_config=lambda: text)
            causal = mock.Mock()
            causal.from_config.side_effect = [ValueError(), KeyError()] * 2
            image = mock.Mock()
            tf = SimpleNamespace(AutoModelForCausalLM=causal, AutoModelForImageTextToText=image)
            with mock.patch.dict(sys.modules, {"transformers": tf}), \
                    mock.patch.object(skeleton, "_empty_weights_ctx", contextlib.nullcontext):
                with self.assertRaisesRegex(ValueError, arch + ".*ForCausalLM.*text_only=False.*text_only=None"):
                    skeleton._build_empty_skeleton(config, prefer_causal_lm=True, text_only=True)
                image.from_config.assert_not_called()
                result = skeleton._build_empty_skeleton(config, prefer_causal_lm=True)
                self.assertIs(result, image.from_config.return_value)
                self.assertEqual([c.args[0] for c in causal.from_config.call_args_list], [config, text] * 2)
                image.from_config.assert_called_once_with(config, trust_remote_code=False)

    def test_text_only_causal_config_error_propagates(self):
        config = SimpleNamespace(architectures=["ExampleForCausalLM"])
        causal = mock.Mock()
        tf = SimpleNamespace(AutoModelForCausalLM=causal)
        with mock.patch.dict(sys.modules, {"transformers": tf}), \
                mock.patch.object(skeleton, "_empty_weights_ctx", contextlib.nullcontext):
            for error in (ValueError("invalid hidden size"), KeyError("head_dim")):
                causal.from_config.side_effect = error
                with self.assertRaises(type(error)) as ctx:
                    skeleton._build_empty_skeleton(config, prefer_causal_lm=True, text_only=True)
                self.assertIs(ctx.exception, error)

    def test_moe_pair_diagnostics(self):
        for leaves in (("w1", "w2"), ("up_proj", "down_proj"), ("gate_proj", "up_proj"), ("w1", "w3"), ("w1",)):
            tensors = {"model.layers.0.mlp.experts." + k: {"kind": "moe", "shard": "L0"} for k in leaves}
            if leaves[-1] in ("w2", "down_proj"):
                with self.assertRaisesRegex(NotImplementedError, "2-matrix.*3-matrix.*2-matrix MoE runtime.*--scope dense"):
                    skeleton._group_moe_triplets(tensors)
            else:
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    skeleton._group_moe_triplets(tensors)


def tiny_model(family, tied=False):
    common = dict(
        vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    vlm = family in ("MuseGlimmer", "Glm5Next")
    arch = family + ("ForConditionalGeneration" if vlm else "ForCausalLM")
    if not hasattr(transformers, arch):
        raise unittest.SkipTest(f"{arch} unavailable in this Transformers version")
    if family == "MuseGlimmer":
        cfg = transformers.MuseGlimmerConfig(
            text_config=dict(**common, head_dim=32),
            vision_config=dict(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_hidden_layers=1),
            out_hidden_size=128, projector_hidden_size=128,
        )
    elif family == "Glm5Next":
        common.update(num_key_value_heads=4, num_hidden_layers=2)
        cfg = transformers.Glm5NextConfig(
            text_config=dict(
                **common, moe_intermediate_size=128, n_routed_experts=2, num_experts_per_tok=1,
                mlp_layer_types=["dense", "sparse"], layer_types=["linear_attention", "full_attention"],
                indexer_types=["none", "none"], linear_head_dim=32, linear_num_heads=4,
                q_lora_rank=64, kv_lora_rank=64, v_head_dim=32, qk_nope_head_dim=32,
            ),
            vision_config=dict(
                depth=1, hidden_size=64, num_heads=4, intermediate_size=128, out_hidden_size=128,
                projection_intermediate_size=128,
            ),
        )
    elif family == "Qwen3Moe":
        cfg = transformers.Qwen3MoeConfig(**common, num_experts=2, num_experts_per_tok=1, moe_intermediate_size=128)
    elif family == "Qwen3":
        cfg = transformers.Qwen3Config(**common, head_dim=32, tie_word_embeddings=tied)
    else:
        cfg = transformers.Phi3Config(**common, original_max_position_embeddings=128)
    cfg.architectures = [arch]
    return getattr(transformers, arch)(cfg).eval()


def checkpoint(root, model, family, *, tied=False, omit_vision=False, ungated=False, aliased=False):
    """Finalize tiny official checkpoints, optionally rewriting just the wrapper for negative tests."""
    from safetensors.torch import load_file

    from utq.pack import (
        UTQ_BIT_ORDER, UTQ_MUL_CONST, TensorWriteSpec, finalize_utq_dir, write_aligned_safetensors_streaming,
    )

    base, output = root / "base", root / "packed"
    output.mkdir()
    model.save_pretrained(base)
    (base / "LICENSE").write_text("Apache-2.0\n")
    (base / "tokenizer_config.json").write_text("{}")
    weights = base / "model.safetensors"
    state = load_file(weights)

    def wrap(key):
        if aliased:
            if family == "Glm5Next" and ".mlp.experts." not in key:
                return key  # Alias only packed experts, leaving all official passthrough conversions intact.
            if family in ("Qwen3", "Qwen3Moe") and key.startswith("model."):
                return "language_model." + key
            return key.replace("model.language_model.", "model.")
        return key

    if omit_vision or aliased:
        state = {wrap(k): v.clone() for k, v in state.items()
                 if not (omit_vision and k.startswith("model.vision_tower."))}
        save_file(state, str(weights), metadata={"format": "pt"})

    prefixes = [wrap(p) for p in {
        "Qwen3": ["model.layers.0.self_attn.q_proj", "model.embed_tokens"],
        "Phi3": ["model.layers.0.self_attn.qkv_proj", "model.layers.0.mlp.gate_up_proj"],
        "MuseGlimmer": ["model.language_model.layers.0.self_attn.gate_proj", "model.language_model.embed_tokens"],
    }.get(family, [])]
    specs, shapes, kinds = [], {}, {}
    generator = torch.Generator().manual_seed(23)
    if not prefixes:
        experts = next(k.split(".0.gate_proj")[0] for k in state if k.endswith(".experts.0.gate_proj.weight"))
        leaves = ("w1", "w2") if ungated else ("gate_proj", "up_proj", "down_proj")
        prefixes = [experts + "." + leaf for leaf in leaves]
    for pfx in prefixes:
        if ".experts." in pfx:
            tw, sr, su, _ = _make_utq_dense_triplet(generator, 128, 128, 8)
            tw, sr = torch.stack([tw, tw]), torch.stack([sr, sr])
            shapes[pfx], kinds[pfx] = [2, 128, 128], "moe"
        else:
            shape = list(state[pfx + ".weight"].shape)
            tw, sr, su, _ = _make_utq_dense_triplet(generator, *shape, 8)
            shapes[pfx], kinds[pfx] = shape, "embedding" if pfx.endswith("embed_tokens") else "dense"
        for suffix, dtype, tensor in (("trellis", "U32", tw), ("scales", "F32", sr), ("signs", "U32", su)):
            specs.append(TensorWriteSpec(pfx + "." + suffix, dtype, list(tensor.shape), tensor))
    layer = 1 if family == "Glm5Next" else 0
    write_aligned_safetensors_streaming(
        output / f"model-utq-L{layer:03}.safetensors", specs, metadata={
            "format": "utq.v1", "min_reader_version": "1", "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "bit_order": UTQ_BIT_ORDER, "layer_idx": str(layer), "codebook_id": "2", "bpw_x2": "8",
            "orig_shapes_json": json.dumps(shapes), "kind_map_json": json.dumps(kinds),
            "tied_weights_json": json.dumps({prefixes[-1]: True} if tied else {}),
        },
    )
    finalize_utq_dir(output, complete_from=base, require_license=True, expected_layers=[layer])
    if omit_vision:
        # Keep the original conditional-generation declaration on this deliberately incomplete fixture.
        config_path = output / "config.json"
        config = json.loads(config_path.read_text())
        config["architectures"] = model.config.architectures
        config.pop("language_model_only", None)
        config_path.write_text(json.dumps(config))
    return output, shapes


@contextlib.contextmanager
def mock_cuda(shapes):
    """Keep real shard verification, skeleton construction, module swaps and passthrough loading."""
    rt = SimpleNamespace(device_id=0, has_embed_lookup_api=True, has_roofline_dense_api=False)
    rt.load_dense_proj = mock.Mock(side_effect=lambda path, prefix, **kw: (
        list(shapes).index(prefix), tuple(shapes[prefix] * 2),
    ))
    rt.load_moe_shard = mock.Mock(return_value=(2, 128, 128))
    passthrough = loader._load_passthrough_weights
    buffers = loader._materialize_meta_buffers

    class CpuAnchor(torch.overrides.TorchFunctionMode):
        # Keep torch.empty itself intact so meta-device construction still recognizes the factory.
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.empty and args == (0,) and str(kwargs.get("device", "")).startswith("cuda"):
                kwargs["device"] = "cpu"
            return func(*args, **kwargs)

    def cpu_weights(*args, **kwargs):
        kwargs["dev"] = torch.device("cpu")
        return passthrough(*args, **kwargs)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=True))
        stack.enter_context(mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)))
        stack.enter_context(CpuAnchor())
        stack.enter_context(mock.patch.object(loader, "UtqCudaRuntime", return_value=rt))
        stack.enter_context(mock.patch.object(hf, "UtqCudaRuntime", return_value=rt))
        stack.enter_context(mock.patch.object(loader, "_load_passthrough_weights", cpu_weights))
        stack.enter_context(mock.patch.object(loader, "_materialize_meta_buffers", lambda m, d: buffers(m, "cpu")))
        yield rt


@unittest.skipUnless(HAS_HF and int(transformers.__version__.split(".")[0]) >= 5, "requires Transformers 5")
class FamilyTests(unittest.TestCase):
    def from_pretrained(self, model, path, shapes, quant):
        # Let Transformers build its real skeleton, convert names, initialize buffers and load all passthroughs.
        buffers = hf._materialize_meta_buffers
        with mock_cuda(shapes), \
                mock.patch.object(quant, "update_device_map", return_value=None), \
                mock.patch.object(quantizer, "_resolve_single_cuda_device_from_map", return_value=torch.device("cuda:0")), \
                mock.patch.object(hf, "_materialize_meta_buffers", lambda m, d: buffers(m, "cpu")):
            return type(model).from_pretrained(path, dtype=torch.float32)

    def check_passthrough(self, source, loaded, family, tied=False):
        replaced = {
            "Qwen3": {"model.layers.0.self_attn.q_proj.weight", "model.embed_tokens.weight"},
            "Phi3": {"model.layers.0.self_attn.qkv_proj.weight", "model.layers.0.mlp.gate_up_proj.weight"},
            "MuseGlimmer": {
                "model.language_model.layers.0.self_attn.gate_proj.weight", "model.language_model.embed_tokens.weight",
            },
        }.get(family, set())
        if tied:
            replaced.add("lm_head.weight")
        actual = loaded.state_dict()
        for key, tensor in source.state_dict().items():
            if key in replaced or key.endswith((".experts.gate_up_proj", ".experts.down_proj")):
                continue
            self.assertIn(key, actual)
            self.assertTrue(torch.equal(tensor, actual[key]), key)

    def check_family(self, family, *, tied=False):
        model = tiny_model(family, tied)
        vlm = family in ("MuseGlimmer", "Glm5Next")
        moe = family in ("Qwen3Moe", "Glm5Next")
        if moe:
            original = next(m for n, m in model.named_modules() if n.endswith(".mlp.experts"))
            self.assertEqual(type(original).__name__, "Glm5NextTextExperts" if vlm else "Qwen3MoeExperts")
        with tempfile.TemporaryDirectory() as td:
            path, shapes = checkpoint(Path(td), model, family, tied=tied)
            if family == "Glm5Next":
                keys = json.loads((path / "utq_config.json").read_text())["passthrough_tensors"]
                for suffix in ("hc_attn_base", "hc_ffn_scale", "f_a_proj.weight", "f_b_proj.weight", "dt_bias",
                               "A_log", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                    self.assertTrue(any(k.endswith(suffix) for k in keys), suffix)
            if vlm:
                with mock_cuda(shapes), self.assertRaisesRegex(ValueError, family + ".*ForCausalLM.*text_only=False"):
                    hf.load(path, device="cuda:0", text_only=True, return_tokenizer=False)
            if not moe:
                cpu = hf.load(path, device="cpu", materialize=True, return_tokenizer=False)
                self.check_bindings(cpu, family, tied, native=False)
                self.check_passthrough(model, cpu, family, tied)
                if family in ("Phi3", "Qwen3"):
                    with torch.no_grad():
                        logits = cpu(torch.tensor([[1, 2, 3]])).logits
                    self.assertEqual(tuple(logits.shape), (1, 3, 128))
                    self.assertTrue(torch.isfinite(logits).all())
            cfg, quant = hf.register()
            self.addCleanup(hf.unregister)
            pretrained = self.from_pretrained(model, path, shapes, quant)
            self.check_bindings(pretrained, family, tied, native=True)
            self.check_passthrough(model, pretrained, family, tied)
            with mock_cuda(shapes) as rt:
                direct = hf.load(path, device="cuda:0", return_tokenizer=False)
                self.check_bindings(direct, family, tied, native=True)
                self.check_passthrough(model, direct, family, tied)
                q = quant(cfg(model_dir=str(path)), pre_quantized=True)
                q.preprocess_model(model, device_map={"": "cuda:0"})
                self.assertEqual(q._is_text_only_model, not vlm)
                self.assertEqual(q._loaded_prefixes, set(shapes))
                for name in q._replaced_modules:
                    if name != "lm_head" and not name.endswith(".experts"):
                        self.assertTrue(q.param_needs_quantization(model, name + ".scales"))
                self.assertFalse(q.param_needs_quantization(model, "model.layers.0.unrelated.scales"))
                q.postprocess_model(model)
                self.check_bindings(model, family, tied, native=True)
                self.assertEqual(rt.load_moe_shard.call_count, 2 if moe else 0)
                self.assertEqual(rt.load_dense_proj.call_count, 0 if moe else 2 * len(shapes))

    def check_bindings(self, model, family, tied, native):
        self.assertFalse(any(t.is_meta for t in list(model.parameters()) + list(model.buffers())))
        text = getattr(model.model, "language_model", model.model)
        layer = text.layers[-1]
        if family == "Phi3":
            self.assertIsInstance(layer.self_attn.qkv_proj, hf.UTQLinear)
            self.assertIsInstance(layer.mlp.gate_up_proj, hf.UTQLinear)
        elif family in ("Glm5Next", "Qwen3Moe"):
            self.assertIsInstance(layer.mlp.experts, hf.UTQMoE)
        else:
            if family == "MuseGlimmer":
                self.assertTrue(_has_visual_submodule(model))
                self.assertIsNotNone(model.model.vision_tower)
                self.assertIsNotNone(text.embed_tokens.embed_norm)
                self.assertIsInstance(layer.self_attn.gate_proj, hf.UTQLinear)
            else:
                self.assertIsInstance(layer.self_attn.q_proj, hf.UTQLinear)
            self.assertIsInstance(text.embed_tokens, hf.UTQEmbedding)
            self.assertEqual(isinstance(model.lm_head, hf.UTQLinear), tied)
            if tied and native:
                self.assertEqual(model.lm_head._proj_handle, text.embed_tokens._proj_handle)
            if tied and not native:
                self.assertEqual(model.lm_head.weight.data_ptr(), text.embed_tokens.weight.data_ptr())

    def check_aliased(self, family, *, use_index=False):
        model = tiny_model(family)
        with tempfile.TemporaryDirectory() as td:
            path, shapes = checkpoint(Path(td), model, family, aliased=True)
            if use_index:
                manifest = path / "utq_config.json"
                raw = json.loads(manifest.read_text())
                del raw["passthrough_tensors"]
                manifest.write_text(json.dumps(raw))
            _, quant = hf.register()
            self.addCleanup(hf.unregister)
            with self.assertRaisesRegex(ValueError, r"UTQHfQuantizer.*from_pretrained.*wrapper-aliased.*utq.hf.load") as ctx:
                self.from_pretrained(model, path, shapes, quant)
            self.assertTrue(any(p.split(".experts")[0] in str(ctx.exception) for p in shapes))
            self.assertIn(".weight", str(ctx.exception))
            if family == "Qwen3Moe":
                with mock_cuda(shapes):
                    direct = hf.load(path, device="cuda:0", return_tokenizer=False)
            else:
                direct = hf.load(path, device="cpu", materialize=True, return_tokenizer=False)
            self.check_bindings(direct, family, False, native=family == "Qwen3Moe")
            self.check_passthrough(model, direct, family)

    def test_aliased_experts_allow_official_passthrough_conversions(self):
        model = tiny_model("Glm5Next")
        with tempfile.TemporaryDirectory() as td:
            path, shapes = checkpoint(Path(td), model, "Glm5Next", aliased=True)
            _, quant = hf.register()
            self.addCleanup(hf.unregister)
            loaded = self.from_pretrained(model, path, shapes, quant)
            self.check_bindings(loaded, "Glm5Next", False, native=True)
            self.check_passthrough(model, loaded, "Glm5Next")

    def test_aliased_text_checkpoint(self):
        self.check_aliased("Qwen3")

    def test_aliased_multimodal_checkpoint(self):
        self.check_aliased("MuseGlimmer")

    def test_aliased_experts_with_index_fallback(self):
        self.check_aliased("Qwen3Moe", use_index=True)

    def test_qwen3(self):
        self.check_family("Qwen3")

    def test_qwen3_tied(self):
        self.check_family("Qwen3", tied=True)

    def test_phi3(self):
        self.check_family("Phi3")

    def test_qwen3_moe(self):
        self.check_family("Qwen3Moe")

    def test_muse_glimmer(self):
        self.check_family("MuseGlimmer")

    def test_normed_embedding_logit_parity(self):
        ref = tiny_model("MuseGlimmer")
        with tempfile.TemporaryDirectory() as td:
            path, _ = checkpoint(Path(td), ref, "MuseGlimmer")
            loaded = hf.load(path, device="cpu", materialize=True, return_tokenizer=False)
        stock, text = ref.model.language_model, loaded.model.language_model
        ids = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            stock.embed_tokens.weight.copy_(text.embed_tokens.weight)
            stock.layers[0].self_attn.gate_proj.weight.copy_(text.layers[0].self_attn.gate_proj.weight)
            expected = stock.embed_tokens(ids).norm(dim=-1)
            self.assertTrue(torch.allclose(text.embed_tokens(ids).norm(dim=-1), expected, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(loaded(ids).logits, ref(ids).logits, atol=1e-4, rtol=1e-4))

    def test_scaled_embedding_tied_head_uses_raw_weight(self):
        class ScaledWordEmbedding(torch.nn.Embedding):
            def __init__(self):
                super().__init__(128, 128)
                self.scalar_embed_scale = 3.25
                self.register_buffer("embed_scale", torch.empty((), device="meta"), persistent=False)

            def forward(self, ids):
                return super().forward(ids) * self.embed_scale.to(self.weight.dtype)

        model = tiny_model("Qwen3", tied=True)
        with tempfile.TemporaryDirectory() as td:
            path, _ = checkpoint(Path(td), model, "Qwen3", tied=True)
            model.model.embed_tokens = ScaledWordEmbedding()
            with mock.patch.object(loader, "_build_empty_skeleton", return_value=model):
                loaded = hf.load(path, device="cpu", materialize=True, return_tokenizer=False)
        emb = loaded.model.embed_tokens
        ids = torch.tensor([[1, 2, 3]])
        self.assertIsInstance(emb, hf.UTQEmbedding)
        self.assertTrue(torch.equal(emb(ids), emb.weight[ids] * 3.25))
        self.assertEqual(loaded.lm_head.weight.data_ptr(), emb.weight.data_ptr())
        hidden = torch.randn(1, 3, 128)
        self.assertTrue(torch.equal(loaded.lm_head(hidden), torch.nn.functional.linear(hidden, emb.weight)))

    def test_embedding_scale_buffer_and_norm_child(self):
        from utq.hf.embedding import attach_embedding_post_transform

        class ScaledWordEmbedding(torch.nn.Embedding):
            def forward(self, ids):
                return super().forward(ids) * self.embed_scale

        class NormedEmbedding(torch.nn.Embedding):
            def forward(self, ids):
                return self.embed_norm(super().forward(ids))

        tw, sr, su, _ = _make_utq_dense_triplet(torch.Generator().manual_seed(11), 128, 128, 8)
        ids = torch.tensor([[1, 2, 3]])
        target = ScaledWordEmbedding(128, 128)
        target.register_buffer("embed_scale", torch.tensor(1.375))
        for capture_safe in (True, False):
            emb = hf.UTQEmbedding(tw, sr, su, cb_id=2, capture_safe=capture_safe)
            raw = emb(ids)
            attach_embedding_post_transform(emb, target)
            self.assertTrue(torch.equal(emb(ids), raw * 1.375))
            self.assertIs(dict(emb.named_buffers())["embed_scale"], target.embed_scale)
        target.embed_scale = torch.empty((), device="meta")
        emb = hf.UTQEmbedding(tw, sr, su, cb_id=2, materialize=True)
        attach_embedding_post_transform(emb, target)
        self.assertTrue(emb.embed_scale.is_meta)
        self.assertTrue(hf._set_param_or_buffer(emb, "embed_scale", torch.tensor(1.375)))
        self.assertTrue(torch.equal(emb(ids), emb.weight[ids] * 1.375))
        normed = NormedEmbedding(128, 128)
        normed.embed_norm = torch.nn.LayerNorm(128)
        emb = hf.UTQEmbedding(tw, sr, su, cb_id=2, materialize=True)
        attach_embedding_post_transform(emb, normed)
        self.assertIs(dict(emb.named_parameters())["embed_norm.weight"], normed.embed_norm.weight)
        normed.register_buffer("extra", torch.ones(1))
        with self.assertRaisesRegex(NotImplementedError, "NormedEmbedding"):
            attach_embedding_post_transform(emb, normed)

    def test_unknown_embedding_transform_rejected_by_both_loaders(self):
        class ShiftedEmbedding(torch.nn.Embedding):
            def forward(self, ids):
                return super().forward(ids) + 1

        model = tiny_model("Qwen3")
        with tempfile.TemporaryDirectory() as td:
            path, shapes = checkpoint(Path(td), model, "Qwen3")
            model.model.embed_tokens = ShiftedEmbedding(128, 128)
            error = r"ShiftedEmbedding.*forward\(\).*--embed-bpw"
            with mock.patch.object(loader, "_build_empty_skeleton", return_value=model):
                with self.assertRaisesRegex(NotImplementedError, error):
                    hf.load(path, device="cpu", materialize=True, return_tokenizer=False)
            cfg, quant = hf.register()
            self.addCleanup(hf.unregister)
            with mock_cuda(shapes), self.assertRaisesRegex(NotImplementedError, error):
                quant(cfg(model_dir=str(path)), pre_quantized=True).preprocess_model(model, device_map={"": "cuda:0"})

    def test_glm5_next(self):
        self.check_family("Glm5Next")

    def test_grouped_passthrough_across_shards_and_missing_input(self):
        from safetensors.torch import load_file

        source, target = tiny_model("Glm5Next"), tiny_model("Glm5Next")
        with tempfile.TemporaryDirectory() as td:
            source.save_pretrained(td)
            state = load_file(Path(td) / "model.safetensors")
            paths = {}
            for key in sorted(state, reverse=True):
                if ".mlp.experts." in key or "_conv1d.weight" in key:
                    paths[key] = Path(td) / f"part-{len(paths)}.safetensors"
                    save_file({key: state[key]}, str(paths[key]))

            def load_parts():
                loader._load_passthrough_weights(
                    target, paths, {}, dev=torch.device("cpu"), out_dtype=torch.float32, map_name=lambda k: k,
                    is_text_only_model=False, has_overlay=False,
                )

            load_parts()
            actual = target.state_dict()
            for key, value in source.state_dict().items():
                if ".mlp.experts." in key or key.endswith(".conv1d.weight"):
                    self.assertTrue(torch.equal(value, actual[key]), key)
            del paths[next(k for k in paths if k.endswith("k_conv1d.weight"))]
            with self.assertRaisesRegex(KeyError, "Incomplete passthrough conversion.*k_conv1d"):
                load_parts()

    def test_auto_fallback_requires_real_vision_weights(self):
        model = tiny_model("MuseGlimmer")
        with tempfile.TemporaryDirectory() as td:
            path, _ = checkpoint(Path(td), model, "MuseGlimmer", omit_vision=True)
            with self.assertRaisesRegex(RuntimeError, "uninitialized meta.*vision_tower"):
                hf.load(path, device="cpu", materialize=True, return_tokenizer=False)

    def test_two_matrix_experts_rejected_before_runtime(self):
        model = tiny_model("Qwen3Moe")
        with tempfile.TemporaryDirectory() as td:
            path, shapes = checkpoint(Path(td), model, "Qwen3Moe", ungated=True)
            with self.assertRaisesRegex(NotImplementedError, "2-matrix ungated"):
                hf.load(path, device="cpu", return_tokenizer=False)
            cfg, quant = hf.register()
            self.addCleanup(hf.unregister)
            with mock_cuda(shapes) as rt:
                q = quant(cfg(model_dir=str(path)), pre_quantized=True)
                with self.assertRaisesRegex(NotImplementedError, "2-matrix ungated"):
                    q.preprocess_model(model, device_map={"": "cuda:0"})
                rt.load_moe_shard.assert_not_called()
