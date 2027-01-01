# SPDX-License-Identifier: Apache-2.0
"""Auxiliary vLLM weights, CUDA graph replay and mixed-expert decode parity."""
from __future__ import annotations

from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_utq_vllm import HAS_CUDA, HAS_TORCH, HAS_VLLM, torch

from utq.pack.aux_quant import aux_scale_key_for_weight
import utq.vllm as utq_vllm
from utq.vllm import aux_quant as aux
from utq.vllm.qwen4_aux import _load_ple, _validate_ple_coverage

_HC = "model.language_model.layers.0.attn_hyper_connection."
_GDN = "model.language_model.layers.0.linear_attn.out_proj.weight"
_MTP = "mtp.layers.0.mlp.experts.gate_up_proj"
_RAW = {
    "required_features": ["int8_gs64", "nf4_ple_gs64", "nf4_mtp_gs64"],
    "int8_gs64_tensors": [_GDN, _HC + "input_mix_weight_down.weight", _HC + "block_inject_weight.weight"],
    "nf4_mtp_gs64_tensors": [_MTP, "mtp.fc.weight"],
    "ple_embedding_dtype": "nf4_gs64",
}


def _weights(shape, packed):
    import numpy as np

    from utq.index import aux_repack as ref

    values = np.random.default_rng(91).standard_normal(shape).astype(np.float32)
    quantize = ref.quantize_nf4_gs64_np if packed else ref.quantize_int8_gs64_np
    dequantize = ref.dequantize_nf4_gs64_np if packed else ref.dequantize_int8_gs64_np
    q, s, qshape, sshape = quantize(values)
    weight = np.frombuffer(q, dtype=np.uint8 if packed else np.int8).copy().reshape(qshape)
    scales = np.frombuffer(s, dtype=np.float16).copy().reshape(sshape)
    return tuple(torch.from_numpy(t) for t in (weight, scales, dequantize(weight, scales)))


class TestAuxConfig(unittest.TestCase):
    def test_manifest_prefixes_and_passthrough(self):
        UTQConfig = utq_vllm.UTQConfig
        # Default CUDA behavior: HC stays packed (UTQ_VLLM_INT8_HC=1, fused INT8 kernels), GDN promotes (GDN=0).
        with patch.dict("os.environ", {}, clear=False):
            cfg = pickle.loads(pickle.dumps(UTQConfig.from_config(_RAW)))
            self.assertTrue(cfg.use_int8_hc)
            self.assertFalse(cfg.use_int8_gdn)
            self.assertFalse(aux.matches_int8(cfg, "model.layers.0.linear_attn.out_proj"))
            self.assertTrue(aux.matches_int8(cfg, _HC + "input_mix_weight_down_block_inject"))
            self.assertEqual(cfg.int8_promoted_tensors, frozenset({_GDN}))
            self.assertEqual(
                cfg.int8_kept_tensors,
                frozenset({_HC + "input_mix_weight_down.weight", _HC + "block_inject_weight.weight"}),
            )
            self.assertFalse(aux.matches_int8(cfg, "mtp.layers.0.linear_attn.out_proj"))
        # Opt-out UTQ_VLLM_INT8_HC=0 promotes both HC and GDN to BF16 at load time.
        with patch.dict("os.environ", {"UTQ_VLLM_INT8_HC": "0", "UTQ_VLLM_INT8_GDN": "0"}):
            cfg_bf16 = pickle.loads(pickle.dumps(UTQConfig.from_config(_RAW)))
            self.assertFalse(cfg_bf16.use_int8_hc)
            self.assertFalse(cfg_bf16.use_int8_gdn)
            self.assertEqual(cfg_bf16.int8_kept_tensors, frozenset())
            self.assertEqual(
                cfg_bf16.int8_promoted_tensors,
                frozenset({_GDN, _HC + "input_mix_weight_down.weight", _HC + "block_inject_weight.weight"}),
            )
        # Opt-in UTQ_VLLM_INT8_GDN=1 keeps all int8_gs64 packed on CUDA.
        with patch.dict("os.environ", {"UTQ_VLLM_INT8_HC": "1", "UTQ_VLLM_INT8_GDN": "1"}):
            cfg_opt = pickle.loads(pickle.dumps(UTQConfig.from_config(_RAW)))
            self.assertTrue(cfg_opt.use_int8_hc)
            self.assertTrue(cfg_opt.use_int8_gdn)
            self.assertTrue(aux.matches_int8(cfg_opt, "model.layers.0.linear_attn.out_proj"))
            self.assertTrue(aux.matches_int8(cfg_opt, _HC + "input_mix_weight_down_block_inject"))
            self.assertEqual(cfg_opt.int8_promoted_tensors, frozenset())
        with patch.dict("os.environ", {"UTQ_VLLM_INT8_HC": "0", "UTQ_VLLM_INT8_GDN": "1"}):
            cfg_gdn = pickle.loads(pickle.dumps(UTQConfig.from_config(_RAW)))
            self.assertFalse(cfg_gdn.use_int8_hc)
            self.assertTrue(cfg_gdn.use_int8_gdn)
            self.assertTrue(aux.matches_int8(cfg_gdn, "model.layers.0.linear_attn.out_proj"))
            self.assertFalse(aux.matches_int8(cfg_gdn, _HC + "input_mix_weight_down_block_inject"))
            self.assertEqual(cfg_gdn.int8_kept_tensors, frozenset({_GDN}))
        with self.assertRaisesRegex(ValueError, "Partial int8_gs64"):
            UTQConfig.from_config({**_RAW, "int8_gs64_tensors": [_HC + "input_mix_weight_down.weight"]})
        with self.assertRaisesRegex(ValueError, "Partial int8_gs64"):
            UTQConfig.from_config({**_RAW, "int8_gs64_tensors": [_HC + "block_inject_weight.weight"]})
        # Top-level hyper_connection_mixer has no block_inject_weight and must be accepted standalone
        mixer_key = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
        mixer_cfg = UTQConfig.from_config({**_RAW, "int8_gs64_tensors": [*_RAW["int8_gs64_tensors"], mixer_key]})
        self.assertIn(mixer_key, mixer_cfg.int8_kept_tensors)
        partial_cfg = UTQConfig.from_config(_RAW)
        partial_cfg.int8_gs64_tensors = frozenset({_HC + "input_mix_weight_down.weight"})
        with self.assertRaisesRegex(ValueError, "Partial int8_gs64"):
            aux.matches_int8(partial_cfg, _HC + "input_mix_weight_down_block_inject")
        self.assertEqual(cfg.nf4_mtp_gs64_tensors, set(_RAW["nf4_mtp_gs64_tensors"]))
        for dtype in (None, "float8_e4m3fn", "nf4_gs64", "int8_gs64"):
            cfg = UTQConfig.from_config({"quantization_config": {"quant_method": "utq"},
                                         "text_config": {"ple_embedding_dtype": dtype}})
            self.assertEqual(cfg.ple_embedding_dtype, dtype)
            weights = [("model.ple.ngram_embedding.weight", object()), ("model.ple.weight_scale", object())]
            self.assertEqual(list(cfg._make_weights_transform()(weights)), weights)

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_int8_hc_load_time_promotion_and_guards(self):
        UTQConfig = utq_vllm.UTQConfig
        with patch.dict("os.environ", {"UTQ_VLLM_INT8_HC": "0", "UTQ_VLLM_INT8_GDN": "1"}):
            cfg = UTQConfig.from_config(_RAW)
        hc_keys = (_HC + "input_mix_weight_down.weight", _HC + "block_inject_weight.weight")
        other = (_GDN, torch.zeros((4, 64), dtype=torch.int8))
        stream = [other]
        expected = {}
        for key, shape in ((hc_keys[0], (8, 128)), (hc_keys[1], (4, 128))):
            w, s, ref = _weights(shape, False)
            stream.insert(0, (aux_scale_key_for_weight(key), s))
            stream.append((key, w))
            expected[key] = ref.bfloat16()
        promoted = dict(aux.int8_weights(cfg, stream, require_complete=True))
        self.assertEqual(set(promoted), {*expected, _GDN})
        for key, ref in expected.items():
            self.assertTrue(torch.equal(promoted[key], ref))
        # Idempotent passthrough through _make_weights_transform after raw-loader promotion
        again = dict(cfg._make_weights_transform()(list(promoted.items())))
        for key, ref in expected.items():
            self.assertTrue(torch.equal(again[key], ref))
        # Orphan scale, duplicate tensor, and missing pair at raw-loader boundary must fail closed
        with self.assertRaisesRegex(ValueError, "companion"):
            list(aux.int8_weights(cfg, stream[:-1], require_complete=True))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(aux.int8_weights(cfg, stream + [stream[-1]], require_complete=True))
        only_one = [item for item in stream if not item[0].startswith(_HC + "block_inject_weight")]
        with self.assertRaisesRegex(ValueError, "Missing declared promoted INT8"):
            list(aux.int8_weights(cfg, only_one, require_complete=True))
        # Full-manifest completeness check passes after promoted HC + GDN scales are consumed (P1 regression)
        hc_scales = [aux_scale_key_for_weight(k) for k in hc_keys]
        gdn_scale = aux_scale_key_for_weight(_GDN)
        wg, sg, rg = _weights((4, 64), False)
        raw_full = {
            **_RAW,
            "tensors": {"model.layers.0.self_attn.q_proj": {"kind": "dense", "bpw_x2": 8, "codebook_id": 2}},
            "passthrough_tensors": [_GDN, gdn_scale, *hc_keys, *hc_scales],
        }
        with patch.dict("os.environ", {"UTQ_VLLM_INT8_HC": "0", "UTQ_VLLM_INT8_GDN": "0"}):
            full_cfg, direct_cfg, bad_cfg = (UTQConfig.from_config(raw_full) for _ in range(3))
        full_stream = [
            *[x for x in stream if x[0] != _GDN], (_GDN, wg), (gdn_scale, sg),
            ("model.layers.0.self_attn.q_proj.trellis", torch.zeros(1, dtype=torch.uint8)),
        ]
        expected_all = {**expected, _GDN: rg.bfloat16()}
        raw_out = list(aux.int8_weights(full_cfg, full_stream, require_complete=True))
        final_out = dict(full_cfg._make_weights_transform()(raw_out))
        direct_out = dict(direct_cfg._make_weights_transform()(full_stream))
        for key, ref in expected_all.items():
            self.assertTrue(torch.equal(final_out[key], ref))
            self.assertTrue(torch.equal(direct_out[key], ref))
        # Missing scale in passthrough manifest still fails closed
        with self.assertRaisesRegex(ValueError, "companion"):
            list(bad_cfg._make_weights_transform()([x for x in full_stream if x[0] != hc_scales[0]]))
        # FP16 overflow during promotion fails closed (and model-local FP16 dtype is respected)
        w_ov = torch.full((4, 64), 127, dtype=torch.int8)
        s_ov = torch.full((4, 1), 516.0, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            aux.int8_dequant(w_ov, s_ov, torch.float16)
        # 3D INT8 weights are rejected (int8_gs64 is strictly 2D)
        with self.assertRaisesRegex(ValueError, "Invalid group-64"):
            aux.int8_dequant(
                torch.zeros((2, 4, 64), dtype=torch.int8),
                torch.ones((2, 4, 1), dtype=torch.float16),
                torch.bfloat16,
            )
        # Consistent draft vs target model detection and model-local FP16 dtype resolution
        from utq.vllm.hooks import _is_mtp_draft_model, _resolve_model_dtype

        fp16_mod = torch.nn.Linear(4, 4, dtype=torch.float16)
        self.assertEqual(_resolve_model_dtype(cfg, fp16_mod), torch.float16)
        self.assertFalse(_is_mtp_draft_model(fp16_mod))
        self.assertTrue(_is_mtp_draft_model(SimpleNamespace(is_draft_model=True)))
        self.assertTrue(_is_mtp_draft_model(type("Qwen4ExpMTP", (), {})()))
        self.assertFalse(_is_mtp_draft_model(type("CustomModelForCausalLM", (), {})()))

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_mtp_stream_and_skipped_head(self):
        UTQConfig = utq_vllm.UTQConfig
        cfg = UTQConfig.from_config(_RAW)
        other = ("lm_head.weight_scale", torch.ones(1))
        stream = [other]
        expected = {}
        for key, shape in ((_MTP, (3, 9, 128)), ("mtp.fc.weight", (11, 64))):
            weight, scales, ref = _weights(shape, True)
            stream.insert(0, (aux_scale_key_for_weight(key), scales))
            stream.append((key, weight))
            expected[key] = ref.bfloat16()
        self.assertEqual(list(aux.mtp_weights(cfg, stream, skip=True)), [other])
        loaded = dict(cfg._make_weights_transform()(stream))
        self.assertEqual(set(loaded), {*expected, other[0]})
        for name, ref in expected.items():
            self.assertTrue(torch.equal(loaded[name], ref))
        with self.assertRaisesRegex(ValueError, "companion"):
            list(aux.mtp_weights(cfg, stream[:-1]))
        # Missing entire declared MTP pair at raw draft-loader boundary must fail closed
        only_first = [item for item in stream if not item[0].startswith("mtp.fc")]
        with self.assertRaisesRegex(ValueError, "Missing declared NF4 MTP"):
            list(aux.mtp_weights(cfg, only_first, require_complete=True))
        # Raw float bypass at raw draft-loader boundary must fail closed
        with self.assertRaisesRegex(ValueError, "companion|Invalid"):
            list(aux.mtp_weights(cfg, [(_MTP, torch.zeros((3, 9, 128), dtype=torch.bfloat16))], require_complete=True))

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_ple_shard_loading(self):
        def load(param, data, checkpoint_start):
            param[checkpoint_start:checkpoint_start + len(data)].copy_(data)

        w, s, _ = _weights((7, 128), True)
        def _fresh():
            ly = SimpleNamespace(weight=torch.empty_like(w), weight_scale=torch.empty_like(s), org_vocab_size=7)
            ly.weight.weight_loader = ly.weight_scale.weight_loader = load
            return ly, SimpleNamespace(ngram_embedding=ly, split_ngram_parts=2)

        layer, module = _fresh()
        # Simulate multi-file vLLM AutoWeightsLoader streaming: metadata first, then shard 0, then shard 1.
        loaded = _load_ple(module, [("layer_multipliers", torch.zeros(1))], lambda _, it: set(dict(it)))
        self.assertEqual(loaded, {"layer_multipliers"})
        for idx, sl in enumerate((slice(0, 4), slice(4, 7))):
            chunk = [(f"ngram_embedding.shard_{idx}.weight", w[sl]),
                     (f"ngram_embedding.shard_{idx}.weight_scale", s[sl])]
            loaded |= _load_ple(module, chunk, lambda _, it: set(dict(it)))
        _validate_ple_coverage(layer)
        self.assertEqual(loaded, {"layer_multipliers", "ngram_embedding.weight", "ngram_embedding.weight_scale"})
        self.assertTrue(torch.equal(w, layer.weight))
        self.assertTrue(torch.equal(s, layer.weight_scale))
        # Duplicate/mixed layout rejected eagerly across calls
        with self.assertRaisesRegex(ValueError, "Duplicate|mixed"):
            _load_ple(module, [("ngram_embedding.weight_scale", s)], lambda _, it: set(dict(it)))
        # Invalid dtype/shape rejected eagerly and does NOT leave false coverage
        bad_layer, bad_mod = _fresh()
        with self.assertRaisesRegex(ValueError, "shard"):
            _load_ple(bad_mod, [("ngram_embedding.weight", s)], lambda _, it: set(dict(it)))
        self.assertFalse(bad_layer._utq_ple_state["seen_full"]["weight"])
        # Non-positive or mutated split_ngram_parts rejected eagerly
        _, zero_mod = _fresh()
        zero_mod.split_ngram_parts = 0
        with self.assertRaisesRegex(ValueError, "split_ngram_parts"):
            _load_ple(zero_mod, [], lambda _, it: set(dict(it)))
        mut_layer, mut_mod = _fresh()
        _load_ple(mut_mod, [("ngram_embedding.shard_0.weight", w[:4])], lambda _, it: set(dict(it)))
        mut_mod.split_ngram_parts = 4
        with self.assertRaisesRegex(ValueError, "split_ngram_parts"):
            _load_ple(mut_mod, [], lambda _, it: set(dict(it)))
        # Mixed full-weight + sharded-scale rejected eagerly
        _, mix_mod = _fresh()
        _load_ple(mix_mod, [("ngram_embedding.weight", w)], lambda _, it: set(dict(it)))
        with self.assertRaisesRegex(ValueError, "Duplicate|mixed"):
            _load_ple(mix_mod, [("ngram_embedding.shard_0.weight_scale", s[:4])], lambda _, it: set(dict(it)))
        # Incomplete shard coverage and absent table rejected at process_weights_after_loading boundary
        part_layer, part_mod = _fresh()
        _load_ple(part_mod, [("ngram_embedding.shard_0.weight", w[:4]),
                             ("ngram_embedding.shard_0.weight_scale", s[:4])], lambda _, it: set(dict(it)))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            _validate_ple_coverage(part_layer)
        empty_layer, empty_mod = _fresh()
        _load_ple(empty_mod, [("layer_multipliers", torch.zeros(1))], lambda _, it: set(dict(it)))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            _validate_ple_coverage(empty_layer)
        # Never-loaded layer also rejected
        never_layer, _ = _fresh()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            _validate_ple_coverage(never_layer)

    @unittest.skipUnless(HAS_VLLM and HAS_CUDA, "vLLM and CUDA required")
    def test_vllm_dispatch(self):
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEEmbeddingMethod

        with patch.dict("os.environ", {"UTQ_VLLM_INT8_GDN": "1"}):
            cfg = utq_vllm.UTQConfig.from_config(_RAW)
            method = cfg.get_quant_method(LinearBase.__new__(LinearBase), "model.layers.0.linear_attn.out_proj")
            self.assertIsInstance(method, utq_vllm.UTQInt8LinearMethod)
        cfg_def = utq_vllm.UTQConfig.from_config(_RAW)
        ple = Qwen4ExpPLEEmbeddingMethod.from_quant_config(cfg_def, "ngram_embedding", "nf4_gs64")
        self.assertEqual(type(ple).__name__, "UTQNF4PLEMethod")

    @unittest.skipUnless(HAS_VLLM and HAS_CUDA, "Qwen4 vLLM and CUDA required")
    def test_qwen4_methods_and_draft_loader(self):
        import vllm.distributed.parallel_state as ps
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
        from vllm.models.qwen4_exp.common import ngram_embedding as ng
        from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual, HyperConnectionConfig
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM
        from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP

        vc = VllmConfig()
        # Opt-out (UTQ_VLLM_INT8_HC=0): GatedResidual stays native dense BF16 (CuTe-DSL shortcuts preserved)
        with patch.dict("os.environ", {"UTQ_VLLM_INT8_HC": "0"}):
            vc.quant_config = cfg_def = utq_vllm.UTQConfig.from_config(_RAW)
        group = SimpleNamespace(world_size=1, rank_in_group=0)
        with (
            set_current_vllm_config(vc),
            patch.object(ps, "_TP", group),
            patch.object(ng, "get_etp_group", return_value=group),
            torch.device("cuda"),
            torch.inference_mode(),
        ):
            hc_def = GatedResidual(HyperConnectionConfig(hc_lowrank=64), prefix=_HC[:-1])
            self.assertNotIsInstance(
                hc_def.input_mix_weight_down_block_inject.quant_method, utq_vllm.UTQInt8LinearMethod
            )

        # Default (UTQ_VLLM_INT8_HC=1): GatedResidual stays packed in UTQInt8LinearMethod (fused CUDA kernels)
        with patch.dict("os.environ", {}, clear=False):
            vc.quant_config = cfg = utq_vllm.UTQConfig.from_config(_RAW)
        with (
            set_current_vllm_config(vc),
            patch.object(ps, "_TP", group),
            patch.object(ng, "get_etp_group", return_value=group),
            torch.device("cuda"),
            torch.inference_mode(),
        ):
            hc = GatedResidual(HyperConnectionConfig(hc_lowrank=64), prefix=_HC[:-1])
            down = hc.input_mix_weight_down_block_inject
            self.assertIsInstance(down.quant_method, utq_vllm.UTQInt8LinearMethod)
            w, s, ref = _weights((68, 256), False)
            for idx, sl in enumerate((slice(0, 64), slice(64, 68))):
                down.weight.weight_loader(down.weight, w[sl], idx)
                down.weight_scale.weight_loader(down.weight_scale, s[sl], idx)
            x = torch.ones((1, 256), dtype=torch.bfloat16)
            torch.testing.assert_close(down(x)[0, :68].cpu(), ref.sum(1).bfloat16())

            w, s, ref = _weights((64, 128), True)
            ids = torch.tensor([[3, 1, 5]])
            for cls in (ng.Qwen4ExpPLEDeviceEmbedding, ng.Qwen4ExpPLEPinnedHostEmbedding):
                method = ng.Qwen4ExpPLEEmbeddingMethod.from_quant_config(cfg, "ple", "nf4_gs64")
                layer = cls(64, 128, params_dtype=torch.bfloat16, padding_size=64, prefix="ple",
                            embedding_method=method, num_ngram_heads=3, max_total_tokens=8)
                for param, data in ((layer.weight, w), (layer.weight_scale, s)):
                    param.weight_loader(param, data, checkpoint_start=0)
                if layer.supports_prefetch:
                    layer.start_prefetch(ids)
                    result = layer.finalize_prefetch(1)
                else:
                    result = layer(ids)
                self.assertTrue(torch.equal(result.view(3, 128).cpu(), ref[[3, 1, 5]].bfloat16()))

            w, s, ref = _weights((3, 9, 128), True)
            w2, s2, ref2 = _weights((11, 64), True)
            source = [
                (_MTP, w), (aux_scale_key_for_weight(_MTP), s),
                ("mtp.fc.weight", w2), ("mtp.fc.weight_scale", s2),
            ]
            loader = SimpleNamespace(_get_weights_iterator=lambda _: iter(source))
            meta = SimpleNamespace(model="fixture", revision=None)
            target = Qwen4ExpForCausalLM.__new__(Qwen4ExpForCausalLM)
            draft = Qwen4ExpMTP.__new__(Qwen4ExpMTP)
            self.assertEqual(list(DefaultModelLoader.get_all_weights(loader, meta, target)), [])
            loaded = dict(DefaultModelLoader.get_all_weights(loader, meta, draft))
            self.assertEqual(set(loaded), {_MTP, "mtp.fc.weight"})
            self.assertTrue(torch.equal(loaded[_MTP], ref.bfloat16()))
            self.assertTrue(torch.equal(loaded["mtp.fc.weight"], ref2.bfloat16()))
            # Opt-out cfg_def (HC=0) promotes HC + GDN pairs at raw target-loader boundary and skips MTP
            vc.quant_config = cfg_def
            wh1, sh1, rh1 = _weights((64, 256), False)
            wh2, sh2, rh2 = _weights((4, 256), False)
            wg, sg, rg = _weights((8, 128), False)
            hc_src = source + [
                (_GDN, wg), (aux_scale_key_for_weight(_GDN), sg),
                (_HC + "input_mix_weight_down.weight", wh1), (_HC + "input_mix_weight_down.weight_scale", sh1),
                (_HC + "block_inject_weight.weight", wh2), (_HC + "block_inject_weight.weight_scale", sh2),
            ]
            loader_hc = SimpleNamespace(_get_weights_iterator=lambda _: iter(hc_src))
            tgt_loaded = dict(DefaultModelLoader.get_all_weights(loader_hc, meta, target))
            self.assertEqual(
                set(tgt_loaded), {_GDN, _HC + "input_mix_weight_down.weight", _HC + "block_inject_weight.weight"}
            )
            self.assertTrue(torch.equal(tgt_loaded[_GDN], rg.bfloat16()))
            self.assertTrue(torch.equal(tgt_loaded[_HC + "input_mix_weight_down.weight"], rh1.bfloat16()))
            self.assertTrue(torch.equal(tgt_loaded[_HC + "block_inject_weight.weight"], rh2.bfloat16()))


@unittest.skipUnless(HAS_CUDA, "CUDA required")
class TestAuxCuda(unittest.TestCase):
    def test_cuda_linear(self):
        for dtype in (torch.bfloat16, torch.float16):
            method = utq_vllm.UTQInt8LinearMethod()
            layer = torch.nn.Module()
            with torch.device("cuda"):
                method.create_weights(layer, 192, [13], 192, 13, dtype)
            w, s, ref = _weights((13, 192), False)
            layer.weight.copy_(w)
            layer.weight_scale.copy_(s)
            for m in (0, 1, 2, 7, 32):
                x = torch.randn(m, 192, device="cuda", dtype=dtype)
                out = method.apply(layer, x)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(tuple(out.shape), (m, 13))
                if m:
                    expected = (x.cpu().float() @ ref.T).to(dtype)
                    torch.testing.assert_close(out.cpu(), expected, atol=0.001, rtol=0.008)
            # Misaligned x pointer (data_ptr % 16 != 0) falls back cleanly to 2-byte generic kernel
            x_buf = torch.randn(196, device="cuda", dtype=dtype)
            x_mis = x_buf[1:193].view(1, 192)
            out_mis = method.apply(layer, x_mis)
            torch.testing.assert_close(out_mis.cpu(), (x_mis.cpu().float() @ ref.T).to(dtype), atol=0.001, rtol=0.008)
            # Prefill threshold (m=33, 3D (2, 17, 192), m=64) vs independent FP32 reference
            atol_p, rtol_p = (0.001, 0.008) if dtype == torch.float16 else (0.15, 0.025)
            for shape in ((33, 192), (2, 17, 192), (64, 192)):
                x_pre = torch.randn(*shape, device="cuda", dtype=dtype)
                out_pre = method.apply(layer, x_pre)
                self.assertEqual(out_pre.dtype, dtype)
                self.assertEqual(tuple(out_pre.shape), (*shape[:-1], 13))
                expected_pre = (x_pre.cpu().float() @ ref.T).to(dtype)
                torch.testing.assert_close(out_pre.cpu(), expected_pre, atol=atol_p, rtol=rtol_p)
            # Prefill CUDA Graph capture + replay (m=33 > 32)
            x_g = torch.randn(33, 192, device="cuda", dtype=dtype)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                method.apply(layer, x_g)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                y_g = method.apply(layer, x_g)
            x_g.normal_()
            g.replay()
            torch.testing.assert_close(y_g.cpu(), (x_g.cpu().float() @ ref.T).to(dtype), atol=atol_p, rtol=rtol_p)
        # FP16 prefill overflow regression: 127 * 516 = 65532 (> 65504 FP16 max), * 0.5 = 32766 (finite)
        w_ov = torch.zeros((4, 64), dtype=torch.int8, device="cuda")
        w_ov[:, 0] = 127
        s_ov = torch.full((4, 1), 516.0, dtype=torch.float16, device="cuda")
        x_ov = torch.zeros((33, 64), dtype=torch.float16, device="cuda")
        x_ov[:, 0] = 0.5
        y_ov = aux.int8_linear(x_ov, w_ov, s_ov)
        self.assertTrue(torch.isfinite(y_ov).all().item())
        torch.testing.assert_close(y_ov.cpu(), torch.full((33, 4), 32766.0, dtype=torch.float16), atol=16.0, rtol=1e-3)

    def test_nf4_gather_experts_and_graph(self):
        w, s, ref = _weights((3, 13, 128), True)
        wp, sp = w[0].pin_memory(), s[0].pin_memory()
        wc, sc = w.cuda(), s.cuda()
        wi, si, refi = _weights((17, 128), False)
        wi, si = wi.cuda(), si.cuda()
        ids = torch.tensor([[5, 7, 5], [14, 16, 4]], device="cuda")
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn(1, 128, device="cuda", dtype=dtype)

            def run():
                return (
                    aux.nf4_gather(wp, sp, ids, dtype, 4), aux.nf4_gather(wc[0], sc[0], ids - 4, dtype),
                    aux.nf4_dequant(wc, sc, dtype), aux.nf4_dequant(wc[1], sc[1], dtype),
                    aux.nf4_linear(x, wc, sc, 1), aux.nf4_linear(x, wc[1], sc[1]), aux.int8_linear(x, wi, si),
                )

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = run()
            for _ in range(2):
                x.normal_()
                ids.copy_(ids.flip(1))
                graph.replay()
                host, device, stack, matrix, expert, linear, i8 = result
                expected = ref[0][ids.cpu() - 4].to(dtype)
                self.assertTrue(torch.equal(host.cpu(), expected))
                self.assertTrue(torch.equal(device.cpu(), expected))
                self.assertTrue(torch.equal(stack.cpu(), ref.to(dtype)))
                self.assertTrue(torch.equal(matrix.cpu(), ref[1].to(dtype)))
                self.assertTrue(torch.equal(expert, linear))
                for actual, weights in ((expert, ref[1]), (i8, refi)):
                    expected = (x.cpu().float() @ weights.T).to(dtype)
                    torch.testing.assert_close(actual.cpu(), expected, atol=0.001, rtol=0.008)
        ids.fill_(-1)
        self.assertFalse(aux.nf4_gather(wp, sp, ids, torch.bfloat16).any())

    def test_two_pairs_vs_multi_launch(self):
        from test_utq_per_expert_packer import _make_uniform_moe_shard, pack_per_expert_moe_shard

        from utq._core.cuda_ops import UtqCudaRuntime

        runtimes = [UtqCudaRuntime() for _ in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            sources = {r: Path(tmp) / f"src{r}.safetensors" for r in (4, 5, 10)}
            for rate, path in sources.items():
                _make_uniform_moe_shard(path, rate_x2=rate, e_dim=8, h_dim=1024, i_dim=512, fill_byte=rate)
            for fallback in (False, True):
                for i in range(2):
                    # An unrouted last expert selects the old multi-launch path.
                    rates = [5, 10] * 4
                    if i:
                        rates[-1] = 4
                    up = rates.copy()
                    if fallback:
                        up[0], up[1] = up[1], up[0]
                    layer = 2 * int(fallback) + i
                    shard = Path(tmp) / f"layer{layer}.safetensors"
                    pack_per_expert_moe_shard(sources, dict(gate=rates, up=up, down=rates), shard)
                    runtimes[layer].load_moe_shard(0, shard)
                for m in (1, 4):
                    x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
                    ids = torch.tensor([0, 1, 2, 5, -1], device="cuda", dtype=torch.int32).repeat(m, 1)
                    scores = torch.rand(m, 5, device="cuda")
                    results = []
                    for idx in (layer - 1, layer):
                        y = torch.empty_like(x, dtype=torch.float32)
                        runtimes[idx].moe_forward_dev_bf16(
                            torch.cuda.current_stream().cuda_stream, 0, x.data_ptr(), ids.data_ptr(),
                            scores.data_ptr(), m, 5, 0, 0, 0., 0., y.data_ptr(),
                        )
                        results.append(y)
                    self.assertTrue(torch.equal(*results))


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestHCHooks(unittest.TestCase):
    def test_fake_outputs(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        aux.ensure_aux_ops()
        with FakeTensorMode():
            for dtype in (torch.float16, torch.bfloat16):
                x = torch.empty(7, 8192, dtype=dtype)
                w = torch.empty(272, 8192, dtype=torch.int8)
                s = torch.empty(272, 128, dtype=torch.float16)
                for combine in (False, True):
                    low, inj = torch.ops.utq.hc_down_silu_int8(x, w, s, 256, 4, combine)
                    self.assertEqual((low.shape, low.dtype), ((7, 256), dtype))
                    if combine:
                        self.assertEqual((inj.shape, inj.dtype), ((7, 4), dtype))
                    else:
                        self.assertIsNone(inj)
                    up = torch.empty(8192, 256, dtype=torch.int8)
                    scales = torch.empty(8192, 4, dtype=torch.float16)
                    y = torch.ops.utq.hc_up_gate_mix_int8(low, x, up, scales, 4)
                    self.assertEqual((y.shape, y.dtype), ((7, 2048), dtype))

    def test_hc_transaction_and_fallbacks(self):
        from utq.vllm import hooks

        class Linear:
            quant_method = utq_vllm.UTQInt8LinearMethod()
            weight = SimpleNamespace(dtype=torch.int8)
            weight_scale = None

        class Merged(Linear):
            pass

        class LoRA:
            quant_method = Linear.quant_method
            weight = Linear.weight

        class Residual:
            use_combine, hc_lowrank, hc_count = True, 256, 4

            def __init__(self):
                self.input_mix_weight_up = Linear()
                self.input_mix_weight_down_block_inject = Merged()
                self.input_mix_weight_down = Linear()

            def _down_and_inject(self, xn):
                return "down"

            def _up_gate_mix(self, lowrank, xn):
                return "up"

        class Fail(type):
            def __setattr__(cls, name, value):
                raise RuntimeError("later hook failed")

        class Later(metaclass=Fail):
            pass

        modules = {
            "vllm.config": SimpleNamespace(get_current_vllm_config_or_none=lambda: None),
            "vllm.model_executor.layers.linear": SimpleNamespace(
                ReplicatedLinear=Linear, MergedColumnParallelLinear=Merged,
            ),
            "vllm.models.qwen4_exp.nvidia.hyperconnection": SimpleNamespace(GatedResidual=Residual),
        }
        cfg = SimpleNamespace(
            use_int8_hc=True, int8_gs64_tensors=set(_RAW["int8_gs64_tensors"]), ple_embedding_dtype=None,
        )
        names = ("__init__", "_down_and_inject", "_up_gate_mix")
        originals = [getattr(Residual, key) for key in names]
        with (
            patch.dict("sys.modules", modules),
            patch.object(hooks, "_prepare_utq_embedding_hook", return_value=None) as embed,
            patch.object(hooks, "_prepare_utq_lm_head_hook", return_value=None),
            patch.object(hooks, "_prepare_utq_overlay_loader_hook", return_value=None),
        ):
            embed.return_value = (Later, Later.__init__, lambda self: None)
            with self.assertRaisesRegex(RuntimeError, "later hook failed"):
                hooks._ensure_utq_runtime_hooks(type(cfg), cfg)
            self.assertEqual(originals, [getattr(Residual, key) for key in names])
            embed.return_value = None
            hooks._ensure_utq_runtime_hooks(type(cfg), cfg)
            for key, old in zip(names, originals):
                self.assertIsNot(getattr(Residual, key), old)
            aux.ensure_aux_ops()
            with (
                patch.object(torch.ops.utq, "hc_down_silu_int8", return_value="fused down"),
                patch.object(torch.ops.utq, "hc_up_gate_mix_int8", return_value="fused up"),
            ):
                for combine in (False, True):
                    hc = Residual()
                    hc.use_combine = combine
                    for m in (0, 1, 8, 32, 33):
                        x = SimpleNamespace(shape=(m, 8192), ndim=2, dtype=torch.bfloat16, is_cuda=True)
                        low = SimpleNamespace(shape=(m, 256), ndim=2, dtype=torch.bfloat16, is_cuda=True)
                        prefix = "fused " if 1 <= m <= 32 else ""
                        self.assertEqual(hc._down_and_inject(x), prefix + "down")
                        self.assertEqual(hc._up_gate_mix(low, x), prefix + "up")
                    hc.input_mix_weight_up = hc.input_mix_weight_down_block_inject = hc.input_mix_weight_down = LoRA()
                    x.shape, low.shape = (1, 8192), (1, 256)
                    self.assertEqual(hc._down_and_inject(x), "down")
                    self.assertEqual(hc._up_gate_mix(low, x), "up")


@unittest.skipUnless(HAS_CUDA, "CUDA required")
class TestHCCuda(unittest.TestCase):
    def setUp(self):
        aux.ensure_aux_ops()

    def _graph(self, run, x):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        for _ in range(2):
            x.normal_()
            graph.replay()
            torch.testing.assert_close(captured, run(), atol=0, rtol=0)

    def test_hc_fp32_and_batch_invariance(self):
        rng = torch.Generator().manual_seed(42)

        def upload(tensor, misaligned):
            if not misaligned:
                return tensor.cuda()
            buf = torch.empty(tensor.numel() + 1, device="cuda", dtype=tensor.dtype)
            return buf[1:].view_as(tensor).copy_(tensor)

        def weights(n, k):
            w = torch.randint(-127, 128, (n, k), generator=rng, dtype=torch.int8)
            s = (torch.rand(n, k // 64, generator=rng) * (0.02 / k**0.5)).half()
            return w, s, w.float() * s.float().repeat_interleave(64, dim=1)

        for dtype in (torch.bfloat16, torch.float16):
            for dim, rank, hc, pad in (
                (2048, 256, 4, 12), (64, 192, 1, 0), (64, 1024, 3, 0), (64, 1088, 5, 0),
            ):
                width = hc * dim
                w, s, down = weights(rank + hc + pad, width)
                u, v, up = weights(width, rank)
                x = torch.randn(32, width, generator=rng).to(dtype)
                raw = x.float() @ down.T
                low = torch.nn.functional.silu(raw[:, :rank].to(dtype).float() / hc).to(dtype)
                inj = raw[:, rank:rank + hc].to(dtype)
                # Check up independently of the down reduction. The eager gate
                # crosses the activation precision boundary before sigmoid.
                features = torch.randn(32, rank, generator=rng).to(dtype)
                gate = (features.float() @ up.T).to(dtype).float()
                ref = (gate.sigmoid() * x.float()).view(32, hc, dim).mean(1).to(dtype)
                for offset in (False, True):
                    wd, sd, wu, su, xn, f = (upload(t, offset) for t in (w, s, u, v, x, features))
                    for combine in (True, False):
                        rows = len(w) if combine else rank

                        def run(m):
                            y, z = torch.ops.utq.hc_down_silu_int8(xn[:m], wd[:rows], sd[:rows], rank, hc, combine)
                            mixed = torch.ops.utq.hc_up_gate_mix_int8(f[:m], xn[:m], wu, su, hc)
                            return y, z, mixed

                        full = run(32)
                        for m in range(33):
                            with self.subTest(dtype=dtype, hc=hc, m=m, offset=offset, combine=combine):
                                actual = run(m)
                                refs = (low, inj if combine else None, ref)
                                for result, expected, all_tokens in zip(actual, refs, full):
                                    if expected is None:
                                        self.assertIsNone(result)
                                        continue
                                    bits = result.view(torch.int16)
                                    self.assertTrue(torch.equal(bits, all_tokens[:m].view(torch.int16)))
                                    torch.testing.assert_close(
                                        result.cpu(), expected[:m], rtol=1.1 * torch.finfo(dtype).eps, atol=0.0001,
                                    )
                        if dim == 2048 and not offset:
                            # Rotate every token into another lane and across tile boundaries.
                            xn.copy_(x.roll(1, 0))
                            f.copy_(features.roll(1, 0))
                            for result, original in zip(run(32), full):
                                if original is not None:
                                    expected_bits = original.roll(1, 0).view(torch.int16)
                                    self.assertTrue(torch.equal(result.view(torch.int16), expected_bits))
                            f.copy_(features)
                            self._graph(lambda: run(7), xn)
                            xn.copy_(x)

    def test_down_rounding_before_silu(self):
        # Match vLLM's eager Linear -> hc_silu rounding boundary:
        # v = 1 + eps/2 rounds to even (1.0) in BF16/FP16 before dividing by hc=4.
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.zeros(1, 64, device="cuda", dtype=dtype)
            x[0, 0] = 1
            x[0, 1] = torch.finfo(dtype).eps / 2
            w = torch.zeros(5, 64, device="cuda", dtype=torch.int8)
            w[0, 0] = 1
            w[0, 1] = 1
            scales = torch.ones(5, 1, device="cuda", dtype=torch.float16)
            low, inj = torch.ops.utq.hc_down_silu_int8(x, w, scales, 1, 4, True)
            expected = torch.nn.functional.silu(torch.tensor([[1.0]], dtype=torch.float32) / 4.0).to(dtype)
            self.assertTrue(torch.equal(low.cpu().view(torch.int16), expected.view(torch.int16)))
            self.assertTrue(torch.equal(inj.cpu(), torch.zeros(1, 4, dtype=dtype)))

    def test_gate_rounding_before_sigmoid(self):
        # The first stream's dot is halfway between 1 and the next value
        # in the activation dtype. Rounding to even makes both gates equal.
        for dtype in (torch.bfloat16, torch.float16):
            low = torch.zeros(1, 64, device="cuda", dtype=dtype)
            low[0, 0] = 1
            low[0, 1] = torch.finfo(dtype).eps / 2
            w = torch.zeros(6, 64, device="cuda", dtype=torch.int8)
            w[:, 0] = 1
            w[:3, 1] = 1
            scales = torch.ones(6, 1, device="cuda", dtype=torch.float16)
            x = torch.ones(1, 6, device="cuda", dtype=dtype)
            x[:, 3:] = -1
            y = torch.ops.utq.hc_up_gate_mix_int8(low, x, w, scales, 2)
            self.assertTrue(torch.equal(y, torch.zeros_like(y)))

    def test_hc_validation(self):
        x = torch.empty(1, 256, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(64, 256, device="cuda", dtype=torch.int8)
        scales = torch.empty(64, 4, device="cuda", dtype=torch.float16)
        for rank, hc in ((0, 4), (64, 4), (1, 0)):
            with self.assertRaises(ValueError):
                torch.ops.utq.hc_down_silu_int8(x, w, scales, rank, hc, True)
        for streams, hc in ((x, 4), (x[:, :64], 3), (x[:, :64].half(), 4)):
            with self.assertRaises(ValueError):
                torch.ops.utq.hc_up_gate_mix_int8(x, streams, w, scales, hc)
        with self.assertRaises(ValueError):
            torch.ops.utq.hc_down_silu_int8(x, w, scales[:, :3], 32, 4, True)

    @unittest.skipUnless(HAS_VLLM, "Qwen4 vLLM required")
    def test_hc_vllm_graph_and_dynamic_compile(self):
        import vllm.distributed.parallel_state as ps
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual, HyperConnectionConfig

        vc = VllmConfig()
        mixer = "model.language_model.hyper_connection_mixer."
        keys = [*_RAW["int8_gs64_tensors"], _HC + "input_mix_weight_up.weight"]
        keys += [mixer + name + ".weight" for name in ("input_mix_weight_down", "input_mix_weight_up")]
        with patch.dict("os.environ", {"UTQ_VLLM_INT8_HC": "1"}):
            vc.quant_config = utq_vllm.UTQConfig.from_config({"int8_gs64_tensors": keys})
        with (
            set_current_vllm_config(vc),
            patch.object(ps, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)),
            torch.device("cuda"),
            torch.inference_mode(),
        ):
            config = HyperConnectionConfig(hc_lowrank=256, hidden_size=2048, hc_per_branch_norm=True)
            for combine, prefix in ((True, _HC), (False, mixer)):
                hc = GatedResidual(config, use_combine=combine, prefix=prefix[:-1])
                down = hc.input_mix_weight_down_block_inject if combine else hc.input_mix_weight_down
                for layer in (down, hc.input_mix_weight_up):
                    self.assertIsInstance(layer.quant_method, utq_vllm.UTQInt8LinearMethod)
                    layer.weight.random_(-127, 128)
                    layer.weight_scale.fill_(0.00015)
                x = torch.randn(33, 8192, dtype=torch.bfloat16)

                def run():
                    state, block, injection = hc.mix(x[:8])
                    return block, injection, hc.combine_and_mix(state, block, injection)

                self._graph(run, x)

                def fused(xn):
                    low, inj = hc._down_and_inject(xn)
                    return low, inj, hc._up_gate_mix(low, xn)

                graphs = []

                def backend(gm, inputs):
                    graphs.append(str(gm.graph))
                    return gm.forward

                compiled = torch.compile(fused, fullgraph=True, dynamic=True, backend=backend)
                for m in (33, 8, 2):
                    torch.testing.assert_close(compiled(x[:m]), fused(x[:m]), atol=0, rtol=0)
                self.assertEqual(len(graphs), 1)
                for name in ("hc_down_silu_int8", "hc_up_gate_mix_int8"):
                    self.assertIn(name, graphs[0])
