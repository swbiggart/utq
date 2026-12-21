# SPDX-License-Identifier: Apache-2.0
"""Unit tests for UTQ hybrid Dense+MoE serving plugins (`vllm_plugin` and `mlx_plugin`)."""
from __future__ import annotations

import array
import contextlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MLX = importlib.util.find_spec("mlx") is not None
HAS_MLX_VLM = importlib.util.find_spec("mlx_vlm") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


def _make_fake_vllm_modules() -> tuple[dict[str, types.ModuleType], dict[str, Any]]:
    """Build in-memory vLLM stubs reproducing `ParallelLMHead.__init__` quant_config writeback."""
    mod_names = (
        "vllm", "vllm.config", "vllm.model_executor", "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear", "vllm.model_executor.layers.vocab_parallel_embedding",
        "vllm.model_executor.layers.fused_moe", "vllm.model_executor.layers.fused_moe.layer",
        "vllm.model_executor.layers.quantization", "vllm.model_executor.layers.quantization.base_config",
        "vllm.model_executor.model_loader", "vllm.model_executor.model_loader.default_loader",
        "vllm.model_executor.models", "vllm.model_executor.models.utils",
    )
    mods = {n: types.ModuleType(n) for n in mod_names}
    for n, m in mods.items():
        if "." in n:
            parent, leaf = n.rsplit(".", 1)
            setattr(mods[parent], leaf, m)

    active_vcfg: dict[str, Any] = {"vcfg": None}
    mods["vllm.config"].get_current_vllm_config_or_none = lambda: active_vcfg["vcfg"]  # type: ignore[attr-defined]

    class WeightsMapper:
        def __init__(self, weights_transforms: list[Any] | None = None, orig_to_new_suffix: Any = None) -> None:
            self.weights_transforms = list(weights_transforms or [])
            self.orig_to_new_suffix = orig_to_new_suffix or {}

        def __or__(self, other: "WeightsMapper") -> "WeightsMapper":
            return WeightsMapper(self.weights_transforms + other.weights_transforms, {**self.orig_to_new_suffix, **other.orig_to_new_suffix})

    class QuantizationConfig:
        def __init__(self) -> None:
            self.packed_modules_mapping: dict[str, list[str]] = {}

        def get_checkpoint_weight_mapper(self) -> Any:
            return WeightsMapper()

    class QuantizeMethodBase:
        pass

    class LinearMethodBase(QuantizeMethodBase):
        pass

    class UnquantizedLinearMethod(LinearMethodBase):
        pass

    class LinearBase:
        def __init__(self, prefix: str = "") -> None:
            self.prefix, self.tp_size = prefix, 1

        def register_buffer(self, name: str, tensor: Any, persistent: bool = True) -> None:
            del persistent
            setattr(self, name, tensor)

    class UnquantizedEmbeddingMethod(QuantizeMethodBase):
        pass

    class VocabParallelEmbedding:
        def __init__(self, num_embeddings: int, embedding_dim: int, params_dtype: Any = None, org_num_embeddings: int | None = None, padding_size: int = 64, quant_config: Any = None, prefix: str = "") -> None:
            del padding_size
            self.num_embeddings = int(num_embeddings)
            self.org_vocab_size = int(org_num_embeddings or num_embeddings)
            self.embedding_dim = int(embedding_dim)
            self.params_dtype, self.quant_config, self.prefix, self.tp_size = params_dtype, quant_config, prefix, 1
            self.quant_method = quant_config.get_quant_method(self, prefix) if quant_config is not None else UnquantizedEmbeddingMethod()

        def register_buffer(self, name: str, tensor: Any, persistent: bool = True) -> None:
            del persistent
            setattr(self, name, tensor)

    class ParallelLMHead(VocabParallelEmbedding):
        def __init__(self, num_embeddings: int, embedding_dim: int, bias: bool = False, params_dtype: Any = None, org_num_embeddings: int | None = None, padding_size: int = 64, quant_config: Any = None, prefix: str = "") -> None:
            super().__init__(num_embeddings, embedding_dim, params_dtype=params_dtype, org_num_embeddings=org_num_embeddings, padding_size=padding_size, quant_config=quant_config, prefix=prefix)
            # Mirrors real vLLM ParallelLMHead.__init__ overwriting self.quant_config after super().__init__.
            self.bias_enabled, self.quant_config = bias, quant_config

    class FusedMoEMethodBase(QuantizeMethodBase):
        pass

    class UnquantizedFusedMoEMethod(FusedMoEMethodBase):
        def __init__(self, moe_config: Any = None) -> None:
            self.moe_config = moe_config

    class FusedMoE:
        def __init__(self, prefix: str = "") -> None:
            self.prefix, self.tp_size, self.ep_size = prefix, 1, 1
            self.moe_config = types.SimpleNamespace(tp_rank=0, tp_size=1, ep_size=1)

    class DefaultModelLoader:
        def get_all_weights(self, model_config: Any, model: Any) -> Any:
            del model_config
            return iter(getattr(model, "_raw_weights", ()))

    bindings = {
        "vllm.model_executor.layers.quantization.base_config": {"QuantizationConfig": QuantizationConfig, "QuantizeMethodBase": QuantizeMethodBase},
        "vllm.model_executor.layers.linear": {"LinearBase": LinearBase, "LinearMethodBase": LinearMethodBase, "UnquantizedLinearMethod": UnquantizedLinearMethod},
        "vllm.model_executor.layers.vocab_parallel_embedding": {"VocabParallelEmbedding": VocabParallelEmbedding, "ParallelLMHead": ParallelLMHead, "UnquantizedEmbeddingMethod": UnquantizedEmbeddingMethod},
        "vllm.model_executor.layers.fused_moe": {"FusedMoE": FusedMoE, "FusedMoEMethodBase": FusedMoEMethodBase, "UnquantizedFusedMoEMethod": UnquantizedFusedMoEMethod},
        "vllm.model_executor.layers.fused_moe.layer": {"FusedMoE": FusedMoE, "FusedMoEMethodBase": FusedMoEMethodBase, "UnquantizedFusedMoEMethod": UnquantizedFusedMoEMethod},
        "vllm.model_executor.model_loader.default_loader": {"DefaultModelLoader": DefaultModelLoader},
        "vllm.model_executor.models.utils": {"WeightsMapper": WeightsMapper},
    }
    for m_key, attrs in bindings.items():
        for k, v in attrs.items():
            setattr(mods[m_key], k, v)
    ns = {
        "active_vcfg": active_vcfg, "LinearBase": LinearBase, "UnquantizedLinearMethod": UnquantizedLinearMethod,
        "VocabParallelEmbedding": VocabParallelEmbedding, "ParallelLMHead": ParallelLMHead,
        "UnquantizedEmbeddingMethod": UnquantizedEmbeddingMethod, "FusedMoE": FusedMoE,
        "DefaultModelLoader": DefaultModelLoader, "QuantizationConfig": QuantizationConfig,
        "QuantizeMethodBase": QuantizeMethodBase, "LinearMethodBase": LinearMethodBase, "FusedMoEMethodBase": FusedMoEMethodBase,
    }
    return mods, ns


@contextlib.contextmanager
def _isolated_fake_vllm() -> Any:
    """Install isolated fake `vllm` modules and rebuild `utq.vllm` classes cleanly."""
    import utq.vllm as vp
    from utq.vllm.hooks import _build_classes_unlocked

    mods, ns = _make_fake_vllm_modules()
    saved_built, saved_reg = vp._CLASSES_BUILT, vp._REGISTERED
    names = ("UTQConfig", "UTQLinearMethod", "UTQEmbeddingMethod", "UTQMoEMethod")
    saved_attrs = {k: vp.__dict__[k] for k in names if k in vp.__dict__}
    with mock.patch.dict(sys.modules, mods, clear=False):
        try:
            cfg_cls, lin_cls, emb_cls, moe_cls = _build_classes_unlocked(
                vp, vllm_linear_base=ns["LinearMethodBase"], vllm_quant_base=ns["QuantizationConfig"],
                vllm_quant_method_base=ns["QuantizeMethodBase"], vllm_moe_base_cls=ns["FusedMoEMethodBase"], has_vllm_bases=True,
            )
            ns.update(UTQConfig=cfg_cls, UTQLinearMethod=lin_cls, UTQEmbeddingMethod=emb_cls, UTQMoEMethod=moe_cls)
            yield ns
        finally:
            vp._CLASSES_BUILT, vp._REGISTERED = saved_built, saved_reg
            for k in names:
                if k in saved_attrs:
                    vp.__dict__[k] = saved_attrs[k]
                else:
                    vp.__dict__.pop(k, None)


def _write_qwen4_hybrid_fixture(root: pathlib.Path, *, packaging_mode: str) -> pathlib.Path:
    """Create a synthetic Qwen4-style hybrid Dense+MoE+lm_head UTQ checkpoint (`complete` or `overlay`)."""
    from utq.pack import UTQ_BIT_ORDER, UTQ_MUL_CONST, TensorWriteSpec, base_manifest_sha256, finalize_utq_dir, write_aligned_safetensors_streaming

    base_dir = root / f"base_{packaging_mode}"
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    cfg_json = json.dumps({"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text", "hidden_size": 128, "num_hidden_layers": 2, "tie_word_embeddings": False}})
    (base_dir / "config.json").write_text(cfg_json, encoding="utf-8")

    l0, l1 = "model.language_model.layers.0", "model.language_model.layers.1"

    def bf16(name: str, shape: list[int]) -> TensorWriteSpec:
        return TensorWriteSpec(name, "BF16", shape, b"\x00" * (2 * math.prod(shape)))

    base_specs = [
        bf16("model.language_model.embed_tokens.weight", [64, 128]),
        bf16("lm_head.weight", [64, 128]),
        bf16("model.language_model.norm.weight", [128]),
        bf16(f"{l0}.linear_attn.in_proj_qkv.weight", [64, 128]),
        bf16(f"{l0}.linear_attn.in_proj_z.weight", [32, 128]),
        bf16(f"{l0}.linear_attn.in_proj_b.weight", [16, 128]),
        bf16(f"{l0}.linear_attn.in_proj_a.weight", [16, 128]),
        bf16(f"{l0}.linear_attn.out_proj.weight", [128, 128]),
        bf16(f"{l1}.self_attn.q_proj.weight", [64, 128]),
        bf16(f"{l1}.self_attn.k_proj.weight", [32, 128]),
        bf16(f"{l1}.self_attn.v_proj.weight", [32, 128]),
        bf16(f"{l1}.self_attn.o_proj.weight", [128, 128]),
    ]
    for lp in (l0, l1):
        base_specs.extend([
            bf16(f"{lp}.mlp.shared_expert.gate_proj.weight", [32, 128]),
            bf16(f"{lp}.mlp.shared_expert.up_proj.weight", [32, 128]),
            bf16(f"{lp}.mlp.shared_expert.down_proj.weight", [128, 128]),
            bf16(f"{lp}.mlp.gate.weight", [2, 128]),
            bf16(f"{lp}.mlp.shared_expert_gate.weight", [1, 128]),
            bf16(f"{lp}.mlp.experts.gate_up_proj", [2, 64, 128]),
            bf16(f"{lp}.mlp.experts.down_proj", [2, 128, 32]),
        ])
    write_aligned_safetensors_streaming(base_dir / "model.safetensors", base_specs)

    utq_dir = root / f"utq_{packaging_mode}"
    utq_dir.mkdir(parents=True, exist_ok=True)
    su_128 = array.array("I", [0x55AA55AA] * 4).tobytes()

    def _add_dense(out: list[TensorWriteSpec], aliases: dict[str, str], pfx: str, rows: int, alias: str | None) -> None:
        n_rt = rows // 32
        out.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [n_rt, 16, 32], array.array("I", [0x11223344] * (n_rt * 16 * 32)).tobytes()))
        out.append(TensorWriteSpec(f"{pfx}.scales", "F32", [rows], array.array("f", [0.1] * rows).tobytes()))
        if alias is None:
            out.append(TensorWriteSpec(f"{pfx}.signs", "U32", [4], su_128))
        else:
            aliases[pfx] = alias

    def _add_moe(out: list[TensorWriteSpec], aliases: dict[str, str], epfx: str) -> None:
        tw_g, sr_g = array.array("I", [0x11223344] * (2 * 1 * 16 * 32)).tobytes(), array.array("f", [0.1] * 64).tobytes()
        tw_d, sr_d = array.array("I", [0x11223344] * (2 * 4 * 16 * 32)).tobytes(), array.array("f", [0.1] * 256).tobytes()
        out.extend([
            TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", [2, 1, 16, 32], tw_g),
            TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", [2, 32], sr_g),
            TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", [4], su_128),
            TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", [2, 1, 16, 32], tw_g),
            TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", [2, 32], sr_g),
            TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", [2, 4, 16, 32], tw_d),
            TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", [2, 128], sr_d),
            TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", [4], su_128),
        ])
        aliases[f"{epfx}.up_proj"] = f"{epfx}.gate_proj.signs"

    base_meta = {"format": "utq.v1", "min_reader_version": "1", "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER, "codebook_id": "2", "bpw_x2": "8"}
    for idx, lpfx, attn_items in (
        (0, l0, [(f"{l0}.linear_attn.in_proj_qkv", 64, None), (f"{l0}.linear_attn.in_proj_z", 32, f"{l0}.linear_attn.in_proj_qkv.signs"), (f"{l0}.linear_attn.out_proj", 128, None)]),
        (1, l1, [(f"{l1}.self_attn.q_proj", 64, None), (f"{l1}.self_attn.k_proj", 32, f"{l1}.self_attn.q_proj.signs"), (f"{l1}.self_attn.v_proj", 32, f"{l1}.self_attn.q_proj.signs"), (f"{l1}.self_attn.o_proj", 128, None)]),
    ):
        specs_l: list[TensorWriteSpec] = []
        aliases_l: dict[str, str] = {}
        for pfx, rows, al in attn_items + [(f"{lpfx}.mlp.shared_expert.gate_proj", 32, None), (f"{lpfx}.mlp.shared_expert.up_proj", 32, f"{lpfx}.mlp.shared_expert.gate_proj.signs"), (f"{lpfx}.mlp.shared_expert.down_proj", 128, None)]:
            _add_dense(specs_l, aliases_l, pfx, rows, al)
        _add_moe(specs_l, aliases_l, f"{lpfx}.mlp.experts")
        write_aligned_safetensors_streaming(utq_dir / f"model-utq-L00{idx}.safetensors", specs_l, metadata={**base_meta, "layer_idx": str(idx), "signs_alias_json": json.dumps(aliases_l)})

    head_key = "language_model.lm_head" if packaging_mode == "overlay" else "lm_head"
    specs_h: list[TensorWriteSpec] = []
    _add_dense(specs_h, {}, head_key, 64, None)
    write_aligned_safetensors_streaming(utq_dir / "model-utq-head.safetensors", specs_h, metadata={**base_meta, "kind_map_json": json.dumps({head_key: "dense"}), "orig_shapes_json": json.dumps({head_key: [64, 128]})})

    if packaging_mode == "complete":
        finalize_utq_dir(utq_dir, complete_from=base_dir, require_license=True)
    else:
        bne = utq_dir / "base_weights"
        bne.mkdir()
        (bne / "config.json").write_text(cfg_json, encoding="utf-8")
        write_aligned_safetensors_streaming(bne / "non_expert-00001-of-00001.safetensors", base_specs)
        (bne / "non_expert_index.json").write_text(json.dumps({"metadata": {}, "weight_map": {sp.name: "non_expert-00001-of-00001.safetensors" for sp in base_specs}}), encoding="utf-8")
        finalize_utq_dir(utq_dir, base_revision="rev-hybrid-test", extra_config={"base_manifest_sha256": "a" * 64, "base_weights_manifest_sha256": base_manifest_sha256(bne)}, require_license=False)
    return utq_dir


class TestUtqVllmHybridServing(unittest.TestCase):
    """Tests for `vllm_plugin` ParallelLMHead hook, shared vocab claims, and hybrid complete/overlay loading."""

    def test_parallel_lm_head_hook_injects_untied_and_skips_tied_mtp_and_mismatched(self) -> None:
        from utq.vllm.hooks import _ensure_utq_runtime_hooks

        with _isolated_fake_vllm() as ns:
            UTQConfig, UTQLinearMethod = ns["UTQConfig"], ns["UTQLinearMethod"]
            ParallelLMHead, VocabParallelEmbedding = ns["ParallelLMHead"], ns["VocabParallelEmbedding"]
            UnquantizedEmbeddingMethod, DefaultModelLoader = ns["UnquantizedEmbeddingMethod"], ns["DefaultModelLoader"]

            lm_spec = {"kind": "dense", "shard": "head.safetensors", "bpw_x2": 8, "codebook_id": 2, "orig_shape": [64, 128]}
            qcfg = UTQConfig(tensors={"lm_head": lm_spec})
            ns["active_vcfg"]["vcfg"] = types.SimpleNamespace(quant_config=qcfg)

            head_target = ParallelLMHead(64, 128, prefix="language_model.lm_head")
            self.assertIs(head_target.quant_config, qcfg)
            self.assertIsInstance(head_target.quant_method, UTQLinearMethod)
            self.assertTrue(head_target.quant_method.is_lm_head)

            head_empty = ParallelLMHead(64, 128)
            self.assertIs(head_empty.quant_config, qcfg)
            self.assertEqual(head_empty.prefix, "lm_head")

            for bad_head in (
                ParallelLMHead(64, 128, prefix="mtp.lm_head"),
                ParallelLMHead(32, 128, prefix="language_model.lm_head"),
                ParallelLMHead(64, 256, prefix="language_model.lm_head"),
            ):
                self.assertIsNone(bad_head.quant_config)
                self.assertIsInstance(bad_head.quant_method, UnquantizedEmbeddingMethod)

            qcfg_tied = UTQConfig(tensors={"lm_head": lm_spec})
            qcfg_tied.tie_word_embeddings = True
            ns["active_vcfg"]["vcfg"] = types.SimpleNamespace(quant_config=qcfg_tied)
            self.assertIsNone(ParallelLMHead(64, 128, prefix="language_model.lm_head").quant_config)

            qcfg_moe = UTQConfig(tensors={f"model.layers.0.mlp.experts.{lf}": {"kind": "moe", "shard": "L0.safetensors"} for lf in ("gate_proj", "up_proj", "down_proj")})
            ns["active_vcfg"]["vcfg"] = types.SimpleNamespace(quant_config=qcfg_moe)
            self.assertIsNone(ParallelLMHead(64, 128, prefix="language_model.lm_head").quant_config)

            # Transactional rollback restores all three hooks if any assignment fails
            class _BoomMeta(type):
                def __setattr__(cls, name: str, value: Any) -> None:
                    if name == "get_all_weights":
                        raise RuntimeError("boom-overlay-assign")
                    super().__setattr__(name, value)

            class _BoomLoader(metaclass=_BoomMeta):
                def get_all_weights(self, *a: Any, **kw: Any) -> Any:
                    return iter(())

            class _FreshEmb:
                def __init__(self, num_embeddings: int, embedding_dim: int, quant_config: Any = None, prefix: str = "") -> None:
                    del num_embeddings, embedding_dim, quant_config, prefix

            class _FreshHead(_FreshEmb):
                def __init__(self, num_embeddings: int, embedding_dim: int, quant_config: Any = None, prefix: str = "") -> None:
                    super().__init__(num_embeddings, embedding_dim, quant_config=quant_config, prefix=prefix)

            fe_orig, fh_orig = _FreshEmb.__init__, _FreshHead.__init__
            orig_emb, orig_head, orig_loader = VocabParallelEmbedding.__init__, ParallelLMHead.__init__, DefaultModelLoader.get_all_weights
            with (
                mock.patch("vllm.model_executor.layers.vocab_parallel_embedding.VocabParallelEmbedding", _FreshEmb),
                mock.patch("vllm.model_executor.layers.vocab_parallel_embedding.ParallelLMHead", _FreshHead),
                mock.patch("vllm.model_executor.model_loader.default_loader.DefaultModelLoader", _BoomLoader),
            ):
                with self.assertRaisesRegex(RuntimeError, "boom-overlay-assign"):
                    _ensure_utq_runtime_hooks(UTQConfig)
            self.assertIs(_FreshEmb.__init__, fe_orig)
            self.assertIs(_FreshHead.__init__, fh_orig)
            self.assertIs(VocabParallelEmbedding.__init__, orig_emb)
            self.assertIs(ParallelLMHead.__init__, orig_head)
            self.assertIs(DefaultModelLoader.get_all_weights, orig_loader)

    def test_shared_lm_head_and_embed_claims_across_target_and_mtp_drafter(self) -> None:
        with _isolated_fake_vllm() as ns:
            UTQConfig, UTQLinearMethod, UTQEmbeddingMethod = ns["UTQConfig"], ns["UTQLinearMethod"], ns["UTQEmbeddingMethod"]
            LinearBase, VocabParallelEmbedding, ParallelLMHead, FusedMoE = ns["LinearBase"], ns["VocabParallelEmbedding"], ns["ParallelLMHead"], ns["FusedMoE"]
            tensors = {
                "model.language_model.embed_tokens": {"kind": "embedding", "shard": "emb.safetensors", "bpw_x2": 8, "codebook_id": 2, "orig_shape": [64, 128]},
                "model.language_model.layers.0.self_attn.o_proj": {"kind": "dense", "shard": "L0.safetensors", "bpw_x2": 8, "codebook_id": 2, "orig_shape": [128, 128]},
                "model.language_model.layers.0.mlp.experts.gate_proj": {"kind": "moe", "shard": "L0.safetensors", "bpw_x2": 8, "codebook_id": 2},
                "model.language_model.layers.0.mlp.experts.up_proj": {"kind": "moe", "shard": "L0.safetensors", "bpw_x2": 8, "codebook_id": 2},
                "model.language_model.layers.0.mlp.experts.down_proj": {"kind": "moe", "shard": "L0.safetensors", "bpw_x2": 8, "codebook_id": 2},
                "lm_head": {"kind": "dense", "shard": "head.safetensors", "bpw_x2": 8, "codebook_id": 2, "orig_shape": [64, 128]},
            }
            cfg = UTQConfig(tensors=tensors)
            ns["active_vcfg"]["vcfg"] = types.SimpleNamespace(quant_config=cfg)

            for mod, cls in (
                (VocabParallelEmbedding(64, 128, prefix="language_model.model.embed_tokens"), UTQEmbeddingMethod),
                (VocabParallelEmbedding(64, 128, prefix="embed_tokens"), UTQEmbeddingMethod),
                (ParallelLMHead(64, 128, prefix="language_model.lm_head"), UTQLinearMethod),
                (ParallelLMHead(64, 128, prefix="lm_head"), UTQLinearMethod),
                (ParallelLMHead(64, 128, prefix="lm_head"), UTQLinearMethod),
            ):
                self.assertIsInstance(mod.quant_method, cls)
            self.assertIsInstance(cfg.get_quant_method(LinearBase("language_model.model.layers.0.self_attn.o_proj"), "language_model.model.layers.0.self_attn.o_proj"), UTQLinearMethod)
            self.assertIsNotNone(cfg.get_quant_method(FusedMoE("language_model.model.layers.0.mlp.experts"), "language_model.model.layers.0.mlp.experts"))
            self.assertEqual(cfg._state().expected_utq_layers, 4)

            with self.assertRaisesRegex(ValueError, "UTQ duplicate module claim"):
                cfg.get_quant_method(LinearBase("layers.0.self_attn.o_proj"), "layers.0.self_attn.o_proj")
            with self.assertRaisesRegex(ValueError, "UTQ duplicate module claim"):
                cfg.get_quant_method(FusedMoE("layers.0.mlp.experts"), "layers.0.mlp.experts")

            # Duplicate lm_head load before remaining layers must NOT trigger premature completeness failure
            cfg._state().stream_completed = True
            cfg._record_utq_layer_loaded([("model.language_model.embed_tokens", tensors["model.language_model.embed_tokens"])])
            cfg._record_utq_layer_loaded([("lm_head", tensors["lm_head"])])
            cfg._record_utq_layer_loaded([("lm_head", tensors["lm_head"])])
            self.assertEqual(cfg._state().loaded_utq_layers, 2)
            self.assertFalse(cfg._state().completeness_verified)
            cfg._record_utq_layer_loaded([("model.language_model.layers.0.self_attn.o_proj", tensors["model.language_model.layers.0.self_attn.o_proj"])])
            cfg._record_utq_layer_loaded([(k, tensors[k]) for k in tensors if ".experts." in k])
            self.assertTrue(cfg._state().completeness_verified)
            self.assertEqual(cfg._state().loaded_utq_layers, 4)

    @unittest.skipUnless(HAS_TORCH and HAS_SAFETENSORS, "Requires torch + safetensors")
    def test_qwen4_hybrid_fused_dense_moe_lm_head_complete_and_overlay_completeness(self) -> None:
        import torch
        from safetensors import safe_open

        with _isolated_fake_vllm() as ns:
            UTQConfig, UTQLinearMethod, UTQMoEMethod = ns["UTQConfig"], ns["UTQLinearMethod"], ns["UTQMoEMethod"]
            LinearBase, UnquantizedLinearMethod = ns["LinearBase"], ns["UnquantizedLinearMethod"]
            VocabParallelEmbedding, ParallelLMHead, UnquantizedEmbeddingMethod = ns["VocabParallelEmbedding"], ns["ParallelLMHead"], ns["UnquantizedEmbeddingMethod"]
            FusedMoE, DefaultModelLoader = ns["FusedMoE"], ns["DefaultModelLoader"]

            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                for mode in ("complete", "overlay"):
                    utq_dir = _write_qwen4_hybrid_fixture(root, packaging_mode=mode)
                    qcfg = UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": mode})
                    with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": ""}, clear=False):
                        qcfg.maybe_update_config(str(utq_dir))
                    ns["active_vcfg"]["vcfg"] = types.SimpleNamespace(quant_config=qcfg)

                    self.assertNotIn("lm_head.weight", qcfg.passthrough_tensors)
                    self.assertIn("model.language_model.embed_tokens.weight", qcfg.passthrough_tensors)
                    self.assertIsInstance(VocabParallelEmbedding(64, 128, prefix="language_model.model.embed_tokens").quant_method, UnquantizedEmbeddingMethod)

                    lm_head = ParallelLMHead(64, 128, prefix="language_model.lm_head")
                    mtp_head = ParallelLMHead(64, 128, prefix="lm_head")
                    self.assertIsInstance(lm_head.quant_method, UTQLinearMethod)
                    self.assertIsInstance(mtp_head.quant_method, UTQLinearMethod)

                    l0, l1 = "language_model.model.layers.0", "language_model.model.layers.1"
                    linear_qms: list[Any] = [lm_head.quant_method]
                    for pfx, exp_subs in (
                        (f"{l0}.linear_attn.in_proj_qkvz", 2), (f"{l0}.linear_attn.out_proj", 1),
                        (f"{l0}.mlp.shared_expert.gate_up_proj", 2), (f"{l0}.mlp.shared_expert.down_proj", 1),
                        (f"{l1}.self_attn.qkv_proj", 3), (f"{l1}.self_attn.o_proj", 1),
                        (f"{l1}.mlp.shared_expert.gate_up_proj", 2), (f"{l1}.mlp.shared_expert.down_proj", 1),
                    ):
                        qm = qcfg.get_quant_method(LinearBase(pfx), pfx)
                        self.assertIsInstance(qm, UTQLinearMethod, f"{mode}: {pfx}")
                        self.assertEqual(len(qm.sub_specs), exp_subs, f"{mode}: {pfx}")
                        linear_qms.append(qm)

                    for pt_pfx in (f"{l0}.linear_attn.in_proj_ba", f"{l0}.mlp.gate", f"{l0}.mlp.shared_expert_gate", f"{l1}.mlp.gate", f"{l1}.mlp.shared_expert_gate"):
                        self.assertIsInstance(qcfg.get_quant_method(LinearBase(pt_pfx), pt_pfx), UnquantizedLinearMethod)

                    moe_qms = [qcfg.get_quant_method(FusedMoE(ep), ep) for ep in (f"{l0}.mlp.experts", f"{l1}.mlp.experts")]
                    for mq in moe_qms:
                        self.assertIsInstance(mq, UTQMoEMethod)

                    def _iter_raw(d: pathlib.Path) -> Any:
                        for sp in sorted(d.glob("*.safetensors")):
                            with safe_open(str(sp), framework="pt", device="cpu") as f:
                                for k in f.keys():
                                    yield k, f.get_tensor(k)

                    if mode == "overlay":
                        loader = DefaultModelLoader()
                        draft_out = list(loader.get_all_weights(None, types.SimpleNamespace(_raw_weights=[("mtp.layers.0.norm.weight", torch.zeros(128, dtype=torch.bfloat16))])))
                        self.assertEqual([k for k, _ in draft_out], ["mtp.layers.0.norm.weight"])
                        self.assertFalse(qcfg._state().base_streamed_in_loader)
                        streamed = dict(loader.get_all_weights(None, types.SimpleNamespace(_raw_weights=list(_iter_raw(utq_dir)))))
                    else:
                        streamed = dict(qcfg._make_weights_transform()(_iter_raw(utq_dir)))

                    self.assertIn("model.language_model.embed_tokens.weight", streamed)
                    self.assertIn("model.language_model.layers.0.linear_attn.in_proj_b.weight", streamed)
                    self.assertNotIn("lm_head.weight", streamed)
                    self.assertTrue(qcfg._state().stream_completed)

                    load_calls: list[str] = []

                    class _MockRt:
                        has_roofline_dense_api = True

                        def load_dense_proj(self, shard_p: pathlib.Path, ckpt_pfx: str, *, rate_x2: int, cb_id: int) -> Any:
                            del shard_p, rate_x2, cb_id
                            load_calls.append(ckpt_pfx)
                            return len(load_calls), (64, 128, 64, 128)

                        def get_dense_su_ptr(self, handle: int) -> int:
                            return 0x1000 + int(handle)

                        def ensure_dequant_workspace(self, min_elems: int) -> None:
                            del min_elems

                    lm_head.quant_method.create_weights(lm_head, 128, [64], 128, 64, torch.bfloat16)
                    mtp_head.quant_method.create_weights(mtp_head, 128, [64], 128, 64, torch.bfloat16)
                    with (
                        mock.patch("utq.vllm._get_cuda_runtime", return_value=_MockRt()),
                        mock.patch("utq.vllm.ensure_utq_custom_op", return_value=lambda *a: None),
                        mock.patch("utq.vllm.ensure_utq_fused_custom_op", return_value=lambda *a: None),
                        mock.patch("utq.vllm.methods.resolve_cuda_device_id", return_value=0),
                    ):
                        lm_head.quant_method.process_weights_after_loading(lm_head)
                        mtp_head.quant_method.process_weights_after_loading(mtp_head)
                    self.assertEqual(len(load_calls), 1)
                    self.assertEqual(lm_head._utq_handle_ids, mtp_head._utq_handle_ids)

                    for qm in linear_qms[1:]:
                        qcfg._record_utq_layer_loaded(qm.sub_specs)
                    for mq in moe_qms:
                        qcfg._record_utq_layer_loaded(list(mq.triplet_specs))
                    self.assertTrue(qcfg._state().completeness_verified)


class TestUtqMlxHybridServing(unittest.TestCase):
    """Tests for `mlx_plugin` MoE SK clamp and `mlx-vlm` hybrid UTQ/BF16 speculative verify hook."""

    def test_choose_moe_dec_sk_tg_invariant_up_to_64_slots_and_scales_above(self) -> None:
        from utq.mlx import kernels as mlx_kernels

        for is_ultra in (True, False):
            with mock.patch.object(mlx_kernels, "_is_ultra_apple_gpu", return_value=is_ultra):
                for fused_gu in (True, False):
                    for exact_fp32 in (True, False):
                        for rate_x2 in (5, 7, 9):
                            for n_rt, n_blk128 in ((16, 16), (64, 16), (64, 6)):
                                sks = [
                                    mlx_kernels._choose_moe_dec_sk_tg(None, n_rt, slots, n_blk128, rate_x2, fused_gu=fused_gu, exact_fp32=exact_fp32)
                                    for slots in (4, 8, 16, 24, 32, 64)
                                ]
                                self.assertEqual(len(set(sks)), 1, f"Non-invariant SK_TG for slots<=64: {sks}")
                sk_64 = mlx_kernels._choose_moe_dec_sk_tg(None, 32, 64, 16, 7, fused_gu=False, exact_fp32=False)
                sk_128 = mlx_kernels._choose_moe_dec_sk_tg(None, 32, 128, 16, 7, fused_gu=False, exact_fp32=False)
                self.assertGreater(sk_64, sk_128)

    def test_ultra_mlx_cmd_batch_defaults_and_opt_out(self) -> None:
        from utq.mlx import kernels as mlx_kernels

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER", "UTQ_MLX_DISABLE_ULTRA_CMD_BATCH")
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with mock.patch.object(mlx_kernels, "_detect_ultra_apple_cpu", return_value=False):
                self.assertFalse(mlx_kernels._configure_ultra_mlx_cmd_batch())
                self.assertNotIn("MLX_MAX_OPS_PER_BUFFER", os.environ)
                self.assertNotIn("MLX_MAX_MB_PER_BUFFER", os.environ)

            with mock.patch.object(mlx_kernels, "_detect_ultra_apple_cpu", return_value=True):
                self.assertTrue(mlx_kernels._configure_ultra_mlx_cmd_batch())
                self.assertEqual(os.environ.get("MLX_MAX_OPS_PER_BUFFER"), mlx_kernels._ULTRA_MAX_OPS_PER_BUFFER)
                self.assertEqual(os.environ.get("MLX_MAX_MB_PER_BUFFER"), mlx_kernels._ULTRA_MAX_MB_PER_BUFFER)

        # User-supplied values and UTQ_MLX_DISABLE_ULTRA_CMD_BATCH=1 are never overwritten
        with mock.patch.dict(
            os.environ,
            {**clean_env, "MLX_MAX_OPS_PER_BUFFER": "99", "MLX_MAX_MB_PER_BUFFER": "123"},
            clear=True,
        ):
            with mock.patch.object(mlx_kernels, "_detect_ultra_apple_cpu", return_value=True):
                self.assertTrue(mlx_kernels._configure_ultra_mlx_cmd_batch())
                self.assertEqual(os.environ["MLX_MAX_OPS_PER_BUFFER"], "99")
                self.assertEqual(os.environ["MLX_MAX_MB_PER_BUFFER"], "123")

        with mock.patch.dict(os.environ, {**clean_env, "UTQ_MLX_DISABLE_ULTRA_CMD_BATCH": "1"}, clear=True):
            with mock.patch.object(mlx_kernels, "_detect_ultra_apple_cpu", return_value=True):
                self.assertFalse(mlx_kernels._configure_ultra_mlx_cmd_batch())
                self.assertNotIn("MLX_MAX_OPS_PER_BUFFER", os.environ)

        with mock.patch.object(mlx_kernels.sys, "platform", "linux"):
            self.assertFalse(mlx_kernels._detect_ultra_apple_cpu())

        # Reject Intel Core Ultra brands on macOS while accepting Apple M* Ultra on arm64
        def _fake_cdll(brand_bytes: bytes) -> Any:
            class _Lib:
                def sysctlbyname(self, _name: Any, buf: Any, _sz: Any, _n: Any, _nl: Any) -> int:
                    buf.value = brand_bytes
                    return 0

            return _Lib()

        with mock.patch.object(mlx_kernels.sys, "platform", "darwin"):
            with mock.patch.object(mlx_kernels.platform, "machine", return_value="arm64"):
                intel = _fake_cdll(b"Intel(R) Core(TM) Ultra 9")
                with mock.patch.object(mlx_kernels.ctypes, "CDLL", return_value=intel):
                    self.assertFalse(mlx_kernels._detect_ultra_apple_cpu())
                apple = _fake_cdll(b"Apple M5 Ultra")
                with mock.patch.object(mlx_kernels.ctypes, "CDLL", return_value=apple):
                    self.assertTrue(mlx_kernels._detect_ultra_apple_cpu())
            with mock.patch.object(mlx_kernels.platform, "machine", return_value="x86_64"):
                with mock.patch.object(mlx_kernels.ctypes, "CDLL", return_value=_fake_cdll(b"Apple M5 Ultra")):
                    self.assertFalse(mlx_kernels._detect_ultra_apple_cpu())

    def test_ultra_qwen4_decode_stride_coalescing_and_prefill_passthrough(self) -> None:
        import types
        from utq.mlx import kernels as mlx_kernels

        eval_calls: list[Any] = []
        orig_calls: list[tuple[int, int]] = []

        class _FakeArr:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.shape = shape

        class _FakeMx:
            def tile(self, x: Any, reps: tuple[int, ...]) -> Any:
                return _FakeArr((x.shape[0], x.shape[1], x.shape[2] * reps[2]))

            def async_eval(self, x: Any) -> None:
                eval_calls.append(x)

        class _FakeLayer:
            def __init__(self, is_linear: bool) -> None:
                self.is_linear = is_linear

        class _FakeModel:
            args = types.SimpleNamespace(hc_count=4)
            fa_idx = 0
            ssm_idx = 1
            layers = [_FakeLayer(i % 4 != 3) for i in range(9)]

            def embed_tokens(self, inp: Any) -> Any:
                return _FakeArr((inp.shape[0], inp.shape[1], 16))

        class _FakeForward:
            def _layer(self, layer: Any, hidden: Any, inputs: Any, mask: Any, cache: Any, pos: Any) -> Any:
                return hidden

            def _model(self, model: Any, inputs: Any, cache: Any, inputs_embeds: Any, position_ids: Any) -> Any:
                if inputs is None and inputs_embeds is None:  # preserve upstream co_names on Py 3.9+
                    _ = (model.embed_tokens, fake_mx.tile, model.layers, model.fa_idx)
                    _ = (model.ssm_idx, self._layer, fake_mx.async_eval)
                orig_calls.append((int(inputs.shape[0]), int(inputs.shape[1])))
                return inputs

        fake_mod = types.ModuleType("mlx_vlm.models.qwen4_exp.language")
        fake_mod.Qwen4ExpBatchInvariantForward = _FakeForward  # type: ignore[attr-defined]
        fake_mod._create_qwen3_5_attention_mask = lambda h, c: None  # type: ignore[attr-defined]
        fake_mod._create_qwen3_5_ssm_mask = lambda h, c: None  # type: ignore[attr-defined]

        fake_mx = _FakeMx()
        fake_mods = {
            "mlx_vlm": types.ModuleType("mlx_vlm"),
            "mlx_vlm.models": types.ModuleType("mlx_vlm.models"),
            "mlx_vlm.models.qwen4_exp": types.ModuleType("mlx_vlm.models.qwen4_exp"),
            "mlx_vlm.models.qwen4_exp.language": fake_mod,
        }
        clean_env = {k: v for k, v in os.environ.items() if k != "UTQ_MLX_DISABLE_ULTRA_CMD_BATCH"}
        with mock.patch.dict(os.environ, clean_env, clear=True), mock.patch.dict(sys.modules, fake_mods):
            with mock.patch.object(mlx_kernels, "_is_ultra_apple_gpu", return_value=False):
                self.assertFalse(mlx_kernels._install_ultra_qwen4_decode_stride(fake_mx))
                self.assertFalse(getattr(_FakeForward, "_utq_ultra_stride_hooked", False))

            utq_inner = _FakeModel()
            utq_vlm = types.SimpleNamespace(language_model=types.SimpleNamespace(model=utq_inner))
            plain_model = _FakeModel()
            with mock.patch.object(mlx_kernels, "_is_ultra_apple_gpu", return_value=True):
                self.assertTrue(mlx_kernels._install_ultra_qwen4_decode_stride(fake_mx, model=utq_vlm))
                self.assertTrue(mlx_kernels._install_ultra_qwen4_decode_stride(fake_mx, model=utq_vlm))
                fwd = _FakeForward()
                # Tagged UTQ model: decode (1,1) & MTP verify (1,4) -> 9 // 3 = 3 async_evals
                for shape in ((1, 1), (1, 4), (2, 8)):
                    eval_calls.clear()
                    out = fwd._model(utq_inner, _FakeArr(shape), None, None, None)
                    self.assertEqual(out.shape, (shape[0], shape[1], 64))
                    self.assertEqual(len(eval_calls), 3)
                # Unrelated non-UTQ model, empty batch, B*S>16, and prefill delegate to orig_model
                for bad_m, bad_shape in (
                    (plain_model, (1, 1)),
                    (utq_inner, (1, 0)),
                    (utq_inner, (0, 2)),
                    (utq_inner, (8, 4)),
                    (utq_inner, (1, 64)),
                ):
                    eval_calls.clear()
                    fwd._model(bad_m, _FakeArr(bad_shape), None, None, None)
                    self.assertEqual(len(eval_calls), 0)
                self.assertEqual(orig_calls, [(1, 1), (1, 0), (0, 2), (8, 4), (1, 64)])
                # Runtime disable flag delegates straight to unmodified orig_model even for decode
                with mock.patch.dict(os.environ, {"UTQ_MLX_DISABLE_ULTRA_CMD_BATCH": "1"}, clear=False):
                    fwd._model(utq_inner, _FakeArr((1, 1)), None, None, None)
                    self.assertEqual(orig_calls[-1], (1, 1))

            # Fail-closed compatibility guard rejects changed defaults, kw-only params, or missing _layer
            class _BadDefault:
                def _layer(self, *a: Any) -> Any:
                    return a[1]

                def _model(
                    self,
                    model: Any,
                    inputs: Any,
                    cache: Any = None,
                    inputs_embeds: Any = None,
                    position_ids: Any = None,
                ) -> Any:
                    return inputs

            class _BadKwOnly:
                def _layer(self, *a: Any) -> Any:
                    return a[1]

                def _model(self, model: Any, inputs: Any, *, cache: Any, inputs_embeds: Any, position_ids: Any) -> Any:
                    return inputs

            for bad_cls in (_BadDefault, _BadKwOnly):
                fake_mod.Qwen4ExpBatchInvariantForward = bad_cls  # type: ignore[attr-defined]
                with mock.patch.object(mlx_kernels, "_is_ultra_apple_gpu", return_value=True):
                    self.assertFalse(mlx_kernels._install_ultra_qwen4_decode_stride(fake_mx, model=utq_vlm))

    @unittest.skipUnless(
        os.environ.get("UTQ_RUN_METAL_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")
        and HAS_MLX
        and HAS_MLX_VLM,
        "Opt-in live Metal GPU test disabled (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon with MLX + mlx-vlm)",
    )
    def test_mlx_vlm_utq_verify_hook_bit_exact_single_and_mixed_linears(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.qwen3_5 import speculative_verifier as q35_sv
        from mlx_vlm.speculative.ops import linear as vops

        from utq.mlx import UTQMLXLinear
        from utq.mlx.siblings import _FusedSiblingGroup, _SharedRotGroup, _sibling_fusion_scope
        from utq.mlx.vlm import finalize_mlx_vlm_after_eval, install_mlx_vlm_utq_verify_hook

        mx.random.seed(20261218)
        in_k = 256
        su_shared = mx.random.randint(0, 2**31 - 1, shape=(in_k // 32,), dtype=mx.uint32)

        def _make_utq_lin(out_n: int, su: Any) -> Any:
            tw = mx.random.randint(0, 2**31 - 1, shape=(out_n // 32, in_k // 8, 32), dtype=mx.uint32)
            sr = (0.05 + 0.05 * mx.random.uniform(shape=(out_n,))).astype(mx.float32)
            lin = UTQMLXLinear(tw, sr, su, codebook_id=2, orig_shape=(out_n, in_k))
            mx.eval(lin.trellis, lin.s_row, lin.s_u)
            return lin

        in_proj_qkv, in_proj_z = _make_utq_lin(192, su_shared), _make_utq_lin(128, su_shared)
        fg, rg = _FusedSiblingGroup([in_proj_qkv, in_proj_z]), _SharedRotGroup(2)
        for idx, m in enumerate((in_proj_qkv, in_proj_z)):
            m._fused_group, m._fused_idx, m._rot_group = fg, idx, rg

        out_proj = _make_utq_lin(256, mx.random.randint(0, 2**31 - 1, shape=(in_k // 32,), dtype=mx.uint32))
        lm_head = _make_utq_lin(128, mx.random.randint(0, 2**31 - 1, shape=(in_k // 32,), dtype=mx.uint32))
        in_proj_b, in_proj_a = nn.Linear(in_k, 16, bias=False), nn.Linear(in_k, 16, bias=False)
        in_proj_b.weight, in_proj_a.weight = in_proj_b.weight.astype(mx.bfloat16), in_proj_a.weight.astype(mx.bfloat16)
        mx.eval(in_proj_b.weight, in_proj_a.weight)

        class _DummyVlm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj, self.model_path = out_proj, None

        finalize_mlx_vlm_after_eval(_DummyVlm(), pathlib.Path("."))
        self.assertTrue(getattr(vops, "_utq_verify_hooked", False))
        self.assertTrue(install_mlx_vlm_utq_verify_hook())
        self.assertIs(q35_sv._target_verify_linear, vops._target_verify_linear)
        self.assertIs(q35_sv._target_verify_linears, vops._target_verify_linears)
        self.assertIs(q35_sv._target_verify_quantized_linear, vops._target_verify_quantized_linear)

        def _ref_single(lin: Any, x: Any) -> Any:
            return mx.concatenate(
                [mx.concatenate([lin(mx.contiguous(x[r : r + 1, t : t + 1, :])) for t in range(x.shape[1])], axis=1) for r in range(x.shape[0])],
                axis=0,
            )

        for shape in ((1, 4, in_k), (2, 3, in_k)):
            x = mx.random.normal(shape).astype(mx.bfloat16)
            mx.eval(x)
            got_lin, ref_lin = vops._target_verify_linear(out_proj, x), _ref_single(out_proj, x)
            got_head, ref_head = vops._target_verify_quantized_linear(lm_head, x), _ref_single(lm_head, x)
            mx.eval(got_lin, ref_lin, got_head, ref_head)
            self.assertTrue(bool(mx.array_equal(got_lin, ref_lin).item()), f"UTQ single linear drift for {shape}")
            self.assertTrue(bool(mx.array_equal(got_head, ref_head).item()), f"UTQ lm_head drift for {shape}")

        # Mixed tuple (UTQ, UTQ, BF16, BF16): BOTH UTQ siblings AND BF16 projections stay 0-ULP bit-exact
        for shape in ((1, 1, in_k), (1, 4, in_k), (2, 3, in_k)):
            x = mx.random.normal(shape).astype(mx.bfloat16)
            mx.eval(x)
            got_all = vops._target_verify_linears((in_proj_qkv, in_proj_z, in_proj_b, in_proj_a), x)
            with _sibling_fusion_scope(in_proj_qkv, in_proj_z):
                rows_by_lin: list[list[Any]] = [[], [], [], []]
                for r in range(shape[0]):
                    chunks: list[list[Any]] = [[], [], [], []]
                    for t in range(shape[1]):
                        xi = mx.contiguous(x[r : r + 1, t : t + 1, :])
                        for idx, lin in enumerate((in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)):
                            chunks[idx].append(lin(xi))
                    for idx in range(4):
                        rows_by_lin[idx].append(mx.concatenate(chunks[idx], axis=1))
                refs = [mx.concatenate(rows, axis=0) for rows in rows_by_lin]
            mx.eval(*got_all, *refs)
            for label, got, ref in zip(("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"), got_all, refs):
                self.assertTrue(bool(mx.array_equal(got, ref).item()), f"{label} drift for {shape}")

        # Large prefill window (T=24 > 16) bypasses singleton slicing (zero overhead!)
        x_pre = mx.random.normal((1, 24, in_k)).astype(mx.bfloat16)
        mx.eval(x_pre)
        with mock.patch("utq.mlx.vlm._utq_singleton_eval_linear", side_effect=AssertionError("prefill sliced!")):
            y_pre = vops._target_verify_linear(out_proj, x_pre)
        mx.eval(y_pre)
        self.assertEqual(tuple(int(d) for d in y_pre.shape), (1, 24, 256))


if __name__ == "__main__":
    unittest.main()
