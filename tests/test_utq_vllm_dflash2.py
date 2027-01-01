# SPDX-License-Identifier: Apache-2.0
"""Unit tests verifying vLLM loader hooks bypass target UTQ state for external draft models."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
import unittest
from unittest.mock import patch

UTQ_PY = str(pathlib.Path(__file__).resolve().parents[1] / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq.vllm import hooks  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeTargetModel:
    pass


class _FakeMtpModel:
    pass


_FakeMtpModel.__name__ = "Qwen4ExpMTP"


class _FakeDFlash2Model:
    speculator_config_class = object


_FakeDFlash2Model.__name__ = "DFlash2Qwen3ForCausalLM"


class _FakeDFlash2WithMtpSuffix:
    speculator_config_class = object


_FakeDFlash2WithMtpSuffix.__name__ = "DFlash2MTP"


class _FakeDraftConfigModel:
    draft_model_config = types.SimpleNamespace(model="org/external-draft")


class TestExternalDraftDetection(unittest.TestCase):
    def test_mtp_vs_external_draft_predicates(self) -> None:
        vcfg = types.SimpleNamespace(model_config=types.SimpleNamespace(model="/models/target/"))
        same_cfg = types.SimpleNamespace(model="/models/target")
        diff_cfg = types.SimpleNamespace(model="/models/draft-dflash2")

        # Embedded MTP and legacy is_draft_model stay MTP.
        mtp = _FakeMtpModel()
        legacy_draft = types.SimpleNamespace(is_draft_model=True)
        self.assertTrue(hooks._is_mtp_draft_model(mtp))
        self.assertFalse(hooks._is_external_draft_model(mtp, same_cfg, vcfg))
        self.assertTrue(hooks._is_mtp_draft_model(legacy_draft))
        self.assertFalse(hooks._is_external_draft_model(legacy_draft, diff_cfg, vcfg))

        # Target model with matching path (trailing slash normalized) is neither draft nor external.
        target = _FakeTargetModel()
        self.assertFalse(hooks._is_mtp_draft_model(target))
        self.assertFalse(hooks._is_external_draft_model(target, same_cfg, vcfg))
        self.assertFalse(hooks._is_external_draft_model(target, None, vcfg))
        self.assertFalse(hooks._is_external_draft_model(None, diff_cfg, vcfg))

        # Distinct model_config.model marks an external draft.
        self.assertTrue(hooks._is_external_draft_model(target, diff_cfg, vcfg))

        # speculator_config_class and draft_model_config always mark external drafts,
        # even if a class name ends with MTP or has is_draft_model=True.
        for ext in (_FakeDFlash2Model(), _FakeDFlash2WithMtpSuffix(), _FakeDraftConfigModel()):
            self.assertFalse(hooks._is_mtp_draft_model(ext))
            self.assertTrue(hooks._is_external_draft_model(ext, same_cfg, vcfg))


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestOverlayLoaderExternalDraftBypass(unittest.TestCase):
    def _build_env(self):
        import torch

        class _FakeVllmConfigModule:
            def __init__(self, cur):
                self._cur = cur

            def get_current_vllm_config_or_none(self):
                return self._cur

        class _FakeBaseQuant:
            def get_checkpoint_weight_mapper(self):
                return None

        class _FakeDefaultLoader:
            def get_all_weights(self, model_config, model):
                del model_config
                return iter(model._raw_weights)

        class _FakeUTQConfig:
            def __init__(self):
                self.packaging_mode = "overlay"
                self.base_model_dir = "/nonexistent/base"
                self.base_safetensors_files = ["model-00001-of-00001.safetensors"]
                self.tensors = {"model.layers.0.self_attn.q_proj": {"kind": "dense"}}
                self.int8_promoted_tensors = frozenset({"model.layers.0.linear_attn.out_proj.weight"})
                self.nf4_mtp_gs64_tensors = frozenset({"mtp.fc.weight"})
                self._load_state = types.SimpleNamespace(
                    active_overlay_stream_depth=0,
                    base_streamed_in_loader=False,
                    seen_passthrough_keys=set(),
                    stream_completed=False,
                )

            def _state(self):
                return self._load_state

            def _resolve_target_embed_dtype(self):
                return torch.bfloat16

            def _verify_passthrough_completeness(self):
                pass

            def _make_weights_transform(self):
                return lambda it: it

        return torch, _FakeVllmConfigModule, _FakeBaseQuant, _FakeDefaultLoader, _FakeUTQConfig

    def _run_hook(self, fake_vllm_cfg_mod, fake_base_quant, fake_loader, fake_utq_cls):
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = []
        vllm_pkg.config = fake_vllm_cfg_mod
        me_pkg = types.ModuleType("vllm.model_executor")
        me_pkg.__path__ = []
        ml_pkg = types.ModuleType("vllm.model_executor.model_loader")
        ml_pkg.__path__ = []
        layers_pkg = types.ModuleType("vllm.model_executor.layers")
        layers_pkg.__path__ = []
        quant_pkg = types.ModuleType("vllm.model_executor.layers.quantization")
        quant_pkg.__path__ = []
        mods = {
            "vllm": vllm_pkg,
            "vllm.config": fake_vllm_cfg_mod,
            "vllm.model_executor": me_pkg,
            "vllm.model_executor.model_loader": ml_pkg,
            "vllm.model_executor.model_loader.default_loader": types.SimpleNamespace(
                DefaultModelLoader=fake_loader
            ),
            "vllm.model_executor.layers": layers_pkg,
            "vllm.model_executor.layers.quantization": quant_pkg,
            "vllm.model_executor.layers.quantization.base_config": types.SimpleNamespace(
                QuantizationConfig=fake_base_quant
            ),
        }
        with patch.dict(sys.modules, mods):
            plan = hooks._prepare_utq_overlay_loader_hook(fake_utq_cls)
        self.assertIsNotNone(plan)
        return plan[2]

    def test_external_draft_passes_weights_verbatim_without_target_hooks(self) -> None:
        torch, cfg_mod_cls, base_q, loader_cls, utq_cls = self._build_env()
        target_qcfg = utq_cls()
        vcfg = types.SimpleNamespace(
            quant_config=target_qcfg,
            model_config=types.SimpleNamespace(model="/models/target"),
        )
        wrapped = self._run_hook(cfg_mod_cls(vcfg), base_q, loader_cls, utq_cls)

        draft = _FakeDFlash2Model()
        draft._raw_weights = [
            ("model.layers.0.self_attn.q_proj.weight", torch.ones(4, 4, dtype=torch.bfloat16)),
            ("model.layers.0.fc.weight", torch.zeros(4, 4, dtype=torch.bfloat16)),
        ]
        loader = loader_cls()
        out = list(wrapped(loader, types.SimpleNamespace(model="/models/dflash2"), draft))
        self.assertEqual([k for k, _ in out], [k for k, _ in draft._raw_weights])
        self.assertEqual(target_qcfg._state().seen_passthrough_keys, set())
        self.assertFalse(target_qcfg._state().base_streamed_in_loader)

        # Distinct model_config.model alone also bypasses target UTQ hooks.
        ext_plain = _FakeTargetModel()
        ext_plain._raw_weights = list(draft._raw_weights)
        out2 = list(wrapped(loader, types.SimpleNamespace(model="/models/other-draft"), ext_plain))
        self.assertEqual([k for k, _ in out2], [k for k, _ in ext_plain._raw_weights])
        self.assertEqual(target_qcfg._state().seen_passthrough_keys, set())

        # External draft with its own non-UTQ quant_config passes through untouched.
        ext_fp8 = _FakeDFlash2Model()
        ext_fp8.quant_config = types.SimpleNamespace(get_name=lambda: "fp8")
        ext_fp8._raw_weights = list(draft._raw_weights)
        out3 = list(wrapped(loader, types.SimpleNamespace(model="/models/target"), ext_fp8))
        self.assertEqual([k for k, _ in out3], [k for k, _ in ext_fp8._raw_weights])

    def test_target_embedded_mtp_and_draft_own_utq_keep_expected_paths(self) -> None:
        torch, cfg_mod_cls, base_q, loader_cls, utq_cls = self._build_env()
        target_qcfg = utq_cls()
        target_qcfg.packaging_mode = "complete"
        vcfg = types.SimpleNamespace(
            quant_config=target_qcfg,
            model_config=types.SimpleNamespace(model="/models/target"),
        )
        wrapped = self._run_hook(cfg_mod_cls(vcfg), base_q, loader_cls, utq_cls)
        loader = loader_cls()
        same_meta = types.SimpleNamespace(model="/models/target")

        # Target model still enforces required promoted INT8 tensors.
        tgt = _FakeTargetModel()
        tgt._raw_weights = [("model.embed_tokens.weight", torch.ones(2, 2, dtype=torch.bfloat16))]
        with self.assertRaisesRegex(ValueError, "Missing declared promoted INT8"):
            list(wrapped(loader, same_meta, tgt))

        # Embedded Qwen4ExpMTP draft still enforces required NF4 MTP tensors and skips INT8.
        mtp = _FakeMtpModel()
        mtp._raw_weights = [("model.layers.0.norm.weight", torch.ones(2, dtype=torch.bfloat16))]
        with self.assertRaisesRegex(ValueError, "Missing declared NF4 MTP"):
            list(wrapped(loader, same_meta, mtp))

        # External draft carrying its own UTQConfig honors its own config (not target's).
        draft_utq = utq_cls()
        draft_utq.packaging_mode = "complete"
        draft_utq.int8_promoted_tensors = frozenset({"draft.only.weight"})
        draft_utq.nf4_mtp_gs64_tensors = frozenset()
        ext_own = _FakeDFlash2Model()
        ext_own.quant_config = draft_utq
        ext_own._raw_weights = [("model.layers.0.norm.weight", torch.ones(2, dtype=torch.bfloat16))]
        with self.assertRaisesRegex(ValueError, "draft.only.weight"):
            list(wrapped(loader, types.SimpleNamespace(model="/models/draft-utq"), ext_own))

    def test_symlink_target_and_external_draft_sharing_target_qcfg(self) -> None:
        import os
        import tempfile

        torch, cfg_mod_cls, base_q, loader_cls, utq_cls = self._build_env()
        target_qcfg = utq_cls()
        target_qcfg.packaging_mode = "complete"
        with tempfile.TemporaryDirectory() as td:
            real_dir = os.path.join(td, "target_real")
            link_dir = os.path.join(td, "target_link")
            os.makedirs(real_dir)
            os.symlink(real_dir, link_dir)
            vcfg = types.SimpleNamespace(
                quant_config=target_qcfg,
                model_config=types.SimpleNamespace(model=real_dir),
            )
            wrapped = self._run_hook(cfg_mod_cls(vcfg), base_q, loader_cls, utq_cls)
            loader = loader_cls()

            # Symlink pointing to the same target directory still uses target UTQ hooks.
            tgt = _FakeTargetModel()
            tgt._raw_weights = [("model.embed_tokens.weight", torch.ones(2, 2, dtype=torch.bfloat16))]
            with self.assertRaisesRegex(ValueError, "Missing declared promoted INT8"):
                list(wrapped(loader, types.SimpleNamespace(model=link_dir), tgt))

            # External draft carrying target's UTQConfig on model.quant_config still bypasses hooks.
            ext_shared = _FakeDFlash2Model()
            ext_shared.quant_config = target_qcfg
            ext_shared._raw_weights = [("model.embed_tokens.weight", torch.ones(2, 2, dtype=torch.bfloat16))]
            out = list(wrapped(loader, types.SimpleNamespace(model="/models/dflash2"), ext_shared))
            self.assertEqual([k for k, _ in out], ["model.embed_tokens.weight"])
            self.assertEqual(target_qcfg._state().seen_passthrough_keys, set())

    def test_accessor_failure_and_unknown_tilde_path_preserve_target_hooks(self) -> None:
        torch, cfg_mod_cls, base_q, loader_cls, utq_cls = self._build_env()
        target_qcfg = utq_cls()
        target_qcfg.packaging_mode = "complete"
        loader = loader_cls()
        meta = types.SimpleNamespace(model="/models/target")

        class _RaisingVllmConfigModule:
            def get_current_vllm_config_or_none(self):
                raise RuntimeError("boom")

        for broken_mod in (types.SimpleNamespace(), _RaisingVllmConfigModule()):
            wrapped = self._run_hook(broken_mod, base_q, loader_cls, utq_cls)
            tgt = _FakeTargetModel()
            tgt.quant_config = target_qcfg
            tgt._raw_weights = [("model.embed_tokens.weight", torch.ones(2, 2, dtype=torch.bfloat16))]
            with self.assertRaisesRegex(ValueError, "Missing declared promoted INT8"):
                list(wrapped(loader, meta, tgt))

            ext = _FakeDFlash2Model()
            ext._raw_weights = [("model.layers.0.fc.weight", torch.zeros(2, 2, dtype=torch.bfloat16))]
            out = list(wrapped(loader, types.SimpleNamespace(model="/models/dflash2"), ext))
            self.assertEqual([k for k, _ in out], ["model.layers.0.fc.weight"])

        vcfg = types.SimpleNamespace(quant_config=target_qcfg, model_config=types.SimpleNamespace(model="/models/target"))
        wrapped_ok = self._run_hook(cfg_mod_cls(vcfg), base_q, loader_cls, utq_cls)
        tgt_same = _FakeTargetModel()
        tgt_same.quant_config = target_qcfg
        tgt_same._raw_weights = [("model.embed_tokens.weight", torch.ones(2, 2, dtype=torch.bfloat16))]
        with self.assertRaisesRegex(ValueError, "Missing declared promoted INT8"):
            list(wrapped_ok(loader, meta, tgt_same))

        tilde_vcfg = types.SimpleNamespace(
            model_config=types.SimpleNamespace(model="~nonexistent_utq_user_xyz/target/")
        )
        same_tilde = types.SimpleNamespace(model="~nonexistent_utq_user_xyz/target")
        diff_tilde = types.SimpleNamespace(model="~nonexistent_utq_user_xyz/draft")
        self.assertFalse(hooks._is_external_draft_model(_FakeTargetModel(), same_tilde, tilde_vcfg))
        self.assertTrue(hooks._is_external_draft_model(_FakeTargetModel(), diff_tilde, tilde_vcfg))


if __name__ == "__main__":
    unittest.main()
