# SPDX-License-Identifier: Apache-2.0
"""Regression tests for UTQ vLLM overlay MTP draft weight loading and stream scoping."""
from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

_TENSORS = {
    "model.language_model.layers.0.mlp.experts.gate_proj": {"kind": "moe"},
    "model.language_model.layers.0.mlp.experts.up_proj": {"kind": "moe"},
    "model.language_model.layers.0.mlp.experts.down_proj": {"kind": "moe"},
    "model.language_model.layers.0.mlp.shared_expert.gate_proj": {"kind": "dense"},
    "model.language_model.layers.0.mlp.shared_expert.up_proj": {"kind": "dense"},
    "model.language_model.layers.0.mlp.shared_expert.down_proj": {"kind": "dense"},
}

_REMAPPED_MTP_WEIGHTS = [
    ("layers.0.mlp.experts.gate_up_proj", "w13"),
    ("layers.0.mlp.experts.down_proj", "w2"),
    ("layers.0.mlp.shared_expert.down_proj.weight", "sh_dn"),
    ("layers.0.mlp.shared_expert.gate_proj.weight", "sh_g"),
    ("layers.0.mlp.shared_expert.up_proj.weight", "sh_u"),
]


class TestUtqOverlayMtpDraftWeightTransform(unittest.TestCase):
    """Guard: overlay stream bypass is scoped strictly to the active matching stream."""

    def _make_overlay_qcfg(self, model_dir: str = "/ckpt/a", base_dir: str = "/base/a", tensors=None):
        from utq.vllm import UTQConfig

        return UTQConfig(
            packaging_mode="overlay",
            model_dir=model_dir,
            base_model_dir=base_dir,
            base_safetensors_files=["base.safetensors"],
            tensors=_TENSORS if tensors is None else tensors,
        )

    def _build_hook(self, active_qcfg, orig_fn):
        from utq.vllm import UTQConfig
        from utq.vllm.hooks import _prepare_utq_overlay_loader_hook

        class FakeDefaultModelLoader:
            get_all_weights = orig_fn

        fake_vllm_cfg = types.SimpleNamespace(
            get_current_vllm_config_or_none=lambda: types.SimpleNamespace(quant_config=active_qcfg)
        )
        fake_loader_mod = types.SimpleNamespace(DefaultModelLoader=FakeDefaultModelLoader)
        fake_ml_pkg = types.SimpleNamespace(default_loader=fake_loader_mod)
        fake_me_pkg = types.SimpleNamespace(model_loader=fake_ml_pkg)
        fake_vllm_pkg = types.SimpleNamespace(config=fake_vllm_cfg, model_executor=fake_me_pkg)
        modules = {
            "vllm": fake_vllm_pkg,
            "vllm.config": fake_vllm_cfg,
            "vllm.model_executor": fake_me_pkg,
            "vllm.model_executor.model_loader": fake_ml_pkg,
            "vllm.model_executor.model_loader.default_loader": fake_loader_mod,
        }
        with mock.patch.dict(sys.modules, modules):
            plan = _prepare_utq_overlay_loader_hook(UTQConfig)
        self.assertIsNotNone(plan)
        _, _, wrapped = plan
        return FakeDefaultModelLoader(), wrapped, modules

    def test_draft_quant_config_preserves_remapped_mtp_weights_during_active_stream(self) -> None:
        target_qcfg = self._make_overlay_qcfg()
        draft_qcfg = self._make_overlay_qcfg()

        def _orig(_loader):
            yield ("model.language_model.layers.0.mlp.shared_expert.down_proj.weight", "dropped_backbone")
            for k, v in _REMAPPED_MTP_WEIGHTS:
                yield (f"mtp.{k}", v)

        loader, wrapped, modules = self._build_hook(target_qcfg, _orig)

        def _remap_mtp(stream):
            for name, tensor in stream:
                if name.startswith("mtp."):
                    yield (name[len("mtp."):], tensor)

        fake_st = types.SimpleNamespace(safe_open=mock.MagicMock())
        with mock.patch.dict(sys.modules, {**modules, "safetensors": fake_st}):
            gen = wrapped(loader)
            # Unconsumed generator must not activate bypass yet
            self.assertEqual(target_qcfg._state().active_overlay_stream_depth, 0)
            kept = list(draft_qcfg._make_weights_transform()(_remap_mtp(gen)))
            self.assertEqual([k for k, _ in kept], [k for k, _ in _REMAPPED_MTP_WEIGHTS])
            # After completion, depth must return to 0 and subsequent raw weights must be filtered
            self.assertEqual(target_qcfg._state().active_overlay_stream_depth, 0)
            post = list(draft_qcfg._make_weights_transform()(_REMAPPED_MTP_WEIGHTS))
            self.assertEqual(post, [])

    def test_unrelated_overlay_config_cannot_borrow_active_stream_bypass(self) -> None:
        active_qcfg = self._make_overlay_qcfg(model_dir="/ckpt/a", base_dir="/base/a")
        unrelated_qcfg = self._make_overlay_qcfg(model_dir="/ckpt/b", base_dir="/base/b")

        def _orig(_loader):
            yield ("mtp.layers.0.mlp.shared_expert.down_proj.weight", "sh_dn")
            yield ("mtp.layers.0.mlp.experts.down_proj", "w2")

        loader, wrapped, modules = self._build_hook(active_qcfg, _orig)
        fake_st = types.SimpleNamespace(safe_open=mock.MagicMock())
        with mock.patch.dict(sys.modules, {**modules, "safetensors": fake_st}):
            gen = wrapped(loader)
            first = next(gen)
            self.assertEqual(first[0], "mtp.layers.0.mlp.shared_expert.down_proj.weight")
            self.assertEqual(active_qcfg._state().active_overlay_stream_depth, 1)
            # Unrelated overlay config must still filter replaced weights while active_qcfg streams
            filtered = list(unrelated_qcfg._make_weights_transform()(_REMAPPED_MTP_WEIGHTS))
            self.assertEqual(filtered, [])
            gen.close()
            self.assertEqual(active_qcfg._state().active_overlay_stream_depth, 0)

    def test_no_leak_across_eager_lazy_close_unconsumed_and_complete_lifecycles(self) -> None:
        # (a) Eager failure in orig_get_all_weights
        q_eager = self._make_overlay_qcfg()

        def _fail_eager(_loader):
            raise RuntimeError("eager boom")

        loader, wrapped, modules = self._build_hook(q_eager, _fail_eager)
        with mock.patch.dict(sys.modules, modules):
            with self.assertRaises(RuntimeError):
                wrapped(loader)
            self.assertEqual(q_eager._state().active_overlay_stream_depth, 0)
            self.assertEqual(list(q_eager._make_weights_transform()(_REMAPPED_MTP_WEIGHTS)), [])

        # (b) Lazy failure during iteration
        q_lazy = self._make_overlay_qcfg()

        def _fail_lazy(_loader):
            yield ("mtp.layers.0.mlp.experts.down_proj", "w2")
            raise RuntimeError("lazy boom")

        loader, wrapped, modules = self._build_hook(q_lazy, _fail_lazy)
        fake_st = types.SimpleNamespace(safe_open=mock.MagicMock())
        with mock.patch.dict(sys.modules, {**modules, "safetensors": fake_st}):
            gen = wrapped(loader)
            with self.assertRaises(RuntimeError):
                list(gen)
            self.assertEqual(q_lazy._state().active_overlay_stream_depth, 0)
            self.assertEqual(list(q_lazy._make_weights_transform()(_REMAPPED_MTP_WEIGHTS)), [])

        # (c) Early gen.close() and (d) unconsumed generator
        q_close = self._make_overlay_qcfg()

        def _two_items(_loader):
            yield ("mtp.layers.0.mlp.experts.down_proj", "w2")
            yield ("mtp.layers.0.mlp.shared_expert.down_proj.weight", "sh_dn")

        loader, wrapped, modules = self._build_hook(q_close, _two_items)
        with mock.patch.dict(sys.modules, {**modules, "safetensors": fake_st}):
            unconsumed = wrapped(loader)
            self.assertEqual(q_close._state().active_overlay_stream_depth, 0)
            self.assertEqual(list(q_close._make_weights_transform()(_REMAPPED_MTP_WEIGHTS)), [])
            unconsumed.close()

            gen = wrapped(loader)
            _ = next(gen)
            self.assertEqual(q_close._state().active_overlay_stream_depth, 1)
            gen.close()
            self.assertEqual(q_close._state().active_overlay_stream_depth, 0)
            self.assertEqual(list(q_close._make_weights_transform()(_REMAPPED_MTP_WEIGHTS)), [])


if __name__ == "__main__":
    unittest.main()
