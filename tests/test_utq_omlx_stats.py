# SPDX-License-Identifier: Apache-2.0
"""Tests for PR-0 oMLX install telemetry and shader loader compaction."""
from __future__ import annotations

import pathlib
import sys
import unittest

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import _native_mlx  # noqa: E402
from utq.mlx import omlx  # noqa: E402


class TestUtqPr0Foundation(unittest.TestCase):
    def test_get_omlx_install_stats_returns_copy(self) -> None:
        saved = dict(omlx._LAST_INSTALL_STATS)
        try:
            omlx._LAST_INSTALL_STATS.clear()
            omlx._LAST_INSTALL_STATS.update({"fused_enabled": True, "layers": 40, "dual_layers": 40})
            snap = omlx.get_omlx_install_stats()
            self.assertEqual(snap, {"fused_enabled": True, "layers": 40, "dual_layers": 40})
            snap["layers"] = 0
            self.assertEqual(omlx._LAST_INSTALL_STATS["layers"], 40)
        finally:
            omlx._LAST_INSTALL_STATS.clear()
            omlx._LAST_INSTALL_STATS.update(saved)

    def test_native_mlx_loc_headroom(self) -> None:
        loc = len(pathlib.Path(_native_mlx.__file__).read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 200)
        self.assertGreaterEqual(len(_native_mlx.MLX_SHADER_FILES), 18)

    def test_adapter_resets_stale_telemetry_on_disable_and_non_vlm(self) -> None:
        import tempfile
        from unittest import mock
        from utq._core.env import temporary_env

        saved = dict(omlx._LAST_INSTALL_STATS)
        try:
            omlx._set_install_stats(fused_enabled=True, layers=40, dual_layers=40, shared_fused=True)

            def _fake_loader(model_name, *, is_vlm):
                return (model_name, is_vlm)

            with temporary_env({"UTQ_OMLX_FUSED": "0"}):
                wrapped = omlx._adapter("0.8.7", _fake_loader)
                self.assertFalse(omlx.get_omlx_install_stats().get("fused_enabled"))
                self.assertFalse(wrapped._utq_fused_enabled)

            omlx._set_install_stats(fused_enabled=True, layers=40, dual_layers=40, shared_fused=True)
            with mock.patch.object(omlx, "_matches", return_value=True):
                wrapped_en = omlx._adapter("0.8.7", _fake_loader)
            with tempfile.TemporaryDirectory() as td:
                (pathlib.Path(td) / "utq_config.json").write_text("{}", encoding="utf-8")
                with mock.patch("utq.mlx.load", return_value=("stub_model", "stub_tok")):
                    res = wrapped_en(td, is_vlm=False)
                self.assertEqual(res, ("stub_model", "stub_tok"))
                st = omlx.get_omlx_install_stats()
                self.assertFalse(st.get("fused_enabled"))
                self.assertEqual(st.get("skip_reason"), "non-VLM model")
        finally:
            omlx._LAST_INSTALL_STATS.clear()
            omlx._LAST_INSTALL_STATS.update(saved)

    def test_install_telemetry_records_shared_hc_and_all_ple_modes(self) -> None:
        import types
        from unittest import mock

        class _Arr:
            dtype = "bf16"

            def __init__(self, shape=(256, 2048)):
                self.shape = shape
                self.ndim = len(shape)

            def __mod__(self, _v):
                return self

            def __sub__(self, _v):
                return self

            def __mul__(self, _v):
                return self

            def astype(self, _dt):
                return self

            def reshape(self, *s):
                return _Arr(s)

        class _Mx:
            bfloat16 = "bf16"

            @staticmethod
            def arange(_n):
                return _Arr()

            @staticmethod
            def compile(fn):
                return fn

        class _Mod(dict):
            def __getattr__(self, k):
                return self[k]

            def __setattr__(self, k, v):
                self[k] = v

            def eval(self):
                return self

            def __call__(self, *_a):
                return _Arr()

        class _Lin(_Mod):
            pass

        class _Sw(_Mod):
            pass

        class _PeSw(_Mod):
            pass

        class _NnLinear(_Mod):
            def __init__(self):
                self.weight = _Arr()

        class _Lang:
            class LanguageModel:
                pass

            class Qwen3_5MoeSparseMoeBlock(_Mod):
                def __call__(self, x):
                    return x

            class Qwen4ExpDecoderLayer(_Mod):
                pass

            class Qwen4ExpGatedResidual(_Mod):
                pass

            _VERIFIER = object()

        class _Verifier:
            def _feed_forward(self, ff, x):
                return x

        def _make_layer():
            block = _Lang.Qwen3_5MoeSparseMoeBlock()
            block.gate = _NnLinear()
            block.shared_expert = _Mod()
            block.shared_expert_gate = _Mod()
            block.switch_mlp = _Sw()
            block.top_k = 8
            block.num_experts = 256
            block.norm_topk_prob = True
            layer = _Lang.Qwen4ExpDecoderLayer()
            layer.mlp = block
            layer.attn_hyper_connection = _Lang.Qwen4ExpGatedResidual()
            layer.mlp_hyper_connection = _Lang.Qwen4ExpGatedResidual()
            return layer

        class _Router:
            @staticmethod
            def router_gemv(_w):
                return lambda _x: _Arr()

            @staticmethod
            def softmax_topk_rows(_logits, _k):
                return (_Arr(), _Arr())

            @staticmethod
            def fused_moe_combine(*_a):
                return _Arr()

        class _LiveRows:
            @staticmethod
            def paused():
                return types.SimpleNamespace(__enter__=lambda s: None, __exit__=lambda s, *a: False)

        def _cached(_m, _k, fn, depth=1):
            del depth
            return fn(_m)

        fake_omlx_route = types.SimpleNamespace(
            ExactSharedExpertPlan=object, routed_plan=lambda *_a: None, verifier_topk=None,
        )
        fake_shared = types.SimpleNamespace(SharedExpertPlan=object, _probe_matches=lambda *_a: True)
        fake_dual = types.SimpleNamespace(DualRate=type("DualRate", (), {}))
        fake_multi = types.SimpleNamespace(MultiRate=type("MultiRate", (), {}))
        fake_exact = types.SimpleNamespace(_prefill_aware_model=lambda base, _er: base)
        fake_nn = types.SimpleNamespace(Module=_Mod, Linear=_NnLinear)
        pkgs = {
            "mlx": types.SimpleNamespace(core=_Mx, nn=fake_nn),
            "mlx.core": _Mx,
            "mlx.nn": fake_nn,
            "mlx_vlm": types.ModuleType("mlx_vlm"),
            "mlx_vlm.models": types.ModuleType("mlx_vlm.models"),
            "mlx_vlm.models.qwen4_exp": types.ModuleType("mlx_vlm.models.qwen4_exp"),
            "mlx_vlm.models.qwen4_exp.language": _Lang,
            "omlx": types.ModuleType("omlx"),
            "omlx.patches": types.SimpleNamespace(live_rows=_LiveRows, qwen35_moe_router=_Router),
            "omlx.patches.live_rows": _LiveRows,
            "omlx.patches.qwen35_moe_router": _Router,
            "omlx.patches.module_cache": types.SimpleNamespace(cached_per_module=_cached),
            "utq.mlx.dual_rate": fake_dual,
            "utq.mlx.exact_verify": fake_exact,
            "utq.mlx.multi_rate": fake_multi,
            "utq.mlx.omlx_route": fake_omlx_route,
            "utq.mlx.shared_expert": fake_shared,
        }
        for name in ("mlx_vlm", "mlx_vlm.models", "mlx_vlm.models.qwen4_exp", "omlx"):
            pkgs[name].__path__ = []
        pkgs["mlx_vlm.models.qwen4_exp"].language = _Lang
        pkgs["omlx"].patches = pkgs["omlx.patches"]

        cases = [
            (("emb", object()), False, {}, {}, "resident_fp8", True),
            (None, True, {}, {}, "resident_fp8", True),
            (None, False, {"resident": True}, {}, "resident_int8", True),
            (None, False, {"resident": False}, {}, "mmap_int8", False),
            (None, False, {}, {"resident": True}, "resident_nf4", True),
            (None, False, {}, {"resident": False}, "mmap_nf4", False),
            (None, False, {}, {}, "default", False),
        ]
        saved = dict(omlx._LAST_INSTALL_STATS)
        try:
            for resident_val, fp8_flag, i8_st, n4_st, expected_mode, expected_res in cases:
                with self.subTest(expected_mode=expected_mode, fp8_flag=fp8_flag):
                    layers = [_make_layer() for _ in range(40)]
                    lm = _Lang.LanguageModel()
                    lm.lm_head = _Lin()
                    lm.model = types.SimpleNamespace(layers=layers)
                    lm.named_modules = lambda: [(f"l{i}", _Lin()) for i in range(221)]
                    model = types.SimpleNamespace(language_model=lm)
                    if fp8_flag:
                        model._utq_fp8_ple_resident = True
                    if i8_st:
                        model._utq_int8_ple_stats = i8_st
                    if n4_st:
                        model._utq_nf4_ple_stats = n4_st
                    hc_list = [({}, "k", "v"), ({}, "k2", "v2")]
                    res_tbl = (_Mod(), object()) if resident_val is not None else None
                    with (
                        mock.patch.dict(sys.modules, pkgs),
                        mock.patch.object(sys.modules["utq.mlx"], "UTQMLXLinear", _Lin, create=True),
                        mock.patch.object(
                            sys.modules["utq.mlx"], "UTQMLXPerExpertSwitchGLU", _PeSw, create=True
                        ),
                        mock.patch.object(sys.modules["utq.mlx"], "UTQMLXSwitchGLU", _Sw, create=True),
                        mock.patch.object(omlx, "_check_runtime", return_value=_Verifier()),
                        mock.patch.object(omlx, "_gdn_plans", return_value=[]),
                        mock.patch.object(omlx, "_resident_table", return_value=res_tbl),
                        mock.patch.object(omlx._aux_bind, "is_dense_bf16_residual", return_value=False),
                        mock.patch.object(omlx._aux_bind, "promote_omlx_int8_hc", return_value=hc_list),
                        self.assertLogs(omlx._LOG, level="INFO") as logs,
                    ):
                        omlx._install(model)
                    st = omlx.get_omlx_install_stats()
                    self.assertFalse(st["shared_fused"])
                    self.assertEqual(st["hc_promoted"], 2)
                    self.assertEqual(st["ple_mode"], expected_mode)
                    self.assertEqual(st["resident_ple"], expected_res)
                    joined = "\n".join(logs.output)
                    self.assertIn("shared_fused=False", joined)
                    self.assertIn("hc_promoted=2", joined)
                    self.assertIn(f"ple_mode={expected_mode}", joined)
        finally:
            omlx._LAST_INSTALL_STATS.clear()
            omlx._LAST_INSTALL_STATS.update(saved)


if __name__ == "__main__":
    unittest.main()
