# SPDX-License-Identifier: Apache-2.0
"""MLX bind, sparse dispatch, scoped Ultra scheduling and optional oMLX contracts."""
from __future__ import annotations

import functools
import math
from types import SimpleNamespace
import unittest
from unittest import mock

from utq._core.env import temporary_env
from utq.mlx import kernels, omlx_contracts
from utq.mlx.moe_ops import _default_prefill_rows, _use_grouped_prefill
from utq.mlx.nax_moe import _can_use_nax_switch_glu_prefill
from utq.mlx.skeleton import _infer_switch_glu_activation
from utq_mlx_fixtures import HAS_MLX, HAS_MLX_LM


class _Vector(list):
    dtype = "float32"

    @property
    def shape(self):
        return (len(self),)

    def tolist(self):
        return list(self)


class LimitedSwiGLU:
    def __init__(self, fault=None, limit=10.0):
        self.limit = limit
        self.fault = fault

    def __call__(self, up, gate):
        if self.fault == "swap":
            up, gate = gate, up
        if self.fault == "raise":
            raise RuntimeError("unsupported input")
        values = _Vector()
        for u, g in zip(up, gate):
            if self.fault != "upper":
                g = min(g, self.limit)
            if self.fault == "symmetric":
                g = max(g, -self.limit)
            if self.fault != "up-negative":
                u = max(-self.limit, u)
            if self.fault != "up-positive":
                u = min(self.limit, u)
            values.append(g * u / (1 + math.exp(-g)))
        if self.fault == "nan":
            values[0] = math.nan
        return values[:-1] if self.fault == "shape" else values


class TestBindAndDispatch(unittest.TestCase):
    def test_limited_contract(self):
        fake = SimpleNamespace(float32="float32", array=lambda seq, dtype: _Vector(seq))
        with mock.patch("utq.mlx._require_mlx", return_value=(fake, None)):
            for limit in (0.5, 7.0, 10.0, 70.0, 100.0, 1000.0):
                target = SimpleNamespace(activation=LimitedSwiGLU(limit=limit))
                self.assertEqual(_infer_switch_glu_activation(target), (1, limit, 0.0, None))
            cases = [LimitedSwiGLU(f) for f in ("swap", "upper", "symmetric", "up-negative", "up-positive",
                                               "raise", "nan", "shape")]
            cases.extend(LimitedSwiGLU(limit=value) for value in (0, -1, math.nan, math.inf, None))
            cases.append(lambda up, gate: up * gate)
            for activation in cases:
                target = SimpleNamespace(activation=activation)
                self.assertEqual(_infer_switch_glu_activation(target), (None, None, None, activation))
        ds = type("DeepseekV41SwiGLU", (), {"limit": 10.0})()
        self.assertEqual(_infer_switch_glu_activation(SimpleNamespace(activation=ds)), (1, 10.0, 0.0, None))

    def test_grouped_prefill_density_and_overrides(self):
        for rows in (16, 32, 48, 63, 64, 128):
            self.assertEqual(_use_grouped_prefill(rows, rows * 8, 128, None, 2.0), rows >= 64)
        for experts, top_k, minimum in ((64, 8, 32), (128, 8, 64), (256, 8, 128), (288, 8, 128), (288, 6, 171)):
            self.assertEqual(_default_prefill_rows(experts, top_k), minimum)
            for rows in (16, 24, 32, 48, 64, minimum - 1, minimum):
                self.assertEqual(_use_grouped_prefill(rows, rows * top_k, experts, None, 2.0), rows >= minimum)
        self.assertTrue(_use_grouped_prefill(32, 256, 128, 32, 2.0))
        self.assertTrue(_use_grouped_prefill(16, 128, 128, None, 1.0))
        self.assertFalse(_use_grouped_prefill(64, 512, 128, None, 5.0))
        self.assertTrue(_use_grouped_prefill(16, 32, 16, None, 2.0))
        mx = SimpleNamespace(bfloat16="bf16", float16="f16")
        with mock.patch("utq.mlx.nax_moe._nax_moe_enabled", return_value=True):
            for slots in (128, 256, 512, 1023, 1024):
                result = _can_use_nax_switch_glu_prefill(
                    mx, slots=slots, out_dtype="bf16", g_lm=True, u_lm=True, d_lm=True,
                    can_fuse_gu=True, gpad_n=512, dpad_n=2048,
                )
                self.assertEqual(result, slots >= 1024)

    @unittest.skipUnless(HAS_MLX, "requires opt-in MLX Metal")
    def test_per_expert_plans_use_sparse_decode(self):
        import mlx.core as core
        from utq.mlx import UTQMLXPerExpertSwitchGLU

        signs = core.zeros((4,), dtype=core.uint32)
        for banks, experts, rows in ((2, 128, 24), (2, 256, 32), (2, 288, 64), (4, 128, 32)):
            rates = [3 + e % banks for e in range(experts)]
            spec = dict(trellis_flat=core.zeros((sum(rates) * 256,), core.uint32),
                        expert_bpw_x2=rates, expert_codebook_id=[0] * experts, s_u=signs,
                        s_row=core.full((experts, 128), 0.01))
            switch = UTQMLXPerExpertSwitchGLU(spec, spec, spec, layout="lane_major")
            x = core.ones((1, rows, 128), core.bfloat16)
            ids = (core.arange(rows * 8, dtype=core.uint32) % experts).reshape(1, rows, 8)
            core.eval(switch(x[:, :1], ids[:, :1]))
            plan = switch._dual_rate if banks == 2 else switch._multi_rate
            self.assertIsNotNone(plan)
            prefill = "_prefill" if banks == 2 else "_run_prefill"
            with mock.patch.object(plan, prefill, side_effect=AssertionError("premature grouped prefill")):
                out = switch(x, ids)
                self.assertTrue(core.all(core.isfinite(out)).item())

    @unittest.skipUnless(HAS_MLX_LM, "requires opt-in MLX Metal")
    def test_installed_glm_activation_and_c1(self):
        import mlx.core as core
        from utq.mlx import UTQMLXSwitchGLU
        try:
            from mlx_vlm.models.glm5_next.language import LimitedSwiGLU as GlmActivation
        except ImportError:
            self.skipTest("requires mlx-vlm GLM")
        for limit in (70.0, 80.0, 100.0, 1000.0):
            target = SimpleNamespace(activation=GlmActivation(limit))
            self.assertEqual(_infer_switch_glu_activation(target), (1, limit, 0.0, None))
        args = _infer_switch_glu_activation(SimpleNamespace(activation=GlmActivation(10.0)))
        self.assertEqual(args, (1, 10.0, 0.0, None))
        proj = (core.zeros((2, 4, 16, 24), core.uint32), core.ones((2, 128)), core.zeros((4,), core.uint32), 0)
        sw = UTQMLXSwitchGLU(*proj, *proj, *proj, act_mode=args[0], swiglu_limit=args[1], activation=args[3])
        x = core.ones((1, 1, 128), core.bfloat16)
        ids = core.array([[[0, 1]]], core.uint32)
        self.assertTrue(sw._can_c1_fast(x, ids, sw._validated_geom))
        self.assertTrue(core.all(core.isfinite(sw(x, ids))).item())
        self.assertIsNotNone(sw._dec_box.plan)


mx = SimpleNamespace(async_eval=mock.Mock(), concatenate=lambda xs: xs[-1])


class _Text:
    def __init__(self):
        self.layers = [lambda x: x] * 7

    def __call__(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
            mx.async_eval(inputs)
        return inputs


def _finish(output):
    return output


class _Attention:
    def _attend(self, x):
        outputs = []
        for _ in range(x.shape[1]):
            if x.shape[1] > 1:
                mx.async_eval(x)
            outputs.append(x)
        return _finish(mx.concatenate(outputs))


class TestUltraStride(unittest.TestCase):
    def test_tagged_only_and_short_inputs(self):
        text, other = _Text(), _Text()
        model = SimpleNamespace(model=text)
        with mock.patch.object(kernels, "_is_ultra_apple_gpu", return_value=False):
            self.assertFalse(kernels._install_ultra_decode_stride(mx, model))
        with (mock.patch.object(kernels, "_is_ultra_apple_gpu", return_value=True),
              temporary_env({"UTQ_MLX_DISABLE_ULTRA_CMD_BATCH": "0"})):
            self.assertTrue(kernels._install_ultra_decode_stride(mx, model))
            self.assertTrue(kernels._install_ultra_decode_stride(mx, model))
            for target, shape, calls in ((text, (1, 1), 2), (text, (2, 8), 2), (text, (1, 17), 7),
                                         (text, (1, 0), 7), (other, (1, 1), 7)):
                x = SimpleNamespace(shape=shape)
                mx.async_eval.reset_mock()
                self.assertIs(target(x), x)
                self.assertEqual(mx.async_eval.call_count, calls)
            with temporary_env({"UTQ_MLX_DISABLE_ULTRA_CMD_BATCH": "1"}):
                mx.async_eval.reset_mock()
                text(SimpleNamespace(shape=(1, 1)))
                self.assertEqual(mx.async_eval.call_count, 7)

    def test_attn_and_live_globals(self):
        attn = _Attention()
        inner = SimpleNamespace(layers=[SimpleNamespace(attn=attn)])
        with (mock.patch.object(kernels, "_is_ultra_apple_gpu", return_value=True),
              temporary_env({"UTQ_MLX_DISABLE_ULTRA_CMD_BATCH": "0"})):
            self.assertTrue(kernels._install_ultra_decode_stride(mx, inner))
            x = SimpleNamespace(shape=(1, 4, 16))
            mx.async_eval.reset_mock()
            with mock.patch(__name__ + "._finish", return_value="patched"):
                self.assertEqual(attn._attend(x), "patched")
            mx.async_eval.assert_called_once_with(x, x, x)
            self.assertIs(attn._attend(x), x)

    def test_attention_groups_and_no_global_patch(self):
        attn = _Attention()
        inner = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
        original = mx.async_eval
        with (mock.patch.object(kernels, "_is_ultra_apple_gpu", return_value=True),
              temporary_env({"UTQ_MLX_DISABLE_ULTRA_CMD_BATCH": "0"})):
            self.assertTrue(kernels._install_ultra_decode_stride(mx, inner))
            mx.async_eval.reset_mock()
            x = SimpleNamespace(shape=(1, 5, 16))
            self.assertIs(attn._attend(x), x)
            original.assert_called_once_with(x, x, x)
            self.assertIs(mx.async_eval, original)


class TestContracts(unittest.TestCase):
    def test_qwen_runtime_requires_consumed_calls(self):
        class Verifier:
            def _feed_forward(self, feed_forward, x):
                return x

            def _linear(self, layer, x):
                return x

        op = SimpleNamespace(__call__=lambda *args, **kw: None)
        lang = SimpleNamespace(Qwen4ExpDecoderLayer=op, Qwen3_5MoeSparseMoeBlock=op, LanguageModel=op,
                               Qwen4ExpGatedResidual=op, _VERIFIER=Verifier())
        router = SimpleNamespace(router_gemv=lambda weight: None, softmax_topk_rows=lambda logits, k: None,
                                 fused_moe_combine=lambda routed, scores, shared, gate: None)
        self.assertIs(omlx_contracts.check_runtime(lang, router), lang._VERIFIER)
        lang._QWEN4_BATCH_INVARIANT_FORWARD = lang._VERIFIER
        del lang._VERIFIER
        lang.Qwen4ExpDecoderLayer = SimpleNamespace(__call__=lambda self, h, ids, mask, cache, pos: None)
        lang.Qwen4ExpGatedResidual = SimpleNamespace(__call__=lambda self, x: None)
        lang.Qwen4ExpSparseMoeBlock = SimpleNamespace(__call__=lambda self, x: None)
        self.assertIs(omlx_contracts.check_runtime(lang, router), lang._QWEN4_BATCH_INVARIANT_FORWARD)
        with mock.patch.object(lang.Qwen4ExpSparseMoeBlock, "__call__", lambda self, x, required: None):
            with self.assertRaises(omlx_contracts.ContractError):
                omlx_contracts.check_runtime(lang, router)
        router.softmax_topk_rows = lambda logits, k, required: None
        with self.assertRaises(omlx_contracts.ContractError):
            omlx_contracts.check_runtime(lang, router)

    def test_ds41_optional_decode_and_core(self):
        def fn(*args, **kwargs):
            pass

        core = SimpleNamespace(
            ModelConfig=SimpleNamespace(from_dict=fn), Model=fn, MoE=SimpleNamespace(__call__=fn),
            project_logits=fn, supported=fn, set_module=fn, Processor=fn, mapped=fn, source_quantization_spec=fn,
            repack_weight=fn, TensorFile=fn, decode_array=fn, DiskEngramEmbedding=fn, EngramPrefetch=fn,
            quantize_activation=fn, QuantizedProjection=fn,
        )
        names = ("config", "model", "language", "head", "decode_fused", "loading", "processing",
                 "convert", "storage", "quantization")
        mods = dict.fromkeys(names, core)
        omlx_contracts.check_ds41(mods, fused=False)
        with self.assertRaises(omlx_contracts.ContractError) as optional:
            omlx_contracts.check_ds41(mods, fused=True)
        self.assertFalse(optional.exception.core)
        class Decode:
            MXFP4 = 1
            MAX_ROWS = 8
            _const = staticmethod(functools.cache(lambda arg: arg))
            _route_kernel = staticmethod(functools.cache(lambda: None))
            DL = SimpleNamespace(kernel=functools.lru_cache(maxsize=4)(lambda op: op))

            def __getattr__(self, name):
                return fn

        decode = Decode()
        mods.update(decode_fused=decode, decode_moe=decode, decode_nax=decode)
        core.pack_activation = fn
        omlx_contracts.check_ds41(mods, fused=True)
        decode._route_kernel = functools.cache(lambda required: required)
        with self.assertRaises(omlx_contracts.ContractError) as drift:
            omlx_contracts.check_ds41(mods, fused=True)
        self.assertFalse(drift.exception.core)
        mods["decode_fused"] = core
        core.supported = lambda block: False
        with self.assertRaises(omlx_contracts.ContractError) as required:
            omlx_contracts.check_ds41(mods, fused=False)
        self.assertTrue(required.exception.core)
