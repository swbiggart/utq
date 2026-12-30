# SPDX-License-Identifier: Apache-2.0
"""Offline Metal 3.2/4.0 compile and live MLX parity tests for fused shared-expert decode/verify."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

UTQ_PY = Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._native_mlx import load_mlx_shader  # noqa: E402
from utq_mlx_fixtures import HAS_MLX  # noqa: E402


def _shared_gu_src(cb_id: int, rate_x2: int, sk: int) -> str:
    specs = "bfloat x,uint signs,uint wg,float srg,uint wu,float sru,half lut_f16"
    args = [f"const device {t}* {n} [[buffer({i})]]" for i, (t, n) in enumerate(s.split() for s in specs.split(","))]
    args.append(f"device bfloat* out [[buffer({len(args)})]]")
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    for n in ("thread_index_in_threadgroup", "simdgroup_index_in_threadgroup", "thread_index_in_simdgroup"):
        args.append(f"uint {n} [[{n}]]")
    return (
        f"kernel void sh_gu_{cb_id}_{rate_x2}_{sk}({', '.join(args)}) {{\n"
        f"constexpr int CB_ID={cb_id}, RATE_X2={rate_x2}, SK={sk}, H=2048, I=512;\n"
        + load_mlx_shader("_UTQ_MLX_SHARED_GU_SRC")
        + "\n}\n"
    )


def _shared_dn_src(cb_id: int, rate_x2: int, sk: int) -> str:
    specs = "bfloat h,uint signs,uint wd,float srd,bfloat x_orig,bfloat gate_w,bfloat routed,bfloat scores,half lut_f16"
    args = [f"const device {t}* {n} [[buffer({i})]]" for i, (t, n) in enumerate(s.split() for s in specs.split(","))]
    args.append(f"device bfloat* out [[buffer({len(args)})]]")
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    for n in ("thread_index_in_threadgroup", "simdgroup_index_in_threadgroup", "thread_index_in_simdgroup"):
        args.append(f"uint {n} [[{n}]]")
    return (
        f"kernel void sh_dn_{cb_id}_{rate_x2}_{sk}({', '.join(args)}) {{\n"
        f"constexpr int CB_ID={cb_id}, RATE_X2={rate_x2}, SK={sk}, H=2048, I=512, TOPK=8;\n"
        + load_mlx_shader("_UTQ_MLX_SHARED_DN_COMBINE_SRC")
        + "\n}\n"
    )


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("xcrun"), "requires Xcode Metal toolchain")
class TestSharedExpertCompile(unittest.TestCase):
    def test_metal32_and_metal40_compile_zero_warnings(self) -> None:
        compiler = ["xcrun", "-sdk", "macosx", "metal"]
        if subprocess.run(compiler + ["--version"], capture_output=True).returncode:
            self.skipTest("Metal compiler unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "shared_expert_unit.metal"
            code = "#include <metal_stdlib>\nusing namespace metal;\n" + load_mlx_shader("_UTQ_MLX_LM_HEADER")
            for cb_id, rate_x2 in ((0, 6), (1, 8), (2, 8), (2, 9), (2, 10)):
                code += "\n" + _shared_gu_src(cb_id, rate_x2, 8)
                code += "\n" + _shared_gu_src(cb_id, rate_x2, 16)
                code += "\n" + _shared_dn_src(cb_id, rate_x2, 4)
            src.write_text(code, encoding="utf-8")
            for std, ver in (("metal3.2", "15.0"), ("metal4.0", "26.0")):
                cmd = compiler + [
                    f"-std={std}", f"-mmacosx-version-min={ver}", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-c", str(src), "-o", str(src.with_suffix(".air")),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)


@unittest.skipUnless(importlib.util.find_spec("mlx") is not None, "requires mlx")
class TestSharedExpertLiveParity(unittest.TestCase):
    @unittest.skipUnless(HAS_MLX, "requires opt-in MLX Metal")
    def test_shared_activation_probe_across_scales(self):
        import mlx.core as mx
        import mlx.nn as nn
        from utq.mlx import UTQMLXLinear
        from utq.mlx.layout import transcode_to_lane_major
        from utq.mlx.shared_expert import SharedExpertPlan, _probe_matches

        mx.random.seed(37)
        signs = mx.zeros((8,), dtype=mx.uint32)

        def linear(scale):
            tr = mx.random.randint(0, 1 << 30, (8, 32, 24), dtype=mx.uint32)
            return UTQMLXLinear(transcode_to_lane_major(tr), mx.full((256,), scale), signs, 0, layout="lane_major")

        class Shared(nn.Module):
            def __call__(self, x):
                return self.down_proj(self.activation(self.gate_proj(x)) * self.up_proj(x))

        for scale in (0.001, 0.01, 0.1):
            block = nn.Module()
            block.shared_expert = sh = Shared()
            sh.gate_proj, sh.up_proj, sh.down_proj = (linear(scale) for _ in range(3))
            block.shared_expert_gate = nn.Linear(256, 1, bias=False)
            block.shared_expert_gate.weight = mx.zeros((1, 256), dtype=mx.bfloat16)
            plan = SharedExpertPlan(block, UTQMLXLinear, nn.Linear)
            sh.activation = nn.silu
            plan.verify(block)
            ref = mx.full((256,), scale)
            self.assertFalse(_probe_matches(mx, ref * 1.05, ref))
            for activation in (nn.gelu, nn.relu):
                sh.activation = activation
                with self.subTest(scale=scale, fn=activation), self.assertRaisesRegex(ValueError, "shared term"):
                    plan.verify(block)

    def test_fused_shared_expert_verify_and_row_invariance(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from utq.mlx import UTQMLXLinear
        from utq.mlx.layout import transcode_to_lane_major
        from utq.mlx.shared_expert import SharedExpertPlan

        if not mx.metal.is_available():
            self.skipTest("requires Apple Silicon Metal GPU")

        mx.random.seed(7)
        cb_id, rate_x2 = 2, 9
        su_in = mx.random.randint(0, 1 << 30, (2048 // 32,), dtype=mx.uint32)
        su_dn = mx.random.randint(0, 1 << 30, (512 // 32,), dtype=mx.uint32)

        def _mk_lin(out_f: int, in_f: int, su: object) -> object:
            tw = transcode_to_lane_major(
                mx.random.randint(0, 1 << 30, (out_f // 32, in_f // 8, 4 * rate_x2), dtype=mx.uint32)
            )
            return UTQMLXLinear(
                tw, mx.full((out_f,), 0.03, dtype=mx.float32), su, cb_id,
                orig_shape=(out_f, in_f), layout="lane_major",
            )

        class _Shared(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = _mk_lin(512, 2048, su_in)
                self.up_proj = _mk_lin(512, 2048, su_in)
                self.down_proj = _mk_lin(2048, 512, su_dn)

            def __call__(self, x: object) -> object:
                return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

        class _Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.shared_expert = _Shared()
                self.shared_expert_gate = nn.Linear(2048, 1, bias=False)
                self.shared_expert_gate.weight = (mx.random.normal((1, 2048)) * 0.05).astype(mx.bfloat16)

        blk = _Block()
        plan = SharedExpertPlan(blk, UTQMLXLinear, nn.Linear)
        self.assertTrue(plan.matches(blk))
        plan.verify(blk)

        other = _Block()
        other.top_k = 3
        other.shared_expert_gate = nn.Linear(384, 1, bias=False)
        other.shared_expert_gate.weight = mx.full((1, 384), 0.001, dtype=mx.bfloat16)
        other.shared_expert.gate_proj = _mk_lin(256, 384, su_in[:12])
        other.shared_expert.up_proj = _mk_lin(256, 384, other.shared_expert.gate_proj.s_u)
        other.shared_expert.down_proj = _mk_lin(384, 256, su_dn[:8])
        alternate = SharedExpertPlan(other, UTQMLXLinear, nn.Linear)
        self.assertNotEqual(plan.template, alternate.template)
        alternate.verify(other)
        other.top_k = 4
        self.assertFalse(alternate.matches(other))

        if importlib.util.find_spec("mlx_lm") is not None:
            from types import SimpleNamespace
            from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock
            from utq.mlx.shared_expert import install_shared_experts

            args = SimpleNamespace(hidden_size=384, moe_intermediate_size=256, shared_expert_intermediate_size=256,
                                   num_experts=4, num_experts_per_tok=3, norm_topk_prob=True)
            block = Qwen3NextSparseMoeBlock(args)
            block.set_dtype(mx.bfloat16)
            block.shared_expert, block.shared_expert_gate = other.shared_expert, other.shared_expert_gate
            block.eval()
            model = SimpleNamespace(layers=[SimpleNamespace(mlp=block)])
            x = mx.random.normal((1, 1, 384), dtype=mx.bfloat16)
            expected = block(x)
            self.assertEqual(install_shared_experts(model, UTQMLXLinear, nn.Linear), 1)
            self.assertTrue(mx.allclose(block(x), expected, rtol=2e-2, atol=2e-2).item())

        # Reject padded physical K != 2048 and shortened s_row
        tw_pad = transcode_to_lane_major(
            mx.random.randint(0, 1 << 30, (512 // 32, 2176 // 8, 4 * rate_x2), dtype=mx.uint32)
        )
        su_pad = mx.random.randint(0, 1 << 30, (2176 // 32,), dtype=mx.uint32)
        bad_pad = _Block()
        bad_pad.shared_expert.gate_proj = UTQMLXLinear(
            tw_pad, mx.full((512,), 0.03, dtype=mx.float32), su_pad, cb_id,
            orig_shape=(512, 2048), layout="lane_major",
        )
        bad_pad.shared_expert.up_proj = UTQMLXLinear(
            tw_pad, mx.full((512,), 0.03, dtype=mx.float32), su_pad, cb_id,
            orig_shape=(512, 2048), layout="lane_major",
        )
        self.assertIsNone(SharedExpertPlan.try_create(bad_pad, UTQMLXLinear, nn.Linear))

        bad_sr = _Block()
        bad_sr.shared_expert.down_proj.s_row = mx.full((1024,), 0.03, dtype=mx.float32)
        self.assertIsNone(SharedExpertPlan.try_create(bad_sr, UTQMLXLinear, nn.Linear))

        # In-place s_row[:] = 0 mutation must update compiled execution immediately
        x1 = (mx.random.normal((1, 1, 2048)) * 0.5).astype(mx.bfloat16)
        r1 = mx.zeros((1, 1, 8, 2048), dtype=mx.bfloat16)
        s1 = mx.full((1, 1, 8), 0.125, dtype=mx.bfloat16)
        compiled = mx.compile(lambda inp, *w: plan.run(inp, r1, s1, w))
        y_before = compiled(x1, *plan.live_weights(blk))
        mx.eval(y_before)
        self.assertGreater(float(mx.max(mx.abs(y_before.astype(mx.float32))).item()), 0.0)
        blk.shared_expert.down_proj.s_row[:] = 0.0
        mx.eval(blk.shared_expert.down_proj.s_row)
        y_after = compiled(x1, *plan.live_weights(blk))
        mx.eval(y_after)
        self.assertEqual(float(mx.max(mx.abs(y_after.astype(mx.float32))).item()), 0.0)

        # Same-shard signs_alias sharing between routed & shared projections must compile cleanly
        def _captured_alias_fn(inp: object, *w: object) -> object:
            return plan.run(inp, r1, s1, w) + (su_dn.astype(mx.float32).sum() * 0.0).astype(mx.bfloat16)

        y_alias = mx.compile(_captured_alias_fn)(x1, *plan.live_weights(blk))
        mx.eval(y_alias)
        self.assertEqual(float(mx.max(mx.abs(y_alias.astype(mx.float32))).item()), 0.0)

        # Shared fusion in omlx.py is strictly gated on switch.plan is not None
        # so K=1 uniform layers never diverge between C=1 decode and stock verifier arithmetic.
        omlx_src = (UTQ_PY / "utq" / "mlx" / "omlx.py").read_text(encoding="utf-8")
        self.assertIn("if self.switch_mlp.plan is not None and env_bool(\"UTQ_MLX_SHARED_FUSED\", True)", omlx_src)
        self.assertIn("return self._route(x, None) if x.shape[1] == 1 else None", omlx_src)


if __name__ == "__main__":
    unittest.main()
