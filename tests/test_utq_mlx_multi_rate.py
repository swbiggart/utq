# SPDX-License-Identifier: Apache-2.0
"""MultiRate shader compilation and opt-in tests on Apple Silicon."""
from __future__ import annotations

import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_utq_multirate_dispatch import _has_xcrun_metal, _make_ragged_proj
from utq._core.env import temporary_env
from utq._native_mlx import load_mlx_shader
from utq.mlx import multi_rate as mr
from utq.mlx.kernels import _has_nax_metal4
from utq_mlx_fixtures import HAS_MLX

PAIRS = ((0, 5), (0, 6), (0, 7), (2, 8), (2, 9))


def _kernel(name, specs, bindings, section):
    args = [f"const device {spec.split()[0]}* {spec.split()[1]} [[buffer({i})]]"
            for i, spec in enumerate(specs.split(","))]
    args.append(f"device bfloat* out [[buffer({len(args)})]]")
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    for n in ("thread_index_in_threadgroup", "simdgroup_index_in_threadgroup", "thread_index_in_simdgroup"):
        args.append(f"uint {n} [[{n}]]")
    constants = ", ".join(f"{k}={v}" for k, v in bindings)
    return (
        f"kernel void {name}({', '.join(args)}) {{\n"
        f"using OutT = bfloat; constexpr int {constants};\n"
        + load_mlx_shader(section) + "\n}\n"
    )


@unittest.skipUnless(_has_xcrun_metal(), "requires Xcode Metal compiler")
class TestMultiRateCompile(unittest.TestCase):
    def _compile(self, code, nax=False):
        header = "_UTQ_MLX_LM_NAX_HEADER" if nax else "_UTQ_MLX_LM_HEADER"
        src = "\n".join(("#include <metal_stdlib>", "using namespace metal;", load_mlx_shader(header),
                         load_mlx_shader("_UTQ_MLX_MULTI_RATE_HEADER"), code))
        std, min_version = ("metal4.0", "26.0") if nax else ("metal3.2", "15.0")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mr.metal"
            path.write_text(src, encoding="utf-8")
            res = subprocess.run([
                "xcrun", "-sdk", "macosx", "metal", f"-std={std}", f"-mmacosx-version-min={min_version}",
                "-O3", "-Wall", "-Wextra", "-Wno-unused-const-variable", "-Werror",
                "-c", str(path), "-o", str(path.with_suffix(".air")),
            ], capture_output=True, text=True)
            if nax and "invalid value 'metal4.0'" in res.stderr:
                self.skipTest("Metal 4 SDK unavailable")
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_prefill(self):
        specs = (
            "half x,float x_scale,uint tok_order,uint order,uint tiles,uint wg_flat,uint wu_flat,"
            "ulong g_word_off,ulong u_word_off,uchar e_rate_cb,float gs_row,float us_row,"
            "float g_bias,float u_bias,half lut_all,uint params"
        )
        for nax in (False, True):
            section = "_UTQ_MLX_NAX_MULTI_PRE_SRC" if nax else "_UTQ_MLX_MULTI_PRE_SRC"
            code = ""
            for pairs in (PAIRS[:2], PAIRS, PAIRS + ((0, 2), (1, 8), (2, 16))):
                for gu in (0, 1):
                    bindings = [
                        *mr._slot_tpl(pairs), ("GU", gu), ("USE_TOK_ORDER", gu), ("OUT_SCATTER", 1 - gu),
                        ("HAS_BIAS", 1), ("ACT_MODE", 0), ("ACT_LIM_U32", 0), ("ACT_BETA_U32", 0),
                    ]
                    code += _kernel(f"pre_{len(pairs)}_{gu}", specs, bindings, section)
            with self.subTest(nax=nax):
                self._compile(code, nax)


def _switch(mx, *, per_expert=False, threshold=2, h=256, inter=128):
    from utq.mlx import UTQMLXPerExpertSwitchGLU

    pairs = list(PAIRS) + [PAIRS[1], PAIRS[3], PAIRS[0]]
    e = len(pairs)
    keys = iter(mx.random.split(mx.random.key(311), 8))

    def signs(k):
        shape = (e, k // 32) if per_expert else (k // 32,)
        return mx.random.randint(0, 1 << 30, shape, dtype=mx.uint32, key=next(keys))

    shared = signs(h)
    return UTQMLXPerExpertSwitchGLU(
        _make_ragged_proj(pairs, inter, h, shared, next(keys)),
        _make_ragged_proj(pairs, inter, h, shared, next(keys)),
        _make_ragged_proj(pairs, h, inter, signs(inter), next(keys)),
        gate_bias=mx.random.normal((e, inter), key=next(keys)) * 0.02,
        up_bias=mx.random.normal((e, inter), key=next(keys)) * 0.02,
        down_bias=mx.random.normal((e, h), key=next(keys)) * 0.02,
        layout="lane_major", prefill_threshold=threshold, min_slots_per_expert=1.0,
    )


@unittest.skipUnless(HAS_MLX, "requires opt-in MLX Metal")
class TestMultiRatePrefill(unittest.TestCase):
    def _case(self, mx, per_expert, *, rows=256, top_k=4):
        sw = _switch(mx, per_expert=per_expert)
        plan = mr.MultiRate(sw)
        self.assertEqual(plan.gate["pairs"], PAIRS)
        self.assertTrue(plan.can_fuse_gu)
        # Seven sparse tiles plus full tiles and a partial tail, in non-expert order.
        slots = rows * top_k
        lead = (1, 2, 3, 8, 9, 17, 32)
        ids = [e for e, count in enumerate((*lead, slots - sum(lead) - 3)) for _ in range(count)]
        ids += [-1, 8, 99]
        random.Random(14).shuffle(ids)
        ids = mx.array(ids, dtype=mx.int32).reshape(1, rows, top_k)
        x = mx.random.normal((1, rows, 256), dtype=mx.bfloat16, key=mx.random.key(516))
        return sw, plan, x, ids

    def _check(self, mx, ids, out, ref):
        self.assertTrue(mx.all(mx.isfinite(out)).item())
        mask = ((ids < 0) | (ids >= 8))[..., None]
        self.assertFalse(mx.any(mx.where(mask, out != 0, False)).item())
        delta = out.astype(mx.float32) - ref.astype(mx.float32)
        self.assertLess(mx.mean(delta * delta).item(), 0.005**2 * mx.mean(ref.astype(mx.float32) ** 2).item())
        # Keep single-row experts visible even when the largest expert dominates the batch.
        for e in range(8):
            active = (ids == e)[..., None]
            error = mx.sum(mx.where(active, delta * delta, 0)).item()
            norm = mx.sum(mx.where(active, ref.astype(mx.float32) ** 2, 0)).item()
            self.assertLess(error, 0.01**2 * norm, e)

    def test_sparse_tiles_and_overrides(self):
        import mlx.core as mx

        sw, plan, x, ids = self._case(mx, False, rows=512, top_k=8)
        baseline = mr._get_mr_kernels()
        for flags in ({"UTQ_MLX_NAX_MOE": "0"}, {"UTQ_MLX_NAX_MOE": "1", "UTQ_MLX_DISABLE_NAX": "1"}):
            pre = mock.Mock(wraps=baseline["pre"])
            with temporary_env(flags), mock.patch.object(mr, "_get_mr_kernels", return_value={"pre": pre}):
                out = plan.run(sw, x, ids)
                ref = sw._call_buckets(x, ids)
                self.assertEqual(pre.call_count, 2)
                self._check(mx, ids, out, ref)

    def test_nax_prefill(self):
        import mlx.core as mx

        if not _has_nax_metal4(mx):
            self.skipTest("requires Metal 4 NAX")
        # Below the 4096-slot crossover stays on MSL 3.2 even when NAX is enabled.
        sw_small, plan_small, x_small, ids_small = self._case(mx, False, rows=256, top_k=4)
        msl = mock.Mock(wraps=mr._get_mr_kernels()["pre"])
        with temporary_env({"UTQ_MLX_NAX_MOE": "1"}), mock.patch.object(
            mr, "_get_mr_kernels", return_value={"pre": msl}
        ):
            plan_small.run(sw_small, x_small, ids_small)
            self.assertEqual(msl.call_count, 2)
        for per_expert in (False, True):
            sw, plan, x, ids = self._case(mx, per_expert, rows=512, top_k=8)
            with temporary_env({"UTQ_MLX_NAX_MOE": "0"}):
                ref = plan.run(sw, x, ids)
            pre = mock.Mock(wraps=mr._multi_prefill_kernel(True))
            with temporary_env({"UTQ_MLX_NAX_MOE": "1"}), mock.patch.object(
                mr, "_multi_prefill_kernel", return_value=pre
            ):
                out = plan.run(sw, x, ids)
                self.assertEqual(pre.call_count, 2)
                self._check(mx, ids, out, ref)

    def test_wide_sentinels(self):
        import mlx.core as mx

        sw = _switch(mx, threshold=16)
        plan = mr.MultiRate(sw)
        x = mx.ones((2, 256), dtype=mx.bfloat16)
        for dtype, invalid in ((mx.int64, -(1 << 32)), (mx.uint64, 1 << 32)):
            ids = mx.array([[0, invalid], [invalid, 0]], dtype=dtype)
            out = plan.run(sw, x, ids)
            self.assertTrue(mx.all(out[0, 1] == 0).item())
            self.assertTrue(mx.all(out[1, 0] == 0).item())
            self.assertTrue(mx.any(out[0, 0] != 0).item())
