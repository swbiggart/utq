# SPDX-License-Identifier: Apache-2.0
"""Offline Metal 4.0 compilation and live MLX parity tests for Metal 4 NAX grouped MoE prefill."""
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

from utq._core.env import temporary_env  # noqa: E402
from utq._native_mlx import load_mlx_shader  # noqa: E402
from utq.mlx.dual_rate import _PAIRS  # noqa: E402


_DUAL_GEOMS = (
    ("qwen4", 256, 2048, 512, 8, 0, 0),
    ("ds41", 384, 5120, 2304, 6, 1, 0x41200000),
)


def _dual_nax_src(gate: bool, pair: tuple[tuple[int, int], tuple[int, int]], geom: tuple) -> str:
    tag, num_e, h_dim, i_dim, top_k, act_mode, lim_u32 = geom
    (c0, r0), (c1, r1) = pair
    specs = (
        "half x,float scale,uint order,uint tiles,uint params,uint routes,half lut0,half lut1,"
        "uint g0,float gs0,uint u0,float us0,uint g1,float gs1,uint u1,float us1"
    )
    args = [f"const device {t}* {n} [[buffer({i})]]" for i, (t, n) in enumerate(s.split() for s in specs.split(","))]
    args.append(f"device bfloat* out [[buffer({len(args)})]]")
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    for n in ("thread_index_in_threadgroup", "simdgroup_index_in_threadgroup", "thread_index_in_simdgroup"):
        args.append(f"uint {n} [[{n}]]")
    lbl = "GU" if gate else "DN"
    return (
        f"kernel void nax_dual_{tag}_{lbl}_{c0}_{r0}_{c1}_{r1}({', '.join(args)}) {{\n"
        f"constexpr int C0={c0}, R0={r0}, C1={c1}, R1={r1}, GU={int(gate)}, "
        f"NUM_E={num_e}, H={h_dim}, I={i_dim}, TOPK={top_k}, ACT_MODE={act_mode};\n"
        f"constexpr uint ACT_LIM_U32={lim_u32}u;\n"
        + load_mlx_shader("_UTQ_MLX_NAX_DUAL_PRE_SRC")
        + "\n}\n"
    )


def _k1_nax_gu_src(cb_id: int, rate_x2: int, use_tok: int, has_bias: int) -> str:
    specs = (
        "uint wg,float srg,float bg,uint wu,float sru,float bu,"
        "half x_rot_f16,float x_scale,uint tok_order,uint tiles,half lut_f16,uint params"
    )
    args = [f"const device {t}* {n} [[buffer({i})]]" for i, (t, n) in enumerate(s.split() for s in specs.split(","))]
    args.append(f"device bfloat* out [[buffer({len(args)})]]")
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    for n in ("thread_index_in_threadgroup", "simdgroup_index_in_threadgroup", "thread_index_in_simdgroup"):
        args.append(f"uint {n} [[{n}]]")
    return (
        f"kernel void nax_k1_gu_{cb_id}_{rate_x2}_{use_tok}_{has_bias}({', '.join(args)}) {{\n"
        f"using OutT = bfloat; constexpr int CB_ID={cb_id}, RATE_X2={rate_x2}, "
        f"USE_TOK_ORDER={use_tok}, HAS_BIAS={has_bias};\n"
        + load_mlx_shader("_UTQ_MLX_NAX_MOE_GU_SRC")
        + "\n}\n"
    )


def _k1_nax_dn_src(cb_id: int, rate_x2: int, scatter: int, has_bias: int) -> str:
    specs = (
        "uint words,float s_row,float bias,half x_rot_f16,float x_scale,"
        "uint order,uint tiles,half lut_f16,uint params"
    )
    args = [f"const device {t}* {n} [[buffer({i})]]" for i, (t, n) in enumerate(s.split() for s in specs.split(","))]
    args.append(f"device bfloat* y [[buffer({len(args)})]]")
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    for n in ("thread_index_in_threadgroup", "simdgroup_index_in_threadgroup", "thread_index_in_simdgroup"):
        args.append(f"uint {n} [[{n}]]")
    return (
        f"kernel void nax_k1_dn_{cb_id}_{rate_x2}_{scatter}_{has_bias}({', '.join(args)}) {{\n"
        f"using OutT = bfloat; constexpr int CB_ID={cb_id}, RATE_X2={rate_x2}, "
        f"SCATTER_ORDER={scatter}, HAS_BIAS={has_bias};\n"
        + load_mlx_shader("_UTQ_MLX_NAX_MOE_DN_SRC")
        + "\n}\n"
    )


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("xcrun"), "requires Xcode Metal toolchain")
class TestNaxMoePrefillCompile(unittest.TestCase):
    def test_metal4_compile_zero_warnings(self) -> None:
        compiler = ["xcrun", "-sdk", "macosx", "metal"]
        if subprocess.run(compiler + ["--version"], capture_output=True).returncode:
            self.skipTest("Metal compiler unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "nax_moe_prefill_unit.metal"
            code = (
                "#include <metal_stdlib>\nusing namespace metal;\n"
                + load_mlx_shader("_UTQ_MLX_LM_NAX_HEADER")
                + "\n"
                + load_mlx_shader("_UTQ_MLX_NAX_MOE_HEADER")
                + """
kernel void nax_dual_tiles(
    const device uint* ids [[buffer(0)]], const device uint* params [[buffer(1)]],
    device uint* tiles [[buffer(2)]], uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {
"""
                + load_mlx_shader("_UTQ_MLX_NAX_DUAL_TILES_SRC")
                + "\n}\n"
            )
            for geom in _DUAL_GEOMS:
                for pair in _PAIRS:
                    for gate in (False, True):
                        code += "\n" + _dual_nax_src(gate, pair, geom)
            for cb_id, rate_x2 in ((0, 4), (0, 6), (1, 8), (2, 8), (2, 12)):
                code += "\n" + _k1_nax_gu_src(cb_id, rate_x2, 1, 0)
                code += "\n" + _k1_nax_gu_src(cb_id, rate_x2, 0, 1)
                code += "\n" + _k1_nax_dn_src(cb_id, rate_x2, 1, 0)
                code += "\n" + _k1_nax_dn_src(cb_id, rate_x2, 0, 1)
            src.write_text(code, encoding="utf-8")
            cmd = compiler + [
                "-std=metal4.0", "-mmacosx-version-min=26.0", "-O3", "-Wall", "-Wextra",
                "-Wno-unused-const-variable", "-Werror",
                "-c", str(src), "-o", str(src.with_suffix(".air")),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)


@unittest.skipUnless(importlib.util.find_spec("mlx") is not None, "requires mlx")
class TestNaxMoeLiveParity(unittest.TestCase):
    def test_k1_switch_glu_nax_matches_msl32(self) -> None:
        import mlx.core as mx
        from utq.mlx.kernels import _has_nax_metal4
        from utq.mlx.layout import transcode_to_lane_major
        from utq.mlx.moe_ops import utq_mlx_switch_glu

        if not _has_nax_metal4(mx):
            self.skipTest("requires Apple Silicon M5+ Metal 4 NAX GPU")

        num_e, h_in, inter, h_out, top_k, rows = 16, 256, 128, 256, 4, 300
        for cb_id, rate_x2, mode in ((0, 6, 0), (1, 8, 0), (2, 8, 0), (0, 6, 1)):
            with self.subTest(cb_id=cb_id, rate_x2=rate_x2, mode=mode):
                mx.random.seed(100 + cb_id * 10 + rate_x2)
                g_w = transcode_to_lane_major(
                    mx.random.randint(0, 1 << 30, (num_e, inter // 32, h_in // 8, 4 * rate_x2), dtype=mx.uint32)
                )
                u_w = transcode_to_lane_major(
                    mx.random.randint(0, 1 << 30, (num_e, inter // 32, h_in // 8, 4 * rate_x2), dtype=mx.uint32)
                )
                d_w = transcode_to_lane_major(
                    mx.random.randint(0, 1 << 30, (num_e, h_out // 32, inter // 8, 4 * rate_x2), dtype=mx.uint32)
                )
                g_sr = mx.full((num_e, inter), 0.04, dtype=mx.float32)
                u_sr = mx.full((num_e, inter), 0.04, dtype=mx.float32)
                d_sr = mx.full((num_e, h_out), 0.04, dtype=mx.float32)
                su_in = mx.random.randint(0, 1 << 30, (h_in // 32,), dtype=mx.uint32)
                su_dn = mx.random.randint(0, 1 << 30, (inter // 32,), dtype=mx.uint32)
                g_b = (mx.random.normal((num_e, inter)) * 0.05).astype(mx.float32)
                d_b = (mx.random.normal((num_e, h_out)) * 0.05).astype(mx.float32)
                x = (mx.random.normal((1, rows, h_in)) * 0.5).astype(mx.bfloat16)
                ids = mx.random.randint(0, num_e, (1, rows, top_k), dtype=mx.uint32)
                kwargs = dict(
                    gate_orig_shape=(num_e, inter, h_in), up_orig_shape=(num_e, inter, h_in),
                    down_orig_shape=(num_e, h_out, inter), gate_bias=g_b, down_bias=d_b,
                    act_mode=mode, swiglu_limit=10.0 if mode else None, layout="lane_major",
                )
                with temporary_env({"UTQ_MLX_NAX_MOE": "0"}):
                    y_ref = utq_mlx_switch_glu(
                        x, ids, g_w, g_sr, su_in, cb_id, u_w, u_sr, su_in, cb_id,
                        d_w, d_sr, su_dn, cb_id, **kwargs,
                    )
                    mx.eval(y_ref)
                with temporary_env({"UTQ_MLX_NAX_MOE": "1"}):
                    y_nax = utq_mlx_switch_glu(
                        x, ids, g_w, g_sr, su_in, cb_id, u_w, u_sr, su_in, cb_id,
                        d_w, d_sr, su_dn, cb_id, **kwargs,
                    )
                    mx.eval(y_nax)
                self.assertTrue(bool(mx.all(mx.isfinite(y_nax)).item()))
                self.assertTrue(
                    bool(mx.allclose(y_ref.astype(mx.float32), y_nax.astype(mx.float32), rtol=2e-2, atol=2e-2).item())
                )

    def test_dual_rate_nax_verify_and_kill_switch(self) -> None:
        import mlx.core as mx
        from utq.mlx.dual_rate import DualRate
        from utq.mlx.kernels import _has_nax_metal4
        from utq.mlx.layout import transcode_to_lane_major
        from utq.mlx.per_expert import _get_utq_mlx_per_expert_switch_glu_cls

        if not _has_nax_metal4(mx):
            self.skipTest("requires Apple Silicon M5+ Metal 4 NAX GPU")

        mx.random.seed(42)
        pe_cls = _get_utq_mlx_per_expert_switch_glu_cls()
        su_gu = mx.random.randint(0, 1 << 30, (2048 // 32,), dtype=mx.uint32)
        su_dn = mx.random.randint(0, 1 << 30, (512 // 32,), dtype=mx.uint32)
        rates = [8 if (e % 2 == 0) else 9 for e in range(256)]
        cbs = [2] * 256

        def _mk_spec(n_out: int, k_in: int, su: object) -> dict[str, object]:
            n_rt, n_cb = n_out // 32, k_in // 8
            chunks = [
                mx.random.randint(0, 1 << 30, (n_rt * n_cb * 4 * r,), dtype=mx.uint32)
                for r in rates
            ]
            return {
                "per_expert": True,
                "trellis_flat": mx.concatenate(chunks, axis=0),
                "expert_bpw_x2": rates,
                "expert_codebook_id": cbs,
                "s_row": mx.full((256, n_out), 0.03, dtype=mx.float32),
                "s_u": su,
                "orig_shape": (256, n_out, k_in),
            }

        sw = pe_cls(
            _mk_spec(512, 2048, su_gu), _mk_spec(512, 2048, su_gu), _mk_spec(2048, 512, su_dn),
            layout="lane_major",
        )
        for sub in sw.buckets:
            for attr in ("gate_trellis", "up_trellis", "down_trellis"):
                arr = getattr(sub, attr)
                if not hasattr(arr, "shape") or sub._layout != "lane_major":
                    setattr(sub, attr, transcode_to_lane_major(arr))
        plan = DualRate(sw)
        # Verify DualRate.verify() runs _call_buckets with UTQ_MLX_NAX_MOE disabled (independent reference)
        from utq.mlx.nax_moe import _nax_moe_enabled

        ref_nax_states: list[bool] = []
        orig_cb = sw._call_buckets

        def _spy_cb(x_in: object, ids_in: object) -> object:
            ref_nax_states.append(_nax_moe_enabled(mx))
            return orig_cb(x_in, ids_in)

        sw._call_buckets = _spy_cb
        try:
            with temporary_env({"UTQ_MLX_NAX_MOE": "1"}):
                plan.verify(sw)
            self.assertTrue(ref_nax_states and all(not s for s in ref_nax_states))
        finally:
            sw._call_buckets = orig_cb
        with temporary_env({"UTQ_MLX_NAX_MOE": "0"}):
            plan.verify(sw)


if __name__ == "__main__":
    unittest.main()
