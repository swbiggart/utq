# SPDX-License-Identifier: Apache-2.0
"""Compile all dual-rate pairs for Qwen4 and DeepSeek-V4.1 without requiring an installed MLX runtime."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from utq._native_mlx import load_mlx_shader
from utq.mlx.dual_rate import _PAIRS, _prefill_source

_GEOMS = (
    ("qwen4", 256, 2048, 512, 8, 0, 0),
    ("ds41", 384, 5120, 2304, 6, 1, 0x41200000),
)


def _source(gate, prefill, pair, geom):
    tag, num_e, h_dim, i_dim, top_k, act_mode, lim_u32 = geom
    (c0, r0), (c1, r1) = pair
    inputs = (
        "half x_rot_f16,float x_scale,uint tok_order,uint tiles,uint params"
        if prefill else "bfloat x,uint ids,uint signs"
    ) + ",uint routes,half lut0,half lut1"
    inputs += (
        ",uint g0,float gs0,uint u0,float us0,uint g1,float gs1,uint u1,float us1"
        if gate else ",uint d0,float ds0,uint d1,float ds1"
    )
    if prefill == 2:
        inputs = (
            "half x,float scale,uint order,uint tiles,uint routes,half lut0,half lut1,"
            "uint g0,float gs0,uint u0,float us0,uint g1,float gs1,uint u1,float us1"
        )
    args = []
    for i, spec in enumerate(inputs.split(",")):
        ty, name = spec.split()
        args.append(f"const device {ty}* {name} [[buffer({i})]]")
    args.append(f"device bfloat* out [[buffer({len(args)})]]")
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    for name in ("thread_index_in_threadgroup", "simdgroup_index_in_threadgroup", "thread_index_in_simdgroup"):
        args.append(f"uint {name} [[{name}]]")
    label = "GU" if gate else "DN"
    prefix = f"kernel void {tag}_{label}_{int(prefill)}_{c0}_{r0}_{c1}_{r1}({', '.join(args)}) {{\n"
    if prefill == 2:
        prefix += (
            f"constexpr int C0={c0}, R0={r0}, C1={c1}, R1={r1}, GU={int(gate)}, "
            f"NUM_E={num_e}, H={h_dim}, I={i_dim}, TOPK={top_k}, ACT_MODE={act_mode};\n"
            f"constexpr uint ACT_LIM_U32={lim_u32}u;\n"
        )
        body = load_mlx_shader("_UTQ_MLX_DUAL_PRE_SRC")
    elif prefill:
        prefix += (
            f"using OutT = bfloat; constexpr int C0={c0}, R0={r0}, C1={c1}, R1={r1}, "
            f"NUM_E={num_e}, USE_TOK_ORDER={int(gate)};\n"
        )
        body = _prefill_source(gate)
    else:
        sk0 = 4 if r0 >= 9 else 8
        sk1 = 4 if r1 >= 9 else 8
        if not gate:
            sk0 = sk1 = 2
        prefix += (
            f"using T = bfloat; constexpr int C0={c0}, R0={r0}, C1={c1}, R1={r1}, "
            f"SK={max(sk0, sk1)}, SK0={sk0}, SK1={sk1}, NUM_E={num_e}, H={h_dim}, I={i_dim};\n"
        )
        if gate:
            prefix += f"constexpr int TOPK={top_k}, ACT_MODE={act_mode}; constexpr uint ACT_LIM_U32={lim_u32}u;\n"
        body = load_mlx_shader(f"_UTQ_MLX_DUAL_{label}_SRC")
    return prefix + body + "\n}\n"


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("xcrun"), "requires Xcode")
class TestDualRateCompile(unittest.TestCase):
    def test_all_rate_pairs(self):
        compiler = ["xcrun", "-sdk", "macosx", "metal"]
        if subprocess.run(compiler + ["--version"], capture_output=True).returncode:
            self.skipTest("Metal compiler unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "dual_rate.metal"
            code = "#include <metal_stdlib>\nusing namespace metal;\n" + load_mlx_shader("_UTQ_MLX_LM_HEADER")
            code += "\n" + load_mlx_shader("_UTQ_MLX_DUAL_PRE_HEADER")
            code += '''
kernel void build_tiles(const device uint* ids [[buffer(0)]], const device uint* params [[buffer(1)]],
                        device uint* tiles [[buffer(2)]],
                        uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
                        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
''' + load_mlx_shader("_UTQ_MLX_DUAL_TILES_SRC") + "\n}\n"
            for geom in _GEOMS:
                for pair in _PAIRS:
                    for gate in (False, True):
                        for prefill in (0, 1, 2):
                            code += "\n" + _source(gate, prefill, pair, geom)
            src.write_text(code)
            for std, version in (("metal3.2", "15.0"), ("metal4.0", "26.0")):
                cmd = compiler + [
                    f"-std={std}", f"-mmacosx-version-min={version}", "-O3", "-Wall", "-Wextra",
                    "-Wno-unused-const-variable", "-Werror",
                    "-c", str(src), "-o", str(src.with_suffix(".air")),
                ]
                result = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
