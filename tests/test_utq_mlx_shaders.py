# SPDX-License-Identifier: Apache-2.0
"""Unit tests for externalized MLX Metal shaders (`utq._native_mlx`) and `utq.mlx` packaging."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
UTQ_TESTS = UTQ_ROOT / "tests"
MLX_KERNELS_DIR = UTQ_ROOT / "kernels" / "mlx"
MLX_PKG_DIR = UTQ_PY / "utq" / "mlx"

if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))
if str(UTQ_TESTS) not in sys.path:
    sys.path.insert(0, str(UTQ_TESTS))

from test_utq_native_parity import PINNED_MLX_SHADER_SHA256  # noqa: E402
from utq import _native_mlx  # noqa: E402


def _has_xcrun_metal() -> bool:
    if sys.platform != "darwin":
        return False
    probe = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.returncode == 0


RUN_LIVE_METAL = os.environ.get("UTQ_RUN_METAL_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")


def _has_mlx_metal() -> bool:
    if importlib.util.find_spec("mlx") is None:
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def _build_msl32_compile_unit() -> str:
    s = _native_mlx.load_mlx_shader
    return "\n".join([
        "#include <metal_stdlib>",
        "using namespace metal;",
        "typedef bfloat bfloat16_t;",
        s("_UTQ_MLX_METAL_HEADER"),
        "template <typename InT, typename RotT> [[kernel]] void k_prep("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* params [[buffer(2)]], device RotT* x_rot [[buffer(3)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_PREP_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_c1("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device half* lut_f16 [[buffer(4)]], const device uint* params [[buffer(5)]], "
        "device OutT* y0 [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEC_C1_1_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_c1_2("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device uint* w1 [[buffer(4)]], const device float* sr1 [[buffer(5)]], "
        "const device half* lut_f16 [[buffer(6)]], const device uint* params [[buffer(7)]], "
        "device OutT* y0 [[buffer(8)]], device OutT* y1 [[buffer(9)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEC_C1_2_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_c1_3("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device uint* w1 [[buffer(4)]], const device float* sr1 [[buffer(5)]], "
        "const device uint* w2 [[buffer(6)]], const device float* sr2 [[buffer(7)]], "
        "const device half* lut_f16 [[buffer(8)]], const device uint* params [[buffer(9)]], "
        "device OutT* y0 [[buffer(10)]], device OutT* y1 [[buffer(11)]], device OutT* y2 [[buffer(12)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEC_C1_3_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int B_TOK, int SK_TG, typename OutT> [[kernel]] void k_decb("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device float* x_rot [[buffer(2)]], const device half* lut_f16 [[buffer(3)]], "
        "const device uint* params [[buffer(4)]], device OutT* y [[buffer(5)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEC_BATCH_SRC')}}}",
        "template <typename OutT> [[kernel]] void k_red("
        "const device float* partial [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device uint* params [[buffer(2)]], device OutT* y [[buffer(3)]], "
        f"uint3 thread_position_in_grid [[thread_position_in_grid]]) {{{s('_UTQ_MLX_RED_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SCALE_SROW, typename OutT> [[kernel]] void k_deqq("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device half* lut_f16 [[buffer(2)]], const device uint* params [[buffer(3)]], "
        "device OutT* out [[buffer(4)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEQUANT_Q_SRC')}}}",
        "template <int CB_ID, int RATE_X2, typename OutT> [[kernel]] void k_emb("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device uint* s_u [[buffer(2)]], const device int* token_ids [[buffer(3)]], "
        "const device half* lut_f16 [[buffer(4)]], const device uint* params [[buffer(5)]], "
        "device OutT* out [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_EMBED_SRC')}}}",
        "template <int CB_ID, int RATE_X2, typename OutT> [[kernel]] void k_deq("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device uint* s_u [[buffer(2)]], const device half* lut_f16 [[buffer(3)]], "
        "const device uint* params [[buffer(4)]], device OutT* out [[buffer(5)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEQUANT_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int ACC_HALF, int HAS_BIAS, typename InT, typename OutT> "
        "[[kernel]] void k_mgu("
        "const device InT* x [[buffer(0)]], const device uint* expert_ids [[buffer(1)]], "
        "const device uint* s_u [[buffer(2)]], const device uint* wg [[buffer(3)]], "
        "const device float* srg [[buffer(4)]], const device uint* wu [[buffer(5)]], "
        "const device float* sru [[buffer(6)]], const device float* bg [[buffer(7)]], "
        "const device float* bu [[buffer(8)]], const device half* lut_f16 [[buffer(9)]], "
        "const device uint* params [[buffer(10)]], device OutT* out [[buffer(11)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_DEC_GU_ACT_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int ACC_HALF, int X_PER_SLOT, int HAS_BIAS, "
        "typename InT, typename OutT> [[kernel]] void k_mdp("
        "const device InT* x [[buffer(0)]], const device uint* expert_ids [[buffer(1)]], "
        "const device uint* s_u [[buffer(2)]], const device uint* w [[buffer(3)]], "
        "const device float* sr [[buffer(4)]], const device float* bias [[buffer(5)]], "
        "const device half* lut_f16 [[buffer(6)]], const device uint* params [[buffer(7)]], "
        "device OutT* out [[buffer(8)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_DEC_PROJ_SRC')}}}",
        "template <typename InT, typename OutT> [[kernel]] void k_mact("
        "const device InT* gate [[buffer(0)]], const device InT* up [[buffer(1)]], "
        "const device uint* params [[buffer(2)]], device OutT* out [[buffer(3)]], "
        f"uint3 thread_position_in_grid [[thread_position_in_grid]]) {{{s('_UTQ_MLX_MOE_ACT_SRC')}}}",
        "[[kernel]] void k_mtiles("
        "const device uint* sorted_idx [[buffer(0)]], const device uint* params [[buffer(1)]], "
        "device uint* tiles [[buffer(2)]], device uint* tile_cnt [[buffer(3)]], "
        f"uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {{{s('_UTQ_MLX_MOE_BUILD_TILES_SRC')}}}",
        "template <int USE_TOK_MAP, typename InT> [[kernel]] void k_mprep("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* tok_order [[buffer(2)]], const device uint* sorted_idx [[buffer(3)]], "
        "const device uint* params [[buffer(4)]], device half* x_rot_f16 [[buffer(5)]], "
        "device float* x_scale [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_PREP_NORM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int USE_TOK_ORDER, int HAS_BIAS, typename OutT> "
        "[[kernel]] void k_mpgu("
        "const device uint* wg [[buffer(0)]], const device float* srg [[buffer(1)]], "
        "const device float* bg [[buffer(2)]], const device uint* wu [[buffer(3)]], "
        "const device float* sru [[buffer(4)]], const device float* bu [[buffer(5)]], "
        "const device half* x_rot_f16 [[buffer(6)]], const device float* x_scale [[buffer(7)]], "
        "const device uint* tok_order [[buffer(8)]], const device uint* tiles [[buffer(9)]], "
        "const device half* lut_f16 [[buffer(10)]], const device uint* params [[buffer(11)]], "
        "device OutT* out [[buffer(12)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_PRE_GU_ACT_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int USE_TOK_ORDER, int HAS_BIAS, typename OutT> "
        "[[kernel]] void k_mpp("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device float* bias [[buffer(2)]], const device half* x_rot_f16 [[buffer(3)]], "
        "const device float* x_scale [[buffer(4)]], const device uint* tok_order [[buffer(5)]], "
        "const device uint* tiles [[buffer(6)]], const device half* lut_f16 [[buffer(7)]], "
        "const device uint* params [[buffer(8)]], device OutT* y [[buffer(9)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_PRE_PROJ_SRC')}}}",
        'template [[host_name("p0")]] kernel void k_prep<bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, device bfloat16_t*, uint3, uint, uint);",
        'template [[host_name("c0")]] kernel void k_c1<0, 7, 8, 1, 1, bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
        "const device half*, const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("c2")]] kernel void k_c1_2<2, 9, 4, 1, 1, bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
        "const device uint*, const device float*, const device half*, const device uint*, "
        "device bfloat16_t*, device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("c3")]] kernel void k_c1_3<2, 9, 4, 1, 0, half, half>'
        "(const device half*, const device uint*, const device uint*, const device float*, "
        "const device uint*, const device float*, const device uint*, const device float*, "
        "const device half*, const device uint*, device half*, device half*, "
        "device half*, uint3, uint, uint, uint);",
        'template [[host_name("b0")]] kernel void k_decb<1, 8, 4, 4, bfloat16_t>'
        "(const device uint*, const device float*, const device float*, const device half*, "
        "const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("r0")]] kernel void k_red<bfloat16_t>'
        "(const device float*, const device float*, const device uint*, device bfloat16_t*, uint3);",
        'template [[host_name("q0")]] kernel void k_deqq<2, 9, 1, bfloat16_t>'
        "(const device uint*, const device float*, const device half*, const device uint*, "
        "device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("e0")]] kernel void k_emb<2, 8, bfloat16_t>'
        "(const device uint*, const device float*, const device uint*, const device int*, "
        "const device half*, const device uint*, device bfloat16_t*, uint3, uint);",
        'template [[host_name("d0")]] kernel void k_deq<0, 3, float>'
        "(const device uint*, const device float*, const device uint*, const device half*, "
        "const device uint*, device float*, uint3, uint, uint, uint);",
        'template [[host_name("mgu0")]] kernel void k_mgu<0, 7, 8, 1, 0, bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, const device uint*, "
        "const device float*, const device uint*, const device float*, const device float*, "
        "const device float*, const device half*, const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("mdp0")]] kernel void k_mdp<2, 12, 4, 1, 1, 1, bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, const device uint*, "
        "const device float*, const device float*, const device half*, const device uint*, "
        "device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("mact0")]] kernel void k_mact<bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device bfloat16_t*, const device uint*, device bfloat16_t*, uint3);",
        'template [[host_name("mprep0")]] kernel void k_mprep<1, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, const device uint*, "
        "const device uint*, device half*, device float*, uint3, uint, uint, uint);",
        'template [[host_name("mpgu0")]] kernel void k_mpgu<0, 7, 1, 1, bfloat16_t>'
        "(const device uint*, const device float*, const device float*, const device uint*, "
        "const device float*, const device float*, const device half*, const device float*, "
        "const device uint*, const device uint*, const device half*, const device uint*, "
        "device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("mpp0")]] kernel void k_mpp<1, 12, 0, 1, bfloat16_t>'
        "(const device uint*, const device float*, const device float*, const device half*, "
        "const device float*, const device uint*, const device uint*, const device half*, "
        "const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
    ])


def _build_msl40_nax_compile_unit() -> str:
    s = _native_mlx.load_mlx_shader
    return "\n".join([
        "#include <metal_stdlib>",
        "using namespace metal;",
        "typedef bfloat bfloat16_t;",
        s("_UTQ_MLX_NAX_HEADER"),
        "template <typename InT> [[kernel]] void k_pi8("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* params [[buffer(2)]], device int8_t* q_x [[buffer(3)]], "
        "device float* s_x [[buffer(4)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_NAX_PREP_I8_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int BM, int KS_TG, typename OutT> [[kernel]] void k_w8("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device bfloat* x_rot [[buffer(2)]], const device int8_t* lut_i8 [[buffer(3)]], "
        "const device uint* params [[buffer(4)]], device OutT* y [[buffer(5)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_NAX_W8A16_SK_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int BM, int NSG, int SWZ, typename OutT> [[kernel]] void k_fi8("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device int8_t* q_x [[buffer(2)]], const device float* s_x [[buffer(3)]], "
        "const device int8_t* lut_i8 [[buffer(4)]], const device uint* params [[buffer(5)]], "
        "device OutT* y [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_NAX_FUSED_I8_SRC')}}}",
        "template <int CB_ID, int RATE_X2> [[kernel]] void k_dqi8("
        "const device uint* words [[buffer(0)]], const device int8_t* lut_i8 [[buffer(1)]], "
        "const device uint* params [[buffer(2)]], device int8_t* out [[buffer(3)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_NAX_DEQUANT_I8_SRC')}}}",
        "template <int BM, int BN, int NSG, int SWZ, int ORDER2D, typename OutT> [[kernel]] void k_gm("
        "const device int8_t* q_x [[buffer(0)]], const device float* s_x [[buffer(1)]], "
        "const device int8_t* w_i8 [[buffer(2)]], const device float* s_row [[buffer(3)]], "
        "const device uint* params [[buffer(4)]], device OutT* y [[buffer(5)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_NAX_B128_GEMM_SRC')}}}",
        "[[kernel]] void k_probe("
        "const device bfloat* a_bf16 [[buffer(0)]], const device int8_t* a_i8 [[buffer(1)]], "
        "const device int8_t* b_i8 [[buffer(2)]], device float* out_f [[buffer(3)]], "
        f"device int32_t* out_i [[buffer(4)]]) {{{s('_UTQ_MLX_NAX_PROBE_SRC')}}}",
        'template [[host_name("pi8_bf")]] kernel void k_pi8<bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, device int8_t*, device float*, uint3, uint, uint);",
        'template [[host_name("w8_16")]] kernel void k_w8<2, 9, 16, 4, half>'
        "(const device uint*, const device float*, const device bfloat*, const device int8_t*, "
        "const device uint*, device half*, uint3, uint, uint);",
        'template [[host_name("fi8_0")]] kernel void k_fi8<0, 7, 64, 8, 3, bfloat16_t>'
        "(const device uint*, const device float*, const device int8_t*, const device float*, "
        "const device int8_t*, const device uint*, device bfloat16_t*, uint3, uint, uint);",
        'template [[host_name("dqi8_0")]] kernel void k_dqi8<0, 7>'
        "(const device uint*, const device int8_t*, const device uint*, device int8_t*, uint3, uint, uint, uint);",
        'template [[host_name("gm_128")]] kernel void k_gm<128, 128, 8, 3, 1, bfloat16_t>'
        "(const device int8_t*, const device float*, const device int8_t*, const device float*, "
        "const device uint*, device bfloat16_t*, uint3, uint, uint);",
    ])


class TestUtqMlxShadersAndPackage(unittest.TestCase):
    def test_all_25_shaders_match_pinned_sha256_verbatim(self) -> None:
        import utq.mlx as mp

        self.assertTrue(
            set(PINNED_MLX_SHADER_SHA256).issubset(_native_mlx.MLX_SHADER_NAMES),
            f"Missing pinned MLX shaders: {sorted(set(PINNED_MLX_SHADER_SHA256) - set(_native_mlx.MLX_SHADER_NAMES))}",
        )
        for name, expected_sha in sorted(PINNED_MLX_SHADER_SHA256.items()):
            direct = _native_mlx.load_mlx_shader(name)
            via_pkg = getattr(mp, name)
            self.assertEqual(direct, via_pkg, f"Mismatch between _native_mlx and mlx_plugin for {name}")
            actual_sha = hashlib.sha256(direct.encode("utf-8")).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"Byte-identical MSL SHA-256 mismatch for {name}")

        extra_names = sorted(set(_native_mlx.MLX_SHADER_NAMES) - set(PINNED_MLX_SHADER_SHA256))
        self.assertGreater(len(extra_names), 0, "Expected lane-major MLX shader sections to be registered")
        for name in extra_names:
            direct = _native_mlx.load_mlx_shader(name)
            via_pkg = getattr(mp, name)
            self.assertEqual(direct, via_pkg, f"Mismatch between _native_mlx and mlx_plugin for {name}")
            self.assertGreater(len(direct.strip()), 0, f"Empty shader section: {name}")

        with self.assertRaises(KeyError):
            _native_mlx.load_mlx_shader("_UTQ_MLX_NONEXISTENT_SRC")

    def test_metal_files_loc_ceiling_spdx_and_attribution(self) -> None:
        metal_files = sorted(MLX_KERNELS_DIR.glob("*.metal"))
        self.assertEqual([p.name for p in metal_files], sorted(_native_mlx.MLX_SHADER_FILES))
        for p in metal_files:
            text = p.read_text(encoding="utf-8")
            n_lines = len(text.splitlines())
            self.assertLessEqual(n_lines, 600, f"{p.name} has {n_lines} LOC (> 600)")
            head = "\n".join(text.splitlines()[:5])
            self.assertIn("SPDX-License-Identifier: Apache-2.0", head, f"{p.name} missing SPDX header")

        nax_hdr_text = (MLX_KERNELS_DIR / "nax_header_probe.metal").read_text(encoding="utf-8")
        self.assertIn("TurboNAX", nax_hdr_text)
        self.assertIn("David Tai", nax_hdr_text)

    def test_package_layout_loc_ceilings_and_packaging_metadata(self) -> None:
        self.assertFalse((UTQ_PY / "utq" / "mlx_plugin.py").exists(), "Legacy mlx_plugin.py monolith must be removed")
        self.assertTrue((MLX_PKG_DIR / "__init__.py").is_file())
        self.assertTrue((MLX_PKG_DIR / "cli.py").is_file())

        native_mlx_loc = len((UTQ_PY / "utq" / "_native_mlx.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(native_mlx_loc, 200, f"_native_mlx.py has {native_mlx_loc} LOC (> 200)")

        for py_file in sorted(MLX_PKG_DIR.glob("*.py")):
            n_lines = len(py_file.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(n_lines, 600, f"mlx_plugin/{py_file.name} has {n_lines} LOC (> 600)")

        pyproject_text = (UTQ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"utq.mlx"', pyproject_text)
        self.assertIn('"utq.mlx" = "python/utq/mlx"', pyproject_text)
        self.assertIn('"utq._native_mlx"', pyproject_text)
        self.assertIn('"utq._native_mlx" = "kernels/mlx"', pyproject_text)
        self.assertIn('"utq._native_mlx" = ["*.metal"]', pyproject_text)

        manifest_text = (UTQ_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        self.assertIn("recursive-include kernels/mlx *.metal", manifest_text)

    def test_installed_wheel_native_mlx_lookup_from_tmp_without_source_tree(self) -> None:
        """Simulate an installed wheel layout in site-packages and run from /tmp with zero source tree."""
        with tempfile.TemporaryDirectory() as td:
            site_dir = pathlib.Path(td) / "site-packages"
            dst_utq = site_dir / "utq"
            shutil.copytree(
                UTQ_PY / "utq",
                dst_utq,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            dst_metal = dst_utq / "_native_mlx"
            shutil.copytree(MLX_KERNELS_DIR, dst_metal)

            probe = (
                "import hashlib, json, pathlib, sys\n"
                "BLOCKED = {'mlx', 'mlx_lm', 'torch', 'numpy', 'safetensors', 'huggingface_hub'}\n"
                "class _Block:\n"
                "    def find_spec(self, fullname, path, target=None):\n"
                "        if fullname.split('.', 1)[0] in BLOCKED:\n"
                "            raise ImportError(f'blocked {fullname}')\n"
                "        return None\n"
                "sys.meta_path.insert(0, _Block())\n"
                "from utq import _native_mlx, mlx as mlx_plugin\n"
                "sdir = _native_mlx.locate_mlx_shader_dir()\n"
                "assert sdir.name == '_native_mlx', f'expected wheel _native_mlx dir, got {sdir}'\n"
                "assert len(_native_mlx.list_mlx_shader_files()) == len(_native_mlx.MLX_SHADER_FILES)\n"
                "hashes = {}\n"
                "for name in sorted(_native_mlx.MLX_SHADER_NAMES):\n"
                "    txt = getattr(mlx_plugin, name)\n"
                "    hashes[name] = hashlib.sha256(txt.encode('utf-8')).hexdigest()\n"
                "print(json.dumps({'sdir': str(sdir), 'hashes': hashes}))\n"
            )
            env = {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": str(site_dir),
                "UTQ_SRC_DIR": "",
            }
            res = subprocess.run(
                [sys.executable, "-c", probe],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"Wheel lookup failed:\n{res.stderr}\n{res.stdout}")
            import json

            payload = json.loads(res.stdout)
            self.assertEqual(pathlib.Path(payload["sdir"]).resolve(), dst_metal.resolve())
            for name, expected_sha in PINNED_MLX_SHADER_SHA256.items():
                self.assertEqual(payload["hashes"].get(name), expected_sha, f"Wheel hash mismatch: {name}")
            self.assertEqual(set(payload["hashes"]), set(_native_mlx.MLX_SHADER_NAMES))

    def test_native_mlx_fail_closed_missing_resources_and_src_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            empty_pkg = root / "empty_pkg"
            empty_repo = root / "empty_repo"
            empty_pkg.mkdir()
            empty_repo.mkdir()
            try:
                _native_mlx.clear_shader_cache()
                with (
                    mock.patch.dict(os.environ, {"UTQ_SRC_DIR": ""}, clear=False),
                    mock.patch.object(_native_mlx, "_pkg_dir", return_value=empty_pkg),
                    mock.patch.object(_native_mlx, "_utq_root", return_value=empty_repo),
                ):
                    with self.assertRaises(FileNotFoundError):
                        _native_mlx.locate_mlx_shader_dir()

                # UTQ_SRC_DIR override takes precedence cleanly
                override_root = root / "override_src"
                shutil.copytree(MLX_KERNELS_DIR, override_root / "kernels" / "mlx")
                with (
                    mock.patch.dict(os.environ, {"UTQ_SRC_DIR": str(override_root)}, clear=False),
                    mock.patch.object(_native_mlx, "_pkg_dir", return_value=empty_pkg),
                    mock.patch.object(_native_mlx, "_utq_root", return_value=empty_repo),
                ):
                    self.assertEqual(
                        _native_mlx.locate_mlx_shader_dir().resolve(),
                        (override_root / "kernels" / "mlx").resolve(),
                    )
                    self.assertEqual(
                        hashlib.sha256(_native_mlx.load_mlx_shader("_UTQ_MLX_PREP_SRC").encode("utf-8")).hexdigest(),
                        PINNED_MLX_SHADER_SHA256["_UTQ_MLX_PREP_SRC"],
                    )
            finally:
                _native_mlx.clear_shader_cache()

    def test_core_delegation_and_package_hygiene(self) -> None:
        import utq.mlx as mp

        # Env helper treats empty/whitespace as unset via _core.env
        with mock.patch.dict(os.environ, {"UTQ_MLX_EXACT_FP32": "   "}, clear=False):
            self.assertFalse(mp._env_flag("UTQ_MLX_EXACT_FP32"))
        with mock.patch.dict(os.environ, {"UTQ_MLX_EXACT_FP32": "1"}, clear=False):
            self.assertTrue(mp._env_flag("UTQ_MLX_EXACT_FP32"))

        # Canonical 9-pattern visual key predicate delegated to _core.model_specs
        for vis_key in (
            "visual.patch_embed",
            "model.visual.blocks.0",
            "vision.encoder.0",
            "aligner.proj",
            "vision_tower.0",
            "vision_model.0",
            "model.vision_tower.0",
        ):
            self.assertTrue(mp._is_visual_prefix(vis_key), f"Expected visual key: {vis_key}")
        self.assertFalse(mp._is_visual_prefix("model.layers.0.mlp.gate_proj"))

        # Mixed MoE leaf scheme rejected fail-closed
        with self.assertRaises(ValueError):
            mp._group_moe_triplets({
                "model.layers.0.mlp.experts.gate_proj": {"kind": "moe"},
                "model.layers.0.mlp.experts.w3": {"kind": "moe"},
                "model.layers.0.mlp.experts.down_proj": {"kind": "moe"},
            })

        # Lazy class attributes are not eagerly bound in module __dict__
        for lazy_cls in ("UTQMLXLinear", "UTQMLXEmbedding", "UTQMLXSwitchGLU"):
            self.assertNotIn(lazy_cls, mp.__dict__)

        # Zero direct os.environ / os.getenv in _native_mlx.py or mlx_plugin/*.py
        for py_path in [UTQ_PY / "utq" / "_native_mlx.py", *sorted(MLX_PKG_DIR.glob("*.py"))]:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "os"
                    and node.attr in ("environ", "getenv")
                ):
                    self.fail(f"{py_path.name}:{node.lineno} directly accesses os.{node.attr}")

    @unittest.skipUnless(_has_xcrun_metal(), "Requires macOS Xcode Metal compiler (xcrun metal)")
    def test_externalized_metal_shaders_compile_msl32_and_msl40_zero_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            msl32_file = root / "utq_mlx_msl32.metal"
            msl32_file.write_text(_build_msl32_compile_unit(), encoding="utf-8")
            for std_flag, min_os in (("metal3.2", "15.0"), ("metal4.0", "26.0")):
                res = subprocess.run(
                    [
                        "xcrun", "-sdk", "macosx", "metal",
                        f"-std={std_flag}",
                        f"-mmacosx-version-min={min_os}",
                        "-O3", "-Wall", "-Wextra", "-Werror",
                        "-c", str(msl32_file),
                        "-o", str(root / f"msl32_{std_flag}.air"),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, msg=f"MSL32 unit ({std_flag}):\n{res.stderr or res.stdout}")

            nax_file = root / "utq_mlx_nax_msl40.metal"
            nax_file.write_text(_build_msl40_nax_compile_unit(), encoding="utf-8")
            res_nax = subprocess.run(
                [
                    "xcrun", "-sdk", "macosx", "metal",
                    "-std=metal4.0",
                    "-mmacosx-version-min=26.0",
                    "-O3", "-Wall", "-Wextra", "-Werror",
                    "-c", str(nax_file),
                    "-o", str(root / "nax_metal4.air"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res_nax.returncode != 0 and "invalid value 'metal4.0'" in (res_nax.stderr or ""):
                self.skipTest("Xcode Metal 4.0 SDK unavailable on host")
            self.assertEqual(res_nax.returncode, 0, msg=f"NAX MSL40 unit:\n{res_nax.stderr or res_nax.stdout}")

    @unittest.skipUnless(
        RUN_LIVE_METAL and _has_mlx_metal(),
        "Opt-in live Metal GPU tests disabled (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon with MLX)",
    )
    def test_live_nax_probe_and_three_regime_parity(self) -> None:
        import mlx.core as mx
        import numpy as np
        import utq.mlx as mp

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        arch = str(info.get("architecture", "")).lower()
        is_m5 = mp._is_m5_plus_apple_gpu(mx)

        # Probe must succeed cleanly on Apple M5+ (macOS 26+) and return False when UTQ_MLX_DISABLE_NAX=1
        saved_nax = mp._HAS_NAX_METAL4
        try:
            mp._HAS_NAX_METAL4 = None
            has_nax = mp._has_nax_metal4(mx)
            if is_m5:
                self.assertTrue(has_nax, f"Expected Metal 4 NAX probe True on {arch} ({info})")
            with mock.patch.dict(os.environ, {"UTQ_MLX_DISABLE_NAX": "1"}, clear=False):
                self.assertFalse(mp._has_nax_metal4(mx))
        finally:
            mp._HAS_NAX_METAL4 = saved_nax

        if not has_nax:
            self.skipTest(f"Metal 4 NAX unavailable on {arch}")

        # Verify all 3 NAX regimes (M=8 W8A16, M=64 fused INT8, M=256 two-stage INT8) vs exact FP32
        rng = np.random.default_rng(202607)
        n_dim, k_dim, rate_x2, cb_id = 128, 256, 7, 0
        tw = mx.array(rng.integers(0, 2**32, size=(n_dim // 32, k_dim // 8, 4 * rate_x2), dtype=np.uint32))
        sr = mx.array((0.02 + 0.02 * rng.random(n_dim)).astype(np.float32))
        su = mx.array(rng.integers(0, 2**32, size=(k_dim // 32,), dtype=np.uint32))

        for m_val in (8, 64, 256):
            x_bf16 = mx.array((rng.standard_normal((m_val, k_dim)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
            y_nax = mp.utq_mlx_linear(x_bf16, tw, sr, su, cb_id, orig_shape=(n_dim, k_dim))
            y_ref = mp.utq_mlx_linear(x_bf16, tw, sr, su, cb_id, orig_shape=(n_dim, k_dim), exact_fp32=True)
            mx.eval(y_nax, y_ref)
            a = np.array(y_nax.astype(mx.float32), dtype=np.float64)
            b = np.array(y_ref.astype(mx.float32), dtype=np.float64)
            rel_rms = float(np.sqrt(np.sum((a - b) ** 2) / max(np.sum(b ** 2), 1e-12)))
            self.assertLess(rel_rms, 2e-2, f"NAX M={m_val} rel_rms={rel_rms:.5f} exceeds 2e-2")


if __name__ == "__main__":
    unittest.main()
