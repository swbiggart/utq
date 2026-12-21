# SPDX-License-Identifier: Apache-2.0
"""Exhaustive 0-ULP bit-exactness, layout-hygiene, and offline MSL compile tests for MLX lane-major kernels."""
from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import _native_mlx  # noqa: E402
from utq.pack import valid_bpw_codebook  # noqa: E402

ALL_15_LEGAL_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (r, cid)
    for cid in (0, 1, 2)
    for r in range(3, 13)
    if valid_bpw_codebook(r, cid)
)


def _has_xcrun_metal() -> bool:
    if sys.platform != "darwin":
        return False
    res = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True, text=True, check=False)
    return res.returncode == 0


def _has_mlx_metal() -> bool:
    if importlib.util.find_spec("mlx") is None:
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


RUN_LIVE_METAL = os.environ.get("UTQ_RUN_METAL_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")


def _bit_equal(a: object, b: object) -> bool:
    import mlx.core as mx
    import numpy as np

    mx.eval(a, b)
    if a.dtype == mx.bfloat16:
        va = np.array(a.view(mx.uint16))
        vb = np.array(b.view(mx.uint16))
        return bool(np.array_equal(va, vb))
    if a.dtype == mx.float16:
        va = np.array(a.view(mx.uint16))
        vb = np.array(b.view(mx.uint16))
        return bool(np.array_equal(va, vb))
    va = np.array(a.astype(mx.float32).view(mx.uint32))
    vb = np.array(b.astype(mx.float32).view(mx.uint32))
    return bool(np.array_equal(va, vb))


def _make_dense_arrays(
    rng: object,
    pad_n: int,
    pad_k: int,
    rate_x2: int,
    *,
    s_u: object | None = None,
) -> tuple[object, object, object]:
    import mlx.core as mx
    import numpy as np

    tw = mx.array(rng.integers(0, 2**32, size=(pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=np.uint32))
    sr = mx.array((0.02 + 0.03 * rng.random(pad_n)).astype(np.float32))
    su = s_u if s_u is not None else mx.array(rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32))
    return tw, sr, su


def _make_moe_arrays(
    rng: object,
    num_e: int,
    pad_n: int,
    pad_k: int,
    rate_x2: int,
    *,
    per_expert_su: bool = False,
    shared_su: object | None = None,
) -> tuple[object, object, object]:
    import mlx.core as mx
    import numpy as np

    tw = mx.array(rng.integers(0, 2**32, size=(num_e, pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=np.uint32))
    sr = mx.array((0.02 + 0.03 * rng.random((num_e, pad_n))).astype(np.float32))
    if shared_su is not None:
        su = shared_su
    elif per_expert_su:
        su = mx.array(rng.integers(0, 2**32, size=(num_e, pad_k // 32), dtype=np.uint32))
    else:
        su = mx.array(rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32))
    return tw, sr, su


def _build_lm_msl32_compile_unit() -> str:
    s = _native_mlx.load_mlx_shader
    lines = [
        "#include <metal_stdlib>",
        "using namespace metal;",
        "typedef bfloat bfloat16_t;",
        s("_UTQ_MLX_LM_HEADER"),
        "template <int RATE_X2> [[kernel]] void k_tc("
        "const device uint* words_v1 [[buffer(0)]], const device uint* params [[buffer(1)]], "
        "device uint* words_lm [[buffer(2)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_TRANSCODE_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_c1("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device half* lut_f16 [[buffer(4)]], const device uint* params [[buffer(5)]], "
        "device OutT* y0 [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEC_C1_1_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_c2("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device uint* w1 [[buffer(4)]], const device float* sr1 [[buffer(5)]], "
        "const device half* lut_f16 [[buffer(6)]], const device uint* params [[buffer(7)]], "
        "device OutT* y0 [[buffer(8)]], device OutT* y1 [[buffer(9)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEC_C1_2_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_c3("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device uint* w1 [[buffer(4)]], const device float* sr1 [[buffer(5)]], "
        "const device uint* w2 [[buffer(6)]], const device float* sr2 [[buffer(7)]], "
        "const device half* lut_f16 [[buffer(8)]], const device uint* params [[buffer(9)]], "
        "device OutT* y0 [[buffer(10)]], device OutT* y1 [[buffer(11)]], device OutT* y2 [[buffer(12)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEC_C1_3_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int B_TOK, int SK_TG, typename OutT> [[kernel]] void k_db("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device float* x_rot [[buffer(2)]], const device half* lut_f16 [[buffer(3)]], "
        "const device uint* params [[buffer(4)]], device OutT* y [[buffer(5)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEC_BATCH_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int SCALE_SROW, typename OutT> [[kernel]] void k_dqq("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device half* lut_f16 [[buffer(2)]], const device uint* params [[buffer(3)]], "
        "device OutT* out [[buffer(4)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEQUANT_Q_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, typename OutT> [[kernel]] void k_emb("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device uint* s_u [[buffer(2)]], const device int* token_ids [[buffer(3)]], "
        "const device half* lut_f16 [[buffer(4)]], const device uint* params [[buffer(5)]], "
        "device OutT* out [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_EMBED_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, typename OutT> [[kernel]] void k_deq("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device uint* s_u [[buffer(2)]], const device half* lut_f16 [[buffer(3)]], "
        "const device uint* params [[buffer(4)]], device OutT* out [[buffer(5)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_DEQUANT_LM_SRC')}}}",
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
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_DEC_GU_ACT_LM_SRC')}}}",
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
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_DEC_PROJ_LM_SRC')}}}",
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
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_PRE_GU_ACT_LM_SRC')}}}",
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
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_MOE_PRE_PROJ_LM_SRC')}}}",
    ]
    for r in range(3, 13):
        lines.append(
            f'template [[host_name("tc_{r}")]] kernel void k_tc<{r}>'
            "(const device uint*, const device uint*, device uint*, uint3, uint, uint);"
        )
    lines.extend([
        'template [[host_name("c1_3")]] kernel void k_c1<0, 3, 8, 1, 1, bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
        "const device half*, const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("c1_12")]] kernel void k_c1<2, 12, 4, 1, 0, float, float>'
        "(const device float*, const device uint*, const device uint*, const device float*, "
        "const device half*, const device uint*, device float*, uint3, uint, uint, uint);",
        'template [[host_name("c2_9")]] kernel void k_c2<2, 9, 4, 1, 1, bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
        "const device uint*, const device float*, const device half*, const device uint*, "
        "device bfloat16_t*, device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("c3_5")]] kernel void k_c3<0, 5, 8, 1, 0, half, half>'
        "(const device half*, const device uint*, const device uint*, const device float*, "
        "const device uint*, const device float*, const device uint*, const device float*, "
        "const device half*, const device uint*, device half*, device half*, device half*, uint3, uint, uint, uint);",
        'template [[host_name("db_8")]] kernel void k_db<1, 8, 4, 4, bfloat16_t>'
        "(const device uint*, const device float*, const device float*, const device half*, "
        "const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("dqq_11")]] kernel void k_dqq<2, 11, 1, bfloat16_t>'
        "(const device uint*, const device float*, const device half*, const device uint*, "
        "device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("emb_3")]] kernel void k_emb<0, 3, bfloat16_t>'
        "(const device uint*, const device float*, const device uint*, const device int*, "
        "const device half*, const device uint*, device bfloat16_t*, uint3, uint);",
        'template [[host_name("emb_10")]] kernel void k_emb<2, 10, bfloat16_t>'
        "(const device uint*, const device float*, const device uint*, const device int*, "
        "const device half*, const device uint*, device bfloat16_t*, uint3, uint);",
        'template [[host_name("deq_9")]] kernel void k_deq<1, 9, float>'
        "(const device uint*, const device float*, const device uint*, const device half*, "
        "const device uint*, device float*, uint3, uint, uint, uint);",
        'template [[host_name("mgu_7")]] kernel void k_mgu<0, 7, 8, 1, 1, bfloat16_t, bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, const device uint*, "
        "const device float*, const device uint*, const device float*, const device float*, "
        "const device float*, const device half*, const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("mdp_12")]] kernel void k_mdp<2, 12, 4, 0, 1, 1, float, float>'
        "(const device float*, const device uint*, const device uint*, const device uint*, "
        "const device float*, const device float*, const device half*, const device uint*, "
        "device float*, uint3, uint, uint, uint);",
        'template [[host_name("mpgu_3")]] kernel void k_mpgu<0, 3, 1, 1, bfloat16_t>'
        "(const device uint*, const device float*, const device float*, const device uint*, "
        "const device float*, const device float*, const device half*, const device float*, "
        "const device uint*, const device uint*, const device half*, const device uint*, "
        "device bfloat16_t*, uint3, uint, uint, uint);",
        'template [[host_name("mpp_10")]] kernel void k_mpp<2, 10, 0, 1, bfloat16_t>'
        "(const device uint*, const device float*, const device float*, const device half*, "
        "const device float*, const device uint*, const device uint*, const device half*, "
        "const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
    ])
    return "\n".join(lines)


def _build_lm_msl40_compile_unit() -> str:
    s = _native_mlx.load_mlx_shader
    return "\n".join([
        "#include <metal_stdlib>",
        "using namespace metal;",
        "typedef bfloat bfloat16_t;",
        s("_UTQ_MLX_LM_NAX_HEADER"),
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
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_NAX_W8A16_SK_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2, int BM, int NSG, int SWZ, typename OutT> [[kernel]] void k_fi8("
        "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
        "const device int8_t* q_x [[buffer(2)]], const device float* s_x [[buffer(3)]], "
        "const device int8_t* lut_i8 [[buffer(4)]], const device uint* params [[buffer(5)]], "
        "device OutT* y [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_NAX_FUSED_I8_LM_SRC')}}}",
        "template <int CB_ID, int RATE_X2> [[kernel]] void k_dqi8("
        "const device uint* words [[buffer(0)]], const device int8_t* lut_i8 [[buffer(1)]], "
        "const device uint* params [[buffer(2)]], device int8_t* out [[buffer(3)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s('_UTQ_MLX_NAX_DEQUANT_I8_LM_SRC')}}}",
        'template [[host_name("pi8")]] kernel void k_pi8<bfloat16_t>'
        "(const device bfloat16_t*, const device uint*, const device uint*, device int8_t*, device float*, "
        "uint3, uint, uint);",
        'template [[host_name("w8_3")]] kernel void k_w8<0, 3, 16, 4, half>'
        "(const device uint*, const device float*, const device bfloat*, const device int8_t*, "
        "const device uint*, device half*, uint3, uint, uint);",
        'template [[host_name("w8_12")]] kernel void k_w8<2, 12, 16, 4, bfloat16_t>'
        "(const device uint*, const device float*, const device bfloat*, const device int8_t*, "
        "const device uint*, device bfloat16_t*, uint3, uint, uint);",
        'template [[host_name("fi8_7")]] kernel void k_fi8<0, 7, 64, 8, 3, bfloat16_t>'
        "(const device uint*, const device float*, const device int8_t*, const device float*, "
        "const device int8_t*, const device uint*, device bfloat16_t*, uint3, uint, uint);",
        'template [[host_name("dqi8_9")]] kernel void k_dqi8<1, 9>'
        "(const device uint*, const device int8_t*, const device uint*, device int8_t*, uint3, uint, uint, uint);",
    ])


class TestUtqMlxLaneMajorCompile(unittest.TestCase):
    @unittest.skipUnless(_has_xcrun_metal(), "Requires macOS Xcode Metal compiler (xcrun metal)")
    def test_lane_major_shaders_compile_msl32_and_msl40_zero_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            p32 = root / "utq_mlx_lm_msl32.metal"
            p32.write_text(_build_lm_msl32_compile_unit(), encoding="utf-8")
            for std_flag, min_os in (("metal3.2", "15.0"), ("metal4.0", "26.0")):
                res = subprocess.run(
                    [
                        "xcrun", "-sdk", "macosx", "metal",
                        f"-std={std_flag}", f"-mmacosx-version-min={min_os}",
                        "-O3", "-Wall", "-Wextra", "-Werror",
                        "-c", str(p32), "-o", str(root / f"lm32_{std_flag}.air"),
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(res.returncode, 0, msg=f"LM MSL32 ({std_flag}):\n{res.stderr or res.stdout}")

            p40 = root / "utq_mlx_lm_nax_msl40.metal"
            p40.write_text(_build_lm_msl40_compile_unit(), encoding="utf-8")
            res40 = subprocess.run(
                [
                    "xcrun", "-sdk", "macosx", "metal",
                    "-std=metal4.0", "-mmacosx-version-min=26.0",
                    "-O3", "-Wall", "-Wextra", "-Werror",
                    "-c", str(p40), "-o", str(root / "lm40.air"),
                ],
                capture_output=True, text=True, check=False,
            )
            if res40.returncode != 0 and "invalid value 'metal4.0'" in (res40.stderr or ""):
                self.skipTest("Xcode Metal 4.0 SDK unavailable on host")
            self.assertEqual(res40.returncode, 0, msg=f"LM NAX MSL40:\n{res40.stderr or res40.stdout}")

    def test_layout_env_parsing_and_fail_closed(self) -> None:
        from utq.mlx import _get_default_mlx_layout

        with mock.patch.dict(os.environ, {"UTQ_MLX_LAYOUT": ""}, clear=False):
            self.assertEqual(_get_default_mlx_layout(), "lane_major")
        with mock.patch.dict(os.environ, {"UTQ_MLX_LAYOUT": "lane_major"}, clear=False):
            self.assertEqual(_get_default_mlx_layout(), "lane_major")
        with mock.patch.dict(os.environ, {"UTQ_MLX_LAYOUT": "CANONICAL"}, clear=False):
            self.assertEqual(_get_default_mlx_layout(), "canonical")
        with mock.patch.dict(os.environ, {"UTQ_MLX_LAYOUT": "bogus"}, clear=False):
            with self.assertRaises(ValueError):
                _get_default_mlx_layout()

    def test_fast_plan_box_key_and_weakref_invalidation_cpu(self) -> None:
        from utq.mlx._state import _FastPlanBox

        class _Arr:
            pass

        a, b = _Arr(), _Arr()
        box = _FastPlanBox()
        self.assertFalse(box.matches(("k1",), a))
        box.store(("k1", 0, "lane_major"), ("plan_a",), a)
        self.assertTrue(box.matches(("k1", 0, "lane_major"), a))
        self.assertFalse(box.matches(("k1", 1, "lane_major"), a))
        self.assertFalse(box.matches(("k1", 0, "canonical"), a))
        self.assertFalse(box.matches(("k1", 0, "lane_major"), b))
        box.clear()
        self.assertFalse(box.matches(("k1", 0, "lane_major"), a))

    def test_tensor_replacement_geometry_and_sibling_pending_invalidation_cpu(self) -> None:
        """CPU-only check: replaced MLX tensors validate live geometry and invalidate pending sibling outputs."""
        from math import prod
        from types import SimpleNamespace as NS

        import utq.mlx as mp
        from utq.mlx import layout, linear, moe, siblings

        class _Arr:
            def __init__(self, shape: tuple[int, ...], dtype: str = "u32", tag: str = "") -> None:
                self.shape, self.ndim, self.size, self.dtype, self.tag = shape, len(shape), prod(shape), dtype, tag

            def reshape(self, *sh: int) -> "_Arr":
                return _Arr(sh, self.dtype, self.tag)

        fake_mx = NS(array=lambda v, dtype=None: v, uint32="u32", int32="i32", uint16="u16", int16="i16", uint8="u8", int8="i8", bfloat16="bf16", float32="f32", float16="f16")
        fake_nn = NS(Module=dict)
        arr = lambda k, tag: layout._mark_lm_trellis(_Arr((2, k // 8, 32), tag=tag))  # noqa: E731
        exp = lambda k, n: layout._mark_lm_trellis(_Arr((4, n // 32, k // 8, 32)))  # noqa: E731
        saved_lin, saved_moe = linear._UTQ_MLX_LINEAR_CLS, moe._UTQ_MLX_SWITCH_GLU_CLS
        try:
            linear._UTQ_MLX_LINEAR_CLS = None
            moe._UTQ_MLX_SWITCH_GLU_CLS = None
            with (
                mock.patch.object(mp, "_require_mlx", return_value=(fake_mx, fake_nn)),
                mock.patch.object(mp, "_IS_ULTRA_GPU", False),
                mock.patch.object(linear, "_get_lut_f16", side_effect=lambda c: c),
                mock.patch.object(linear, "_get_lm_kernels", return_value={"dec_c1_1": lambda **kw: [_Arr(kw["output_shapes"][0], tag=kw["inputs"][2].tag)]}),
                mock.patch.object(siblings, "_get_lut_f16", side_effect=lambda c: c),
                mock.patch.object(siblings, "_get_lm_kernels", return_value={"dec_c1_2": lambda **kw: [_Arr((1, 64), tag=kw["inputs"][i].tag) for i in (2, 4)]}),
                mock.patch.object(moe, "_get_lut_f16", side_effect=lambda c: c),
                mock.patch.object(moe, "_get_dummy_f32", return_value=None),
                mock.patch.object(moe, "_choose_moe_dec_sk_tg", return_value=1),
                mock.patch.object(moe, "_get_lm_kernels", return_value={"moe_dec_gu_act": lambda **kw: [_Arr(kw["output_shapes"][0], "bf16")], "moe_dec_proj": lambda **kw: [_Arr(kw["output_shapes"][0], "bf16")]}),
            ):
                lin_cls, moe_cls = linear._get_utq_mlx_linear_cls(), moe._get_utq_mlx_switch_glu_cls()
                su, sr, x = _Arr((8,)), _Arr((64,), "f32"), _Arr((1, 256), "bf16")
                a, b = lin_cls(arr(256, "init"), sr, su, 1, layout="lane_major"), lin_cls(arr(256, "init"), sr, su, 1, layout="lane_major")
                self.assertEqual(a(x).tag, "init")
                a.trellis = arr(128, "shrunk")
                with self.assertRaises(ValueError):
                    a(x)
                a.trellis = arr(256, "init")
                grp = siblings._FusedSiblingGroup([a, b])
                a._fused_group = b._fused_group = grp
                a._fused_idx, b._fused_idx = 0, 1
                with siblings._sibling_fusion_scope(grp):
                    self.assertEqual(a(x).tag, "init")
                    b.trellis = arr(256, "fresh")
                    self.assertEqual(b(x).tag, "fresh")
                with siblings._sibling_fusion_scope(grp):
                    a(x)
                    b.trellis = arr(128, "bad")
                    with self.assertRaises(ValueError):
                        b(x)
                m = moe_cls(exp(256, 128), _Arr((4, 128), "f32"), su, 1, exp(256, 128), _Arr((4, 128), "f32"), su, 1, exp(128, 256), _Arr((4, 256), "f32"), _Arr((4,)), 1, layout="lane_major")
                ids = _Arr((1, 2))
                m(x, ids)
                m.gate_trellis = exp(128, 128)
                with self.assertRaises(ValueError):
                    m(x, ids)
        finally:
            linear._UTQ_MLX_LINEAR_CLS, moe._UTQ_MLX_SWITCH_GLU_CLS = saved_lin, saved_moe


@unittest.skipUnless(
    RUN_LIVE_METAL and _has_mlx_metal(),
    "Opt-in live Metal GPU tests disabled (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon with MLX)",
)
class TestUtqMlxLaneMajorZeroUlp(unittest.TestCase):
    def test_all_15_pairs_0ulp_dense_dequant_embed_and_prefill(self) -> None:
        """Verify literal 0-ULP bit-exact equivalence (`lm` == `v1`) across all 15 legal (rate_x2, cb_id) pairs."""
        import mlx.core as mx
        import numpy as np
        import utq.mlx as mp

        rng = np.random.default_rng(20261217)
        self.assertEqual(len(ALL_15_LEGAL_PAIRS), 15)

        for rate_x2, cid in ALL_15_LEGAL_PAIRS:
            # Odd K/128 (K=384) + padded non-aligned orig_shape (73, 317)
            pad_n, pad_k = 96, 384
            orig_n, orig_k = 73, 317
            tw_v1, sr, su = _make_dense_arrays(rng, pad_n, pad_k, rate_x2)
            tw_lm = mp.transcode_to_lane_major(tw_v1)
            self.assertEqual(tuple(tw_lm.shape), tuple(tw_v1.shape))
            self.assertEqual(tw_lm.nbytes, tw_v1.nbytes)
            self.assertIs(mp.transcode_to_lane_major(tw_lm), tw_lm)
            self.assertTrue(mp._is_lm_trellis(tw_lm))
            self.assertFalse(mp._is_lm_trellis(tw_v1))

            # 1. C=1 fused decode (BF16 half-acc, FP16 half-acc, FP32 exact)
            x1_f32 = mx.array((rng.standard_normal((1, orig_k)) * 0.25).astype(np.float32))
            for dt, ex in ((mx.bfloat16, False), (mx.float16, False), (mx.float32, True)):
                x1 = x1_f32.astype(dt)
                y_v1 = mp.utq_mlx_linear(x1, tw_v1, sr, su, cid, orig_shape=(orig_n, orig_k), exact_fp32=ex)
                y_lm = mp.utq_mlx_linear(x1, tw_lm, sr, su, cid, orig_shape=(orig_n, orig_k), exact_fp32=ex)
                self.assertTrue(
                    _bit_equal(y_v1, y_lm),
                    f"C=1 0-ULP mismatch r={rate_x2} cb={cid} dt={dt} exact={ex}",
                )

            # 2. Full dequantize_utq_mlx
            w_v1 = mp.dequantize_utq_mlx(tw_v1, sr, su, cid, orig_shape=(orig_n, orig_k), out_dtype=mx.float32)
            w_lm = mp.dequantize_utq_mlx(tw_lm, sr, su, cid, orig_shape=(orig_n, orig_k), out_dtype=mx.float32)
            self.assertTrue(_bit_equal(w_v1, w_lm), f"dequant 0-ULP mismatch r={rate_x2} cb={cid}")

            # 3. On-the-fly embedding lookup (valid + OOB NaN)
            tids = mx.array([0, 1, 31, 32, orig_n - 1, -1, orig_n], dtype=mx.int32)
            e_v1 = mp.utq_mlx_embedding(tids, tw_v1, sr, su, cid, orig_shape=(orig_n, orig_k), strict_bounds=False)
            e_lm = mp.utq_mlx_embedding(tids, tw_lm, sr, su, cid, orig_shape=(orig_n, orig_k), strict_bounds=False)
            self.assertTrue(_bit_equal(e_v1[:5], e_lm[:5]), f"embed 0-ULP mismatch r={rate_x2} cb={cid}")
            self.assertTrue(bool(mx.all(mx.isnan(e_lm[5:])).item()), f"embed OOB NaN missing r={rate_x2} cb={cid}")

            # 4. MSL 3.2 dequant_q prefill (UTQ_MLX_DISABLE_NAX=1)
            x20_bf = mx.array((rng.standard_normal((20, orig_k)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
            with mock.patch.dict(os.environ, {"UTQ_MLX_DISABLE_NAX": "1"}, clear=False):
                p_v1 = mp.utq_mlx_linear(x20_bf, tw_v1, sr, su, cid, orig_shape=(orig_n, orig_k))
                p_lm = mp.utq_mlx_linear(x20_bf, tw_lm, sr, su, cid, orig_shape=(orig_n, orig_k))
            self.assertTrue(_bit_equal(p_v1, p_lm), f"MSL 3.2 prefill 0-ULP mismatch r={rate_x2} cb={cid}")

    def test_all_15_pairs_0ulp_moe_switch_glu_decode_and_prefill(self) -> None:
        """Verify 0-ULP bit-exactness across all 15 (rate_x2, cb_id) pairs for 4D MoE SwitchGLU decode & prefill."""
        import mlx.core as mx
        import numpy as np
        import utq.mlx as mp

        rng = np.random.default_rng(20261218)
        num_e, top_k = 6, 2
        pad_h, pad_i = 256, 128
        orig_h, orig_i = 211, 109

        for idx_i, (rate_x2, cid) in enumerate(ALL_15_LEGAL_PAIRS):
            per_e_su = (idx_i % 2 == 1)
            act_mode = idx_i % 4
            with_bias = (idx_i % 3 == 0)

            gw_v1, gsr, gsu = _make_moe_arrays(rng, num_e, pad_i, pad_h, rate_x2, per_expert_su=per_e_su)
            uw_v1, usr, _ = _make_moe_arrays(rng, num_e, pad_i, pad_h, rate_x2, shared_su=gsu)
            dw_v1, dsr, dsu = _make_moe_arrays(rng, num_e, pad_h, pad_i, rate_x2, per_expert_su=per_e_su)
            gb = mx.array((rng.standard_normal((num_e, orig_i)) * 0.05).astype(np.float32)) if with_bias else None
            ub = mx.array((rng.standard_normal((num_e, orig_i)) * 0.05).astype(np.float32)) if with_bias else None
            db = mx.array((rng.standard_normal((num_e, orig_h)) * 0.05).astype(np.float32)) if with_bias else None

            moe_v1 = mp.UTQMLXSwitchGLU(
                gw_v1, gsr, gsu, cid, uw_v1, usr, gsu, cid, dw_v1, dsr, dsu, cid,
                gate_orig_shape=(num_e, orig_i, orig_h),
                up_orig_shape=(num_e, orig_i, orig_h),
                down_orig_shape=(num_e, orig_h, orig_i),
                gate_bias=gb, up_bias=ub, down_bias=db,
                act_mode=act_mode, min_slots_per_expert=1.0, layout="canonical",
            )
            moe_lm = mp.UTQMLXSwitchGLU(
                gw_v1, gsr, gsu, cid, uw_v1, usr, gsu, cid, dw_v1, dsr, dsu, cid,
                gate_orig_shape=(num_e, orig_i, orig_h),
                up_orig_shape=(num_e, orig_i, orig_h),
                down_orig_shape=(num_e, orig_h, orig_i),
                gate_bias=gb, up_bias=ub, down_bias=db,
                act_mode=act_mode, min_slots_per_expert=1.0, layout="lane_major",
            )
            # Strictly 1.000x resident weight bytes
            from mlx.utils import tree_flatten

            bytes_v1 = sum(v.nbytes for _, v in tree_flatten(moe_v1.parameters()))
            bytes_lm = sum(v.nbytes for _, v in tree_flatten(moe_lm.parameters()))
            self.assertEqual(bytes_lm, bytes_v1)

            # Decode M=1 (BF16 + FP32 exact) & Grouped Prefill M=20 (BF16)
            for m_val, dt in ((1, mx.bfloat16), (1, mx.float32), (20, mx.bfloat16)):
                x = mx.array((rng.standard_normal((m_val, orig_h)) * 0.25).astype(np.float32)).astype(dt)
                inds = mx.array(rng.integers(0, num_e, size=(m_val, top_k), dtype=np.uint32))
                y_v1 = moe_v1(x, inds)
                y_lm = moe_lm(x, inds)
                self.assertTrue(
                    _bit_equal(y_v1, y_lm),
                    f"MoE fused 0-ULP mismatch r={rate_x2} cb={cid} M={m_val} dt={dt} act={act_mode}",
                )

            # Unfused MoE path (distinct gate/up rates or non-aliased s_u)
            if idx_i in (0, 7, 14):
                usu_sep = mx.array(rng.integers(0, 2**32, size=tuple(gsu.shape), dtype=np.uint32))
                u_v1 = mp.UTQMLXSwitchGLU(gw_v1, gsr, gsu, cid, uw_v1, usr, usu_sep, cid, dw_v1, dsr, dsu, cid, gate_orig_shape=(num_e, orig_i, orig_h), up_orig_shape=(num_e, orig_i, orig_h), down_orig_shape=(num_e, orig_h, orig_i), min_slots_per_expert=1.0, layout="canonical")
                u_lm = mp.UTQMLXSwitchGLU(gw_v1, gsr, gsu, cid, uw_v1, usr, usu_sep, cid, dw_v1, dsr, dsu, cid, gate_orig_shape=(num_e, orig_i, orig_h), up_orig_shape=(num_e, orig_i, orig_h), down_orig_shape=(num_e, orig_h, orig_i), min_slots_per_expert=1.0, layout="lane_major")
                for m_val in (1, 20):
                    x = mx.array((rng.standard_normal((m_val, orig_h)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
                    inds = mx.array(rng.integers(0, num_e, size=(m_val, top_k), dtype=np.uint32))
                    self.assertTrue(
                        _bit_equal(u_v1(x, inds), u_lm(x, inds)),
                        f"MoE unfused 0-ULP mismatch r={rate_x2} cb={cid} M={m_val}",
                    )

    def test_fused_siblings_batched_decode_and_nax_0ulp(self) -> None:
        """Verify 0-ULP for 2-way/3-way fused siblings, B_TOK=1/2/4/8 batched decode, and Metal 4 NAX."""
        import mlx.core as mx
        import numpy as np
        import utq.mlx as mp

        rng = np.random.default_rng(20261219)
        pad_k, orig_k = 512, 477
        su = mx.array(rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32))

        for rate_x2, cid in ((3, 0), (5, 0), (8, 1), (9, 2), (12, 2)):
            tw0, sr0, _ = _make_dense_arrays(rng, 128, pad_k, rate_x2, s_u=su)
            tw1, sr1, _ = _make_dense_arrays(rng, 96, pad_k, rate_x2, s_u=su)
            tw2, sr2, _ = _make_dense_arrays(rng, 64, pad_k, rate_x2, s_u=su)

            # 1. Fused 2-way & 3-way sibling C=1 decode (BF16 + FP32 exact)
            for n_sib in (2, 3):
                specs = [(tw0, sr0, 117), (tw1, sr1, 83), (tw2, sr2, 59)][:n_sib]
                mods_v1 = [mp.UTQMLXLinear(t, s, su, cid, orig_shape=(on, orig_k), layout="canonical") for t, s, on in specs]
                mods_lm = [mp.UTQMLXLinear(t, s, su, cid, orig_shape=(on, orig_k), layout="lane_major") for t, s, on in specs]
                mp._wire_sibling_groups([(f"p.m{i}", m) for i, m in enumerate(mods_v1)])
                mp._wire_sibling_groups([(f"p.m{i}", m) for i, m in enumerate(mods_lm)])

                for dt in (mx.bfloat16, mx.float32):
                    x1 = mx.array((rng.standard_normal((1, orig_k)) * 0.25).astype(np.float32)).astype(dt)
                    with mp._sibling_fusion_scope(*mods_v1):
                        outs_v1 = [m(x1) for m in mods_v1]
                    with mp._sibling_fusion_scope(*mods_lm):
                        outs_lm = [m(x1) for m in mods_lm]
                    for i, (ov, ol) in enumerate(zip(outs_v1, outs_lm)):
                        self.assertTrue(
                            _bit_equal(ov, ol),
                            f"Sibling {n_sib}-way[{i}] 0-ULP mismatch r={rate_x2} cb={cid} dt={dt}",
                        )

            # 2. Batched decode B_TOK=1, 2, 4, 8 (K=512 -> aligned split boundaries -> 0-ULP!)
            tw0_lm = mp.transcode_to_lane_major(tw0)
            for m_val in (1, 2, 4, 8):
                xm = mx.array((rng.standard_normal((m_val, orig_k)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
                with mock.patch.dict(os.environ, {"UTQ_MLX_DISABLE_NAX": "1"}, clear=False):
                    # split_k=2 forces dec_batch + red even at M=1
                    sk = 2 if m_val == 1 else None
                    yv = mp.utq_mlx_linear(xm, tw0, sr0, su, cid, orig_shape=(117, orig_k), split_k=sk)
                    yl = mp.utq_mlx_linear(xm, tw0_lm, sr0, su, cid, orig_shape=(117, orig_k), split_k=sk)
                self.assertTrue(_bit_equal(yv, yl), f"dec_batch 0-ULP mismatch r={rate_x2} cb={cid} M={m_val}")

            # 3. Metal 4 NAX all 3 regimes (M=8 W8A16, M=64 fused INT8, M=256 two-stage INT8)
            if mp._has_nax_metal4(mx):
                for m_val in (8, 64, 256):
                    xm = mx.array((rng.standard_normal((m_val, orig_k)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
                    yv = mp.utq_mlx_linear(xm, tw0, sr0, su, cid, orig_shape=(117, orig_k))
                    yl = mp.utq_mlx_linear(xm, tw0_lm, sr0, su, cid, orig_shape=(117, orig_k))
                    self.assertTrue(_bit_equal(yv, yl), f"NAX 0-ULP mismatch r={rate_x2} cb={cid} M={m_val}")

    def test_odd_k384_batch_and_tp_sharding_parity(self) -> None:
        """Verify odd K/128 (K=384) batched decode + TP=2 sharding on lane-major linear & SwitchGLU."""
        import mlx.core as mx
        import numpy as np
        import utq.mlx as mp

        class _FakeGrp:
            def __init__(self, rank: int, size: int) -> None:
                self._r, self._s = rank, size

            def rank(self) -> int: return self._r
            def size(self) -> int: return self._s

        rng = np.random.default_rng(20261220)
        # Odd K/128 = 3 (K=384) batched decode parity (v1 vs lm)
        tw, sr, su = _make_dense_arrays(rng, 128, 384, 7)
        tw_lm = mp.transcode_to_lane_major(tw)
        xm = mx.array((rng.standard_normal((6, 355)) * 0.25).astype(np.float32))
        yv = mp.utq_mlx_linear(xm, tw, sr, su, 0, orig_shape=(113, 355), exact_fp32=True)
        yl = mp.utq_mlx_linear(xm, tw_lm, sr, su, 0, orig_shape=(113, 355), exact_fp32=True)
        mx.eval(yv, yl)
        self.assertLess(float(mx.max(mx.abs(yv - yl)).item()), 1e-5)

        # TP=2 all-to-sharded & sharded-to-all on UTQMLXLinear (lm == v1 bit-exact!)
        tw_tp, sr_tp, su_tp = _make_dense_arrays(rng, 128, 256, 5)
        lin_v1 = mp.UTQMLXLinear(tw_tp, sr_tp, su_tp, 0, layout="canonical")
        lin_lm = mp.UTQMLXLinear(tw_tp, sr_tp, su_tp, 0, layout="lane_major")
        x1 = mx.array((rng.standard_normal((1, 256)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
        for mode in ("all-to-sharded", "sharded-to-all"):
            for r in (0, 1):
                sv = lin_v1.shard(mode, group=_FakeGrp(r, 2), all_reduce=False)
                sl = lin_lm.shard(mode, group=_FakeGrp(r, 2), all_reduce=False)
                self.assertEqual(sl._layout, "lane_major")
                self.assertTrue(mp._is_lm_trellis(sl.trellis))
                xin = x1 if mode == "all-to-sharded" else x1[:, r * 128 : (r + 1) * 128]
                self.assertTrue(_bit_equal(sv(xin), sl(xin)), f"TP {mode} r={r} 0-ULP mismatch")

        # TP=2 on UTQMLXSwitchGLU (lm == v1 bit-exact!)
        gw, gsr, gsu = _make_moe_arrays(rng, 4, 256, 256, 5)
        uw, usr, _ = _make_moe_arrays(rng, 4, 256, 256, 5, shared_su=gsu)
        dw, dsr, dsu = _make_moe_arrays(rng, 4, 256, 256, 5)
        m_v1 = mp.UTQMLXSwitchGLU(gw, gsr, gsu, 0, uw, usr, gsu, 0, dw, dsr, dsu, 0, layout="canonical")
        m_lm = mp.UTQMLXSwitchGLU(gw, gsr, gsu, 0, uw, usr, gsu, 0, dw, dsr, dsu, 0, layout="lane_major")
        m_v1.shard(group=_FakeGrp(1, 2), all_reduce=False)
        m_lm.shard(group=_FakeGrp(1, 2), all_reduce=False)
        inds = mx.array([[0, 3]], dtype=mx.uint32)
        self.assertTrue(_bit_equal(m_v1(x1, inds), m_lm(x1, inds)))

        # Reject passing an already-lm trellis with explicit layout='canonical'
        with self.assertRaises(ValueError):
            mp.UTQMLXLinear(tw_lm, sr, su, 0, layout="canonical")

    def test_pad_k_alignment_and_fast_plan_box_mutation_invalidation(self) -> None:
        """Reject pad_k % 128 != 0 (e.g. K=64) and invalidate cached fast plans on any attribute mutation."""
        import mlx.core as mx
        import numpy as np
        import utq.mlx as mp

        rng = np.random.default_rng(20261221)

        # 1. Reject K=64 (n_cb=8 -> pad_k=64, not a multiple of 128) in transcode and UTQMLXLinear.
        tw_k64 = mx.array(rng.integers(0, 2**32, size=(2, 8, 20), dtype=np.uint32))
        sr_k64 = mx.array(np.full((64,), 0.05, dtype=np.float32))
        su_k64 = mx.array(rng.integers(0, 2**32, size=(2,), dtype=np.uint32))
        with self.assertRaisesRegex(ValueError, "128"):
            mp.transcode_to_lane_major(tw_k64)
        for lay in ("lane_major", "canonical"):
            with self.assertRaisesRegex(ValueError, "128"):
                mp.UTQMLXLinear(tw_k64, sr_k64, su_k64, 0, layout=lay)

        # 2. UTQMLXLinear _c1_box invalidates on codebook_id, out_features, _layout, and trellis replacement.
        tw_v1, sr, su = _make_dense_arrays(rng, 128, 256, 8)
        lin = mp.UTQMLXLinear(tw_v1, sr, su, 1, orig_shape=(100, 256), layout="lane_major")
        x1 = mx.array((rng.standard_normal((1, 256)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
        y_cb1 = lin(x1)
        mx.eval(y_cb1)
        self.assertEqual(tuple(y_cb1.shape), (1, 100))

        # Mutate codebook_id 1 -> 2 (both valid for rate_x2=8): must rebuild plan and match fresh cb=2 module!
        lin.codebook_id = 2
        y_cb2 = lin(x1)
        ref_cb2 = mp.UTQMLXLinear(tw_v1, sr, su, 2, orig_shape=(100, 256), layout="lane_major")(x1)
        self.assertTrue(_bit_equal(y_cb2, ref_cb2))
        self.assertFalse(_bit_equal(y_cb1, y_cb2))

        # Mutate out_features 100 -> 80: must rebuild output shape & params immediately!
        lin.out_features = 80
        y_80 = lin(x1)
        mx.eval(y_80)
        self.assertEqual(tuple(y_80.shape), (1, 80))
        self.assertTrue(_bit_equal(y_80, ref_cb2[:, :80]))

        # 3. _FusedSiblingGroup _fast_box invalidates on codebook_id / out_features mutation.
        tw0, sr0, _ = _make_dense_arrays(rng, 96, 256, 8, s_u=su)
        tw1, sr1, _ = _make_dense_arrays(rng, 64, 256, 8, s_u=su)
        m0 = mp.UTQMLXLinear(tw0, sr0, su, 1, orig_shape=(80, 256), layout="lane_major")
        m1 = mp.UTQMLXLinear(tw1, sr1, su, 1, orig_shape=(50, 256), layout="lane_major")
        mp._wire_sibling_groups([("p.m0", m0), ("p.m1", m1)])
        with mp._sibling_fusion_scope(m0, m1):
            s0_cb1, s1_cb1 = m0(x1), m1(x1)
        mx.eval(s0_cb1, s1_cb1)

        m0.codebook_id = 2
        m1.codebook_id = 2
        m0.out_features = 64
        with mp._sibling_fusion_scope(m0, m1):
            s0_cb2, s1_cb2 = m0(x1), m1(x1)
        ref_s0 = mp.UTQMLXLinear(tw0, sr0, su, 2, orig_shape=(64, 256), layout="lane_major")(x1)
        ref_s1 = mp.UTQMLXLinear(tw1, sr1, su, 2, orig_shape=(50, 256), layout="lane_major")(x1)
        self.assertTrue(_bit_equal(s0_cb2, ref_s0))
        self.assertTrue(_bit_equal(s1_cb2, ref_s1))
        self.assertFalse(_bit_equal(s1_cb1, s1_cb2))

        # 4. UTQMLXSwitchGLU _dec_box invalidates on act_mode / swiglu_limit / linear_beta / codebook_id mutation.
        gw, gsr, gsu = _make_moe_arrays(rng, 4, 128, 256, 8)
        uw, usr, _ = _make_moe_arrays(rng, 4, 128, 256, 8, shared_su=gsu)
        dw, dsr, dsu = _make_moe_arrays(rng, 4, 256, 128, 8)
        moe = mp.UTQMLXSwitchGLU(gw, gsr, gsu, 1, uw, usr, gsu, 1, dw, dsr, dsu, 1, act_mode=0, swiglu_limit=0.0, linear_beta=0.0, layout="lane_major")
        inds = mx.array([[0, 2]], dtype=mx.uint32)
        y_act0 = moe(x1, inds)
        mx.eval(y_act0)

        moe.act_mode, moe.swiglu_limit, moe.linear_beta = 3, 1.5, 0.35
        y_act3 = moe(x1, inds)
        ref_act3 = mp.UTQMLXSwitchGLU(gw, gsr, gsu, 1, uw, usr, gsu, 1, dw, dsr, dsu, 1, act_mode=3, swiglu_limit=1.5, linear_beta=0.35, layout="lane_major")(x1, inds)
        self.assertTrue(_bit_equal(y_act3, ref_act3))
        self.assertFalse(_bit_equal(y_act0, y_act3))

        moe.gate_codebook_id, moe.up_codebook_id = 2, 2
        y_mcb2 = moe(x1, inds)
        ref_mcb2 = mp.UTQMLXSwitchGLU(gw, gsr, gsu, 2, uw, usr, gsu, 2, dw, dsr, dsu, 1, act_mode=3, swiglu_limit=1.5, linear_beta=0.35, layout="lane_major")(x1, inds)
        self.assertTrue(_bit_equal(y_mcb2, ref_mcb2))
        self.assertFalse(_bit_equal(y_act3, y_mcb2))


if __name__ == "__main__":
    unittest.main()
