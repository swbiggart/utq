# SPDX-License-Identifier: Apache-2.0
"""0-ULP bit-exactness, single-pass dispatch, and MSL 3.2/4.0 compile tests for MLX exact-verify kernels."""
from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import _native_mlx  # noqa: E402

RUN_LIVE_METAL = os.environ.get("UTQ_RUN_METAL_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")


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


def _bit_equal(a: Any, b: Any) -> bool:
    import mlx.core as mx
    import numpy as np

    mx.eval(a, b)
    if a.dtype in (mx.bfloat16, mx.float16):
        return bool(np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16))))
    a32 = np.array(a.astype(mx.float32).view(mx.uint32))
    b32 = np.array(b.astype(mx.float32).view(mx.uint32))
    return bool(np.array_equal(a32, b32))


def _build_exact_verify_compile_unit(is_lm: bool) -> str:
    s = _native_mlx.load_mlx_shader
    hdr = s("_UTQ_MLX_EXACT_LM_HEADER" if is_lm else "_UTQ_MLX_EXACT_CAN_HEADER")
    sfx = "_LM_SRC" if is_lm else "_SRC"
    lines = [
        "#include <metal_stdlib>",
        "using namespace metal;",
        "typedef bfloat bfloat16_t;",
        hdr,
        "template <int CB_ID, int RATE_X2, int SK_TG, int B_TOK, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_ex1("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device half* lut_f16 [[buffer(4)]], const device uint* params [[buffer(5)]], "
        "device OutT* y0 [[buffer(6)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s(f'_UTQ_MLX_DEC_EXACT_1{sfx}')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int B_TOK, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_ex2("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device uint* w1 [[buffer(4)]], const device float* sr1 [[buffer(5)]], "
        "const device half* lut_f16 [[buffer(6)]], const device uint* params [[buffer(7)]], "
        "device OutT* y0 [[buffer(8)]], device OutT* y1 [[buffer(9)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s(f'_UTQ_MLX_DEC_EXACT_2{sfx}')}}}",
        "template <int CB_ID, int RATE_X2, int SK_TG, int B_TOK, int ACC_HALF, typename InT, typename OutT> "
        "[[kernel]] void k_ex3("
        "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
        "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
        "const device uint* w1 [[buffer(4)]], const device float* sr1 [[buffer(5)]], "
        "const device uint* w2 [[buffer(6)]], const device float* sr2 [[buffer(7)]], "
        "const device half* lut_f16 [[buffer(8)]], const device uint* params [[buffer(9)]], "
        "device OutT* y0 [[buffer(10)]], device OutT* y1 [[buffer(11)]], device OutT* y2 [[buffer(12)]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
        "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{s(f'_UTQ_MLX_DEC_EXACT_3{sfx}')}}}",
    ]
    bf_sig1 = (
        "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
        "const device half*, const device uint*, device bfloat16_t*, uint3, uint, uint, uint)"
    )
    f32_sig1 = (
        "(const device float*, const device uint*, const device uint*, const device float*, "
        "const device half*, const device uint*, device float*, uint3, uint, uint, uint)"
    )
    h_sig2 = (
        "(const device half*, const device uint*, const device uint*, const device float*, "
        "const device uint*, const device float*, const device half*, const device uint*, "
        "device half*, device half*, uint3, uint, uint, uint)"
    )
    bf_sig3 = (
        "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
        "const device uint*, const device float*, const device uint*, const device float*, "
        "const device half*, const device uint*, device bfloat16_t*, device bfloat16_t*, "
        "device bfloat16_t*, uint3, uint, uint, uint)"
    )
    insts = [
        ("ex1_r3_sk1_b2_bf", "k_ex1<0, 3, 1, 2, 1, bfloat16_t, bfloat16_t>", bf_sig1),
        ("ex1_r8_sk8_b4_bf", "k_ex1<2, 8, 8, 4, 1, bfloat16_t, bfloat16_t>", bf_sig1),
        ("ex1_r12_sk4_b4_f32", "k_ex1<2, 12, 4, 4, 0, float, float>", f32_sig1),
        ("ex2_r10_sk8_b4_h", "k_ex2<2, 10, 8, 4, 1, half, half>", h_sig2),
        ("ex3_r9_sk4_b2_bf0", "k_ex3<1, 9, 4, 2, 0, bfloat16_t, bfloat16_t>", bf_sig3),
    ]
    for host_name, tmpl, sig in insts:
        lines.append(f'template [[host_name("{host_name}")]] kernel void {tmpl}{sig};')
    return "\n".join(lines)


class TestUtqMlxExactVerifyCompile(unittest.TestCase):
    @unittest.skipUnless(_has_xcrun_metal(), "Apple xcrun metal toolchain unavailable")
    def test_exact_verify_shaders_compile_metal32_and_metal40_werror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for label, is_lm in (("can", False), ("lm", True)):
                src_path = root / f"exact_verify_{label}.metal"
                src_path.write_text(_build_exact_verify_compile_unit(is_lm), encoding="utf-8")
                for std, ver in (("metal3.2", "15.0"), ("metal4.0", "26.0")):
                    out_air = root / f"exact_{label}_{std}.air"
                    cmd = [
                        "xcrun", "-sdk", "macosx", "metal",
                        f"-std={std}", f"-mmacosx-version-min={ver}",
                        "-O3", "-Wall", "-Wextra", "-Werror",
                        "-c", str(src_path), "-o", str(out_air),
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    self.assertEqual(
                        res.returncode, 0,
                        f"Metal {std} compile failed for exact_verify_{label}:\n{res.stderr}",
                    )


class TestUtqMlxExactVerifyStdlibUnit(unittest.TestCase):
    def test_choose_exact_btok_powers_of_two(self) -> None:
        from utq.mlx.exact_verify import _choose_exact_btok

        self.assertEqual(_choose_exact_btok(2), 2)
        for m in (3, 4, 5, 8, 16):
            self.assertEqual(_choose_exact_btok(m), 4)

    def test_duck_typed_mock_linear_falls_back_safely(self) -> None:
        from utq.mlx.exact_verify import utq_exact_verify_linear

        seen_slices: list[tuple[int, ...]] = []

        class _FakeArr:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.shape = shape
                self.ndim = len(shape)

            def __getitem__(self, item: Any) -> "_FakeArr":
                del item
                return _FakeArr((1, 1, self.shape[-1]))

        class _FakeMx:
            @staticmethod
            def contiguous(a: Any) -> Any:
                return a

            @staticmethod
            def concatenate(xs: list[Any], axis: int = 0) -> Any:
                del axis
                return _FakeArr((1, len(xs), xs[0].shape[-1]))

        class _MockLin:
            def __call__(self, x: Any) -> Any:
                seen_slices.append(x.shape)
                return x

        out = utq_exact_verify_linear(_FakeMx(), _MockLin(), _FakeArr((1, 3, 128)))
        self.assertEqual(out.shape, (1, 3, 128))
        self.assertEqual(len(seen_slices), 3)


@unittest.skipUnless(
    RUN_LIVE_METAL and _has_mlx_metal(),
    "Opt-in live Metal GPU tests disabled (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon with MLX)",
)
class TestUtqMlxExactVerifyParityGPU(unittest.TestCase):
    def test_single_linear_zero_ulp_all_layouts_dtypes_and_rates(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear
        from utq.mlx.exact_verify import _singleton_eval_linear, utq_exact_verify_linear

        rng = np.random.default_rng(20261218)
        pairs = ((3, 0), (4, 0), (6, 0), (8, 2), (9, 1), (10, 2), (12, 2))
        for layout in ("lane_major", "canonical"):
            for rx2, cid in pairs:
                pad_n, pad_k = 128, 256
                orig_n, orig_k = 113, 243
                tw = mx.array(rng.integers(0, 2**32, size=(pad_n // 32, pad_k // 8, 4 * rx2), dtype=np.uint32))
                sr = mx.array((0.03 + 0.04 * rng.random(pad_n)).astype(np.float32))
                su = mx.array(rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32))
                bias = mx.array(rng.standard_normal(orig_n).astype(np.float32))
                for exact_fp32 in (False, True):
                    lin = UTQMLXLinear(
                        tw, sr, su, codebook_id=cid, orig_shape=(orig_n, orig_k),
                        bias=bias, exact_fp32=exact_fp32, layout=layout,
                    )
                    mx.eval(lin.trellis, lin.s_row, lin.s_u, lin.bias)
                    all_dt = rx2 in (4, 10) and not exact_fp32
                    dtypes = (mx.bfloat16, mx.float16, mx.float32) if all_dt else (mx.bfloat16,)
                    for dt in dtypes:
                        for shape in ((1, 2, orig_k), (1, 3, orig_k), (1, 4, orig_k), (2, 3, orig_k)):
                            x = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dt)
                            mx.eval(x)
                            ref = _singleton_eval_linear(mx, lin, x)
                            got = utq_exact_verify_linear(mx, lin, x)
                            msg = (
                                f"0-ULP drift: layout={layout} rx2={rx2} cid={cid} "
                                f"exact_fp32={exact_fp32} dt={dt} shape={shape}"
                            )
                            self.assertTrue(_bit_equal(got, ref), msg)

    def test_fused_siblings_2way_and_3way_zero_ulp_and_single_pass(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear
        from utq.mlx import exact_verify as ev_mod
        from utq.mlx.exact_verify import utq_exact_verify_linear, utq_exact_verify_linears
        from utq.mlx.siblings import _FusedSiblingGroup, _SharedRotGroup, _sibling_fusion_scope

        rng = np.random.default_rng(771218)
        in_k = 256
        su = mx.array(rng.integers(0, 2**32, size=(in_k // 32,), dtype=np.uint32))
        mx.eval(su)

        def _mk(out_n: int, rx2: int, cid: int, layout: str, with_bias: bool = False) -> Any:
            pad_n = ((out_n + 31) // 32) * 32
            tw = mx.array(rng.integers(0, 2**32, size=(pad_n // 32, in_k // 8, 4 * rx2), dtype=np.uint32))
            sr = mx.array((0.02 + 0.05 * rng.random(pad_n)).astype(np.float32))
            b = mx.array(rng.standard_normal(out_n).astype(np.float32)) if with_bias else None
            lin = UTQMLXLinear(tw, sr, su, codebook_id=cid, orig_shape=(out_n, in_k), bias=b, layout=layout)
            mx.eval(lin.trellis, lin.s_row, lin.s_u)
            return lin

        for layout in ("lane_major", "canonical"):
            for n_way, rx2, cid in ((2, 10, 2), (3, 8, 2)):
                dims = (192, 117) if n_way == 2 else (256, 96, 128)
                lins = [_mk(d, rx2, cid, layout, with_bias=(i == 0)) for i, d in enumerate(dims)]
                fg = _FusedSiblingGroup(lins)
                rg = _SharedRotGroup(n_way)
                for i, m in enumerate(lins):
                    m._fused_group, m._fused_idx, m._rot_group = fg, i, rg

                for shape in ((1, 2, in_k), (1, 3, in_k), (1, 4, in_k), (2, 3, in_k)):
                    x = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(mx.bfloat16)
                    mx.eval(x)

                    with _sibling_fusion_scope(*lins):
                        refs = []
                        for lin in lins:
                            rows = [
                                mx.concatenate(
                                    [lin(mx.contiguous(x[r : r + 1, t : t + 1, :])) for t in range(shape[1])],
                                    axis=1,
                                )
                                for r in range(shape[0])
                            ]
                            refs.append(mx.concatenate(rows, axis=0))

                    orig_fused = ev_mod._run_exact_fused_siblings
                    fused_calls = 0

                    def _count_fused(*args: Any, **kwargs: Any) -> Any:
                        nonlocal fused_calls
                        fused_calls += 1
                        return orig_fused(*args, **kwargs)

                    with (
                        mock.patch(
                            "utq.mlx.exact_verify._singleton_eval_linear",
                            side_effect=AssertionError("fallback"),
                        ),
                        mock.patch("utq.mlx.exact_verify._run_exact_fused_siblings", side_effect=_count_fused),
                    ):
                        got_all = utq_exact_verify_linears(mx, lins, x)
                    self.assertEqual(fused_calls, 1, f"Expected 1 fused dispatch, got {fused_calls}")
                    for i, (g, r) in enumerate(zip(got_all, refs)):
                        msg = f"{n_way}-way sibling[{i}] drift: layout={layout} shape={shape}"
                        self.assertTrue(_bit_equal(g, r), msg)

                    # Sequential single-linear path stays exact and immune to in-place weight mutation.
                    with _sibling_fusion_scope(*lins):
                        got_seq = [utq_exact_verify_linear(mx, lin, x) for lin in lins]
                    for i, (g, r) in enumerate(zip(got_seq, refs)):
                        msg = f"{n_way}-way sequential[{i}] drift: layout={layout} shape={shape}"
                        self.assertTrue(_bit_equal(g, r), msg)

    def test_subclass_override_and_inplace_mutation_and_empty_batch(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear
        from utq.mlx.exact_verify import (
            _run_exact_fused_siblings,
            _singleton_eval_linear,
            utq_exact_verify_linear,
            utq_exact_verify_linears,
        )
        from utq.mlx.siblings import _FusedSiblingGroup, _SharedRotGroup, _sibling_fusion_scope

        class _PlusOneLinear(UTQMLXLinear):
            def __call__(self, x: Any) -> Any:
                return super().__call__(x) + 1.0

        rng = np.random.default_rng(12182026)
        in_k, out_n = 256, 64
        su = mx.array(rng.integers(0, 2**32, size=(in_k // 32,), dtype=np.uint32))
        x = mx.array(rng.standard_normal((1, 3, in_k)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(su, x)

        for layout in ("lane_major", "canonical"):
            tw = mx.array(rng.integers(0, 2**32, size=(out_n // 32, in_k // 8, 16), dtype=np.uint32))
            sr = mx.array((0.03 + 0.02 * rng.random(out_n)).astype(np.float32))
            sub = _PlusOneLinear(tw, sr, su, codebook_id=0, orig_shape=(out_n, in_k), layout=layout)
            mx.eval(sub.trellis, sub.s_row, sub.s_u)
            ref_sub = mx.concatenate([sub(mx.contiguous(x[:, i : i + 1, :])) for i in range(3)], axis=1)
            self.assertTrue(_bit_equal(utq_exact_verify_linear(mx, sub, x), ref_sub))
            self.assertTrue(_bit_equal(utq_exact_verify_linears(mx, [sub], x)[0], ref_sub))

            # In-place s_row mutation between sequential calls inside active sibling scope.
            a = UTQMLXLinear(tw, sr, su, codebook_id=0, orig_shape=(out_n, in_k), layout=layout)
            b = UTQMLXLinear(tw, mx.array(sr), su, codebook_id=0, orig_shape=(out_n, in_k), layout=layout)
            fg = _FusedSiblingGroup([a, b])
            rg = _SharedRotGroup(2)
            a._fused_group, a._fused_idx, a._rot_group = fg, 0, rg
            b._fused_group, b._fused_idx, b._rot_group = fg, 1, rg
            with _sibling_fusion_scope(a, b):
                _ = utq_exact_verify_linear(mx, a, x)
                b.s_row[:] = 0
                got_b = utq_exact_verify_linear(mx, b, x)
            ref_b = _singleton_eval_linear(mx, b, x)
            self.assertTrue(_bit_equal(got_b, ref_b))
            self.assertTrue(bool(np.all(np.array(got_b.astype(mx.float32)) == 0.0)))

            # Direct M=0 fused dispatch must return empty tensors without launching Metal.
            empty_x2d = mx.zeros((0, in_k), dtype=mx.bfloat16)
            empty_outs = _run_exact_fused_siblings(mx, empty_x2d, mx.bfloat16, fg, acc_half=1)
            self.assertIsNotNone(empty_outs)
            assert empty_outs is not None
            self.assertEqual([tuple(o.shape) for o in empty_outs], [(0, out_n), (0, out_n)])

    def test_switch_glu_small_m_zero_ulp_both_layouts(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXSwitchGLU

        rng = np.random.default_rng(991218)
        num_e, h_in, h_mid = 8, 256, 128
        su_gu = mx.array(rng.integers(0, 2**32, size=(h_in // 32,), dtype=np.uint32))
        su_dn = mx.array(rng.integers(0, 2**32, size=(h_mid // 32,), dtype=np.uint32))
        g_tw = mx.array(rng.integers(0, 2**32, size=(num_e, h_mid // 32, h_in // 8, 32), dtype=np.uint32))
        u_tw = mx.array(rng.integers(0, 2**32, size=(num_e, h_mid // 32, h_in // 8, 32), dtype=np.uint32))
        d_tw = mx.array(rng.integers(0, 2**32, size=(num_e, h_in // 32, h_mid // 8, 32), dtype=np.uint32))
        g_sr = mx.array((0.03 + 0.03 * rng.random((num_e, h_mid))).astype(np.float32))
        u_sr = mx.array((0.03 + 0.03 * rng.random((num_e, h_mid))).astype(np.float32))
        d_sr = mx.array((0.03 + 0.03 * rng.random((num_e, h_in))).astype(np.float32))
        mx.eval(su_gu, su_dn, g_tw, u_tw, d_tw, g_sr, u_sr, d_sr)

        for layout in ("lane_major", "canonical"):
            moe = UTQMLXSwitchGLU(
                g_tw, g_sr, su_gu, 2,
                u_tw, u_sr, su_gu, 2,
                d_tw, d_sr, su_dn, 2,
                layout=layout,
            )
            for m in (2, 3, 4, 8):
                x = mx.array(rng.standard_normal((1, m, h_in)).astype(np.float32)).astype(mx.bfloat16)
                idx = mx.array(rng.integers(0, num_e, size=(1, m, 4), dtype=np.uint32))
                mx.eval(x, idx)
                got = moe(x, idx)
                ref = mx.concatenate([moe(x[:, i : i + 1, :], idx[:, i : i + 1, :]) for i in range(m)], axis=1)
                self.assertTrue(_bit_equal(got, ref), f"UTQMLXSwitchGLU drift: layout={layout} m={m}")

    def test_c1_direct_fused_linears_and_large_fused_btok2_zero_ulp(self) -> None:
        from unittest import mock
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear
        from utq.mlx.exact_verify import utq_exact_verify_linears
        from utq.mlx.siblings import _run_c1_fused_linears_direct, _sibling_fusion_scope, _wire_sibling_groups

        rng = np.random.default_rng(12182099)
        in_k = 256
        su = mx.array(rng.integers(0, 2**32, size=(in_k // 32,), dtype=np.uint32))
        x1 = mx.array(rng.standard_normal((1, 1, in_k)).astype(np.float32)).astype(mx.bfloat16)
        x4 = mx.array(rng.standard_normal((1, 4, in_k)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(su, x1, x4)

        # 2-way with bias, reversed order, dynamic UTQ_MLX_EXACT_FP32 toggle, and mutation invalidation
        m0 = UTQMLXLinear(
            mx.array(rng.integers(0, 2**32, size=(4, in_k // 8, 32), dtype=np.uint32)),
            mx.array((0.02 + 0.02 * rng.random(128)).astype(np.float32)),
            su,
            codebook_id=1,
            orig_shape=(100, in_k),
            bias=mx.array(rng.standard_normal(100).astype(np.float32)).astype(mx.bfloat16),
        )
        m1 = UTQMLXLinear(
            mx.array(rng.integers(0, 2**32, size=(3, in_k // 8, 32), dtype=np.uint32)),
            mx.array((0.02 + 0.02 * rng.random(96)).astype(np.float32)),
            su,
            codebook_id=1,
            orig_shape=(80, in_k),
        )
        _wire_sibling_groups([("p.m0", m0), ("p.m1", m1)])
        with _sibling_fusion_scope(m0, m1):
            ref0, ref1 = m0(x1), m1(x1)
        got0, got1 = _run_c1_fused_linears_direct(mx, [m0, m1], x1, UTQMLXLinear)
        self.assertTrue(_bit_equal(got0, ref0))
        self.assertTrue(_bit_equal(got1, ref1))

        # Reversed order falls back cleanly and stays 0-ULP identical
        rev1, rev0 = _run_c1_fused_linears_direct(mx, [m1, m0], x1, UTQMLXLinear)
        self.assertTrue(_bit_equal(rev0, ref0))
        self.assertTrue(_bit_equal(rev1, ref1))

        # Dynamic UTQ_MLX_EXACT_FP32=1 must bypass cached ACC_HALF=1 plan
        with mock.patch.dict(os.environ, {"UTQ_MLX_EXACT_FP32": "1"}, clear=False):
            with _sibling_fusion_scope(m0, m1):
                ref_fp32_0, ref_fp32_1 = m0(x1), m1(x1)
            got_fp32_0, got_fp32_1 = _run_c1_fused_linears_direct(mx, [m0, m1], x1, UTQMLXLinear)
            self.assertTrue(_bit_equal(got_fp32_0, ref_fp32_0))
            self.assertTrue(_bit_equal(got_fp32_1, ref_fp32_1))

        # Large fused 2-way (tot_pad_n >= 8192 -> B_TOK=2 exact path) must stay 0-ULP identical to dec_c1_1
        big0 = UTQMLXLinear(
            mx.array(rng.integers(0, 2**32, size=(192, in_k // 8, 32), dtype=np.uint32)),
            mx.array((0.02 + 0.02 * rng.random(6144)).astype(np.float32)),
            su,
            codebook_id=1,
            orig_shape=(6144, in_k),
        )
        big1 = UTQMLXLinear(
            mx.array(rng.integers(0, 2**32, size=(64, in_k // 8, 32), dtype=np.uint32)),
            mx.array((0.02 + 0.02 * rng.random(2048)).astype(np.float32)),
            su,
            codebook_id=1,
            orig_shape=(2048, in_k),
        )
        _wire_sibling_groups([("g.big0", big0), ("g.big1", big1)])
        b0_ex, b1_ex = utq_exact_verify_linears(mx, [big0, big1], x4)
        b0_ref = mx.concatenate([big0(mx.contiguous(x4[:, i : i + 1, :])) for i in range(4)], axis=1)
        b1_ref = mx.concatenate([big1(mx.contiguous(x4[:, i : i + 1, :])) for i in range(4)], axis=1)
        self.assertTrue(_bit_equal(b0_ex, b0_ref))
        self.assertTrue(_bit_equal(b1_ex, b1_ref))

    def test_attr_dict_getitem_overrides_and_call_monkeypatch(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear, UTQMLXSwitchGLU
        from utq.mlx.exact_verify import utq_exact_verify_linear, utq_exact_verify_linears
        from utq.mlx.siblings import _run_c1_fused_linears_direct, _wire_sibling_groups

        rng = np.random.default_rng(20261218)
        in_k, out_n = 128, 64
        su = mx.array(rng.integers(0, 2**32, size=(in_k // 32,), dtype=np.uint32))
        tw = mx.array(rng.integers(0, 2**32, size=(out_n // 32, in_k // 8, 16), dtype=np.uint32))
        sr = mx.array((0.05 + 0.05 * rng.random(out_n)).astype(np.float32))
        zero_sr = mx.zeros((out_n,), dtype=mx.float32)
        bias_zero = mx.zeros((out_n,), dtype=mx.bfloat16)
        bias_const = mx.full((out_n,), 1.5, dtype=mx.bfloat16)
        x1 = mx.array(rng.standard_normal((1, 1, in_k)).astype(np.float32)).astype(mx.bfloat16)
        x3 = mx.array(rng.standard_normal((1, 3, in_k)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(su, tw, sr, zero_sr, bias_zero, bias_const, x1, x3)

        # (1) Subclass overriding __getattr__ (zero s_row) + __getitem__ (custom bias) on C=1 & fused M=3
        class _SubLin(UTQMLXLinear):
            def __getattr__(self, key: str):
                if key == "s_row" and "s_row" in self:
                    return zero_sr
                return super().__getattr__(key)

            def __getitem__(self, key: str):
                if key == "bias":
                    return bias_const
                return super().__getitem__(key)

        s0 = _SubLin(tw, sr, su, codebook_id=0, orig_shape=(out_n, in_k), bias=bias_zero)
        s1 = _SubLin(tw, sr, su, codebook_id=0, orig_shape=(out_n, in_k), bias=bias_zero)
        _wire_sibling_groups([("sub.s0", s0), ("sub.s1", s1)])
        for _ in range(2):
            y1 = s0(x1)
            mx.eval(y1)
            self.assertTrue(bool(np.all(np.array(y1.astype(mx.float32)) == 1.5)))
            y3_0, y3_1 = utq_exact_verify_linears(mx, [s0, s1], x3)
            mx.eval(y3_0, y3_1)
            self.assertTrue(bool(np.all(np.array(y3_0.astype(mx.float32)) == 1.5)))
            self.assertTrue(bool(np.all(np.array(y3_1.astype(mx.float32)) == 1.5)))

        # (2) __dict__ shadowing + class-level __getattr__/__getitem__ monkey-patch on warmed stock UTQMLXLinear
        lin = UTQMLXLinear(tw, sr, su, codebook_id=0, orig_shape=(out_n, in_k), bias=bias_zero)
        warm1 = lin(x1)
        warm3 = utq_exact_verify_linear(mx, lin, x3)
        mx.eval(warm1, warm3)
        self.assertGreater(float(mx.max(mx.abs(warm1)).item()), 0.0)
        object.__setattr__(lin, "s_row", zero_sr)
        try:
            sh1 = lin(x1)
            sh3 = utq_exact_verify_linear(mx, lin, x3)
            mx.eval(sh1, sh3)
            self.assertTrue(bool(np.all(np.array(sh1.astype(mx.float32)) == 0.0)))
            self.assertTrue(bool(np.all(np.array(sh3.astype(mx.float32)) == 0.0)))
        finally:
            lin.__dict__.pop("s_row", None)

        orig_ga, orig_gi = UTQMLXLinear.__getattr__, UTQMLXLinear.__getitem__
        try:
            UTQMLXLinear.__getattr__ = lambda self, k: zero_sr if k == "s_row" else orig_ga(self, k)
            UTQMLXLinear.__getitem__ = lambda self, k: bias_const if k == "bias" else orig_gi(self, k)
            mp1 = lin(x1)
            mx.eval(mp1)
            self.assertTrue(bool(np.all(np.array(mp1.astype(mx.float32)) == 1.5)))
        finally:
            delattr(UTQMLXLinear, "__getattr__")
            delattr(UTQMLXLinear, "__getitem__")

        # (2b) Inherited/class-level and instance-level `get` overrides on warmed stock UTQMLXLinear
        orig_get = UTQMLXLinear.get
        try:
            UTQMLXLinear.get = lambda self, k, d=None: zero_sr if k == "s_row" else orig_get(self, k, d)
            g_cls = lin(x1)
            mx.eval(g_cls)
            self.assertTrue(bool(np.all(np.array(g_cls.astype(mx.float32)) == 0.0)))
        finally:
            delattr(UTQMLXLinear, "get")
        object.__setattr__(lin, "get", lambda k, d=None: zero_sr if k == "s_row" else orig_get(lin, k, d))
        try:
            g_inst = lin(x1)
            g_inst3 = utq_exact_verify_linear(mx, lin, x3)
            mx.eval(g_inst, g_inst3)
            self.assertTrue(bool(np.all(np.array(g_inst.astype(mx.float32)) == 0.0)))
            self.assertTrue(bool(np.all(np.array(g_inst3.astype(mx.float32)) == 0.0)))
        finally:
            lin.__dict__.pop("get", None)

        # (2c) Pre-registration inherited `nn.Module.get` override (installed before _capture_raw_meta)
        from utq.mlx import _state as mlx_state
        import mlx.nn as nn

        orig_lin_meta = mlx_state._RAW_LINEAR_META
        orig_moe_meta = mlx_state._RAW_MOE_META
        try:
            nn.Module.get = lambda self, k, d=None: zero_sr if k == "s_row" else dict.get(self, k, d)
            mlx_state._RAW_LINEAR_META = mlx_state._capture_raw_meta(UTQMLXLinear)
            mlx_state._RAW_MOE_META = mlx_state._capture_raw_meta(UTQMLXSwitchGLU)
            self.assertFalse(mlx_state._linear_raw_attr_ok(lin))
            g_pre = lin(x1)
            mx.eval(g_pre)
            self.assertTrue(bool(np.all(np.array(g_pre.astype(mx.float32)) == 0.0)))
        finally:
            delattr(nn.Module, "get")
            mlx_state._RAW_LINEAR_META = orig_lin_meta
            mlx_state._RAW_MOE_META = orig_moe_meta

        # (3) Class-level UTQMLXLinear.__call__ monkey-patch on ordered & reversed siblings (C=1 + M=3)
        m0 = UTQMLXLinear(tw, sr, su, codebook_id=0, orig_shape=(out_n, in_k))
        m1 = UTQMLXLinear(tw, sr, su, codebook_id=0, orig_shape=(out_n, in_k))
        _wire_sibling_groups([("p.m0", m0), ("p.m1", m1)])
        _run_c1_fused_linears_direct(mx, [m0, m1], x1, UTQMLXLinear)
        utq_exact_verify_linears(mx, [m0, m1], x3)
        orig_call = UTQMLXLinear.__call__
        calls = [0]

        def _counted_call(self, inp):
            calls[0] += 1
            return orig_call(self, inp)

        try:
            UTQMLXLinear.__call__ = _counted_call
            calls[0] = 0
            _run_c1_fused_linears_direct(mx, [m0, m1], x1, UTQMLXLinear)
            ord_c1 = calls[0]
            calls[0] = 0
            _run_c1_fused_linears_direct(mx, [m1, m0], x1, UTQMLXLinear)
            rev_c1 = calls[0]
            self.assertEqual((ord_c1, rev_c1), (2, 2))
            calls[0] = 0
            utq_exact_verify_linears(mx, [m0, m1], x3)
            ord_m3 = calls[0]
            calls[0] = 0
            utq_exact_verify_linears(mx, [m1, m0], x3)
            rev_m3 = calls[0]
            self.assertEqual((ord_m3, rev_m3), (6, 6))
        finally:
            UTQMLXLinear.__call__ = orig_call

        # (4) UTQMLXSwitchGLU subclass __getattr__/__getitem__ + __dict__ shadowing on C=1 fast-path
        num_e, h_in, h_mid = 4, 128, 128
        su_m = mx.array(rng.integers(0, 2**32, size=(h_in // 32,), dtype=np.uint32))
        mtw = mx.array(rng.integers(0, 2**32, size=(num_e, h_mid // 32, h_in // 8, 16), dtype=np.uint32))
        msr = mx.array((0.05 + 0.05 * rng.random((num_e, h_mid))).astype(np.float32))
        zero_dsr = mx.zeros((num_e, h_in), dtype=mx.float32)
        db_const = mx.full((num_e, h_in), 2.0, dtype=mx.bfloat16)
        idx1 = mx.array([[[0, 1]]], dtype=mx.uint32)
        mx.eval(su_m, mtw, msr, zero_dsr, db_const, idx1)

        class _SubMoe(UTQMLXSwitchGLU):
            def __getattr__(self, key: str):
                if key == "down_s_row" and "down_s_row" in self:
                    return zero_dsr
                return super().__getattr__(key)

            def __contains__(self, key: object) -> bool:
                return key == "down_bias" or super().__contains__(key)

            def __getitem__(self, key: str):
                if key == "down_bias":
                    return db_const
                return super().__getitem__(key)

        smoe = _SubMoe(mtw, msr, su_m, 0, mtw, msr, su_m, 0, mtw, msr, su_m, 0)
        sy = smoe(x1, idx1)
        mx.eval(sy)
        self.assertTrue(bool(np.all(np.array(sy.astype(mx.float32)) == 2.0)))

        moe = UTQMLXSwitchGLU(mtw, msr, su_m, 0, mtw, msr, su_m, 0, mtw, msr, su_m, 0)
        wy = moe(x1, idx1)
        mx.eval(wy)
        self.assertGreater(float(mx.max(mx.abs(wy)).item()), 0.0)
        object.__setattr__(moe, "down_s_row", zero_dsr)
        try:
            my = moe(x1, idx1)
            mx.eval(my)
            self.assertTrue(bool(np.all(np.array(my.astype(mx.float32)) == 0.0)))
        finally:
            moe.__dict__.pop("down_s_row", None)

        orig_mget = UTQMLXSwitchGLU.get
        try:
            UTQMLXSwitchGLU.get = lambda self, k, d=None: zero_dsr if k == "down_s_row" else orig_mget(self, k, d)
            mg_cls = moe(x1, idx1)
            mx.eval(mg_cls)
            self.assertTrue(bool(np.all(np.array(mg_cls.astype(mx.float32)) == 0.0)))
        finally:
            delattr(UTQMLXSwitchGLU, "get")
        object.__setattr__(moe, "get", lambda k, d=None: zero_dsr if k == "down_s_row" else orig_mget(moe, k, d))
        try:
            mg_inst = moe(x1, idx1)
            mx.eval(mg_inst)
            self.assertTrue(bool(np.all(np.array(mg_inst.astype(mx.float32)) == 0.0)))
        finally:
            moe.__dict__.pop("get", None)


class TestUtqMlxFastPlanBoxesCPU(unittest.TestCase):
    def test_env_exact_fp32_and_flat_plan_box_invalidation(self) -> None:
        from unittest import mock
        from utq._core import env as core_env
        from utq.mlx._state import _FusedPlanBox, _LinearPlanBox, _MoePlanBox, _exact_fp32_enabled

        # Encoder provenance hygiene: _core.env must remain untouched (no env_exact_fp32)
        self.assertFalse(hasattr(core_env, "env_exact_fp32"))
        self.assertTrue(_exact_fp32_enabled(True))
        self.assertFalse(_exact_fp32_enabled(False))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("UTQ_MLX_EXACT_FP32", None)
            self.assertFalse(_exact_fp32_enabled(None))
        for raw, exp in (("", False), ("   ", False), ("0", False), ("false", False), ("1", True), ("TRUE", True)):
            with mock.patch.dict(os.environ, {"UTQ_MLX_EXACT_FP32": raw}, clear=False):
                self.assertEqual(_exact_fp32_enabled(None), exp)

        class _Arr:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.shape = shape

        tw, sr, su = _Arr((4, 16, 16)), _Arr((128,)), _Arr((4,))
        lbox = _LinearPlanBox()
        lbox.store_linear(("ok",), tw, sr, su, 1, 1, "bf16", "lane_major", 1, 0, 4, 128, 128, 128, 128, True)
        self.assertTrue(
            lbox.matches_linear(tw, sr, su, 1, 1, "bf16", "lane_major", 1, 0, 4, 128, 128, 128, 128, True)
        )
        # Mutate shape, codebook, and tensor identity
        tw.shape = (8, 16, 16)
        self.assertFalse(
            lbox.matches_linear(tw, sr, su, 1, 1, "bf16", "lane_major", 1, 0, 4, 128, 128, 128, 128, True)
        )
        tw.shape = (4, 16, 16)
        self.assertFalse(
            lbox.matches_linear(tw, sr, su, 1, 1, "bf16", "lane_major", 1, 1, 4, 128, 128, 128, 128, True)
        )
        self.assertFalse(
            lbox.matches_linear(
                _Arr((4, 16, 16)), sr, su, 1, 1, "bf16", "lane_major", 1, 0, 4, 128, 128, 128, 128, True
            )
        )

        class _Mod(dict):
            def __init__(self) -> None:
                super().__init__()
                self["trellis"] = _Arr((4, 16, 16))
                self["s_row"] = _Arr((128,))
                self["s_u"] = su
                self.codebook_id = 0
                self.rate_x2 = 4
                self.out_features = 128
                self.in_features = 128
                self.padded_in = 128
                self.padded_out = 128
                self.exact_fp32 = None
                self._layout = "lane_major"

            def __getattr__(self, key: str):
                if key in self:
                    return self[key]
                raise AttributeError(key)

        m0, m1 = _Mod(), _Mod()
        fbox = _FusedPlanBox()
        fbox.store_fused(("f",), (m0, m1), 1, 1, "bf16", 1, True)
        self.assertTrue(fbox.matches_fused((m0, m1), 1, 1, "bf16", 1, True))
        m1.out_features = 96
        self.assertFalse(fbox.matches_fused((m0, m1), 1, 1, "bf16", 1, True))

        class _Moe(dict):
            def __init__(self) -> None:
                super().__init__()
                self._layout = "lane_major"
                self["_gate_orig"] = (4, 64, 128)
                self["_up_orig"] = (4, 64, 128)
                self["_down_orig"] = (4, 128, 64)
                self.gate_padded_out = self.up_padded_out = self.down_padded_in = 64
                self.gate_padded_in = self.up_padded_in = self.down_padded_out = 128
                self.gate_rate_x2 = self.up_rate_x2 = self.down_rate_x2 = 4
                self.gate_codebook_id = self.up_codebook_id = self.down_codebook_id = 0
                self.act_mode = 0
                self.swiglu_limit = 0.0
                self.linear_beta = 0.0
                self._custom_activation = None
                self._geom_sig = ("sig",)

            def __getattr__(self, key: str):
                if key in self:
                    return self[key]
                raise AttributeError(key)

        moe = _Moe()
        arrs = [_Arr((4, 2, 16, 16)) for _ in range(9)]
        mbox = _MoePlanBox()
        mbox.store_moe(("m",), moe, "bf16", 8, True, *arrs)
        self.assertTrue(mbox.matches_moe(moe, "bf16", 8, True, *arrs))
        moe.act_mode = 1
        self.assertFalse(mbox.matches_moe(moe, "bf16", 8, True, *arrs))
        moe.act_mode = 0
        moe._geom_sig = None
        self.assertFalse(mbox.matches_moe(moe, "bf16", 8, True, *arrs))


if __name__ == "__main__":
    unittest.main()
