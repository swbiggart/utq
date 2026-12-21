# SPDX-License-Identifier: Apache-2.0
"""UTQ MLX numerics tests."""
from __future__ import annotations

import os
import unittest

from utq_mlx_fixtures import (
    HAS_MLX,
    _RandomWeights,
    _rel_rms,
)


@unittest.skipUnless(HAS_MLX, "Requires Apple Silicon MLX with Metal GPU")
class TestUtqMlxNumerics(_RandomWeights, unittest.TestCase):
    def test_utq_mlx_embedding_lookup_bounds_and_as_linear(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXEmbedding, UTQMLXLinear, dequantize_utq_mlx

        pad_v, pad_d = 96, 256
        orig_v, orig_d = 77, 195
        tw_np, sr_np, su_np = self._make_random_utq_np(pad_v, pad_d, rate_x2=8, seed=401)
        sr_np[orig_v:] = 0.0
        tw, sr, su = mx.array(tw_np), mx.array(sr_np), mx.array(su_np)

        for dt in (mx.float32, mx.bfloat16, mx.float16):
            emb = UTQMLXEmbedding(tw, sr, su, codebook_id=2, orig_shape=(orig_v, orig_d), out_dtype=dt)
            w_deq = dequantize_utq_mlx(tw, sr, su, codebook_id=2, orig_shape=(orig_v, orig_d), out_dtype=dt)
            mx.eval(w_deq)

            for ids_np in (
                np.array([0, 1, 31, 32, 63, 64, 76], dtype=np.int32),
                np.array([[76, 0, 17, 17], [31, 32, 45, 75]], dtype=np.int32),
                np.array([[[5, 12]], [[70, 3]]], dtype=np.int64),
            ):
                ids = mx.array(ids_np)
                got = emb(ids)
                exp = w_deq[ids]
                mx.eval(got, exp)
                self.assertEqual(got.dtype, dt)
                self.assertEqual(tuple(got.shape), (*ids_np.shape, orig_d))
                # Bit-exact 0-ULP parity with full dequantization!
                self.assertTrue(bool(mx.array_equal(got, exp).item()), f"dtype={dt} shape={ids_np.shape}")

            # Empty lookup T=0
            empty_out = emb(mx.zeros((2, 0), dtype=mx.int32))
            mx.eval(empty_out)
            self.assertEqual(tuple(empty_out.shape), (2, 0, orig_d))
            self.assertEqual(empty_out.dtype, dt)

        # Strict bounds checks: negative, exact orig_v (first padded row), pad_v, int64 overflow
        emb_strict = UTQMLXEmbedding(tw, sr, su, codebook_id=2, orig_shape=(orig_v, orig_d), strict_bounds=True)
        for bad_ids in (
            mx.array([-1], dtype=mx.int32),
            mx.array([orig_v], dtype=mx.int32),
            mx.array([pad_v], dtype=mx.int32),
            mx.array([0, 1 << 33], dtype=mx.int64),
        ):
            with self.assertRaises(IndexError):
                emb_strict(bad_ids)

        # GPU-side bounds guard when strict_bounds=False: zero OOB crash, loud NaN output
        emb_gpu_guard = UTQMLXEmbedding(
            tw, sr, su, codebook_id=2, orig_shape=(orig_v, orig_d), out_dtype=mx.float32, strict_bounds=False
        )
        oob_out = emb_gpu_guard(mx.array([-1, 0, orig_v, 1 << 33], dtype=mx.int64))
        mx.eval(oob_out)
        self.assertTrue(bool(mx.all(mx.isnan(oob_out[0])).item()))
        self.assertTrue(bool(mx.all(mx.isfinite(oob_out[1])).item()))
        self.assertTrue(bool(mx.all(mx.isnan(oob_out[2])).item()))
        self.assertTrue(bool(mx.all(mx.isnan(oob_out[3])).item()))

        # Tied-embedding .as_linear() matches UTQMLXLinear bit-for-bit
        lin = UTQMLXLinear(tw, sr, su, codebook_id=2, orig_shape=(orig_v, orig_d))
        rng = np.random.default_rng(402)
        x_in = mx.array((rng.standard_normal((1, orig_d)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
        y_as_lin = emb_strict.as_linear(x_in)
        y_lin = lin(x_in)
        mx.eval(y_as_lin, y_lin)
        self.assertTrue(bool(mx.array_equal(y_as_lin, y_lin).item()))

        # Unknown strict_bounds strings must raise ValueError (fail closed)
        from utq.mlx import utq_mlx_embedding

        with self.assertRaises(ValueError):
            UTQMLXEmbedding(tw, sr, su, codebook_id=2, orig_shape=(orig_v, orig_d), strict_bounds="typo")
        with self.assertRaises(ValueError):
            utq_mlx_embedding(
                mx.array([0], dtype=mx.int32),
                tw,
                sr,
                su,
                codebook_id=2,
                orig_shape=(orig_v, orig_d),
                strict_bounds="always",
            )

        # Lazy .weight property: never materializes on init/call/as_linear/parameters,
        # materializes bit-exact dense weights on demand and caches identity
        from mlx.utils import tree_flatten

        self.assertIsNone(emb_strict._lazy_weight.value)
        param_keys = {k for k, _ in tree_flatten(emb_strict.parameters())}
        self.assertNotIn("weight", param_keys)
        self.assertIsNone(emb_strict._lazy_weight.value)
        w_lazy = emb_strict.weight
        w_lazy_2 = emb_strict.weight
        w_deq_bf16 = dequantize_utq_mlx(tw, sr, su, codebook_id=2, orig_shape=(orig_v, orig_d), out_dtype=mx.bfloat16)
        mx.eval(w_lazy, w_deq_bf16)
        self.assertIs(w_lazy, w_lazy_2)
        self.assertEqual(tuple(w_lazy.shape), (orig_v, orig_d))
        self.assertEqual(w_lazy.dtype, mx.bfloat16)
        self.assertTrue(bool(mx.array_equal(w_lazy, w_deq_bf16).item()))
        self.assertNotIn("weight", {k for k, _ in tree_flatten(emb_strict.parameters())})

    def test_c1_bf16_extreme_magnitude_overflow_and_underflow_safety(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear, dequantize_utq_mlx

        tw_np, sr_np, su_np = self._make_random_utq_np(64, 256, rate_x2=7, seed=501)
        tw, sr, su = mx.array(tw_np), mx.array(sr_np), mx.array(su_np)
        lin = UTQMLXLinear(tw, sr, su, codebook_id=0)
        w_ref = dequantize_utq_mlx(tw, sr, su, codebook_id=0, out_dtype=mx.float32)
        mx.eval(w_ref)

        rng = np.random.default_rng(502)
        base = rng.standard_normal((1, 256)).astype(np.float32)
        for scale in (0.0, 1e-20, 1e10):
            x_bf16 = mx.array(base * scale, dtype=mx.float32).astype(mx.bfloat16)
            y = lin(x_bf16)
            y_ref = (x_bf16.astype(mx.float32) @ w_ref.T).astype(mx.bfloat16)
            mx.eval(y, y_ref)
            self.assertTrue(bool(mx.all(mx.isfinite(y)).item()), f"Non-finite at scale={scale}")
            if scale == 0.0:
                self.assertTrue(bool(mx.all(y == 0).item()))
            else:
                rel = _rel_rms(y.astype(mx.float32).tolist()[0], y_ref.astype(mx.float32).tolist()[0])
                self.assertLess(rel, 2e-2, f"scale={scale} rel_rms={rel}")

    def test_metal4_nax_all_regimes_parity_and_disable_override(self) -> None:
        import mlx.core as mx
        import numpy as np
        from unittest import mock
        from utq import mlx as mp
        from utq.mlx import UTQMLXLinear, _SharedRotGroup, _sibling_fusion_scope, dequantize_utq_mlx

        # Verify Ultra C=1 geometry stays consistent across M1-M5 Ultra (SK=8 up to n_rt=2048, SK=4 for lm_head)
        saved_ultra = mp._IS_ULTRA_GPU
        try:
            mp._IS_ULTRA_GPU = True
            self.assertEqual(mp._choose_c1_geometry(160, 40, rate_x2=9), (8, 1))
            self.assertEqual(mp._choose_c1_geometry(544, 40, rate_x2=9), (8, 1))
            self.assertEqual(mp._choose_c1_geometry(544, 40, rate_x2=7), (8, 1))
            self.assertEqual(mp._choose_c1_geometry(2100, 40, rate_x2=9), (4, 1))
        finally:
            mp._IS_ULTRA_GPU = saved_ultra

        # Always verify failed Metal 4 NAX probe cleanly falls back to MSL 3.2 (zero crash, zero NaN)
        saved_nax = mp._HAS_NAX_METAL4
        try:
            mp._HAS_NAX_METAL4 = None
            with mock.patch.object(mx.fast, "metal_kernel", side_effect=RuntimeError("no metal4")):
                self.assertFalse(mp._probe_nax_metal4(mx))
            mp._HAS_NAX_METAL4 = None
            with mock.patch.object(mp, "_probe_nax_metal4", return_value=False) as spy_probe:
                self.assertFalse(mp._has_nax_metal4(mx))
                self.assertFalse(mp._has_nax_metal4(mx))
                self.assertEqual(spy_probe.call_count, 1, "Probe result must be cached once per process")
                tw_fb, sr_fb, su_fb = self._make_random_utq_np(64, 128, rate_x2=7, seed=605)
                lin_fb = UTQMLXLinear(mx.array(tw_fb), mx.array(sr_fb), mx.array(su_fb), codebook_id=0)
                y_fb = lin_fb(mx.ones((16, 128), dtype=mx.bfloat16))
                mx.eval(y_fb)
                self.assertTrue(bool(mx.all(mx.isfinite(y_fb)).item()))
        finally:
            mp._HAS_NAX_METAL4 = saved_nax

        if not mp._has_nax_metal4(mx):
            self.skipTest("Requires Apple Silicon M5+ Metal 4 NAX GPU")

        # Test all 3 Metal 4 NAX regimes (W8A16 M=2..32, Fused INT8 M=33..255, 2-Stage INT8 M>=256)
        # across odd row tiles (orig_n=96 -> 3 row tiles), unaligned orig_shape, all 3 codebooks,
        # BF16 + FP16, extreme scales, sibling _SharedRotGroup reuse, and UTQ_MLX_DISABLE_NAX=1.
        rng = np.random.default_rng(20261217)
        for cid, rx2, pad_n, pad_k, orig_n, orig_k in (
            (0, 7, 96, 256, 91, 211),    # odd row-tile count (used_rt=3 -> tests !rt_valid zero-fill!)
            (1, 9, 512, 512, 500, 495),  # unaligned tile boundaries
            (2, 12, 256, 384, 256, 384), # heaviest 6.0 bpw / cb=2 TG SRAM check
        ):
            tw_np, sr_np, su_np = self._make_random_utq_np(pad_n, pad_k, rate_x2=rx2, seed=600 + cid * 20 + rx2)
            sr_np[orig_n:] = 0.0
            tw, sr, su = mx.array(tw_np), mx.array(sr_np), mx.array(su_np)
            lin = UTQMLXLinear(tw, sr, su, codebook_id=cid, orig_shape=(orig_n, orig_k))
            w_ref = dequantize_utq_mlx(tw, sr, su, codebook_id=cid, orig_shape=(orig_n, orig_k), out_dtype=mx.float32)
            mx.eval(w_ref)
            w_np = np.array(w_ref, dtype=np.float64)

            for m in (2, 7, 8, 16, 32, 33, 64, 128, 256, 300):
                x_np = (rng.standard_normal((m, orig_k)) * 0.25).astype(np.float32)
                y_exp = x_np.astype(np.float64) @ w_np.T
                for dt in (mx.bfloat16, mx.float16):
                    x_dt = mx.array(x_np).astype(dt)
                    y_nax = lin(x_dt)
                    mx.eval(y_nax)
                    self.assertEqual(y_nax.dtype, dt)
                    self.assertEqual(tuple(y_nax.shape), (m, orig_n))
                    self.assertTrue(bool(mx.all(mx.isfinite(y_nax)).item()))
                    rel = _rel_rms(
                        np.array(y_nax.astype(mx.float32), dtype=np.float64).ravel().tolist(),
                        y_exp.ravel().tolist(),
                    )
                    # W8A16 (M<=32): ~2.8e-3; B128F/RF INT8 (M>=33): ~6.8e-3 (SPEC L2 < 2.0e-2)
                    lim = 6.0e-3 if m <= 32 else 1.2e-2
                    self.assertLess(rel, lim, f"NAX cb={cid} r={rx2} M={m} dt={dt} rel_rms={rel}")

        # Verify UTQ_MLX_DISABLE_NAX=1 routes back to MSL 3.2 without poisoning _HAS_NAX_METAL4
        self.assertTrue(mp._has_nax_metal4(mx))
        with mock.patch.dict(os.environ, {"UTQ_MLX_DISABLE_NAX": "1"}, clear=False):
            self.assertFalse(mp._has_nax_metal4(mx))
        self.assertTrue(mp._has_nax_metal4(mx))

        # Verify sibling _SharedRotGroup reuse at M=64 (fused_i8) and M=256 (2s_i8) is bit-exact
        tw0, sr0, su_s = self._make_random_utq_np(128, 256, rate_x2=7, seed=701)
        tw1, sr1, _ = self._make_random_utq_np(96, 256, rate_x2=7, seed=702)
        su_mx = mx.array(su_s)
        l0 = UTQMLXLinear(mx.array(tw0), mx.array(sr0), su_mx, codebook_id=0, orig_shape=(123, 250))
        l1 = UTQMLXLinear(mx.array(tw1), mx.array(sr1), su_mx, codebook_id=0, orig_shape=(91, 250))
        r0 = UTQMLXLinear(mx.array(tw0), mx.array(sr0), su_mx, codebook_id=0, orig_shape=(123, 250))
        r1 = UTQMLXLinear(mx.array(tw1), mx.array(sr1), su_mx, codebook_id=0, orig_shape=(91, 250))
        grp = _SharedRotGroup(2)
        l0._rot_group = grp
        l1._rot_group = grp
        for m in (16, 64, 256):
            x_bf = mx.array((rng.standard_normal((m, 250)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
            with _sibling_fusion_scope(grp):
                g0 = l0(x_bf)
                g1 = l1(x_bf)
            e0 = r0(x_bf)
            e1 = r1(x_bf)
            mx.eval(g0, g1, e0, e1)
            self.assertTrue(bool(mx.array_equal(g0, e0).item()), f"SharedRot M={m} y0 mismatch")
            self.assertTrue(bool(mx.array_equal(g1, e1).item()), f"SharedRot M={m} y1 mismatch")

        # Extreme scales (0.0, subnormal 1e-37, 1e-20, 1e10) across all 3 NAX regimes stay finite
        for m in (8, 64, 256):
            base = rng.standard_normal((m, 250)).astype(np.float32)
            for sc in (0.0, 1e-37, 1e-20, 1e10):
                x_s = mx.array(base * sc, dtype=mx.float32).astype(mx.bfloat16)
                y_s = r0(x_s)
                mx.eval(y_s)
                self.assertTrue(bool(mx.all(mx.isfinite(y_s)).item()), f"Non-finite NAX M={m} sc={sc}")
                if sc == 0.0:
                    self.assertTrue(bool(mx.all(y_s == 0).item()))

        # NaN/Inf propagation across all 3 NAX regimes (never silently zeroed, never corrupts clean rows!)
        for m in (4, 64, 256):
            x_nan = (rng.standard_normal((m, 250)) * 0.2).astype(np.float32)
            x_nan[1, 17] = np.nan
            x_nan[2, 5] = np.inf
            y_nan = r0(mx.array(x_nan).astype(mx.bfloat16))
            mx.eval(y_nan)
            self.assertTrue(bool(mx.all(mx.isfinite(y_nan[0])).item()), f"NAX M={m} clean row0 non-finite")
            self.assertTrue(bool(mx.all(mx.isnan(y_nan[1])).item()), f"NAX M={m} NaN row1 silently dropped")
            self.assertFalse(bool(mx.any(mx.isfinite(y_nan[2])).item()), f"NAX M={m} Inf row2 became finite")

        # Explicit Regime 3 128x128 CAP=64 parity test (M=1024, N=1057 -> tm128*tn128=72 >= 64, full + edge tiles)
        tw_big, sr_big, su_big = self._make_random_utq_np(1088, 256, rate_x2=8, seed=715)
        sr_big[1057:] = 0.0
        tw_b, sr_b, su_b = mx.array(tw_big), mx.array(sr_big), mx.array(su_big)
        lin_big = UTQMLXLinear(tw_b, sr_b, su_b, codebook_id=2, orig_shape=(1057, 243))
        w_big = dequantize_utq_mlx(tw_b, sr_b, su_b, codebook_id=2, orig_shape=(1057, 243), out_dtype=mx.float32)
        mx.eval(w_big)
        x_big_np = (rng.standard_normal((1024, 243)) * 0.2).astype(np.float32)
        y_big_exp = x_big_np.astype(np.float64) @ np.array(w_big, dtype=np.float64).T
        for dt in (mx.bfloat16, mx.float16):
            y_big = lin_big(mx.array(x_big_np).astype(dt))
            mx.eval(y_big)
            self.assertEqual(y_big.dtype, dt)
            self.assertEqual(tuple(y_big.shape), (1024, 1057))
            self.assertTrue(bool(mx.all(mx.isfinite(y_big)).item()))
            rel_big = _rel_rms(
                np.array(y_big.astype(mx.float32), dtype=np.float64).ravel().tolist(),
                y_big_exp.ravel().tolist(),
            )
            self.assertLess(rel_big, 1.2e-2, f"NAX 128x128 CAP=64 M=1024 dt={dt} rel_rms={rel_big}")


if __name__ == "__main__":
    unittest.main()
