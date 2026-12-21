# SPDX-License-Identifier: Apache-2.0
"""UTQ MLX roofline tests."""
from __future__ import annotations

import os
import unittest
from typing import Any

from utq_mlx_fixtures import (
    HAS_MLX,
    _RandomWeights,
    _rel_rms,
)


@unittest.skipUnless(HAS_MLX, "Requires Apple Silicon MLX with Metal GPU")
class TestUtqMlxRooflineParity(_RandomWeights, unittest.TestCase):
    def test_all_15_codebook_rate_pairs_against_ref_decoder(self) -> None:
        import mlx.core as mx
        import numpy as np
        import utq_decode_ref as ref
        from utq.mlx import UTQMLXEmbedding, UTQMLXLinear, dequantize_utq_mlx, utq_mlx_linear

        pairs = (
            [(0, r) for r in (3, 4, 5, 6, 7)]
            + [(1, r) for r in (8, 9, 10, 11, 12)]
            + [(2, r) for r in (8, 9, 10, 11, 12)]
        )
        rng = np.random.default_rng(202612)
        pad_n, pad_k = 64, 256
        orig_n, orig_k = 53, 211

        luts = ref.load_canonical_luts()
        for idx, (cid, rx2) in enumerate(pairs):
            tw_np, sr_np, su_np = self._make_random_utq_np(pad_n, pad_k, rx2, seed=1000 + idx)
            # Zero padded s_row per spec
            sr_np[orig_n:] = 0.0
            tshape = [pad_n // 32, pad_k // 8, 4 * rx2]
            su_shape = [pad_k // 32]
            tw_b = tw_np.astype("<u4").tobytes()
            sr_b = sr_np.astype("<f4").tobytes()
            su_b = su_np.astype("<u4").tobytes()

            _, w_rot_b = ref.decode_codes_and_wrot_bytes(tw_b, tshape, sr_b, cid, luts=luts)
            w_rot_np = np.frombuffer(w_rot_b, dtype="<f4").reshape(pad_n, pad_k).astype(np.float64)
            su_signs = np.asarray(ref.unpack_su_signs(su_b, su_shape)[0], dtype=np.float64)
            w_ref = np.array(
                [ref.fwht128_blocks_f64(w_rot_np[r].tolist()) for r in range(orig_n)],
                dtype=np.float64,
            ) * su_signs[None, :]
            w_ref = w_ref[:, :orig_k]

            tw, sr, su = mx.array(tw_np), mx.array(sr_np), mx.array(su_np)
            lin = UTQMLXLinear(tw, sr, su, codebook_id=cid, orig_shape=(orig_n, orig_k))
            emb = UTQMLXEmbedding(tw, sr, su, codebook_id=cid, orig_shape=(orig_n, orig_k), out_dtype=mx.float32)

            # Verify full GPU dequant matches reference
            w_deq = dequantize_utq_mlx(tw, sr, su, codebook_id=cid, orig_shape=(orig_n, orig_k), out_dtype=mx.float32)
            # Verify M=1 (fused C=1), M=4 (batched), M=16 (prefill), and split_k=4
            for m in (1, 4, 16):
                x_np = (rng.standard_normal((m, orig_k)) * 0.25).astype(np.float32)
                y_exp = x_np.astype(np.float64) @ w_ref.T
                x_f32 = mx.array(x_np)
                x_bf16 = x_f32.astype(mx.bfloat16)
                y_f32 = lin(x_f32)
                y_bf16 = lin(x_bf16).astype(mx.float32)
                mx.eval(y_f32, y_bf16)
                max_err = float(np.max(np.abs(np.array(y_f32, dtype=np.float64) - y_exp)))
                self.assertLess(max_err, 2e-5, f"cb={cid} r={rx2} M={m} max_err={max_err}")
                rel = _rel_rms(
                    np.array(y_bf16, dtype=np.float64).ravel().tolist(),
                    y_exp.ravel().tolist(),
                )
                self.assertLess(rel, 8.0e-3 if m >= 16 else 1.0e-2, f"cb={cid} r={rx2} M={m} bf16 rel_rms={rel}")

            # Explicit split_k=4 check at M=1
            x1_np = (rng.standard_normal((1, orig_k)) * 0.25).astype(np.float32)
            y_sk4 = utq_mlx_linear(mx.array(x1_np), tw, sr, su, cid, orig_shape=(orig_n, orig_k), split_k=4)
            # Native embedding lookup check against utq_decode_ref.embedding_lookup_f64
            tid_list = [0, 1, 31, 32, orig_n - 1]
            emb_exp = np.asarray(
                ref.embedding_lookup_f64(
                    tw_b, tshape, sr_b, su_b, su_shape, cid, tid_list, orig_shape=[orig_n, orig_k], luts=luts
                ),
                dtype=np.float64,
            )
            emb_out = emb(mx.array(tid_list, dtype=mx.int32))
            mx.eval(w_deq, y_sk4, emb_out)

            deq_err = float(np.max(np.abs(np.array(w_deq, dtype=np.float64) - w_ref)))
            self.assertLess(deq_err, 2e-5, f"cb={cid} r={rx2} deq_err={deq_err}")
            sk4_err = float(np.max(np.abs(np.array(y_sk4, dtype=np.float64) - x1_np.astype(np.float64) @ w_ref.T)))
            self.assertLess(sk4_err, 2e-5, f"cb={cid} r={rx2} sk4_err={sk4_err}")
            emb_err = float(np.max(np.abs(np.array(emb_out, dtype=np.float64) - emb_exp)))
            self.assertLess(emb_err, 2e-5, f"cb={cid} r={rx2} emb_err={emb_err}")

    def test_prefill_sweep_m1_to_m1024_and_forced_n_tiling(self) -> None:
        import mlx.core as mx
        import numpy as np
        from unittest import mock
        from utq import mlx as mp
        from utq.mlx import UTQMLXLinear, dequantize_utq_mlx

        # 4096 x 512 BF16 W_q = 4.0 MiB (126 row tiles = 3.94 MiB) -> max_dequant_bytes = 1 MiB
        # forces genuine 4-chunk N-tiling (len(chunks) == 4)!
        pad_n, pad_k = 4096, 512
        orig_n, orig_k = 4013, 491
        tw_np, sr_np, su_np = self._make_random_utq_np(pad_n, pad_k, rate_x2=9, seed=777)
        sr_np[orig_n:] = 0.0
        tw, sr, su = mx.array(tw_np), mx.array(sr_np), mx.array(su_np)

        lin_single = UTQMLXLinear(tw, sr, su, codebook_id=2, orig_shape=(orig_n, orig_k))
        lin_tiled = UTQMLXLinear(
            tw, sr, su, codebook_id=2, orig_shape=(orig_n, orig_k), max_dequant_bytes=1024 * 1024
        )
        lin_stream = UTQMLXLinear(
            tw,
            sr,
            su,
            codebook_id=2,
            orig_shape=(orig_n, orig_k),
            max_dequant_bytes=1024 * 1024,
            stream_giant=True,
        )
        w_ref = dequantize_utq_mlx(tw, sr, su, codebook_id=2, orig_shape=(orig_n, orig_k), out_dtype=mx.float32)
        mx.eval(w_ref)
        w_np = np.array(w_ref, dtype=np.float64)

        rng = np.random.default_rng(888)
        for m in (1, 2, 4, 8, 16, 32, 64, 256, 1024):
            x_np = (rng.standard_normal((m, orig_k)) * 0.2).astype(np.float32)
            x_f32 = mx.array(x_np)
            y_single = lin_single(x_f32)
            y_tiled = lin_tiled(x_f32)
            mx.eval(y_single, y_tiled)

            y_exp = x_np.astype(np.float64) @ w_np.T
            err_s = float(np.max(np.abs(np.array(y_single, dtype=np.float64) - y_exp)))
            err_t = float(np.max(np.abs(np.array(y_tiled, dtype=np.float64) - y_exp)))
            self.assertLess(err_s, 5e-5, f"M={m} single err={err_s}")
            self.assertLess(err_t, 5e-5, f"M={m} tiled err={err_t}")

            # BF16 prefill check for M in (1, 16, 256, 1024), asserting BOTH single (128x128 CAP=64) and tiled
            if m in (1, 16, 256, 1024):
                x_bf16 = x_f32.astype(mx.bfloat16)
                yb_s = lin_single(x_bf16).astype(mx.float32)
                yb_t = lin_tiled(x_bf16).astype(mx.float32)
                mx.eval(yb_s, yb_t)
                exp_flat = y_exp.ravel().tolist()
                rel_s = _rel_rms(np.array(yb_s, dtype=np.float64).ravel().tolist(), exp_flat)
                rel_t = _rel_rms(np.array(yb_t, dtype=np.float64).ravel().tolist(), exp_flat)
                lim = 1.0e-2 if m >= 256 else 8.0e-3
                self.assertLess(rel_s, lim, f"M={m} bf16 single rel_rms={rel_s}")
                self.assertLess(rel_t, lim, f"M={m} bf16 tiled rel_rms={rel_t}")

        # Verify default 4-chunk prefill is 100% LAZY (zero mx.eval / mx.async_eval when discarded!)
        x16_bf16 = mx.array((rng.standard_normal((16, orig_k)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x16_bf16)
        with mock.patch.dict(os.environ, {"UTQ_MLX_STREAM_LARGE_PROJECTIONS": "0"}, clear=False):
            with mock.patch.object(mx, "eval", wraps=mx.eval) as spy_eval:
                with mock.patch.object(mp, "_try_eval_stream_tile", wraps=mp._try_eval_stream_tile) as spy_tile:
                    y_discarded = lin_tiled(x16_bf16)
                    self.assertEqual(spy_eval.call_count, 0, "Default prefill must not eagerly call mx.eval")
                    self.assertEqual(spy_tile.call_count, 0, "Default prefill must not eagerly stream tiles")
                    del y_discarded

        # Verify opt-in stream_giant=True AND UTQ_MLX_STREAM_LARGE_PROJECTIONS=1 execute genuine 4-chunk streaming
        # on the MSL 3.2 N-tiled path (and produce bit-identical output to lazy tiled prefill).
        with mock.patch.dict(os.environ, {"UTQ_MLX_STREAM_LARGE_PROJECTIONS": "0", "UTQ_MLX_DISABLE_NAX": "1"}, clear=False):
            y_lazy = lin_tiled(x16_bf16)
        with mock.patch.dict(os.environ, {"UTQ_MLX_DISABLE_NAX": "1"}, clear=False):
            with mock.patch.object(mp, "_try_eval_stream_tile", wraps=mp._try_eval_stream_tile) as spy_stream:
                y_stream_kw = lin_stream(x16_bf16)
                self.assertEqual(spy_stream.call_count, 4, "Expected genuine 4-chunk streaming evals")
        with mock.patch.dict(os.environ, {"UTQ_MLX_STREAM_LARGE_PROJECTIONS": "1", "UTQ_MLX_DISABLE_NAX": "1"}, clear=False):
            with mock.patch.object(mp, "_try_eval_stream_tile", wraps=mp._try_eval_stream_tile) as spy_env:
                y_stream_env = lin_tiled(x16_bf16)
                self.assertEqual(spy_env.call_count, 4, "Expected UTQ_MLX_STREAM_LARGE_PROJECTIONS=1 to stream 4 chunks")
        mx.eval(y_lazy, y_stream_kw, y_stream_env)
        self.assertTrue(bool(mx.array_equal(y_lazy, y_stream_kw).item()))
        self.assertTrue(bool(mx.array_equal(y_lazy, y_stream_env).item()))

        # On Apple M5+ Metal 4 NAX: M=16 (W8A16) uses 0 MiB transient (0 streaming chunks), while
        # M=256 (two-stage INT8, 1 B/weight) performs genuine lazy + opt-in 4-chunk streaming!
        if mp._has_nax_metal4(mx):
            with mock.patch.object(mp, "_try_eval_stream_tile", wraps=mp._try_eval_stream_tile) as spy_w8:
                y_w8 = lin_stream(x16_bf16)
                self.assertEqual(spy_w8.call_count, 0, "Metal 4 NAX W8A16 (M=16) needs 0 transient chunks")
                mx.eval(y_w8)

            # 4096 x 1024 INT8 W_i8 = 4.0 MiB -> max_dequant_bytes = 1 MiB forces 4 INT8 chunks at M=256!
            tw4, sr4, su4 = self._make_random_utq_np(4096, 1024, rate_x2=7, seed=779)
            sr4[4013:] = 0.0
            lin_nax_tiled = UTQMLXLinear(
                mx.array(tw4), mx.array(sr4), mx.array(su4), codebook_id=0,
                orig_shape=(4013, 1000), max_dequant_bytes=1024 * 1024,
            )
            lin_nax_stream = UTQMLXLinear(
                mx.array(tw4), mx.array(sr4), mx.array(su4), codebook_id=0,
                orig_shape=(4013, 1000), max_dequant_bytes=1024 * 1024, stream_giant=True,
            )
            x256_bf16 = mx.array((rng.standard_normal((256, 1000)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x256_bf16)
            with mock.patch.dict(os.environ, {"UTQ_MLX_STREAM_LARGE_PROJECTIONS": "0"}, clear=False):
                with mock.patch.object(mp, "_try_eval_stream_tile", wraps=mp._try_eval_stream_tile) as spy_nax_lazy:
                    y_nax_lazy = lin_nax_tiled(x256_bf16)
                    self.assertEqual(spy_nax_lazy.call_count, 0, "Default NAX 2s_i8 prefill must be 100% lazy")
            with mock.patch.object(mp, "_try_eval_stream_tile", wraps=mp._try_eval_stream_tile) as spy_nax_st:
                y_nax_st = lin_nax_stream(x256_bf16)
                self.assertEqual(spy_nax_st.call_count, 4, "Expected NAX 2s_i8 4-chunk streaming evals")
            mx.eval(y_nax_lazy, y_nax_st)
            self.assertTrue(bool(mx.array_equal(y_nax_lazy, y_nax_st).item()))

    def test_c1_sk_tg_8_and_16_and_exact_fp32_mode(self) -> None:
        import mlx.core as mx
        import numpy as np
        from unittest import mock
        from utq import mlx as mp
        from utq.mlx import UTQMLXLinear, dequantize_utq_mlx

        # pad_k = 2048 -> n_blk128 = 16, exercising both SK_TG=8 (non-Ultra) and SK_TG=16 (Ultra)!
        pad_n, pad_k = 128, 2048
        orig_n, orig_k = 113, 1987
        tw_np, sr_np, su_np = self._make_random_utq_np(pad_n, pad_k, rate_x2=7, seed=901)
        sr_np[orig_n:] = 0.0
        tw, sr, su = mx.array(tw_np), mx.array(sr_np), mx.array(su_np)

        w_ref = dequantize_utq_mlx(tw, sr, su, codebook_id=0, orig_shape=(orig_n, orig_k), out_dtype=mx.float32)
        mx.eval(w_ref)
        w_np = np.array(w_ref, dtype=np.float64)

        rng = np.random.default_rng(902)
        x1_np = (rng.standard_normal((1, orig_k)) * 0.15).astype(np.float32)
        y1_exp = x1_np.astype(np.float64) @ w_np.T

        saved_ultra = mp._IS_ULTRA_GPU
        try:
            for ultra_flag, exp_sk in ((False, 8), (True, 16)):
                mp._IS_ULTRA_GPU = ultra_flag
                sk_tg, nr = mp._choose_c1_geometry(pad_n // 32, pad_k // 128, rate_x2=7)
                self.assertEqual((sk_tg, nr), (exp_sk, 1))

                lin = UTQMLXLinear(tw, sr, su, codebook_id=0, orig_shape=(orig_n, orig_k))
                x_f32 = mx.array(x1_np)
                x_bf16 = x_f32.astype(mx.bfloat16)
                x_f16 = x_f32.astype(mx.float16)
                y_f32 = lin(x_f32)
                y_bf16 = lin(x_bf16).astype(mx.float32)
                y_f16 = lin(x_f16).astype(mx.float32)
                mx.eval(y_f32, y_bf16, y_f16)

                err_f32 = float(np.max(np.abs(np.array(y_f32, dtype=np.float64) - y1_exp)))
                self.assertLess(err_f32, 5e-5, f"SK_TG={exp_sk} f32 err={err_f32}")
                rel_bf16 = _rel_rms(np.array(y_bf16, dtype=np.float64).ravel().tolist(), y1_exp.ravel().tolist())
                rel_f16 = _rel_rms(np.array(y_f16, dtype=np.float64).ravel().tolist(), y1_exp.ravel().tolist())
                self.assertLess(rel_bf16, 1.0e-2, f"SK_TG={exp_sk} bf16 rel_rms={rel_bf16}")
                self.assertLess(rel_f16, 5.0e-3, f"SK_TG={exp_sk} f16 rel_rms={rel_f16}")
        finally:
            mp._IS_ULTRA_GPU = saved_ultra

        # Opt-in FP32 inner accumulation (exact_fp32=True AND UTQ_MLX_EXACT_FP32=1):
        # routes M=1, M=4, and M=16 through FP32 accumulation (agrees to FP32 rounding).
        lin_exact = UTQMLXLinear(tw, sr, su, codebook_id=0, orig_shape=(orig_n, orig_k), exact_fp32=True)
        lin_env = UTQMLXLinear(tw, sr, su, codebook_id=0, orig_shape=(orig_n, orig_k))
        for dt, rel_lim in ((mx.bfloat16, 5.0e-3), (mx.float16, 1.5e-3)):
            x1 = mx.array(x1_np).astype(dt)
            x4 = mx.broadcast_to(x1, (4, orig_k))
            x16 = mx.broadcast_to(x1, (16, orig_k))
            y1_kw = lin_exact(x1)
            y4_kw = lin_exact(x4)
            y16_kw = lin_exact(x16)
            with mock.patch.dict(os.environ, {"UTQ_MLX_EXACT_FP32": "1"}, clear=False):
                y1_env = lin_env(x1)
                y16_env = lin_env(x16)
            mx.eval(y1_kw, y4_kw, y16_kw, y1_env, y16_env)

            self.assertTrue(bool(mx.array_equal(y1_kw, y1_env).item()))
            self.assertTrue(bool(mx.array_equal(y16_kw, y16_env).item()))
            # Batch-size invariance between M=1, M=4, and M=16 (same FP32 math!)
            y1_f = np.array(y1_kw.astype(mx.float32), dtype=np.float64)[0]
            y4_f = np.array(y4_kw.astype(mx.float32), dtype=np.float64)[0]
            y16_f = np.array(y16_kw.astype(mx.float32), dtype=np.float64)[0]
            self.assertEqual(y4_f.tolist(), y16_f.tolist(), f"exact_fp32 M=4 vs M=16 mismatch ({dt})")
            self.assertLess(_rel_rms(y1_f.tolist(), y16_f.tolist()), 2.0e-3, f"exact_fp32 M=1 vs M=16 ({dt})")
            self.assertLess(_rel_rms(y16_f.tolist(), y1_exp[0].tolist()), rel_lim, f"exact_fp32 vs ref ({dt})")

    def test_fp16_prefill_overflow_and_extreme_scales(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear, dequantize_utq_mlx

        pad_n, pad_k = 64, 512
        tw_np, _, su_np = self._make_random_utq_np(pad_n, pad_k, rate_x2=7, seed=950)

        # 1. Exact overflow regression: s_row=0.02, y_exact ~= 1512 at M=16 in FP16
        # (unscaled x @ q^T ~= 75,600 > 65,504 FP16 max, which previously returned inf!)
        for sr_val, target_y in ((0.02, 1512.0), (1e-4, 1512.0), (1e3, 100.0), (1e-10, 1e-4)):
            sr_np = np.full((pad_n,), sr_val, dtype=np.float32)
            tw, sr, su = mx.array(tw_np), mx.array(sr_np), mx.array(su_np)
            w_ref = dequantize_utq_mlx(tw, sr, su, codebook_id=0, out_dtype=mx.float32)
            mx.eval(w_ref)
            w_np = np.array(w_ref, dtype=np.float64)

            # Align x with row 0 so row 0 produces exactly target_y while staying finite in FP16
            w0 = w_np[0]
            w0_norm2 = float(np.dot(w0, w0))
            x_row = (w0 * (target_y / w0_norm2)).astype(np.float32)
            if float(np.max(np.abs(x_row))) > 50000.0:
                x_row = np.clip(x_row, -50000.0, 50000.0)
            x16_f16 = mx.broadcast_to(mx.array(x_row).astype(mx.float16)[None, :], (16, pad_k))
            x16_f64 = np.array(x16_f16.astype(mx.float32), dtype=np.float64)
            y_exp = x16_f64 @ w_np.T

            lin = UTQMLXLinear(tw, sr, su, codebook_id=0)
            y_got = lin(x16_f16)
            mx.eval(y_got)
            self.assertEqual(y_got.dtype, mx.float16)
            self.assertTrue(bool(mx.all(mx.isfinite(y_got)).item()), f"FP16 prefill inf/nan at s_row={sr_val}")
            got_np = np.array(y_got.astype(mx.float32), dtype=np.float64)
            rel = _rel_rms(got_np.ravel().tolist(), y_exp.ravel().tolist())
            self.assertLess(rel, 5.0e-3, f"FP16 prefill s_row={sr_val} target_y={target_y} rel_rms={rel}")

        # 2. Zero s_row, zero x, and huge x where FWHT-128(x) itself exceeds 65504!
        sr_zero = mx.zeros((pad_n,), dtype=mx.float32)
        sr_small = mx.full((pad_n,), 1e-4, dtype=mx.float32)
        tw, su = mx.array(tw_np), mx.array(su_np)
        lin_z = UTQMLXLinear(tw, sr_zero, su, codebook_id=0)
        lin_s = UTQMLXLinear(tw, sr_small, su, codebook_id=0)
        x_zero = mx.zeros((16, pad_k), dtype=mx.float16)
        # Constant vector of +20000: FWHT-128 concentrates 20000 * sqrt(128) = 226,274 > 65504!
        x_huge = mx.full((16, pad_k), 20000.0, dtype=mx.float16)
        w_s = dequantize_utq_mlx(tw, sr_small, su, codebook_id=0, out_dtype=mx.float32)
        y_z = lin_z(x_huge)
        y_x0 = lin_s(x_zero)
        y_huge = lin_s(x_huge)
        mx.eval(w_s, y_z, y_x0, y_huge)
        self.assertTrue(bool(mx.all(y_z == 0).item()))
        self.assertTrue(bool(mx.all(y_x0 == 0).item()))
        self.assertTrue(bool(mx.all(mx.isfinite(y_huge)).item()))
        y_huge_exp = np.array(x_huge.astype(mx.float32), dtype=np.float64) @ np.array(w_s, dtype=np.float64).T
        rel_huge = _rel_rms(
            np.array(y_huge.astype(mx.float32), dtype=np.float64).ravel().tolist(),
            y_huge_exp.ravel().tolist(),
        )
        self.assertLess(rel_huge, 5.0e-3, f"FP16 huge-FWHT rel_rms={rel_huge}")

    def test_fused_sibling_groups_2out_3out_and_shared_rot(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        from unittest import mock
        from utq import mlx as mp
        from utq.mlx import UTQMLXLinear, _wire_sibling_groups

        class _PairParent(nn.Module):
            def __init__(self, g: Any, u: Any) -> None:
                super().__init__()
                self.gate_proj = g
                self.up_proj = u
                self.fail_mid = False

            def __call__(self, x: Any) -> tuple[Any, Any]:
                y0 = self.gate_proj(x)
                if self.fail_mid:
                    raise RuntimeError("injected mid-call failure")
                y1 = self.up_proj(x)
                return y0, y1

        class _TripleParent(nn.Module):
            def __init__(self, q: Any, k: Any, v: Any) -> None:
                super().__init__()
                self.q_proj = q
                self.k_proj = k
                self.v_proj = v

            def __call__(self, x: Any) -> tuple[Any, Any, Any]:
                # Reverse call order (v, then q, then k) to verify leader-order independence
                yv = self.v_proj(x)
                yq = self.q_proj(x)
                yk = self.k_proj(x)
                return yq, yk, yv

        class _Root(nn.Module):
            def __init__(self, mlp: Any, attn: Any) -> None:
                super().__init__()
                self.mlp = mlp
                self.attn = attn

        pad_k, orig_k = 512, 496
        tw0, sr0, su = self._make_random_utq_np(256, pad_k, rate_x2=9, seed=301)
        tw1, sr1, _ = self._make_random_utq_np(160, pad_k, rate_x2=9, seed=302)
        tw2, sr2, _ = self._make_random_utq_np(96, pad_k, rate_x2=9, seed=303)
        rng = np.random.default_rng(304)
        b0 = mx.array((rng.standard_normal(245) * 0.1).astype(np.float32))
        b1 = mx.array((rng.standard_normal(150) * 0.1).astype(np.float32))

        su_mx = mx.array(su)
        # Unfused references
        ref0 = UTQMLXLinear(mx.array(tw0), mx.array(sr0), su_mx, codebook_id=2, orig_shape=(245, orig_k), bias=b0)
        ref1 = UTQMLXLinear(mx.array(tw1), mx.array(sr1), su_mx, codebook_id=2, orig_shape=(150, orig_k), bias=b1)
        ref2 = UTQMLXLinear(mx.array(tw2), mx.array(sr2), su_mx, codebook_id=2, orig_shape=(96, orig_k))

        # 2-output fused pair (gate_proj + up_proj) & 3-output fused triple (q_proj + k_proj + v_proj)
        f2_0 = UTQMLXLinear(mx.array(tw0), mx.array(sr0), su_mx, codebook_id=2, orig_shape=(245, orig_k), bias=b0)
        f2_1 = UTQMLXLinear(mx.array(tw1), mx.array(sr1), su_mx, codebook_id=2, orig_shape=(150, orig_k), bias=b1)
        f3_0 = UTQMLXLinear(mx.array(tw0), mx.array(sr0), su_mx, codebook_id=2, orig_shape=(245, orig_k), bias=b0)
        f3_1 = UTQMLXLinear(mx.array(tw1), mx.array(sr1), su_mx, codebook_id=2, orig_shape=(150, orig_k), bias=b1)
        f3_2 = UTQMLXLinear(mx.array(tw2), mx.array(sr2), su_mx, codebook_id=2, orig_shape=(96, orig_k))
        root = _Root(_PairParent(f2_0, f2_1), _TripleParent(f3_0, f3_1, f3_2))
        _wire_sibling_groups(
            [
                ("mlp.gate_proj", f2_0),
                ("mlp.up_proj", f2_1),
                ("attn.q_proj", f3_0),
                ("attn.k_proj", f3_1),
                ("attn.v_proj", f3_2),
            ],
            model=root,
        )
        self.assertIsNotNone(f2_0._fused_group)
        self.assertIs(f2_0._fused_group, f2_1._fused_group)
        self.assertIs(f2_0._rot_group, f2_1._rot_group)
        self.assertIsNotNone(f3_0._fused_group)
        self.assertIs(f3_0._fused_group, f3_1._fused_group)
        self.assertIs(f3_0._fused_group, f3_2._fused_group)
        self.assertFalse(f2_0._fused_group.active)
        self.assertFalse(f3_0._fused_group.active)

        # Verify parent-scoped fusion actually fires fused C=1 dispatch + shared x_rot & cleans up
        for dtype in (mx.float32, mx.bfloat16, mx.float16):
            for m in (1, 4, 24):
                x = mx.array((rng.standard_normal((1, m, orig_k)) * 0.3).astype(np.float32)).astype(dtype)
                r0, r1, r2 = ref0(x), ref1(x), ref2(x)
                with mock.patch.object(mp, "_run_c1_fused_siblings", wraps=mp._run_c1_fused_siblings) as spy_c1:
                    g2_0, g2_1 = root.mlp(x)
                    g3_0, g3_1, g3_2 = root.attn(x)
                    self.assertEqual(spy_c1.call_count, 2 if m == 1 else 0)
                mx.eval(r0, r1, r2, g2_0, g2_1, g3_0, g3_1, g3_2)

                if m > 1:
                    self.assertTrue(bool(mx.array_equal(g2_0, r0).item()), f"2-out M={m} {dtype} y0")
                    self.assertTrue(bool(mx.array_equal(g2_1, r1).item()), f"2-out M={m} {dtype} y1")
                    self.assertTrue(bool(mx.array_equal(g3_0, r0).item()), f"3-out M={m} {dtype} y0")
                    self.assertTrue(bool(mx.array_equal(g3_1, r1).item()), f"3-out M={m} {dtype} y1")
                    self.assertTrue(bool(mx.array_equal(g3_2, r2).item()), f"3-out M={m} {dtype} y2")
                else:
                    tol = 1e-5 if dtype == mx.float32 else 2e-2
                    for tag, got, exp in (
                        ("2out-0", g2_0, r0),
                        ("2out-1", g2_1, r1),
                        ("3out-0", g3_0, r0),
                        ("3out-1", g3_1, r1),
                        ("3out-2", g3_2, r2),
                    ):
                        diff = float(mx.max(mx.abs(got.astype(mx.float32) - exp.astype(mx.float32))).item())
                        self.assertLess(diff, tol, f"{tag} M=1 {dtype} diff={diff}")

                # After parent call exits, scopes must be inactive & caches completely empty
                self.assertFalse(f2_0._fused_group.active)
                self.assertFalse(f3_0._fused_group.active)
                self.assertIsNone(f2_0._fused_group.x_ref)
                self.assertIsNone(f3_0._fused_group.x_ref)
                self.assertIsNone(f2_0._rot_group.x_ref)
                self.assertIsNone(f3_0._rot_group.x_ref)

        # Exception safety inside wrapped parent: mid-call failure must clear scope & pending cache
        root.mlp.fail_mid = True
        with self.assertRaises(RuntimeError):
            root.mlp(mx.ones((1, 1, orig_k), dtype=mx.bfloat16))
        root.mlp.fail_mid = False
        self.assertFalse(f2_0._fused_group.active)
        self.assertIsNone(f2_0._fused_group.x_ref)
        self.assertEqual(len(f2_0._fused_group.pending), 0)

        # In-place mutation regression (x += 1, x *= 2, x[..., 0] = v):
        # Neither direct external sibling calls nor repeated parent calls may ever return stale cache!
        for dtype in (mx.float32, mx.bfloat16):
            for m in (1, 4, 24):
                x = mx.array((rng.standard_normal((1, m, orig_k)) * 0.25).astype(np.float32)).astype(dtype)
                for mut_name, mut_fn in (
                    ("iadd", lambda a: a.__iadd__(1.0)),
                    ("imul", lambda a: a.__imul__(2.0)),
                    ("setitem", lambda a: a.__setitem__((Ellipsis, 0), 7.0)),
                ):
                    # 1. Direct sibling call -> mutate x in-place -> call second sibling
                    _ = f2_0(x)
                    mut_fn(x)
                    got_direct = f2_1(x)
                    exp_direct = ref1(x)
                    # 2. Parent call -> mutate x in-place -> repeat parent call
                    _ = root.mlp(x)
                    mut_fn(x)
                    got_p0, got_p1 = root.mlp(x)
                    exp_p0, exp_p1 = ref0(x), ref1(x)
                    mx.eval(got_direct, exp_direct, got_p0, got_p1, exp_p0, exp_p1)

                    tol = 1e-4 if dtype == mx.float32 else 2e-2
                    d_dir = float(mx.max(mx.abs(got_direct.astype(mx.float32) - exp_direct.astype(mx.float32))).item())
                    d_p0 = float(mx.max(mx.abs(got_p0.astype(mx.float32) - exp_p0.astype(mx.float32))).item())
                    d_p1 = float(mx.max(mx.abs(got_p1.astype(mx.float32) - exp_p1.astype(mx.float32))).item())
                    self.assertLess(d_dir, tol, f"direct {mut_name} M={m} {dtype} diff={d_dir}")
                    self.assertLess(d_p0, tol, f"parent0 {mut_name} M={m} {dtype} diff={d_p0}")
                    self.assertLess(d_p1, tol, f"parent1 {mut_name} M={m} {dtype} diff={d_p1}")

        # Mixed-rate siblings sharing s_u share _rot_group but do NOT mis-fuse C=1 kernels
        tw_r6, sr_r6, su_m = self._make_random_utq_np(64, 256, rate_x2=6, seed=310)
        tw_r7, sr_r7, _ = self._make_random_utq_np(64, 256, rate_x2=7, seed=311)
        su_m_mx = mx.array(su_m)
        m6 = UTQMLXLinear(mx.array(tw_r6), mx.array(sr_r6), su_m_mx, codebook_id=0)
        m7 = UTQMLXLinear(mx.array(tw_r7), mx.array(sr_r7), su_m_mx, codebook_id=0)
        _wire_sibling_groups([("mlp.gate_proj", m6), ("mlp.up_proj", m7)])
        self.assertIs(m6._rot_group, m7._rot_group)
        self.assertIsNone(m6._fused_group)
        self.assertIsNone(m7._fused_group)


if __name__ == "__main__":
    unittest.main()
