# SPDX-License-Identifier: Apache-2.0
"""UTQ MLX experts tests."""
from __future__ import annotations

import os
import unittest
from typing import Any

from utq_mlx_fixtures import (
    HAS_MLX,
    _decode_moe_ref_f64,
    _ref_switch_glu_f64,
    _rel_rms,
)


@unittest.skipUnless(HAS_MLX, "Requires Apple Silicon MLX with Metal GPU")
class TestUtqMlxSwitchGLU(unittest.TestCase):
    """Comprehensive parity, activation, bounds, and zero-materialization tests for `UTQMLXSwitchGLU`."""

    def _make_random_moe_proj(
        self,
        num_e: int,
        orig_n: int,
        orig_k: int,
        rate_x2: int,
        seed: int,
        *,
        per_expert_su: bool = False,
        scale: float = 0.04,
    ) -> tuple[Any, Any, Any, tuple[int, int, int]]:
        import numpy as np

        rng = np.random.default_rng(seed)
        pad_n = ((orig_n + 31) // 32) * 32
        pad_k = ((orig_k + 127) // 128) * 128
        tw = rng.integers(0, 2**32, size=(num_e, pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=np.uint32)
        sr = (scale + scale * rng.random((num_e, pad_n))).astype(np.float32)
        sr[:, orig_n:] = 0.0
        su_shape = (num_e, pad_k // 32) if per_expert_su else (pad_k // 32,)
        su = rng.integers(0, 2**32, size=su_shape, dtype=np.uint32)
        return tw, sr, su, (num_e, orig_n, orig_k)

    def test_all_15_codebook_rate_pairs_moe_decode_and_prefill(self) -> None:
        import mlx.core as mx
        import numpy as np
        import utq_decode_ref as ref
        from utq.mlx import UTQMLXSwitchGLU

        pairs = (
            [(0, r) for r in (3, 4, 5, 6, 7)]
            + [(1, r) for r in (8, 9, 10, 11, 12)]
            + [(2, r) for r in (8, 9, 10, 11, 12)]
        )
        luts = ref.load_canonical_luts()
        num_e, top_k = 8, 2
        # Deliberately non-aligned asymmetric padded dims:
        # gate/up: pad_I=96, pad_H=256; down: pad_H=224, pad_I=128
        orig_h, orig_i = 195, 77
        rng = np.random.default_rng(20261201)

        for idx, (cid, rx2) in enumerate(pairs):
            gw_np, gsr_np, gsu_np, g_orig = self._make_random_moe_proj(num_e, orig_i, orig_h, rx2, seed=2000 + 3 * idx)
            uw_np, usr_np, _, u_orig = self._make_random_moe_proj(num_e, orig_i, orig_h, rx2, seed=2001 + 3 * idx)
            dw_np, dsr_np, dsu_np, d_orig = self._make_random_moe_proj(num_e, orig_h, orig_i, rx2, seed=2002 + 3 * idx)

            wg_ref = _decode_moe_ref_f64(gw_np, gsr_np, gsu_np, cid, g_orig, luts)
            wu_ref = _decode_moe_ref_f64(uw_np, usr_np, gsu_np, cid, u_orig, luts)
            wd_ref = _decode_moe_ref_f64(dw_np, dsr_np, dsu_np, cid, d_orig, luts)

            # Share s_u object across gate & up (s_u_alias deduplication)
            su_gu = mx.array(gsu_np)
            moe = UTQMLXSwitchGLU(
                mx.array(gw_np), mx.array(gsr_np), su_gu, cid,
                mx.array(uw_np), mx.array(usr_np), su_gu, cid,
                mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), cid,
                gate_orig_shape=g_orig,
                up_orig_shape=u_orig,
                down_orig_shape=d_orig,
            )
            self.assertIs(moe.up_s_u, moe.gate_s_u)

            # M=1 & M=4 exercise fused decode; M=24 (S=48 >= 2*8) exercises pipelined SGMM prefill
            for m in (1, 4, 24):
                x_np = (rng.standard_normal((m, orig_h)) * 0.25).astype(np.float32)
                eids_np = np.array([rng.choice(num_e, size=top_k, replace=False) for _ in range(m)], dtype=np.uint32)
                y_exp = _ref_switch_glu_f64(x_np, eids_np, wg_ref, wu_ref, wd_ref, act_mode=0)

                x_f32 = mx.array(x_np)
                x_bf16 = x_f32.astype(mx.bfloat16)
                x_f16 = x_f32.astype(mx.float16)
                eids = mx.array(eids_np)

                y_f32 = moe(x_f32, eids)
                y_bf16 = moe(x_bf16, eids).astype(mx.float32)
                y_f16 = moe(x_f16, eids).astype(mx.float32)
                mx.eval(y_f32, y_bf16, y_f16)

                self.assertEqual(tuple(y_f32.shape), (m, top_k, orig_h))
                max_err = float(np.max(np.abs(np.array(y_f32, dtype=np.float64) - y_exp)))
                self.assertLess(max_err, 5e-5, f"cb={cid} r={rx2} M={m} f32 max_err={max_err}")
                rel_bf16 = _rel_rms(np.array(y_bf16, dtype=np.float64).ravel().tolist(), y_exp.ravel().tolist())
                rel_f16 = _rel_rms(np.array(y_f16, dtype=np.float64).ravel().tolist(), y_exp.ravel().tolist())
                self.assertLess(rel_bf16, 1.5e-2, f"cb={cid} r={rx2} M={m} bf16 rel_rms={rel_bf16}")
                self.assertLess(rel_f16, 5.0e-3, f"cb={cid} r={rx2} M={m} f16 rel_rms={rel_f16}")

    def test_all_act_modes_biases_and_custom_activation(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        import utq_decode_ref as ref
        from utq.mlx import UTQMLXSwitchGLU

        luts = ref.load_canonical_luts()
        num_e, top_k, orig_h, orig_i = 8, 2, 160, 96
        gw_np, gsr_np, gsu_np, g_orig = self._make_random_moe_proj(num_e, orig_i, orig_h, 7, seed=3101, scale=0.15)
        uw_np, usr_np, _, u_orig = self._make_random_moe_proj(num_e, orig_i, orig_h, 7, seed=3102, scale=0.15)
        dw_np, dsr_np, dsu_np, d_orig = self._make_random_moe_proj(num_e, orig_h, orig_i, 7, seed=3103, scale=0.05)

        wg_ref = _decode_moe_ref_f64(gw_np, gsr_np, gsu_np, 0, g_orig, luts)
        wu_ref = _decode_moe_ref_f64(uw_np, usr_np, gsu_np, 0, u_orig, luts)
        wd_ref = _decode_moe_ref_f64(dw_np, dsr_np, dsu_np, 0, d_orig, luts)

        rng = np.random.default_rng(3104)
        bg_np = (rng.standard_normal((num_e, orig_i)) * 2.5).astype(np.float32)
        bu_np = (rng.standard_normal((num_e, orig_i)) * 2.5).astype(np.float32)
        bd_np = (rng.standard_normal((num_e, orig_h)) * 0.2).astype(np.float32)
        su_gu = mx.array(gsu_np)

        # Cover all 4 SPEC/utq_v1.h act_modes (including clamping extremes and SiTU linear_beta on/off)
        cases = [
            (0, 0.0, 0.0, False, "swiglu"),
            (1, 3.0, 0.0, False, "clamped_swiglu"),
            (2, 3.5, 0.0, True, "gpt_oss_with_bias"),
            (3, 2.5, 4.0, False, "situ_with_linear_beta"),
            (3, 2.5, 0.0, False, "situ_no_linear_beta"),
        ]
        for act_mode, limit, lbeta, use_bias, label in cases:
            moe = UTQMLXSwitchGLU(
                mx.array(gw_np), mx.array(gsr_np), su_gu, 0,
                mx.array(uw_np), mx.array(usr_np), su_gu, 0,
                mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 0,
                gate_orig_shape=g_orig,
                up_orig_shape=u_orig,
                down_orig_shape=d_orig,
                gate_bias=mx.array(bg_np) if use_bias else None,
                up_bias=mx.array(bu_np) if use_bias else None,
                down_bias=mx.array(bd_np) if use_bias else None,
                act_mode=act_mode,
                swiglu_limit=limit,
                linear_beta=lbeta,
            )
            for m in (1, 4, 24):
                # Large input amplitude exercises clamping & tanh saturation regimes
                x_np = (rng.standard_normal((m, orig_h)) * 1.2).astype(np.float32)
                eids_np = np.array([rng.choice(num_e, size=top_k, replace=False) for _ in range(m)], dtype=np.uint32)
                y_exp = _ref_switch_glu_f64(
                    x_np,
                    eids_np,
                    wg_ref,
                    wu_ref,
                    wd_ref,
                    act_mode=act_mode,
                    limit=limit,
                    linear_beta=lbeta,
                    bg_f64=bg_np.astype(np.float64) if use_bias else None,
                    bu_f64=bu_np.astype(np.float64) if use_bias else None,
                    bd_f64=bd_np.astype(np.float64) if use_bias else None,
                )
                x_f32 = mx.array(x_np)
                x_bf16 = x_f32.astype(mx.bfloat16)
                eids = mx.array(eids_np)
                y_f32 = moe(x_f32, eids)
                y_bf16 = moe(x_bf16, eids).astype(mx.float32)
                mx.eval(y_f32, y_bf16)

                # BF16-rounded modes can differ by 1 BF16 ULP right on rounding ties -> check rel_rms tightly
                rel_f32 = _rel_rms(np.array(y_f32, dtype=np.float64).ravel().tolist(), y_exp.ravel().tolist())
                rel_bf16 = _rel_rms(np.array(y_bf16, dtype=np.float64).ravel().tolist(), y_exp.ravel().tolist())
                self.assertLess(rel_f32, 1.0e-3 if act_mode != 0 else 1.0e-5, f"{label} M={m} f32 rel={rel_f32}")
                self.assertLess(rel_bf16, 2.0e-2, f"{label} M={m} bf16 rel={rel_bf16}")

        # Custom Python activation callable (SwitchGLU convention: activation(up, gate))
        def _geglu(up: Any, gate: Any) -> Any:
            return nn.gelu(gate) * up

        moe_custom = UTQMLXSwitchGLU(
            mx.array(gw_np), mx.array(gsr_np), su_gu, 0,
            mx.array(uw_np), mx.array(usr_np), su_gu, 0,
            mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 0,
            gate_orig_shape=g_orig,
            up_orig_shape=u_orig,
            down_orig_shape=d_orig,
            activation=_geglu,
        )
        for m in (1, 24):
            x_bf16 = mx.array((rng.standard_normal((m, orig_h)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
            eids = mx.array(
                np.array([rng.choice(num_e, size=top_k, replace=False) for _ in range(m)], dtype=np.uint32)
            )
            y_got = moe_custom(x_bf16, eids).astype(mx.float32)
            mx.eval(y_got)
            x_f = np.array(x_bf16.astype(mx.float32), dtype=np.float64)
            e_np = np.array(eids)
            y_exp_l = []
            for mi in range(m):
                row_l = []
                for ki in range(top_k):
                    e = int(e_np[mi, ki])
                    g_e = mx.array((x_f[mi] @ wg_ref[e].T).astype(np.float32))
                    u_e = mx.array((x_f[mi] @ wu_ref[e].T).astype(np.float32))
                    h_e = np.array(_geglu(u_e, g_e), dtype=np.float64)
                    row_l.append(h_e @ wd_ref[e].T)
                y_exp_l.append(row_l)
            y_exp_arr = np.asarray(y_exp_l, dtype=np.float64)
            rel = _rel_rms(np.array(y_got, dtype=np.float64).ravel().tolist(), y_exp_arr.ravel().tolist())
            self.assertLess(rel, 1.5e-2, f"custom geglu M={m} rel={rel}")

    def test_per_expert_su_mixed_rates_exact_fp32_and_shapes(self) -> None:
        import mlx.core as mx
        import numpy as np
        from unittest import mock
        import utq_decode_ref as ref
        from utq.mlx import UTQMLXSwitchGLU

        luts = ref.load_canonical_luts()
        num_e, top_k, orig_h, orig_i = 8, 2, 192, 96
        # Mixed (cb, rate) across gate (cb=0, r=5), up (cb=2, r=9), down (cb=1, r=10) + per-expert s_u!
        gw_np, gsr_np, gsu_np, g_orig = self._make_random_moe_proj(
            num_e, orig_i, orig_h, 5, seed=4101, per_expert_su=True
        )
        uw_np, usr_np, usu_np, u_orig = self._make_random_moe_proj(
            num_e, orig_i, orig_h, 9, seed=4102, per_expert_su=True
        )
        dw_np, dsr_np, dsu_np, d_orig = self._make_random_moe_proj(
            num_e, orig_h, orig_i, 10, seed=4103, per_expert_su=True
        )
        wg_ref = _decode_moe_ref_f64(gw_np, gsr_np, gsu_np, 0, g_orig, luts)
        wu_ref = _decode_moe_ref_f64(uw_np, usr_np, usu_np, 2, u_orig, luts)
        wd_ref = _decode_moe_ref_f64(dw_np, dsr_np, dsu_np, 1, d_orig, luts)

        moe = UTQMLXSwitchGLU(
            mx.array(gw_np), mx.array(gsr_np), mx.array(gsu_np), 0,
            mx.array(uw_np), mx.array(usr_np), mx.array(usu_np), 2,
            mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 1,
            gate_orig_shape=g_orig,
            up_orig_shape=u_orig,
            down_orig_shape=d_orig,
        )
        moe_exact = UTQMLXSwitchGLU(
            mx.array(gw_np), mx.array(gsr_np), mx.array(gsu_np), 0,
            mx.array(uw_np), mx.array(usr_np), mx.array(usu_np), 2,
            mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 1,
            gate_orig_shape=g_orig,
            up_orig_shape=u_orig,
            down_orig_shape=d_orig,
            exact_fp32=True,
        )

        rng = np.random.default_rng(4104)
        for shape in [(orig_h,), (1, orig_h), (2, 3, orig_h), (24, orig_h)]:
            lead = shape[:-1]
            x_np = (rng.standard_normal(shape) * 0.25).astype(np.float32)
            idx_np = rng.integers(0, num_e, size=(*lead, top_k), dtype=np.int32)
            y_exp = _ref_switch_glu_f64(x_np, idx_np, wg_ref, wu_ref, wd_ref, act_mode=0)

            x_bf16 = mx.array(x_np).astype(mx.bfloat16)
            ids = mx.array(idx_np)
            y_def = moe(x_bf16, ids)
            y_ex_kw = moe_exact(x_bf16, ids)
            with mock.patch.dict(os.environ, {"UTQ_MLX_EXACT_FP32": "1"}, clear=False):
                y_ex_env = moe(x_bf16, ids)
            mx.eval(y_def, y_ex_kw, y_ex_env)

            self.assertEqual(tuple(y_def.shape), (*lead, top_k, orig_h))
            self.assertEqual(y_def.dtype, mx.bfloat16)
            self.assertTrue(bool(mx.array_equal(y_ex_kw, y_ex_env).item()))
            rel_def = _rel_rms(
                np.array(y_def.astype(mx.float32), dtype=np.float64).ravel().tolist(),
                y_exp.ravel().tolist(),
            )
            rel_ex = _rel_rms(
                np.array(y_ex_kw.astype(mx.float32), dtype=np.float64).ravel().tolist(),
                y_exp.ravel().tolist(),
            )
            self.assertLess(rel_def, 1.5e-2, f"mixed per-e shape={shape} rel={rel_def}")
            self.assertLess(rel_ex, 8.0e-3, f"exact_fp32 shape={shape} rel={rel_ex}")

        # Empty batch M=0
        y0 = moe(mx.zeros((0, orig_h), dtype=mx.bfloat16), mx.zeros((0, top_k), dtype=mx.uint32))
        mx.eval(y0)
        self.assertEqual(tuple(y0.shape), (0, top_k, orig_h))
        self.assertEqual(y0.dtype, mx.bfloat16)

        # Extreme input scales (0.0, 1e-18, 1e8) overflow/underflow safety on decode & prefill
        for m in (1, 24):
            base = rng.standard_normal((m, orig_h)).astype(np.float32)
            idx_np = rng.integers(0, num_e, size=(m, top_k), dtype=np.uint32)
            for sc in (0.0, 1e-18, 1e8):
                x_s = mx.array(base * sc, dtype=mx.float32).astype(mx.bfloat16)
                y_s = moe(x_s, mx.array(idx_np))
                mx.eval(y_s)
                self.assertTrue(bool(mx.all(mx.isfinite(y_s)).item()), f"Non-finite at M={m} scale={sc}")
                if sc == 0.0:
                    self.assertTrue(bool(mx.all(y_s == 0).item()))

    def test_zero_inactive_expert_materialization_and_oob_bounds(self) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        import numpy as np
        from unittest import mock
        from utq import mlx as mp
        from utq.mlx import UTQMLXSwitchGLU

        num_e, top_k, orig_h, orig_i = 16, 2, 128, 128
        gw_np, gsr_np, gsu_np, g_orig = self._make_random_moe_proj(num_e, orig_i, orig_h, 7, seed=5101)
        uw_np, usr_np, _, u_orig = self._make_random_moe_proj(num_e, orig_i, orig_h, 7, seed=5102)
        dw_np, dsr_np, dsu_np, d_orig = self._make_random_moe_proj(num_e, orig_h, orig_i, 7, seed=5103)

        # Poison ALL inactive experts (every expert except 1 and 5) with NaN s_row!
        active_set = {1, 5}
        for e in range(num_e):
            if e not in active_set:
                gsr_np[e, :] = np.nan
                usr_np[e, :] = np.nan
                dsr_np[e, :] = np.nan

        su_gu = mx.array(gsu_np)
        moe = UTQMLXSwitchGLU(
            mx.array(gw_np), mx.array(gsr_np), su_gu, 0,
            mx.array(uw_np), mx.array(usr_np), su_gu, 0,
            mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 0,
            gate_orig_shape=g_orig,
            up_orig_shape=u_orig,
            down_orig_shape=d_orig,
            min_slots_per_expert=1.0,  # forces prefill path at M=24 (48 >= 16)
        )

        # Verify resident bytes are strictly compressed trellis (zero BF16 weight materialization!)
        param_bytes = sum(v.nbytes for _, v in tree_flatten(moe.parameters()))
        bf16_dense_bytes = num_e * 3 * orig_h * orig_i * 2
        self.assertLess(param_bytes, bf16_dense_bytes // 2)

        rng = np.random.default_rng(5104)
        with mock.patch.object(mp, "dequantize_utq_mlx", wraps=mp.dequantize_utq_mlx) as spy_deq:
            for m in (1, 4, 24):
                x = mx.array((rng.standard_normal((m, orig_h)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
                idx = mx.array(np.tile(np.array([[1, 5]], dtype=np.uint32), (m, 1)))
                y = moe(x, idx)
                mx.eval(y)
                self.assertTrue(bool(mx.all(mx.isfinite(y)).item()), f"Inactive expert NaN leaked at M={m}!")
            self.assertEqual(spy_deq.call_count, 0, "UTQMLXSwitchGLU must never call dequantize_utq_mlx")

        # OOB bounds safety: strict_bounds=True raises IndexError; strict_bounds=False writes NaN on OOB only
        moe_strict = UTQMLXSwitchGLU(
            mx.array(gw_np), mx.array(gsr_np), su_gu, 0,
            mx.array(uw_np), mx.array(usr_np), su_gu, 0,
            mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 0,
            strict_bounds=True,
        )
        x1 = mx.ones((1, orig_h), dtype=mx.bfloat16)
        for bad_idx in (
            mx.array([[-1, 1]], dtype=mx.int32),
            mx.array([[1, num_e]], dtype=mx.int32),
            mx.array([[1, 1 << 33]], dtype=mx.int64),
        ):
            with self.assertRaises(IndexError):
                moe_strict(x1, bad_idx)

        # GPU-side guard on decode (M=2) and prefill (M=24): valid slots stay finite, OOB slots are NaN
        for m in (2, 24):
            x_m = mx.ones((m, orig_h), dtype=mx.bfloat16) * 0.1
            idx_oob = np.tile(np.array([[1, 5]], dtype=np.int64), (m, 1))
            idx_oob[0, 1] = -1
            idx_oob[1, 0] = 1 << 33
            y_oob = moe(x_m, mx.array(idx_oob))
            mx.eval(y_oob)
            self.assertTrue(bool(mx.all(mx.isfinite(y_oob[0, 0])).item()))
            self.assertTrue(bool(mx.all(mx.isnan(y_oob[0, 1])).item()))
            self.assertTrue(bool(mx.all(mx.isnan(y_oob[1, 0])).item()))
            self.assertTrue(bool(mx.all(mx.isfinite(y_oob[1, 1])).item()))

        # Fail closed on invalid configs
        with self.assertRaises(ValueError):
            UTQMLXSwitchGLU(
                mx.array(gw_np), mx.array(gsr_np), su_gu, 2,  # invalid (r=7, cb=2)
                mx.array(uw_np), mx.array(usr_np), su_gu, 0,
                mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 0,
            )
        with self.assertRaises(ValueError):
            UTQMLXSwitchGLU(
                mx.array(gw_np), mx.array(gsr_np), su_gu, 0,
                mx.array(uw_np), mx.array(usr_np), su_gu, 0,
                mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 0,
                act_mode=99,
            )
        # Fail closed on negative/non-positive activation scale parameters (SiTU beta/linear_beta, clamped/GPT-OSS limits)
        for bad_kw in (
            {"act_mode": 3, "swiglu_limit": 0.0},
            {"act_mode": 3, "swiglu_limit": -1.5},
            {"act_mode": 3, "swiglu_limit": 2.0, "linear_beta": -0.5},
            {"act_mode": 1, "swiglu_limit": -1.0},
            {"act_mode": 2, "swiglu_limit": 0.0},
            {"act_mode": 2, "swiglu_limit": -2.0},
        ):
            with self.assertRaises(ValueError):
                UTQMLXSwitchGLU(
                    mx.array(gw_np), mx.array(gsr_np), su_gu, 0,
                    mx.array(uw_np), mx.array(usr_np), su_gu, 0,
                    mx.array(dw_np), mx.array(dsr_np), mx.array(dsu_np), 0,
                    **bad_kw,
                )
        with self.assertRaises(ValueError):
            moe(mx.ones((2, orig_h), dtype=mx.bfloat16), mx.zeros((3, top_k), dtype=mx.uint32))


if __name__ == "__main__":
    unittest.main()
