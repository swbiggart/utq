# SPDX-License-Identifier: Apache-2.0
"""UTQ MLX sharding tests."""
from __future__ import annotations

import unittest
from typing import Any

from utq_mlx_fixtures import (
    HAS_MLX,
    _FakeDistGroup,
    _rel_rms,
)


@unittest.skipUnless(HAS_MLX, "Requires Apple Silicon MLX with Metal GPU")
class TestUtqMlxTensorParallelSharding(unittest.TestCase):
    """Zero-requantization `TP=2`/`TP=4` sharding parity & fail-closed alignment tests."""

    def _make_dense(self, orig_n: int, orig_k: int, rx2: int, cid: int, seed: int, *, with_bias: bool = False) -> Any:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear

        rng = np.random.default_rng(seed)
        pad_n = ((orig_n + 31) // 32) * 32
        pad_k = ((orig_k + 127) // 128) * 128
        tw = rng.integers(0, 2**32, size=(pad_n // 32, pad_k // 8, 4 * rx2), dtype=np.uint32)
        sr = (0.04 + 0.04 * rng.random(pad_n)).astype(np.float32)
        sr[orig_n:] = 0.0
        su = rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32)
        bias = (rng.standard_normal(orig_n) * 0.2).astype(np.float32) if with_bias else None
        return UTQMLXLinear(
            mx.array(tw),
            mx.array(sr),
            mx.array(su),
            codebook_id=cid,
            orig_shape=(orig_n, orig_k),
            bias=mx.array(bias) if bias is not None else None,
        )

    def _make_moe(
        self,
        num_e: int,
        orig_h: int,
        orig_i: int,
        rx2: int,
        cid: int,
        seed: int,
        *,
        act_mode: int = 0,
        limit: float = 0.0,
        linear_beta: float = 0.0,
        with_bias: bool = False,
        per_expert_su: bool = False,
    ) -> Any:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXSwitchGLU

        rng = np.random.default_rng(seed)

        def _proj(n: int, k: int) -> tuple[Any, Any, Any]:
            pad_n = ((n + 31) // 32) * 32
            pad_k = ((k + 127) // 128) * 128
            tw = rng.integers(0, 2**32, size=(num_e, pad_n // 32, pad_k // 8, 4 * rx2), dtype=np.uint32)
            sr = (0.06 + 0.05 * rng.random((num_e, pad_n))).astype(np.float32)
            sr[:, n:] = 0.0
            su_sh = (num_e, pad_k // 32) if per_expert_su else (pad_k // 32,)
            su = rng.integers(0, 2**32, size=su_sh, dtype=np.uint32)
            return mx.array(tw), mx.array(sr), mx.array(su)

        gtw, gsr, gsu = _proj(orig_i, orig_h)
        utw, usr, _ = _proj(orig_i, orig_h)
        dtw, dsr, dsu = _proj(orig_h, orig_i)
        bg = mx.array((rng.standard_normal((num_e, orig_i)) * 0.5).astype(np.float32)) if with_bias else None
        bu = mx.array((rng.standard_normal((num_e, orig_i)) * 0.5).astype(np.float32)) if with_bias else None
        bd = mx.array((rng.standard_normal((num_e, orig_h)) * 0.2).astype(np.float32)) if with_bias else None
        return UTQMLXSwitchGLU(
            gtw, gsr, gsu, cid,
            utw, usr, gsu, cid,
            dtw, dsr, dsu, cid,
            gate_orig_shape=(num_e, orig_i, orig_h),
            up_orig_shape=(num_e, orig_i, orig_h),
            down_orig_shape=(num_e, orig_h, orig_i),
            gate_bias=bg,
            up_bias=bu,
            down_bias=bd,
            act_mode=act_mode,
            swiglu_limit=limit,
            linear_beta=linear_beta,
        )

    def test_utq_mlx_linear_column_and_row_tp2_tp4_parity(self) -> None:
        from fractions import Fraction
        import mlx.core as mx
        import numpy as np
        from unittest import mock

        rng = np.random.default_rng(9001)
        pairs = [(0, 5), (0, 7), (1, 8), (2, 8), (2, 9), (2, 12)]

        for idx, (cid, rx2) in enumerate(pairs):
            # 1. Column-parallel ("all-to-sharded") TP=2 with asymmetric padded orig_k=195 + bias
            lin_col = self._make_dense(256, 195, rx2, cid, seed=9100 + idx, with_bias=True)
            col_r0 = lin_col.shard("all-to-sharded", group=_FakeDistGroup(0, 2))
            col_r1 = lin_col.shard("all-to-sharded", group=_FakeDistGroup(1, 2))
            self.assertEqual((col_r0.out_features, col_r0.in_features), (128, 195))
            self.assertEqual((col_r1.out_features, col_r1.in_features), (128, 195))
            # s_u object identity replicated across shards
            self.assertIs(col_r0.s_u, lin_col.s_u)
            self.assertIs(col_r1.s_u, lin_col.s_u)
            # TP=1 no-op
            self.assertIs(lin_col.shard("all-to-sharded", group=_FakeDistGroup(0, 1)), lin_col)

            for m in (1, 4, 24):
                x_f32 = mx.array((rng.standard_normal((m, 195)) * 0.3).astype(np.float32))
                x_bf16 = x_f32.astype(mx.bfloat16)
                y_full_f32 = lin_col(x_f32)
                y_cat_f32 = mx.concatenate([col_r0(x_f32), col_r1(x_f32)], axis=-1)
                y_full_bf16 = lin_col(x_bf16).astype(mx.float32)
                y_cat_bf16 = mx.concatenate([col_r0(x_bf16), col_r1(x_bf16)], axis=-1).astype(mx.float32)
                mx.eval(y_full_f32, y_cat_f32, y_full_bf16, y_cat_bf16)
                err_f32 = float(mx.max(mx.abs(y_full_f32 - y_cat_f32)).item())
                self.assertLess(err_f32, 1e-5, f"col TP=2 cb={cid} r={rx2} M={m} f32 err={err_f32}")
                rel_bf16 = _rel_rms(
                    np.array(y_cat_bf16, dtype=np.float64).ravel().tolist(),
                    np.array(y_full_bf16, dtype=np.float64).ravel().tolist(),
                )
                self.assertLess(rel_bf16, 1e-3, f"col TP=2 cb={cid} r={rx2} M={m} bf16 rel={rel_bf16}")

            # 2. Row-parallel ("sharded-to-all") TP=2 (K=256 -> 128 per rank) with bias & asymmetric orig_n=195
            lin_row = self._make_dense(195, 256, rx2, cid, seed=9200 + idx, with_bias=True)
            row_r0 = lin_row.shard("sharded-to-all", group=_FakeDistGroup(0, 2), all_reduce=False)
            row_r1 = lin_row.shard("sharded-to-all", group=_FakeDistGroup(1, 2), all_reduce=False)
            self.assertEqual((row_r0.out_features, row_r0.in_features), (195, 128))
            self.assertEqual((row_r1.out_features, row_r1.in_features), (195, 128))
            self.assertIn("bias", row_r0)
            self.assertNotIn("bias", row_r1)

            for m in (1, 4, 24):
                x_f32 = mx.array((rng.standard_normal((m, 256)) * 0.3).astype(np.float32))
                x_bf16 = x_f32.astype(mx.bfloat16)
                y_full_f32 = lin_row(x_f32)
                y_sum_f32 = row_r0(x_f32[:, :128]) + row_r1(x_f32[:, 128:])
                y_full_bf16 = lin_row(x_bf16).astype(mx.float32)
                y_sum_bf16 = (row_r0(x_bf16[:, :128]) + row_r1(x_bf16[:, 128:])).astype(mx.float32)
                mx.eval(y_full_f32, y_sum_f32, y_full_bf16, y_sum_bf16)
                err_f32 = float(mx.max(mx.abs(y_full_f32 - y_sum_f32)).item())
                self.assertLess(err_f32, 2e-5, f"row TP=2 cb={cid} r={rx2} M={m} f32 err={err_f32}")
                rel_bf16 = _rel_rms(
                    np.array(y_sum_bf16, dtype=np.float64).ravel().tolist(),
                    np.array(y_full_bf16, dtype=np.float64).ravel().tolist(),
                )
                self.assertLess(rel_bf16, 1.5e-2, f"row TP=2 cb={cid} r={rx2} M={m} bf16 rel={rel_bf16}")

        # 3. Column-parallel segmented splits: segments=3, segments=[64, 128] (GDN QKV), and Fraction segments
        lin_seg3 = self._make_dense(192, 128, 7, 0, seed=9301, with_bias=True)
        s3_r0 = lin_seg3.shard("all-to-sharded", segments=3, group=_FakeDistGroup(0, 2))
        s3_r1 = lin_seg3.shard("all-to-sharded", segments=3, group=_FakeDistGroup(1, 2))
        x_s = mx.array((rng.standard_normal((4, 128)) * 0.3).astype(np.float32))
        y_full_s3 = lin_seg3(x_s)
        y0_s3, y1_s3 = s3_r0(x_s), s3_r1(x_s)
        # Reassemble 3 segments of 64: [r0[0:32], r1[0:32], r0[32:64], r1[32:64], r0[64:96], r1[64:96]]
        y_rec_s3 = mx.concatenate(
            [y0_s3[:, 0:32], y1_s3[:, 0:32], y0_s3[:, 32:64], y1_s3[:, 32:64], y0_s3[:, 64:96], y1_s3[:, 64:96]],
            axis=-1,
        )
        mx.eval(y_full_s3, y_rec_s3)
        self.assertLess(float(mx.max(mx.abs(y_full_s3 - y_rec_s3)).item()), 1e-5)

        # Asymmetric GDN-style segments=[64, 128] on N=256 (segments 64, 64, 128 -> rank chunks 32, 32, 64)
        lin_gdn = self._make_dense(256, 128, 8, 2, seed=9302, with_bias=True)
        for seg_arg in ([64, 128], [Fraction(1, 4), Fraction(1, 2)]):
            g_r0 = lin_gdn.shard("all-to-sharded", segments=seg_arg, group=_FakeDistGroup(0, 2))
            g_r1 = lin_gdn.shard("all-to-sharded", segments=seg_arg, group=_FakeDistGroup(1, 2))
            y_full_g = lin_gdn(x_s)
            yg0, yg1 = g_r0(x_s), g_r1(x_s)
            y_rec_g = mx.concatenate(
                [yg0[:, 0:32], yg1[:, 0:32], yg0[:, 32:64], yg1[:, 32:64], yg0[:, 64:128], yg1[:, 64:128]],
                axis=-1,
            )
            mx.eval(y_full_g, y_rec_g)
            self.assertLess(float(mx.max(mx.abs(y_full_g - y_rec_g)).item()), 1e-5)

        # 4. Row-parallel TP=4 (K=512 -> 128 per rank) + all_reduce=True bias-after-all_sum check
        lin_tp4 = self._make_dense(128, 512, 7, 0, seed=9303, with_bias=True)
        x4 = mx.array((rng.standard_normal((2, 512)) * 0.25).astype(np.float32))
        y4_full = lin_tp4(x4)
        parts4 = [
            lin_tp4.shard("sharded-to-all", group=_FakeDistGroup(r, 4), all_reduce=False)(
                x4[:, r * 128 : (r + 1) * 128]
            )
            for r in range(4)
        ]
        y4_sum = parts4[0] + parts4[1] + parts4[2] + parts4[3]
        mx.eval(y4_full, y4_sum)
        self.assertLess(float(mx.max(mx.abs(y4_full - y4_sum)).item()), 3e-5)

        # Verify all_reduce=True calls mx.distributed.all_sum BEFORE adding bias (matches ShardedToAllLinear)
        lin_ar = self._make_dense(128, 256, 8, 2, seed=9304, with_bias=True)
        ar_r0 = lin_ar.shard("sharded-to-all", group=_FakeDistGroup(0, 2), all_reduce=True)
        ar_r1 = lin_ar.shard("sharded-to-all", group=_FakeDistGroup(1, 2), all_reduce=True)
        x2 = mx.array((rng.standard_normal((3, 256)) * 0.3).astype(np.float32))
        y_expected = lin_ar(x2)
        p1_no_bias = ar_r1.shard("sharded-to-all", group=_FakeDistGroup(0, 1))  # no-op check
        self.assertIs(p1_no_bias, ar_r1)
        # Compute rank-1 partial without bias via direct utq_mlx_linear, then mock all_sum on rank 0
        from utq.mlx import utq_mlx_linear

        part1 = utq_mlx_linear(
            x2[:, 128:], ar_r1.trellis, ar_r1.s_row, ar_r1.s_u, ar_r1.codebook_id,
            orig_shape=(ar_r1.out_features, ar_r1.in_features),
        )
        seen_groups: list[Any] = []

        def _fake_all_sum(t: Any, group: Any = None, stream: Any = None) -> Any:
            seen_groups.append(group)
            return t + part1

        with mock.patch.object(mx.distributed, "all_sum", side_effect=_fake_all_sum):
            y_ar = ar_r0(x2[:, :128])
        mx.eval(y_expected, y_ar)
        self.assertEqual(len(seen_groups), 1)
        self.assertEqual(seen_groups[0].size(), 2)
        self.assertLess(float(mx.max(mx.abs(y_expected - y_ar)).item()), 2e-5)

    def test_utq_mlx_switch_glu_tp2_parity_all_act_modes_and_biases(self) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        import numpy as np
        from unittest import mock

        rng = np.random.default_rng(9401)
        num_e, top_k, orig_h, orig_i = 8, 2, 256, 256

        # Verify non-parameter proxy handles don't leak into parameters() or named_modules()
        probe = self._make_moe(num_e, orig_h, orig_i, 7, 0, seed=9402)
        param_names = {k for k, _ in tree_flatten(probe.parameters())}
        self.assertNotIn("gate_proj", param_names)
        self.assertNotIn("up_proj", param_names)
        self.assertNotIn("down_proj", param_names)
        self.assertEqual([k for k, _ in probe.named_modules()], [""])

        cases = [
            (0, 7, 0, 0.0, 0.0, False, False, "cb0_r7_swiglu"),
            (1, 8, 1, 3.0, 0.0, False, False, "cb1_r8_clamped"),
            (2, 8, 2, 3.5, 0.0, True, False, "cb2_r8_gptoss_bias"),
            (2, 9, 3, 2.5, 4.0, False, True, "cb2_r9_situ_per_expert_su"),
        ]
        for idx, (cid, rx2, act_mode, lim, lbeta, use_bias, per_e_su, label) in enumerate(cases):
            seed = 9500 + idx
            moe_full = self._make_moe(
                num_e, orig_h, orig_i, rx2, cid, seed,
                act_mode=act_mode, limit=lim, linear_beta=lbeta,
                with_bias=use_bias, per_expert_su=per_e_su,
            )
            moe_r0 = self._make_moe(
                num_e, orig_h, orig_i, rx2, cid, seed,
                act_mode=act_mode, limit=lim, linear_beta=lbeta,
                with_bias=use_bias, per_expert_su=per_e_su,
            ).shard(_FakeDistGroup(0, 2), all_reduce=False)
            moe_r1 = self._make_moe(
                num_e, orig_h, orig_i, rx2, cid, seed,
                act_mode=act_mode, limit=lim, linear_beta=lbeta,
                with_bias=use_bias, per_expert_su=per_e_su,
            ).shard(_FakeDistGroup(1, 2), all_reduce=False)

            self.assertEqual(moe_r0.hidden_dims, orig_i // 2)
            self.assertEqual(moe_r1.hidden_dims, orig_i // 2)
            self.assertIs(moe_r0.up_s_u, moe_r0.gate_s_u)
            self.assertIs(moe_r1.up_s_u, moe_r1.gate_s_u)

            for m in (1, 4, 24):
                x_f32 = mx.array((rng.standard_normal((m, orig_h)) * 0.4).astype(np.float32))
                x_bf16 = x_f32.astype(mx.bfloat16)
                eids = mx.array(
                    np.array([rng.choice(num_e, size=top_k, replace=False) for _ in range(m)], dtype=np.uint32)
                )
                y_full_f32 = moe_full(x_f32, eids)
                y_sum_f32 = moe_r0(x_f32, eids) + moe_r1(x_f32, eids)
                y_full_bf16 = moe_full(x_bf16, eids).astype(mx.float32)
                y_sum_bf16 = (moe_r0(x_bf16, eids) + moe_r1(x_bf16, eids)).astype(mx.float32)
                mx.eval(y_full_f32, y_sum_f32, y_full_bf16, y_sum_bf16)

                err_f32 = float(mx.max(mx.abs(y_full_f32 - y_sum_f32)).item())
                rel_bf16 = _rel_rms(
                    np.array(y_sum_bf16, dtype=np.float64).ravel().tolist(),
                    np.array(y_full_bf16, dtype=np.float64).ravel().tolist(),
                )
                self.assertLess(err_f32, 3e-5, f"{label} M={m} f32 err={err_f32}")
                self.assertLess(rel_bf16, 1.5e-2, f"{label} M={m} bf16 rel={rel_bf16}")

        # Verify gpt_oss sequential shard_inplace order (gate -> down -> down.bias /= N -> up) & all_reduce=True
        moe_ref = self._make_moe(num_e, orig_h, orig_i, 7, 0, seed=9600, act_mode=2, limit=3.5, with_bias=True)
        moe_g0 = self._make_moe(num_e, orig_h, orig_i, 7, 0, seed=9600, act_mode=2, limit=3.5, with_bias=True)
        moe_g1 = self._make_moe(num_e, orig_h, orig_i, 7, 0, seed=9600, act_mode=2, limit=3.5, with_bias=True)
        for rank, mod in ((0, moe_g0), (1, moe_g1)):
            grp = _FakeDistGroup(rank, 2)
            mod.shard_projection("gate", "all-to-sharded", group=grp, _from_shard_inplace=True)
            mod.shard_projection("down", "sharded-to-all", group=grp, _from_shard_inplace=True)
            mod.down_proj.bias /= 2
            mod.shard_projection("up", "all-to-sharded", group=grp, _from_shard_inplace=True)
        x_g = mx.array((rng.standard_normal((4, orig_h)) * 0.4).astype(np.float32))
        eids_g = mx.array(np.array([rng.choice(num_e, size=top_k, replace=False) for _ in range(4)], dtype=np.uint32))
        y_g_ref = moe_ref(x_g, eids_g)
        y_g_sum = moe_g0(x_g, eids_g) + moe_g1(x_g, eids_g)
        mx.eval(y_g_ref, y_g_sum)
        self.assertLess(float(mx.max(mx.abs(y_g_ref - y_g_sum)).item()), 3e-5)

        # Verify standalone UTQMLXSwitchGLU.shard(group, all_reduce=True) calls all_sum before adding down_bias
        moe_ar0 = self._make_moe(
            num_e, orig_h, orig_i, 7, 0, seed=9600, act_mode=2, limit=3.5, with_bias=True
        ).shard(_FakeDistGroup(0, 2), all_reduce=True)
        moe_ar1 = self._make_moe(
            num_e, orig_h, orig_i, 7, 0, seed=9600, act_mode=2, limit=3.5, with_bias=True
        ).shard(_FakeDistGroup(1, 2), all_reduce=False)
        y_part1 = moe_ar1(x_g, eids_g)  # rank 1 has down_bias stripped
        with mock.patch.object(mx.distributed, "all_sum", side_effect=lambda t, group=None, stream=None: t + y_part1):
            y_ar = moe_ar0(x_g, eids_g)
        mx.eval(y_ar)
        self.assertLess(float(mx.max(mx.abs(y_g_ref - y_ar)).item()), 3e-5)

    def test_tp_sharding_fails_closed_on_misalignment_and_partial_shard(self) -> None:
        import mlx.core as mx

        # Column-parallel N/TP % 32 != 0 (96/2=48, 160/4=40, padded 100/2=50)
        with self.assertRaises(ValueError):
            self._make_dense(96, 128, 7, 0, seed=9701).shard("all-to-sharded", group=_FakeDistGroup(0, 2))
        with self.assertRaises(ValueError):
            self._make_dense(160, 128, 7, 0, seed=9702).shard("all-to-sharded", group=_FakeDistGroup(0, 4))
        with self.assertRaises(ValueError):
            self._make_dense(100, 128, 7, 0, seed=9703).shard("all-to-sharded", group=_FakeDistGroup(0, 2))

        # Column-parallel misaligned segment boundaries
        with self.assertRaises(ValueError):
            self._make_dense(256, 128, 7, 0, seed=9704).shard(
                "all-to-sharded", segments=[48, 128], group=_FakeDistGroup(0, 2)
            )
        with self.assertRaises(ValueError):
            self._make_dense(192, 128, 7, 0, seed=9705).shard(
                "all-to-sharded", segments=[32, 96], group=_FakeDistGroup(0, 2)
            )

        # Row-parallel K/TP % 128 != 0 (128/2=64, 384/2=192, 256/4=64, padded 195/2)
        with self.assertRaises(ValueError):
            self._make_dense(128, 128, 7, 0, seed=9706).shard("sharded-to-all", group=_FakeDistGroup(0, 2))
        with self.assertRaises(ValueError):
            self._make_dense(128, 384, 7, 0, seed=9707).shard("sharded-to-all", group=_FakeDistGroup(0, 2))
        with self.assertRaises(ValueError):
            self._make_dense(128, 256, 7, 0, seed=9708).shard("sharded-to-all", group=_FakeDistGroup(0, 4))
        with self.assertRaises(ValueError):
            self._make_dense(128, 195, 7, 0, seed=9709).shard("sharded-to-all", group=_FakeDistGroup(0, 2))

        # UTQMLXSwitchGLU.shard() with I=128 at TP=2 (I/2=64 % 128 != 0) must fail atomically without mutating gate/up!
        moe_bad = self._make_moe(8, 128, 128, 7, 0, seed=9710)
        orig_gate_shape = tuple(moe_bad.gate_trellis.shape)
        orig_down_shape = tuple(moe_bad.down_trellis.shape)
        with self.assertRaises(ValueError):
            moe_bad.shard(_FakeDistGroup(0, 2))
        self.assertEqual(tuple(moe_bad.gate_trellis.shape), orig_gate_shape)
        self.assertEqual(tuple(moe_bad.down_trellis.shape), orig_down_shape)
        self.assertIsNotNone(moe_bad._validated_geom)

        # Partial shard_projection leaves module unvalidated -> calling forward fails closed
        moe_part = self._make_moe(8, 256, 256, 7, 0, seed=9711)
        moe_part.shard_projection("gate", "all-to-sharded", group=_FakeDistGroup(0, 2))
        self.assertIsNone(moe_part._validated_geom)
        with self.assertRaises(ValueError):
            moe_part(mx.ones((1, 256), dtype=mx.float32), mx.zeros((1, 2), dtype=mx.uint32))


if __name__ == "__main__":
    unittest.main()
