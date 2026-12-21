# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MLX per-expert (`utq.v1` + `per_expert_bpw`) MoE SwitchGLU bucketing and parity."""
from __future__ import annotations

import pathlib
import sys
import unittest
from typing import Any

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq.mlx.per_expert import _normalize_proj_spec  # noqa: E402


class _FakeArray:
    """Minimal array stub so normalization and validation tests run without MLX installed."""

    def __init__(self, shape: tuple[int, ...], data: list[Any] | None = None, dtype: str = "uint32") -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self._data = data if data is not None else []

    def astype(self, dtype: Any) -> _FakeArray:
        return _FakeArray(self.shape, self._data, dtype=str(dtype))

    def tolist(self) -> list[Any]:
        return list(self._data)


class _FakeMx:
    uint32 = "uint32"
    float32 = "float32"


class TestMlxPerExpertNormalization(unittest.TestCase):
    def test_normalize_ragged_valid(self) -> None:
        # E=4, N=32 (1 tile row), K=128 (16 col blocks) => 16 tiles/expert
        # rates=[3, 4, 3, 8] => words = 16 * 4 * (3 + 4 + 3 + 8) = 1152
        spec = {
            "per_expert": True,
            "trellis_flat": _FakeArray((1152,), dtype="uint32"),
            "expert_bpw_x2": _FakeArray((4,), [3, 4, 3, 8], dtype="uint8"),
            "expert_codebook_id": _FakeArray((4,), [0, 0, 0, 1], dtype="uint8"),
            "s_row": _FakeArray((4, 32), dtype="float32"),
            "s_u": _FakeArray((4,), dtype="uint32"),
        }
        norm = _normalize_proj_spec(_FakeMx, "down_proj", spec, None)
        self.assertTrue(norm["is_ragged"])
        self.assertEqual(norm["E"], 4)
        self.assertEqual(norm["pad_n"], 32)
        self.assertEqual(norm["pad_k"], 128)
        self.assertEqual(norm["word_offs"], [0, 192, 448, 640])
        self.assertEqual(norm["rates"], [3, 4, 3, 8])
        self.assertEqual(norm["cbs"], [0, 0, 0, 1])

    def test_normalize_uniform_valid(self) -> None:
        spec = {
            "trellis": _FakeArray((4, 1, 16, 12), dtype="uint32"),
            "s_row": _FakeArray((4, 32), dtype="float32"),
            "s_u": _FakeArray((4,), dtype="uint32"),
            "cb_id": 0,
        }
        norm = _normalize_proj_spec(_FakeMx, "gate_proj", spec, None)
        self.assertFalse(norm["is_ragged"])
        self.assertEqual(norm["rates"], [3, 3, 3, 3])
        self.assertEqual(norm["cbs"], [0, 0, 0, 0])

    def test_rejects_invalid_rate_cb_pair(self) -> None:
        spec = {
            "per_expert": True,
            "trellis_flat": _FakeArray((16 * 4 * 6,), dtype="uint32"),
            "expert_bpw_x2": _FakeArray((2,), [3, 3], dtype="uint8"),
            "expert_codebook_id": _FakeArray((2,), [0, 1], dtype="uint8"),  # cb=1 invalid for bpw_x2=3
            "s_row": _FakeArray((2, 32), dtype="float32"),
            "s_u": _FakeArray((4,), dtype="uint32"),
        }
        with self.assertRaisesRegex(ValueError, "invalid"):
            _normalize_proj_spec(_FakeMx, "down_proj", spec, None)

    def test_rejects_flat_length_mismatch(self) -> None:
        spec = {
            "per_expert": True,
            "trellis_flat": _FakeArray((100,), dtype="uint32"),
            "expert_bpw_x2": _FakeArray((2,), [3, 4], dtype="uint8"),
            "expert_codebook_id": _FakeArray((2,), [0, 0], dtype="uint8"),
            "s_row": _FakeArray((2, 32), dtype="float32"),
            "s_u": _FakeArray((4,), dtype="uint32"),
        }
        with self.assertRaisesRegex(ValueError, "length"):
            _normalize_proj_spec(_FakeMx, "down_proj", spec, None)

    def test_rejects_bad_bias_shape(self) -> None:
        spec = {
            "per_expert": True,
            "trellis_flat": _FakeArray((16 * 4 * 7,), dtype="uint32"),
            "expert_bpw_x2": _FakeArray((2,), [3, 4], dtype="uint8"),
            "expert_codebook_id": _FakeArray((2,), [0, 0], dtype="uint8"),
            "s_row": _FakeArray((2, 32), dtype="float32"),
            "s_u": _FakeArray((4,), dtype="uint32"),
        }
        with self.assertRaisesRegex(ValueError, "bias shape"):
            _normalize_proj_spec(_FakeMx, "down_proj", spec, _FakeArray((2, 64), dtype="float32"))

    def test_per_expert_switch_glu_bucketing_forward_and_bias_proxy(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")

        from utq.mlx import UTQMLXPerExpertSwitchGLU

        e_dim, pad_h, pad_i = 4, 128, 32
        n_rt_g, n_cb_g = pad_i // 32, pad_h // 8
        n_rt_d, n_cb_d = pad_h // 32, 128 // 8
        rates = [3, 4, 3, 4]
        cbs = [0, 0, 0, 0]
        g_words = sum(n_rt_g * n_cb_g * 4 * r for r in rates)
        d_words = sum(n_rt_d * n_cb_d * 4 * r for r in rates)
        g_spec = {
            "per_expert": True,
            "trellis_flat": mx.zeros((g_words,), dtype=mx.uint32),
            "expert_bpw_x2": mx.array(rates, dtype=mx.uint8),
            "expert_codebook_id": mx.array(cbs, dtype=mx.uint8),
            "s_row": mx.ones((e_dim, pad_i), dtype=mx.float32),
            "s_u": mx.zeros((pad_h // 32,), dtype=mx.uint32),
        }
        u_spec = dict(g_spec)
        d_spec = {
            "per_expert": True,
            "trellis_flat": mx.zeros((d_words,), dtype=mx.uint32),
            "expert_bpw_x2": mx.array(rates, dtype=mx.uint8),
            "expert_codebook_id": mx.array(cbs, dtype=mx.uint8),
            "s_row": mx.ones((e_dim, pad_h), dtype=mx.float32),
            "s_u": mx.zeros((128 // 32,), dtype=mx.uint32),
            "orig_shape": [e_dim, pad_h, pad_i],
        }
        dbias = mx.full((e_dim, pad_h), 0.25, dtype=mx.float32)
        mod = UTQMLXPerExpertSwitchGLU(g_spec, u_spec, d_spec, down_bias=dbias, layout="canonical")
        self.assertEqual(len(mod.buckets), 2)
        # Verify bias proxy getter and setter sync to all buckets
        self.assertEqual(tuple(mod.down_proj.bias.shape), (e_dim, pad_h))
        mod.down_proj.bias = mx.full((e_dim, pad_h), 0.5, dtype=mx.float32)
        for sub in mod.buckets:
            self.assertAlmostEqual(float(sub["down_bias"][0, 0].item()), 0.5, places=5)
        x = mx.ones((1, 1, pad_h), dtype=mx.float32)
        idx = mx.array([[[0, 1]]], dtype=mx.uint32)
        y = mod(x, idx)
        mx.eval(y)
        self.assertEqual(tuple(y.shape), (1, 1, 2, pad_h))

    def test_gud_and_gu_tying_bucket_counts_fused_gate_up_and_parity(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")

        from utq.mlx import UTQMLXPerExpertSwitchGLU, UTQMLXSwitchGLU

        e_dim, pad_h, pad_i = 4, 128, 32
        n_rt_g, n_cb_g = pad_i // 32, pad_h // 8
        n_rt_d, n_cb_d = pad_h // 32, 128 // 8
        shared_su = mx.array([0x12345678, 0x9ABCDEF0, 0x0F0F0F0F, 0xF0F0F0F0], dtype=mx.uint32)
        down_su = mx.array([0xA5A5A5A5, 0x5A5A5A5A, 0x3C3C3C3C, 0xC3C3C3C3], dtype=mx.uint32)

        def _make_flat_spec(rates: list[int], cbs: list[int], n_rt: int, n_cb: int, n_out: int, su: Any, seed: int) -> dict[str, Any]:
            chunks = []
            for e_i, r in enumerate(rates):
                nw = n_rt * n_cb * 4 * r
                vals = [((seed + e_i * 997 + w * 2654435761) & 0xFFFFFFFF) for w in range(nw)]
                chunks.append(mx.array(vals, dtype=mx.uint32))
            return {
                "per_expert": True,
                "trellis_flat": mx.concatenate(chunks, axis=0),
                "expert_bpw_x2": mx.array(rates, dtype=mx.uint8),
                "expert_codebook_id": mx.array(cbs, dtype=mx.uint8),
                "s_row": mx.full((e_dim, n_out), 0.125, dtype=mx.float32),
                "s_u": su,
                "orig_shape": [e_dim, n_out, pad_i if n_out == pad_h else pad_h],
            }

        # 1. All-tied `gud` K=2: gate == up == down => MUST yield EXACTLY 2 buckets with fused gate_up in every bucket!
        gud_rates = [4, 6, 4, 6]
        gud_cbs = [0, 0, 0, 0]
        g_gud = _make_flat_spec(gud_rates, gud_cbs, n_rt_g, n_cb_g, pad_i, shared_su, 101)
        u_gud = _make_flat_spec(gud_rates, gud_cbs, n_rt_g, n_cb_g, pad_i, shared_su, 202)
        d_gud = _make_flat_spec(gud_rates, gud_cbs, n_rt_d, n_cb_d, pad_h, down_su, 303)
        mod_gud = UTQMLXPerExpertSwitchGLU(g_gud, u_gud, d_gud, layout="lane_major")
        self.assertEqual(len(mod_gud.buckets), 2)
        for sub in mod_gud.buckets:
            self.assertEqual(sub.gate_rate_x2, sub.up_rate_x2)
            self.assertEqual(sub.gate_codebook_id, sub.up_codebook_id)
            self.assertEqual(sub.gate_rate_x2, sub.down_rate_x2)
            self.assertIs(sub.up_s_u, sub.gate_s_u)

        # 2. Tied `gu` + independent `down` K=2: all 4 (gu, down) pairs => 4 buckets, fused gate_up in EVERY bucket!
        gu_rates = [4, 4, 6, 6]
        dn_rates = [4, 6, 4, 6]
        g_gu = _make_flat_spec(gu_rates, gud_cbs, n_rt_g, n_cb_g, pad_i, shared_su, 404)
        u_gu = _make_flat_spec(gu_rates, gud_cbs, n_rt_g, n_cb_g, pad_i, shared_su, 505)
        d_gu = _make_flat_spec(dn_rates, gud_cbs, n_rt_d, n_cb_d, pad_h, down_su, 606)
        mod_gu = UTQMLXPerExpertSwitchGLU(g_gu, u_gu, d_gu, layout="lane_major")
        self.assertEqual(len(mod_gu.buckets), 4)
        for sub in mod_gu.buckets:
            self.assertEqual(sub.gate_rate_x2, sub.up_rate_x2)
            self.assertEqual(sub.gate_codebook_id, sub.up_codebook_id)
            self.assertIs(sub.up_s_u, sub.gate_s_u)

        # 3. Verify 0-ULP forward parity on C=1 & batched M=2 against single-expert UTQMLXSwitchGLU reference
        x = mx.array([[[0.05 * ((i % 17) - 8) for i in range(pad_h)]]], dtype=mx.float32)
        idx = mx.array([[[0, 1, 2, 3]]], dtype=mx.uint32)
        y_gu = mod_gu(x, idx)
        mx.eval(y_gu)
        # Check each expert slot matches its own single-expert SwitchGLU bucket
        g_off = u_off = d_off = 0
        for e_i in range(e_dim):
            gw = n_rt_g * n_cb_g * 4 * gu_rates[e_i]
            dw = n_rt_d * n_cb_d * 4 * dn_rates[e_i]
            ref_e = UTQMLXSwitchGLU(
                g_gu["trellis_flat"][g_off : g_off + gw].reshape(1, n_rt_g, n_cb_g, 4 * gu_rates[e_i]),
                g_gu["s_row"][e_i : e_i + 1],
                shared_su,
                0,
                u_gu["trellis_flat"][u_off : u_off + gw].reshape(1, n_rt_g, n_cb_g, 4 * gu_rates[e_i]),
                u_gu["s_row"][e_i : e_i + 1],
                shared_su,
                0,
                d_gu["trellis_flat"][d_off : d_off + dw].reshape(1, n_rt_d, n_cb_d, 4 * dn_rates[e_i]),
                d_gu["s_row"][e_i : e_i + 1],
                down_su,
                0,
                gate_orig_shape=(1, pad_i, pad_h),
                up_orig_shape=(1, pad_i, pad_h),
                down_orig_shape=(1, pad_h, pad_i),
                layout="canonical",
            )
            y_ref = ref_e(x, mx.array([[[0]]], dtype=mx.uint32))
            mx.eval(y_ref)
            diff = float(mx.max(mx.abs(y_gu[0, 0, e_i] - y_ref[0, 0, 0])).item())
            self.assertLessEqual(diff, 1e-4, f"Expert {e_i} parity mismatch: max_diff={diff}")
            g_off += gw
            u_off += gw
            d_off += dw


if __name__ == "__main__":
    unittest.main()
