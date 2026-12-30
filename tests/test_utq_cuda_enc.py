# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.encode.cuda` slot resolution, guards, and live CUDA golden-SHA256 parity."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import os
import pathlib
import sys
import unittest
from typing import Any
from unittest import mock

UTQ_PY = str(pathlib.Path(__file__).resolve().parents[1] / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq.encode.cuda import (  # noqa: E402
    UtqCudaEncoder,
    get_encoder_source_tag,
    resolve_n_slots,
)
from utq.pack import (  # noqa: E402
    CB_SPECS,
    DEFAULT_CB_SCALE,
    UTQ_MUL_CONST,
    build_signed_i8_lut,
)

ALL_15_VALID_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (1, 8),
    (2, 8),
    (1, 9),
    (2, 9),
    (1, 10),
    (2, 10),
    (1, 11),
    (2, 11),
    (1, 12),
    (2, 12),
)

# Pinned golden digests for E=4, N=3072, K=128 (total_tiles=384, shared_L=False,
# deterministic integer-hash inputs) verified bit-for-bit against the canonical utq.v1 encoder.
# Tuple format: (words_sha256, wq_sha256, tb_closed, tb_fallback).
GOLDEN_LARGE_WS64: dict[tuple[int, int], tuple[str, str, int, int]] = {
    (0, 3): (
        "1b48b4d4078daddb03087352c836ab5289199cd49a93fb3238b7ac2ce80ce8f7",
        "e40b0a50451a8f952f51e426a8453e45861600ebaeb4fc9744318b5bd34c333d",
        4589,
        1555,
    ),
    (0, 4): (
        "82fea06c9389e367f63b2563814d7f17e86dedcb0dd4165655c303916bba71e8",
        "453e73aca1ce29305a548980a882204cdad338ad03b6c1cb632c361ffff48638",
        4588,
        1556,
    ),
    (0, 5): (
        "907360e696baf55d74b1aa31dba3ccde17d5e608209a627c64816853386b2ed7",
        "aaddcdcaddcfbec15caee2d1d73a8c2158d0f1300fab51d486cc50b51569a887",
        5002,
        1142,
    ),
    (0, 6): (
        "b0c51244cbb79670cb9d0a17c8f98587f53b2a0b6221cd1369703e2b21548a03",
        "a82f9192777e081bcb6fe38995b80dd873fa2650cedf7a758e9d5edd60333375",
        4940,
        1204,
    ),
    (0, 7): (
        "31f3a5f74db7d6c70e55c1104711863b13d7d0ed2ec32b8c535db8ff621e53db",
        "0eda02510f1af1f71fdc294d8e5a05e7f006c24b7fdaa51ef2c0c324040d98e2",
        5204,
        940,
    ),
    (1, 8): (
        "176971fea0ca2148cbbe0661110146be9201224f82be4e1145408b0f144f1e1f",
        "f109b3eab01273ef66406e896865afd93bcfb4fc411e3b535085f60a59ad3567",
        5256,
        888,
    ),
    (2, 8): (
        "ada37271bdc7fbc6817939108dcafd7abdd0275a21eecce9dab367d515bd1e50",
        "5b72577e6b18aa65b064fbc8057da2a32910f8677dc3960f1337290475f5ef8e",
        5241,
        903,
    ),
    (1, 9): (
        "d06871d7f31fd98fcba8bfcf9dd50cb746b9c88eb70f46b142aed5a04b4b649a",
        "a82f48dd1daf9cfc3dcd8a7986b9377825666725908336078c5741171de4001e",
        5654,
        490,
    ),
    (2, 9): (
        "6d14d269c253ccfbb5030cae705dc8c65d5e8e338d598e9a9eefcd79e7033891",
        "211fcf9823c1902b5eccc8aab1104b49328e83d08caf79b07e33db7b300760d6",
        5657,
        487,
    ),
    (1, 10): (
        "61f53fa604d21436178c6102f217a424c1756599d5ac13847583af814f5ba93b",
        "c92d5105e2d51ae5de3df98d4161d669c5c1ee3778a23f4353bd1aa7f78f8154",
        5669,
        475,
    ),
    (2, 10): (
        "74816bf6cc9eec4b5ef2adaeb9ee0f3e13ff858ed159dca32a2bf6c5853eb90b",
        "d09949e92e944b5d86bc3440e55f4ce892e9726d3b749f839fae09b12fb5a3a1",
        5680,
        464,
    ),
    (1, 11): (
        "d4a16c3ed910568339ffc308b5dc2d9d74b0819c9b6a98cf4f19ca1d2be837f7",
        "60e478b3fc5c2c457d654f35200c691139a0b8418b59f27dc0d260efdb13e428",
        5907,
        237,
    ),
    (2, 11): (
        "6b18592a1fa4be0a8b43349899a570529563fe0ae04e424c32ccef4bef8140a7",
        "86db7fbf0d79712a369ddc9897abc258a89aa8603f4e43dac8147c3be567242a",
        5907,
        237,
    ),
    (1, 12): (
        "ce751e2781bd1d06ec8d63f51b28dbd84626c795ce78f602e5018476815c88f5",
        "4b6d55eeccba8e430ee73fb0f69576336c65448aa11d73e93ef22a1eab1d8ef6",
        5952,
        192,
    ),
    (2, 12): (
        "245c6d96e8da861992bfb610fad9f18d0a6aa6f04a9dadcdbf07cc195551263d",
        "d5c07a19e4e22ad8017f65df4c2ae3925f0d6b70bda5a89a427d404fd6c0ba5f",
        5949,
        195,
    ),
}

GOLDEN_LARGE_WS63: dict[tuple[int, int], tuple[str, str, int, int]] = {
    (0, 3): (
        "dc6f25ebd730eac4dbf002e8adc47ad1b7853f8afdf1a4164947b4f3625b01bb",
        "d5fd5b2a30a532c0263a943cd8de0fbf9c5bb9a27589992796ca1bc22097d0d1",
        4595,
        1549,
    ),
    (0, 6): (
        "02182a7a2bc4a1f5ee09b0d786d3ddbc95eb8b07dbc23ee4716c26d05eb593fa",
        "a9b5d2767c1967f10475c842517d7412962ac41c5370cc1a0a9826cccb18ce5d",
        4941,
        1203,
    ),
    (0, 7): (
        "1b658bf1f9518f9b9eabc4cc692cc55b58ac554708705308b3a957b81852bf32",
        "99ce54754e7b2c7daa41ac755d1f197b2e1074319c885bd25850c087f2a630e4",
        5201,
        943,
    ),
    (2, 8): (
        "0d1955a66241d558e141be48b08785ad8c87d4d88f85ddc05b7de98455798023",
        "bcf26c6a8658fc19a034d8607f608918145dcd347b37261d6bfcd3b625fac112",
        5261,
        883,
    ),
    (2, 12): (
        "198c0d50250fff14ae5c26062eaf7ff5d26d64fbd57b1ff5017d64b408bf6ed6",
        "ddd57b29d7470940259c6d8f5b16a7a79f4d4cf9bb1ad871b639eeeb0e31ea05",
        5967,
        177,
    ),
}


def _det_f32_tensor(shape: tuple[int, ...], seed: int, scale: float = 1.0) -> Any:
    """Cross-version-deterministic FP32 tensor using pure integer bit-mixing (no RNG drift)."""
    import torch

    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    acc = torch.zeros(n, dtype=torch.int64)
    for k in range(4):
        x = (idx + ((seed + k * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        x = (x ^ (x >> 16)) & 0xFFFFFFFF
        acc = acc + ((x >> 10) - (1 << 21))
    return (acc.to(torch.float32) * (scale / float(1 << 21))).reshape(shape).contiguous()


def _tensor_sha256(t: Any) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _decode_tile_ref(tw: list[int], cb_id: int, rate_x2: int, lut_pos: list[float]) -> list[list[float]]:
    """Bit-exact Python reference decoder for one 32x8 utq.v1 tile (`lsb_ring`)."""
    _, _, shift = CB_SPECS[cb_id]
    lut_signed = lut_pos + [-v for v in lut_pos]
    nwords = 4 * rate_x2
    ring = [tw[nwords - 1]] + tw + [0]
    k_even = rate_x2 >> 1
    k_odd = (rate_x2 + 1) >> 1
    # Exact utq_v1.h lane_states_rt formula (matches include/utq_v1.h bit-for-bit)
    out: list[list[float]] = []
    for lane in range(32):
        row_vals: list[float] = []
        for q in range(8):
            step = lane * 8 + q
            n_even = (step >> 1) + 1
            n_odd = (step + 1) >> 1
            end_bit = n_even * k_even + n_odd * k_odd
            start_bit = end_bit - 16 + 32
            wi = start_bit >> 5
            bo = start_bit & 31
            raw = (ring[wi] >> bo) | ((ring[wi + 1] << (32 - bo)) if bo else 0)
            st = raw & 0xFFFF
            idx = ((st * UTQ_MUL_CONST) & 0xFFFFFFFF) >> shift
            row_vals.append(lut_signed[idx])
        out.append(row_vals)
    return out


class TestUtqCudaEncConfig(unittest.TestCase):
    def test_resolve_n_slots_sm_scaling_and_clamping(self) -> None:
        # 2 * SM clamped to [32, 512]; fallback 128 when SM count unknown
        self.assertEqual(resolve_n_slots(sm_count=0, requested_n_slots=0, env_slots=""), 128)
        self.assertEqual(resolve_n_slots(sm_count=8, requested_n_slots=0, env_slots=""), 32)
        self.assertEqual(resolve_n_slots(sm_count=24, requested_n_slots=0, env_slots=""), 48)
        self.assertEqual(resolve_n_slots(sm_count=40, requested_n_slots=0, env_slots=""), 80)
        self.assertEqual(resolve_n_slots(sm_count=82, requested_n_slots=0, env_slots=""), 164)
        self.assertEqual(resolve_n_slots(sm_count=128, requested_n_slots=0, env_slots=""), 256)
        self.assertEqual(resolve_n_slots(sm_count=188, requested_n_slots=0, env_slots=""), 376)
        self.assertEqual(resolve_n_slots(sm_count=300, requested_n_slots=0, env_slots=""), 512)

    def test_resolve_n_slots_explicit_and_env_precedence(self) -> None:
        self.assertEqual(resolve_n_slots(sm_count=188, requested_n_slots=96, env_slots=""), 96)
        self.assertEqual(resolve_n_slots(sm_count=188, requested_n_slots=600, env_slots=""), 600)
        self.assertEqual(resolve_n_slots(sm_count=188, requested_n_slots=96, env_slots="256"), 256)
        self.assertEqual(resolve_n_slots(sm_count=188, requested_n_slots=0, env_slots="4096"), 4096)

    def test_resolve_n_slots_fails_closed_on_invalid_inputs(self) -> None:
        for bad_env in ("0", "-16", "4097", "not-an-int", "   ", "128x"):
            with self.subTest(bad_env=bad_env):
                with self.assertRaises(ValueError):
                    resolve_n_slots(sm_count=188, requested_n_slots=0, env_slots=bad_env)
        for bad_req in (-1, 4097, 99999):
            with self.subTest(bad_req=bad_req):
                with self.assertRaises(ValueError):
                    resolve_n_slots(sm_count=188, requested_n_slots=bad_req, env_slots="")

    def test_resolve_n_slots_reads_os_environ(self) -> None:
        with mock.patch.dict(os.environ, {"UTQ_ENCODER_SLOTS": "320"}, clear=False):
            self.assertEqual(resolve_n_slots(sm_count=188, requested_n_slots=128), 320)
        with mock.patch.dict(os.environ, {"UTQ_ENCODER_SLOTS": ""}, clear=False):
            self.assertEqual(resolve_n_slots(sm_count=188, requested_n_slots=0), 376)
        with mock.patch.dict(os.environ, {"UTQ_ENCODER_SLOTS": "bogus"}, clear=False):
            with self.assertRaises(ValueError):
                resolve_n_slots(sm_count=188, requested_n_slots=0)

    def test_encoder_source_tag_format(self) -> None:
        with mock.patch.dict(os.environ, {"UTQ_CUDA_ENCODER_LIB": ""}, clear=False):
            tag = get_encoder_source_tag()
            self.assertEqual(len(tag), 12)
            int(tag, 16)

    def test_rate_x2_2_validation_and_cb_resolution(self) -> None:
        from utq.encode._determinism import resolve_encoder_cb_and_scale, validate_encoder_rate_cb

        validate_encoder_rate_cb(0, 2, (64,))
        validate_encoder_rate_cb(0, 2)
        for bad_cb in (1, 2, -1, 3):
            with self.assertRaises(ValueError):
                validate_encoder_rate_cb(bad_cb, 2, (64,))
            with self.assertRaises(ValueError):
                validate_encoder_rate_cb(bad_cb, 2)
        for bad_shape in ((32,), (128,), (512,), (1, 64)):
            with self.assertRaises(ValueError):
                validate_encoder_rate_cb(0, 2, bad_shape)

        cid, sc = resolve_encoder_cb_and_scale(2, None, None)
        self.assertEqual(cid, 0)
        self.assertGreater(sc, 0.0)
        self.assertEqual(resolve_encoder_cb_and_scale(2, 0, 0.90), (0, 0.90))
        for bad_cb in (1, 2):
            with self.assertRaises(ValueError):
                resolve_encoder_cb_and_scale(2, bad_cb, None)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
    def test_rate_x2_2_ring_unpack_and_deterministic_encode_helpers(self) -> None:
        import torch
        from utq.encode import (
            compute_mlp_channel_importance,
            compute_unit_row_swt,
            deterministic_encode_context,
            make_rademacher_su,
            quantize_weight_utq,
        )

        # 1. Verify rate_x2=2 (nwords=8, k_even=k_odd=1) circular ring bit-unpack against trellis recurrence
        signed_lut, rms = build_signed_i8_lut(0)
        lut_pos = [float(signed_lut[i]) * (0.90 / rms) for i in range(64)]
        lut_signed = lut_pos + [-v for v in lut_pos]
        branches = [((i * 37 + 13) >> 2) & 1 for i in range(256)]
        tw = [0] * 8
        for i, b in enumerate(branches):
            tw[i >> 5] |= b << (i & 31)
        s = 0
        for i in range(240, 256):
            s = (s >> 1) | (branches[i] << 15)
        expected: list[list[float]] = []
        for r in range(32):
            row: list[float] = []
            for c in range(8):
                s = (s >> 1) | (branches[r * 8 + c] << 15)
                row.append(lut_signed[((s * UTQ_MUL_CONST) & 0xFFFFFFFF) >> 25])
            expected.append(row)
        decoded = _decode_tile_ref(tw, 0, 2, lut_pos)
        self.assertEqual(decoded, expected)

        # 2. Verify deterministic_encode_context toggles & restores PyTorch deterministic flag
        prev_det = torch.are_deterministic_algorithms_enabled()
        with deterministic_encode_context(True):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), prev_det)

        # 3. Verify quantize_weight_utq(rate_x2=2, deterministic=True) + weighting deterministic helpers
        class _StubEnc:
            torch_device = "cpu"
            device_id = 0

            def quantize_device_ldlq(
                self, w_unit: Any, d_L: Any, shared_H: bool, d_lut_pos: Any, cid: int, rx2: int, **_: Any
            ) -> tuple[Any, Any, int, int]:
                e, n, k = w_unit.shape
                words = torch.zeros((e, n // 32, k // 8, 4 * rx2), dtype=torch.int32)
                return w_unit.clone(), words, (e * (n // 32) * (k // 8)), 0

            def pack_su_device(self, su: Any) -> Any:
                return torch.zeros((su.shape[-1] // 32,), dtype=torch.int32)

        W = _det_f32_tensor((32, 128), seed=42, scale=0.5)
        H = torch.eye(128, dtype=torch.float64)
        su = make_rademacher_su(128, 7, device="cpu")
        r1 = quantize_weight_utq(_StubEnc(), W, H, su, rate_x2=2, deterministic=True, return_wq=True)
        r2 = quantize_weight_utq(_StubEnc(), W, H, su, rate_x2=2, deterministic=True, return_wq=True)
        self.assertEqual(r1.cb_id, 0)
        self.assertEqual(r1.rate_x2, 2)
        self.assertEqual(tuple(r1.trellis_i32.shape), (1, 16, 8))
        self.assertTrue(torch.equal(r1.s_row_eff_f32, r2.s_row_eff_f32))
        self.assertTrue(torch.equal(r1.Wq_orig, r2.Wq_orig))
        with self.assertRaises(ValueError):
            quantize_weight_utq(_StubEnc(), W, None, su, rate_x2=2, cb_id=1, deterministic=True)

        imp_a = compute_mlp_channel_importance(W, deterministic=True)
        imp_b = compute_mlp_channel_importance(W, deterministic=True)
        self.assertTrue(torch.equal(imp_a, imp_b))
        rms_v = torch.sqrt((W * W).mean(dim=-1).clamp_min(1e-12))
        swt_a = compute_unit_row_swt(torch.arange(1, 33, dtype=torch.float32), rms_v, deterministic=True)
        swt_b = compute_unit_row_swt(torch.arange(1, 33, dtype=torch.float32), rms_v, deterministic=True)
        self.assertTrue(torch.equal(swt_a, swt_b))


class TestUtqCudaEncLiveGpu(unittest.TestCase):
    @staticmethod
    def _try_cuda_available() -> bool:
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            if os.environ.get("UTQ_CUDA_ENCODER_LIB"):
                return pathlib.Path(os.environ["UTQ_CUDA_ENCODER_LIB"]).is_file()
            from utq.encode.cuda import find_nvcc

            find_nvcc()
            return True
        except Exception:
            return False

    def test_all_15_valid_pairs_roundtrip_and_ldlq(self) -> None:
        if not self._try_cuda_available():
            self.skipTest("CUDA GPU + nvcc/UTQ_CUDA_ENCODER_LIB unavailable")

        import torch

        dev = torch.device("cuda:0")
        d_W = _det_f32_tensor((2, 64, 128), seed=101, scale=0.85).to(dev).contiguous()
        L_cpu = torch.tril(_det_f32_tensor((128, 128), seed=102, scale=0.02), diagonal=-8)
        d_L = L_cpu.to(dev).contiguous()

        with UtqCudaEncoder(device_id=0) as enc:
            high_pairs = tuple((c, r) for c in (1, 2) for r in range(13, 17))
            for cb_id, rate_x2 in ((0, 2),) + ALL_15_VALID_PAIRS + high_pairs:
                signed_lut, rms = build_signed_i8_lut(cb_id)
                half = len(signed_lut) // 2
                cb_sc = DEFAULT_CB_SCALE.get(rate_x2, 0.90)
                lut_pos = [float(signed_lut[i]) * (cb_sc / rms) for i in range(half)]
                d_lut = torch.tensor(lut_pos, dtype=torch.float32, device=dev).contiguous()

                d_Wq, d_words, closed, fb = enc.quantize_device_ldlq(
                    d_W, d_L, True, d_lut, cb_id, rate_x2, warm_steps=64
                )
                self.assertEqual(tuple(d_Wq.shape), (2, 64, 128))
                self.assertEqual(tuple(d_words.shape), (2, 2, 16, 4 * rate_x2))
                self.assertEqual(closed + fb, 2 * 2 * 16)

                wq_cpu = d_Wq.cpu()
                words_cpu = d_words.cpu().to(torch.int64) & 0xFFFFFFFF
                for e, rt, cb in ((0, 0, 0), (1, 1, 15)):
                    tw = [int(x) for x in words_cpu[e, rt, cb].tolist()]
                    dec = _decode_tile_ref(tw, cb_id, rate_x2, lut_pos)
                    for r in range(32):
                        for c in range(8):
                            self.assertAlmostEqual(
                                float(wq_cpu[e, rt * 32 + r, cb * 8 + c]),
                                dec[r][c],
                                places=5,
                                msg=f"cb={cb_id} rx2={rate_x2} tile=({e},{rt},{cb}) ({r},{c})",
                            )
            # Reject rate_x2=2 with cb_id != 0 at Python + C ABI boundaries
            d_lut_512 = torch.ones((512,), dtype=torch.float32, device=dev)
            for bad_cb in (1, 2):
                with self.assertRaises(ValueError):
                    enc.quantize_device_ldlq(d_W, None, False, d_lut_512, bad_cb, 2, warm_steps=64)

    def test_large_grid_dynamic_queue_unshared_L_and_golden_sha256(self) -> None:
        """Exercises 512t production kernels (rx2=9..12), dynamic atomic tile queue, unshared L, and odd warm_steps."""
        if not self._try_cuda_available():
            self.skipTest("CUDA GPU + nvcc/UTQ_CUDA_ENCODER_LIB unavailable")

        import torch
        from utq.encode.math_ops import build_pos_lut_gpu

        dev = torch.device("cuda:0")
        # E=4, N=3072, K=128 -> total_tiles = 4 * 96 = 384 (> 2 * 188 SMs!)
        d_W = _det_f32_tensor((4, 3072, 128), seed=20260417, scale=0.85).to(dev).contiguous()
        L_cpu = torch.tril(_det_f32_tensor((4, 128, 128), seed=20260418, scale=0.02), diagonal=-8)
        d_L = L_cpu.to(dev).contiguous()

        with UtqCudaEncoder(device_id=0) as enc:
            for cb_id, rate_x2 in ALL_15_VALID_PAIRS:
                d_lut, _ = build_pos_lut_gpu(cb_id, DEFAULT_CB_SCALE[rate_x2], dev)
                d_Wq, d_words, closed, fb = enc.quantize_device_ldlq(
                    d_W, d_L, False, d_lut, cb_id, rate_x2, warm_steps=64
                )
                torch.cuda.synchronize(dev)
                exp_w, exp_wq, exp_cl, exp_fb = GOLDEN_LARGE_WS64[(cb_id, rate_x2)]
                self.assertEqual((closed, fb), (exp_cl, exp_fb), msg=f"ws=64 stats cb={cb_id} rx2={rate_x2}")
                self.assertEqual(_tensor_sha256(d_words), exp_w, msg=f"ws=64 words_sha256 cb={cb_id} rx2={rate_x2}")
                self.assertEqual(_tensor_sha256(d_Wq), exp_wq, msg=f"ws=64 wq_sha256 cb={cb_id} rx2={rate_x2}")

            for (cb_id, rate_x2), (exp_w, exp_wq, exp_cl, exp_fb) in GOLDEN_LARGE_WS63.items():
                d_lut, _ = build_pos_lut_gpu(cb_id, DEFAULT_CB_SCALE[rate_x2], dev)
                d_Wq, d_words, closed, fb = enc.quantize_device_ldlq(
                    d_W, d_L, False, d_lut, cb_id, rate_x2, warm_steps=63
                )
                torch.cuda.synchronize(dev)
                self.assertEqual((closed, fb), (exp_cl, exp_fb), msg=f"ws=63 stats cb={cb_id} rx2={rate_x2}")
                self.assertEqual(_tensor_sha256(d_words), exp_w, msg=f"ws=63 words_sha256 cb={cb_id} rx2={rate_x2}")
                self.assertEqual(_tensor_sha256(d_Wq), exp_wq, msg=f"ws=63 wq_sha256 cb={cb_id} rx2={rate_x2}")

    def test_ldlq_alignment_and_fail_closed_slot_guards(self) -> None:
        if not self._try_cuda_available():
            self.skipTest("CUDA GPU + nvcc/UTQ_CUDA_ENCODER_LIB unavailable")

        import torch
        from utq.encode.math_ops import build_pos_lut_gpu

        dev = torch.device("cuda:0")
        d_W = torch.zeros((1, 32, 128), dtype=torch.float32, device=dev)
        d_L_buf = torch.zeros((128 * 128 + 4,), dtype=torch.float32, device=dev)
        d_L_misaligned = d_L_buf[1 : 1 + 128 * 128].view(128, 128)
        self.assertTrue(d_L_misaligned.is_contiguous())
        self.assertEqual(d_L_misaligned.data_ptr() % 16, 4)

        d_W_buf = torch.zeros((32 * 128 + 4,), dtype=torch.float32, device=dev)
        d_W_misaligned = d_W_buf[1 : 1 + 32 * 128].view(1, 32, 128)
        self.assertTrue(d_W_misaligned.is_contiguous())
        self.assertEqual(d_W_misaligned.data_ptr() % 16, 4)
        d_L_aligned = torch.zeros((128, 128), dtype=torch.float32, device=dev)
        d_lut, _ = build_pos_lut_gpu(0, DEFAULT_CB_SCALE[6], dev)

        with UtqCudaEncoder(device_id=0) as enc:
            with self.assertRaisesRegex(ValueError, "16-byte aligned"):
                enc.quantize_device_ldlq(d_W, d_L_misaligned, True, d_lut, 0, 6, warm_steps=64)
            with self.assertRaisesRegex(ValueError, "16-byte aligned"):
                enc.quantize_device_ldlq(d_W_misaligned, d_L_aligned, True, d_lut, 0, 6, warm_steps=64)

            # Direct C ABI also fails closed (-3) on misaligned LDLQ pointer and invalid n_slots
            d_Wq = torch.empty_like(d_W)
            d_words = torch.empty((1, 1, 16, 24), dtype=torch.int32, device=dev)
            rc_align = enc._lib.utq_enc_quantize_device_ldlq(
                enc._handle,
                ctypes.c_void_p(d_W.data_ptr()),
                ctypes.c_void_p(d_L_misaligned.data_ptr()),
                1,
                ctypes.c_void_p(d_lut.data_ptr()),
                0,
                1,
                32,
                128,
                6,
                64,
                ctypes.c_void_p(d_Wq.data_ptr()),
                ctypes.c_void_p(d_words.data_ptr()),
                None,
                None,
                ctypes.c_void_p(0),
            )
            self.assertEqual(rc_align, -3)

            bad_handle = ctypes.c_void_p(0)
            rc_slots = enc._lib.utq_enc_create_handle(0, 5000, ctypes.byref(bad_handle))
            self.assertEqual(rc_slots, -3)
            self.assertFalse(bool(bad_handle.value))

        with self.assertRaises(ValueError):
            UtqCudaEncoder(device_id=0, n_slots=5000)
        with mock.patch.dict(os.environ, {"UTQ_ENCODER_SLOTS": "invalid"}, clear=False):
            with self.assertRaises(ValueError):
                UtqCudaEncoder(device_id=0)


if __name__ == "__main__":
    unittest.main()
