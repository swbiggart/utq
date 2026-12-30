# SPDX-License-Identifier: Apache-2.0
"""Parity tests for `utq_dequant_trellis_to_bf16` (CPU fallback + live CUDA across all 24 pairs)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

HAS_TORCH = importlib.util.find_spec("torch") is not None
ALL_VALID_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
    (1, 8), (1, 9), (1, 10), (1, 11), (1, 12),
    (2, 8), (2, 9), (2, 10), (2, 11), (2, 12),
    *((c, r) for c in (1, 2) for r in range(13, 17)),
)


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestUtqCudaDequant(unittest.TestCase):
    def _make_inputs(self, cb: int, rx2: int, pad_n: int, pad_k: int, seed: int, device: str):
        import torch

        gen = torch.Generator(device="cpu").manual_seed(seed)
        tw = torch.randint(0, 1 << 30, (pad_n // 32, pad_k // 8, 4 * rx2), dtype=torch.int32, generator=gen)
        sr = torch.rand((pad_n,), dtype=torch.float32, generator=gen) * 0.08 + 0.02
        su = torch.randint(0, 1 << 30, (pad_k // 32,), dtype=torch.int32, generator=gen)
        return tw.to(device=device), sr.to(device=device), su.to(device=device)

    def test_cpu_fallback_and_reexport_and_invalid_pair(self) -> None:
        import torch
        from utq._core import cuda_ops
        from utq.decode import dequantize_utq_tensor
        from utq.pv_tuning.compressed_ops import _native_or_fallback_dequant_fn, get_default_dequant_fn

        self.assertIs(get_default_dequant_fn(), _native_or_fallback_dequant_fn)
        self.assertTrue(callable(cuda_ops.utq_dequant_trellis_to_bf16))
        tw, sr, su = self._make_inputs(0, 2, 64, 256, seed=11, device="cpu")
        self.assertIsNone(
            cuda_ops.utq_dequant_trellis_to_bf16(tw, sr, su, 0, (37, 131), device="cpu", out_dtype=torch.bfloat16)
        )
        got = get_default_dequant_fn()(tw, sr, su, 0, (37, 131), device="cpu", out_dtype=torch.bfloat16)
        ref = dequantize_utq_tensor(tw, sr, su, cb_id=0, orig_shape=[37, 131], device="cpu", out_dtype=torch.bfloat16)
        self.assertEqual(tuple(got.shape), (37, 131))
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(got, ref))

        with self.assertRaises(ValueError):
            cuda_ops.utq_dequant_trellis_to_bf16(tw, sr, su, 1, (64, 256), device="cpu", out_dtype=torch.bfloat16)

    def test_live_cuda_all_valid_pairs_and_unaligned_orig_shape(self) -> None:
        import torch
        from utq._core import cuda_dequant
        from utq.decode import dequantize_utq_tensor

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        if cuda_dequant._get_cuda_rt(0) is None:
            self.skipTest("libutq_cuda_runtime.so with utq_cuda_dequant_trellis_to_bf16 not built/cached")

        for idx, (cb, rx2) in enumerate(ALL_VALID_PAIRS):
            for pad_n, pad_k, orig_shape in ((64, 256, (64, 256)), (64, 256, (37, 131))):
                tw, sr, su = self._make_inputs(cb, rx2, pad_n, pad_k, seed=100 + idx, device="cuda:0")
                got = cuda_dequant.utq_dequant_trellis_to_bf16(
                    tw, sr, su, cb, orig_shape, device="cuda:0", out_dtype=torch.bfloat16
                )
                ref = dequantize_utq_tensor(
                    tw, sr, su, cb_id=cb, orig_shape=list(orig_shape), device="cuda:0", out_dtype=torch.bfloat16
                )
                torch.cuda.synchronize()
                self.assertEqual(tuple(got.shape), orig_shape)
                self.assertEqual(got.dtype, torch.bfloat16)
                max_abs = float((got.float() - ref.float()).abs().max().item())
                self.assertLess(max_abs, 1e-3, f"pair=({cb},{rx2}) orig={orig_shape} max_abs={max_abs}")

        # Invalid (cb=1, rx2=2) rejected cleanly
        tw_b, sr_b, su_b = self._make_inputs(0, 2, 64, 256, seed=999, device="cuda:0")
        with self.assertRaises(ValueError):
            cuda_dequant.utq_dequant_trellis_to_bf16(tw_b, sr_b, su_b, 1, (64, 256), device="cuda:0", out_dtype=torch.bfloat16)

    def test_indexless_cuda_uses_current_device(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        import torch
        from utq._core import cuda_dequant

        tw, sr, su = self._make_inputs(0, 2, 64, 256, seed=7, device="cpu")
        seen: dict[str, object] = {}

        def _fake_get_rt(dev_id: int):
            seen["dev_id"] = dev_id
            return SimpleNamespace(
                _ctx=123,
                _lib=SimpleNamespace(utq_cuda_dequant_trellis_to_bf16=lambda *_a: 0),
            )

        def _fake_empty(shape, dtype=None, device=None):
            seen["empty_dev"] = device
            return torch.zeros(shape, dtype=dtype, device="cpu")

        orig_to = torch.Tensor.to

        def _fake_to(self, *args, **kwargs):
            dev = kwargs.get("device")
            if dev is not None and getattr(dev, "type", "") == "cuda":
                seen.setdefault("tensor_devs", []).append(str(dev))
                kwargs = {**kwargs, "device": "cpu"}
            return orig_to(self, *args, **kwargs)

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=2),
            mock.patch.object(torch.cuda, "current_stream", side_effect=lambda d: seen.update(stream_dev=str(d)) or SimpleNamespace(cuda_stream=99)),
            mock.patch.object(cuda_dequant, "_get_cuda_rt", side_effect=_fake_get_rt),
            mock.patch.object(torch, "empty", side_effect=_fake_empty),
            mock.patch.object(torch.Tensor, "to", _fake_to),
        ):
            cuda_dequant.utq_dequant_trellis_to_bf16(tw, sr, su, 0, (64, 256), device="cuda", out_dtype=torch.bfloat16)

        self.assertEqual(seen["dev_id"], 2)
        self.assertEqual(str(seen["empty_dev"]), "cuda:2")
        self.assertEqual(seen["stream_dev"], "cuda:2")
        self.assertEqual(seen["tensor_devs"], ["cuda:2", "cuda:2", "cuda:2"])


if __name__ == "__main__":
    unittest.main()
