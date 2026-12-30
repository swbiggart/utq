# SPDX-License-Identifier: Apache-2.0
"""Unit tests for UTQ 0.2.1 FP8 MoE and cuBLASLt FP8 dense prefill wiring in `utq.vllm` / `utq.hf`."""
from __future__ import annotations

import os
import pathlib
import sys
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core import cuda_fp8  # noqa: E402
from utq._core.cuda_ops import make_cuda_op_impls  # noqa: E402


class TestVllmFp8PrefillWiring(unittest.TestCase):
    def test_env_resolution_defaults_overrides_and_guards(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "UTQ_MOE_PREFILL_MODE": "",
                "UTQ_DENSE_PREFILL_MODE": "",
                "UTQ_CUDA_DENSE_FP8": "",
                "UTQ_VLLM_DETERMINISTIC_BATCH": "",
                "VLLM_BATCH_INVARIANT": "",
            },
            clear=False,
        ):
            # Default gate flags start False -> BF16 everywhere until live RTX gate clears.
            self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=False), 2)
            self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=True), 2)
            self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=False), 1)
            self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=True), 1)

            # When gate flags are enabled, only vllm_serving gets FP8 default; utq.hf stays BF16.
            with (
                mock.patch.object(cuda_fp8, "VLLM_MOE_FP8_DEFAULT", True),
                mock.patch.object(cuda_fp8, "VLLM_DENSE_FP8_DEFAULT", True),
            ):
                self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=True), 4)
                self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=False), 2)
                self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=True), 4)
                self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=False), 1)

                # Deterministic batch flags always force BF16.
                for det_env in ("UTQ_VLLM_DETERMINISTIC_BATCH", "VLLM_BATCH_INVARIANT"):
                    with mock.patch.dict(os.environ, {det_env: "1"}, clear=False):
                        self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=True), 2)
                        self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=True), 1)

                # UTQ_CUDA_DENSE_FP8=0 disables FP8 dense even with auto or explicit fp8.
                with mock.patch.dict(os.environ, {"UTQ_CUDA_DENSE_FP8": "0"}, clear=False):
                    self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=True), 1)
                with mock.patch.dict(os.environ, {"UTQ_CUDA_DENSE_FP8": "0", "UTQ_DENSE_PREFILL_MODE": "fp8"}, clear=False):
                    self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=True), 1)

        # Explicit overrides work in both vllm and hf, except deterministic flags unconditionally force BF16.
        with mock.patch.dict(os.environ, {"UTQ_MOE_PREFILL_MODE": "fp8", "UTQ_DENSE_PREFILL_MODE": "fp8", "UTQ_CUDA_DENSE_FP8": "1"}, clear=False):
            self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=False), 4)
            self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=False), 4)
            for det_env in ("UTQ_VLLM_DETERMINISTIC_BATCH", "VLLM_BATCH_INVARIANT"):
                with mock.patch.dict(os.environ, {det_env: "1"}, clear=False):
                    self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=True), 2)
                    self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=True), 1)
                    self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=False), 2)
                    self.assertEqual(cuda_fp8.resolve_dense_prefill_mode(vllm_serving=False), 1)
        with mock.patch.dict(os.environ, {"UTQ_MOE_PREFILL_MODE": "int8"}, clear=False):
            self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=True), 1)
        with mock.patch.dict(os.environ, {"UTQ_MOE_PREFILL_MODE": "auto"}, clear=False):
            self.assertEqual(cuda_fp8.resolve_moe_prefill_mode(vllm_serving=False), 2)
        with mock.patch.dict(os.environ, {"UTQ_MOE_PREFILL_MODE": "nope"}, clear=False):
            with self.assertRaises(ValueError):
                cuda_fp8.resolve_moe_prefill_mode(vllm_serving=True)
        with mock.patch.dict(os.environ, {"UTQ_DENSE_PREFILL_MODE": "int8"}, clear=False):
            with self.assertRaises(ValueError):
                cuda_fp8.resolve_dense_prefill_mode(vllm_serving=True)

    def test_vllm_config_accepts_fp8_modes(self) -> None:
        from utq.vllm import UTQConfig

        with mock.patch.dict(os.environ, {"UTQ_MOE_PREFILL_MODE": "fp8", "UTQ_DENSE_PREFILL_MODE": "fp8", "UTQ_CUDA_DENSE_FP8": "1"}, clear=False):
            cfg = UTQConfig()
            self.assertEqual(cfg.moe_prefill_mode, 4)
            self.assertEqual(cfg.dense_prefill_mode, 4)
        with mock.patch.dict(os.environ, {"UTQ_VLLM_DETERMINISTIC_BATCH": "1"}, clear=False):
            cfg_det = UTQConfig(moe_prefill_mode=4)
            self.assertEqual(cfg_det.moe_prefill_mode, 2)
        with mock.patch.dict(os.environ, {"UTQ_VLLM_DETERMINISTIC_BATCH": "maybe"}, clear=False):
            with self.assertRaises(ValueError):
                cuda_fp8.is_deterministic_batch_active()
        with self.assertRaises(ValueError):
            UTQConfig(moe_prefill_mode=3)

    def test_dense_fp8_post_capture_runtime_error_falls_back_and_blocks_stream(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        attempts: list[int] = []
        bf16_calls: list[int] = []

        class _ErrRt:
            has_roofline_dense_api = True
            has_dense_linear_fp8_api = True

            def __init__(self) -> None:
                self._dense_fp8_blocked_streams: set[int] = set()

            def has_dense_fp8_ready(self, handles: list[int]) -> bool:
                return True

            def dense_linear_dev(self, *_args: object) -> None:
                attempts.append(1)
                raise RuntimeError("utq_cuda_dense_linear_dev failed rc=-1")

        fake_rt = _ErrRt()
        impls = make_cuda_op_impls(lambda _d: fake_rt, op_label="UTQ", dense_prefill_mode_fn=lambda: 4)

        class _FakeTensor:
            def __init__(self, shape: tuple[int, ...], dtype: object = torch.bfloat16) -> None:
                self.shape, self.dtype, self.device, self.is_cuda = shape, dtype, mock.MagicMock(), False

            def is_contiguous(self) -> bool:
                return True

            def data_ptr(self) -> int:
                return 0x1000

            def __getitem__(self, _idx: object) -> "_FakeTensor":
                return self

            def zero_(self) -> None:
                pass

        with (
            mock.patch("torch.cuda.current_stream", return_value=mock.MagicMock(cuda_stream=99)),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.empty", side_effect=lambda sh, dtype=None, device=None: _FakeTensor(tuple(sh), dtype=dtype)),
            mock.patch("utq._core.cuda_binders._pad_bf16_2d", side_effect=lambda x, pad_k: _FakeTensor((x.shape[0], pad_k), dtype=torch.bfloat16)),
            mock.patch("utq._core.cuda_ops.run_dense_roofline_bf16", side_effect=lambda *a, **k: (bf16_calls.append(1) or _FakeTensor((1, 1)))),
        ):
            # First call hits RuntimeError, blocks stream 99, and falls back to BF16.
            impls["dense_fused_forward_bf16"](_FakeTensor((128, 100)), 0, [3], [0], [64], [64], [0], 128, 64, 64, 4)
            # Second call on stream 99 goes straight to BF16 without retrying dense_linear_dev.
            impls["dense_fused_forward_bf16"](_FakeTensor((128, 100)), 0, [3], [0], [64], [64], [0], 128, 64, 64, 4)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(len(bf16_calls), 2)
        self.assertIn(99, fake_rt._dense_fp8_blocked_streams)

    def test_dense_fused_cuda_routes_eager_m_gt_64_to_fp8_with_padded_k(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        calls: list[tuple[object, ...]] = []
        bf16_calls: list[int] = []

        class _FakeRt:
            has_roofline_dense_api = True
            has_dense_linear_fp8_api = True

            def has_dense_fp8_ready(self, handles: list[int]) -> bool:
                return list(handles) == [3, 4]

            def dense_linear_dev(self, *args: object) -> None:
                calls.append(args)

        fake_rt = _FakeRt()
        impls = make_cuda_op_impls(
            lambda _d: fake_rt,
            op_label="UTQ",
            dense_prefill_mode_fn=lambda: 4,
        )

        class _FakeTensor:
            def __init__(self, shape: tuple[int, ...], dtype: object = torch.bfloat16) -> None:
                self.shape = shape
                self.dtype = dtype
                self.device = mock.MagicMock()
                self.is_cuda = False

            def is_contiguous(self) -> bool:
                return True

            def data_ptr(self) -> int:
                return 0x1000

            def __getitem__(self, _idx: object) -> "_FakeTensor":
                return self

            def zero_(self) -> None:
                pass

        stream_obj = mock.MagicMock(cuda_stream=77)
        with (
            mock.patch("torch.cuda.current_stream", return_value=stream_obj),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.empty", side_effect=lambda sh, dtype=None, device=None: _FakeTensor(tuple(sh), dtype=dtype)),
            mock.patch("utq._core.cuda_binders._pad_bf16_2d", side_effect=lambda x, pad_k: _FakeTensor((x.shape[0], pad_k), dtype=torch.bfloat16)),
            mock.patch("utq._core.cuda_ops.run_dense_roofline_bf16", side_effect=lambda *a, **k: (bf16_calls.append(1) or _FakeTensor((1, 1)))),
        ):
            # m=65 > 64 and >= threshold=64 -> routes to FP8 dense_linear_dev with x_ld == orig_k == padded_in (128).
            impls["dense_fused_forward_bf16"](_FakeTensor((65, 100)), 0, [3, 4], [0, 64], [64, 64], [64, 36], [0, 0], 128, 128, 64, 4)
            self.assertEqual(len(calls), 2)
            self.assertEqual(bf16_calls, [])
            # (stream, handle, x_ptr, x_ld, y_ptr, y_ld, y_col, y_is_f32, m, orig_k, orig_n, mode)
            self.assertEqual((calls[0][1], calls[0][3], calls[0][6], calls[0][8], calls[0][9], calls[0][10], calls[0][11]), (3, 128, 0, 65, 128, 64, 4))
            self.assertEqual((calls[1][1], calls[1][3], calls[1][6], calls[1][8], calls[1][9], calls[1][10], calls[1][11]), (4, 128, 64, 65, 128, 36, 4))

            # m=64 -> falls back to BF16 roofline path.
            calls.clear()
            impls["dense_fused_forward_bf16"](_FakeTensor((64, 100)), 0, [3, 4], [0, 64], [64, 64], [64, 36], [0, 0], 128, 128, 64, 4)
            self.assertEqual(calls, [])
            self.assertEqual(len(bf16_calls), 1)

        # Graph capture forces BF16 even for m=128.
        with (
            mock.patch("torch.cuda.current_stream", return_value=stream_obj),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
            mock.patch("utq._core.cuda_ops.run_dense_roofline_bf16", side_effect=lambda *a, **k: (bf16_calls.append(2) or _FakeTensor((1, 1)))),
        ):
            impls["dense_fused_forward_bf16"](_FakeTensor((128, 100)), 0, [3, 4], [0, 64], [64, 64], [64, 36], [0, 0], 128, 128, 64, 4)
            self.assertEqual(calls, [])
            self.assertEqual(len(bf16_calls), 2)

    def test_effective_moe_prefill_mode_allows_fp8_and_guards_unwarmed_capture(self) -> None:
        rt_cold = mock.MagicMock(_fp8_moe_warmed=False)
        rt_warm = mock.MagicMock(_fp8_moe_warmed=True)
        self.assertEqual(cuda_fp8.effective_moe_prefill_mode(4, clamp_prefill_mode=True, rt=rt_cold, is_capturing=False), 4)
        self.assertEqual(cuda_fp8.effective_moe_prefill_mode(4, clamp_prefill_mode=True, rt=rt_cold, is_capturing=True), 2)
        self.assertEqual(cuda_fp8.effective_moe_prefill_mode(4, clamp_prefill_mode=True, rt=rt_warm, is_capturing=True), 4)
        self.assertEqual(cuda_fp8.effective_moe_prefill_mode(99, clamp_prefill_mode=True, rt=rt_warm, is_capturing=False), 2)


if __name__ == "__main__":
    unittest.main()
