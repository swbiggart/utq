# SPDX-License-Identifier: Apache-2.0
"""utq.encode.cuda — Pure-C-ABI CUDA C++ Encoder Loader (Zero PyTorch ABI Lock-In).

Discovers `nvcc` via `utq._core.enc_common` (delegating to `utq._native.find_nvcc`),
compiles `libutq_enc.so` into a content-hashed cache, and exposes thread-safe per-GPU
handles operating directly on CUDA device pointers (`tensor.data_ptr()`) and `cudaStream_t`.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
from typing import Any

from .._core import enc_common as _enc_common
from ._determinism import deterministic_encode_context, validate_encoder_rate_cb

_CUDA_PROVENANCE_ANCHORS: tuple[str, ...] = ("encode/cuda.py", "embed_head")

find_nvcc = _enc_common.find_nvcc
resolve_n_slots = _enc_common.resolve_n_slots


def _pkg_dir() -> pathlib.Path:
    # python/utq/encode/cuda.py -> python/utq
    return pathlib.Path(__file__).resolve().parents[1]


def _utq_root() -> pathlib.Path:
    # python/utq -> repo root
    return _pkg_dir().parents[1]


def _locate_native_sources() -> tuple[pathlib.Path, pathlib.Path]:
    """Locate `(utq_trellis_enc.cu, include_dir)` from source tree, installed wheel, or env override."""
    return _enc_common.locate_cuda_encoder_sources(_pkg_dir(), _utq_root())


def detect_cuda_arch(device_id: int = 0) -> str:
    """Detect SM architecture flag for `nvcc` (e.g., `sm_120a`, `sm_121a`, `sm_90a`, `sm_89`)."""
    if env_arch := _enc_common.env_cuda_arch():
        return env_arch
    import torch

    major, minor = torch.cuda.get_device_capability(device_id)
    return _enc_common.format_cuda_sm(int(major), int(minor))


def get_encoder_source_tag() -> str:
    """Return a 12-hex content hash of native encoder + Python quantizer/adapter sources for provenance."""
    return _enc_common.cuda_encoder_source_tag(
        _pkg_dir(),
        _utq_root(),
        extra_entries=_CUDA_PROVENANCE_ANCHORS,
    )


ensure_libutq_enc = _enc_common.make_cuda_enc_builder(
    get_pkg_dir=lambda: _pkg_dir(),
    get_utq_root=lambda: _utq_root(),
    get_nvcc=lambda: find_nvcc,
    get_arch=lambda: detect_cuda_arch,
    get_env=os.environ.copy,
)


def _load_cdll(so_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_ip = ctypes.POINTER(ctypes.c_int)

    lib.utq_enc_create_handle.argtypes = [c_i, c_i, ctypes.POINTER(c_vp)]
    lib.utq_enc_create_handle.restype = c_i

    lib.utq_enc_destroy_handle.argtypes = [c_vp]
    lib.utq_enc_destroy_handle.restype = None

    lib.utq_enc_quantize_device_ldlq.argtypes = [
        c_vp,  # handle
        c_vp,  # d_W_init
        c_vp,  # d_L_ldlq (or None)
        c_i,   # shared_L
        c_vp,  # d_lut
        c_i,   # cb_id
        c_i,   # E
        c_i,   # N
        c_i,   # K
        c_i,   # bpw_x2
        c_i,   # warm_steps
        c_vp,  # d_Wq_out
        c_vp,  # d_words_out
        c_ip,  # out_tb_closed (or None)
        c_ip,  # out_tb_fallback (or None)
        c_vp,  # cuda_stream
    ]
    lib.utq_enc_quantize_device_ldlq.restype = c_i

    if hasattr(lib, "utq_enc_quantize_device_ldlq_weighted"):
        lib.utq_enc_quantize_device_ldlq_weighted.argtypes = [
            c_vp,  # handle
            c_vp,  # d_W_init
            c_vp,  # d_L_ldlq (or None)
            c_i,   # shared_L
            c_vp,  # d_lut
            c_vp,  # d_row_swt (or None)
            c_i,   # cb_id
            c_i,   # E
            c_i,   # N
            c_i,   # K
            c_i,   # bpw_x2
            c_i,   # warm_steps
            c_vp,  # d_Wq_out
            c_vp,  # d_words_out
            c_ip,  # out_tb_closed (or None)
            c_ip,  # out_tb_fallback (or None)
            c_vp,  # cuda_stream
        ]
        lib.utq_enc_quantize_device_ldlq_weighted.restype = c_i

    lib.utq_pack_su_f32_to_u32_device.argtypes = [c_i, c_vp, c_vp, c_i, c_i, c_vp]
    lib.utq_pack_su_f32_to_u32_device.restype = c_i
    return lib


class UtqCudaEncoder:
    """Thread-safe per-GPU handle to `libutq_enc.so` operating on CUDA device pointers."""

    def __init__(self, device_id: int = 0, n_slots: int = 0, so_path: pathlib.Path | None = None):
        import torch

        self.device_id = int(device_id)
        try:
            sms = int(torch.cuda.get_device_properties(self.device_id).multi_processor_count)
        except Exception:
            sms = 0
        self.n_slots = resolve_n_slots(sm_count=sms, requested_n_slots=int(n_slots))
        self.so_path = so_path or ensure_libutq_enc(device_id=self.device_id)
        self._lib = _load_cdll(self.so_path)
        self._handle = ctypes.c_void_p(0)
        rc = self._lib.utq_enc_create_handle(self.device_id, self.n_slots, ctypes.byref(self._handle))
        if rc != 0 or not self._handle.value:
            raise RuntimeError(f"utq_enc_create_handle(device={self.device_id}) failed rc={rc}")

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.utq_enc_destroy_handle(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __enter__(self) -> "UtqCudaEncoder":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def quantize_device_ldlq(
        self,
        d_W: Any,
        d_L: Any | None,
        shared_L: bool,
        d_lut_pos: Any,
        cb_id: int,
        rate_x2: int,
        warm_steps: int = 256,
        collect_stats: bool = True,
        row_swt: Any | None = None,
        deterministic: bool = False,
    ) -> tuple[Any, Any, int, int]:
        """Quantize contiguous CUDA FP32 tensor `d_W [E, N, K]` in-VRAM -> `(d_Wq, d_words_u32, closed, fb)`."""
        import torch

        validate_encoder_rate_cb(int(cb_id), int(rate_x2))
        if not d_W.is_cuda or d_W.dtype != torch.float32 or not d_W.is_contiguous():
            raise ValueError("d_W must be a contiguous CUDA float32 tensor [E, N, K]")
        exp_dev = torch.device("cuda", self.device_id)
        if d_W.device != exp_dev:
            raise ValueError(f"d_W device {d_W.device} != encoder device {exp_dev}")
        if d_L is not None:
            if not d_L.is_cuda or d_L.dtype != torch.float32 or not d_L.is_contiguous():
                raise ValueError("d_L must be a contiguous CUDA float32 tensor")
            if d_L.device != d_W.device:
                raise ValueError(f"d_L device {d_L.device} != d_W device {d_W.device}")
        _ = _enc_common.validate_quantize_shapes(
            tuple(d_W.shape),
            tuple(d_L.shape) if d_L is not None else None,
            shared_L,
        )
        if d_L is not None:
            if d_W.data_ptr() % 16 != 0:
                raise ValueError(f"d_W pointer 0x{d_W.data_ptr():x} must be 16-byte aligned for float4 LDLQ updates")
            if d_L.data_ptr() % 16 != 0:
                raise ValueError(f"d_L pointer 0x{d_L.data_ptr():x} must be 16-byte aligned for float4 LDLQ updates")
        if not d_lut_pos.is_cuda or d_lut_pos.dtype != torch.float32 or not d_lut_pos.is_contiguous():
            raise ValueError("d_lut_pos must be a contiguous CUDA float32 tensor")
        if d_lut_pos.device != d_W.device:
            raise ValueError(f"d_lut_pos device {d_lut_pos.device} != d_W device {d_W.device}")
        if int(rate_x2) == 2:
            validate_encoder_rate_cb(int(cb_id), int(rate_x2), tuple(int(d) for d in d_lut_pos.shape))

        with deterministic_encode_context(deterministic):
            return self._run_quantize_device_ldlq(
                d_W, d_L, shared_L, d_lut_pos, cb_id, rate_x2, warm_steps, collect_stats, row_swt
            )

    def _run_quantize_device_ldlq(
        self,
        d_W: Any,
        d_L: Any | None,
        shared_L: bool,
        d_lut_pos: Any,
        cb_id: int,
        rate_x2: int,
        warm_steps: int,
        collect_stats: bool,
        row_swt: Any | None,
    ) -> tuple[Any, Any, int, int]:
        import torch

        E, N, K = int(d_W.shape[0]), int(d_W.shape[1]), int(d_W.shape[2])

        d_swt = None
        if row_swt is not None:
            if not hasattr(self._lib, "utq_enc_quantize_device_ldlq_weighted"):
                raise RuntimeError("Loaded libutq_enc.so does not export utq_enc_quantize_device_ldlq_weighted")
            if not row_swt.is_cuda or row_swt.dtype != torch.float32 or not row_swt.is_contiguous():
                raise ValueError("row_swt must be a contiguous CUDA float32 tensor [E, N]")
            if row_swt.device != d_W.device:
                raise ValueError(f"row_swt device {row_swt.device} != d_W device {d_W.device}")
            if not bool(torch.isfinite(row_swt).all().item()) or bool((row_swt < 0.0).any().item()):
                raise ValueError("row_swt must contain finite non-negative values")
            if tuple(row_swt.shape) == (N,) and E == 1:
                d_swt = row_swt.view(1, N)
            elif tuple(row_swt.shape) == (E, N):
                d_swt = row_swt
            else:
                raise ValueError(f"row_swt must have shape ({E}, {N}), got {tuple(row_swt.shape)}")

        dev = d_W.device
        nwords = 4 * rate_x2
        d_Wq = torch.empty((E, N, K), dtype=torch.float32, device=dev)
        # torch.int32 has identical 32-bit storage to uint32 (works on all PyTorch versions!)
        d_words = torch.empty((E, N // 32, K // 8, nwords), dtype=torch.int32, device=dev)

        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        c_closed = ctypes.c_int(0)
        c_fb = ctypes.c_int(0)
        if d_swt is not None:
            rc = self._lib.utq_enc_quantize_device_ldlq_weighted(
                self._handle,
                ctypes.c_void_p(d_W.data_ptr()),
                ctypes.c_void_p(d_L.data_ptr()) if d_L is not None else ctypes.c_void_p(0),
                1 if shared_L else 0,
                ctypes.c_void_p(d_lut_pos.data_ptr()),
                ctypes.c_void_p(d_swt.data_ptr()),
                int(cb_id),
                int(E),
                int(N),
                int(K),
                int(rate_x2),
                int(warm_steps),
                ctypes.c_void_p(d_Wq.data_ptr()),
                ctypes.c_void_p(d_words.data_ptr()),
                ctypes.byref(c_closed) if collect_stats else None,
                ctypes.byref(c_fb) if collect_stats else None,
                stream_ptr,
            )
        else:
            rc = self._lib.utq_enc_quantize_device_ldlq(
                self._handle,
                ctypes.c_void_p(d_W.data_ptr()),
                ctypes.c_void_p(d_L.data_ptr()) if d_L is not None else ctypes.c_void_p(0),
                1 if shared_L else 0,
                ctypes.c_void_p(d_lut_pos.data_ptr()),
                int(cb_id),
                int(E),
                int(N),
                int(K),
                int(rate_x2),
                int(warm_steps),
                ctypes.c_void_p(d_Wq.data_ptr()),
                ctypes.c_void_p(d_words.data_ptr()),
                ctypes.byref(c_closed) if collect_stats else None,
                ctypes.byref(c_fb) if collect_stats else None,
                stream_ptr,
            )
        if rc != 0:
            raise RuntimeError(f"utq_enc_quantize_device_ldlq failed rc={rc}")
        return d_Wq, d_words, int(c_closed.value), int(c_fb.value)

    def pack_su_device(self, d_su_f32: Any) -> Any:
        """Pack GPU FP32 +/-1.0 Rademacher signs `[..., K]` -> `[..., K//32]` int32 (raw U32 bits)."""
        import torch

        if not d_su_f32.is_cuda or d_su_f32.dtype != torch.float32 or not d_su_f32.is_contiguous():
            raise ValueError("d_su_f32 must be contiguous CUDA float32")
        K = d_su_f32.shape[-1]
        if K % 32 != 0:
            raise ValueError(f"K={K} must be multiple of 32")
        n_rows = int(d_su_f32.numel() // K)
        out_shape = list(d_su_f32.shape[:-1]) + [K // 32]
        d_out = torch.empty(out_shape, dtype=torch.int32, device=d_su_f32.device)
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(d_su_f32.device).cuda_stream)
        rc = self._lib.utq_pack_su_f32_to_u32_device(
            int(self.device_id),
            ctypes.c_void_p(d_su_f32.data_ptr()),
            ctypes.c_void_p(d_out.data_ptr()),
            n_rows,
            K,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"utq_pack_su_f32_to_u32_device failed rc={rc}")
        return d_out


__all__ = [
    "UtqCudaEncoder",
    "detect_cuda_arch",
    "ensure_libutq_enc",
    "find_nvcc",
    "get_encoder_source_tag",
    "resolve_n_slots",
]
