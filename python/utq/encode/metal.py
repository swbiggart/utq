# SPDX-License-Identifier: Apache-2.0
"""utq.encode.metal — Native Apple Silicon Metal 3.2+ Trellis Encoder Loader (Pure C ABI).

Delegates source discovery, toolchain invocation, content-hashed caching, and provenance
hashing to `utq._core.enc_common`, and exposes `UtqMetalEncoder` with the exact interface
expected by `utq.encode.math_ops.quantize_weight_utq` plus a torch-free NumPy/MLX entrypoint.
"""
from __future__ import annotations

import ctypes
import pathlib
from typing import Any

from .._core import enc_common as _enc_common
from .._core.enc_common import (
    MetalToolchainError,
    is_apple_silicon_macos,
)
from ._determinism import (
    deterministic_encode_context,
    validate_encoder_rate_cb as _validate_cb_rate_lut,
)

_find_clangxx = _enc_common.find_clangxx
_can_run_xcrun_metal = _enc_common.can_run_xcrun_metal


def _pkg_dir() -> pathlib.Path:
    # python/utq/encode/metal.py -> python/utq
    return pathlib.Path(__file__).resolve().parents[1]


def _utq_root() -> pathlib.Path:
    # python/utq -> repo root
    return _pkg_dir().parents[1]


def _locate_metal_encoder_sources() -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Locate `(utq_trellis_enc.metal, utq_metal_enc.mm, include_dir)`."""
    return _enc_common.locate_metal_encoder_sources(_pkg_dir(), _utq_root())


def is_metal_encoder_available() -> bool:
    """Return True iff the Apple Silicon macOS 15+ Metal encoder can run on this host."""
    if not is_apple_silicon_macos():
        return False
    if env_lib := _enc_common.env_metal_enc_lib():
        return pathlib.Path(env_lib).is_file()
    if (_pkg_dir() / "_libs" / "libutq_metal_enc.dylib").is_file():
        return True
    if not _enc_common.has_xcode_clt():
        return False
    try:
        _locate_metal_encoder_sources()
        _find_clangxx()
        return True
    except FileNotFoundError:
        return False


def get_metal_encoder_source_tag() -> str:
    """Return a deterministic content hash of resolved Metal encoder artifacts + Python quantizer sources."""
    return _enc_common.metal_encoder_source_tag(
        _pkg_dir(),
        _utq_root(),
        locate_sources=_locate_metal_encoder_sources,
    )


def _ensure_shader_artifact(msrc: pathlib.Path | None, cache_dir: pathlib.Path) -> pathlib.Path:
    """Return path to precompiled Metal 3.2 `.metallib` (or `.metal` source fallback if CLI unavailable)."""
    return _enc_common.ensure_metal_shader_artifact(
        msrc,
        cache_dir,
        pkg_dir=_pkg_dir(),
        utq_root=_utq_root(),
        locate_sources=_locate_metal_encoder_sources,
        xcrun_checker=_can_run_xcrun_metal,
    )


ensure_libutq_metal_enc = _enc_common.make_metal_enc_builder(
    get_pkg_dir=lambda: _pkg_dir(),
    get_utq_root=lambda: _utq_root(),
    get_is_apple_silicon=lambda: is_apple_silicon_macos,
    get_find_clangxx=lambda: _find_clangxx,
    get_locate_sources=lambda: _locate_metal_encoder_sources,
    get_xcrun_checker=lambda: _can_run_xcrun_metal,
)


def _load_cdll(dylib_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dylib_path))
    c_vp = ctypes.c_void_p
    c_cp = ctypes.c_char_p
    c_i = ctypes.c_int
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_sz = ctypes.c_size_t

    lib.utq_metal_enc_init.argtypes = [c_cp, c_i, c_cp, c_sz]
    lib.utq_metal_enc_init.restype = c_vp

    lib.utq_metal_enc_destroy.argtypes = [c_vp]
    lib.utq_metal_enc_destroy.restype = None

    lib.utq_metal_enc_device_name.argtypes = [c_vp]
    lib.utq_metal_enc_device_name.restype = c_cp

    lib.utq_metal_enc_num_slots.argtypes = [c_vp]
    lib.utq_metal_enc_num_slots.restype = c_i

    lib.utq_metal_enc_matrix.argtypes = [
        c_vp,  # handle
        c_vp,  # h_W_init
        c_vp,  # h_L_ldlq (or None)
        c_i,   # shared_L
        c_vp,  # h_lut
        c_i,   # cb_id
        c_i,   # E
        c_i,   # N
        c_i,   # K
        c_i,   # bpw_x2
        c_i,   # warm_steps
        c_vp,  # h_Wq_out (or None)
        c_vp,  # h_words_out
        c_ip,  # out_tb_closed (or None)
        c_ip,  # out_tb_fallback (or None)
        c_cp,  # err_buf
        c_sz,  # err_cap
    ]
    lib.utq_metal_enc_matrix.restype = c_i

    if hasattr(lib, "utq_metal_enc_matrix_weighted"):
        lib.utq_metal_enc_matrix_weighted.argtypes = [
            c_vp,  # handle
            c_vp,  # h_W_init
            c_vp,  # h_L_ldlq (or None)
            c_i,   # shared_L
            c_vp,  # h_lut
            c_vp,  # h_row_swt (or None)
            c_i,   # cb_id
            c_i,   # E
            c_i,   # N
            c_i,   # K
            c_i,   # bpw_x2
            c_i,   # warm_steps
            c_vp,  # h_Wq_out (or None)
            c_vp,  # h_words_out
            c_ip,  # out_tb_closed (or None)
            c_ip,  # out_tb_fallback (or None)
            c_cp,  # err_buf
            c_sz,  # err_cap
        ]
        lib.utq_metal_enc_matrix_weighted.restype = c_i

    lib.utq_metal_enc_pack_su.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_cp, c_sz]
    lib.utq_metal_enc_pack_su.restype = c_i
    return lib


class UtqMetalEncoder:
    """Thread-safe Apple Silicon Metal 3.2+ handle matching `UtqCudaEncoder`'s exact interface.

    Sets `torch_device = "cpu"` so `utq.encode.math_ops.quantize_weight_utq` executes FP64 Cholesky,
    block-8 LDLQ factorization, and Hadamard-128 transforms cleanly in unified memory while
    Viterbi DP, block-8 error feedback, and 1-bit `s_u` packing run natively on the Metal GPU.
    """

    torch_device: str = "cpu"

    def __init__(
        self,
        device_id: int = 0,
        n_slots: int = 0,
        dylib_path: pathlib.Path | None = None,
        shader_path: pathlib.Path | None = None,
    ):
        self.device_id = int(device_id)
        if dylib_path is None or shader_path is None:
            auto_dylib, auto_shader = ensure_libutq_metal_enc()
            dylib_path = dylib_path or auto_dylib
            shader_path = shader_path or auto_shader
        self.dylib_path = pathlib.Path(dylib_path)
        self.shader_path = pathlib.Path(shader_path)
        self._lib = _load_cdll(self.dylib_path)

        err_buf = ctypes.create_string_buffer(512)
        h = self._lib.utq_metal_enc_init(
            str(self.shader_path).encode("utf-8"),
            int(n_slots),
            err_buf,
            len(err_buf),
        )
        if not h:
            msg = err_buf.value.decode("utf-8", errors="replace") or "unknown Metal init error"
            raise RuntimeError(f"utq_metal_enc_init({self.shader_path}) failed: {msg}")
        self._handle = ctypes.c_void_p(h)
        raw_name = self._lib.utq_metal_enc_device_name(self._handle)
        self.device_name = raw_name.decode("utf-8", errors="replace") if raw_name else "Apple GPU"
        self.n_slots = int(self._lib.utq_metal_enc_num_slots(self._handle))

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.utq_metal_enc_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __enter__(self) -> "UtqMetalEncoder":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _require_open(self) -> None:
        if not getattr(self, "_handle", None) or not self._handle.value:
            raise RuntimeError("UtqMetalEncoder handle is closed")

    def _dispatch_matrix(
        self,
        w_ptr: int,
        l_ptr: int,
        shared_L: bool,
        lut_ptr: int,
        cb_id: int,
        E: int,
        N: int,
        K: int,
        rate_x2: int,
        warm_steps: int,
        wq_ptr: int,
        words_ptr: int,
        collect_stats: bool,
        row_swt_ptr: int = 0,
    ) -> tuple[int, int]:
        c_closed = ctypes.c_int(0)
        c_fb = ctypes.c_int(0)
        err_buf = ctypes.create_string_buffer(512)
        if row_swt_ptr:
            if not hasattr(self._lib, "utq_metal_enc_matrix_weighted"):
                raise RuntimeError("Loaded libutq_metal_enc.dylib does not export utq_metal_enc_matrix_weighted")
            rc = self._lib.utq_metal_enc_matrix_weighted(
                self._handle,
                ctypes.c_void_p(w_ptr),
                ctypes.c_void_p(l_ptr),
                1 if shared_L else 0,
                ctypes.c_void_p(lut_ptr),
                ctypes.c_void_p(row_swt_ptr),
                int(cb_id),
                E,
                N,
                K,
                int(rate_x2),
                int(warm_steps),
                ctypes.c_void_p(wq_ptr),
                ctypes.c_void_p(words_ptr),
                ctypes.byref(c_closed) if collect_stats else None,
                ctypes.byref(c_fb) if collect_stats else None,
                err_buf,
                len(err_buf),
            )
        else:
            rc = self._lib.utq_metal_enc_matrix(
                self._handle,
                ctypes.c_void_p(w_ptr),
                ctypes.c_void_p(l_ptr),
                1 if shared_L else 0,
                ctypes.c_void_p(lut_ptr),
                int(cb_id),
                E,
                N,
                K,
                int(rate_x2),
                int(warm_steps),
                ctypes.c_void_p(wq_ptr),
                ctypes.c_void_p(words_ptr),
                ctypes.byref(c_closed) if collect_stats else None,
                ctypes.byref(c_fb) if collect_stats else None,
                err_buf,
                len(err_buf),
            )
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace") or f"rc={rc}"
            raise RuntimeError(f"utq_metal_enc_matrix failed (rc={rc}): {msg}")
        return int(c_closed.value), int(c_fb.value)

    def _dispatch_pack_su(self, su_ptr: int, out_ptr: int, n_rows: int, K: int) -> None:
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.utq_metal_enc_pack_su(
            self._handle,
            ctypes.c_void_p(su_ptr),
            ctypes.c_void_p(out_ptr),
            n_rows,
            K,
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace") or f"rc={rc}"
            raise RuntimeError(f"utq_metal_enc_pack_su failed (rc={rc}): {msg}")

    def quantize_numpy_ldlq(
        self,
        W: Any,
        L: Any | None,
        shared_L: bool,
        lut_pos: Any,
        cb_id: int,
        rate_x2: int,
        warm_steps: int = 256,
        collect_stats: bool = True,
        row_swt: Any | None = None,
        deterministic: bool = False,
    ) -> tuple[Any, Any, int, int]:
        """Quantize contiguous NumPy float32 array `W [E, N, K]` on Metal GPU -> `(Wq_f32, words_u32, closed, fb)`."""
        import numpy as np

        del deterministic
        self._require_open()
        w_arr = np.ascontiguousarray(W, dtype=np.float32)
        l_arr = np.ascontiguousarray(L, dtype=np.float32) if L is not None else None
        E, N, K = _enc_common.validate_quantize_shapes(
            tuple(w_arr.shape),
            tuple(l_arr.shape) if l_arr is not None else None,
            shared_L,
            w_label="W",
            l_label="L",
        )
        lut_arr = np.ascontiguousarray(lut_pos, dtype=np.float32)
        _validate_cb_rate_lut(int(cb_id), int(rate_x2), tuple(int(d) for d in lut_arr.shape))
        swt_arr = None
        if row_swt is not None:
            swt_arr = np.ascontiguousarray(row_swt, dtype=np.float32)
            if swt_arr.shape == (N,) and E == 1:
                swt_arr = swt_arr.reshape(1, N)
            elif swt_arr.shape != (E, N):
                raise ValueError(f"row_swt must have shape ({E}, {N}), got {swt_arr.shape}")
            if not bool(np.isfinite(swt_arr).all()) or bool((swt_arr < 0.0).any()):
                raise ValueError("row_swt must contain finite non-negative values")

        wq_arr = np.empty((E, N, K), dtype=np.float32)
        words_arr = np.empty((E, N // 32, K // 8, 4 * int(rate_x2)), dtype=np.uint32)
        closed, fb = self._dispatch_matrix(
            w_arr.ctypes.data,
            l_arr.ctypes.data if l_arr is not None else 0,
            shared_L,
            lut_arr.ctypes.data,
            cb_id,
            E,
            N,
            K,
            rate_x2,
            warm_steps,
            wq_arr.ctypes.data,
            words_arr.ctypes.data,
            collect_stats,
            row_swt_ptr=swt_arr.ctypes.data if swt_arr is not None else 0,
        )
        return wq_arr, words_arr, closed, fb

    def pack_su_numpy(self, su_f32: Any) -> Any:
        """Pack NumPy FP32 +/-1.0 Rademacher signs `[..., K]` -> `[..., K//32]` uint32 on Metal GPU."""
        import numpy as np

        self._require_open()
        su_arr = np.ascontiguousarray(su_f32, dtype=np.float32)
        K = int(su_arr.shape[-1])
        if K % 32 != 0:
            raise ValueError(f"K={K} must be multiple of 32")
        n_rows = int(su_arr.size // K)
        out_arr = np.empty((*su_arr.shape[:-1], K // 32), dtype=np.uint32)
        self._dispatch_pack_su(su_arr.ctypes.data, out_arr.ctypes.data, n_rows, K)
        return out_arr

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
        """Quantize PyTorch FP32 tensor `d_W [E, N, K]` on Metal GPU -> `(d_Wq, d_words_i32, closed, fb)`."""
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

        self._require_open()
        if d_W.dtype != torch.float32:
            raise ValueError(f"d_W must be float32, got {d_W.dtype}")
        if d_L is not None and d_L.dtype != torch.float32:
            raise ValueError(f"d_L must be float32, got {d_L.dtype}")
        orig_dev = d_W.device
        E, N, K = _enc_common.validate_quantize_shapes(
            tuple(d_W.shape),
            tuple(d_L.shape) if d_L is not None else None,
            shared_L,
        )
        w_cpu = d_W.detach().to(device="cpu", dtype=torch.float32).contiguous()
        l_cpu = d_L.detach().to(device="cpu", dtype=torch.float32).contiguous() if d_L is not None else None

        if d_lut_pos.dtype != torch.float32:
            raise ValueError(f"d_lut_pos must be float32, got {d_lut_pos.dtype}")
        lut_cpu = d_lut_pos.detach().to(device="cpu", dtype=torch.float32).contiguous()
        _validate_cb_rate_lut(int(cb_id), int(rate_x2), tuple(int(d) for d in lut_cpu.shape))
        swt_cpu = None
        if row_swt is not None:
            if row_swt.dtype != torch.float32:
                raise ValueError(f"row_swt must be float32, got {row_swt.dtype}")
            swt_cpu = row_swt.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if tuple(swt_cpu.shape) == (N,) and E == 1:
                swt_cpu = swt_cpu.view(1, N)
            elif tuple(swt_cpu.shape) != (E, N):
                raise ValueError(f"row_swt must have shape ({E}, {N}), got {tuple(swt_cpu.shape)}")
            if not bool(torch.isfinite(swt_cpu).all().item()):
                raise ValueError("row_swt must contain only finite float32 values")
            if bool((swt_cpu < 0.0).any().item()):
                raise ValueError("row_swt must be non-negative")

        wq_cpu = torch.empty((E, N, K), dtype=torch.float32, device="cpu")
        words_cpu = torch.empty((E, N // 32, K // 8, 4 * int(rate_x2)), dtype=torch.int32, device="cpu")
        closed, fb = self._dispatch_matrix(
            w_cpu.data_ptr(),
            l_cpu.data_ptr() if l_cpu is not None else 0,
            shared_L,
            lut_cpu.data_ptr(),
            cb_id,
            E,
            N,
            K,
            rate_x2,
            warm_steps,
            wq_cpu.data_ptr(),
            words_cpu.data_ptr(),
            collect_stats,
            row_swt_ptr=swt_cpu.data_ptr() if swt_cpu is not None else 0,
        )
        if orig_dev.type != "cpu":
            return wq_cpu.to(orig_dev), words_cpu.to(orig_dev), closed, fb
        return wq_cpu, words_cpu, closed, fb

    def pack_su_device(self, d_su_f32: Any) -> Any:
        """Pack FP32 +/-1.0 Rademacher signs `[..., K]` -> `[..., K//32]` int32 (raw U32 bits) on Metal GPU."""
        import torch

        self._require_open()
        if d_su_f32.dtype != torch.float32:
            raise ValueError(f"d_su_f32 must be float32, got {d_su_f32.dtype}")
        orig_dev = d_su_f32.device
        K = int(d_su_f32.shape[-1])
        if K % 32 != 0:
            raise ValueError(f"K={K} must be multiple of 32")
        su_cpu = d_su_f32.detach().to(device="cpu", dtype=torch.float32).contiguous()
        n_rows = int(su_cpu.numel() // K)
        out_cpu = torch.empty([*su_cpu.shape[:-1], K // 32], dtype=torch.int32, device="cpu")
        self._dispatch_pack_su(su_cpu.data_ptr(), out_cpu.data_ptr(), n_rows, K)
        if orig_dev.type != "cpu":
            return out_cpu.to(orig_dev)
        return out_cpu


__all__ = [
    "MetalToolchainError",
    "UtqMetalEncoder",
    "ensure_libutq_metal_enc",
    "get_metal_encoder_source_tag",
    "is_apple_silicon_macos",
    "is_metal_encoder_available",
]
