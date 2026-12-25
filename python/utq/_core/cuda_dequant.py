# SPDX-License-Identifier: Apache-2.0
"""Optional native CUDA canonical-trellis -> unrotated BF16 dequantization binding."""
from __future__ import annotations

import threading
from typing import Any, Sequence

_RT_LOCK = threading.Lock()
_RT_CACHE: dict[int, Any] = {}


def _valid_pair(cb_id: int, rate_x2: int) -> bool:
    return (cb_id == 0 and 2 <= rate_x2 <= 7) or (cb_id in (1, 2) and 8 <= rate_x2 <= 12)


def _get_cuda_rt(device_id: int) -> Any | None:
    with _RT_LOCK:
        if device_id in _RT_CACHE:
            return _RT_CACHE[device_id]
        try:
            from .cuda_ops import UtqCudaRuntime, ensure_libutq_cuda_runtime

            so_path = ensure_libutq_cuda_runtime(device_id=device_id, auto_build=True)
            rt = UtqCudaRuntime(device_id=device_id, so_path=so_path)
            if not hasattr(rt._lib, "utq_cuda_dequant_trellis_to_bf16"):
                rt.close()
                _RT_CACHE[device_id] = None
                return None
            _RT_CACHE[device_id] = rt
            return rt
        except Exception:
            _RT_CACHE[device_id] = None
            return None


def utq_dequant_trellis_to_bf16(
    trellis_u32: Any,
    s_row_base: Any,
    su_u32: Any,
    cb_id: int,
    orig_shape: Sequence[int] | None = None,
    *,
    device: Any = None,
    out_dtype: Any = None,
    fallback_fn: Any = None,
) -> Any:
    """Dequantize canonical 3D `utq.v1` trellis weights to unrotated BF16 via CUDA.

    Calls `fallback_fn` when ineligible (CPU, non-BF16, missing native library, or non-3D),
    or returns `None` if `fallback_fn` is omitted. Raises `ValueError` on invalid `(cb_id, rate_x2)`.
    """
    import torch

    target_dev = trellis_u32.device if device is None else torch.device(device)
    cb = int(cb_id)
    is_3d_aligned = (
        getattr(trellis_u32, "ndim", 0) == 3
        and int(trellis_u32.shape[2]) % 4 == 0
    )
    if is_3d_aligned and not _valid_pair(cb, int(trellis_u32.shape[2]) // 4):
        raise ValueError(
            f"Invalid (cb_id={cb}, rate_x2={int(trellis_u32.shape[2]) // 4}) pairing"
        )
    u32_dtypes = (torch.int32, getattr(torch, "uint32", torch.int32))
    can_use_cuda = (
        target_dev.type == "cuda"
        and out_dtype is torch.bfloat16
        and torch.cuda.is_available()
        and is_3d_aligned
        and getattr(trellis_u32, "dtype", None) in u32_dtypes
        and getattr(su_u32, "dtype", None) in u32_dtypes
        and getattr(s_row_base, "ndim", 0) == 1
        and getattr(su_u32, "ndim", 0) == 1
    )
    if can_use_cuda:
        rx2 = int(trellis_u32.shape[2]) // 4
        pad_n = int(trellis_u32.shape[0]) * 32
        pad_k = int(trellis_u32.shape[1]) * 8
        orig_n, orig_k = (int(orig_shape[0]), int(orig_shape[1])) if orig_shape is not None else (pad_n, pad_k)
        if (
            pad_n >= 32
            and pad_k >= 128
            and pad_k % 128 == 0
            and 1 <= orig_n <= pad_n
            and 1 <= orig_k <= pad_k
            and int(s_row_base.shape[0]) == pad_n
            and int(su_u32.shape[0]) == pad_k // 32
        ):
            dev_id = int(torch.cuda.current_device()) if target_dev.index is None else int(target_dev.index)
            eff_dev = torch.device("cuda", dev_id)
            rt = _get_cuda_rt(dev_id)
            if rt is not None:
                tw_d = trellis_u32.to(device=eff_dev).contiguous()
                sr_d = s_row_base.to(device=eff_dev, dtype=torch.float32).contiguous()
                su_d = su_u32.to(device=eff_dev).contiguous()
                out = torch.empty((orig_n, orig_k), dtype=torch.bfloat16, device=eff_dev)
                st_ptr = int(torch.cuda.current_stream(eff_dev).cuda_stream)
                rc = int(rt._lib.utq_cuda_dequant_trellis_to_bf16(
                    rt._ctx, st_ptr, int(tw_d.data_ptr()), int(sr_d.data_ptr()), int(su_d.data_ptr()),
                    cb, rx2, pad_n, pad_k, orig_n, orig_k, int(out.data_ptr()),
                ))
                if rc != 0:
                    raise RuntimeError(f"utq_cuda_dequant_trellis_to_bf16 failed rc={rc}")
                return out

    if fallback_fn is not None:
        return fallback_fn(
            trellis_u32, s_row_base, su_u32, cb,
            list(orig_shape) if orig_shape is not None else None,
            device=target_dev, out_dtype=out_dtype,
        )
    return None


__all__ = ["utq_dequant_trellis_to_bf16"]
