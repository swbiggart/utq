# SPDX-License-Identifier: Apache-2.0
"""Internal rate validation and deterministic execution helpers for `utq.encode`."""
from __future__ import annotations

import contextlib
from typing import Any, Iterator

from .._core import enc_common as _enc_common
from ..pack import DEFAULT_CB_SCALE, default_codebook_for_bpw_x2

DEFAULT_RATE_X2_2_CB_SCALE: float = 0.90


def validate_encoder_rate_cb(
    cb_id: int,
    rate_x2: int,
    lut_shape: tuple[int, ...] | None = None,
) -> None:
    """Validate `(cb_id, rate_x2)` (including additive `rate_x2=2` with `cb_id=0` only) and optional LUT shape."""
    cid = int(cb_id)
    rx2 = int(rate_x2)
    if rx2 == 2:
        if cid != 0:
            raise ValueError(f"Invalid (cb_id={cid}, rate_x2={rx2}) pair for utq.v1 (rate_x2=2 requires cb_id=0)")
        if lut_shape is not None and (len(lut_shape) != 1 or lut_shape[0] != 64):
            raise ValueError(f"lut_pos must be 1D of length 64 for cb_id=0, got shape {lut_shape}")
        return
    if lut_shape is not None:
        _enc_common.validate_cb_rate_lut(cid, rx2, lut_shape)
        return
    if rx2 >= 13 and cid == 0:
        raise ValueError("High precision requires cb_id=1 or 2")
    if cid not in (0, 1, 2):
        raise ValueError(f"Invalid cb_id={cid}; expected 0, 1, or 2")
    if rx2 < 2 or rx2 > 16:
        raise ValueError(f"Invalid rate_x2={rx2}; expected 2..16")


def resolve_encoder_cb_and_scale(
    rate_x2: int,
    cb_id: int | None,
    cb_scale: float | None,
) -> tuple[int, float]:
    """Resolve `(cb_id, cb_scale)` for `rate_x2 in 2..16`, enforcing `cb_id == 0` at `rate_x2 == 2`."""
    rx2 = int(rate_x2)
    if rx2 == 2:
        cid = 0 if cb_id is None else int(cb_id)
        if cid != 0:
            raise ValueError(f"Invalid (cb_id={cid}, rate_x2=2) pair for utq.v1 (rate_x2=2 requires cb_id=0)")
        sc = float(DEFAULT_CB_SCALE.get(2, DEFAULT_RATE_X2_2_CB_SCALE)) if cb_scale is None else float(cb_scale)
        return cid, sc
    cid = default_codebook_for_bpw_x2(rx2) if cb_id is None else int(cb_id)
    sc = float(DEFAULT_CB_SCALE[rx2]) if cb_scale is None else float(cb_scale)
    return cid, sc


@contextlib.contextmanager
def deterministic_encode_context(enabled: bool = True) -> Iterator[None]:
    """Enable deterministic PyTorch algorithms and disable TF32 within scope, restoring prior state on exit."""
    if not enabled:
        yield
        return
    import torch

    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()

    has_cuda_matmul = hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
    prev_cuda_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if has_cuda_matmul else None

    has_cudnn = hasattr(torch.backends, "cudnn")
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if (has_cudnn and hasattr(torch.backends.cudnn, "allow_tf32")) else None
    prev_cudnn_det = bool(torch.backends.cudnn.deterministic) if (has_cudnn and hasattr(torch.backends.cudnn, "deterministic")) else None
    prev_cudnn_bench = bool(torch.backends.cudnn.benchmark) if (has_cudnn and hasattr(torch.backends.cudnn, "benchmark")) else None

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if has_cuda_matmul:
            torch.backends.cuda.matmul.allow_tf32 = False
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = False
        if prev_cudnn_det is not None:
            torch.backends.cudnn.deterministic = True
        if prev_cudnn_bench is not None:
            torch.backends.cudnn.benchmark = False
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        if prev_cuda_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_cuda_tf32
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if prev_cudnn_det is not None:
            torch.backends.cudnn.deterministic = prev_cudnn_det
        if prev_cudnn_bench is not None:
            torch.backends.cudnn.benchmark = prev_cudnn_bench


def fixed_order_sum(tensor: Any, dim: int | None = None, keepdim: bool = False) -> Any:
    """Compute a fixed-order FP64 reduction on CPU, returning a float (if `dim is None`) or tensor on `tensor.device`."""
    import torch

    cpu64 = tensor.detach().to(device="cpu", dtype=torch.float64)
    if dim is None:
        return float(cpu64.sum().item())
    out = cpu64.sum(dim=dim, keepdim=keepdim)
    return out.to(device=tensor.device, dtype=tensor.dtype)


def fixed_order_mean(tensor: Any, dim: int, keepdim: bool = False) -> Any:
    """Compute a fixed-order FP64 mean reduction on CPU along `dim`, returning on `(tensor.device, tensor.dtype)`."""
    import torch

    cpu64 = tensor.detach().to(device="cpu", dtype=torch.float64)
    out = cpu64.sum(dim=dim, keepdim=keepdim) / float(max(int(cpu64.shape[dim]), 1))
    return out.to(device=tensor.device, dtype=tensor.dtype)


__all__ = [
    "DEFAULT_RATE_X2_2_CB_SCALE",
    "deterministic_encode_context",
    "fixed_order_mean",
    "fixed_order_sum",
    "resolve_encoder_cb_and_scale",
    "validate_encoder_rate_cb",
]
