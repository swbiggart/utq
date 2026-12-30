# SPDX-License-Identifier: Apache-2.0
"""Opt-in / gated FP8 E4M3 prefill wiring over frozen `libutq_cuda_runtime.so` ABI symbols.

Top-level imports stay strictly stdlib + `utq._core.env`; `torch` is imported lazily inside
forward helpers so `import utq._core` stays zero-dependency.
"""
from __future__ import annotations

import ctypes
import logging
import os
import pathlib
from typing import Any, Callable, Sequence

from .env import env_bool, env_str

_LOG = logging.getLogger(__name__)

UTQ_CUDA_DENSE_PREFILL_BF16 = 1
UTQ_CUDA_DENSE_PREFILL_FP8 = 4
UTQ_CUDA_MOE_PREFILL_INT8 = 1
UTQ_CUDA_MOE_PREFILL_BF16 = 2
UTQ_CUDA_MOE_PREFILL_FP8 = 4

# Gate flags: stay False until live RTX PRO 6000 testing confirms faster prefill and <= +0.001 nats KL.
VLLM_MOE_FP8_DEFAULT = False
VLLM_DENSE_FP8_DEFAULT = False


class UtqDenseSliceSpec(ctypes.Structure):
    """Exact ABI mirror of `struct UtqDenseSliceSpec` in `kernels/cuda/utq_cuda_runtime.h`."""

    _fields_ = [
        ("proj_name", ctypes.c_char_p),
        ("row_lo", ctypes.c_uint32),
        ("row_len", ctypes.c_uint32),
        ("col_lo", ctypes.c_uint32),
        ("col_len", ctypes.c_uint32),
    ]


def is_deterministic_batch_active() -> bool:
    """Return True when batch-invariant / deterministic serving flags disallow FP8 prefill."""
    return bool(
        env_bool("UTQ_VLLM_DETERMINISTIC_BATCH", default=False, strict=True)
        or env_bool("VLLM_BATCH_INVARIANT", default=False, strict=True)
    )


def resolve_moe_prefill_mode(*, vllm_serving: bool = False) -> int:
    """Resolve `UTQ_MOE_PREFILL_MODE` (`bf16`, `int8`, `fp8`, or `auto`; default `bf16` outside gated vLLM)."""
    raw = env_str("UTQ_MOE_PREFILL_MODE")
    if raw is None or raw.lower() == "auto":
        if vllm_serving and VLLM_MOE_FP8_DEFAULT and not is_deterministic_batch_active():
            return UTQ_CUDA_MOE_PREFILL_FP8
        return UTQ_CUDA_MOE_PREFILL_BF16
    low = raw.lower()
    if low == "bf16":
        return UTQ_CUDA_MOE_PREFILL_BF16
    if low == "int8":
        return UTQ_CUDA_MOE_PREFILL_INT8
    if low == "fp8":
        return UTQ_CUDA_MOE_PREFILL_BF16 if is_deterministic_batch_active() else UTQ_CUDA_MOE_PREFILL_FP8
    raise ValueError(f"Invalid UTQ_MOE_PREFILL_MODE={raw!r} (expected 'bf16', 'int8', 'fp8', or 'auto')")


def resolve_dense_prefill_mode(*, vllm_serving: bool = False) -> int:
    """Resolve `UTQ_DENSE_PREFILL_MODE` (`bf16`, `fp8`, or `auto`; respects `UTQ_CUDA_DENSE_FP8=0`)."""
    dense_fp8_disabled = env_str("UTQ_CUDA_DENSE_FP8") == "0"
    raw = env_str("UTQ_DENSE_PREFILL_MODE")
    if raw is None or raw.lower() == "auto":
        if (
            vllm_serving
            and VLLM_DENSE_FP8_DEFAULT
            and not dense_fp8_disabled
            and not is_deterministic_batch_active()
        ):
            return UTQ_CUDA_DENSE_PREFILL_FP8
        return UTQ_CUDA_DENSE_PREFILL_BF16
    low = raw.lower()
    if low == "bf16":
        return UTQ_CUDA_DENSE_PREFILL_BF16
    if low == "fp8":
        return UTQ_CUDA_DENSE_PREFILL_BF16 if (dense_fp8_disabled or is_deterministic_batch_active()) else UTQ_CUDA_DENSE_PREFILL_FP8
    raise ValueError(f"Invalid UTQ_DENSE_PREFILL_MODE={raw!r} (expected 'bf16', 'fp8', or 'auto')")


def load_dense_proj_fp8_via_slices(
    rt: Any, shard_path: str | pathlib.Path, proj_prefix: str
) -> tuple[int, tuple[int, int, int, int]]:
    """Load one dense projection via `utq_cuda_load_dense_bundle_slices` to initialize FP8 `DenseScratch`."""
    specs = (UtqDenseSliceSpec * 1)(UtqDenseSliceSpec(proj_prefix.encode("utf-8"), 0, 0, 0, 0))
    out_h = (ctypes.c_int * 1)(-1)
    err = ctypes.create_string_buffer(512)
    rc = int(rt._lib.utq_cuda_load_dense_bundle_slices(
        rt._ctx, os.fsencode(str(shard_path)), ctypes.byref(specs), 1, out_h, err, ctypes.sizeof(err)
    ))
    if rc != 1 or int(out_h[0]) < 0:
        msg = err.value.decode("utf-8", "replace")
        raise RuntimeError(
            f"utq_cuda_load_dense_bundle_slices({shard_path}, {proj_prefix!r}) failed rc={rc} h={out_h[0]}: {msg}"
        )
    h = int(out_h[0])
    n, k, on, ok = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
    drc = int(rt._lib.utq_cuda_dense_dims(
        rt._ctx, h, ctypes.byref(n), ctypes.byref(k), ctypes.byref(on), ctypes.byref(ok)
    ))
    rt._chk(drc, f"utq_cuda_dense_dims(handle={h})")
    rt._fp8_dense_handles.add(h)
    return h, (int(n.value), int(k.value), int(on.value), int(ok.value))


def dense_linear_dev_call(
    rt: Any, stream_ptr: int, proj_handle: int, d_x_bf16: int, x_ld: int, d_y: int,
    y_ld: int, y_col: int, y_is_f32: int, m: int, orig_k: int, orig_n: int, prefill_mode: int,
) -> None:
    rc = int(rt._lib.utq_cuda_dense_linear_dev(
        rt._ctx, stream_ptr, int(proj_handle), d_x_bf16, int(x_ld), d_y,
        int(y_ld), int(y_col), int(y_is_f32), int(m), int(orig_k), int(orig_n), int(prefill_mode),
    ))
    rt._chk(rc, f"utq_cuda_dense_linear_dev(handle={proj_handle}, mode={prefill_mode})")


def warm_decode_scratch_call(rt: Any, max_tokens: int, topk: int, pad_h: int, pad_i: int) -> None:
    rc = int(rt._lib.utq_cuda_warm_decode_scratch(
        rt._ctx, int(max_tokens), int(topk), int(pad_h), int(pad_i)
    ))
    rt._chk(rc, f"utq_cuda_warm_decode_scratch(H={pad_h}, I={pad_i})")
    rt._fp8_moe_warmed = True


def run_dense_prefill_fp8_linear(
    rt: Any, stream_ptr: int, x_2d: Any, proj_handles: Sequence[int], col_offsets: Sequence[int],
    orig_outs: Sequence[int], padded_in: int, expected_out: int,
) -> Any:
    """Execute cuBLASLt FP8 E4M3 dense prefill (`m > 64`, eager only) via `utq_cuda_dense_linear_dev`."""
    import torch

    from .cuda_binders import _pad_bf16_2d

    m = int(x_2d.shape[0])
    x_bf16 = _pad_bf16_2d(x_2d, padded_in)
    y_bf16 = torch.empty((m, expected_out), dtype=torch.bfloat16, device=x_2d.device)
    total_written = int(col_offsets[-1]) + int(orig_outs[-1])
    if total_written < expected_out:
        y_bf16[:, total_written:].zero_()
    x_ptr, y_ptr = int(x_bf16.data_ptr()), int(y_bf16.data_ptr())
    for h, col_off, orig_n in zip(proj_handles, col_offsets, orig_outs):
        rt.dense_linear_dev(
            stream_ptr, int(h), x_ptr, padded_in, y_ptr, expected_out,
            int(col_off), 0, m, padded_in, int(orig_n), UTQ_CUDA_DENSE_PREFILL_FP8,
        )
    return y_bf16 if x_2d.dtype == torch.bfloat16 else y_bf16.to(dtype=x_2d.dtype)


def is_cuda_stream_capturing(torch_mod: Any) -> bool:
    """Return True if the active CUDA stream is capturing (False on CPU-only dummy builds)."""
    if not hasattr(torch_mod.cuda, "is_current_stream_capturing"):
        return False
    try:
        return bool(torch_mod.cuda.is_current_stream_capturing())
    except RuntimeError as exc:
        if "dummy base class" in str(exc):
            return False
        raise


def dispatch_dense_fused_prefill(
    rt: Any, stream_ptr: int, x_2d: Any, proj_handles: Sequence[int], col_offsets: Sequence[int],
    orig_outs: Sequence[int], padded_in: int, expected_out: int, prefill_threshold: int,
    *, dense_prefill_mode_fn: Callable[[], int] | None = None,
) -> Any | None:
    """Return FP8 dense prefill output when eligible (`m > 64`, eager, SM89+-ready), else `None`."""
    import torch

    m = int(x_2d.shape[0])
    if m <= 64 or m < int(prefill_threshold) or dense_prefill_mode_fn is None:
        return None
    if int(dense_prefill_mode_fn()) != UTQ_CUDA_DENSE_PREFILL_FP8:
        return None
    if is_cuda_stream_capturing(torch):
        return None
    blocked = getattr(rt, "_dense_fp8_blocked_streams", None)
    if blocked is not None and int(stream_ptr) in blocked:
        return None
    if not getattr(rt, "has_dense_fp8_ready", lambda _h: False)(proj_handles):
        return None
    try:
        return run_dense_prefill_fp8_linear(
            rt, stream_ptr, x_2d, proj_handles, col_offsets, orig_outs, padded_in, expected_out
        )
    except RuntimeError as exc:
        if blocked is not None:
            blocked.add(int(stream_ptr))
        _LOG.warning(
            "Dense FP8 prefill failed on stream 0x%x (%s); disabling dense FP8 on this stream and falling back to BF16.",
            int(stream_ptr), exc,
        )
        return None


def effective_moe_prefill_mode(
    prefill_mode: int, *, clamp_prefill_mode: bool, rt: Any, is_capturing: bool
) -> int:
    """Validate MoE prefill mode (allowing `4` FP8) and fall back to BF16 on un-warmed Graph capture."""
    mode = int(prefill_mode)
    eff = (mode if mode in (1, 2, 4) else 2) if clamp_prefill_mode else mode
    if eff == UTQ_CUDA_MOE_PREFILL_FP8 and is_capturing and not getattr(rt, "_fp8_moe_warmed", False):
        return UTQ_CUDA_MOE_PREFILL_BF16
    return eff


__all__ = [
    "UTQ_CUDA_DENSE_PREFILL_BF16", "UTQ_CUDA_DENSE_PREFILL_FP8", "UTQ_CUDA_MOE_PREFILL_BF16",
    "UTQ_CUDA_MOE_PREFILL_FP8", "UTQ_CUDA_MOE_PREFILL_INT8", "UtqDenseSliceSpec",
    "VLLM_DENSE_FP8_DEFAULT", "VLLM_MOE_FP8_DEFAULT", "dense_linear_dev_call",
    "dispatch_dense_fused_prefill", "effective_moe_prefill_mode", "is_cuda_stream_capturing",
    "is_deterministic_batch_active", "load_dense_proj_fp8_via_slices", "resolve_dense_prefill_mode", "resolve_moe_prefill_mode",
    "run_dense_prefill_fp8_linear", "warm_decode_scratch_call",
]
