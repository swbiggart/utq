# SPDX-License-Identifier: Apache-2.0
"""Pure arithmetic, bpw parsing, byte-footprint, and TP-slicing geometry helpers (stdlib-only)."""
from __future__ import annotations

from typing import Sequence

GIB = 1024 ** 3

BPW_STR_TO_RX2: dict[str, int] = {
    "1": 2, "1.0": 2, "1.00": 2,
    "1.5": 3, "1.50": 3,
    "2": 4, "2.0": 4, "2.00": 4,
    "2.5": 5, "2.50": 5,
    "3": 6, "3.0": 6, "3.00": 6,
    "3.5": 7, "3.50": 7,
    "4": 8, "4.0": 8, "4.00": 8,
    "4.5": 9, "4.50": 9,
    "5": 10, "5.0": 10, "5.00": 10,
    "5.5": 11, "5.50": 11,
    "6": 12, "6.0": 12, "6.00": 12,
    "6.5": 13, "6.50": 13,
    "7": 14, "7.0": 14, "7.00": 14,
    "7.5": 15, "7.50": 15,
    "8": 16, "8.0": 16, "8.00": 16,
}


def pad_up(x: int, align: int) -> int:
    """Round non-negative integer `x` up to the nearest multiple of `align`."""
    return ((x + align - 1) // align) * align


def bpw_to_bpw_x2(val: str | float) -> int:
    """Convert an exact half-bit bpw (`1.0..8.0`) into integer `bpw_x2` (`2..16`)."""
    if isinstance(val, str):
        s = val.strip()
        if s in BPW_STR_TO_RX2:
            return BPW_STR_TO_RX2[s]
        try:
            f = float(s)
        except ValueError as exc:
            raise ValueError(f"Invalid bpw {val!r}; expected half-bit rate in 1.0..8.0") from exc
    else:
        f = float(val)
    rx2 = int(round(f * 2.0))
    if abs(f * 2.0 - rx2) > 1e-6 or rx2 < 2 or rx2 > 16:
        raise ValueError(f"Invalid bpw {val!r}; expected exact half-bit rate in 1.0..8.0")
    return rx2


def trellis_bytes(e_dim: int, n: int, k: int, rate_x2: int) -> int:
    """Exact byte footprint of a `utq.v1` trellis tensor for `(E, N, K)` at `rate_x2`."""
    pad_n = pad_up(n, 32)
    pad_k = pad_up(k, 128)
    return e_dim * (pad_n // 32) * (pad_k // 8) * (4 * rate_x2) * 4


def step_bytes(e_dim: int, n: int, k: int) -> int:
    """Exact byte delta per +0.5 bpw (+1 `rate_x2`) increment."""
    pad_n = pad_up(n, 32)
    pad_k = pad_up(k, 128)
    return e_dim * (pad_n // 32) * (pad_k // 8) * 16


def srow_bytes(e_dim: int, n: int) -> int:
    """Exact byte footprint of FP32 `s_row` tensor."""
    return e_dim * pad_up(n, 32) * 4


def su_bytes(k: int) -> int:
    """Exact byte footprint of packed 1-bit U32 `s_u` vector."""
    return (pad_up(k, 128) // 32) * 4


def dense_orig_dims(
    trellis_shape: Sequence[int],
    orig_shape: Sequence[int] | None = None,
) -> tuple[int, int]:
    """Return `(orig_N, orig_K)` for a 3D dense/embedding trellis tensor `[n_rt, n_cb, nwords]`."""
    if len(trellis_shape) != 3:
        raise ValueError(f"Expected 3D trellis shape for dense tensor, got {list(trellis_shape)}")
    pad_n = int(trellis_shape[0]) * 32
    pad_k = int(trellis_shape[1]) * 8
    if orig_shape is None:
        return pad_n, pad_k
    if len(orig_shape) != 2:
        raise ValueError(f"Expected 2D orig_shape for dense tensor, got {list(orig_shape)}")
    return int(orig_shape[0]), int(orig_shape[1])


def moe_orig_dims(
    trellis_shape: Sequence[int],
    orig_shape: Sequence[int] | None = None,
) -> tuple[int, int, int]:
    """Return `(E, orig_N, orig_K)` for a 4D MoE trellis tensor `[E, n_rt, n_cb, nwords]`."""
    if len(trellis_shape) != 4:
        raise ValueError(f"Expected 4D trellis shape for MoE tensor, got {list(trellis_shape)}")
    e_dim = int(trellis_shape[0])
    pad_n = int(trellis_shape[1]) * 32
    pad_k = int(trellis_shape[2]) * 8
    if orig_shape is None:
        return e_dim, pad_n, pad_k
    if len(orig_shape) != 3:
        raise ValueError(f"Expected 3D orig_shape for MoE tensor, got {list(orig_shape)}")
    return int(orig_shape[0]), int(orig_shape[1]), int(orig_shape[2])


def validate_tp_slice_bounds(
    dim_size: int,
    tp_size: int,
    tp_rank: int,
    *,
    align: int,
    ctx: str,
) -> tuple[int, int]:
    """Validate even tile-aligned TP partitioning of `dim_size` across `tp_size` ranks.

    Returns `(start, local_size)` for `tp_rank`.
    """
    if tp_size < 1:
        raise ValueError(f"{ctx}: tp_size={tp_size} must be >= 1")
    if tp_rank < 0 or tp_rank >= tp_size:
        raise ValueError(f"{ctx}: tp_rank={tp_rank} out of range [0, {tp_size})")
    if dim_size <= 0 or (dim_size % tp_size) != 0:
        raise ValueError(f"{ctx}: dim={dim_size} not divisible by tp_size={tp_size}")
    local_size = dim_size // tp_size
    if (local_size % align) != 0:
        raise ValueError(
            f"{ctx}: per-rank shard dim={local_size} (dim={dim_size} / tp={tp_size}) "
            f"is not aligned to {align}"
        )
    return tp_rank * local_size, local_size


def tp_slices(
    n: int,
    k: int,
    tp_size: int,
    tp_rank: int,
    *,
    axis: str = "col",
    ctx: str = "utq_tp",
) -> tuple[int, int]:
    """Validate tile-aligned dense/MoE TP slice along `col` (N, align 32) or `row` (K, align 128)."""
    if axis == "col":
        return validate_tp_slice_bounds(n, tp_size, tp_rank, align=32, ctx=f"{ctx}[col]")
    if axis == "row":
        return validate_tp_slice_bounds(k, tp_size, tp_rank, align=128, ctx=f"{ctx}[row]")
    raise ValueError(f"{ctx}: unsupported TP axis {axis!r} (expected 'col' or 'row')")


__all__ = [
    "BPW_STR_TO_RX2",
    "GIB",
    "bpw_to_bpw_x2",
    "dense_orig_dims",
    "moe_orig_dims",
    "pad_up",
    "srow_bytes",
    "step_bytes",
    "su_bytes",
    "tp_slices",
    "trellis_bytes",
    "validate_tp_slice_bounds",
]
