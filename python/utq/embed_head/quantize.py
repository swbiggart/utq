# SPDX-License-Identifier: Apache-2.0
"""Row-chunked 2D matrix quantization wrapper for `utq.embed_head` (delegates to `utq.encode.math_ops`)."""
from __future__ import annotations

from typing import Any

from .plan import DEFAULT_ROW_CHUNK


def _quantize_2d_row_chunked(
    enc: Any,
    W: Any,
    H: Any | None,
    su_f32: Any,
    *,
    rate_x2: int,
    cb_id: int,
    damp: float,
    block_ldl: int,
    warm_steps: int,
    row_chunk: int = DEFAULT_ROW_CHUNK,
    row_swt: Any | None = None,
) -> Any:
    """Quantize a 2D `[V, D]` matrix in 32-row-aligned chunks (bit-exact with `quantize_weight_utq`)."""
    from ..encode.math_ops import quantize_weight_utq

    if W.ndim != 2:
        raise ValueError(f"Expected 2D [V, D] weight matrix, got {tuple(W.shape)}")
    if row_chunk <= 0 or (row_chunk % 32) != 0:
        raise ValueError(f"row_chunk must be a positive multiple of 32, got {row_chunk}")
    kwargs: dict[str, Any] = {"row_chunk": row_chunk}
    if row_swt is not None:
        kwargs["row_swt"] = row_swt
    return quantize_weight_utq(
        enc=enc,
        W=W,
        H=H,
        su_f32=su_f32,
        rate_x2=rate_x2,
        cb_id=cb_id,
        damp=damp,
        block_ldl=block_ldl,
        shared_H=True,
        chunk_experts=1,
        warm_steps=warm_steps,
        return_wq=False,
        **kwargs,
    )


quantize_aux_matrix = _quantize_2d_row_chunked
