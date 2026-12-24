# SPDX-License-Identifier: Apache-2.0
"""NumPy helpers for `int8_gs64` auxiliary passthrough quantization."""
from __future__ import annotations

from typing import Any

from ..pack.constants import UTQ_AUX_GROUP_SIZE


def quantize_int8_gs64_np(w_f32: Any) -> tuple[bytes, bytes, list[int], list[int]]:
    """Quantize float32 `[..., K]` (`K % 64 == 0`) to symmetric `I8` (IEEE ties-to-even) + `F16` scales."""
    import numpy as np

    arr = np.asarray(w_f32, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[-1] < UTQ_AUX_GROUP_SIZE or (arr.shape[-1] % UTQ_AUX_GROUP_SIZE) != 0:
        raise ValueError(f"int8_gs64 requires rank>=2 and K%64==0, got shape={arr.shape}")
    lead, k = arr.shape[:-1], arr.shape[-1]
    grp = arr.reshape(*lead, k // UTQ_AUX_GROUP_SIZE, UTQ_AUX_GROUP_SIZE)
    scales_f16 = (np.max(np.abs(grp), axis=-1) / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)[..., None]
    safe_s = np.where(scales_f32 > 0.0, scales_f32, np.float32(1.0))
    q = np.clip(np.rint(np.where(scales_f32 > 0.0, grp / safe_s, np.float32(0.0))), -127.0, 127.0).astype(np.int8).reshape(*lead, k)
    return (
        np.ascontiguousarray(q).tobytes(),
        np.ascontiguousarray(scales_f16, dtype="<f2").tobytes(),
        list(q.shape),
        list(scales_f16.shape),
    )


def dequantize_int8_gs64_np(q_i8: Any, scales_f16: Any) -> Any:
    """Dequantize `int8_gs64` `[..., K]` + `[..., K // 64]` to float32."""
    import numpy as np

    q = np.asarray(q_i8, dtype=np.float32)
    s = np.asarray(scales_f16, dtype=np.float32)
    return (q.reshape(*q.shape[:-1], s.shape[-1], UTQ_AUX_GROUP_SIZE) * s[..., None]).reshape(q.shape)


__all__ = ["dequantize_int8_gs64_np", "quantize_int8_gs64_np"]
