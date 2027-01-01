# SPDX-License-Identifier: Apache-2.0
"""PyTorch dequantization helpers for additive passthrough formats."""
from __future__ import annotations

from typing import Any

from ..pack.constants import NF4_LUT_F32, UTQ_AUX_GROUP_SIZE


def _ple_decoder(int8: bool, nf4: bool, overlay: bool) -> Any:
    if nf4 and int8:
        raise ValueError("Competing NF4 and INT8 PLE features")
    if (nf4 or int8) and overlay:
        raise ValueError("Quantized PLE is unsupported in overlay mode")
    if int8:
        return _dequantize_int8_gs64_tensor
    return _dequantize_nf4_gs64_tensor if nf4 else None


def _check_ple_dtype(key: str, dtype: Any, decoder: Any) -> None:
    import torch

    if dtype == torch.int8 and decoder is not _dequantize_int8_gs64_tensor:
        raise ValueError(f"Undeclared I8 PLE tensor {key!r} without int8_ple_gs64 in required_features")
    if dtype == torch.uint8 and decoder is not _dequantize_nf4_gs64_tensor:
        raise ValueError(f"Undeclared U8 PLE tensor {key!r} without nf4_ple_gs64 in required_features")


def _dequantize_int8_gs64_tensor(
    weight: Any, scale: Any | None, *, out_dtype: Any, weight_name: str = ""
) -> Any:
    """Dequantize a group-64 symmetric `int8` passthrough tensor with `F16` `.weight_scale`."""
    import torch

    if weight.dtype != torch.int8:
        raise ValueError(
            f"int8_gs64 weight {weight_name or '<unnamed>'!r} requires torch.int8, got {weight.dtype}"
        )
    if scale is None:
        raise ValueError(
            f"int8_gs64 passthrough weight {weight_name or '<unnamed>'!r} (shape={tuple(weight.shape)}) "
            "is missing its companion .weight_scale tensor."
        )
    if scale.dtype != torch.float16:
        raise ValueError(
            f"int8_gs64 scale for {weight_name or '<unnamed>'!r} requires torch.float16, got {scale.dtype}"
        )
    if weight.ndim != 2 or int(weight.shape[-1]) < UTQ_AUX_GROUP_SIZE or (int(weight.shape[-1]) % UTQ_AUX_GROUP_SIZE) != 0:
        raise ValueError(
            f"int8_gs64 weight {weight_name or '<unnamed>'!r} requires 2D [N, K] with K%64==0, got {tuple(weight.shape)}"
        )
    exp_sc = (int(weight.shape[0]), int(weight.shape[1]) // UTQ_AUX_GROUP_SIZE)
    if tuple(int(d) for d in scale.shape) != exp_sc:
        raise ValueError(
            f"int8_gs64 scale shape {tuple(scale.shape)} != expected {exp_sc} for {weight_name or '<unnamed>'!r}"
        )
    wf = weight.to(dtype=torch.float32).reshape(exp_sc[0], exp_sc[1], UTQ_AUX_GROUP_SIZE)
    sf = scale.to(dtype=torch.float32).unsqueeze(-1)
    return (wf * sf).reshape(int(weight.shape[0]), int(weight.shape[1])).to(dtype=out_dtype)


def _dequantize_nf4_gs64_tensor(
    packed_u8: Any, scale: Any | None, *, out_dtype: Any, weight_name: str = ""
) -> Any:
    """Dequantize a low-nibble-first `U8` NF4 group-64 tensor `[..., K//2]` with `F16` `.weight_scale`."""
    import torch

    if packed_u8.dtype != torch.uint8:
        raise ValueError(
            f"nf4_gs64 weight {weight_name or '<unnamed>'!r} requires torch.uint8, got {packed_u8.dtype}"
        )
    if scale is None:
        raise ValueError(
            f"nf4_gs64 passthrough weight {weight_name or '<unnamed>'!r} (shape={tuple(packed_u8.shape)}) "
            "is missing its companion .weight_scale tensor."
        )
    if scale.dtype != torch.float16:
        raise ValueError(
            f"nf4_gs64 scale for {weight_name or '<unnamed>'!r} requires torch.float16, got {scale.dtype}"
        )
    if packed_u8.ndim not in (2, 3) or int(packed_u8.shape[-1]) < 32 or (int(packed_u8.shape[-1]) % 32) != 0:
        raise ValueError(
            f"nf4_gs64 weight {weight_name or '<unnamed>'!r} requires 2D/3D U8 [..., K//2] with K%64==0, "
            f"got {tuple(packed_u8.shape)}"
        )
    lead = tuple(int(d) for d in packed_u8.shape[:-1])
    packed_k = int(packed_u8.shape[-1])
    k = packed_k * 2
    ng = k // UTQ_AUX_GROUP_SIZE
    exp_sc = (*lead, ng)
    if tuple(int(d) for d in scale.shape) != exp_sc:
        raise ValueError(
            f"nf4_gs64 scale shape {tuple(scale.shape)} != expected {exp_sc} for {weight_name or '<unnamed>'!r}"
        )
    lut = torch.tensor(NF4_LUT_F32, dtype=torch.float32, device=packed_u8.device)
    p = packed_u8.to(dtype=torch.int64)
    lo = lut[p & 0x0F]
    hi = lut[(p >> 4) & 0x0F]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(*lead, ng, UTQ_AUX_GROUP_SIZE)
    sf = scale.to(dtype=torch.float32).unsqueeze(-1)
    return (unpacked * sf).reshape(*lead, k).to(dtype=out_dtype)
