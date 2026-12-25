# SPDX-License-Identifier: Apache-2.0
"""utq.encode — CUDA & Metal Trellis Encoders, Orthonormal H128 Math Ops & Row Weighting."""
from __future__ import annotations

from ._determinism import deterministic_encode_context
from .cuda import (
    UtqCudaEncoder,
    detect_cuda_arch,
    ensure_libutq_enc,
    find_nvcc,
    get_encoder_source_tag,
    resolve_n_slots,
)
from .math_ops import (
    HAD128_INV,
    QuantizedTensorResult,
    apply_su_h128_lastdim,
    compute_heff_shrinkage,
    make_hadamard_128,
    make_rademacher_su,
    pad_up,
    quantize_weight_utq,
)
from .metal import (
    MetalToolchainError,
    UtqMetalEncoder,
    ensure_libutq_metal_enc,
    get_metal_encoder_source_tag,
    is_apple_silicon_macos,
    is_metal_encoder_available,
)
from .weighting import (
    UTQ_HADAMARD_BLOCK,
    UTQ_TILE_ROWS,
    antithetic_interleave_order,
    apply_antithetic_mlp_permutation,
    compute_mlp_channel_importance,
    compute_unit_row_swt,
)

__all__ = [
    "HAD128_INV",
    "MetalToolchainError",
    "QuantizedTensorResult",
    "UTQ_HADAMARD_BLOCK",
    "UTQ_TILE_ROWS",
    "UtqCudaEncoder",
    "UtqMetalEncoder",
    "antithetic_interleave_order",
    "apply_antithetic_mlp_permutation",
    "apply_su_h128_lastdim",
    "compute_heff_shrinkage",
    "compute_mlp_channel_importance",
    "compute_unit_row_swt",
    "detect_cuda_arch",
    "deterministic_encode_context",
    "ensure_libutq_enc",
    "ensure_libutq_metal_enc",
    "find_nvcc",
    "get_encoder_source_tag",
    "get_metal_encoder_source_tag",
    "is_apple_silicon_macos",
    "is_metal_encoder_available",
    "make_hadamard_128",
    "make_rademacher_su",
    "pad_up",
    "quantize_weight_utq",
    "resolve_n_slots",
]
