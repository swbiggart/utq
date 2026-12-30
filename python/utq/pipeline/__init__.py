# SPDX-License-Identifier: Apache-2.0
"""utq.pipeline — Multi-GPU Streaming Quantization Pipeline with Atomic Resume, Plans & Shard Pool."""
from __future__ import annotations

from .._core.geometry import BPW_STR_TO_RX2 as _ALLOWED_BPW_TO_RX2  # noqa: F401
from .._core.shard import (  # noqa: F401
    copy_model_metadata_files as _copy_model_metadata_files,
    file_sample_hash as _file_sample_hash,
    hessian_source_fingerprint as _hessian_source_fingerprint,
    link_or_copy_atomic as _link_or_copy_atomic,
    parse_bpw_map,
    write_text_atomic as _write_text_atomic,
)
from ..encode.metal import is_apple_silicon_macos  # noqa: F401
from .config import (  # noqa: F401
    VALID_QUANTIZE_MODES,
    QuantizeConfig,
    _load_layer_hessians,
    _resolve_quantize_backend,
    _save_to_pool,
    _shard_matches_expected,
    _verify_pool_shard_integrity,
    resolve_quantize_mode,
)
from .runner import quantize_model, quantize_model_builtin
from .sequential_runner import run_sequential_calibration


__all__ = [
    "QuantizeConfig",
    "VALID_QUANTIZE_MODES",
    "parse_bpw_map",
    "quantize_model",
    "quantize_model_builtin",
    "resolve_quantize_mode",
    "run_sequential_calibration",
]
