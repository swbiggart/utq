# SPDX-License-Identifier: Apache-2.0
"""utq.hf — PyTorch/CUDA `UTQLinear`, `UTQMoE`, `UTQEmbedding`, `utq.hf.load()`, and `utq.hf.register()`."""
from __future__ import annotations

from typing import Any

from .._core.cuda_ops import UtqCudaRuntime, ensure_libutq_cuda_runtime
from .helpers import (
    MIN_TRANSFORMERS_MAJOR,
    UTQ_FORMAT_NAME,
    UTQ_QUANT_METHOD,
    _derive_moe_activation_params as _derive_moe_activation_params,
    _ignore_loaded_utq_unexpected_keys as _ignore_loaded_utq_unexpected_keys,
    _parse_transformers_major as _parse_transformers_major,
    _resolve_checkpoint_dir_for_model as _resolve_checkpoint_dir_for_model,
    validate_utq_checkpoint_dir,
)
from .loader import load, load_utq_model as load_utq_model
from .quantizer import (
    _build_hf_classes,
    register,
    register_transformers_quantizer as register_transformers_quantizer,
    unregister_transformers_quantizer,
)
from .skeleton import (
    _build_empty_skeleton as _build_empty_skeleton,
    _dequantize_fp8_passthrough_tensor as _dequantize_fp8_passthrough_tensor,
    _get_submodule as _get_submodule,
    _group_moe_triplets as _group_moe_triplets,
    _materialize_meta_buffers as _materialize_meta_buffers,
    _parse_unique_moe_layer_indices as _parse_unique_moe_layer_indices,
    _patch_modulelist_moe_parent as _patch_modulelist_moe_parent,
    _resolve_moe_norm_topk_prob as _resolve_moe_norm_topk_prob,
    _resolve_skeleton_submodule as _resolve_skeleton_submodule,
    _resolve_utq_model_dir as _resolve_utq_model_dir,
    _set_param_or_buffer as _set_param_or_buffer,
    _set_submodule as _set_submodule,
    _skeleton_path_candidates as _skeleton_path_candidates,
)

unregister = unregister_transformers_quantizer

# Lazily resolved via __getattr__ so `import utq.hf` remains strictly stdlib-only
# (zero eager torch/transformers imports) and `utq.hf.load()` works on `transformers >= 4.45`.
UTQEmbedding: Any
UTQLinear: Any
UTQMoE: Any
UTQQuantizationConfig: Any
UTQHfQuantizer: Any


def __getattr__(name: str) -> Any:
    if name == "UTQEmbedding":
        from .embedding import UTQEmbedding as cls

        return cls
    if name == "UTQLinear":
        from .linear import UTQLinear as cls

        return cls
    if name == "UTQMoE":
        from .moe import UTQMoE as cls

        return cls
    if name in ("UTQQuantizationConfig", "UTQHfQuantizer"):
        cfg_cls, quant_cls = _build_hf_classes()
        return cfg_cls if name == "UTQQuantizationConfig" else quant_cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MIN_TRANSFORMERS_MAJOR",
    "UTQEmbedding",
    "UTQHfQuantizer",
    "UTQLinear",
    "UTQMoE",
    "UTQQuantizationConfig",
    "UTQ_FORMAT_NAME",
    "UTQ_QUANT_METHOD",
    "UtqCudaRuntime",
    "ensure_libutq_cuda_runtime",
    "load",
    "register",
    "unregister",
    "validate_utq_checkpoint_dir",
]
