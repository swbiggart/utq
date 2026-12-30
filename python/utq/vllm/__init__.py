# SPDX-License-Identifier: Apache-2.0
"""utq.vllm — Out-of-Tree vLLM Quantization Plugin for `utq.v1`.

Registered via `[project.entry-points."vllm.general_plugins"]` (`utq = "utq.vllm:register_plugin"`).
All `vllm`, `torch`, and `huggingface_hub` imports stay strictly lazy until `register()` or plugin classes run.
"""
from __future__ import annotations

import sys
import threading
from typing import Any

from .._core.cuda_fp8 import resolve_dense_prefill_mode
from .._core.cuda_ops import (
    assert_cuda_device_match as _assert_cuda_device_match,
    make_cuda_op_impls,
    register_utq_torch_ops,
)
from .compat import (
    _enforce_ep1,
    _enforce_tp1,
    _get_tp_rank_and_size,
)
from .hooks import _build_plugin_classes, register, register_plugin
from .resolve import (
    DEFAULT_FUSED_SUFFIX_MAP,
    _normalize_vllm_moe_activation,
    _passthrough_weight_candidates,
    _resolve_utq_embed_entry,
    _validate_moe_tp_alignment,
    _validate_moe_triplets,
    resolve_checkpoint_dir,
    resolve_utq_linear_specs,
    resolve_utq_moe_triplet,
)
from .workspace import VllmCudaRuntime as UtqCudaRuntime

_REGISTER_LOCK = threading.Lock()
_REGISTERED = False
_CLASSES_BUILT = False

_RUNTIME_LOCK = threading.Lock()
_CUDA_RUNTIMES: dict[int, Any] = {}

_CUSTOM_OP_LOCK = threading.Lock()
_UTQ_TORCH_LIB: Any = None


def _get_cuda_runtime(device_id: int) -> Any:
    """Return process-global per-device `UtqCudaRuntime` with independent routed and dense scratch."""
    dev_id = int(device_id)
    rt = _CUDA_RUNTIMES.get(dev_id)
    if rt is not None:
        return rt
    with _RUNTIME_LOCK:
        rt = _CUDA_RUNTIMES.get(dev_id)
        if rt is None:
            rt = UtqCudaRuntime(device_id=dev_id, auto_build=True)
            _CUDA_RUNTIMES[dev_id] = rt
        return rt


def _resolve_runtime_late(device_id: int) -> Any:
    return sys.modules[__name__]._get_cuda_runtime(device_id)


_OP_IMPLS = make_cuda_op_impls(
    _resolve_runtime_late,
    force_moe_decode_under_capture=False,
    op_label="UTQ",
    clamp_prefill_mode=True,
    strict_hidden_check=False,
    dense_prefill_mode_fn=lambda: resolve_dense_prefill_mode(vllm_serving=True),
)
_utq_dense_forward_bf16_cuda = _OP_IMPLS["dense_forward_bf16"]
_dense_fused = _OP_IMPLS["dense_fused_forward_bf16"]


def _utq_dense_fused_forward_bf16_cuda(
    x_2d: Any, device_id: int, proj_handles: list[int], col_offsets: list[int], padded_outs: list[int],
    orig_outs: list[int], su_group_ids: list[int], padded_in: int, expected_out: int,
    prefill_threshold: int, legacy_prefill_threshold: int,
) -> Any:
    # Native decode selects the lane from the handle. For prefill the Python
    # strip workspace must follow that same handle, including FP8 fallback.
    forward = _dense_fused
    if x_2d.shape[0] >= prefill_threshold and proj_handles:
        rt = _resolve_runtime_late(device_id)
        if getattr(rt, "has_disjoint_shared_scratch", False) is True:
            forward = rt.dense_lane(proj_handles).forward
    return forward(
        x_2d, device_id, proj_handles, col_offsets, padded_outs, orig_outs, su_group_ids, padded_in,
        expected_out, prefill_threshold, legacy_prefill_threshold,
    )


_OP_IMPLS["dense_fused_forward_bf16"] = _utq_dense_fused_forward_bf16_cuda
_utq_embed_lookup_bf16_cuda = _OP_IMPLS["embed_lookup_bf16"]
_utq_moe_forward_bf16_cuda = _OP_IMPLS["moe_forward_bf16"]


def ensure_utq_custom_op() -> Any:
    """Register UTQ `torch.ops.utq` custom ops once per process for zero-break `torch.compile` + CUDA Graphs."""
    global _UTQ_TORCH_LIB
    import torch

    with _CUSTOM_OP_LOCK:
        if _UTQ_TORCH_LIB is None:
            _UTQ_TORCH_LIB = register_utq_torch_ops("utq", _OP_IMPLS)
    return torch.ops.utq.dense_forward_bf16


def ensure_utq_fused_custom_op() -> Any:
    """Return the registered `torch.ops.utq.dense_fused_forward_bf16` custom op."""
    import torch

    ensure_utq_custom_op()
    return torch.ops.utq.dense_fused_forward_bf16


def ensure_utq_embed_custom_op() -> Any:
    """Return the registered `torch.ops.utq.embed_lookup_bf16` custom op."""
    import torch

    ensure_utq_custom_op()
    return torch.ops.utq.embed_lookup_bf16


def ensure_utq_moe_custom_op() -> Any:
    """Return the registered `torch.ops.utq.moe_forward_bf16` custom op."""
    import torch

    ensure_utq_custom_op()
    return torch.ops.utq.moe_forward_bf16


# Lazily constructed via __getattr__ so `import utq.vllm` remains strictly stdlib-only.
UTQConfig: Any
UTQLinearMethod: Any
UTQInt8LinearMethod: Any
UTQEmbeddingMethod: Any
UTQMoEMethod: Any


def __getattr__(name: str) -> Any:
    if name == "UTQInt8LinearMethod":
        _build_plugin_classes()
        return globals()[name]
    if name in ("UTQConfig", "UTQLinearMethod", "UTQEmbeddingMethod", "UTQMoEMethod"):
        cfg_cls, lin_cls, emb_cls, moe_cls = _build_plugin_classes()
        return {
            "UTQConfig": cfg_cls,
            "UTQLinearMethod": lin_cls,
            "UTQEmbeddingMethod": emb_cls,
            "UTQMoEMethod": moe_cls,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_FUSED_SUFFIX_MAP",
    "UTQConfig",
    "UTQEmbeddingMethod",
    "UTQLinearMethod",
    "UTQInt8LinearMethod",
    "UTQMoEMethod",
    "ensure_utq_custom_op",
    "ensure_utq_embed_custom_op",
    "ensure_utq_fused_custom_op",
    "ensure_utq_moe_custom_op",
    "register",
    "register_plugin",
    "resolve_checkpoint_dir",
    "resolve_utq_linear_specs",
    "resolve_utq_moe_triplet",
    "_CUDA_RUNTIMES",
    "_UTQ_TORCH_LIB",
    "_assert_cuda_device_match",
    "_enforce_ep1",
    "_enforce_tp1",
    "_get_cuda_runtime",
    "_get_tp_rank_and_size",
    "_normalize_vllm_moe_activation",
    "_passthrough_weight_candidates",
    "_resolve_utq_embed_entry",
    "_utq_dense_forward_bf16_cuda",
    "_utq_dense_fused_forward_bf16_cuda",
    "_utq_embed_lookup_bf16_cuda",
    "_utq_moe_forward_bf16_cuda",
    "_validate_moe_tp_alignment",
    "_validate_moe_triplets",
]
