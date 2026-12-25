# SPDX-License-Identifier: Apache-2.0
"""utq.adapters — Pluggable Model Architecture Adapters for Layer-at-a-Time Quantization."""
from __future__ import annotations

import pathlib

from .base import LayerAdapter, QuantTarget, SafetensorsIndex, StreamingExpertWeight
from .hf_generic import HfGenericAdapter
from .nemochonk import NemoChonkAdapter, is_nemochonk_model_dir


def get_adapter(
    name: str,
    model_dir: str | pathlib.Path,
    scope: str = "auto",
    exclude_proj: tuple[str, ...] | list[str] | None = None,
) -> HfGenericAdapter | NemoChonkAdapter:
    """Instantiate a streaming layer adapter by name (`auto`, `hf_generic`, or `nemochonk`)."""
    norm = name.lower().strip()
    if norm == "nemochonk":
        return NemoChonkAdapter(model_dir=model_dir, scope=scope, exclude_proj=exclude_proj)
    if norm == "auto":
        if is_nemochonk_model_dir(model_dir):
            return NemoChonkAdapter(model_dir=model_dir, scope=scope, exclude_proj=exclude_proj)
        return HfGenericAdapter(model_dir=model_dir, scope=scope, exclude_proj=exclude_proj)
    if norm == "hf_generic":
        return HfGenericAdapter(model_dir=model_dir, scope=scope, exclude_proj=exclude_proj)
    raise ValueError(f"Unknown adapter {name!r}; expected one of: auto, hf_generic, nemochonk")


__all__ = [
    "HfGenericAdapter",
    "LayerAdapter",
    "NemoChonkAdapter",
    "QuantTarget",
    "SafetensorsIndex",
    "StreamingExpertWeight",
    "get_adapter",
    "is_nemochonk_model_dir",
]
