# SPDX-License-Identifier: Apache-2.0
"""utq.adapters — Pluggable Model Architecture Adapters for Layer-at-a-Time Quantization."""
from __future__ import annotations

import pathlib

from .base import LayerAdapter, QuantTarget, SafetensorsIndex, StreamingExpertWeight
from .hf_generic import HfGenericAdapter


def get_adapter(
    name: str,
    model_dir: str | pathlib.Path,
    scope: str = "auto",
    exclude_proj: tuple[str, ...] | list[str] | None = None,
) -> HfGenericAdapter:
    """Instantiate a streaming layer adapter by name (`auto` or `hf_generic`)."""
    norm = name.lower().strip()
    if norm in ("auto", "hf_generic"):
        return HfGenericAdapter(model_dir=model_dir, scope=scope, exclude_proj=exclude_proj)
    raise ValueError(f"Unknown adapter {name!r}; expected one of: auto, hf_generic")


__all__ = [
    "HfGenericAdapter",
    "LayerAdapter",
    "QuantTarget",
    "SafetensorsIndex",
    "StreamingExpertWeight",
    "get_adapter",
]
