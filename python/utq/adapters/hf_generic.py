# SPDX-License-Identifier: Apache-2.0
"""utq.adapters.hf_generic — Streaming Weight Adapter for Hugging Face Dense & MoE Models.

Supports layer-at-a-time streaming across all major modern layouts while explicitly
anchoring the backbone layer prefix (never aliasing `mtp.layers.*` or `vision_model.*`):
  - Multimodal VLM backbones: `model.language_model.layers.L.*` (Qwen4-35B-A3B, Qwen3.8-27B, GLM-5.3-Flash)
  - Standard HF backbones:    `model.layers.L.*` (Llama, Qwen3, Mixtral)
  - DeepSeek-V4.1 backbones:  `layers.L.*` (DeepSeek-V4.1-Flash-1214, Kimi-K3.1)
  - Hybrid Gated-DeltaNet (`linear_attn.*`) + Full Attention (`self_attn.*`) + MLP/MoE (`mlp.*` / `ffn.*`)
"""
from __future__ import annotations

import json
import pathlib
from typing import Any, Iterator

from .._core.discovery import (
    config_num_hidden_layers,
    discover_layer_prefix,
    discover_layer_targets,
    has_moe_layer,
    normalize_exclude_proj,
)
from .._core.model_specs import LAYER_PREFIX_PATTERNS as _LAYER_PREFIX_PATTERNS
from .._core.paths import assert_contained_file
from .base import QuantTarget, SafetensorsIndex, StreamingExpertWeight

_STRICT_MOE_DISCOVERY = True


class HfGenericAdapter:
    """Streaming safetensors adapter supporting Dense, Hybrid Linear-Attn, Qwen-MoE, GLM-MoE, and DS4.1."""

    name = "hf_generic"

    def __init__(
        self,
        model_dir: str | pathlib.Path,
        scope: str = "auto",
        exclude_proj: tuple[str, ...] | list[str] | None = None,
    ):
        self.model_dir = pathlib.Path(model_dir)
        self.index = SafetensorsIndex(self.model_dir)
        cfg_path = assert_contained_file(self.model_dir, "config.json", "HfGenericAdapter")
        self.config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path is not None else {}
        self.scope = scope
        self.exclude_proj = normalize_exclude_proj(exclude_proj)
        self._keys = set(self.index.keys())
        self.layer_prefix, self._layer_ids = self._discover_layers()

    def _config_num_hidden_layers(self) -> int | None:
        return config_num_hidden_layers(self.config)

    def _discover_layers(self) -> tuple[str, list[int]]:
        return discover_layer_prefix(self._keys, max_layers=self._config_num_hidden_layers())

    def layer_indices(self) -> list[int]:
        if self.scope == "experts":
            return [lid for lid in self._layer_ids if self._has_moe_layer(lid)]
        return list(self._layer_ids)

    def _has_moe_layer(self, layer_idx: int) -> bool:
        return has_moe_layer(self.layer_prefix, layer_idx, self._keys)

    def _iter_moe_targets(self, layer_idx: int) -> Iterator[QuantTarget]:
        # Stream every MoE projection lazily via `StreamingExpertWeight` (O(header) setup, zero full-E
        # host stack allocation — only `chunk_experts` experts are materialized in RAM at once!).
        try:
            discovered = discover_layer_targets(
                layer_idx,
                self.layer_prefix,
                self._keys,
                self.index.tensor_meta,
                scope="experts",
                strict_moe=_STRICT_MOE_DISCOVERY,
                config=self.config or None,
            )
        except RuntimeError:
            return
        for tgt in discovered:
            if tgt.is_stacked:
                src_key = tgt.source_keys[0]
                if tgt.dim1_slice is not None:
                    gu_shape = self.index.dequant_shape(src_key)
                    if len(gu_shape) != 3 or (gu_shape[1] % 2) != 0:
                        raise ValueError(f"Expected 3D even-N stacked gate_up_proj for {src_key!r}, got {gu_shape}")
                    half_i = gu_shape[1] // 2
                    dslice = (0, half_i) if tgt.short_name == "gate_proj" else (half_i, 2 * half_i)
                    weight = StreamingExpertWeight.from_stacked_tensor(self.index, src_key, dim1_slice=dslice)
                else:
                    weight = StreamingExpertWeight.from_stacked_tensor(self.index, src_key)
            else:
                weight = StreamingExpertWeight.from_expert_keys(self.index, list(tgt.source_keys))
            yield QuantTarget(
                prefix=tgt.prefix,
                weight=weight,
                hessian_key=tgt.hessian_key,
                shared_hessian=tgt.shared_hessian,
                sign_group=tgt.su_group,
            )

    def _iter_dense_targets(self, layer_idx: int, *, allow_empty: bool = False) -> Iterator[QuantTarget]:
        base = f"{self.layer_prefix}.{layer_idx}"
        discovered = discover_layer_targets(
            layer_idx,
            self.layer_prefix,
            self._keys,
            self.index.tensor_meta,
            scope="dense",
            config=self.config or None,
            strict_moe=_STRICT_MOE_DISCOVERY,
            exclude_proj=self.exclude_proj,
        )
        found_any = False
        for d in discovered:
            w = self.index.load_dequant_f32(d.source_keys[0])
            if w.ndim == 2:
                found_any = True
                tgt = QuantTarget(
                    prefix=d.prefix,
                    weight=w,
                    hessian_key=d.hessian_key,
                    shared_hessian=d.shared_hessian,
                    sign_group=d.su_group,
                )
                del w
                yield tgt
                del tgt
            else:
                del w
        if not found_any and not allow_empty:
            raise RuntimeError(f"HfGenericAdapter found 0 dense linear targets in layer {layer_idx} (prefix={base!r})")

    def iter_quant_targets(self, layer_idx: int) -> Iterator[QuantTarget]:
        is_moe = self._has_moe_layer(layer_idx)
        if self.scope == "all":
            found = False
            if is_moe:
                for tgt in self._iter_moe_targets(layer_idx):
                    found = True
                    yield tgt
            for tgt in self._iter_dense_targets(layer_idx, allow_empty=True):
                found = True
                yield tgt
            if not found:
                raise RuntimeError(
                    f"HfGenericAdapter found 0 quant targets in layer {layer_idx} (prefix={self.layer_prefix!r})"
                )
            return
        if self.scope == "experts" or (self.scope == "auto" and is_moe):
            found = False
            for tgt in self._iter_moe_targets(layer_idx):
                found = True
                yield tgt
            if not found:
                raise RuntimeError(
                    f"HfGenericAdapter found 0 MoE targets in layer {layer_idx} (prefix={self.layer_prefix!r})"
                )
        else:
            yield from self._iter_dense_targets(layer_idx)


__all__ = ["HfGenericAdapter", "_LAYER_PREFIX_PATTERNS"]
