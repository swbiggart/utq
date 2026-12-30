# SPDX-License-Identifier: Apache-2.0
"""Bind split checkpoint linears to fused MLX projections without unpacking weights."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from ._state import _pkg
from .module_paths import is_visual_prefix, module_candidates
from .skeleton import _get_mlx_submodule, _resolve_mlx_module_path, _set_mlx_submodule

_PARTS = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "fbg_a_proj": ("f_a_proj", "b_proj", "g_a_proj"),
    "qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
}


@lru_cache(maxsize=1)
def _get_utq_mlx_fused_linear_cls() -> type:
    mx, nn = _pkg()._require_mlx()

    class UTQMLXFusedLinear(nn.Module):
        """A regular Module lets mlx-vlm dispatch short blocks through its tokenwise fallback."""

        def __init__(self, parts: list[Any], shape: tuple[int, int], bias: Any = None):
            super().__init__()
            self.out_features, self.in_features = shape
            sizes = [(p.out_features, p.in_features) for p in parts]
            if sum(n for n, _ in sizes) != self.out_features or any(k != self.in_features for _, k in sizes):
                raise ValueError(f"UTQ fused projection shapes {sizes} do not match model skeleton {shape}")
            self.parts = parts
            if bias is not None:
                if tuple(bias.shape) != (self.out_features,):
                    raise ValueError(f"UTQ fused bias shape {bias.shape} != ({self.out_features},)")
                self.bias = bias

        def __call__(self, x: Any) -> Any:
            y = mx.concatenate([part(x) for part in self.parts], axis=-1)
            return y + self.bias if "bias" in self else y

    return UTQMLXFusedLinear


def fused_destination(model: Any, prefix: str) -> str | None:
    """Called only if there is no one-to-one module for this dense projection."""
    if is_visual_prefix(prefix):
        return None
    parent, dot, leaf = prefix.rpartition(".")
    for dest, parts in _PARTS.items():
        if leaf in parts:
            path = _resolve_mlx_module_path(model, parent + dot + dest)
            return None if path is None or is_visual_prefix(path) else path
    return None


def validate_fusions(destinations: dict[str, str], direct: set[str]) -> None:
    sources: dict[str, list[str]] = {}
    for prefix, path in destinations.items():
        sources.setdefault(path, []).append(prefix.rpartition(".")[2])
    for path, leaves in sources.items():
        required = _PARTS[path.rpartition(".")[2]]
        if path in direct or len(leaves) != len(set(leaves)):
            raise ValueError(f"Conflicting UTQ tensors for fused projection {path!r}")
        if set(leaves) != set(required):
            raise NotImplementedError(
                f"Partial UTQ quantization of fused projection {path!r}: found {sorted(leaves)}, "
                f"expected {required}. Quantize all parts or exclude all with --exclude-proj or --scope experts."
            )


def _pop_bias(weights: dict[str, Any], path: str) -> Any:
    for candidate in module_candidates(path):
        if candidate + ".bias" in weights:
            return weights.pop(candidate + ".bias")
    return None


def bind_fused_part(
    mx: Any,
    model: Any,
    path: str,
    prefix: str,
    linear: Any,
    pending: dict[str, dict[str, Any]],
    weights: dict[str, Any],
    loaded: set[str],
) -> None:
    """Accumulate across shards, then install in architecture order, independent of file order."""
    parts = pending.setdefault(path, {})
    parts[prefix.rpartition(".")[2]] = linear
    mx.eval(linear.parameters())
    parent, dot, dest = path.rpartition(".")
    names = _PARTS[dest]
    if len(parts) < len(names):
        return
    target = _get_mlx_submodule(model, path)
    bias = _pop_bias(weights, path)
    split = [_pop_bias(weights, parent + dot + name) for name in names]
    if any(b is not None for b in split):
        if bias is not None or any(b is None for b in split):
            raise ValueError(f"Conflicting or incomplete split bias for {path!r}")
        for name, value in zip(names, split):
            if tuple(value.shape) != (parts[name].out_features,):
                raise ValueError(f"Invalid {path!r} split bias shape {value.shape} for {name}")
        bias = mx.concatenate(split, axis=0)
    if hasattr(target, "bias") and bias is None:
        raise ValueError(f"Missing required bias for {path!r}")
    fused = _get_utq_mlx_fused_linear_cls()([parts[name] for name in names], tuple(target.weight.shape), bias)
    if bias is not None:
        mx.eval(bias)
        loaded.add(f"{path}.bias")
    _set_mlx_submodule(model, path, fused)
    for i in range(len(names)):
        loaded.update(f"{path}.parts.{i}.{key}" for key in ("trellis", "s_row", "s_u"))
    del pending[path]
