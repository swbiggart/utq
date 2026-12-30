# SPDX-License-Identifier: Apache-2.0
"""Materialize the two stock MultiLinear projections for latent attention."""

from __future__ import annotations

from typing import Any

from .skeleton import _get_mlx_submodule, _resolve_mlx_module_path


def mla_parent(model: Any, prefix: str) -> str | None:
    if not prefix.endswith(".kv_b_proj"):
        return None
    path = _resolve_mlx_module_path(model, prefix.rsplit(".", 1)[0])
    if path is None or _get_mlx_submodule(model, path + ".kv_b_proj") is not None:
        return None
    if all(_get_mlx_submodule(model, path + "." + leaf) is not None for leaf in ("embed_q", "unembed_out")):
        return path
    return None


def split_mla_kv_b(mx: Any, model: Any, path: str, weight: Any) -> tuple[Any, Any]:
    attention = _get_mlx_submodule(model, path)
    q, out = attention.embed_q, attention.unembed_out
    q_shape, v_shape = tuple(q.weight.shape), tuple(out.weight.shape)
    if len(q_shape) != 3 or len(v_shape) != 3:
        raise ValueError(f"{path}: expected MultiLinear shapes, got {q_shape} and {v_shape}")
    heads, rank, nope = q_shape
    v_dim = v_shape[1]
    expected = (heads * (nope + v_dim), rank)
    if v_shape != (heads, v_dim, rank) or tuple(weight.shape) != expected:
        raise ValueError(f"{path}.kv_b_proj shape {weight.shape} incompatible with {q_shape} and {v_shape}")
    w = weight.reshape(heads, nope + v_dim, rank)
    wk = mx.contiguous(w[:, :nope].swapaxes(-1, -2))
    wv = mx.contiguous(w[:, nope:])
    return wk, wv


def absorb_mla(mx: Any, model: Any, path: str, weight: Any, loaded: set[str]) -> None:
    attention = _get_mlx_submodule(model, path)
    wk, wv = split_mla_kv_b(mx, model, path, weight)
    mx.eval(wk, wv)
    attention.embed_q.weight, attention.unembed_out.weight = wk, wv
    loaded.update((f"{path}.embed_q.weight", f"{path}.unembed_out.weight"))
