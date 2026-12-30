# SPDX-License-Identifier: Apache-2.0
"""Local MLX wrapper and projection names shared by packed and passthrough weights."""

from __future__ import annotations

from typing import Any

from .._core.model_specs import is_visual_key

_WRAPPERS = ("model.language_model.", "language_model.model.", "language_model.", "model.", "")
_TOWERS = ("vision_encoder", "vision_tower", "visual")
_VISUAL = (*_TOWERS, "vision_adapter", "vision_projection", "perception_emb_norm")
_ATTN_ALIASES = {"output_gate_proj": "gate_proj", "gate_proj": "output_gate_proj"}


def is_visual_prefix(path: str) -> bool:
    return is_visual_key(path + ".") or path.removeprefix("model.").partition(".")[0] in _VISUAL


def has_visual_modules(model: Any) -> bool:
    if hasattr(model, "named_modules"):
        return any(is_visual_prefix(path) for path, _ in model.named_modules())
    from mlx.utils import tree_flatten

    return any(is_visual_prefix(key) for key, _ in tree_flatten(model.parameters()))


def module_candidates(path: str) -> list[str]:
    """Keep exact paths first. Never interpret a vision prefix as a language wrapper."""
    if is_visual_prefix(path):
        root, dot, rest = path.removeprefix("model.").partition(".")
        roots = _TOWERS if root in _TOWERS else (root,)
        return [path, *(prefix + name + dot + rest for name in roots for prefix in ("", "model."))]

    tail = next(path[len(prefix) :] for prefix in _WRAPPERS if path.startswith(prefix))
    tails = [tail]
    if tail in ("lm_head", "head"):
        tails = ["lm_head", "head"]
    elif tail in ("embed", "embed_tokens"):
        tails = ["embed_tokens", "embed"]
    else:
        parent, _, leaf = tail.rpartition(".")
        if parent.rpartition(".")[2] == "self_attn" and leaf in _ATTN_ALIASES:
            tails.append(parent + "." + _ATTN_ALIASES[leaf])
    return list(dict.fromkeys([path, *(prefix + t for t in tails for prefix in _WRAPPERS)]))
