# SPDX-License-Identifier: Apache-2.0
"""Resolve and apply decoder output modules in forward order."""
from __future__ import annotations

from typing import Any


def _resolve_attr_path(root: Any, dotted: str) -> Any | None:
    cur = root
    for attr in dotted.split("."):
        if not attr:
            continue
        cur = getattr(cur, attr, None)
        if cur is None:
            return None
    return cur


def _locate_post_layer_modules(model: Any, layer_pfx: str | None = None, *, required: bool = False) -> list[Any]:
    """Return ordered post-layer modules (e.g. `hyper_connection_mixer`, then final norm) before `lm_head`."""
    candidates: list[Any] = []
    if layer_pfx:
        parent = _resolve_attr_path(model, layer_pfx.rpartition(".")[0])
        if parent is not None:
            candidates.append(parent)
    # Streamed capture requires a match on the selected decoder, never a sibling backbone.
    if not required:
        for path in ("model.language_model", "language_model.model", "language_model",
                     "model", "transformer", "gpt_neox", ""):
            mod = _resolve_attr_path(model, path)
            if mod is not None and mod not in candidates:
                candidates.append(mod)

    for trunk in candidates:
        found: list[Any] = []
        hcm = getattr(trunk, "hyper_connection_mixer", None)
        if hcm is not None and callable(hcm):
            found.append(hcm)
        for n_attr in ("norm", "final_layer_norm", "final_layernorm", "ln_f", "norm_f"):
            nm = getattr(trunk, n_attr, None)
            if nm is not None and callable(nm) and nm is not hcm:
                found.append(nm)
                break
        if found:
            return found
    if required:
        raise RuntimeError(
            f"--stream-layers: could not locate final normalization module on backbone ({layer_pfx}) "
            "needed for exact hessian_lm_head.pt capture; omit --stream-layers or use --gpus."
        )
    return []


def apply_post_layer_modules(hidden: Any, modules: list[Any]) -> Any:
    for module in modules:
        hidden = module(hidden)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
    return hidden
