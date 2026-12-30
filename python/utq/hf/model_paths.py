# SPDX-License-Identifier: Apache-2.0
"""Resolve checkpoint paths against text and multimodal Transformers skeletons."""
from __future__ import annotations

import json
import pathlib
from typing import Any

from .._core.model_specs import is_utq_packed_tensor, is_visual_key
from .._core.paths import require_safe_rel_path
from .conversions import CheckpointConversions


def _set_submodule(root: Any, dotted_path: str, new_module: Any) -> None:
    parts = dotted_path.split(".")
    parent = root
    for seg in parts[:-1]:
        parent = getattr(parent, seg)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root: Any, dotted_path: str) -> Any | None:
    cur = root
    for seg in dotted_path.split("."):
        if not hasattr(cur, seg):
            return None
        cur = getattr(cur, seg)
    return cur


def _check_attention_projection(model: Any, mod_path: str, target_mod: Any) -> None:
    """Reject projections whose parent bypasses the replacement module's forward method."""
    import torch.nn as nn

    parent_path, _, leaf = mod_path.rpartition(".")
    parent = None
    if leaf == "out_proj":
        parent = _get_submodule(model, parent_path) if parent_path else model
    if isinstance(parent, nn.MultiheadAttention) or isinstance(
        target_mod, nn.modules.linear.NonDynamicallyQuantizableLinear
    ):
        raise ValueError(
            f"UTQ cannot replace {mod_path!r} with a quantized module. "
            "nn.MultiheadAttention reads out_proj.weight directly. Keep this projection at source precision."
        )


def _has_visual_submodule(model: Any) -> bool:
    return any(
        _get_submodule(model, prefix + name) is not None
        for prefix in ("", "model.")
        for name in ("visual", "vision_tower", "vision_model", "vision_encoder")
    )


def _skeleton_path_candidates(raw_pfx: str, strip_lm_prefix: bool, *, is_moe: bool = False) -> list[str]:
    """Generate ordered model-skeleton submodule path candidates for a checkpoint prefix."""
    cands: list[str] = []

    def _add(p: str) -> None:
        if p and p not in cands:
            cands.append(p)

    if strip_lm_prefix and raw_pfx.startswith("model.language_model."):
        _add("model." + raw_pfx[len("model.language_model.") :])
    _add(raw_pfx)
    for prefix in ("model.language_model.", "language_model.model.", "model."):
        if raw_pfx.startswith(prefix):
            rest = raw_pfx[len(prefix):]
            break
    else:
        rest = raw_pfx
    # Preserve the explicit language wrappers, but never infer one for a vision or MTP path.
    wrapped = raw_pfx.startswith(("model.language_model.", "language_model.model."))
    if wrapped or rest.partition(".")[0] in ("layers", "embed_tokens", "norm", "lm_head"):
        for prefix in ("model.", "model.language_model.", "language_model.model.", ""):
            _add(prefix + rest)

    if is_moe:
        base_cands = list(cands)
        for c in base_cands:
            for src_s, dst_s in (
                (".ffn.experts", ".mlp.experts"),
                (".ffn.experts", ".block_sparse_moe.experts"),
                (".block_sparse_moe.experts", ".mlp.experts"),
                (".block_sparse_moe.experts", ".ffn.experts"),
                (".mlp.experts", ".block_sparse_moe.experts"),
                (".mlp.experts", ".ffn.experts"),
            ):
                if c.endswith(src_s):
                    _add(c[: -len(src_s)] + dst_s)
    return cands


def _resolve_skeleton_submodule(
    model: Any, raw_pfx: str, strip_lm_prefix: bool, *, is_moe: bool = False
) -> tuple[str, Any] | None:
    for cand in _skeleton_path_candidates(raw_pfx, strip_lm_prefix, is_moe=is_moe):
        mod = _get_submodule(model, cand)
        if mod is not None:
            return cand, mod
    return None


def _mapped_name(model: Any, name: str, strip_lm_prefix: bool) -> str:
    """Map tied embeddings and passthrough parameters using the same paths as packed modules."""
    resolved = _resolve_skeleton_submodule(model, name, strip_lm_prefix)
    if resolved is not None:
        return resolved[0]
    return _skeleton_path_candidates(name, strip_lm_prefix)[0]


def _passthrough_keys(mdir: pathlib.Path, utq_cfg: dict[str, Any]) -> set[str]:
    keys = utq_cfg.get("passthrough_tensors")
    if keys is not None:
        return set(keys)
    index = require_safe_rel_path(mdir, "model.safetensors.index.json", "hf quantizer index")
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    return {key for key in weight_map if not is_utq_packed_tensor(key, utq_cfg["tensors"])}


def _validate_aliased_passthrough(
    model: Any, aliases: dict[str, str], keys: set[str], *, is_text_only_model: bool,
) -> None:
    """The auto-quantizer can alias packed modules, but Transformers owns passthrough loading."""
    model_keys = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    conversions = CheckpointConversions(model)
    unresolved = []
    for key in sorted(keys):
        if key.startswith("mtp.") or (is_text_only_model and is_visual_key(key)):
            continue
        if key.rsplit(".", 1)[-1].startswith(("weight_scale", "scale")):
            continue
        renamed, _ = conversions.rename(key)
        if renamed not in model_keys:
            unresolved.append(key)
            if len(unresolved) == 5:
                break
    if unresolved:
        prefix, target = next(iter(aliases.items()))
        raise ValueError(
            f"UTQHfQuantizer (from_pretrained) cannot load wrapper-aliased passthrough keys "
            f"for prefix {prefix!r} resolved to {target!r}. Unresolved keys include {unresolved}. "
            "Use utq.hf.load(...) to remap passthrough weights too."
        )
