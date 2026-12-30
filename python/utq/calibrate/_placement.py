# SPDX-License-Identifier: Apache-2.0
"""Plan resident lookup tables before dispatch installs device hooks."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .._core.target_coverage import source_headers

_GIB = 1 << 30


def _checkpoint_bytes(root: Path, paths: list[str]) -> tuple[int, int, int]:
    """Return table and total checkpoint bytes, plus a floor for BF16 loading of narrow weights."""
    headers = source_headers(root)
    tables = dict.fromkeys(paths, 0)
    total = resident = 0
    for name, (_, shape, size) in headers.items():
        if size < 0 or any(dim < 0 for dim in shape):
            raise ValueError("Invalid weight dimensions or offsets")
        total += size
        resident += max(size, 2 * math.prod(shape))
        module = name
        while module:
            if module in tables:
                tables[module] += size
                break
            module = module.rpartition(".")[0]
    if not tables or not all(tables.values()):
        raise ValueError("Incomplete lookup table sizes")
    return sum(tables.values()), total, resident


def admit_tables(root: Path, paths: list[str], mode: str, gpus: list[int], reserve_mib: int) -> bool:
    """Check all selected devices together before planning individual layer placements."""
    import torch

    if mode not in ("auto", "1") or not paths or not torch.cuda.is_available():
        return False
    try:
        table_bytes, total, resident = _checkpoint_bytes(root, paths)
        free = sum(torch.cuda.mem_get_info(gid)[0] for gid in gpus)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
        return False
    margin = 8 * _GIB if mode == "1" else ((reserve_mib << 20) + 24 * _GIB) * len(gpus)
    return table_bytes > 0 and free > max(total, resident) + margin


def _mapped_device(placement: dict[str, Any], name: str) -> Any:
    """Resolve the most specific assignment for a module or parameter."""
    while name and name not in placement:
        name = name.rpartition(".")[0]
    return placement.get(name)


def _exclude_tables(
    skeleton: Any, placement: dict[str, Any], paths: list[str], *, input_device: int | None = None,
) -> dict[str, Any]:
    """Leave CPU lookups unmapped, as in Transformers' no-placement handling.

    A CPU offload entry reloads the table on the main GPU on every call. Mapping
    its parent also places all descendants through AlignDevicesHook.
    """
    result = {}

    def visit(name: str, device: Any) -> None:
        if name and not any(path == name or path.startswith(name + ".") for path in paths):
            result[name] = device
            return
        # Expanding a parent removes the hook that would move its inputs between devices.
        if input_device is not None and device != input_device:
            raise ValueError(f"Cannot exclude lookup tables under {name!r} away from the input embedding device")
        if name in paths:
            return
        mod = skeleton.get_submodule(name)
        prefix = name + "." if name else ""
        for child, _ in mod.named_children():
            visit(prefix + child, device)
        for key, _ in (*mod.named_parameters(recurse=False), *mod.named_buffers(recurse=False)):
            result[prefix + key] = device

    for name, device in placement.items():
        visit(name, device)
    return result or {"": "cpu"}


def table_device_map(
    cls: Any, cfg: Any, paths: list[str], gpus: list[int], max_memory: dict[int, str] | None, admitted: bool,
) -> dict[str, Any] | None:
    """Return a verified map, or None to let Transformers place tables that cannot stay resident."""
    import torch
    if admitted and len(gpus) == 1:
        return {"": gpus[0]}

    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=True):
        skeleton = cls(cfg)
    if max_memory is not None:
        # Transformers sizes the actual tensors, while Accelerate accepts a dtype override.
        skeleton.bfloat16()
    if hasattr(skeleton, "tie_weights"):
        skeleton.tie_weights()

    def plan() -> dict[str, Any]:
        if max_memory is None:
            return {"": gpus[0]}
        options = dict(no_split_module_classes=getattr(skeleton, "_no_split_modules", None))
        infer_options = {}
        try:
            from transformers.integrations.accelerate import get_balanced_memory, infer_auto_device_map
        except ImportError:
            from accelerate import infer_auto_device_map
            from accelerate.utils import get_balanced_memory

            options["dtype"] = torch.bfloat16
        else:
            infer_options["no_placement_params"] = None
            if not hasattr(skeleton, "all_tied_weights_keys"):
                infer_options["tied_parameters"] = []
        limits = get_balanced_memory(skeleton, max_memory=max_memory.copy(), **options)
        return infer_auto_device_map(skeleton, max_memory=limits, **options, **infer_options)

    if admitted:
        placement = plan()
        covered = all(_mapped_device(placement, path) in gpus for path in paths)
        if covered and all(device in gpus for device in placement.values()):
            return placement
        return None

    # Size the remaining layers independently of the CPU tables.
    for path in paths:
        parent, _, leaf = path.rpartition(".")
        try:
            module = skeleton.get_submodule(parent)
        except (AttributeError, KeyError) as exc:
            raise ValueError(f"No lookup module at {path!r} in empty weights") from exc
        if leaf not in dict(module.named_children()):
            raise ValueError(f"No lookup module at {path!r} in empty weights")
        module.add_module(leaf, torch.nn.Identity())
    placement = plan()
    if len(gpus) == 1:
        return _exclude_tables(skeleton, placement, paths)

    getter = getattr(skeleton, "get_input_embeddings", None)
    try:
        embeddings = getter() if callable(getter) else None
    except NotImplementedError:
        embeddings = None
    input_device = gpus[0]
    if embeddings is not None:
        name = next((key for key, mod in skeleton.named_modules() if mod is embeddings), None)
        input_device = _mapped_device(placement, f"{name}.weight") if name is not None else None
    if input_device not in gpus:
        raise ValueError("Cannot determine the input embedding device for excluded lookup tables")
    return _exclude_tables(skeleton, placement, paths, input_device=input_device)
