# SPDX-License-Identifier: Apache-2.0
"""GPU-resident pre-collated chunk cache for Stage-1 block-wise PV-Tuning."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .stage1_helpers import can_micro_batch_docs, collate_layer_call


@dataclass(frozen=True)
class PreparedStage1Chunk:
    """Pre-collated GPU-resident Stage-1 micro-batch tensors for zero-copy repeat sweeps."""

    h_dev: Any
    y_t_dev: Any
    t_rl_dev: Any | None
    is_kw: bool
    kw_dev: dict[str, Any]


def live_vram_headroom_gib(dev: Any, ceiling_gib: float) -> float | None:
    """Return `min(free_vram, ceiling - allocated)` in GiB on CUDA, or `None` when unavailable."""
    import torch

    if getattr(dev, "type", "") != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free_b, total_b = torch.cuda.mem_get_info(dev)
        allocated_b = int(torch.cuda.memory_allocated(dev))
    except Exception:
        return None
    ceil_rem_b = max(0, min(int(float(ceiling_gib) * (1024.0**3)), int(total_b)) - allocated_b)
    return float(min(int(free_b), ceil_rem_b)) / (1024.0**3)


def resolve_stage1_chunk_cache_budgets(dev: Any, ceiling_gib: float) -> tuple[int, int, int]:
    """Return `(train_mb_boost, val_cache_bytes, train_cache_bytes)` from live VRAM headroom."""
    avail_gib = live_vram_headroom_gib(dev, ceiling_gib)
    if avail_gib is not None:
        if avail_gib >= 40.0:
            return 8, 6 * (1 << 30), 12 * (1 << 30)
        if avail_gib >= 20.0:
            return 4, 4 * (1 << 30), 0
    return 1, 0, 0


def _tensor_nbytes(t: Any) -> int:
    return int(t.numel()) * int(t.element_size()) if t is not None else 0


def _kwargs_nbytes(doc: Any, layer_idx: int, tensor_ref_cls: type) -> int:
    lc = doc.layer_calls.get(layer_idx)
    if lc is None or not getattr(lc, "kwargs", None):
        return 0
    pool = doc.tensor_pool or {}
    total = 0
    for v in lc.kwargs.values():
        if isinstance(v, tensor_ref_cls):
            total += _tensor_nbytes(pool.get(v.tid))
        elif isinstance(v, tuple):
            for elem in v:
                if isinstance(elem, tensor_ref_cls):
                    total += _tensor_nbytes(pool.get(elem.tid))
    return total


def build_prepared_stage1_chunks(
    docs: Sequence[Any],
    chunks: Sequence[Sequence[int]],
    layer_idx: int,
    teacher_outputs_cpu: Sequence[Any],
    teacher_router_logits_cpu: Sequence[Any | None],
    device: Any,
    *,
    max_gpu_bytes: int,
) -> dict[tuple[int, ...], PreparedStage1Chunk]:
    """Pre-collate compatible `chunks` onto CUDA once; returns `{}` safely on budget/OOM."""
    import torch

    from ..calibrate.stream import _TensorRef

    if getattr(device, "type", "") != "cuda" or int(max_gpu_bytes) <= 0 or not chunks:
        return {}
    est_bytes = 0
    for ch in chunks:
        for i in ch:
            est_bytes += _tensor_nbytes(docs[i].quant_hidden_cpu)
            est_bytes += _tensor_nbytes(teacher_outputs_cpu[i])
            est_bytes += _tensor_nbytes(teacher_router_logits_cpu[i])
            est_bytes += _kwargs_nbytes(docs[i], layer_idx, _TensorRef)
    if est_bytes <= 0 or est_bytes > int(max_gpu_bytes):
        return {}

    prepared: dict[tuple[int, ...], PreparedStage1Chunk] = {}
    try:
        for ch in chunks:
            if not ch:
                continue
            if len(ch) > 1 and not can_micro_batch_docs(docs, ch, layer_idx):
                continue
            col = collate_layer_call(docs, ch, layer_idx, device)
            if col is None:
                continue
            h_dev = torch.cat([docs[i].quant_hidden_cpu for i in ch], dim=0).to(device=device)
            y_t_dev = torch.cat([teacher_outputs_cpu[i] for i in ch], dim=0).to(device=device)
            t_rls = [teacher_router_logits_cpu[i] for i in ch]
            t_rl_dev = (
                torch.cat(t_rls, dim=0).to(device=device)
                if all(r is not None for r in t_rls)
                else None
            )
            prepared[tuple(ch)] = PreparedStage1Chunk(
                h_dev=h_dev,
                y_t_dev=y_t_dev,
                t_rl_dev=t_rl_dev,
                is_kw=bool(col[0]),
                kw_dev=dict(col[1]),
            )
        return prepared
    except Exception:
        prepared.clear()
        return {}


__all__ = [
    "PreparedStage1Chunk",
    "build_prepared_stage1_chunks",
    "live_vram_headroom_gib",
    "resolve_stage1_chunk_cache_budgets",
]
