# SPDX-License-Identifier: Apache-2.0
"""Plan rank-local views of packed UTQ projections before any device allocation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class DenseSlice:
    """Native tile range (zero length selects the full axis) and local logical shape."""

    row_lo: int
    row_len: int
    col_lo: int
    col_len: int
    orig_n: int
    orig_k: int


def _geometry(info: dict[str, Any]) -> tuple[int, int, int, int]:
    padded = info.get("shape")
    logical = padded if info.get("orig_shape") is None else info.get("orig_shape")
    for shape in (padded, logical):
        if not isinstance(shape, (list, tuple)) or len(shape) != 2 or any(
            type(d) is not int or not 0 < d <= 0x7FFFFFFF for d in shape
        ):
            raise ValueError(f"Invalid UTQ projection dimensions {shape!r}")
    pn, pk = padded
    n, k = logical
    if pn % 32 or pk % 128 or n > pn or k > pk:
        raise ValueError(f"Invalid UTQ padded shape {padded} for {logical}")
    return pn, pk, n, k


def _validate_partition(
    tp_rank: int, tp_world: int, input_size_per_partition: int, output_partition_sizes: Sequence[int],
    input_size: int, output_size: int,
) -> None:
    if type(tp_rank) is not int or type(tp_world) is not int or not 0 <= tp_rank < tp_world:
        raise ValueError(f"Invalid TP rank {tp_rank} for world size {tp_world}")
    if not 0 < input_size_per_partition <= input_size or not output_partition_sizes or any(
        size <= 0 for size in output_partition_sizes
    ) or sum(output_partition_sizes) > output_size:
        raise ValueError("Invalid UTQ partition dimensions")
    if tp_world == 1 and (input_size_per_partition != input_size or sum(output_partition_sizes) != output_size):
        raise ValueError("Sharded UTQ dimensions require TP > 1")


def plan_embedding_tp_slice(
    layer: Any, tinfo: dict[str, Any], *, tp_rank: int, tp_world: int, input_size_per_partition: int,
    output_partition_sizes: Sequence[int], input_size: int, output_size: int,
) -> DenseSlice:
    """Resolve the original vocabulary interval for an embedding or output head."""
    _validate_partition(tp_rank, tp_world, input_size_per_partition, output_partition_sizes, input_size, output_size)
    pad_v, _, orig_v, orig_k = _geometry(tinfo)
    if len(output_partition_sizes) != 1 or orig_k != input_size_per_partition or orig_k != input_size:
        raise ValueError("UTQ vocabulary parallelism requires one projection with unsharded input")
    if getattr(layer, "num_added_embeddings", 0):
        raise NotImplementedError("UTQ vocabulary slicing does not support added embeddings")
    part_n = output_partition_sizes[0]
    if orig_v > output_size or orig_v > part_n * tp_world:
        raise ValueError("UTQ vocabulary exceeds the available partitions")
    if tp_world == 1:
        return DenseSlice(0, 0, 0, 0, orig_v, orig_k)

    indices = getattr(layer, "shard_indices", None)
    if indices is None:
        start = tp_rank * part_n
        end = start + part_n
    else:
        start = getattr(indices, "org_vocab_start_index", None)
        end = getattr(indices, "org_vocab_end_index", None)
        if type(start) is not int or type(end) is not int:
            raise ValueError("Missing integer vocabulary shard indices")
    end = min(end, orig_v)
    count = end - start
    rows = (count + 31) // 32 * 32
    if (start < 0 or start % 32 or not 1 <= count <= part_n or start + rows > pad_v
            or (tp_rank == 0 and start != 0) or (tp_rank == tp_world - 1 and end != orig_v)
            or (end != orig_v and end % 32)):
        raise ValueError(f"UTQ vocabulary interval [{start}, {end}) requires nonempty 32-row tiles")
    return DenseSlice(start, rows, 0, 0, count, orig_k)


def plan_linear_tp_slices(
    layer: Any, sub_specs: Sequence[tuple[str, dict[str, Any]]], *, tp_rank: int, tp_world: int,
    input_size_per_partition: int, output_partition_sizes: Sequence[int], input_size: int, output_size: int,
    is_lm_head: bool = False,
) -> list[DenseSlice]:
    """Plan each fused output independently, preserving replicated KV heads."""
    if not sub_specs:
        raise ValueError("Missing UTQ projection specifications")
    if is_lm_head:
        if len(sub_specs) != 1:
            raise ValueError("ParallelLMHead requires one UTQ projection")
        return [plan_embedding_tp_slice(
            layer, sub_specs[0][1], tp_rank=tp_rank, tp_world=tp_world,
            input_size_per_partition=input_size_per_partition, output_partition_sizes=output_partition_sizes,
            input_size=input_size, output_size=output_size,
        )]

    part_k = input_size_per_partition
    _validate_partition(tp_rank, tp_world, part_k, output_partition_sizes, input_size, output_size)
    local_n = sum(output_partition_sizes)
    shapes = [_geometry(info) for _, info in sub_specs]
    if any(k != input_size for _, _, _, k in shapes):
        raise ValueError(f"UTQ projection input width must equal {input_size}")
    if part_k < input_size:
        if local_n != output_size or len(shapes) != 1:
            raise NotImplementedError("UTQ row parallelism requires a single projection with unsharded output")
        _, pk, n, k = shapes[0]
        if k != pk or k != part_k * tp_world or n != output_size:
            raise ValueError("UTQ row parallelism requires unpadded, evenly partitioned input")
        offset = tp_rank * part_k
        if offset % 128 or part_k % 128:
            raise NotImplementedError("UTQ row partitions must align to 128-column Hadamard blocks")
        return [DenseSlice(0, 0, offset, part_k, n, part_k)]

    if local_n == output_size:
        if sum(n for _, _, n, _ in shapes) != output_size:
            raise ValueError("UTQ projection widths disagree with the replicated output")
        return [DenseSlice(0, 0, 0, 0, n, k) for _, _, n, k in shapes]

    if len(shapes) != len(output_partition_sizes):
        raise ValueError("UTQ column parallelism requires one projection per output partition")
    replicas = getattr(layer, "num_kv_head_replicas", 1)
    if type(replicas) is not int or replicas < 1 or tp_world % replicas or (replicas > 1 and len(shapes) != 3):
        raise ValueError(f"Invalid KV head replication factor {replicas} for TP={tp_world}")
    # vLLM can include replicated KV heads in the global output width.
    if output_size not in (local_n * tp_world, sum(n for _, _, n, _ in shapes)):
        raise ValueError("UTQ column partitions disagree with the global output width")
    slices = []
    for idx, ((pn, _, n, k), part_n) in enumerate(zip(shapes, output_partition_sizes)):
        copies = replicas if idx > 0 else 1
        rank, world = tp_rank // copies, tp_world // copies
        offset = rank * part_n
        if n != pn or n != part_n * world or offset % 32 or part_n % 32:
            raise ValueError(f"UTQ {sub_specs[idx][0]} requires unpadded, evenly partitioned 32-row tiles")
        # Fully replicated KV uses the same native handle as the unsliced projection.
        slices.append(DenseSlice(offset, 0 if world == 1 else part_n, 0, 0, part_n, k))
    return slices
