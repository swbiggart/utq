# SPDX-License-Identifier: Apache-2.0
"""Allocation dataclasses and byte-footprint primitives."""
from __future__ import annotations

from dataclasses import dataclass, field

from .._core.geometry import (
    BPW_STR_TO_RX2 as _BPW_STR_TO_RX2,
    GIB,
    bpw_to_bpw_x2,
    pad_up as _pad_up,
    srow_bytes,
    step_bytes,
    su_bytes,
    trellis_bytes,
)
from ..pack import DTYPE_ITEMSIZE


def _tensor_nbytes(dtype: str, shape: list[int], explicit_nbytes: int | None = None) -> int:
    if explicit_nbytes is not None:
        return int(explicit_nbytes)
    if dtype not in DTYPE_ITEMSIZE:
        raise ValueError(f"Unknown safetensors dtype {dtype!r} without explicit header data_offsets")
    n = DTYPE_ITEMSIZE[dtype]
    for d in shape:
        n *= int(d)
    return n


@dataclass(frozen=True)
class ProjectionSpec:
    """One quantizable linear or stacked MoE projection discovered from checkpoint headers."""

    layer_idx: int
    prefix: str
    short_name: str
    kind: str  # "moe" or "dense"
    E: int
    N: int
    K: int
    su_group: str
    consumed_keys: tuple[str, ...] = ()

    @property
    def pad_N(self) -> int:
        return _pad_up(self.N, 32)

    @property
    def pad_K(self) -> int:
        return _pad_up(self.K, 128)

    @property
    def n_params(self) -> int:
        return self.E * self.N * self.K

    def trellis_bytes(self, rate_x2: int) -> int:
        return trellis_bytes(self.E, self.N, self.K, rate_x2)

    def step_bytes(self) -> int:
        """Exact byte delta per +0.5 bpw (+1 rate_x2) increment."""
        return step_bytes(self.E, self.N, self.K)

    def srow_bytes(self) -> int:
        return srow_bytes(self.E, self.N)

    def su_bytes(self) -> int:
        return su_bytes(self.K)


@dataclass
class AllocUnit:
    """One indivisible allocation decision unit (either a full layer or a single projection)."""

    unit_id: str
    layer_idx: int
    projections: list[ProjectionSpec]
    base_overhead_bytes: int  # s_row + deduplicated s_u + shard alignment overhead
    sensitivity: float
    pinned_rx2: int | None = None
    rx2: int = 4

    @property
    def n_params(self) -> int:
        return sum(p.n_params for p in self.projections)

    @property
    def step_bytes(self) -> int:
        return sum(p.step_bytes() for p in self.projections)

    def bytes_at(self, rate_x2: int) -> int:
        return self.base_overhead_bytes + sum(p.trellis_bytes(rate_x2) for p in self.projections)

    def total_bytes(self) -> int:
        return self.bytes_at(self.rx2)


@dataclass
class CheckpointGeometry:
    model_dir_name: str
    layer_prefix: str
    layer_ids: list[int]
    layer_projections: dict[int, list[ProjectionSpec]]
    fixed_resident_bytes: int
    offloaded_bytes: int
    fixed_tensor_count: int
    offloaded_tensor_count: int
    quantized_source_bytes: int
    offloaded_names: list[str] = field(default_factory=list)


__all__ = [
    "AllocUnit",
    "CheckpointGeometry",
    "GIB",
    "ProjectionSpec",
    "_BPW_STR_TO_RX2",
    "_pad_up",
    "_tensor_nbytes",
    "bpw_to_bpw_x2",
]
