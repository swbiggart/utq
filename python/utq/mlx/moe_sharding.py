# SPDX-License-Identifier: Apache-2.0
"""Projection handles and tensor-parallel sharding for MLX SwitchGLU."""
from __future__ import annotations

from typing import Any

from ._state import _ParamsCache, _pkg


class _UTQSwitchProjHandle:
    """Non-parameter projection proxy exposing `gate_proj`/`up_proj`/`down_proj` to `mlx-lm` `model.shard()`."""

    __slots__ = ("owner", "role")

    def __init__(self, owner: Any, role: str) -> None:
        self.owner = owner
        self.role = role

    @property
    def bias(self) -> Any:
        key = f"{self.role}_bias"
        if key not in self.owner:
            raise AttributeError(f"UTQMLXSwitchGLU.{self.role}_proj has no bias")
        return self.owner[key]

    @bias.setter
    def bias(self, value: Any) -> None:
        key = f"{self.role}_bias"
        if value is None:
            self.owner.pop(key, None)
        else:
            self.owner[key] = value


class _SwitchSharding:
    """Expose the projection interface used by mlx-lm model sharding."""

    @property
    def gate_proj(self) -> _UTQSwitchProjHandle:
        """Non-parameter handle allowing `mlx-lm` `model.shard()` to call `shard_inplace(m.gate_proj, ...)`."""
        return _UTQSwitchProjHandle(self, "gate")

    @property
    def up_proj(self) -> _UTQSwitchProjHandle:
        """Non-parameter handle allowing `mlx-lm` `model.shard()` to call `shard_inplace(m.up_proj, ...)`."""
        return _UTQSwitchProjHandle(self, "up")

    @property
    def down_proj(self) -> _UTQSwitchProjHandle:
        """Non-parameter handle allowing `mlx-lm` `model.shard()` to call `shard_inplace(m.down_proj, ...)`."""
        return _UTQSwitchProjHandle(self, "down")

    def shard_projection(
        self,
        role: str,
        sharding: str,
        *,
        segments: Any = 1,
        group: Any = None,
        all_reduce: bool = False,
        _from_shard_inplace: bool = False,
    ) -> None:
        """Shard one MoE projection (`gate`, `up`, or `down`) in-place with zero requantization."""
        from .tp import _resolve_dist_group, _slice_utq_tensors

        if role not in ("gate", "up", "down"):
            raise ValueError(f"UTQMLXSwitchGLU.shard_projection: invalid role={role!r}")
        if sharding not in ("all-to-sharded", "sharded-to-all"):
            raise ValueError(
                f"UTQMLXSwitchGLU.{role}_proj: unsupported sharding={sharding!r} "
                "(expected 'all-to-sharded' or 'sharded-to-all')"
            )
        mx, _ = _pkg()._require_mlx()
        grp = _resolve_dist_group(group, mx)
        tp_world = int(grp.size())
        rank = int(grp.rank())
        if tp_world <= 1:
            return

        trellis = getattr(self, f"{role}_trellis")
        s_row = getattr(self, f"{role}_s_row")
        s_u = getattr(self, f"{role}_s_u")
        e_cnt, orig_n, orig_k = getattr(self, f"_{role}_orig")
        pad_n = getattr(self, f"{role}_padded_out")
        pad_k = getattr(self, f"{role}_padded_in")
        bias_key = f"{role}_bias"
        cur_bias = self[bias_key] if bias_key in self else None

        do_all_reduce = bool(all_reduce) and (role == "down") and (sharding == "sharded-to-all")
        bias_mode = "keep" if (do_all_reduce or _from_shard_inplace) else "rank0"

        (
            new_tw,
            new_sr,
            new_su,
            new_bias,
            new_orig_n,
            new_orig_k,
            new_pad_n,
            new_pad_k,
        ) = _slice_utq_tensors(
            mx,
            trellis,
            s_row,
            s_u,
            orig_n,
            orig_k,
            pad_n,
            pad_k,
            cur_bias,
            sharding,
            segments,
            tp_world,
            rank,
            is_moe=True,
            bias_on_sharded_to_all=bias_mode,
            label=f"UTQMLXSwitchGLU.{role}_proj",
        )

        setattr(self, f"{role}_trellis", new_tw)
        setattr(self, f"{role}_s_row", new_sr)
        setattr(self, f"{role}_s_u", new_su)
        setattr(self, f"{role}_padded_out", new_pad_n)
        setattr(self, f"{role}_padded_in", new_pad_k)
        setattr(self, f"_{role}_orig", (e_cnt, new_orig_n, new_orig_k))
        if new_bias is None:
            self.pop(bias_key, None)
        else:
            self[bias_key] = new_bias
        if role == "down":
            self._all_reduce_group = grp if do_all_reduce else None
        self._params_cache = _ParamsCache()
        self._refresh_geom()

    def shard(self, group: Any = None, *, all_reduce: bool = False) -> Any:
        """Shard `gate_proj`/`up_proj` column-parallel and `down_proj` row-parallel in-place."""
        from .tp import _resolve_dist_group, _resolve_shard_slices

        mx, _ = _pkg()._require_mlx()
        grp = _resolve_dist_group(group, mx)
        tp_world = int(grp.size())
        rank = int(grp.rank())
        if tp_world <= 1:
            return self

        _resolve_shard_slices(
            self._gate_orig[1],
            self.gate_padded_out,
            1,
            tp_world,
            rank,
            align=32,
            label="UTQMLXSwitchGLU.gate_proj (all-to-sharded)",
        )
        _resolve_shard_slices(
            self._up_orig[1],
            self.up_padded_out,
            1,
            tp_world,
            rank,
            align=32,
            label="UTQMLXSwitchGLU.up_proj (all-to-sharded)",
        )
        _resolve_shard_slices(
            self._down_orig[2],
            self.down_padded_in,
            1,
            tp_world,
            rank,
            align=128,
            label="UTQMLXSwitchGLU.down_proj (sharded-to-all)",
        )

        self.shard_projection("gate", "all-to-sharded", group=grp)
        self.shard_projection("up", "all-to-sharded", group=grp)
        self.shard_projection("down", "sharded-to-all", group=grp, all_reduce=all_reduce)
        return self
