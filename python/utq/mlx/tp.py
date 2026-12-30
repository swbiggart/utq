# SPDX-License-Identifier: Apache-2.0
"""Zero-requantization `mx.distributed` tensor parallelism (TP=2 / TP=N) for `utq.mlx`."""
from __future__ import annotations

from fractions import Fraction
import gc
import sys
from typing import Any

from .._core.geometry import validate_tp_slice_bounds
from ._state import _pkg
from .layout import _is_lm_trellis, _mark_lm_trellis
from .linear import _get_utq_mlx_linear_cls
from .moe import _UTQSwitchProjHandle, _get_utq_mlx_switch_glu_cls
from .siblings import _wire_sibling_groups


def _resolve_dist_group(group: Any, mx: Any) -> Any:
    return group if group is not None else mx.distributed.init()


def _resolve_shard_slices(
    total_dim: int,
    pad_dim: int,
    segments: Any,
    tp_world: int,
    rank: int,
    align: int,
    label: str,
) -> list[tuple[int, int]]:
    """Compute tile-aligned `[lo, hi)` slices for one rank along `total_dim` (fail closed)."""
    if tp_world < 1:
        raise ValueError(f"{label}: invalid tp_world={tp_world} (expected >= 1)")
    if not (0 <= rank < tp_world):
        raise ValueError(f"{label}: rank={rank} out of range [0, {tp_world})")
    if tp_world == 1:
        return [(0, total_dim)]

    edges: list[int]
    if isinstance(segments, bool):
        raise ValueError(f"{label}: invalid boolean segments={segments!r}")
    if isinstance(segments, int):
        if segments < 1:
            raise ValueError(f"{label}: segments must be >= 1, got {segments}")
        if total_dim % segments != 0:
            raise ValueError(f"{label}: dim {total_dim} is not divisible by segments={segments}")
        seg_len = total_dim // segments
        edges = [i * seg_len for i in range(segments + 1)]
    elif isinstance(segments, (list, tuple)):
        if not segments:
            edges = [0, total_dim]
        else:
            indices: list[int] = []
            all_int = all(isinstance(s, int) and not isinstance(s, bool) for s in segments)
            if all_int:
                indices = [int(s) for s in segments]
            else:
                for s in segments:
                    if isinstance(s, Fraction):
                        prod = s * total_dim
                        if prod.denominator != 1:
                            raise ValueError(
                                f"{label}: fractional segment {s!r} does not map to an integer index "
                                f"for dim={total_dim}"
                            )
                        indices.append(int(prod))
                    elif isinstance(s, float):
                        val = s * total_dim
                        idx = int(round(val))
                        if abs(val - idx) > 1e-6:
                            raise ValueError(
                                f"{label}: float segment {s!r} does not map to an integer index for dim={total_dim}"
                            )
                        indices.append(idx)
                    else:
                        raise ValueError(f"{label}: unsupported segment entry {s!r}")
            prev = 0
            for idx in indices:
                if not (prev < idx < total_dim):
                    raise ValueError(
                        f"{label}: segment boundaries {indices} must be strictly increasing within (0, {total_dim})"
                    )
                prev = idx
            edges = [0, *indices, total_dim]
    else:
        raise ValueError(f"{label}: unsupported segments={segments!r}")

    slices: list[tuple[int, int]] = []
    for lo, hi in zip(edges, edges[1:]):
        seg_len = hi - lo
        rel_start, chunk = validate_tp_slice_bounds(
            seg_len, tp_world, rank, align=align, ctx=f"{label} segment [{lo}, {hi})"
        )
        if lo % align != 0 or hi > pad_dim:
            raise ValueError(
                f"{label}: segment [{lo}, {hi}) -> per-rank slice size {chunk} violates "
                f"{align}-element alignment required for zero-requantization UTQ TP={tp_world}"
            )
        r_lo = lo + rel_start
        slices.append((r_lo, r_lo + chunk))
    return slices


def _take_slices(
    mx: Any,
    arr: Any,
    slices: list[tuple[int, int]],
    *,
    axis: int,
    divisor: int = 1,
) -> Any:
    ndim = int(arr.ndim)
    norm_axis = axis if axis >= 0 else ndim + axis

    def _slice_one(lo: int, hi: int) -> Any:
        idx = [slice(None)] * ndim
        idx[norm_axis] = slice(lo // divisor, hi // divisor)
        return arr[tuple(idx)]

    if len(slices) == 1:
        lo, hi = slices[0]
        return mx.contiguous(_slice_one(lo, hi))
    parts = [_slice_one(lo, hi) for lo, hi in slices]
    return mx.contiguous(mx.concatenate(parts, axis=norm_axis))


def _slice_utq_tensors(
    mx: Any,
    trellis: Any,
    s_row: Any,
    s_u: Any,
    orig_n: int,
    orig_k: int,
    pad_n: int,
    pad_k: int,
    bias: Any | None,
    sharding: str,
    segments: Any,
    tp_world: int,
    rank: int,
    *,
    is_moe: bool,
    bias_on_sharded_to_all: str,
    label: str,
) -> tuple[Any, Any, Any, Any | None, int, int, int, int]:
    """Slice packed `utq.v1` tensors for zero-requantization TP (`all-to-sharded` or `sharded-to-all`)."""
    if sharding not in ("all-to-sharded", "sharded-to-all"):
        raise ValueError(
            f"{label}: unsupported sharding={sharding!r} (expected 'all-to-sharded' or 'sharded-to-all')"
        )
    is_lm = _is_lm_trellis(trellis)
    if sharding == "all-to-sharded":
        slices = _resolve_shard_slices(
            orig_n, pad_n, segments, tp_world, rank, align=32, label=f"{label} (all-to-sharded)"
        )
        rt_axis = 1 if is_moe else 0
        new_trellis = _take_slices(mx, trellis, slices, axis=rt_axis, divisor=32)
        if is_lm:
            _mark_lm_trellis(new_trellis)
        new_s_row = _take_slices(mx, s_row, slices, axis=rt_axis, divisor=1)
        # Replicate `s_u` by identity so `signs_alias` fusion (`gate+up`, `q+k+v`) stays active!
        new_s_u = s_u
        new_bias = _take_slices(mx, bias, slices, axis=-1, divisor=1) if bias is not None else None
        new_orig_n = sum(hi - lo for lo, hi in slices)
        new_pad_n = int(new_trellis.shape[rt_axis]) * 32
        return new_trellis, new_s_row, new_s_u, new_bias, new_orig_n, orig_k, new_pad_n, pad_k

    # Row-parallel ("sharded-to-all"): every rank chunk must stay 128-aligned so FWHT-128 never splits.
    slices = _resolve_shard_slices(
        orig_k, pad_k, segments, tp_world, rank, align=128, label=f"{label} (sharded-to-all)"
    )
    cb_axis = 2 if is_moe else 1
    new_trellis = _take_slices(mx, trellis, slices, axis=cb_axis, divisor=8)
    if is_lm:
        _mark_lm_trellis(new_trellis)
    new_s_row = s_row
    new_s_u = _take_slices(mx, s_u, slices, axis=-1, divisor=32)
    new_orig_k = sum(hi - lo for lo, hi in slices)
    new_pad_k = int(new_trellis.shape[cb_axis]) * 8
    if bias is None:
        new_bias = None
    elif bias_on_sharded_to_all == "keep":
        new_bias = bias
    elif bias_on_sharded_to_all == "rank0":
        new_bias = bias if rank == 0 else None
    else:
        raise ValueError(f"Unsupported bias_on_sharded_to_all={bias_on_sharded_to_all!r}")
    return new_trellis, new_s_row, new_s_u, new_bias, orig_n, new_orig_k, pad_n, new_pad_k


def shard_utq_mlx_model(model: Any, group: Any = None) -> Any:
    """Tensor-parallel shard an `mlx-lm` model containing `UTQMLXLinear`/`UTQMLXSwitchGLU`.

    Slices packed `.trellis` / `.scales` / `.signs` tiles directly with zero requantization under
    `mlx-lm`'s `model.shard(group)` contract (32-aligned column-parallel, 128-aligned
    row-parallel preserving `FWHT-128` blocks), failing closed on misaligned dimensions.
    """
    mx, _ = _pkg()._require_mlx()
    grp = _resolve_dist_group(group, mx)
    if int(grp.size()) <= 1:
        return model
    if not hasattr(model, "shard"):
        raise ValueError(
            f"Model {type(model).__name__} does not implement shard(group) for tensor parallelism"
        )

    import mlx.nn.layers.distributed as mlx_dist

    orig_shard_linear = mlx_dist.shard_linear
    orig_shard_inplace = mlx_dist.shard_inplace
    utq_lin_cls = _get_utq_mlx_linear_cls()
    utq_moe_cls = _get_utq_mlx_switch_glu_cls()

    tp_world = int(grp.size())
    rank = int(grp.rank())

    for path, sub in model.named_modules():
        if isinstance(sub, utq_moe_cls):
            if sub._validated_geom is None:
                raise ValueError(
                    f"UTQMLXSwitchGLU {path!r} is already inconsistent before sharding "
                    f"(gate={sub._gate_orig}, up={sub._up_orig}, down={sub._down_orig})"
                )
            _resolve_shard_slices(
                sub._gate_orig[1], sub.gate_padded_out, 1, tp_world, rank, align=32,
                label=f"{path}.gate_proj (all-to-sharded)",
            )
            _resolve_shard_slices(
                sub._up_orig[1], sub.up_padded_out, 1, tp_world, rank, align=32,
                label=f"{path}.up_proj (all-to-sharded)",
            )
            _resolve_shard_slices(
                sub._down_orig[2], sub.down_padded_in, 1, tp_world, rank, align=128,
                label=f"{path}.down_proj (sharded-to-all)",
            )
        elif isinstance(sub, utq_lin_cls):
            if (
                int(sub.trellis.ndim) != 3
                or int(sub.trellis.shape[0]) * 32 != sub.padded_out
                or int(sub.trellis.shape[1]) * 8 != sub.padded_in
                or int(sub.s_row.shape[0]) != sub.padded_out
                or int(sub.s_u.shape[0]) != sub.padded_in // 32
            ):
                raise ValueError(
                    f"UTQMLXLinear {path!r} has inconsistent pre-shard tensor shapes "
                    f"(trellis={tuple(sub.trellis.shape)}, scales={tuple(sub.s_row.shape)}, "
                    f"signs={tuple(sub.s_u.shape)}, padded=({sub.padded_out}, {sub.padded_in}))"
                )

    snapshot: list[tuple[Any, dict[str, Any], dict[str, Any]]] = []
    seen_mods: set[int] = set()
    for _, sub in model.named_modules():
        if id(sub) in seen_mods:
            continue
        seen_mods.add(id(sub))
        orig_items = dict(sub.items())
        if isinstance(sub, utq_moe_cls):
            for bkey in ("gate_bias", "up_bias", "down_bias"):
                if bkey in orig_items:
                    orig_items[bkey] = mx.array(orig_items[bkey])
        snapshot.append((sub, orig_items, dict(sub.__dict__)))

    def _restore_snapshot() -> None:
        for sub, orig_items, orig_dict in snapshot:
            dict.clear(sub)
            dict.update(sub, orig_items)
            sub.__dict__.clear()
            sub.__dict__.update(orig_dict)

    def _utq_shard_linear(
        module: Any,
        sharding: str,
        *,
        segments: Any = 1,
        group: Any = None,
    ) -> Any:
        if isinstance(module, utq_lin_cls):
            return module.shard(
                sharding,
                segments=segments,
                group=group,
                all_reduce=(sharding == "sharded-to-all"),
                inplace=False,
            )
        if any(cls.__name__ == "UTQMLXFusedLinear" for cls in type(module).__mro__) and hasattr(module, "parts"):
            raise NotImplementedError(
                "Tensor-parallel sharding is not yet supported for fused UTQMLXFusedLinear projections"
            )
        return orig_shard_linear(module, sharding, segments=segments, group=group)

    def _utq_shard_inplace(
        module: Any,
        sharding: Any,
        *,
        segments: Any = 1,
        group: Any = None,
    ) -> None:
        if isinstance(module, _UTQSwitchProjHandle):
            if not isinstance(sharding, str):
                raise ValueError(
                    f"UTQMLXSwitchGLU.{module.role}_proj shard_inplace requires "
                    "'all-to-sharded' or 'sharded-to-all'"
                )
            module.owner.shard_projection(
                module.role,
                sharding,
                segments=segments,
                group=group,
                all_reduce=False,
                _from_shard_inplace=True,
            )
            return
        if isinstance(module, utq_lin_cls):
            if not isinstance(sharding, str):
                raise ValueError(
                    "UTQMLXLinear shard_inplace only supports 'all-to-sharded' or 'sharded-to-all'"
                )
            module.shard(
                sharding,
                segments=segments,
                group=group,
                all_reduce=False,
                inplace=True,
                _from_shard_inplace=True,
            )
            return
        orig_shard_inplace(module, sharding, segments=segments, group=group)

    namespaces: list[dict[str, Any]] = [mlx_dist.__dict__]
    seen_ns: set[int] = {id(mlx_dist.__dict__)}

    def _add_ns(ns: Any) -> None:
        if isinstance(ns, dict) and id(ns) not in seen_ns:
            seen_ns.add(id(ns))
            namespaces.append(ns)

    for _, sub in model.named_modules():
        shard_attr = getattr(sub, "shard", None)
        if callable(shard_attr):
            fn_globs = getattr(getattr(shard_attr, "__func__", shard_attr), "__globals__", None)
            _add_ns(fn_globs)
            for cls in type(sub).__mro__:
                mod_obj = sys.modules.get(cls.__module__)
                if mod_obj is not None:
                    _add_ns(mod_obj.__dict__)

    patched: list[tuple[dict[str, Any], str, Any]] = []
    try:
        for ns in namespaces:
            if ns.get("shard_linear") is orig_shard_linear:
                patched.append((ns, "shard_linear", orig_shard_linear))
                ns["shard_linear"] = _utq_shard_linear
            if ns.get("shard_inplace") is orig_shard_inplace:
                patched.append((ns, "shard_inplace", orig_shard_inplace))
                ns["shard_inplace"] = _utq_shard_inplace

        model.shard(grp)

        rewire_linears: list[tuple[str, Any]] = []
        for path, sub in model.named_modules():
            if isinstance(sub, utq_lin_cls):
                if (
                    int(sub.trellis.ndim) != 3
                    or int(sub.trellis.shape[0]) * 32 != sub.padded_out
                    or int(sub.trellis.shape[1]) * 8 != sub.padded_in
                    or int(sub.s_row.shape[0]) != sub.padded_out
                    or int(sub.s_u.shape[0]) != sub.padded_in // 32
                ):
                    raise ValueError(
                        f"UTQMLXLinear {path!r} has inconsistent post-shard tensor shapes "
                        f"(trellis={tuple(sub.trellis.shape)}, scales={tuple(sub.s_row.shape)}, "
                        f"signs={tuple(sub.s_u.shape)}, padded=({sub.padded_out}, {sub.padded_in}))"
                    )
                if sub._all_reduce_group is None:
                    rewire_linears.append((path, sub))
            elif isinstance(sub, utq_moe_cls):
                if sub._validated_geom is None:
                    raise ValueError(
                        f"UTQMLXSwitchGLU {path!r} was left partially sharded "
                        f"(gate={sub._gate_orig}, up={sub._up_orig}, down={sub._down_orig})"
                    )
    except BaseException:
        _restore_snapshot()
        raise
    finally:
        for ns, attr, orig_val in reversed(patched):
            ns[attr] = orig_val

    for _, sub in model.named_modules():
        holder = getattr(sub, "_utq_sibling_scope", None)
        if holder is not None:
            for g in holder.groups:
                g.clear()
            holder.groups = ()
        if isinstance(sub, utq_lin_cls):
            sub._detach_sibling_groups()

    _wire_sibling_groups(rewire_linears, model=model)
    snapshot.clear()
    mx.eval(model.parameters())
    mx.clear_cache()
    gc.collect()
    return model
