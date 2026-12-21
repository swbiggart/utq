# SPDX-License-Identifier: Apache-2.0
"""Parent-scoped `signs_alias` sibling rotation reuse and fused C=1 multi-output dispatch."""
from __future__ import annotations

import weakref
from contextlib import contextmanager
from typing import Any

from ..pack import valid_bpw_codebook
from . import _state as _state_mod
from ._state import _FusedPlanBox, _ParamsCache, _exact_fp32_enabled, _lin_opt_bias, _lin_su, _lin_tensors, _pkg
from .kernels import _choose_c1_geometry, _get_kernels, _get_lut_f16
from .layout import _get_lm_kernels

_SCOPED_PARENT_CLS_CACHE: dict[type, type] = {}


class _SharedRotGroup:
    """Parent-scoped `x_rot` sharing across `signs_alias` sibling projections for `M >= 2`.

    Inactive (`_depth == 0`) outside a parent module call or explicit `_sibling_fusion_scope`,
    so direct external calls with in-place mutated arrays (`x += 1`, `x *= 2`, `x[...] = v`)
    never hit a stale cache.
    """

    __slots__ = ("size", "_depth", "x_ref", "cache_tag", "x_rot", "remaining")

    def __init__(self, size: int) -> None:
        self.size = int(size)
        self._depth = 0
        self.x_ref: Any = None
        self.cache_tag: Any = None
        self.x_rot: Any = None
        self.remaining = 0

    @property
    def active(self) -> bool:
        return self._depth > 0

    def enter_scope(self) -> None:
        self._depth += 1
        self.clear()

    def exit_scope(self) -> None:
        self.clear()
        if self._depth > 0:
            self._depth -= 1

    def get_or_compute(self, x_key: Any, cache_tag: Any, compute_fn: Any) -> Any:
        if self._depth <= 0 or x_key is None or self.size <= 1:
            return compute_fn()
        if self.x_ref is x_key and self.cache_tag == cache_tag and self.x_rot is not None:
            res = self.x_rot
            self.remaining -= 1
            if self.remaining <= 0:
                self.clear()
            return res
        self.clear()
        res = compute_fn()
        self.x_ref = x_key
        self.cache_tag = cache_tag
        self.x_rot = res
        self.remaining = self.size - 1
        return res

    def clear(self) -> None:
        self.x_ref = None
        self.cache_tag = None
        self.x_rot = None
        self.remaining = 0


class _FusedSiblingGroup:
    """Parent-scoped zero-copy fused C=1 multi-output dispatch for sibling projections.

    Inactive (`_depth == 0`) outside a parent module call or explicit `_sibling_fusion_scope`,
    preventing stale cached outputs across external calls with in-place array mutation.
    Assumes the parent module does not mutate the shared input tensor in-place between
    sibling projection calls within the same forward invocation.
    """

    __slots__ = (
        "members",
        "_depth",
        "x_ref",
        "pending",
        "pending_acc",
        "pending_sigs",
        "pending_refs",
        "params_cache",
        "_fast_box",
        "_exact_boxes",
    )

    def __init__(self, members: list[Any]) -> None:
        self.members = tuple(members)
        self._depth = 0
        self.x_ref: Any = None
        self.pending: dict[int, Any] = {}
        self.pending_acc: int = -1
        self.pending_sigs: dict[int, tuple[Any, ...]] = {}
        self.pending_refs: dict[int, tuple[Any, ...]] = {}
        self.params_cache = _ParamsCache()
        self._fast_box = _FusedPlanBox()
        self._exact_boxes: dict[int, _FusedPlanBox] = {}

    @property
    def active(self) -> bool:
        return self._depth > 0

    def enter_scope(self) -> None:
        self._depth += 1
        self.clear()

    def exit_scope(self) -> None:
        self.clear()
        if self._depth > 0:
            self._depth -= 1

    def clear(self) -> None:
        self.x_ref = None
        self.pending.clear()
        self.pending_acc = -1
        self.pending_sigs.clear()
        self.pending_refs.clear()

    @staticmethod
    def member_sig(m: Any) -> tuple[Any, ...]:
        tw, sr, su = _lin_tensors(m)
        return (
            id(tw),
            tw.shape,
            id(sr),
            sr.shape,
            id(su),
            su.shape,
            m.codebook_id,
            m.rate_x2,
            m.out_features,
            m.in_features,
            m.padded_in,
            m.padded_out,
            m.exact_fp32,
            getattr(m, "_layout", "canonical"),
        )

    def store_pending(self, x: Any, acc_half: int, skip_idx: int, outs: tuple[Any, ...]) -> None:
        self.x_ref = x
        self.pending_acc = int(acc_half)
        for idx, (m, out_i) in enumerate(zip(self.members, outs)):
            if idx != skip_idx:
                tw, sr, su = _lin_tensors(m)
                self.pending[idx] = out_i
                self.pending_sigs[idx] = self.member_sig(m)
                self.pending_refs[idx] = (weakref.ref(tw), weakref.ref(sr), weakref.ref(su))

    def matches_pending(self, member: Any, acc_half: int) -> bool:
        idx = member._fused_idx
        if self.pending_acc != int(acc_half) or idx not in self.pending_sigs:
            return False
        if self.pending_sigs[idx] != self.member_sig(member):
            return False
        refs = self.pending_refs.get(idx)
        if refs is None:
            return False
        tw, sr, su = _lin_tensors(member)
        return refs[0]() is tw and refs[1]() is sr and refs[2]() is su

    def can_fuse(self, leader: Any) -> bool:
        members = self.members
        n = len(members)
        if n == 2:
            m0, m1 = members
            su0 = _lin_su(leader)
            r0 = leader.rate_x2
            c0 = leader.codebook_id
            k0 = leader.in_features
            pk0 = leader.padded_in
            ex0 = leader.exact_fp32
            lay0 = getattr(leader, "_layout", "canonical")
            return (
                _lin_su(m0) is su0
                and _lin_su(m1) is su0
                and m0.rate_x2 == r0 and m1.rate_x2 == r0
                and m0.codebook_id == c0 and m1.codebook_id == c0
                and m0.in_features == k0 and m1.in_features == k0
                and m0.padded_in == pk0 and m1.padded_in == pk0
                and m0.exact_fp32 == ex0 and m1.exact_fp32 == ex0
                and getattr(m0, "_layout", "canonical") == lay0
                and getattr(m1, "_layout", "canonical") == lay0
            )
        if n == 3:
            m0, m1, m2 = members
            su0 = _lin_su(leader)
            r0 = leader.rate_x2
            c0 = leader.codebook_id
            k0 = leader.in_features
            pk0 = leader.padded_in
            ex0 = leader.exact_fp32
            lay0 = getattr(leader, "_layout", "canonical")
            return (
                _lin_su(m0) is su0
                and _lin_su(m1) is su0
                and _lin_su(m2) is su0
                and m0.rate_x2 == r0 and m1.rate_x2 == r0 and m2.rate_x2 == r0
                and m0.codebook_id == c0 and m1.codebook_id == c0 and m2.codebook_id == c0
                and m0.in_features == k0 and m1.in_features == k0 and m2.in_features == k0
                and m0.padded_in == pk0 and m1.padded_in == pk0 and m2.padded_in == pk0
                and m0.exact_fp32 == ex0 and m1.exact_fp32 == ex0 and m2.exact_fp32 == ex0
                and getattr(m0, "_layout", "canonical") == lay0
                and getattr(m1, "_layout", "canonical") == lay0
                and getattr(m2, "_layout", "canonical") == lay0
            )
        return False


class _SiblingScopeHolder:
    """Opaque parent-module holder managing sibling fusion scopes (excluded from `nn.Module.parameters()`)."""

    __slots__ = ("groups",)

    def __init__(self, groups: list[Any]) -> None:
        self.groups: tuple[Any, ...] = tuple(groups)

    def add_group(self, grp: Any) -> None:
        if grp is not None and grp not in self.groups:
            self.groups = (*self.groups, grp)

    def enter(self) -> None:
        for grp in self.groups:
            grp.enter_scope()

    def exit(self) -> None:
        for grp in self.groups:
            grp.exit_scope()


def _wrap_parent_sibling_scope(parent_mod: Any, *groups: Any) -> bool:
    """Wrap a parent `mlx.nn.Module` so sibling fusion is active ONLY during its `__call__`."""
    _, nn = _pkg()._require_mlx()
    if not isinstance(parent_mod, nn.Module):
        return False
    valid_groups = [g for g in groups if g is not None]
    if not valid_groups:
        return False

    holder = getattr(parent_mod, "_utq_sibling_scope", None)
    if holder is None:
        orig_cls = type(parent_mod)
        scoped_cls = _SCOPED_PARENT_CLS_CACHE.get(orig_cls)
        if scoped_cls is None:
            class _UTQScopedSiblingParent(orig_cls):  # type: ignore[valid-type, misc]
                def __call__(self, *args: Any, **kwargs: Any) -> Any:
                    scope = getattr(self, "_utq_sibling_scope", None)
                    if scope is None:
                        return super().__call__(*args, **kwargs)
                    scope.enter()
                    try:
                        return super().__call__(*args, **kwargs)
                    finally:
                        scope.exit()

            _UTQScopedSiblingParent.__name__ = orig_cls.__name__
            _UTQScopedSiblingParent.__qualname__ = orig_cls.__qualname__
            _UTQScopedSiblingParent.__module__ = orig_cls.__module__
            _SCOPED_PARENT_CLS_CACHE[orig_cls] = _UTQScopedSiblingParent
            scoped_cls = _UTQScopedSiblingParent
        try:
            parent_mod.__class__ = scoped_cls
        except TypeError:
            return False
        holder = _SiblingScopeHolder(valid_groups)
        parent_mod._utq_sibling_scope = holder
    else:
        for grp in valid_groups:
            holder.add_group(grp)
    return True


@contextmanager
def _sibling_fusion_scope(*items: Any) -> Any:
    """Explicit single-step sibling fusion scope for direct multi-sibling calls with immutable input `x`."""
    groups: list[Any] = []
    for item in items:
        if isinstance(item, (_SharedRotGroup, _FusedSiblingGroup)):
            if item not in groups:
                groups.append(item)
        else:
            for attr in ("_rot_group", "_fused_group"):
                grp = getattr(item, attr, None)
                if grp is not None and grp not in groups:
                    groups.append(grp)
    for grp in groups:
        grp.enter_scope()
    try:
        yield
    finally:
        for grp in groups:
            grp.exit_scope()


def _prepare_fused_siblings_miss(
    members: tuple[Any, ...],
) -> tuple[str, int, int, int, int, Any, list[int], list[int], int, int, tuple[Any, ...]]:
    """Validate live sibling tensors on plan-cache miss and return shared geometry + tensors."""
    m0, m1 = members[0], members[1]
    is_two = len(members) == 2
    lay0 = getattr(m0, "_layout", "canonical")
    for m in members:
        if hasattr(m, "_validate_live_tensors"):
            m._validate_live_tensors()
    cid = m0.codebook_id
    rate_x2 = m0.rate_x2
    pad_k = m0.padded_in
    if pad_k <= 0 or pad_k % 128 != 0:
        raise ValueError(f"Padded K={pad_k} must be a positive multiple of 128")
    if not valid_bpw_codebook(rate_x2, cid):
        raise ValueError(f"Invalid (rate_x2={rate_x2}, codebook_id={cid}) pair")
    orig_k = m0.in_features
    lut_f16 = _get_lut_f16(cid)
    tw0, sr0, su0 = _lin_tensors(m0)
    tw1, sr1, _ = _lin_tensors(m1)
    if is_two:
        n_rts = [int(tw0.shape[0]), int(tw1.shape[0])]
        tensors: tuple[Any, ...] = (su0, tw0, sr0, tw1, sr1)
    else:
        tw2, sr2, _ = _lin_tensors(members[2])
        n_rts = [int(tw0.shape[0]), int(tw1.shape[0]), int(tw2.shape[0])]
        tensors = (su0, tw0, sr0, tw1, sr1, tw2, sr2)
    orig_ns = [int(m.out_features) for m in members]
    sk_tg, nr = _choose_c1_geometry(sum(n_rts), pad_k // 128, rate_x2)
    return lay0, cid, rate_x2, pad_k, orig_k, lut_f16, n_rts, orig_ns, sk_tg, nr, tensors


def _run_c1_fused_siblings(
    x2d: Any,
    out_dtype: Any,
    group: _FusedSiblingGroup,
    *,
    acc_half: int = 1,
) -> tuple[Any, ...]:
    """Dispatch fused 2-output or 3-output C=1 decode kernel across sibling projections."""
    members = group.members
    m0 = members[0]
    m1 = members[1]
    is_two = len(members) == 2
    ultra = _pkg()._IS_ULTRA_GPU
    box = group._fast_box
    if box.matches_fused(members, 1, 1, out_dtype, acc_half, ultra):
        assert box.plan is not None
        kern, lut_f16, p, tpl, grid, tg, oshapes, odtypes = box.plan
        tw0, sr0, su0 = _lin_tensors(m0)
        tw1, sr1, _ = _lin_tensors(m1)
        if is_two:
            return tuple(kern(
                inputs=[x2d, su0, tw0, sr0, tw1, sr1, lut_f16, p],
                template=tpl, grid=grid, threadgroup=tg, output_shapes=oshapes, output_dtypes=odtypes,
            ))
        tw2, sr2, _ = _lin_tensors(members[2])
        return tuple(kern(
            inputs=[x2d, su0, tw0, sr0, tw1, sr1, tw2, sr2, lut_f16, p],
            template=tpl, grid=grid, threadgroup=tg, output_shapes=oshapes, output_dtypes=odtypes,
        ))

    lay0, cid, rate_x2, pad_k, orig_k, lut_f16, n_rts, orig_ns, sk_tg, nr, tensors = (
        _prepare_fused_siblings_miss(members)
    )
    mx, _ = _pkg()._require_mlx()
    kernels = _get_lm_kernels() if lay0 == "lane_major" else _get_kernels()
    ntgs = [(nr_i + nr - 1) // nr for nr_i in n_rts]
    total_tgs = sum(ntgs)
    tpl = [
        ("CB_ID", cid), ("RATE_X2", rate_x2), ("SK_TG", sk_tg), ("NR", nr),
        ("ACC_HALF", int(acc_half)), ("InT", out_dtype), ("OutT", out_dtype),
    ]
    grid = (total_tgs * sk_tg * 32, 1, 1)
    tg = (sk_tg * 32, 1, 1)

    if is_two:
        p = group.params_cache.get_or_make(
            mx,
            ("c1_2", n_rts[0], orig_ns[0], n_rts[1], orig_ns[1], ntgs[0], pad_k, orig_k),
            [n_rts[0], orig_ns[0], n_rts[1], orig_ns[1], ntgs[0], pad_k, orig_k, 0],
        )
        kern = kernels["dec_c1_2"]
        oshapes = [(1, orig_ns[0]), (1, orig_ns[1])]
        odtypes = [out_dtype, out_dtype]
        box.store_fused((kern, lut_f16, p, tpl, grid, tg, oshapes, odtypes), members, 1, 1, out_dtype, acc_half, ultra)
        return tuple(kern(
            inputs=[x2d, *tensors, lut_f16, p],
            template=tpl, grid=grid, threadgroup=tg, output_shapes=oshapes, output_dtypes=odtypes,
        ))

    ntg01 = ntgs[0] + ntgs[1]
    p = group.params_cache.get_or_make(
        mx,
        ("c1_3", n_rts[0], orig_ns[0], n_rts[1], orig_ns[1], n_rts[2], orig_ns[2], ntgs[0], ntg01, pad_k, orig_k),
        [n_rts[0], orig_ns[0], n_rts[1], orig_ns[1], n_rts[2], orig_ns[2], ntgs[0], ntg01, pad_k, orig_k],
    )
    kern = kernels["dec_c1_3"]
    oshapes = [(1, orig_ns[0]), (1, orig_ns[1]), (1, orig_ns[2])]
    odtypes = [out_dtype, out_dtype, out_dtype]
    box.store_fused((kern, lut_f16, p, tpl, grid, tg, oshapes, odtypes), members, 1, 1, out_dtype, acc_half, ultra)
    return tuple(kern(
        inputs=[x2d, *tensors, lut_f16, p],
        template=tpl, grid=grid, threadgroup=tg, output_shapes=oshapes, output_dtypes=odtypes,
    ))


def _run_c1_fused_linears_direct(mx: Any, utq_linears: list[Any], x: Any, lin_cls: type | None = None) -> list[Any]:
    """Direct C=1 (`B=1, T=1`) sibling dispatch without context-manager or pending-cache churn."""
    xdt = x.dtype
    n_lins = len(utq_linears)
    orig_call = _state_mod._ORIG_UTQ_LINEAR_CALL
    if (
        n_lins in (2, 3)
        and lin_cls is not None
        and orig_call is not None
        and lin_cls.__call__ is orig_call
        and xdt in (mx.bfloat16, mx.float16, mx.float32)
    ):
        l0 = utq_linears[0]
        fg = getattr(l0, "_fused_group", None)
        if fg is not None:
            mems = fg.members
            if len(mems) == n_lins and l0 is mems[0] and utq_linears[1] is mems[1] and (
                n_lins == 2 or utq_linears[2] is mems[2]
            ):
                m1 = mems[1]
                builtin_ok = (
                    type(l0) is lin_cls
                    and type(m1) is lin_cls
                    and "__call__" not in l0.__dict__
                    and "__call__" not in m1.__dict__
                    and l0._all_reduce_group is None
                    and m1._all_reduce_group is None
                )
                if n_lins == 3:
                    m2 = mems[2]
                    builtin_ok = (
                        builtin_ok
                        and type(m2) is lin_cls
                        and "__call__" not in m2.__dict__
                        and m2._all_reduce_group is None
                    )
                if builtin_ok and x.shape[-1] == l0.in_features:
                    if fg.x_ref is not None:
                        fg.clear()
                    acc_half = 0 if _exact_fp32_enabled(l0.exact_fp32) else 1
                    pkg = _pkg()
                    box = fg._fast_box
                    x2d = x.reshape(1, l0.in_features)
                    if box.matches_fused(mems, 1, 1, xdt, acc_half, pkg._IS_ULTRA_GPU):
                        assert box.plan is not None
                        kern, lut_f16, p, tpl, grid, tg, oshapes, odtypes = box.plan
                        tw0, sr0, su0 = _lin_tensors(l0)
                        tw1, sr1, _ = _lin_tensors(m1)
                        if n_lins == 2:
                            fused = kern(
                                inputs=[x2d, su0, tw0, sr0, tw1, sr1, lut_f16, p],
                                template=tpl, grid=grid, threadgroup=tg,
                                output_shapes=oshapes, output_dtypes=odtypes,
                            )
                        else:
                            tw2, sr2, _ = _lin_tensors(mems[2])
                            fused = kern(
                                inputs=[x2d, su0, tw0, sr0, tw1, sr1, tw2, sr2, lut_f16, p],
                                template=tpl, grid=grid, threadgroup=tg,
                                output_shapes=oshapes, output_dtypes=odtypes,
                            )
                    elif fg.can_fuse(l0):
                        fused = pkg._run_c1_fused_siblings(x2d, xdt, fg, acc_half=acc_half)
                    else:
                        fused = None
                    if fused is not None:
                        lead = x.shape[:-1]
                        if n_lins == 2:
                            y0, y1 = fused[0], fused[1]
                            b0 = _lin_opt_bias(l0)
                            if b0 is not None:
                                y0 = y0 + (b0 if b0.dtype == xdt else b0.astype(xdt))
                            b1 = _lin_opt_bias(m1)
                            if b1 is not None:
                                y1 = y1 + (b1 if b1.dtype == xdt else b1.astype(xdt))
                            return [y0.reshape(*lead, l0.out_features), y1.reshape(*lead, m1.out_features)]
                        m2 = mems[2]
                        y0, y1, y2 = fused[0], fused[1], fused[2]
                        b0 = _lin_opt_bias(l0)
                        if b0 is not None:
                            y0 = y0 + (b0 if b0.dtype == xdt else b0.astype(xdt))
                        b1 = _lin_opt_bias(m1)
                        if b1 is not None:
                            y1 = y1 + (b1 if b1.dtype == xdt else b1.astype(xdt))
                        b2 = _lin_opt_bias(m2)
                        if b2 is not None:
                            y2 = y2 + (b2 if b2.dtype == xdt else b2.astype(xdt))
                        return [
                            y0.reshape(*lead, l0.out_features),
                            y1.reshape(*lead, m1.out_features),
                            y2.reshape(*lead, m2.out_features),
                        ]

    with _sibling_fusion_scope(*utq_linears):
        return [lin(x) for lin in utq_linears]


def _wire_sibling_groups(shard_linears: list[tuple[str, Any]], model: Any = None) -> None:
    """Attach parent-scoped `_SharedRotGroup` and `_FusedSiblingGroup` to `s_u`-sharing siblings."""
    from .skeleton import _get_mlx_submodule

    by_parent_su: dict[tuple[str, int], list[Any]] = {}
    for mod_path, lin in shard_linears:
        parent = mod_path.rsplit(".", 1)[0] if "." in mod_path else ""
        by_parent_su.setdefault((parent, id(lin.s_u)), []).append(lin)

    for (parent_path, _), members in by_parent_su.items():
        if len(members) < 2:
            continue
        rot_group: _SharedRotGroup | None = None
        fg: _FusedSiblingGroup | None = None
        k0 = members[0].in_features
        pk0 = members[0].padded_in
        if all(m.in_features == k0 and m.padded_in == pk0 for m in members):
            rot_group = _SharedRotGroup(len(members))
            for m in members:
                m._rot_group = rot_group
        if len(members) in (2, 3):
            cand = _FusedSiblingGroup(members)
            if cand.can_fuse(members[0]):
                fg = cand
                for idx, m in enumerate(members):
                    m._fused_group = fg
                    m._fused_idx = idx
        if model is not None and parent_path and (rot_group is not None or fg is not None):
            parent_mod = _get_mlx_submodule(model, parent_path)
            if parent_mod is not None:
                _wrap_parent_sibling_scope(parent_mod, rot_group, fg)
