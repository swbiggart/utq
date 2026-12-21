# SPDX-License-Identifier: Apache-2.0
"""Shared constants, stdlib env helpers, lazy MLX loader, and opaque caches for `utq.mlx`."""
from __future__ import annotations

from contextvars import ContextVar
import math
import struct
import sys
import weakref
from typing import Any

from .._core.env import env_bool, env_str

# A host with a pinned adapter defers optimization until its whole model passes validation.
_STANDALONE_FAST_PATHS = ContextVar("utq_standalone_fast_paths", default=True)
_CACHED_MLX: tuple[Any, Any] | None = None
_dget = dict.get
_TRUE_ENV_TOKENS = frozenset({"1", "true", "yes", "on"})

# Only unmodified registered classes may bypass getattr and __getitem__ with raw dict access.
_RAW_LINEAR_META: tuple[type, Any] | None = None
_ORIG_UTQ_LINEAR_CALL: Any = None
_RAW_MOE_META: tuple[type, Any] | None = None
_MOE_RAW_KEYS = frozenset({
    "gate_trellis", "gate_s_row", "gate_s_u",
    "up_trellis", "up_s_row", "up_s_u",
    "down_trellis", "down_s_row", "down_s_u",
    "_gate_orig", "_up_orig", "_down_orig",
    "get",
})


def _capture_raw_meta(cls: type) -> tuple[type, Any] | None:
    if not issubclass(cls, dict):
        return None
    return (cls, getattr(cls, "__getattr__", None))


def _linear_raw_attr_ok(mod: Any) -> bool:
    meta = _RAW_LINEAR_META
    if meta is None or type(mod) is not meta[0]:
        return False
    cls = meta[0]
    if (
        getattr(cls, "__getattr__", None) is not meta[1]
        or getattr(cls, "__getattribute__", None) is not dict.__getattribute__
        or getattr(cls, "get", None) is not dict.get
    ):
        return False
    cd = cls.__dict__
    if "trellis" in cd or "s_row" in cd or "s_u" in cd:
        return False
    md = mod.__dict__
    return "trellis" not in md and "s_row" not in md and "s_u" not in md and "get" not in md


def _linear_raw_item_ok(mod: Any) -> bool:
    meta = _RAW_LINEAR_META
    if meta is None or type(mod) is not meta[0]:
        return False
    cls = meta[0]
    return (
        getattr(cls, "__getitem__", None) is dict.__getitem__
        and getattr(cls, "__contains__", None) is dict.__contains__
    )


def _moe_raw_attr_ok(mod: Any) -> bool:
    meta = _RAW_MOE_META
    if meta is None or type(mod) is not meta[0]:
        return False
    cls = meta[0]
    if (
        getattr(cls, "__getattr__", None) is not meta[1]
        or getattr(cls, "__getattribute__", None) is not dict.__getattribute__
        or getattr(cls, "get", None) is not dict.get
    ):
        return False
    return mod.__dict__.keys().isdisjoint(_MOE_RAW_KEYS) and cls.__dict__.keys().isdisjoint(_MOE_RAW_KEYS)


def _moe_raw_item_ok(mod: Any) -> bool:
    meta = _RAW_MOE_META
    if meta is None or type(mod) is not meta[0]:
        return False
    cls = meta[0]
    return (
        getattr(cls, "__getitem__", None) is dict.__getitem__
        and getattr(cls, "__contains__", None) is dict.__contains__
    )


def _lin_tensors(mod: Any) -> tuple[Any, Any, Any]:
    """Read `(trellis, s_row, s_u)` using C dict lookup on stock `UTQMLXLinear`, else standard `getattr`."""
    if _linear_raw_attr_ok(mod):
        tw = _dget(mod, "trellis")
        sr = _dget(mod, "s_row")
        su = _dget(mod, "s_u")
        if tw is not None and sr is not None and su is not None:
            return tw, sr, su
    return mod.trellis, mod.s_row, mod.s_u


def _lin_su(mod: Any) -> Any:
    """Read `s_u` using C dict lookup on stock `UTQMLXLinear`, else standard `getattr`."""
    if _linear_raw_attr_ok(mod):
        su = _dget(mod, "s_u")
        if su is not None:
            return su
    return mod.s_u


def _lin_opt_bias(mod: Any) -> Any:
    """Read optional `bias` using C dict lookup on stock `UTQMLXLinear`, else standard mapping lookup."""
    if _linear_raw_item_ok(mod):
        return _dget(mod, "bias")
    return mod["bias"] if "bias" in mod else None


def _moe_opt_bias(mod: Any, key: str) -> Any:
    """Read optional MoE bias using C dict lookup on stock `UTQMLXSwitchGLU`, else standard mapping lookup."""
    if _moe_raw_item_ok(mod):
        return _dget(mod, key)
    return mod[key] if key in mod else None


def _moe_tensors(mod: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    """Read all 9 MoE tensors via C dict lookup on stock `UTQMLXSwitchGLU`, else standard `getattr`."""
    if _moe_raw_attr_ok(mod):
        gw, gsr, gsu = _dget(mod, "gate_trellis"), _dget(mod, "gate_s_row"), _dget(mod, "gate_s_u")
        uw, usr, usu = _dget(mod, "up_trellis"), _dget(mod, "up_s_row"), _dget(mod, "up_s_u")
        dw, dsr, dsu = _dget(mod, "down_trellis"), _dget(mod, "down_s_row"), _dget(mod, "down_s_u")
        if (
            gw is not None and gsr is not None and gsu is not None
            and uw is not None and usr is not None and usu is not None
            and dw is not None and dsr is not None and dsu is not None
        ):
            return gw, gsr, gsu, uw, usr, usu, dw, dsr, dsu
    return (
        mod.gate_trellis, mod.gate_s_row, mod.gate_s_u,
        mod.up_trellis, mod.up_s_row, mod.up_s_u,
        mod.down_trellis, mod.down_s_row, mod.down_s_u,
    )


def _moe_origs(mod: Any) -> tuple[Any, Any, Any]:
    """Read `(_gate_orig, _up_orig, _down_orig)` via C dict lookup on stock `UTQMLXSwitchGLU`, else `getattr`."""
    if _moe_raw_attr_ok(mod):
        go, uo, do = _dget(mod, "_gate_orig"), _dget(mod, "_up_orig"), _dget(mod, "_down_orig")
        if go is not None and uo is not None and do is not None:
            return go, uo, do
    return mod._gate_orig, mod._up_orig, mod._down_orig

# Switch from batched GEMV to prefill when both the row and MoE occupancy thresholds hold.
DEFAULT_PREFILL_THRESHOLD = 16
DEFAULT_MOE_PREFILL_MIN_SLOTS_PER_EXPERT = 2.0
# Bound the transient workspace for single-chunk dequantization and larger streamed projections.
DEFAULT_PREFILL_MAX_DEQUANT_BYTES = 128 * 1024 * 1024
DEFAULT_PREFILL_STREAM_CHUNK_BYTES = 96 * 1024 * 1024
DEFAULT_MLX_CORS_ORIGINS: tuple[str, ...] = ("http://localhost", "http://127.0.0.1")


def _pkg() -> Any:
    """Return the `utq.mlx` package module so monkeypatches on `utq.mlx.*` apply cleanly."""
    return sys.modules["utq.mlx"]


def _env_flag(name: str) -> bool:
    return env_bool(name, default=False)


def _exact_fp32_enabled(exact_fp32: bool | None) -> bool:
    if exact_fp32 is not None:
        return bool(exact_fp32)
    raw = env_str("UTQ_MLX_EXACT_FP32")
    return raw is not None and raw.lower() in _TRUE_ENV_TOKENS


def _validate_strict_bounds(strict_bounds: bool | str) -> bool | str:
    if isinstance(strict_bounds, bool):
        return strict_bounds
    if strict_bounds == "prefill":
        return "prefill"
    raise ValueError(
        f"Unsupported strict_bounds={strict_bounds!r} (expected True, False, or 'prefill')"
    )


def _float_to_u32(val: float) -> int:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite float parameter, got {val!r}")
    return int(struct.unpack("<I", struct.pack("<f", fval))[0])


def _require_mlx() -> tuple[Any, Any]:
    global _CACHED_MLX
    if _CACHED_MLX is not None:
        return _CACHED_MLX
    from .kernels import _configure_ultra_mlx_cmd_batch

    _configure_ultra_mlx_cmd_batch()
    try:
        import mlx.core as mx
        import mlx.nn as nn
    except ImportError as exc:
        raise ImportError(
            "Apple Silicon MLX (`mlx`) is required for `utq.mlx`. "
            'Install on macOS Apple Silicon with: pip install "utq[mlx]"'
        ) from exc
    if not mx.metal.is_available():
        raise RuntimeError(
            "UTQ MLX plugin requires an Apple Silicon Metal GPU (`mx.metal.is_available() == False`)."
        )
    _CACHED_MLX = (mx, nn)
    return _CACHED_MLX


class _FastPlanBox:
    """Opaque box holding a cached decode dispatch tuple out of `mlx.nn.Module.parameters()`.

    Stores weakrefs to array objects referenced in `key` so GC-reused `id()` addresses cannot
    collide with replaced tensors.
    """

    __slots__ = ("key", "plan", "refs")

    def __init__(self) -> None:
        self.key: tuple[Any, ...] | None = None
        self.plan: tuple[Any, ...] | None = None
        self.refs: tuple[Any, ...] = ()

    def matches(self, key: tuple[Any, ...], *objs: Any) -> bool:
        if self.plan is None or self.key != key or len(self.refs) != len(objs):
            return False
        for ref, obj in zip(self.refs, objs):
            if ref() is not obj:
                return False
        return True

    def store(self, key: tuple[Any, ...], plan: tuple[Any, ...], *objs: Any) -> None:
        self.key = key
        self.plan = plan
        self.refs = tuple(weakref.ref(obj) for obj in objs)

    def clear(self) -> None:
        self.key = None
        self.plan = None
        self.refs = ()


class _LinearPlanBox:
    """Zero-allocation flat-slot plan box for `UTQMLXLinear` C=1 and exact-verify decode."""

    __slots__ = (
        "plan",
        "r0", "r1", "r2",
        "sh0", "sh1", "sh2",
        "m_tot", "b_tok", "xdt", "lay", "acc_half",
        "cb", "r_x2", "out_f", "in_f", "pad_in", "pad_out", "ultra",
    )

    def __init__(self) -> None:
        self.plan: tuple[Any, ...] | None = None
        self.r0: Any = None
        self.r1: Any = None
        self.r2: Any = None
        self.sh0: Any = None
        self.sh1: Any = None
        self.sh2: Any = None
        self.m_tot = 0
        self.b_tok = 0
        self.xdt: Any = None
        self.lay: Any = None
        self.acc_half = -1
        self.cb = -1
        self.r_x2 = -1
        self.out_f = -1
        self.in_f = -1
        self.pad_in = -1
        self.pad_out = -1
        self.ultra: Any = None

    def matches_linear(
        self,
        tw: Any, sr: Any, su: Any,
        m_tot: int, b_tok: int, xdt: Any, lay: Any, acc_half: int,
        cb: int, r_x2: int, out_f: int, in_f: int, pad_in: int, pad_out: int, ultra: Any,
    ) -> bool:
        return (
            self.plan is not None
            and self.r0() is tw
            and self.r1() is sr
            and self.r2() is su
            and tw.shape == self.sh0
            and sr.shape == self.sh1
            and su.shape == self.sh2
            and self.m_tot == m_tot
            and self.b_tok == b_tok
            and self.xdt == xdt
            and self.lay == lay
            and self.acc_half == acc_half
            and self.cb == cb
            and self.r_x2 == r_x2
            and self.out_f == out_f
            and self.in_f == in_f
            and self.pad_in == pad_in
            and self.pad_out == pad_out
            and self.ultra == ultra
        )

    def store_linear(
        self,
        plan: tuple[Any, ...],
        tw: Any, sr: Any, su: Any,
        m_tot: int, b_tok: int, xdt: Any, lay: Any, acc_half: int,
        cb: int, r_x2: int, out_f: int, in_f: int, pad_in: int, pad_out: int, ultra: Any,
    ) -> None:
        self.plan = plan
        self.r0 = weakref.ref(tw)
        self.r1 = weakref.ref(sr)
        self.r2 = weakref.ref(su)
        self.sh0 = tw.shape
        self.sh1 = sr.shape
        self.sh2 = su.shape
        self.m_tot = m_tot
        self.b_tok = b_tok
        self.xdt = xdt
        self.lay = lay
        self.acc_half = acc_half
        self.cb = cb
        self.r_x2 = r_x2
        self.out_f = out_f
        self.in_f = in_f
        self.pad_in = pad_in
        self.pad_out = pad_out
        self.ultra = ultra

    def clear(self) -> None:
        self.plan = None
        self.r0 = None
        self.r1 = None
        self.r2 = None


class _FusedPlanBox:
    """Zero-allocation flat-slot plan box for 2-way/3-way `_FusedSiblingGroup` dispatch."""

    __slots__ = (
        "plan", "nm", "m_tot", "b_tok", "xdt", "acc_half", "ultra",
        "r00", "r01", "r02", "sh00", "sh01", "sh02", "sc0",
        "r10", "r11", "r12", "sh10", "sh11", "sh12", "sc1",
        "r20", "r21", "r22", "sh20", "sh21", "sh22", "sc2",
    )

    def __init__(self) -> None:
        self.plan: tuple[Any, ...] | None = None
        self.nm = 0
        self.m_tot = 0
        self.b_tok = 0
        self.xdt: Any = None
        self.acc_half = -1
        self.ultra: Any = None
        self.r00 = self.r01 = self.r02 = None
        self.sh00 = self.sh01 = self.sh02 = self.sc0 = None
        self.r10 = self.r11 = self.r12 = None
        self.sh10 = self.sh11 = self.sh12 = self.sc1 = None
        self.r20 = self.r21 = self.r22 = None
        self.sh20 = self.sh21 = self.sh22 = self.sc2 = None

    def matches_fused(
        self,
        members: tuple[Any, ...],
        m_tot: int, b_tok: int, xdt: Any, acc_half: int, ultra: Any,
    ) -> bool:
        nm = len(members)
        if (
            self.plan is None
            or self.nm != nm
            or self.m_tot != m_tot
            or self.b_tok != b_tok
            or self.xdt != xdt
            or self.acc_half != acc_half
            or self.ultra != ultra
        ):
            return False
        m0 = members[0]
        tw0, sr0, su0 = _lin_tensors(m0)
        sc0 = self.sc0
        if not (
            self.r00() is tw0 and self.r01() is sr0 and self.r02() is su0
            and tw0.shape == self.sh00 and sr0.shape == self.sh01 and su0.shape == self.sh02
            and m0.codebook_id == sc0[0] and m0.rate_x2 == sc0[1]
            and m0.out_features == sc0[2] and m0.in_features == sc0[3]
            and m0.padded_in == sc0[4] and m0.padded_out == sc0[5]
            and m0.exact_fp32 == sc0[6] and getattr(m0, "_layout", "canonical") == sc0[7]
        ):
            return False
        m1 = members[1]
        tw1, sr1, su1 = _lin_tensors(m1)
        sc1 = self.sc1
        if not (
            self.r10() is tw1 and self.r11() is sr1 and self.r12() is su1
            and tw1.shape == self.sh10 and sr1.shape == self.sh11 and su1.shape == self.sh12
            and m1.codebook_id == sc1[0] and m1.rate_x2 == sc1[1]
            and m1.out_features == sc1[2] and m1.in_features == sc1[3]
            and m1.padded_in == sc1[4] and m1.padded_out == sc1[5]
            and m1.exact_fp32 == sc1[6] and getattr(m1, "_layout", "canonical") == sc1[7]
        ):
            return False
        if nm == 3:
            m2 = members[2]
            tw2, sr2, su2 = _lin_tensors(m2)
            sc2 = self.sc2
            return (
                self.r20() is tw2 and self.r21() is sr2 and self.r22() is su2
                and tw2.shape == self.sh20 and sr2.shape == self.sh21 and su2.shape == self.sh22
                and m2.codebook_id == sc2[0] and m2.rate_x2 == sc2[1]
                and m2.out_features == sc2[2] and m2.in_features == sc2[3]
                and m2.padded_in == sc2[4] and m2.padded_out == sc2[5]
                and m2.exact_fp32 == sc2[6] and getattr(m2, "_layout", "canonical") == sc2[7]
            )
        return True

    def store_fused(
        self,
        plan: tuple[Any, ...],
        members: tuple[Any, ...],
        m_tot: int, b_tok: int, xdt: Any, acc_half: int, ultra: Any,
    ) -> None:
        self.plan = plan
        self.nm = len(members)
        self.m_tot = m_tot
        self.b_tok = b_tok
        self.xdt = xdt
        self.acc_half = acc_half
        self.ultra = ultra
        m0 = members[0]
        tw0, sr0, su0 = _lin_tensors(m0)
        self.r00, self.r01, self.r02 = weakref.ref(tw0), weakref.ref(sr0), weakref.ref(su0)
        self.sh00, self.sh01, self.sh02 = tw0.shape, sr0.shape, su0.shape
        self.sc0 = (
            m0.codebook_id, m0.rate_x2, m0.out_features, m0.in_features,
            m0.padded_in, m0.padded_out, m0.exact_fp32, getattr(m0, "_layout", "canonical"),
        )
        m1 = members[1]
        tw1, sr1, su1 = _lin_tensors(m1)
        self.r10, self.r11, self.r12 = weakref.ref(tw1), weakref.ref(sr1), weakref.ref(su1)
        self.sh10, self.sh11, self.sh12 = tw1.shape, sr1.shape, su1.shape
        self.sc1 = (
            m1.codebook_id, m1.rate_x2, m1.out_features, m1.in_features,
            m1.padded_in, m1.padded_out, m1.exact_fp32, getattr(m1, "_layout", "canonical"),
        )
        if len(members) == 3:
            m2 = members[2]
            tw2, sr2, su2 = _lin_tensors(m2)
            self.r20, self.r21, self.r22 = weakref.ref(tw2), weakref.ref(sr2), weakref.ref(su2)
            self.sh20, self.sh21, self.sh22 = tw2.shape, sr2.shape, su2.shape
            self.sc2 = (
                m2.codebook_id, m2.rate_x2, m2.out_features, m2.in_features,
                m2.padded_in, m2.padded_out, m2.exact_fp32, getattr(m2, "_layout", "canonical"),
            )
        else:
            self.r20 = self.r21 = self.r22 = None
            self.sh20 = self.sh21 = self.sh22 = self.sc2 = None

    def clear(self) -> None:
        self.plan = None
        self.nm = 0
        self.r00 = self.r01 = self.r02 = None
        self.r10 = self.r11 = self.r12 = None
        self.r20 = self.r21 = self.r22 = None


class _MoePlanBox:
    """Zero-allocation flat-slot plan box for `UTQMLXSwitchGLU` C=1 decode."""

    __slots__ = (
        "plan", "xdt", "top_k", "ultra", "geom_sig",
        "rgw", "rgsr", "rgsu", "ruw", "rusr", "rusu", "rdw", "rdsr", "rdsu",
        "sh_gw", "sh_gsr", "sh_gsu", "sh_uw", "sh_usr", "sh_usu", "sh_dw", "sh_dsr", "sh_dsu",
        "sc",
    )

    def __init__(self) -> None:
        self.plan: tuple[Any, ...] | None = None
        self.xdt: Any = None
        self.top_k = 0
        self.ultra: Any = None
        self.geom_sig: Any = None
        self.rgw = self.rgsr = self.rgsu = None
        self.ruw = self.rusr = self.rusu = None
        self.rdw = self.rdsr = self.rdsu = None
        self.sh_gw = self.sh_gsr = self.sh_gsu = None
        self.sh_uw = self.sh_usr = self.sh_usu = None
        self.sh_dw = self.sh_dsr = self.sh_dsu = None
        self.sc: tuple[Any, ...] | None = None

    def matches_moe(
        self,
        mod: Any, xdt: Any, top_k: int, ultra: Any,
        gw: Any, gsr: Any, gsu: Any,
        uw: Any, usr: Any, usu: Any,
        dw: Any, dsr: Any, dsu: Any,
    ) -> bool:
        sc = self.sc
        if self.plan is None or sc is None:
            return False
        g_orig, u_orig, d_orig = _moe_origs(mod)
        return (
            self.xdt == xdt
            and self.top_k == top_k
            and self.ultra == ultra
            and self.geom_sig is mod._geom_sig
            and self.rgw() is gw and self.rgsr() is gsr and self.rgsu() is gsu
            and self.ruw() is uw and self.rusr() is usr and self.rusu() is usu
            and self.rdw() is dw and self.rdsr() is dsr and self.rdsu() is dsu
            and gw.shape == self.sh_gw and gsr.shape == self.sh_gsr and gsu.shape == self.sh_gsu
            and uw.shape == self.sh_uw and usr.shape == self.sh_usr and usu.shape == self.sh_usu
            and dw.shape == self.sh_dw and dsr.shape == self.sh_dsr and dsu.shape == self.sh_dsu
            and mod._layout == sc[0]
            and g_orig == sc[1]
            and u_orig == sc[2]
            and d_orig == sc[3]
            and mod.gate_padded_out == sc[4] and mod.gate_padded_in == sc[5]
            and mod.up_padded_out == sc[6] and mod.up_padded_in == sc[7]
            and mod.down_padded_out == sc[8] and mod.down_padded_in == sc[9]
            and mod.gate_rate_x2 == sc[10] and mod.up_rate_x2 == sc[11] and mod.down_rate_x2 == sc[12]
            and mod.gate_codebook_id == sc[13] and mod.up_codebook_id == sc[14] and mod.down_codebook_id == sc[15]
            and mod.act_mode == sc[16] and mod.swiglu_limit == sc[17]
            and mod.linear_beta == sc[18] and mod._custom_activation == sc[19]
        )

    def store_moe(
        self,
        plan: tuple[Any, ...],
        mod: Any, xdt: Any, top_k: int, ultra: Any,
        gw: Any, gsr: Any, gsu: Any,
        uw: Any, usr: Any, usu: Any,
        dw: Any, dsr: Any, dsu: Any,
    ) -> None:
        self.plan = plan
        self.xdt = xdt
        self.top_k = top_k
        self.ultra = ultra
        self.geom_sig = mod._geom_sig
        self.rgw, self.rgsr, self.rgsu = weakref.ref(gw), weakref.ref(gsr), weakref.ref(gsu)
        self.ruw, self.rusr, self.rusu = weakref.ref(uw), weakref.ref(usr), weakref.ref(usu)
        self.rdw, self.rdsr, self.rdsu = weakref.ref(dw), weakref.ref(dsr), weakref.ref(dsu)
        self.sh_gw, self.sh_gsr, self.sh_gsu = gw.shape, gsr.shape, gsu.shape
        self.sh_uw, self.sh_usr, self.sh_usu = uw.shape, usr.shape, usu.shape
        self.sh_dw, self.sh_dsr, self.sh_dsu = dw.shape, dsr.shape, dsu.shape
        g_orig, u_orig, d_orig = _moe_origs(mod)
        self.sc = (
            mod._layout,
            g_orig,
            u_orig,
            d_orig,
            mod.gate_padded_out, mod.gate_padded_in,
            mod.up_padded_out, mod.up_padded_in,
            mod.down_padded_out, mod.down_padded_in,
            mod.gate_rate_x2, mod.up_rate_x2, mod.down_rate_x2,
            mod.gate_codebook_id, mod.up_codebook_id, mod.down_codebook_id,
            mod.act_mode, mod.swiglu_limit, mod.linear_beta, mod._custom_activation,
        )

    def clear(self) -> None:
        self.plan = None
        self.geom_sig = None
        self.sc = None
        self.rgw = self.rgsr = self.rgsu = None
        self.ruw = self.rusr = self.rusu = None
        self.rdw = self.rdsr = self.rdsu = None


class _LazyWeightBox:
    """Opaque box holding an on-demand materialized weight out of `mlx.nn.Module.parameters()`."""

    __slots__ = ("value",)

    def __init__(self) -> None:
        self.value: Any = None


class _ParamsCache:
    """Opaque wrapper around a small uint32 param-array dict (kept out of mlx.nn.Module parameters)."""

    __slots__ = ("_d",)

    def __init__(self) -> None:
        self._d: dict[tuple[Any, ...], Any] = {}

    def get_or_make(self, mx: Any, key: tuple[Any, ...], vals: list[int]) -> Any:
        arr = self._d.get(key)
        if arr is None:
            arr = mx.array(vals, dtype=mx.uint32)
            if len(self._d) < 32:
                self._d[key] = arr
        return arr
