# SPDX-License-Identifier: Apache-2.0
"""Drop-in `UTQMLXLinear(mlx.nn.Module)` dense linear module for frozen `utq.v1`."""
from __future__ import annotations

from typing import Any

from ..pack import valid_bpw_codebook
from . import _state as _state_mod
from ._state import _LinearPlanBox, _ParamsCache, _exact_fp32_enabled, _lin_opt_bias, _lin_tensors, _pkg
from .kernels import _choose_c1_geometry, _get_kernels, _get_lut_f16
from .layout import _get_lm_kernels, _prepare_module_trellis
from .siblings import _FusedSiblingGroup, _SharedRotGroup

_UTQ_MLX_LINEAR_CLS: type | None = None
_ORIG_UTQ_LINEAR_CALL: Any = None


def _get_utq_mlx_linear_cls() -> type:
    """Lazily construct and cache `UTQMLXLinear(mlx.nn.Module)`."""
    global _UTQ_MLX_LINEAR_CLS, _ORIG_UTQ_LINEAR_CALL
    if _UTQ_MLX_LINEAR_CLS is not None:
        return _UTQ_MLX_LINEAR_CLS

    mx, nn = _pkg()._require_mlx()

    class UTQMLXLinear(nn.Module):
        """Drop-in `mlx.nn.Linear` replacement executing frozen `utq.v1` dense projections on Metal."""

        def __init__(
            self,
            trellis: Any,
            s_row: Any,
            s_u: Any,
            codebook_id: int,
            *,
            orig_shape: tuple[int, int] | list[int] | None = None,
            bias: Any | None = None,
            chunk_m: int = 64,
            prefill_threshold: int | None = None,
            max_dequant_bytes: int | None = None,
            stream_giant: bool | None = None,
            exact_fp32: bool | None = None,
            layout: str | None = None,
        ) -> None:
            super().__init__()
            if trellis.ndim != 3:
                raise ValueError(f"Expected 3D trellis [N/32, K/8, 4*r], got {tuple(trellis.shape)}")
            n_rt, n_cb, nwords = (int(d) for d in trellis.shape)
            if nwords % 4 != 0:
                raise ValueError(f"Invalid trellis word width {nwords}")
            rate_x2 = nwords // 4
            cid = int(codebook_id)
            if not valid_bpw_codebook(rate_x2, cid):
                raise ValueError(f"Invalid (bpw_x2={rate_x2}, codebook_id={cid}) pair")

            pad_n = n_rt * 32
            pad_k = n_cb * 8
            if pad_n <= 0:
                raise ValueError(f"Padded N={pad_n} must be positive")
            if pad_k <= 0 or pad_k % 128 != 0:
                raise ValueError(f"Padded K={pad_k} must be a positive multiple of 128")
            if orig_shape is not None:
                orig_n, orig_k = int(orig_shape[0]), int(orig_shape[1])
            else:
                orig_n, orig_k = pad_n, pad_k
            if not (1 <= orig_n <= pad_n) or not (1 <= orig_k <= pad_k):
                raise ValueError(f"orig_shape={(orig_n, orig_k)} out of bounds for padded {(pad_n, pad_k)}")

            if int(s_row.ndim) != 1 or int(s_row.shape[0]) != pad_n:
                raise ValueError(f"scales shape {tuple(s_row.shape)} != expected ({pad_n},)")
            if int(s_u.ndim) != 1 or int(s_u.shape[0]) != pad_k // 32:
                raise ValueError(f"signs shape {tuple(s_u.shape)} != expected ({pad_k // 32},)")
            if bias is not None and (int(bias.ndim) != 1 or int(bias.shape[0]) != orig_n):
                raise ValueError(f"bias shape {tuple(bias.shape)} != expected ({orig_n},)")

            self.trellis, self._layout = _prepare_module_trellis(mx, trellis, rate_x2, layout)
            self.s_row = s_row if s_row.dtype == mx.float32 else s_row.astype(mx.float32)
            self.s_u = s_u if s_u.dtype == mx.uint32 else s_u.astype(mx.uint32)
            if bias is not None:
                self.bias = bias
            self.in_features = orig_k
            self.out_features = orig_n
            self.padded_in = pad_k
            self.padded_out = pad_n
            self.rate_x2 = rate_x2
            self.codebook_id = cid
            self.chunk_m = max(8, int(chunk_m))
            self.prefill_threshold = prefill_threshold
            self.max_dequant_bytes = max_dequant_bytes
            self.stream_giant = stream_giant
            self.exact_fp32 = exact_fp32
            self._exact_rows: Any = False
            self._params_cache = _ParamsCache()
            self._c1_box = _LinearPlanBox()
            self._exact_boxes: dict[int, _LinearPlanBox] = {}
            self._rot_group: _SharedRotGroup | None = None
            self._fused_group: _FusedSiblingGroup | None = None
            self._fused_idx: int = -1
            self._all_reduce_group: Any | None = None
            self._sharding_mode: str | None = None

        def _detach_sibling_groups(self) -> None:
            if self._rot_group is not None:
                self._rot_group.clear()
                self._rot_group = None
            if self._fused_group is not None:
                self._fused_group.clear()
                self._fused_group = None
                self._fused_idx = -1

        def shard(
            self,
            sharding: str,
            *,
            segments: Any = 1,
            group: Any = None,
            all_reduce: bool | None = None,
            inplace: bool = False,
            _from_shard_inplace: bool = False,
        ) -> Any:
            """Slice this `UTQMLXLinear` across `group` with zero requantization (fail-closed alignment)."""
            from .tp import _resolve_dist_group, _slice_utq_tensors

            if sharding not in ("all-to-sharded", "sharded-to-all"):
                raise ValueError(
                    f"UTQMLXLinear.shard: unsupported sharding={sharding!r} "
                    "(expected 'all-to-sharded' or 'sharded-to-all')"
                )
            grp = _resolve_dist_group(group, mx)
            tp_world = int(grp.size())
            rank = int(grp.rank())
            if tp_world <= 1:
                return self

            if (
                int(self.trellis.ndim) != 3
                or int(self.trellis.shape[0]) * 32 != self.padded_out
                or int(self.trellis.shape[1]) * 8 != self.padded_in
                or int(self.s_row.shape[0]) != self.padded_out
                or int(self.s_u.shape[0]) != self.padded_in // 32
            ):
                raise ValueError(
                    f"UTQMLXLinear tensors are inconsistent with expected geometry "
                    f"(padded_out={self.padded_out}, padded_in={self.padded_in}, "
                    f"trellis={tuple(self.trellis.shape)}, scales={tuple(self.s_row.shape)}, "
                    f"signs={tuple(self.s_u.shape)})"
                )

            do_all_reduce = (not inplace) if all_reduce is None else bool(all_reduce)
            if sharding != "sharded-to-all":
                do_all_reduce = False
            bias_mode = "keep" if (do_all_reduce or _from_shard_inplace) else "rank0"
            cur_bias = self["bias"] if "bias" in self else None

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
                self.trellis,
                self.s_row,
                self.s_u,
                self.out_features,
                self.in_features,
                self.padded_out,
                self.padded_in,
                cur_bias,
                sharding,
                segments,
                tp_world,
                rank,
                is_moe=False,
                bias_on_sharded_to_all=bias_mode,
                label="UTQMLXLinear",
            )

            if inplace:
                self._detach_sibling_groups()
                self.trellis = new_tw
                self.s_row = new_sr
                self.s_u = new_su
                if new_bias is None:
                    self.pop("bias", None)
                else:
                    self.bias = new_bias
                self.out_features = new_orig_n
                self.in_features = new_orig_k
                self.padded_out = new_pad_n
                self.padded_in = new_pad_k
                self._params_cache = _ParamsCache()
                self._c1_box.clear()
                self._exact_boxes.clear()
                self._all_reduce_group = grp if do_all_reduce else None
                self._sharding_mode = sharding
                return self

            sharded = type(self)(
                new_tw,
                new_sr,
                new_su,
                codebook_id=self.codebook_id,
                orig_shape=(new_orig_n, new_orig_k),
                bias=new_bias,
                chunk_m=self.chunk_m,
                prefill_threshold=self.prefill_threshold,
                max_dequant_bytes=self.max_dequant_bytes,
                stream_giant=self.stream_giant,
                exact_fp32=self.exact_fp32,
                layout=self._layout,
            )
            sharded._all_reduce_group = grp if do_all_reduce else None
            sharded._sharding_mode = sharding
            return sharded

        def _extra_repr(self) -> str:
            has_bias = "bias" in self
            tp_s = f", tp={self._sharding_mode}" if self._sharding_mode is not None else ""
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"rate={self.rate_x2 / 2:.1f}bpw, cb={self.codebook_id}, bias={has_bias}{tp_s}"
            )

        def _validate_live_tensors(self) -> tuple[int, int, int]:
            tw, sr, su = self.trellis, self.s_row, self.s_u
            if int(tw.ndim) != 3:
                raise ValueError(f"Expected 3D trellis [N/32, K/8, 4*r], got {tuple(tw.shape)}")
            n_rt, n_cb, nwords = (int(d) for d in tw.shape)
            if nwords % 4 != 0:
                raise ValueError(f"Invalid trellis word width {nwords}")
            live_rate = nwords // 4
            live_pad_n = n_rt * 32
            live_pad_k = n_cb * 8
            if live_pad_n <= 0:
                raise ValueError(f"Padded N={live_pad_n} must be positive")
            if live_pad_k <= 0 or live_pad_k % 128 != 0:
                raise ValueError(f"Padded K={live_pad_k} must be a positive multiple of 128")
            if (
                live_rate != int(self.rate_x2)
                or live_pad_n != int(self.padded_out)
                or live_pad_k != int(self.padded_in)
            ):
                raise ValueError(
                    f"UTQMLXLinear trellis shape {tuple(tw.shape)} "
                    f"(padded=({live_pad_n}, {live_pad_k}), bpw_x2={live_rate}) "
                    f"inconsistent with module geometry "
                    f"(padded=({self.padded_out}, {self.padded_in}), bpw_x2={self.rate_x2})"
                )
            if not valid_bpw_codebook(live_rate, int(self.codebook_id)):
                raise ValueError(f"Invalid (bpw_x2={live_rate}, codebook_id={self.codebook_id}) pair")
            if not (1 <= int(self.out_features) <= live_pad_n) or not (1 <= int(self.in_features) <= live_pad_k):
                raise ValueError(
                    f"orig_shape={(self.out_features, self.in_features)} "
                    f"out of bounds for padded {(live_pad_n, live_pad_k)}"
                )
            if int(sr.ndim) != 1 or int(sr.shape[0]) != live_pad_n:
                raise ValueError(f"scales shape {tuple(sr.shape)} != expected ({live_pad_n},)")
            if int(su.ndim) != 1 or int(su.shape[0]) != live_pad_k // 32:
                raise ValueError(f"signs shape {tuple(su.shape)} != expected ({live_pad_k // 32},)")
            return n_rt, live_pad_k, live_rate

        def __call__(self, x: Any) -> Any:
            pkg = _pkg()
            bias = _lin_opt_bias(self)
            if self._all_reduce_group is not None:
                tw, sr, su = _lin_tensors(self)
                y = pkg.utq_mlx_linear(
                    x,
                    tw,
                    sr,
                    su,
                    self.codebook_id,
                    orig_shape=(self.out_features, self.in_features),
                    bias=None,
                    chunk_m=self.chunk_m,
                    prefill_threshold=self.prefill_threshold,
                    max_dequant_bytes=self.max_dequant_bytes,
                    stream_giant=self.stream_giant,
                    exact_fp32=self.exact_fp32,
                    layout=self._layout,
                    _params_cache=self._params_cache,
                    _rot_group=self._rot_group,
                    _rot_key=x,
                )
                y = mx.distributed.all_sum(y, group=self._all_reduce_group)
                if bias is not None:
                    b = bias if bias.dtype == y.dtype else bias.astype(y.dtype)
                    y = y + b
                return y

            in_k = self.in_features
            if (in_k > 0 and 2 * in_k <= x.size <= 16 * in_k and x.ndim >= 2 and x.shape[-1] == in_k
                    and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
                    and (self._exact_rows is True or (self._exact_rows and self._exact_rows.get()))):
                from .exact_verify import _run_exact_linear_single

                return _run_exact_linear_single(mx, self, x.reshape(1, -1, in_k)).reshape(
                    *x.shape[:-1], self.out_features
                )
            fg = self._fused_group
            if fg is not None and fg._depth > 0 and x.shape[-1] == in_k:
                if (
                    in_k > 0
                    and x.size == in_k
                    and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
                    and fg.can_fuse(self)
                ):
                    acc_half = 0 if _exact_fp32_enabled(self.exact_fp32) else 1
                    fidx = self._fused_idx
                    if fg.x_ref is x and fidx in fg.pending and fg.matches_pending(self, acc_half):
                        y2d = fg.pending.pop(fidx)
                        fg.pending_sigs.pop(fidx, None)
                        fg.pending_refs.pop(fidx, None)
                        if not fg.pending:
                            fg.clear()
                    else:
                        fg.clear()
                        x2d = x.reshape(1, in_k)
                        outs = pkg._run_c1_fused_siblings(x2d, x.dtype, fg, acc_half=acc_half)
                        y2d = outs[fidx]
                        fg.store_pending(x, acc_half, fidx, outs)
                    if bias is not None:
                        b = bias if bias.dtype == x.dtype else bias.astype(x.dtype)
                        y2d = y2d + b
                    return y2d.reshape(*x.shape[:-1], self.out_features)
                elif fg.x_ref is not None:
                    fg.clear()

            # Fast pre-bound C=1 single-token decode dispatch (zero per-token allocation/validation overhead)
            if in_k > 0 and x.ndim >= 1 and x.shape[-1] == in_k and x.size == in_k:
                xdt = x.dtype
                if xdt in (mx.bfloat16, mx.float16, mx.float32):
                    acc_half = 0 if _exact_fp32_enabled(self.exact_fp32) else 1
                    box = self._c1_box
                    lay = self._layout
                    tw, sr, su = _lin_tensors(self)
                    ultra = pkg._IS_ULTRA_GPU
                    out_f = self.out_features
                    cb = self.codebook_id
                    r_x2 = self.rate_x2
                    pad_in = self.padded_in
                    pad_out = self.padded_out
                    if not box.matches_linear(
                        tw, sr, su, 1, 1, xdt, lay, acc_half, cb, r_x2, out_f, in_k, pad_in, pad_out, ultra
                    ):
                        n_rt, live_pad_k, live_rate = self._validate_live_tensors()
                        sk_tg, nr = _choose_c1_geometry(n_rt, live_pad_k // 128, live_rate)
                        ntg = (n_rt + nr - 1) // nr
                        p_c1 = self._params_cache.get_or_make(
                            mx, ("c1_1", n_rt, out_f, live_pad_k, in_k),
                            [n_rt, out_f, live_pad_k, in_k],
                        )
                        kern = (_get_lm_kernels() if lay == "lane_major" else _get_kernels())["dec_c1_1"]
                        box.store_linear(
                            (
                                kern, _get_lut_f16(cb), p_c1,
                                [
                                    ("CB_ID", cb), ("RATE_X2", live_rate),
                                    ("SK_TG", sk_tg), ("NR", nr), ("ACC_HALF", acc_half),
                                    ("InT", xdt), ("OutT", xdt),
                                ],
                                (ntg * sk_tg * 32, 1, 1), (sk_tg * 32, 1, 1),
                                [(1, out_f)], [xdt],
                            ),
                            tw, sr, su, 1, 1, xdt, lay, acc_half, cb, r_x2, out_f, in_k, pad_in, pad_out, ultra,
                        )
                    assert box.plan is not None
                    kern, lut_f16, p_c1, tpl, grid, tg, osh, odt = box.plan
                    y2d = kern(
                        inputs=[x.reshape(1, in_k), su, tw, sr, lut_f16, p_c1],
                        template=tpl, grid=grid, threadgroup=tg, output_shapes=osh, output_dtypes=odt,
                    )[0]
                    if bias is not None:
                        b = bias if bias.dtype == xdt else bias.astype(xdt)
                        y2d = y2d + b
                    return y2d.reshape(*x.shape[:-1], out_f)

            tw, sr, su = _lin_tensors(self)
            return pkg.utq_mlx_linear(
                x,
                tw,
                sr,
                su,
                self.codebook_id,
                orig_shape=(self.out_features, self.in_features),
                bias=bias,
                chunk_m=self.chunk_m,
                prefill_threshold=self.prefill_threshold,
                max_dequant_bytes=self.max_dequant_bytes,
                stream_giant=self.stream_giant,
                exact_fp32=self.exact_fp32,
                layout=self._layout,
                _params_cache=self._params_cache,
                _rot_group=self._rot_group,
                _rot_key=x,
            )

    UTQMLXLinear.__module__ = "utq.mlx"
    UTQMLXLinear.__qualname__ = "UTQMLXLinear"
    _UTQ_MLX_LINEAR_CLS = UTQMLXLinear
    _ORIG_UTQ_LINEAR_CALL = UTQMLXLinear.__call__
    _state_mod._ORIG_UTQ_LINEAR_CALL = _ORIG_UTQ_LINEAR_CALL
    _state_mod._RAW_LINEAR_META = _state_mod._capture_raw_meta(UTQMLXLinear)
    return UTQMLXLinear
