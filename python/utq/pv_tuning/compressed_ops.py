# SPDX-License-Identifier: Apache-2.0
"""Compressed UTQ-resident autograd operators (`UTQCompressedLinearFn`, `UTQCompressedMoEFn`) & references."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from ..decode import dequantize_utq_tensor
from ._row_scale import (
    RowScaledLinear,
    _attach_row_scale_parametrization,
    _detach_all_row_scale_parametrizations,
    clamp_log_scale_bounds,
    is_row_scaled_linear,
    unwrap_all_row_scaled_linears,
    wrap_linear_output_row_scale,
)

DequantFn = Callable[..., Any]


def _native_or_fallback_dequant_fn(
    trellis_u32: Any,
    s_row_base: Any,
    su_u32: Any,
    cb_id: int,
    orig_shape: Sequence[int] | None = None,
    *,
    device: Any = None,
    out_dtype: Any = None,
) -> Any:
    from .._core import cuda_ops

    return cuda_ops.utq_dequant_trellis_to_bf16(
        trellis_u32, s_row_base, su_u32, int(cb_id), orig_shape,
        device=device, out_dtype=out_dtype, fallback_fn=default_trellis_dequant_fn,
    )


def get_default_dequant_fn() -> DequantFn:
    """Return native `_core.cuda_ops.utq_dequant_trellis_to_bf16` wrapper when present, else PyTorch fallback."""
    try:
        from .._core import cuda_ops

        if callable(getattr(cuda_ops, "utq_dequant_trellis_to_bf16", None)):
            return _native_or_fallback_dequant_fn
    except Exception:
        pass
    return default_trellis_dequant_fn


def default_trellis_dequant_fn(
    trellis_u32: Any,
    s_row_base: Any,
    su_u32: Any,
    cb_id: int,
    orig_shape: Sequence[int] | None = None,
    *,
    device: Any = None,
    out_dtype: Any = None,
) -> Any:
    """Reference PyTorch `utq.decode` dequantization fallback matching `utq.v1` bit-for-bit."""
    target_dev = trellis_u32.device if device is None else device
    return dequantize_utq_tensor(
        trellis_u32, s_row_base, su_u32, cb_id=int(cb_id),
        orig_shape=list(orig_shape) if orig_shape is not None else None,
        device=target_dev, out_dtype=out_dtype,
    )


def _dequant_trellis(
    dequant_fn: DequantFn | None,
    trellis_u32: Any,
    s_row_base: Any,
    su_u32: Any,
    cb_id: int,
    orig_shape: Sequence[int] | None,
    device: Any,
    out_dtype: Any,
) -> Any:
    fn = dequant_fn if dequant_fn is not None else get_default_dequant_fn()
    return fn(trellis_u32, s_row_base, su_u32, int(cb_id), orig_shape, device=device, out_dtype=out_dtype)


def _build_compressed_linear_fn() -> type[Any]:
    import torch
    import torch.nn.functional as F

    class _UTQCompressedLinearFn(torch.autograd.Function):
        """Compressed UTQ-resident linear autograd (`dequant -> F.linear -> output scale -> drop W`)."""

        @staticmethod
        def forward(
            ctx: Any, x: Any, log_scale_mult: Any, trellis_u32: Any, s_row_base: Any,
            su_u32: Any, cb_id: int, orig_shape: tuple[int, int] | None,
            bias: Any | None, dequant_fn: DequantFn | None, compute_dtype: Any,
        ) -> Any:
            target_dtype = x.dtype if compute_dtype is None else compute_dtype
            w_q = _dequant_trellis(
                dequant_fn, trellis_u32, s_row_base, su_u32, cb_id, orig_shape,
                device=x.device, out_dtype=target_dtype,
            )
            x_c = x if x.dtype == target_dtype else x.to(dtype=target_dtype)
            y_base = F.linear(x_c, w_q, None)
            del w_q
            mult = torch.exp(log_scale_mult.float()).to(device=y_base.device, dtype=y_base.dtype)
            y = y_base * mult
            if bias is not None:
                y = y + bias.to(device=y.device, dtype=y.dtype)
            ctx.cb_id = int(cb_id)
            ctx.orig_shape = tuple(orig_shape) if orig_shape is not None else None
            ctx.dequant_fn = dequant_fn
            ctx.compute_dtype = target_dtype
            ctx.x_dtype = x.dtype
            ctx.has_bias = bias is not None
            ctx.save_for_backward(x, y_base, log_scale_mult, trellis_u32, s_row_base, su_u32)
            return y if y.dtype == x.dtype else y.to(dtype=x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            x, y_base, log_scale_mult, trellis_u32, s_row_base, su_u32 = ctx.saved_tensors
            mult_f32 = torch.exp(log_scale_mult.float()).to(device=grad_out.device)
            go_f32 = grad_out.float()
            reduce_dims = tuple(range(go_f32.ndim - 1))

            grad_log_scale: Any | None = None
            if ctx.needs_input_grad[1]:
                grad_log_scale = ((go_f32 * y_base.float()).sum(dim=reduce_dims) * mult_f32).to(
                    device=log_scale_mult.device, dtype=log_scale_mult.dtype
                )

            grad_x: Any | None = None
            if ctx.needs_input_grad[0]:
                w_q = _dequant_trellis(
                    ctx.dequant_fn, trellis_u32, s_row_base, su_u32, ctx.cb_id, ctx.orig_shape,
                    device=grad_out.device, out_dtype=ctx.compute_dtype,
                )
                grad_x = torch.matmul((go_f32 * mult_f32).to(dtype=ctx.compute_dtype), w_q).to(dtype=ctx.x_dtype)
                del w_q

            grad_bias: Any | None = (
                go_f32.sum(dim=reduce_dims).to(dtype=ctx.x_dtype)
                if (ctx.has_bias and ctx.needs_input_grad[7])
                else None
            )
            return (grad_x, grad_log_scale, None, None, None, None, None, grad_bias, None, None)

    return _UTQCompressedLinearFn


def _build_compressed_moe_fn() -> type[Any]:
    import torch
    import torch.nn.functional as F

    def _dq_exp(
        fn: DequantFn | None, tr: Any, sc: Any, su: Any, cb: Any, osh: tuple[int, int] | None,
        e: int, dev: Any, dt: Any,
    ) -> Any:
        su_e = su[e] if getattr(su, "ndim", 1) > 1 else su
        if hasattr(cb, "ndim"):
            cb_e = int(cb[e].item()) if int(cb.ndim) > 0 else int(cb.item())
        elif isinstance(cb, (list, tuple)):
            cb_e = int(cb[e])
        else:
            cb_e = int(cb)
        return _dequant_trellis(fn, tr[e], sc[e], su_e, cb_e, osh, device=dev, out_dtype=dt)

    class _UTQCompressedMoEFn(torch.autograd.Function):
        """Compressed UTQ-resident SwiGLU MoE autograd (`dequant 1 expert -> compute -> drop W`)."""

        @staticmethod
        def forward(
            ctx: Any, x_2d: Any, top_k_idx: Any, top_k_weights: Any,
            gate_ls: Any, up_ls: Any, down_ls: Any,
            tr_g: Any, s_g: Any, su_g: Any, cb_g: Any,
            tr_u: Any, s_u: Any, su_u: Any, cb_u: Any,
            tr_d: Any, s_d: Any, su_d: Any, cb_d: Any,
            orig_shapes: tuple[tuple[int, int] | None, tuple[int, int] | None, tuple[int, int] | None],
            dequant_fn: DequantFn | None, compute_dtype: Any,
        ) -> Any:
            dt = x_2d.dtype if compute_dtype is None else compute_dtype
            x_c = x_2d if x_2d.dtype == dt else x_2d.to(dtype=dt)
            out = torch.zeros_like(x_c)
            og, ou, od = orig_shapes

            for e in range(int(gate_ls.shape[0])):
                pos = (top_k_idx == e).nonzero(as_tuple=False)
                if pos.numel() == 0:
                    continue
                tids, kids = pos[:, 0], pos[:, 1]
                x_e = x_c.index_select(0, tids)
                w_e = top_k_weights[tids, kids].to(dtype=dt).unsqueeze(-1)
                w_g = _dq_exp(dequant_fn, tr_g, s_g, su_g, cb_g, og, e, x_c.device, dt)
                w_u = _dq_exp(dequant_fn, tr_u, s_u, su_u, cb_u, ou, e, x_c.device, dt)
                w_d = _dq_exp(dequant_fn, tr_d, s_d, su_d, cb_d, od, e, x_c.device, dt)
                g_eff = F.linear(x_e, w_g) * torch.exp(gate_ls[e].float()).to(device=x_c.device, dtype=dt)
                u_eff = F.linear(x_e, w_u) * torch.exp(up_ls[e].float()).to(device=x_c.device, dtype=dt)
                y_e = F.linear(F.silu(g_eff) * u_eff, w_d) * torch.exp(down_ls[e].float()).to(device=x_c.device, dtype=dt)
                out.index_add_(0, tids, y_e * w_e)
                del w_g, w_u, w_d

            ctx.specs = (tr_g, s_g, su_g, cb_g, tr_u, s_u, su_u, cb_u, tr_d, s_d, su_d, cb_d)
            ctx.orig_shapes, ctx.dequant_fn, ctx.compute_dtype, ctx.x_dtype = orig_shapes, dequant_fn, dt, x_2d.dtype
            ctx.save_for_backward(x_2d, top_k_idx, top_k_weights, gate_ls, up_ls, down_ls)
            return out if out.dtype == x_2d.dtype else out.to(dtype=x_2d.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            x_2d, top_k_idx, top_k_weights, gate_ls, up_ls, down_ls = ctx.saved_tensors
            tr_g, s_g, su_g, cb_g, tr_u, s_u, su_u, cb_u, tr_d, s_d, su_d, cb_d = ctx.specs
            dt, (og, ou, od) = ctx.compute_dtype, ctx.orig_shapes
            x_c = x_2d if x_2d.dtype == dt else x_2d.to(dtype=dt)
            go_f32 = grad_out.float()

            gx = torch.zeros_like(x_2d, dtype=torch.float32) if ctx.needs_input_grad[0] else None
            gtw = torch.zeros_like(top_k_weights, dtype=torch.float32) if ctx.needs_input_grad[2] else None
            gg = torch.zeros_like(gate_ls, dtype=torch.float32) if ctx.needs_input_grad[3] else None
            gu = torch.zeros_like(up_ls, dtype=torch.float32) if ctx.needs_input_grad[4] else None
            gd = torch.zeros_like(down_ls, dtype=torch.float32) if ctx.needs_input_grad[5] else None

            for e in range(int(gate_ls.shape[0])):
                pos = (top_k_idx == e).nonzero(as_tuple=False)
                if pos.numel() == 0:
                    continue
                tids, kids = pos[:, 0], pos[:, 1]
                x_e = x_c.index_select(0, tids)
                w_e_f32 = top_k_weights[tids, kids].float().unsqueeze(-1)
                dy_e = go_f32.index_select(0, tids)
                w_g = _dq_exp(ctx.dequant_fn, tr_g, s_g, su_g, cb_g, og, e, x_c.device, dt)
                w_u = _dq_exp(ctx.dequant_fn, tr_u, s_u, su_u, cb_u, ou, e, x_c.device, dt)
                w_d = _dq_exp(ctx.dequant_fn, tr_d, s_d, su_d, cb_d, od, e, x_c.device, dt)

                mg = torch.exp(gate_ls[e].float()).to(device=x_c.device)
                mu = torch.exp(up_ls[e].float()).to(device=x_c.device)
                md = torch.exp(down_ls[e].float()).to(device=x_c.device)
                g_base = F.linear(x_e, w_g).float()
                u_base = F.linear(x_e, w_u).float()
                g_eff, u_eff = g_base * mg, u_base * mu
                sig_g = torch.sigmoid(g_eff)
                silu_g = g_eff * sig_g
                d_base = F.linear((silu_g * u_eff).to(dtype=dt), w_d).float()

                if gtw is not None:
                    gtw[tids, kids] = gtw[tids, kids] + (dy_e * (d_base * md)).sum(dim=-1)
                dd_eff = dy_e * w_e_f32
                if gd is not None:
                    gd[e] = ((dd_eff * d_base).sum(dim=0) * md).to(device=gd.device)
                dact = torch.matmul((dd_eff * md).to(dtype=dt), w_d).float()
                dg_eff = dact * u_eff * (sig_g * (1.0 + g_eff * (1.0 - sig_g)))
                du_eff = dact * silu_g
                if gg is not None:
                    gg[e] = ((dg_eff * g_base).sum(dim=0) * mg).to(device=gg.device)
                if gu is not None:
                    gu[e] = ((du_eff * u_base).sum(dim=0) * mu).to(device=gu.device)
                if gx is not None:
                    dx_e = torch.matmul((dg_eff * mg).to(dtype=dt), w_g).float() + torch.matmul((du_eff * mu).to(dtype=dt), w_u).float()
                    gx.index_add_(0, tids, dx_e)
                del w_g, w_u, w_d

            return (
                gx.to(dtype=ctx.x_dtype) if gx is not None else None,
                None,
                gtw.to(dtype=top_k_weights.dtype) if gtw is not None else None,
                gg.to(dtype=gate_ls.dtype) if gg is not None else None,
                gu.to(dtype=up_ls.dtype) if gu is not None else None,
                gd.to(dtype=down_ls.dtype) if gd is not None else None,
                *([None] * 15),
            )

    return _UTQCompressedMoEFn


_COMPRESSED_LINEAR_FN: type[Any] | None = None
_COMPRESSED_MOE_FN: type[Any] | None = None
_COMPRESSED_LINEAR_MOD_CLS: type[Any] | None = None


def get_compressed_linear_fn() -> type[Any]:
    global _COMPRESSED_LINEAR_FN
    if _COMPRESSED_LINEAR_FN is None:
        _COMPRESSED_LINEAR_FN = _build_compressed_linear_fn()
    return _COMPRESSED_LINEAR_FN


def get_compressed_moe_fn() -> type[Any]:
    global _COMPRESSED_MOE_FN
    if _COMPRESSED_MOE_FN is None:
        _COMPRESSED_MOE_FN = _build_compressed_moe_fn()
    return _COMPRESSED_MOE_FN


def utq_compressed_linear(
    x: Any, log_scale_mult: Any, trellis_u32: Any, s_row_base: Any, su_u32: Any, cb_id: int,
    orig_shape: tuple[int, int] | None = None, *, bias: Any | None = None,
    dequant_fn: DequantFn | None = None, compute_dtype: Any = None,
) -> Any:
    """Apply compressed UTQ-resident linear with output-side `exp(log_scale_mult)`."""
    return get_compressed_linear_fn().apply(
        x, log_scale_mult, trellis_u32, s_row_base, su_u32, int(cb_id), orig_shape, bias, dequant_fn, compute_dtype
    )


def utq_compressed_moe(
    x_2d: Any, top_k_idx: Any, top_k_weights: Any,
    gate_log_scale: Any, up_log_scale: Any, down_log_scale: Any,
    *, trellis_gate: Any, s_gate: Any, su_gate: Any, cb_gate: Any,
    trellis_up: Any, s_up: Any, su_up: Any, cb_up: Any,
    trellis_down: Any, s_down: Any, su_down: Any, cb_down: Any,
    orig_shapes: tuple[tuple[int, int] | None, tuple[int, int] | None, tuple[int, int] | None] = (None, None, None),
    dequant_fn: DequantFn | None = None, compute_dtype: Any = None,
) -> Any:
    """Apply compressed UTQ-resident SwiGLU MoE with output-side `exp(log_scale_mult)`."""
    return get_compressed_moe_fn().apply(
        x_2d, top_k_idx, top_k_weights, gate_log_scale, up_log_scale, down_log_scale,
        trellis_gate, s_gate, su_gate, cb_gate, trellis_up, s_up, su_up, cb_up,
        trellis_down, s_down, su_down, cb_down, orig_shapes, dequant_fn, compute_dtype,
    )


def _make_compressed_linear_module_class() -> type[Any]:
    import torch
    import torch.nn as nn

    class _UTQCompressedLinearImpl(nn.Module):
        """Module holding compressed `utq.v1` trellis buffers and trainable `log_scale_mult`."""

        def __init__(
            self, trellis_u32: Any, s_row_base: Any, su_u32: Any, cb_id: int,
            orig_shape: tuple[int, int] | None = None, *, bias: Any | None = None,
            dequant_fn: DequantFn | None = None, compute_dtype: Any = None, device: Any = None,
        ) -> None:
            super().__init__()
            dev = trellis_u32.device if device is None else torch.device(device)
            self.register_buffer("trellis_u32", trellis_u32.detach().to(device=dev))
            self.register_buffer("s_row_base", s_row_base.detach().to(device=dev, dtype=torch.float32))
            self.register_buffer("su_u32", su_u32.detach().to(device=dev))
            self.cb_id = int(cb_id)
            n_out = int(orig_shape[0]) if orig_shape is not None else int(s_row_base.shape[0])
            self.orig_shape = tuple(int(d) for d in orig_shape) if orig_shape is not None else None
            self.dequant_fn, self.compute_dtype = dequant_fn, compute_dtype
            self.log_scale_mult = nn.Parameter(torch.zeros((n_out,), dtype=torch.float32, device=dev))
            if bias is not None:
                self.bias = nn.Parameter(bias.detach().to(device=dev), requires_grad=False)
            else:
                self.register_parameter("bias", None)

        def forward(self, x: Any) -> Any:
            return utq_compressed_linear(
                x, self.log_scale_mult, self.trellis_u32, self.s_row_base, self.su_u32,
                self.cb_id, self.orig_shape, bias=self.bias,
                dequant_fn=self.dequant_fn, compute_dtype=self.compute_dtype,
            )

    return _UTQCompressedLinearImpl


def UTQCompressedLinear(
    trellis_u32: Any, s_row_base: Any, su_u32: Any, cb_id: int,
    orig_shape: tuple[int, int] | None = None, *, bias: Any | None = None,
    dequant_fn: DequantFn | None = None, compute_dtype: Any = None, device: Any = None,
) -> Any:
    """Construct a compressed UTQ-resident Linear module (`trellis` buffers + `log_scale_mult`)."""
    global _COMPRESSED_LINEAR_MOD_CLS
    if _COMPRESSED_LINEAR_MOD_CLS is None:
        _COMPRESSED_LINEAR_MOD_CLS = _make_compressed_linear_module_class()
    return _COMPRESSED_LINEAR_MOD_CLS(
        trellis_u32, s_row_base, su_u32, cb_id, orig_shape,
        bias=bias, dequant_fn=dequant_fn, compute_dtype=compute_dtype, device=device,
    )


def is_compressed_linear(mod: Any) -> bool:
    """Return True if `mod` is a `UTQCompressedLinear` instance."""
    return _COMPRESSED_LINEAR_MOD_CLS is not None and isinstance(mod, _COMPRESSED_LINEAR_MOD_CLS)


def eager_row_scaled_linear_reference(x: Any, w_base: Any, log_scale_mult: Any, bias: Any | None = None) -> Any:
    """Pure-PyTorch eager weight-scaled reference `F.linear(x, w_base * exp(log_scale_mult))`."""
    import torch
    import torch.nn.functional as F

    w_eff = w_base * torch.exp(log_scale_mult.float()).to(device=w_base.device, dtype=w_base.dtype).unsqueeze(-1)
    return F.linear(x, w_eff, bias)


def eager_row_scaled_moe_reference(
    x_2d: Any, top_k_idx: Any, top_k_weights: Any,
    w_gate: Any, w_up: Any, w_down: Any,
    gate_log_scale: Any, up_log_scale: Any, down_log_scale: Any,
) -> Any:
    """Pure-PyTorch eager weight-scaled SwiGLU MoE reference for parity testing."""
    import torch
    import torch.nn.functional as F

    out = torch.zeros_like(x_2d)
    for e_idx in range(int(w_gate.shape[0])):
        pos = (top_k_idx == e_idx).nonzero(as_tuple=False)
        if pos.numel() == 0:
            continue
        tids, kids = pos[:, 0], pos[:, 1]
        x_e = x_2d.index_select(0, tids)
        w_e = top_k_weights[tids, kids].unsqueeze(-1)
        wg = w_gate[e_idx] * torch.exp(gate_log_scale[e_idx]).to(dtype=w_gate.dtype).unsqueeze(-1)
        wu = w_up[e_idx] * torch.exp(up_log_scale[e_idx]).to(dtype=w_up.dtype).unsqueeze(-1)
        wd = w_down[e_idx] * torch.exp(down_log_scale[e_idx]).to(dtype=w_down.dtype).unsqueeze(-1)
        out.index_add_(0, tids, F.linear(F.silu(F.linear(x_e, wg)) * F.linear(x_e, wu), wd) * w_e)
    return out


def __getattr__(name: str) -> Any:
    if name == "UTQCompressedLinearFn":
        return get_compressed_linear_fn()
    if name == "UTQCompressedMoEFn":
        return get_compressed_moe_fn()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DequantFn",
    "RowScaledLinear",
    "UTQCompressedLinear",
    "UTQCompressedLinearFn",  # noqa: F822
    "UTQCompressedMoEFn",  # noqa: F822
    "_attach_row_scale_parametrization",
    "_detach_all_row_scale_parametrizations",
    "clamp_log_scale_bounds",
    "default_trellis_dequant_fn",
    "eager_row_scaled_linear_reference",
    "eager_row_scaled_moe_reference",
    "get_compressed_linear_fn",
    "get_compressed_moe_fn",
    "get_default_dequant_fn",
    "is_compressed_linear",
    "is_row_scaled_linear",
    "unwrap_all_row_scaled_linears",
    "utq_compressed_linear",
    "utq_compressed_moe",
    "wrap_linear_output_row_scale",
]
