# SPDX-License-Identifier: Apache-2.0
"""Output-side row-scale linear wrapper (`RowScaledLinear`) and legacy 3D MoE parametrization helpers."""
from __future__ import annotations

import math
from typing import Any, Sequence


def _make_row_scaled_linear_class() -> type[Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _RowScaledLinearImpl(nn.Module):
        """Output-side row-scaled Linear (`F.linear(x, W_unit) * s_eff`), zero `W * s` materialization."""

        def __init__(
            self,
            weight: Any,
            bias: Any | None = None,
            *,
            s_row_base: Any | None = None,
            use_log_scale: bool = False,
            scale_device: Any | None = None,
        ) -> None:
            super().__init__()
            w_t = weight.detach() if isinstance(weight, nn.Parameter) else weight
            self.weight = nn.Parameter(w_t, requires_grad=False)
            if bias is not None:
                b_t = bias.detach() if isinstance(bias, nn.Parameter) else bias
                self.bias = nn.Parameter(b_t, requires_grad=False)
            else:
                self.register_parameter("bias", None)
            out_features = int(self.weight.shape[0])
            sc_dev = self.weight.device if scale_device is None else torch.device(scale_device)
            if s_row_base is not None:
                self.register_buffer("s_row_base", s_row_base.detach().to(device=sc_dev, dtype=torch.float32).reshape(-1))
            else:
                self.register_buffer("s_row_base", None)
            self.use_log_scale = bool(use_log_scale)
            if self.use_log_scale:
                self.log_scale_mult = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32, device=sc_dev))
                self.scale_mult = self.log_scale_mult
            else:
                self.scale_mult = nn.Parameter(torch.ones((out_features, 1), dtype=torch.float32, device=sc_dev))
                self.log_scale_mult = None
            self.capture_w_eff_grad: bool = False
            self.captured_w_eff_grads: list[Any] = []

        @property
        def effective_multiplier(self) -> Any:
            m = torch.exp(self.log_scale_mult) if self.use_log_scale else self.scale_mult.reshape(-1)
            if self.s_row_base is not None:
                return self.s_row_base.to(device=m.device, dtype=torch.float32) * m
            return m

        def enable_grad_capture(self) -> None:
            self.captured_w_eff_grads.clear()
            self.capture_w_eff_grad = True

        def disable_grad_capture(self) -> None:
            self.capture_w_eff_grad = False
            self.captured_w_eff_grads.clear()

        def forward(self, x: Any) -> Any:
            y_base = F.linear(x, self.weight, None)
            s_eff = self.effective_multiplier.to(device=y_base.device, dtype=y_base.dtype)
            if self.capture_w_eff_grad and torch.is_grad_enabled():
                x_saved = x.detach()
                if not y_base.requires_grad:
                    y_base = y_base.detach().requires_grad_(True)
                y_scaled = y_base * s_eff

                def _capture_hook(grad_y: Any) -> None:
                    x2 = x_saved.reshape(-1, x_saved.shape[-1]).float()
                    g2 = grad_y.detach().reshape(-1, grad_y.shape[-1]).float()
                    self.captured_w_eff_grads.append(g2.t().matmul(x2))

                y_scaled.register_hook(_capture_hook)
                y = y_scaled
            else:
                y = y_base * s_eff
            if self.bias is not None:
                y = y + self.bias.to(device=y.device, dtype=y.dtype)
            return y

        def bake_to_linear(self, *, leave_scaled: bool = True) -> Any:
            lin = nn.Linear(
                int(self.weight.shape[1]),
                int(self.weight.shape[0]),
                bias=(self.bias is not None),
                device=self.weight.device,
                dtype=self.weight.dtype,
            )
            with torch.no_grad():
                if leave_scaled:
                    s_eff = self.effective_multiplier.to(device=self.weight.device, dtype=torch.float32).unsqueeze(-1)
                    lin.weight.copy_((self.weight.detach().float() * s_eff).to(dtype=self.weight.dtype))
                else:
                    lin.weight.copy_(self.weight.detach())
                if self.bias is not None and lin.bias is not None:
                    lin.bias.copy_(self.bias.detach())
            lin.weight.requires_grad_(False)
            if lin.bias is not None:
                lin.bias.requires_grad_(False)
            return lin

    return _RowScaledLinearImpl


_ROW_SCALED_LINEAR_CLS: type[Any] | None = None


def RowScaledLinear(
    weight: Any,
    bias: Any | None = None,
    *,
    s_row_base: Any | None = None,
    use_log_scale: bool = False,
    scale_device: Any | None = None,
) -> Any:
    """Construct a `RowScaledLinear` module (`F.linear(x, W) * s_eff`, zero `W * s` copy)."""
    global _ROW_SCALED_LINEAR_CLS
    if _ROW_SCALED_LINEAR_CLS is None:
        _ROW_SCALED_LINEAR_CLS = _make_row_scaled_linear_class()
    return _ROW_SCALED_LINEAR_CLS(
        weight, bias, s_row_base=s_row_base, use_log_scale=use_log_scale, scale_device=scale_device
    )


def is_row_scaled_linear(mod: Any) -> bool:
    """Return True if `mod` is a `RowScaledLinear` instance."""
    return _ROW_SCALED_LINEAR_CLS is not None and isinstance(mod, _ROW_SCALED_LINEAR_CLS)


def wrap_linear_output_row_scale(
    root_mod: Any, rel_name: str, *, device: Any, use_log_scale: bool = False
) -> Any:
    """Replace an `nn.Linear` child at `rel_name` under `root_mod` with `RowScaledLinear` (no `setattr`)."""
    parts = rel_name.split(".")
    parent = root_mod
    for p in parts[:-1]:
        parent = parent._modules[p]
    leaf = parts[-1]
    child = parent._modules[leaf]
    if is_row_scaled_linear(child):
        return child
    wrapped = RowScaledLinear(
        child.weight, getattr(child, "bias", None), use_log_scale=use_log_scale, scale_device=device
    )
    parent._modules[leaf] = wrapped
    return wrapped


def unwrap_all_row_scaled_linears(root_mod: Any, *, leave_scaled: bool = True) -> None:
    """Restore every `RowScaledLinear` under `root_mod` back into a plain `nn.Linear`."""
    for mod in root_mod.modules():
        for name, child in list(mod._modules.items()):
            if child is not None and is_row_scaled_linear(child):
                mod._modules[name] = child.bake_to_linear(leave_scaled=leave_scaled)


def _make_row_scale_parametrization(shape: Sequence[int], device: Any) -> Any:
    import torch
    import torch.nn as nn

    if len(shape) == 2:
        sc_shape = (int(shape[0]), 1)
    elif len(shape) == 3:
        sc_shape = (int(shape[0]), int(shape[1]), 1)
    else:
        raise ValueError(f"Unsupported weight shape for row-scale parametrization: {tuple(shape)}")

    class _RowScaleParametrization(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale_mult = nn.Parameter(torch.ones(sc_shape, dtype=torch.float32, device=device))
            self.capture_w_eff_grad: bool = False
            self.captured_w_effs: list[Any] = []

        def enable_grad_capture(self) -> None:
            self.captured_w_effs.clear()
            self.capture_w_eff_grad = True

        def disable_grad_capture(self) -> None:
            self.capture_w_eff_grad = False
            self.captured_w_effs.clear()

        def forward(self, base_w: Any) -> Any:
            sc = self.scale_mult.to(device=base_w.device, dtype=base_w.dtype)
            w_eff = base_w * sc
            if self.capture_w_eff_grad and torch.is_grad_enabled():
                if not w_eff.requires_grad:
                    w_eff = w_eff.detach().requires_grad_(True)
                else:
                    w_eff.retain_grad()
                self.captured_w_effs.append(w_eff)
            return w_eff

    return _RowScaleParametrization()


def _attach_row_scale_parametrization(mod: Any, attr: str, device: Any) -> Any:
    import torch.nn.utils.parametrize as P

    if P.is_parametrized(mod, attr):
        for pmod in getattr(mod.parametrizations, attr):
            if hasattr(pmod, "scale_mult"):
                return pmod
    base_param = getattr(mod, attr)
    pmod = _make_row_scale_parametrization(base_param.shape, device=device)
    P.register_parametrization(mod, attr, pmod, unsafe=True)
    getattr(mod.parametrizations, attr).original.requires_grad_(False)
    return pmod


def _detach_all_row_scale_parametrizations(root_mod: Any, *, leave_parametrized: bool = True) -> None:
    import torch.nn.utils.parametrize as P

    unwrap_all_row_scaled_linears(root_mod, leave_scaled=leave_parametrized)
    for mod in root_mod.modules():
        pdict = getattr(mod, "parametrizations", None)
        if pdict is None:
            continue
        for attr in list(pdict.keys()):
            if any(hasattr(pm, "scale_mult") for pm in getattr(pdict, attr)):
                P.remove_parametrizations(mod, attr, leave_parametrized=leave_parametrized)


def clamp_log_scale_bounds(log_scale_param: Any, *, scale_min: float, scale_max: float) -> None:
    """Clamp a log-scale parameter in-place so `exp(log_scale)` stays within `[scale_min, scale_max]`."""
    log_scale_param.clamp_(min=math.log(float(scale_min)), max=math.log(float(scale_max)))


__all__ = [
    "RowScaledLinear",
    "_attach_row_scale_parametrization",
    "_detach_all_row_scale_parametrizations",
    "clamp_log_scale_bounds",
    "is_row_scaled_linear",
    "unwrap_all_row_scaled_linears",
    "wrap_linear_output_row_scale",
]
