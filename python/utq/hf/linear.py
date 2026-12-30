# SPDX-License-Identifier: Apache-2.0
"""PyTorch/CUDA `UTQLinear` module for `utq.v1` dense projections."""
from __future__ import annotations

import json
import pathlib
from typing import Any

from .._core.cuda_fp8 import dispatch_dense_fused_prefill, resolve_dense_prefill_mode
from .._core.cuda_ops import UtqCudaRuntime, default_prefill_threshold, run_dense_roofline_bf16
from ..decode import dequantize_utq_tensor
from ..pack import verify_utq_safetensors


def _torch_nn_module_base() -> type:
    try:
        import torch.nn as nn
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            'utq.hf requires PyTorch and Transformers. Install with: pip install "utq[hf]"',
            name=exc.name or "torch",
        ) from exc

    return nn.Module


class UTQLinear(_torch_nn_module_base()):  # type: ignore[misc]
    """Drop-in `nn.Linear` replacement executing `utq.v1` dense projections.

    Supports zero-copy CUDA roofline BF16 decode/prefill, FP32 CUDA fallback,
    and portable PyTorch materialization (`materialize=True` or CPU/MPS).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        padded_in: int | None = None,
        padded_out: int | None = None,
        rate_x2: int = 0,
        codebook_id: int = 0,
        runtime: UtqCudaRuntime | None = None,
        proj_handle: int = -1,
        weight: Any | None = None,
        bias: Any | None = None,
        prefill_threshold: int | None = None,
    ) -> None:
        import torch
        import torch.nn as nn

        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.padded_in = int(padded_in) if padded_in is not None else int(in_features)
        self.padded_out = int(padded_out) if padded_out is not None else int(out_features)
        self.rate_x2 = int(rate_x2)
        self.codebook_id = int(codebook_id)
        if prefill_threshold is None:
            self.prefill_threshold = default_prefill_threshold()
            self.legacy_prefill_threshold = 4
        else:
            self.prefill_threshold = max(1, int(prefill_threshold))
            self.legacy_prefill_threshold = self.prefill_threshold
        self._runtime = runtime
        self._proj_handle = int(proj_handle)
        self._cuda_device = torch.device(f"cuda:{self._runtime.device_id}") if self._runtime is not None else None

        if weight is not None:
            self.register_buffer("weight", weight.contiguous())
        else:
            self.weight = None
        if bias is not None:
            if bias.ndim != 1 or int(bias.shape[0]) != self.out_features:
                raise ValueError(
                    f"UTQLinear bias shape {tuple(bias.shape)} != expected ({self.out_features},)"
                )
            self.bias = nn.Parameter(bias.detach().clone().contiguous(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        if self._runtime is None and self.weight is None:
            raise ValueError("UTQLinear requires either a CUDA `runtime` + `proj_handle` or a materialized `weight`")
        if self._runtime is not None and self._proj_handle < 0:
            raise ValueError("UTQLinear CUDA runtime path requires proj_handle >= 0")

        if self.weight is None and self._runtime is not None:
            self.register_buffer(
                "_utq_device_anchor",
                torch.empty(0, dtype=torch.bfloat16, device=self._cuda_device),
                persistent=False,
            )

    @classmethod
    def from_cuda_shard(
        cls,
        runtime: UtqCudaRuntime,
        shard_path: str | pathlib.Path,
        prefix: str,
        *,
        rate_x2: int = 0,
        cb_id: int = 0xFFFFFFFF,
        orig_shape: list[int] | None = None,
        bias: Any | None = None,
        prefill_threshold: int | None = None,
    ) -> "UTQLinear":
        use_fp8_load = (
            resolve_dense_prefill_mode(vllm_serving=False) == 4
            and getattr(runtime, "has_dense_linear_fp8_api", False)
        )
        handle, (pad_n, pad_k, orig_n, orig_k) = (
            runtime.load_dense_proj_fp8(shard_path, prefix)
            if use_fp8_load
            else runtime.load_dense_proj(shard_path, prefix, rate_x2=rate_x2, cb_id=cb_id)
        )
        if runtime.has_roofline_dense_api:
            runtime.ensure_dequant_workspace(min_elems=32 * pad_k)
        if orig_shape is not None and len(orig_shape) == 2:
            orig_n, orig_k = int(orig_shape[0]), int(orig_shape[1])
        return cls(
            in_features=orig_k,
            out_features=orig_n,
            padded_in=pad_k,
            padded_out=pad_n,
            rate_x2=rate_x2,
            codebook_id=cb_id if cb_id != 0xFFFFFFFF else 0,
            runtime=runtime,
            proj_handle=handle,
            bias=bias,
            prefill_threshold=prefill_threshold,
        )

    @classmethod
    def from_tensors(
        cls,
        trellis_u32: Any,
        s_row_eff: Any,
        su_u32: Any,
        cb_id: int,
        *,
        orig_shape: list[int] | None = None,
        bias: Any | None = None,
        device: str | Any = "cpu",
        dtype: Any = None,
    ) -> "UTQLinear":
        import torch

        out_dt = dtype if dtype is not None else torch.bfloat16
        w = dequantize_utq_tensor(
            trellis_u32, s_row_eff, su_u32, cb_id=cb_id, orig_shape=orig_shape, device=device, out_dtype=out_dt
        )
        b = bias.to(device=device, dtype=out_dt) if bias is not None else None
        rx2 = int(trellis_u32.shape[-1]) // 4
        return cls(
            in_features=int(w.shape[1]),
            out_features=int(w.shape[0]),
            padded_in=int(trellis_u32.shape[1]) * 8,
            padded_out=int(trellis_u32.shape[0]) * 32,
            rate_x2=rx2,
            codebook_id=cb_id,
            weight=w,
            bias=b,
        )

    @classmethod
    def from_shard(
        cls,
        shard_path: str | pathlib.Path,
        prefix: str,
        *,
        cb_id: int | None = None,
        orig_shape: list[int] | None = None,
        su_alias: str | None = None,
        bias: Any | None = None,
        device: str | Any = "cpu",
        dtype: Any = None,
    ) -> "UTQLinear":
        from safetensors import safe_open

        info = verify_utq_safetensors(shard_path, strict_utq=True, strict_align=False)
        meta = info["metadata"]
        cb_map = json.loads(meta.get("codebook_map_json", "{}"))
        su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
        orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
        eff_cb = int(cb_id) if cb_id is not None else int(cb_map.get(prefix, meta["codebook_id"]))
        eff_orig = orig_shape if orig_shape is not None else orig_shapes.get(prefix)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            tw = f.get_tensor(f"{prefix}.trellis")
            sr = f.get_tensor(f"{prefix}.scales")
            shard_alias = su_aliases.get(prefix)
            if su_alias is not None and shard_alias is not None and su_alias != shard_alias:
                raise ValueError(
                    f"{prefix}: su_alias={su_alias!r} disagrees with shard signs_alias_json={shard_alias!r}"
                )
            su_key = f"{prefix}.signs" if f"{prefix}.signs" in keys else (shard_alias or su_alias)
            if not su_key or su_key not in keys:
                raise KeyError(f"{prefix}: missing same-shard signs tensor {su_key!r} in {shard_path}")
            su = f.get_tensor(su_key)
        return cls.from_tensors(
            tw, sr, su, cb_id=eff_cb, orig_shape=eff_orig, bias=bias, device=device, dtype=dtype
        )

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F

        if self.weight is not None:
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
            b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)

        if self._cuda_device is None or x.device != self._cuda_device:
            raise RuntimeError(
                f"UTQLinear CUDA runtime expects tensor on {self._cuda_device}, got {x.device}"
            )
        lead_shape = x.shape[:-1]
        in_dim = int(x.shape[-1])
        if in_dim != self.in_features:
            raise ValueError(f"UTQLinear expected last dim {self.in_features}, got {in_dim}")
        x2d = x.reshape(-1, in_dim)
        m = int(x2d.shape[0])
        if m == 0:
            return torch.empty((*lead_shape, self.out_features), dtype=x.dtype, device=x.device)

        stream_ptr = int(torch.cuda.current_stream(x.device).cuda_stream)
        if x2d.dtype != torch.float32 and self._runtime.has_roofline_dense_api:
            y_fp8 = dispatch_dense_fused_prefill(
                self._runtime, stream_ptr, x2d, (self._proj_handle,), (0,), (self.out_features,),
                self.padded_in, self.out_features, self.prefill_threshold,
                dense_prefill_mode_fn=lambda: resolve_dense_prefill_mode(vllm_serving=False),
            )
            y_out = y_fp8 if y_fp8 is not None else run_dense_roofline_bf16(
                self._runtime,
                stream_ptr,
                x2d,
                (self._proj_handle,),
                (0,),
                (self.out_features,),
                (0,),
                self.padded_in,
                self.out_features,
                self.prefill_threshold,
            )
            if self.bias is not None:
                y_out = y_out + (self.bias if self.bias.dtype == x.dtype else self.bias.to(dtype=x.dtype))
            return y_out.reshape(*lead_shape, self.out_features)

        if self.in_features < self.padded_in:
            x_pad = torch.zeros((m, self.padded_in), dtype=x2d.dtype, device=x.device)
            x_pad[:, : self.in_features] = x2d
            x2d = x_pad

        y_f32 = torch.empty((m, self.padded_out), dtype=torch.float32, device=x.device)
        is_prefill = 1 if m >= self.legacy_prefill_threshold else 0

        if x2d.dtype == torch.float32:
            x_run = x2d.contiguous()
            self._runtime.dense_forward_dev_f32(
                stream_ptr, self._proj_handle, int(x_run.data_ptr()), m, is_prefill, int(y_f32.data_ptr())
            )
        else:
            x_run = x2d.to(dtype=torch.bfloat16).contiguous()
            self._runtime.dense_forward_dev_bf16(
                stream_ptr, self._proj_handle, int(x_run.data_ptr()), m, is_prefill, int(y_f32.data_ptr())
            )

        y_out = y_f32[:, : self.out_features] if self.out_features < self.padded_out else y_f32
        y_out = y_out.to(dtype=x.dtype)
        if self.bias is not None:
            y_out = y_out + self.bias.to(dtype=x.dtype)
        return y_out.reshape(*lead_shape, self.out_features)

    def extra_repr(self) -> str:
        mode = "cuda_native" if self._runtime is not None else "materialized"
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rate={self.rate_x2 / 2:.1f}bpw, cb={self.codebook_id}, mode={mode}, bias={self.bias is not None}"
        )


UTQLinear.__module__ = "utq.hf"
