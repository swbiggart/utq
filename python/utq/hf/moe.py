# SPDX-License-Identifier: Apache-2.0
"""PyTorch/CUDA `UTQMoE` module for stacked `utq.v1` routed experts."""
from __future__ import annotations

import pathlib
from typing import Any

from .._core.cuda_binders import default_moe_prefill_mode
from .._core.cuda_fp8 import UTQ_CUDA_MOE_PREFILL_BF16, UTQ_CUDA_MOE_PREFILL_FP8, is_deterministic_batch_active
from .._core.cuda_ops import UtqCudaRuntime
from .._core.env import env_int
from .linear import _torch_nn_module_base


# Kept outside utq._core so changing the serving default does not perturb encoder_tag.
def _default_hf_moe_prefill_threshold() -> int:
    for env_name in ("UTQ_MOE_PREFILL_THRESHOLD", "UTQ_PREFILL_THRESHOLD"):
        val = env_int(env_name, default=None, min_value=1, strict=False)
        if val is not None:
            return int(val)
    return 33


class UTQMoE(_torch_nn_module_base()):  # type: ignore[misc]
    """Drop-in fused routed-experts replacement executing `utq.v1` MoE projections natively on CUDA."""

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        *,
        runtime: UtqCudaRuntime | None,
        padded_hidden: int | None = None,
        padded_intermediate: int | None = None,
        act_mode: int = 0,
        swiglu_limit: float = 0.0,
        linear_beta: float = 0.0,
        prefill_threshold: int | None = None,
        prefill_mode: int | None = None,
    ) -> None:
        import torch

        super().__init__()
        if runtime is None:
            raise RuntimeError(
                "UTQMoE requires the native CUDA runtime (`libutq_cuda_runtime.so`); "
                "materialized PyTorch MoE fallback is disabled to prevent OOM."
            )
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.padded_hidden = int(padded_hidden) if padded_hidden is not None else int(hidden_dim)
        self.padded_intermediate = (
            int(padded_intermediate) if padded_intermediate is not None else int(intermediate_dim)
        )
        self.act_mode = int(act_mode)
        self.swiglu_limit = float(swiglu_limit)
        self.linear_beta = float(linear_beta)
        eff_thresh = _default_hf_moe_prefill_threshold() if prefill_threshold is None else int(prefill_threshold)
        eff_mode = default_moe_prefill_mode() if prefill_mode is None else int(prefill_mode)
        if eff_mode not in (1, 2, 4):
            raise ValueError(f"Unsupported prefill_mode={eff_mode} (expected 1, 2, or 4)")
        if eff_mode == UTQ_CUDA_MOE_PREFILL_FP8 and is_deterministic_batch_active():
            eff_mode = UTQ_CUDA_MOE_PREFILL_BF16
        self.prefill_threshold = max(1, eff_thresh)
        self.prefill_mode = eff_mode
        self._runtime = runtime
        self._cuda_device = torch.device(f"cuda:{self._runtime.device_id}")
        self.register_buffer(
            "_utq_device_anchor",
            torch.empty(0, dtype=torch.bfloat16, device=self._cuda_device),
            persistent=False,
        )

    @classmethod
    def from_cuda_shard(
        cls,
        runtime: UtqCudaRuntime | None,
        layer_idx: int,
        shard_path: str | pathlib.Path,
        *,
        bpw_x2: int = 0,
        codebook_id: int = 0xFFFFFFFF,
        orig_hidden: int | None = None,
        orig_intermediate: int | None = None,
        tp_rank: int = 0,
        tp_world: int = 1,
        act_mode: int = 0,
        swiglu_limit: float = 0.0,
        linear_beta: float = 0.0,
        prefill_threshold: int | None = None,
        prefill_mode: int | None = None,
    ) -> "UTQMoE":
        if runtime is None:
            raise RuntimeError(
                "UTQMoE.from_cuda_shard requires the native CUDA runtime (`libutq_cuda_runtime.so`); "
                "materialized PyTorch MoE fallback is disabled to prevent OOM."
            )
        rank = int(tp_rank)
        world = int(tp_world)
        if world > 1:
            if orig_intermediate is not None and int(orig_intermediate) % (128 * world) != 0:
                raise ValueError(
                    f"UTQMoE(layer={layer_idx}) intermediate_dim={orig_intermediate} must be divisible by "
                    f"128 * tp_world ({128 * world}) for zero-requantization TP={world} slicing."
                )
            n_experts, pad_h, pad_i = runtime.load_moe_shard_tp(
                layer_idx=layer_idx,
                shard_path=shard_path,
                tp_rank=rank,
                tp_world=world,
                rate_x2=bpw_x2,
                cb_id=codebook_id,
            )
            eff_orig_i = (int(orig_intermediate) // world) if orig_intermediate is not None else pad_i
        else:
            n_experts, pad_h, pad_i = runtime.load_moe_shard(
                layer_idx=layer_idx,
                shard_path=shard_path,
                rate_x2=bpw_x2,
                cb_id=codebook_id,
            )
            eff_orig_i = int(orig_intermediate) if orig_intermediate is not None else pad_i
        h_dim = int(orig_hidden) if orig_hidden is not None else pad_h
        i_dim = eff_orig_i
        if not (1 <= h_dim <= pad_h) or not (1 <= i_dim <= pad_i):
            raise ValueError(
                f"UTQMoE(layer={layer_idx}) orig dims {(h_dim, i_dim)} out of range for padded {(pad_h, pad_i)}"
            )
        mod = cls(
            layer_idx=layer_idx,
            num_experts=n_experts,
            hidden_dim=h_dim,
            intermediate_dim=i_dim,
            runtime=runtime,
            padded_hidden=pad_h,
            padded_intermediate=pad_i,
            act_mode=act_mode,
            swiglu_limit=swiglu_limit,
            linear_beta=linear_beta,
            prefill_threshold=prefill_threshold,
            prefill_mode=prefill_mode,
        )
        if mod.prefill_mode == 4 and getattr(runtime, "has_warm_decode_scratch_api", False):
            runtime.warm_decode_scratch(1, 8, int(pad_h), int(pad_i))
        mod.tp_rank = rank
        mod.tp_world = world
        return mod

    def forward(
        self,
        hidden_states: Any,
        top_k_index: Any = None,
        top_k_weights: Any = None,
        *,
        selected_experts: Any = None,
        routing_weights: Any = None,
        topk_ids: Any = None,
        topk_weights: Any = None,
    ) -> Any:
        import torch

        if top_k_index is None:
            top_k_index = selected_experts if selected_experts is not None else topk_ids
        if top_k_weights is None:
            top_k_weights = routing_weights if routing_weights is not None else topk_weights
        if top_k_index is None or top_k_weights is None:
            raise TypeError("UTQMoE.forward requires (hidden_states, top_k_index, top_k_weights)")

        if hidden_states.device != self._cuda_device:
            raise RuntimeError(
                f"UTQMoE CUDA runtime expects hidden_states on {self._cuda_device}, got {hidden_states.device}"
            )
        if top_k_index.device != self._cuda_device:
            raise RuntimeError(
                f"UTQMoE CUDA runtime expects top_k_index on {self._cuda_device}, got {top_k_index.device}"
            )
        if top_k_weights.device != self._cuda_device:
            raise RuntimeError(
                f"UTQMoE CUDA runtime expects top_k_weights on {self._cuda_device}, got {top_k_weights.device}"
            )

        lead_shape = hidden_states.shape[:-1]
        in_dim = int(hidden_states.shape[-1])
        if in_dim != self.hidden_dim:
            raise ValueError(f"UTQMoE expected hidden_dim={self.hidden_dim}, got {in_dim}")
        x2d = hidden_states.reshape(-1, in_dim)
        m = int(x2d.shape[0])
        if m == 0:
            return torch.empty((*lead_shape, self.hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device)

        idx2d = top_k_index.reshape(-1, int(top_k_index.shape[-1]))
        wt2d = top_k_weights.reshape(-1, int(top_k_weights.shape[-1]))
        if int(idx2d.shape[0]) != m or tuple(idx2d.shape) != tuple(wt2d.shape):
            raise ValueError(
                f"UTQMoE routing tensor shape mismatch: tokens={m}, "
                f"top_k_index={tuple(idx2d.shape)}, top_k_weights={tuple(wt2d.shape)}"
            )
        topk = int(idx2d.shape[1])
        if topk <= 0:
            raise ValueError(f"UTQMoE requires topk >= 1, got {topk}")

        from .._core.cuda_binders import _pad_bf16_2d

        x_bf16 = _pad_bf16_2d(x2d, self.padded_hidden)

        eids_raw = idx2d.to(dtype=torch.int32).contiguous()
        wts_raw = wt2d.to(dtype=torch.float32).contiguous()
        valid_mask = (eids_raw >= 0) & (eids_raw < self.num_experts)
        eids_u32 = torch.where(valid_mask, eids_raw, torch.zeros_like(eids_raw))
        wts_f32 = torch.where(valid_mask, wts_raw, torch.zeros_like(wts_raw))

        stream_ptr = int(torch.cuda.current_stream(hidden_states.device).cuda_stream)
        is_prefill = self.prefill_mode if m >= self.prefill_threshold else 0
        args = (
            stream_ptr,
            self.layer_idx,
            int(x_bf16.data_ptr()),
            int(eids_u32.data_ptr()),
            int(wts_f32.data_ptr()),
            m,
            topk,
            is_prefill,
            self.act_mode,
            self.swiglu_limit,
            self.linear_beta,
        )
        if hidden_states.dtype == torch.bfloat16 and getattr(self._runtime, "has_moe_bf16_io_api", False):
            y_bf16 = torch.empty((m, self.hidden_dim), dtype=torch.bfloat16, device=hidden_states.device)
            self._runtime.moe_forward_dev_bf16_io(*args, self.hidden_dim, int(y_bf16.data_ptr()))
            return y_bf16.reshape(*lead_shape, self.hidden_dim)

        y_f32 = torch.empty((m, self.padded_hidden), dtype=torch.float32, device=hidden_states.device)
        self._runtime.moe_forward_dev_bf16(*args, int(y_f32.data_ptr()))
        y_out = y_f32[:, : self.hidden_dim] if self.hidden_dim < self.padded_hidden else y_f32
        return y_out.to(dtype=hidden_states.dtype).reshape(*lead_shape, self.hidden_dim)

    def extra_repr(self) -> str:
        return (
            f"layer_idx={self.layer_idx}, num_experts={self.num_experts}, "
            f"hidden_dim={self.hidden_dim}, intermediate_dim={self.intermediate_dim}, "
            f"act_mode={self.act_mode}, mode=cuda_native"
        )


UTQMoE.__module__ = "utq.hf"
