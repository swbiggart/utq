# SPDX-License-Identifier: Apache-2.0
"""vLLM `UTQMoEMethod` (`FusedMoEMethodBase`) class builder for routed `utq.v1` MoE execution."""
from __future__ import annotations

import inspect
import pathlib
import sys
from typing import Any

from .._core.cuda_binders import resolve_cuda_device_id, verify_shard_metadata
from .._core.paths import require_safe_rel_path
from ..pack import verify_utq_safetensors
from .compat import _enforce_ep1, _select_experts_compat
from .resolve import _extract_moe_layer_idx, _normalize_vllm_activation


def _pkg() -> Any:
    return sys.modules["utq.vllm"]


def _make_vllm_moe_method_class(vllm_moe_base: type, *, has_vllm_moe_base: bool) -> type:
    """Construct `UTQMoEMethod` inheriting from the active vLLM `FusedMoEMethodBase`."""

    class UTQMoEMethod(vllm_moe_base):  # type: ignore[misc,valid-type]
        """vLLM `FusedMoEMethodBase` executing routed `utq.v1` MoE layers natively on CUDA (TP >= 1)."""

        def __init__(
            self,
            quant_config: Any,
            vllm_prefix: str,
            triplet_specs: tuple[
                tuple[str, dict[str, Any]], tuple[str, dict[str, Any]], tuple[str, dict[str, Any]]
            ],
            *,
            moe_config: Any = None,
        ) -> None:
            if has_vllm_moe_base:
                try:
                    sig = inspect.signature(vllm_moe_base.__init__)
                    params = [
                        p
                        for name, p in sig.parameters.items()
                        if name != "self"
                        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    ]
                    super().__init__(moe_config) if params else super().__init__()
                except (TypeError, ValueError):
                    super().__init__()
            if not hasattr(self, "moe"):
                self.moe = moe_config
            self.quant_config = quant_config
            self.vllm_prefix = str(vllm_prefix)
            self.triplet_specs = tuple((str(p), dict(info)) for p, info in triplet_specs)
            layer_idx = _extract_moe_layer_idx(self.triplet_specs[0][0])
            if layer_idx is None:
                raise ValueError(
                    f"UTQMoEMethod({self.vllm_prefix!r}) could not extract layer index from {self.triplet_specs[0][0]!r}"
                )
            self.layer_idx = int(layer_idx)

        @property
        def is_monolithic(self) -> bool:
            return False

        @property
        def mk_can_overlap_shared_experts(self) -> bool:
            # Let vLLM schedule shared experts (MULTI_STREAM_OVERLAPPED when enabled).
            # MK_INTERNAL_OVERLAPPED would require apply() to run them itself.
            return False

        @property
        def topk_indices_dtype(self) -> Any:
            try:
                import torch

                return torch.int32
            except ImportError:
                return None

        def maybe_roundup_sizes(
            self, hidden_size: int, intermediate_size_per_partition: int, act_dtype: Any, moe_parallel_config: Any
        ) -> tuple[int, int]:
            del act_dtype, moe_parallel_config
            return int(hidden_size), int(intermediate_size_per_partition)

        def get_fused_moe_quant_config(self, layer: Any) -> Any:
            del layer
            return None

        def maybe_make_prepare_finalize(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            return None

        def init_prepare_finalize(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            return None

        def select_gemm_impl(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            return None

        def create_weights(
            self,
            layer: Any,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: Any,
            **extra_weight_attrs: Any,
        ) -> None:
            import torch

            del extra_weight_attrs
            _enforce_ep1(layer, context=f"UTQMoEMethod.create_weights({self.vllm_prefix})")
            tp_rank, tp_world = _pkg()._get_tp_rank_and_size(layer)
            if tp_world > 1:
                g_sh = self.triplet_specs[0][1].get("shape")
                if isinstance(g_sh, list) and len(g_sh) == 3:
                    full_i = int(g_sh[1])
                    if full_i % (128 * tp_world) != 0:
                        raise ValueError(
                            f"UTQMoEMethod({self.vllm_prefix!r}) intermediate_size={full_i} is not "
                            f"divisible by 128 * tp_world ({128 * tp_world}) for zero-requantization TP={tp_world}."
                        )
            layer._utq_vllm_prefix = self.vllm_prefix
            layer._utq_triplet_specs = self.triplet_specs
            layer._utq_layer_idx = self.layer_idx
            layer._utq_tp_rank = int(tp_rank)
            layer._utq_tp_world = int(tp_world)
            layer._utq_num_experts = int(num_experts)
            layer._utq_expected_hidden = int(hidden_size)
            layer._utq_expected_inter_per_part = int(intermediate_size_per_partition)
            layer._utq_params_dtype = params_dtype
            layer._utq_act_mode = int(self.quant_config.moe_act_mode)
            layer._utq_swiglu_limit = float(self.quant_config.moe_swiglu_limit)
            layer._utq_linear_beta = float(self.quant_config.moe_linear_beta)
            layer._utq_prefill_threshold = int(self.quant_config.moe_prefill_threshold)
            layer._utq_prefill_mode = int(self.quant_config.moe_prefill_mode)
            layer._utq_device_id = -1
            layer._utq_padded_hidden = 0
            layer._utq_padded_inter = 0
            layer._utq_moe_loaded = False
            layer.register_buffer("_utq_device_anchor", torch.empty(0, dtype=params_dtype), persistent=False)

        def process_weights_after_loading(self, layer: Any) -> None:
            layer._utq_moe_loaded = False
            _enforce_ep1(layer, context=f"UTQMoEMethod.process_weights_after_loading({self.vllm_prefix})")
            pkg = _pkg()
            tp_rank = int(getattr(layer, "_utq_tp_rank", 0))
            tp_world = int(getattr(layer, "_utq_tp_world", 1))
            if tp_world <= 1:
                tp_rank, tp_world = pkg._get_tp_rank_and_size(layer)
            if not self.quant_config.model_dir:
                raise RuntimeError(
                    f"UTQConfig.model_dir was not populated before "
                    f"process_weights_after_loading({self.vllm_prefix!r}); ensure maybe_update_config() ran."
                )
            mdir = pathlib.Path(self.quant_config.model_dir)
            dev_id = resolve_cuda_device_id(getattr(layer, "_utq_device_anchor", None))
            (g_pfx, g_info), (u_pfx, u_info), (d_pfx, d_info) = self.triplet_specs
            shards = {str(g_info["shard"]), str(u_info["shard"]), str(d_info["shard"])}
            if len(shards) != 1:
                raise ValueError(
                    f"UTQMoEMethod({self.vllm_prefix!r}) triplet spans multiple shards: {sorted(shards)}"
                )
            shard_p = require_safe_rel_path(mdir, str(g_info["shard"]), f"utq moe shard {self.vllm_prefix!r}")
            verify_shard_metadata(
                shard_p, list(self.triplet_specs), verify_shard_fn=verify_utq_safetensors, check_rates_cbs=True
            )
            if tp_world > 1:
                g_sh = g_info.get("shape")
                if isinstance(g_sh, list) and len(g_sh) == 3 and int(g_sh[1]) % (128 * tp_world) != 0:
                    raise ValueError(
                        f"UTQMoEMethod({self.vllm_prefix!r}) intermediate_size={int(g_sh[1])} is not "
                        f"divisible by 128 * tp_world ({128 * tp_world}) for zero-requantization TP={tp_world}."
                    )
            rt = pkg._get_cuda_runtime(dev_id)
            pkg.ensure_utq_custom_op()
            state = self.quant_config._state()

            cache_key = (dev_id, str(shard_p), self.layer_idx, tp_rank, tp_world)
            cached = state.loaded_moe_layers_by_key.get(cache_key)
            if cached is not None:
                pad_e, pad_h, pad_i = cached
            else:
                if tp_world > 1:
                    pad_e, pad_h, pad_i = rt.load_moe_shard_tp(
                        self.layer_idx, shard_p, tp_rank=tp_rank, tp_world=tp_world, rate_x2=0, cb_id=0xFFFFFFFF
                    )
                else:
                    pad_e, pad_h, pad_i = rt.load_moe_shard(self.layer_idx, shard_p, rate_x2=0, cb_id=0xFFFFFFFF)
                state.loaded_moe_layers_by_key[cache_key] = (pad_e, pad_h, pad_i)
            if int(layer._utq_prefill_mode) == 4 and getattr(rt, "has_warm_decode_scratch_api", False):
                rt.warm_decode_scratch(1, 8, int(pad_h), int(pad_i))

            orig_e, orig_h, orig_i_local = int(pad_e), int(pad_h), int(pad_i)
            g_osh, u_osh, d_osh = g_info.get("orig_shape"), u_info.get("orig_shape"), d_info.get("orig_shape")
            parsed_orig: list[tuple[int, int, int]] = []
            if isinstance(g_osh, list) and len(g_osh) == 3:
                parsed_orig.append((int(g_osh[0]), int(g_osh[2]), int(g_osh[1])))
            if isinstance(u_osh, list) and len(u_osh) == 3:
                parsed_orig.append((int(u_osh[0]), int(u_osh[2]), int(u_osh[1])))
            if isinstance(d_osh, list) and len(d_osh) == 3:
                parsed_orig.append((int(d_osh[0]), int(d_osh[1]), int(d_osh[2])))
            if parsed_orig:
                if len(set(parsed_orig)) != 1:
                    raise ValueError(
                        f"UTQMoEMethod({self.vllm_prefix!r}) inconsistent orig_shape across triplet: "
                        f"gate={g_osh}, up={u_osh}, down={d_osh}"
                    )
                orig_e, orig_h, orig_i_full = parsed_orig[0]
                if tp_world > 1:
                    if orig_i_full != pad_i * tp_world:
                        raise ValueError(
                            f"UTQMoEMethod({self.vllm_prefix!r}) TP={tp_world} requires unpadded "
                            f"intermediate_size={pad_i * tp_world}, got orig_shape intermediate={orig_i_full}"
                        )
                    orig_i_local = pad_i
                else:
                    orig_i_local = orig_i_full
                if orig_e != pad_e or not (1 <= orig_h <= pad_h) or not (1 <= orig_i_local <= pad_i):
                    raise ValueError(
                        f"UTQMoEMethod({self.vllm_prefix!r}) orig dims {(orig_e, orig_h, orig_i_local)} "
                        f"out of range for padded {(pad_e, pad_h, pad_i)}"
                    )

            if pad_e != layer._utq_num_experts:
                raise ValueError(
                    f"UTQMoEMethod({self.vllm_prefix!r}) num_experts={pad_e} != vLLM expected {layer._utq_num_experts}"
                )
            if orig_h != layer._utq_expected_hidden:
                raise ValueError(
                    f"UTQMoEMethod({self.vllm_prefix!r}) hidden_size={orig_h} != vLLM expected {layer._utq_expected_hidden}"
                )
            if orig_i_local != layer._utq_expected_inter_per_part:
                raise ValueError(
                    f"UTQMoEMethod({self.vllm_prefix!r}) local intermediate_size={orig_i_local} != "
                    f"vLLM expected {layer._utq_expected_inter_per_part} (tp={tp_rank}/{tp_world})"
                )

            layer._utq_device_id = int(dev_id)
            layer._utq_padded_hidden = int(pad_h)
            layer._utq_padded_inter = int(pad_i)
            layer._utq_moe_op = pkg.ensure_utq_moe_custom_op()
            self.quant_config._record_utq_layer_loaded(list(self.triplet_specs))
            layer._utq_moe_loaded = True

        def apply(
            self,
            layer: Any,
            x: Any,
            router_logits: Any = None,
            top_k: int | None = None,
            renormalize: bool = True,
            use_grouped_topk: bool = False,
            topk_group: int | None = None,
            num_expert_group: int | None = None,
            global_num_experts: int = -1,
            expert_map: Any = None,
            custom_routing_function: Any = None,
            scoring_func: str = "softmax",
            routed_scaling_factor: float = 1.0,
            e_score_correction_bias: Any = None,
            apply_router_weight_on_input: bool = False,
            activation: Any = "silu",
            enable_eplb: bool = False,
            expert_load_view: Any = None,
            logical_to_physical_map: Any = None,
            logical_replica_count: Any = None,
            *,
            topk_weights: Any = None,
            topk_ids: Any = None,
            shared_experts: Any = None,
            shared_experts_input: Any = None,
            **extra_kwargs: Any,
        ) -> Any:
            del (
                global_num_experts, expert_load_view, logical_to_physical_map, logical_replica_count,
                shared_experts, shared_experts_input, extra_kwargs,
            )
            if not getattr(layer, "_utq_moe_loaded", False):
                raise RuntimeError(f"UTQMoEMethod.apply called before weights were loaded on {self.vllm_prefix!r}")
            if apply_router_weight_on_input or getattr(layer, "apply_router_weight_on_input", False):
                raise NotImplementedError(
                    f"UTQMoEMethod({self.vllm_prefix!r}) does not support apply_router_weight_on_input=True"
                )
            if expert_map is not None or getattr(layer, "expert_map", None) is not None:
                raise NotImplementedError(
                    f"UTQMoEMethod({self.vllm_prefix!r}) does not support expert parallelism (expert_map)"
                )
            if enable_eplb:
                raise NotImplementedError(f"UTQMoEMethod({self.vllm_prefix!r}) does not support EPLB")

            layer_act = getattr(layer, "activation", None)
            eff_activation = layer_act if (activation == "silu" and layer_act is not None) else activation
            eff_act_mode = _normalize_vllm_activation(eff_activation, int(layer._utq_act_mode))
            eff_swiglu_limit = float(layer._utq_swiglu_limit)
            layer_limit = getattr(layer, "swiglu_limit", None)
            if eff_act_mode == 0 and layer_limit is not None and float(layer_limit) > 0.0:
                eff_act_mode = 1
                eff_swiglu_limit = float(layer_limit)
            elif eff_act_mode == 2 and eff_swiglu_limit <= 0.0:
                eff_swiglu_limit = (
                    float(layer_limit) if (layer_limit is not None and float(layer_limit) > 0.0) else 7.0
                )

            if (
                topk_weights is None
                and topk_ids is None
                and router_logits is not None
                and top_k is not None
                and not isinstance(top_k, int)
                and hasattr(top_k, "dtype")
            ):
                topk_weights, topk_ids, router_logits, top_k = router_logits, top_k, None, None

            if topk_weights is None or topk_ids is None:
                if router_logits is None:
                    raise TypeError(
                        f"UTQMoEMethod.apply({self.vllm_prefix!r}) requires either (topk_weights, topk_ids) or router_logits"
                    )
                eff_top_k = int(top_k) if top_k is not None else int(getattr(layer, "top_k", 0))
                if eff_top_k <= 0:
                    raise ValueError(
                        f"UTQMoEMethod.apply({self.vllm_prefix!r}) requires top_k >= 1 when passing router_logits"
                    )
                topk_weights, topk_ids = _select_experts_compat(
                    layer, x, router_logits, top_k=eff_top_k, renormalize=renormalize,
                    use_grouped_topk=use_grouped_topk, topk_group=topk_group, num_expert_group=num_expert_group,
                    custom_routing_function=custom_routing_function, scoring_func=scoring_func,
                    routed_scaling_factor=routed_scaling_factor, e_score_correction_bias=e_score_correction_bias,
                )

            lead_shape = x.shape[:-1]
            in_dim = int(x.shape[-1])
            expected_hidden = int(layer._utq_expected_hidden)
            if in_dim != expected_hidden:
                raise ValueError(
                    f"UTQMoEMethod({self.vllm_prefix!r}) expected last dim {expected_hidden}, got {in_dim}"
                )
            # vLLM supplies flat, pre-routed batches on the graph path. Pass them
            # straight through to the BF16 I/O op without materializing views.
            x2d = x if x.ndim == 2 else x.reshape(-1, in_dim)
            idx2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(-1, int(topk_ids.shape[-1]))
            wt2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(-1, int(topk_weights.shape[-1]))
            moe_op = getattr(layer, "_utq_moe_op", None) or _pkg().ensure_utq_moe_custom_op()
            out = moe_op(
                x2d, idx2d, wt2d,
                int(layer._utq_device_id), int(layer._utq_layer_idx), int(layer._utq_num_experts),
                int(layer._utq_padded_hidden), expected_hidden,
                eff_act_mode, eff_swiglu_limit, float(layer._utq_linear_beta),
                int(layer._utq_prefill_threshold), int(layer._utq_prefill_mode),
            )
            return out if x.ndim == 2 else out.reshape(*lead_shape, expected_hidden)

    return UTQMoEMethod
