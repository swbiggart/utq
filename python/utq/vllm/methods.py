# SPDX-License-Identifier: Apache-2.0
"""vLLM `UTQLinearMethod` and `UTQEmbeddingMethod` class builders."""
from __future__ import annotations

import pathlib
import sys
from typing import Any

from .._core.cuda_binders import (
    build_fused_dense_plan,
    dtype_to_code,
    resolve_cuda_device_id,
    verify_shard_metadata,
)
from .._core.paths import require_safe_rel_path
from ..pack import verify_utq_safetensors
from .compat import _enforce_tp1
from .resolve import _materialize_embedding_chunked


def _pkg() -> Any:
    return sys.modules["utq.vllm"]


def _make_vllm_method_classes(
    vllm_linear_base: type,
    vllm_quant_method_base: type,
) -> tuple[type, type]:
    """Construct `(UTQLinearMethod, UTQEmbeddingMethod)` for the active vLLM base classes."""

    class UTQLinearMethod(vllm_linear_base):  # type: ignore[misc,valid-type]
        """vLLM `LinearMethodBase` executing unfused or fused `utq.v1` dense projections on CUDA at TP=1."""

        def __init__(
            self,
            quant_config: Any,
            vllm_prefix: str,
            sub_specs: list[tuple[str, dict[str, Any]]],
            *,
            is_lm_head: bool = False,
        ) -> None:
            self.quant_config = quant_config
            self.vllm_prefix = str(vllm_prefix)
            self.sub_specs = list(sub_specs)
            self.is_lm_head = bool(is_lm_head)
            self._fixed_head = self.is_lm_head and getattr(quant_config, "_fixed_batch", False)

        def create_weights(
            self,
            layer: Any,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: Any,
            **extra_weight_attrs: Any,
        ) -> None:
            import torch

            del extra_weight_attrs
            _enforce_tp1(layer, context=f"UTQLinearMethod.create_weights({self.vllm_prefix})")
            if int(input_size_per_partition) != int(input_size) or sum(
                int(x) for x in output_partition_sizes
            ) != int(output_size):
                raise NotImplementedError(
                    f"UTQLinearMethod({self.vllm_prefix!r}) requires TP=1 unsharded dims, got "
                    f"in=({input_size_per_partition}/{input_size}), "
                    f"out=({output_partition_sizes}/{output_size})."
                )
            layer._utq_vllm_prefix = self.vllm_prefix
            layer._utq_sub_specs = list(self.sub_specs)
            layer._utq_expected_in = int(input_size_per_partition)
            layer._utq_expected_out = sum(int(x) for x in output_partition_sizes)
            layer._utq_is_lm_head = self.is_lm_head
            layer._utq_params_dtype = params_dtype
            layer._utq_prefill_threshold = int(self.quant_config.prefill_threshold)
            layer._utq_legacy_prefill_threshold = int(self.quant_config.legacy_prefill_threshold)
            layer._utq_handles = []
            layer._utq_device_id = -1
            layer.register_buffer("_utq_device_anchor", torch.empty(0, dtype=params_dtype), persistent=False)

        def process_weights_after_loading(self, layer: Any) -> None:
            _enforce_tp1(layer, context=f"UTQLinearMethod.process_weights_after_loading({self.vllm_prefix})")
            if not self.quant_config.model_dir:
                raise RuntimeError(
                    f"UTQConfig.model_dir was not populated before "
                    f"process_weights_after_loading({self.vllm_prefix!r}); ensure maybe_update_config() ran."
                )
            pkg = _pkg()
            mdir = pathlib.Path(self.quant_config.model_dir)
            dev_id = resolve_cuda_device_id(getattr(layer, "_utq_device_anchor", None))
            rt = pkg._get_cuda_runtime(dev_id)
            pkg.ensure_utq_custom_op()
            state = self.quant_config._state()

            handles: list[tuple[int, int, int, int]] = []
            total_orig_n = 0
            shard_meta_cache: dict[pathlib.Path, dict[str, Any]] = {}
            for ckpt_pfx, tinfo in layer._utq_sub_specs:
                shard_p = require_safe_rel_path(mdir, str(tinfo["shard"]), f"utq dense shard {ckpt_pfx!r}")
                verify_shard_metadata(
                    shard_p,
                    [(ckpt_pfx, tinfo)],
                    verify_shard_fn=verify_utq_safetensors,
                    check_rates_cbs=True,
                    cache=shard_meta_cache,
                )
                cache_key = (dev_id, str(shard_p), ckpt_pfx)
                cached = state.loaded_handles_by_key.get(cache_key)
                if cached is not None:
                    handle, pad_n, pad_k, orig_n, orig_k = cached
                else:
                    handle, (pad_n, pad_k, orig_n, orig_k) = rt.load_dense_proj(
                        shard_p, ckpt_pfx, rate_x2=int(tinfo["bpw_x2"]), cb_id=int(tinfo["codebook_id"])
                    )
                    state.loaded_handles_by_key[cache_key] = (handle, pad_n, pad_k, orig_n, orig_k)
                orig_sh = tinfo.get("orig_shape")
                if isinstance(orig_sh, list) and len(orig_sh) == 2:
                    orig_n, orig_k = int(orig_sh[0]), int(orig_sh[1])
                if orig_k != layer._utq_expected_in:
                    raise ValueError(
                        f"UTQ projection {ckpt_pfx!r} in_features={orig_k} != vLLM layer "
                        f"{self.vllm_prefix!r} expected {layer._utq_expected_in}"
                    )
                handles.append((int(handle), int(pad_k), int(pad_n), int(orig_n)))
                total_orig_n += int(orig_n)

            if layer._utq_is_lm_head:
                if not (1 <= total_orig_n <= layer._utq_expected_out):
                    raise ValueError(
                        f"UTQ lm_head {self.vllm_prefix!r} out_features={total_orig_n} out of range for "
                        f"vLLM expected {layer._utq_expected_out}"
                    )
            elif total_orig_n != layer._utq_expected_out:
                raise ValueError(
                    f"UTQ projection {self.vllm_prefix!r} combined out_features={total_orig_n} != "
                    f"vLLM expected {layer._utq_expected_out} (sub_specs={[p for p, _ in layer._utq_sub_specs]})"
                )

            handle_ids, col_offsets, padded_outs, orig_outs, su_group_ids, pad_in_0 = build_fused_dense_plan(
                rt, handles, label=self.vllm_prefix
            )
            layer._utq_handles = handles
            layer._utq_device_id = dev_id
            layer._utq_handle_ids = handle_ids
            layer._utq_col_offsets = col_offsets
            layer._utq_padded_outs = padded_outs
            layer._utq_orig_outs = orig_outs
            layer._utq_su_group_ids = su_group_ids
            layer._utq_padded_in = pad_in_0
            layer._utq_fused_op = pkg.ensure_utq_fused_custom_op()
            self.quant_config._record_utq_layer_loaded(self.sub_specs)

        def apply(self, layer: Any, x: Any, bias: Any | None = None) -> Any:
            if not layer._utq_handles:
                raise RuntimeError(
                    f"UTQLinearMethod.apply called before weights were loaded on {self.vllm_prefix!r}"
                )
            lead_shape = x.shape[:-1]
            in_dim = int(x.shape[-1])
            if in_dim != layer._utq_expected_in:
                raise ValueError(
                    f"UTQLinearMethod({self.vllm_prefix!r}) expected last dim {layer._utq_expected_in}, got {in_dim}"
                )
            x2d = x.reshape(-1, in_dim)
            # Only pad small sampling heads when fixed-width deterministic batch is active.
            pad_head = self._fixed_head and x.ndim == 2 and 0 < x.size(0) < 8
            if pad_head:
                import torch

                x2d = torch.nn.functional.pad(x2d, (0, 0, 0, 8 - x.size(0)))
            expected_out = int(layer._utq_expected_out)
            fused_op = getattr(layer, "_utq_fused_op", None) or _pkg().ensure_utq_fused_custom_op()
            out = fused_op(
                x2d,
                int(layer._utq_device_id),
                layer._utq_handle_ids,
                layer._utq_col_offsets,
                layer._utq_padded_outs,
                layer._utq_orig_outs,
                layer._utq_su_group_ids,
                int(layer._utq_padded_in),
                expected_out,
                int(layer._utq_prefill_threshold),
                int(layer._utq_legacy_prefill_threshold),
            )
            if pad_head:
                out = out[: x.size(0)]
            if bias is not None:
                out = out + (bias if bias.dtype == out.dtype else bias.to(dtype=out.dtype))
            return out.reshape(*lead_shape, expected_out)

    class UTQEmbeddingMethod(vllm_quant_method_base):  # type: ignore[misc,valid-type]
        """vLLM `QuantizeMethodBase` for native compressed `utq.v1` embeddings (capture-safe, TP=1)."""

        def __init__(self, quant_config: Any, vllm_prefix: str, ckpt_prefix: str, tinfo: dict[str, Any]) -> None:
            self.quant_config = quant_config
            self.vllm_prefix = str(vllm_prefix)
            self.ckpt_prefix = str(ckpt_prefix)
            self.tinfo = dict(tinfo)

        def create_weights(
            self,
            layer: Any,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: Any,
            **extra_weight_attrs: Any,
        ) -> None:
            import torch

            del extra_weight_attrs
            _enforce_tp1(layer, context=f"UTQEmbeddingMethod.create_weights({self.vllm_prefix})")
            if int(input_size_per_partition) != int(input_size) or sum(
                int(x) for x in output_partition_sizes
            ) != int(output_size):
                raise NotImplementedError(
                    f"UTQEmbeddingMethod({self.vllm_prefix!r}) requires TP=1 unsharded dims, got "
                    f"in=({input_size_per_partition}/{input_size}), "
                    f"out=({output_partition_sizes}/{output_size})."
                )
            layer._utq_vllm_prefix = self.vllm_prefix
            layer._utq_ckpt_prefix = self.ckpt_prefix
            layer._utq_tinfo = dict(self.tinfo)
            layer._utq_expected_in = int(input_size_per_partition)
            layer._utq_expected_out = sum(int(x) for x in output_partition_sizes)
            layer._utq_params_dtype = params_dtype
            layer._utq_embed_handle = -1
            layer._utq_device_id = -1
            layer._utq_orig_v = 0
            layer._utq_orig_d = 0
            layer._utq_out_dtype_code = 0
            layer._utq_fallback_weight = None
            layer.register_buffer("_utq_device_anchor", torch.empty(0, dtype=params_dtype), persistent=False)

        def process_weights_after_loading(self, layer: Any) -> None:
            import torch

            _enforce_tp1(layer, context=f"UTQEmbeddingMethod.process_weights_after_loading({self.vllm_prefix})")
            if not self.quant_config.model_dir:
                raise RuntimeError(
                    f"UTQConfig.model_dir was not populated before "
                    f"process_weights_after_loading({self.vllm_prefix!r}); ensure maybe_update_config() ran."
                )
            pkg = _pkg()
            mdir = pathlib.Path(self.quant_config.model_dir)
            dev_id = resolve_cuda_device_id(getattr(layer, "_utq_device_anchor", None))
            shard_p = require_safe_rel_path(mdir, str(self.tinfo["shard"]), f"utq embedding shard {self.ckpt_prefix!r}")
            verify_shard_metadata(
                shard_p, [(self.ckpt_prefix, self.tinfo)], verify_shard_fn=verify_utq_safetensors, check_rates_cbs=True
            )
            rt = pkg._get_cuda_runtime(dev_id)
            pkg.ensure_utq_custom_op()
            state = self.quant_config._state()

            if rt.has_embed_lookup_api:
                cache_key = (dev_id, str(shard_p), self.ckpt_prefix)
                cached = state.loaded_handles_by_key.get(cache_key)
                if cached is not None:
                    handle, pad_v, pad_d, orig_v, orig_d = cached
                else:
                    handle, (pad_v, pad_d, orig_v, orig_d) = rt.load_dense_proj(
                        shard_p,
                        self.ckpt_prefix,
                        rate_x2=int(self.tinfo["bpw_x2"]),
                        cb_id=int(self.tinfo["codebook_id"]),
                    )
                    state.loaded_handles_by_key[cache_key] = (handle, pad_v, pad_d, orig_v, orig_d)
                orig_sh = self.tinfo.get("orig_shape")
                if isinstance(orig_sh, list) and len(orig_sh) == 2:
                    orig_v, orig_d = int(orig_sh[0]), int(orig_sh[1])
                if orig_d != layer._utq_expected_in:
                    raise ValueError(
                        f"UTQ embedding {self.ckpt_prefix!r} embedding_dim={orig_d} != vLLM layer "
                        f"{self.vllm_prefix!r} expected {layer._utq_expected_in}"
                    )
                if not (1 <= orig_v <= layer._utq_expected_out):
                    raise ValueError(
                        f"UTQ embedding {self.ckpt_prefix!r} num_embeddings={orig_v} out of range for "
                        f"vLLM expected {layer._utq_expected_out}"
                    )
                layer._utq_embed_handle = int(handle)
                layer._utq_device_id = dev_id
                layer._utq_orig_v = int(orig_v)
                layer._utq_orig_d = int(orig_d)
                layer._utq_out_dtype_code = dtype_to_code(layer._utq_params_dtype)
                layer._utq_embed_op = pkg.ensure_utq_embed_custom_op()
                layer._utq_fallback_weight = None
            else:
                w_cpu = _materialize_embedding_chunked(
                    shard_p, self.ckpt_prefix, self.tinfo, out_dtype=layer._utq_params_dtype
                )
                layer._utq_fallback_weight = w_cpu.to(device=torch.device("cuda", dev_id))
                layer._utq_device_id = dev_id

            self.quant_config._record_utq_layer_loaded([(self.ckpt_prefix, self.tinfo)])

        def embedding(self, layer: Any, input_: Any) -> Any:
            import torch.nn.functional as F

            fb_w = getattr(layer, "_utq_fallback_weight", None)
            if fb_w is not None:
                return F.embedding(input_, fb_w)
            handle = int(getattr(layer, "_utq_embed_handle", -1))
            if handle < 0:
                raise RuntimeError(
                    f"UTQEmbeddingMethod.embedding called before weights were loaded on {self.vllm_prefix!r}"
                )
            embed_op = getattr(layer, "_utq_embed_op", None) or _pkg().ensure_utq_embed_custom_op()
            return embed_op(
                input_,
                int(layer._utq_device_id),
                handle,
                int(layer._utq_orig_v),
                int(layer._utq_orig_d),
                int(layer._utq_out_dtype_code),
            )

        def apply(self, layer: Any, x: Any, bias: Any | None = None) -> Any:
            del layer, x, bias
            raise NotImplementedError(
                f"UTQEmbeddingMethod({self.vllm_prefix!r}) only implements embedding(); "
                "ParallelLMHead uses UTQLinearMethod."
            )

    return UTQLinearMethod, UTQEmbeddingMethod


def _make_int8_method(vllm_linear_base: type) -> type:
    class UTQInt8LinearMethod(vllm_linear_base):
        """Keep packed group-64 parameters through loading, compile and graph replay."""

        def create_weights(
            self, layer, input_size_per_partition, output_partition_sizes,
            input_size, output_size, params_dtype, **extra_weight_attrs,
        ):
            import torch

            from .aux_quant import ensure_aux_ops

            n, k = sum(output_partition_sizes), input_size_per_partition
            if k % 64 or k != input_size or n != output_size:
                raise ValueError("int8_gs64 requires unsharded linears with input width divisible by 64")
            ensure_aux_ops()
            padding = getattr(layer, "padding_size", 0)
            for name, width, dtype in (("weight", k, torch.int8), ("weight_scale", k // 64, torch.float16)):
                param = torch.nn.Parameter(torch.empty(n, width, dtype=dtype), requires_grad=False)
                param.input_dim = 1
                param.output_dim = 0
                for key, value in extra_weight_attrs.items():
                    setattr(param, key, value)
                if padding:
                    param.data[-padding:].zero_()
                    param.weight_loader_numel = param[:-padding].numel()
                    param.fill_on_reload = True
                layer.register_parameter(name, param)

        def apply(self, layer, x, bias=None):
            from .aux_quant import int8_linear

            out = int8_linear(x, layer.weight, layer.weight_scale)
            return out if bias is None else out + bias

    return UTQInt8LinearMethod
