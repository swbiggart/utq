# SPDX-License-Identifier: Apache-2.0
"""Qwen4 vLLM adapters for projections and embeddings outside get_quant_method."""
from __future__ import annotations

import functools
import inspect
import re

from .aux_quant import ensure_aux_ops, matches_int8, nf4_gather


def _make_ple_method(base):
    class UTQNF4PLEMethod(base):
        supports_pre_processed_weights = False
        requires_device_loading = False

        def create_weights(
            self, layer, input_size_per_partition, output_partition_sizes,
            input_size, output_size, params_dtype, **extra_weight_attrs,
        ):
            import torch
            from vllm.model_executor.parameter import ModelWeightParameter

            ensure_aux_ops()
            width = input_size_per_partition
            if width % 64:
                raise ValueError("NF4 PLE head width must be divisible by 64")
            for name, divisor, dtype in (("weight", 2, torch.uint8), ("weight_scale", 64, torch.float16)):
                data = layer.allocate_embedding_weight(sum(output_partition_sizes), width // divisor, dtype)
                param = ModelWeightParameter(
                    data=data, input_dim=1, output_dim=0, weight_loader=extra_weight_attrs["weight_loader"],
                )
                if hasattr(layer, "register_embedding_weight"):
                    layer.register_embedding_weight(name, param, data)
                else:
                    layer.register_parameter(name, param)
            if layer.weight.device.type == "cpu" and layer.weight.is_pinned():
                from vllm.platforms import current_platform

                # Use zero-copy CUDA views when vLLM exposes get_accelerator_view_from_cpu_tensor
                # (required for FakeTensor single-device full-graph tracing on nightly vLLM),
                # falling back to pinned host tensors on older Qwen4 vLLM builds.
                get_view = getattr(current_platform, "get_accelerator_view_from_cpu_tensor", None)
                if callable(get_view):
                    layer_uva = getattr(layer, "_uva_weight", None)
                    self._uva_weight = get_view(layer.weight) if layer_uva is None else layer_uva
                    self._uva_scales = get_view(layer.weight_scale)
                else:
                    self._uva_weight = layer.weight
                    self._uva_scales = layer.weight_scale

        def lookup_dtype(self, layer):
            return layer.params_dtype

        def embedding(self, layer, input_):
            return nf4_gather(layer.weight, layer.weight_scale, input_, layer.params_dtype)

        def lookup_from_pinned(self, layer, ids, output):
            start = layer.shard_indices.org_vocab_start_index
            rows = layer.shard_indices.org_vocab_end_index - start
            scales = getattr(self, "_uva_scales", layer.weight_scale)
            uva_w = getattr(layer, "_uva_weight", None)
            if uva_w is None:
                uva_w = getattr(self, "_uva_weight", None)
            weight = uva_w if (scales.is_cuda and uva_w is not None) else layer.weight
            values = nf4_gather(weight[:rows], scales[:rows], ids, output.dtype, start)
            output.copy_(values.view_as(output))

        def dequantize(self, layer, embeddings, output_dtype):
            return embeddings.to(output_dtype)

        def process_weights_after_loading(self, layer):
            _validate_ple_coverage(layer)
            super_fn = getattr(super(), "process_weights_after_loading", None)
            if callable(super_fn):
                super_fn(layer)

    return UTQNF4PLEMethod


_PLE_KEY = re.compile(r"ngram_embedding\.(?:shard_(\d+)\.)?(weight|weight_scale)$")


def _validate_ple_coverage(embedding) -> None:
    """Fail closed after all checkpoint shards finish streaming if NF4 PLE coverage is incomplete."""
    state = getattr(embedding, "_utq_nf4_ple_state", None)
    if not isinstance(state, dict):
        raise ValueError("Incomplete or mismatched NF4 PLE shard coverage: no NF4 PLE weights loaded")
    parts = int(state["parts"])
    seen_shards = state["seen_shards"]
    seen_full = state["seen_full"]
    expected_shards = set(range(parts))
    w_ok = seen_full["weight"] or (seen_shards["weight"] == expected_shards)
    s_ok = seen_full["weight_scale"] or (seen_shards["weight_scale"] == expected_shards)
    if not (w_ok and s_ok) or (seen_full["weight"] != seen_full["weight_scale"]):
        raise ValueError(
            f"Incomplete or mismatched NF4 PLE shard coverage: "
            f"weight={('full' if seen_full['weight'] else sorted(seen_shards['weight']))}, "
            f"weight_scale={('full' if seen_full['weight_scale'] else sorted(seen_shards['weight_scale']))} "
            f"(expected parts={parts})"
        )


def _load_ple(module, weights, original):
    """Let vLLM own hash buffers and row placement across multi-shard AutoWeightsLoader calls."""
    embedding = module.ngram_embedding
    parts = int(module.split_ngram_parts)
    if parts <= 0:
        raise ValueError(f"Invalid NF4 PLE split_ngram_parts={parts}: must be > 0")
    rows = int(embedding.org_vocab_size)
    step = (rows + parts - 1) // parts
    state = getattr(embedding, "_utq_nf4_ple_state", None)
    if state is None:
        state = {
            "parts": parts,
            "seen_shards": {"weight": set(), "weight_scale": set()},
            "seen_full": {"weight": False, "weight_scale": False},
        }
        embedding._utq_nf4_ple_state = state
    elif not isinstance(state, dict) or state.get("parts") != parts:
        raise ValueError(f"Immutable NF4 PLE split_ngram_parts mismatch: expected {state.get('parts')}, got {parts}")
    seen_shards = state["seen_shards"]
    seen_full = state["seen_full"]
    loaded_fields: set[str] = set()

    def remaining():
        for name, tensor in weights:
            match = _PLE_KEY.fullmatch(name)
            if not match:
                yield name, tensor
                continue
            index, field = match.groups()
            other_field = "weight_scale" if field == "weight" else "weight"
            if index is None:
                if seen_full[field] or seen_shards[field] or seen_shards[other_field]:
                    raise ValueError(f"Duplicate or mixed NF4 PLE layout for {name}")
                idx = None
                start, count = 0, rows
            else:
                idx = int(index)
                if idx < 0 or idx >= parts or seen_full[field] or seen_full[other_field] or idx in seen_shards[field]:
                    raise ValueError(f"Invalid, duplicate, or mixed NF4 PLE shard {name} (parts={parts})")
                start = idx * step
                count = min(step, rows - start)
            param = getattr(embedding, field)
            if start >= rows or count <= 0 or tensor.dtype != param.dtype or tensor.shape != (count, param.shape[1]):
                raise ValueError(f"Invalid NF4 PLE shard {name}: {tensor.dtype} {tuple(tensor.shape)}")
            param.weight_loader(param, tensor, checkpoint_start=start)
            if idx is None:
                seen_full[field] = True
            else:
                seen_shards[field].add(idx)
            loaded_fields.add(f"ngram_embedding.{field}")

    other = original(module, remaining())
    return loaded_fields | other


def _prepare_ple(config_cls):
    from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpNGramEmbedding, Qwen4ExpPLEEmbeddingMethod

    factory = Qwen4ExpPLEEmbeddingMethod.from_quant_config
    if getattr(factory, "_utq_nf4", False):
        return []
    method = _make_ple_method(Qwen4ExpPLEEmbeddingMethod)
    original = Qwen4ExpNGramEmbedding.load_weights

    @functools.wraps(factory)
    def choose(quant_config, prefix, embedding_dtype=None):
        if isinstance(quant_config, config_cls) and quant_config.ple_embedding_dtype == "nf4_gs64":
            return method()
        return factory(quant_config, prefix, embedding_dtype)

    @functools.wraps(original)
    def load(module, weights):
        if isinstance(module.ngram_embedding.embedding_method, method):
            return _load_ple(module, weights, original)
        return original(module, weights)

    choose._utq_nf4 = True
    return [
        (Qwen4ExpNGramEmbedding, "load_weights", original, load),
        (
            Qwen4ExpPLEEmbeddingMethod,
            "from_quant_config",
            Qwen4ExpPLEEmbeddingMethod.__dict__.get("from_quant_config", factory),
            staticmethod(choose),
        ),
    ]


def _prepare_hc(config_cls):
    import torch
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    from . import UTQInt8LinearMethod

    original = GatedResidual.__init__
    if getattr(original, "_utq_int8", False):
        return []
    orig_down = GatedResidual._down_and_inject
    orig_up = GatedResidual._up_gate_mix
    signature = inspect.signature(original)

    @functools.wraps(original)
    def init(module, *args, **kwargs):
        original(module, *args, **kwargs)
        config = getattr(get_current_vllm_config_or_none(), "quant_config", None)
        if (
            not isinstance(config, config_cls)
            or not config.int8_gs64_tensors
            or not getattr(config, "use_int8_hc", False)
        ):
            return
        prefix = signature.bind(module, *args, **kwargs).arguments.get("prefix", "")
        for name in ("input_mix_weight_down", "input_mix_weight_down_block_inject", "input_mix_weight_up"):
            layer = getattr(module, name, None)
            path = f"{prefix}.{name}"
            if layer is None or not matches_int8(config, path):
                continue
            # Qwen4 deliberately constructs these layers with quant_config=None.
            # Replace their empty parameters before loading and disable shortcuts
            # which bypass Linear.forward and assume dense BF16 storage.
            layer.quant_method = config.get_quant_method(layer, path)
            layer.quant_method.create_weights(
                layer, layer.input_size, getattr(layer, "output_partition_sizes", [layer.output_size]),
                layer.input_size, layer.output_size, layer.params_dtype, weight_loader=layer.weight_loader,
            )
            family = "_use_hc_up_gate_mix" if name == "input_mix_weight_up" else "_use_hc_down_silu"
            for attr in vars(module):
                if attr.startswith(family):
                    setattr(module, attr, False)

    def eligible(layer, linear_cls, x):
        # LoRA can replace the module after construction. Never bypass its
        # forward. Compiled graphs make the M <= 32 choice inside the CUDA op.
        return (
            isinstance(layer, linear_cls)
            and isinstance(layer.quant_method, UTQInt8LinearMethod)
            and layer.weight.dtype == torch.int8
            and x.is_cuda and x.ndim == 2 and x.dtype in (torch.float16, torch.bfloat16)
            and x.shape[-1] % 64 == 0
            and (torch.compiler.is_compiling() or 1 <= x.shape[0] <= 32)
        )

    @functools.wraps(orig_down)
    def down(self, xn):
        if self.use_combine:
            layer = self.input_mix_weight_down_block_inject
            linear_cls = MergedColumnParallelLinear
        else:
            layer = self.input_mix_weight_down
            linear_cls = ReplicatedLinear
        if not eligible(layer, linear_cls, xn):
            return orig_down(self, xn)
        return torch.ops.utq.hc_down_silu_int8(
            xn, layer.weight, layer.weight_scale, self.hc_lowrank, self.hc_count, self.use_combine,
        )

    @functools.wraps(orig_up)
    def up(self, lowrank, xn):
        layer = self.input_mix_weight_up
        if not eligible(layer, ReplicatedLinear, lowrank) or not xn.is_cuda:
            return orig_up(self, lowrank, xn)
        return torch.ops.utq.hc_up_gate_mix_int8(lowrank, xn, layer.weight, layer.weight_scale, self.hc_count)

    init._utq_int8 = True
    return [
        (GatedResidual, "__init__", original, init),
        (GatedResidual, "_down_and_inject", orig_down, down),
        (GatedResidual, "_up_gate_mix", orig_up, up),
    ]


def prepare_qwen4_hooks(config):
    """Prepare transactional `(cls, attr, orig, replacement)` patches for requested Qwen4 aux features."""
    patches = []
    if config.ple_embedding_dtype == "nf4_gs64":
        patches.extend(_prepare_ple(type(config)))
    if getattr(config, "use_int8_hc", False) and any("hyper_connection" in key for key in config.int8_gs64_tensors):
        patches.extend(_prepare_hc(type(config)))
    return patches
