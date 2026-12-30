# SPDX-License-Identifier: Apache-2.0
"""Contiguous CUDA placement for direct checkpoint loading and inference."""
from __future__ import annotations

import warnings
from copy import copy
from threading import local
from typing import Any

from .._core.cuda_binders import bind_tied_lm_head, require_cuda_compute_capability, swap_hf_moe_modules
from .._core.cuda_ops import UtqCudaRuntime
from .._core.model_specs import is_mtp_key
from .helpers import _config_tie_word_embeddings
from .model_paths import _get_submodule
from .skeleton import _SHARDED_WEIGHT_RX, _build_empty_skeleton, _load_hf_config


def _decoder_relative_path(key: str) -> str:
    for prefix in ("model.language_model.", "language_model.model.", "model.", "language_model."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def _config_value(cfg: Any, key: str, default: Any = None) -> Any:
    return cfg.get(key, default) if isinstance(cfg, dict) else getattr(cfg, key, default)


def is_optional_mtp_key(name: str, hf_cfg_or_dict: Any = None) -> bool:
    """Recognize explicit draft heads and only the declared trailing decoder layers."""
    if is_mtp_key(name):
        return True
    text = _config_value(hf_cfg_or_dict, "text_config")
    cfg = hf_cfg_or_dict if text is None else text
    count = _config_value(cfg, "num_nextn_predict_layers", 0)
    if type(count) is not int or count <= 0:
        return False
    start = _config_value(cfg, "num_hidden_layers")
    if type(start) is not int or start <= 0:
        return False
    path = _decoder_relative_path(name)
    if not path.startswith("layers."):
        return False
    index = path[len("layers."):].partition(".")[0]
    return index.isdecimal() and start <= int(index) < start + count


def validate_gpus(gpus, materialize: bool) -> tuple[int, ...]:
    if gpus is None:
        return ()
    if not isinstance(gpus, (list, tuple)) or not gpus or any(type(g) is not int or g < 0 for g in gpus):
        raise ValueError("gpus requires a nonempty list or tuple of nonnegative CUDA device IDs")
    if len(set(gpus)) != len(gpus):
        raise ValueError("gpus requires distinct CUDA device IDs")
    if len(gpus) > 1 and materialize:
        raise ValueError("Multi-GPU loading requires materialize=False")

    import torch

    if len(gpus) == 1:
        if torch.cuda.is_available() and gpus[0] >= torch.cuda.device_count():
            raise ValueError(f"Invalid CUDA device ID: {gpus[0]}")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Multi-GPU loading requires CUDA")
        for g in gpus:
            require_cuda_compute_capability(torch, g, context="utq.hf.load")
    return tuple(gpus)


def select_devices(device, gpus, materialize):
    import torch

    devices = validate_gpus(gpus, materialize)
    dev = torch.device(device)
    if devices:
        if dev.type != "cuda" or dev.index not in (None, devices[0]):
            raise ValueError(f"device={dev} conflicts with first GPU cuda:{devices[0]}")
        dev = torch.device("cuda", devices[0])
    return dev, devices


def tied_embedding(tensors) -> bool:
    return any(entry["kind"] == "embedding" and entry.get("tied_weights") is True for entry in tensors.values())


def open_runtime(model, tensors, dev, devices, *, materialize, has_moe, runtime_lib, auto_build_cuda, runtime_cls):
    """Only a single GPU without packed experts can fall back to materialization."""
    import torch

    if len(devices) > 1:
        placement = Placement(model, devices, tied=tied_embedding(tensors))
        return placement, placement.open_runtimes(runtime_lib, auto_build_cuda), False
    if dev.type != "cuda" or materialize:
        return None, None, materialize
    dev_id = dev.index if dev.index is not None else torch.cuda.current_device()
    require_cuda_compute_capability(torch, dev_id, context="utq.hf.load")
    try:
        runtime = runtime_cls(device_id=dev_id, so_path=runtime_lib, auto_build=auto_build_cuda)
    except Exception as exc:
        if has_moe:
            raise RuntimeError(
                f"UTQMoE requires native CUDA runtime (`libutq_cuda_runtime.so`), which failed to load: {exc}"
            ) from exc
        warnings.warn(f"Falling back to materialized PyTorch UTQ path (CUDA runtime unavailable: {exc})", stacklevel=3)
        return None, None, True
    return None, runtime, False


def bind_head(placement, model, mdir, entry, tensors, passthrough, **kwargs):
    head = placement.head if placement else "lm_head"
    if entry is not None and head not in tensors and f"{head}.weight" not in passthrough:
        bind = placement.bind_tied if placement else bind_tied_lm_head
        bind(model, mdir, entry, **kwargs)


def _attach_boundary(module: Any, device: Any) -> None:
    import torch

    state = local()

    def move(value):
        if torch.is_tensor(value):
            return value.to(device=device)
        if isinstance(value, tuple):
            items = tuple(move(item) for item in value)
            return type(value)(*items) if hasattr(value, "_fields") else items
        if isinstance(value, list):
            return [move(item) for item in value]
        if isinstance(value, dict):
            # Preserve mapping state and keep ModelOutput attributes in sync via __setitem__.
            result = copy(value)
            for key, item in value.items():
                result[key] = move(item)
            return result
        return value

    def enter(_module, args, kwargs):
        if not hasattr(state, "previous"):
            state.previous = []
        state.previous.append(torch.cuda.current_device())
        torch.cuda.set_device(device)
        return move(args), move(kwargs)

    def leave(_module, _args, _output):
        if getattr(state, "previous", None):
            torch.cuda.set_device(state.previous.pop())

    module.register_forward_pre_hook(enter, with_kwargs=True, prepend=True)
    module.register_forward_hook(leave, always_call=True)


def plan_placements(base_dir, groups):
    """Validate each worker against one local, empty skeleton before teacher generation."""
    config = _load_hf_config(base_dir)
    model = _build_empty_skeleton(config, prefer_causal_lm=False, local_files_only=True)
    return {group: Placement(model, group, tied=False) for group in groups}


def cuda_capacity(gpu: int) -> int:
    """Reserve five percent of physical memory for activations and runtime allocations."""
    import torch

    free, total = torch.cuda.mem_get_info(gpu)
    return max(0, min(free, total) - total // 20)


class Placement:
    """Resolve skeleton paths before replacing modules, then hook the replacements."""

    def __init__(self, model: Any, gpus: tuple[int, ...], *, tied: bool):
        import torch

        from ..calibrate.discovery import _find_decoder_layers

        prefix, layers = _find_decoder_layers(model)
        if len(layers) < len(gpus):
            raise ValueError("Each GPU must have at least one decoder layer")
        self.prefix = prefix + "."
        self.devices = {g: torch.device("cuda", g) for g in gpus}
        self.first = self.devices[gpus[0]]
        self.last = self.devices[gpus[-1]]
        count, extra = divmod(len(layers), len(gpus))
        self.layer_devices = tuple(
            self.devices[g] for i, g in enumerate(gpus) for _ in range(count + (i < extra))
        )
        parent = prefix.removesuffix("layers")
        self.embed = parent + "embed_tokens"
        self.parent = parent
        self.post_layer = (parent + "norm", parent + "hc_head", parent + "hyper_connection_mixer")
        self.head = next((p for p in ("lm_head", "language_model.lm_head", parent + "lm_head")
                          if _get_submodule(model, p) is not None), "lm_head")
        embedding = _get_submodule(model, self.embed)
        head = _get_submodule(model, self.head)
        if embedding is None or head is None:
            raise ValueError("Multi-GPU loading requires embed_tokens and lm_head")
        weight = getattr(embedding, "weight", None)
        self.tied = tied or _config_tie_word_embeddings(getattr(model, "config", None)) or (
            weight is not None and weight is getattr(head, "weight", None)
        )
        self.cpu_only = tuple(getattr(model, "_no_placement_params", ()) or ())
        self.runtimes: dict[int, UtqCudaRuntime] = {}

    def open_runtimes(self, runtime_lib, auto_build_cuda):
        import torch

        try:
            for g in self.devices:
                with torch.cuda.device(g):
                    self.runtimes[g] = UtqCudaRuntime(device_id=g, so_path=runtime_lib, auto_build=auto_build_cuda)
        except Exception:
            for runtime in self.runtimes.values():
                runtime.close()
            raise
        return self.runtimes[self.first.index]

    def device_for(self, name: str):
        import torch

        if name.endswith(self.cpu_only):
            return torch.device("cpu")
        if name.startswith(self.prefix):
            index = name[len(self.prefix):].partition(".")[0]
            if not index.isdecimal() or int(index) >= len(self.layer_devices):
                raise ValueError(f"Invalid decoder layer path: {name}")
            return self.layer_devices[int(index)]
        if any(name == path or name.startswith(path + ".") for path in self.post_layer):
            return self.last
        if name == self.head or name.startswith(self.head + "."):
            return self.first if self.tied else self.last
        return self.first

    def _checkpoint_path(self, key: str) -> str:
        # Packed suffixes need not exist on the skeleton. Normalize the text wrapper first.
        if match := _SHARDED_WEIGHT_RX.match(key):
            key = match.group(1) + ".weight"
        key = _decoder_relative_path(key)
        if key.startswith("lm_head."):
            return self.head + key[len("lm_head"):]
        return self.parent + key

    def infeasible_reason(self, tensor_bytes: dict[str, int], tensors: dict) -> str | None:
        """Check this candidate's packed and passthrough weights on their actual worker devices."""
        placement = copy(self)
        placement.tied = self.tied or tied_embedding(tensors)
        required = dict.fromkeys(self.devices, 0)
        for key, size in tensor_bytes.items():
            target = placement.device_for(self._checkpoint_path(key))
            if target.type == "cuda":
                required[target.index] += size
        for gpu, size in required.items():
            capacity = cuda_capacity(gpu)
            if size > capacity:
                return f"Candidate infeasible on cuda:{gpu}: {size} weight bytes exceed {capacity} available bytes"
        return None

    def bind_tied(self, model, mdir, entry, *, get_submodule, set_submodule, **kwargs):
        # The shared binder addresses the output head relative to a causal decoder.
        return bind_tied_lm_head(
            model, mdir, entry,
            get_submodule=lambda m, name: get_submodule(m, self.head if name == "lm_head" else name),
            set_submodule=lambda m, name, value: set_submodule(m, self.head if name == "lm_head" else name, value),
            **kwargs,
        )

    def swap_moe(self, model, mdir, _runtime, groups, indices, **kwargs):
        import torch

        by_gpu: dict[int, dict] = {}
        resolve = kwargs.get("resolve_target_fn")
        map_name = kwargs.get("map_name", str)
        for name, group in groups.items():
            resolved = resolve(model, name) if resolve else None
            mod_path = resolved[0] if resolved else map_name(name)
            g = self.device_for(mod_path).index
            by_gpu.setdefault(g, {})[name] = group
        for g, subset in by_gpu.items():
            with torch.cuda.device(g):
                swap_hf_moe_modules(model, mdir, self.runtimes[g], subset,
                                    {name: indices[name] for name in subset}, **kwargs)

    def finish(self, model: Any) -> None:
        embedding = _get_submodule(model, self.embed)
        head = _get_submodule(model, self.head)
        # Loading a passthrough parameter replaces the skeleton's shared Parameter object.
        if self.tied and getattr(getattr(head, "weight", None), "is_meta", False):
            if getattr(embedding, "weight", None) is not None:
                head.weight = embedding.weight
        for name, param in model.named_parameters():
            target = self.device_for(name)
            if not param.is_meta and param.device != target:
                raise RuntimeError(f"Expected {name} on {target}, found {param.device}")
        # Skeleton construction can leave non-persistent rotary buffers on CPU or on the first GPU.
        for name, buffer in model.named_buffers():
            target = self.device_for(name)
            if not buffer.is_meta and buffer.device != target:
                path, _, leaf = name.rpartition(".")
                parent = _get_submodule(model, path) if path else model
                parent._buffers[leaf] = buffer.to(device=target)

        decoder = _get_submodule(model, self.parent[:-1]) if self.parent else model
        boundaries = {self.parent + name: child for name, child in decoder.named_children()}
        boundaries.update({self.prefix + str(i): layer for i, layer in enumerate(decoder.layers)})
        boundaries[self.head] = head
        for path, module in boundaries.items():
            _attach_boundary(module, self.device_for(path))
        model._utq_cuda_runtimes = self.runtimes
