# SPDX-License-Identifier: Apache-2.0
"""Layer-major calibration from safetensors with file-backed decoder outputs."""
from __future__ import annotations

import contextlib
import errno
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from .._core.model_specs import EXPERT_LAYOUTS
from .._core.paths import assert_safe_output_dir, require_safe_rel_path
from .._core.shard import _scan_checkpoint_shard_keys
from .data import _load_hf_config_with_fallback, _resolve_hf_model_class
from .discovery import _find_decoder_layers, loop_config
from .hooks import finalize_dense_wave_hessians, finalize_moe_wave_hessians, register_wave_hessian_hooks
from .stream import _extract_cpu_only_suffixes, _make_layer_catcher, _path_matches_suffix


def _schedule(config, count):
    """Physical decoder IDs in forward order. The actual forward must agree at every call."""
    cfg = loop_config(config)
    if cfg is None:
        return list(range(count))
    names = ("loop_prelude_layers", "loop_layers", "loop_cycles", "loop_coda_layers")
    if any(type(getattr(cfg, name, None)) is not int for name in names):
        raise ValueError("Expected integer physical layer counts and loop cycles")
    pre, width, cycles, coda = (getattr(cfg, name) for name in names)
    if min(pre, coda) < 0 or min(width, cycles) < 1 or pre + width + coda != count:
        raise ValueError("Invalid physical loop layout or cycle count")
    return list(range(pre)) + list(range(pre, pre + width)) * cycles + list(range(pre + width, count))


def _activation_config(config, parent):
    loop = loop_config(config)
    if loop is not None and parent is None:
        raise ValueError("--stream-from-disk requires an explicit --activation-dir for looped decoders")
    return loop or getattr(config, "text_config", None) or config


def load_disk_skeleton(cfg):
    """Construct module geometry only. Keep computed buffers such as rotary frequencies intact."""
    import torch
    from transformers import AutoTokenizer

    trust = cfg.trust_remote_code
    config, _ = _load_hf_config_with_fallback(cfg.model_dir, trust_remote_code=trust)
    _activation_config(config, cfg.activation_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_dir), trust_remote_code=trust)
    cls = _resolve_hf_model_class(config)

    # Register parameters on meta before initialization, while letting modules build their
    # non-persistent buffers normally. Do not call the full checkpoint loader.
    owner = threading.get_ident()

    def empty(_module, _name, param):
        if threading.get_ident() == owner and param is not None and not param.is_meta:
            return torch.nn.Parameter(param.detach().to("meta"), requires_grad=False)

    handle = torch.nn.modules.module.register_module_parameter_registration_hook(empty)
    try:
        if hasattr(cls, "from_config"):
            model = cls.from_config(config, trust_remote_code=trust, dtype=torch.bfloat16)
        else:
            model = cls(config)
    finally:
        handle.remove()
    return tokenizer, model.eval()


class _Weights:
    """Bind checkpoint tensors to existing module objects, preserving hooks and live discovery."""

    def __init__(self, root, model, prefix, device):
        self.device = device
        self.model = model
        self.prefix = prefix + "."
        self.cpu_only = _extract_cpu_only_suffixes(model)
        self.files = {}
        for filename, names in _scan_checkpoint_shard_keys(root).items():
            path = require_safe_rel_path(root, filename, "--stream-from-disk")
            for name in names:
                if name in self.files:
                    raise ValueError(f"Duplicate checkpoint tensor {name}")
                self.files[name] = path
        text_path = prefix.rpartition(".")[0]
        text = model.get_submodule(text_path) if text_path else model
        strict = {"e_score_correction_bias", "indexer.k_norm"}
        for owner in (model, text):
            strict.update(getattr(owner, "_keep_in_fp32_modules_strict", None) or ())
        self.strict = tuple(f".{name}." for name in strict)
        renamed = {}
        for src in self.files:
            match = re.match(r"^loop_region_gate_1_(\d+)\.(.+)$", src)
            if match:
                dest = f"loop_damp_gates.{match[1]}.{match[2]}"
                renamed[dest] = src
                renamed[f"{text_path}.{dest}"] = src
        self.aliases = {}
        for key, value in model.named_parameters(remove_duplicate=False):
            if key in self.files or key in renamed:
                self.aliases[id(value)] = key if key in self.files else renamed[key]

    def _stack_experts(self, key, old, device, dtype, read):
        """Some decoders stack separate checkpoint experts into two live parameters."""
        import torch

        root, _, leaf = key.removesuffix(".weight").rpartition(".")
        layout = next((x for x in EXPERT_LAYOUTS if root.endswith("." + x.parent)), None)
        if layout is None or old.ndim != 3 or leaf not in ("gate_up_proj", "down_proj"):
            raise ValueError(f"Missing checkpoint tensor {key} for --stream-from-disk")
        leaves = layout.leaves[:2] if leaf == "gate_up_proj" else layout.leaves[2:]
        value = torch.empty(old.shape, dtype=dtype, device=device)
        for i, expert in enumerate(value):
            for dst, name in zip(expert.chunk(len(leaves), dim=0), leaves):
                src = f"{root}.{i}.{name}.weight"
                if src not in self.files:
                    raise ValueError(f"Missing checkpoint tensor {src} for --stream-from-disk")
                tensor = read(src)
                if tensor.shape != dst.shape:
                    raise ValueError(f"Checkpoint shape mismatch for {src}")
                dst.copy_(tensor)
        return torch.nn.Parameter(value, requires_grad=False)

    @contextlib.contextmanager
    def bind(self, layer=None):
        import torch
        from safetensors import safe_open

        root = self.model if layer is None else self.model.get_submodule(self.prefix + str(layer))
        base = "" if layer is None else f"{self.prefix}{layer}."
        restore = []
        loaded = {}
        readers = {}
        files = contextlib.ExitStack()

        def read(src):
            path = self.files[src]
            if path not in readers:
                readers[path] = files.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            return readers[path].get_tensor(src)

        try:
            for rel, module in root.named_modules():
                name = base + (rel + "." if rel else "")
                if layer is None and name.startswith(self.prefix):
                    continue
                for attr, old in (*module.named_parameters(recurse=False, remove_duplicate=False),
                                  *module.named_buffers(recurse=False)):
                    key = name + attr
                    src = self.aliases.get(id(old), key) if key not in self.files else key
                    dev = "cpu" if _path_matches_suffix(key.rpartition(".")[0], self.cpu_only) else self.device
                    parameter = isinstance(old, torch.nn.Parameter)
                    dtype = torch.bfloat16 if parameter and old.is_floating_point() else old.dtype
                    if old.is_floating_point() and any(part in f".{key}." for part in self.strict):
                        dtype = torch.float32
                    if (src, dev, dtype) in loaded:
                        value = loaded[src, dev, dtype]
                    elif src in self.files:
                        value = read(src)
                        if value.shape != old.shape:
                            raise ValueError(f"Checkpoint shape mismatch for {key}")
                        value = value.to(device=dev, dtype=dtype)
                        if parameter:
                            value = torch.nn.Parameter(value, requires_grad=False)
                        loaded[src, dev, dtype] = value
                    elif parameter:
                        value = self._stack_experts(key, old, dev, dtype, read)
                    elif attr in module._non_persistent_buffers_set and not old.is_meta:
                        value = old.to(device=dev, dtype=dtype)
                    else:
                        raise ValueError(f"Missing checkpoint tensor {key} for --stream-from-disk")
                    bind = module.register_parameter if parameter else partial(
                        module.register_buffer, persistent=attr not in module._non_persistent_buffers_set,
                    )
                    restore.append((bind, attr, old))
                    bind(attr, value)
            files.close()
            yield
        finally:
            files.close()
            for bind, attr, old in reversed(restore):
                bind(attr, old)


@dataclass(frozen=True)
class _Mapped:
    offset: int
    shape: tuple
    dtype: Any
    size: int


class _Activations:
    """Keep only offsets and small scalar metadata in memory between decoder passes."""

    def __init__(self, path, cap):
        self.path = path
        self.cap = None if cap is None else int(cap * (1 << 30))
        self.end = 0

    def preflight(self, visits, config):
        width = config.get("hidden_size") if isinstance(config, dict) else getattr(config, "hidden_size", 0)
        reserve = (64 << 30) if (width or 0) >= 2048 else 0
        required = int(self.end * visits * 1.25) + reserve
        free = shutil.disk_usage(self.path.parent).free
        if free < required:
            raise ValueError(f"Insufficient space in --activation-dir: need {required} bytes, have {free}")

    def _write(self, start, size, raw):
        import numpy as np
        import torch

        with self.path.open("r+b") as file:
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(file.fileno(), start, size)
                except OSError as exc:
                    if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                        raise
                else:
                    data = np.memmap(file, mode="r+", dtype="uint8", offset=start, shape=(size,))
                    torch.from_numpy(data).copy_(raw)
                    return
            # Avoid sparse writable mappings when the filesystem cannot reserve blocks.
            file.seek(start)
            file.write(memoryview(raw.cpu().numpy()))

    def save(self, output):
        import torch
        from torch.utils._pytree import tree_map

        def write(x):
            if not isinstance(x, torch.Tensor):
                if x is None or isinstance(x, (int, float, bool, str)):
                    return x
                raise TypeError(f"Unsupported decoder side state {type(x).__name__}")
            start = (self.end + 7) & ~7
            size = x.numel() * x.element_size()
            if self.cap is not None and start + size > self.cap:
                raise ValueError("Activation memmaps exceed --activation-cap-gib")
            if size:
                self._write(start, size, x.detach().contiguous().reshape(-1).view(torch.uint8))
            self.end = start + size
            return _Mapped(start, tuple(x.shape), x.dtype, size)

        return tree_map(write, output)

    def load(self, state, device):
        import numpy as np
        import torch
        from torch.utils._pytree import tree_map

        def read(x):
            if not isinstance(x, _Mapped):
                return x
            if not x.size:
                return torch.empty(x.shape, dtype=x.dtype, device=device)
            # Copy-on-write isolates in-place boundary operations from subsequent passes.
            data = np.memmap(self.path, mode="c", dtype="uint8", offset=x.offset, shape=(x.size,))
            return torch.from_numpy(data).view(x.dtype).reshape(x.shape).to(device)

        return tree_map(read, state)


class _EndStep(Exception):
    pass


def _run_step(model, layers, order, step, docs, device, tape, history, capture, finish, head, lm_mod):
    """Replay the backbone around the live layer, including gates, masks and indexer handoffs.

    Only a layer's last visit collects statistics. On that pass its earlier calls execute
    again in document order, matching direct FP64 additions without parking partial Grams.
    """
    active = order[step]
    originals = list(layers)

    def invoke(lid, *args, **kwargs):
        nonlocal visit
        current = visit
        visit += 1
        if current >= len(order) or order[current] != lid:
            raise ValueError("Decoder calls disagree with physical loop layout")
        if current < step and not (capture and lid == active):
            return tape.load(history[current][doc_id], device)
        out = originals[lid](*args, **kwargs)
        if current == step and not finish:
            if history[step] is not None:
                history[step].append(tape.save(out))
            raise _EndStep
        return out

    def capture_head(module, args):
        x = args[0]
        head.update(x)
        if head.capture_fisher:
            flat = x.reshape(-1, x.shape[-1])
            for block in flat.split(256):
                head.update_logits(module.forward(block), chunk_tokens=256)
        raise _EndStep

    with contextlib.ExitStack() as stack:
        for lid, layer in enumerate(originals):
            stack.callback(layers.__setitem__, lid, layer)
            layers[lid] = _make_layer_catcher(layer, partial(invoke, lid))
        if finish and head is not None:
            stack.callback(lm_mod.register_forward_pre_hook(capture_head).remove)
        for doc_id, doc in enumerate(docs):
            visit = 0
            try:
                model(input_ids=doc.to(device), use_cache=False)
            except _EndStep:
                pass
            if visit != step + 1:
                raise ValueError("Forward skipped a scheduled decoder visit")


def disk_calibrate_layers(
    *, cfg, model, capture_layer_ids, cal_docs, device, on_wave_captured, lm_head_acc=None,
    lm_head_mod=None, progress=None, **hook_args,
):
    """Run one physical layer at a time and release its weights after the consumer returns."""
    import torch

    prefix, layers = _find_decoder_layers(model)
    order = _schedule(model.config, len(layers))
    selected = set(capture_layer_ids)
    last = {lid: step for step, lid in enumerate(order)}
    if not selected and lm_head_acc is None:
        return
    if not selected.issubset(last):
        raise ValueError("Invalid decoder selection")
    parent = cfg.activation_dir
    config = _activation_config(model.config, parent)
    if parent is not None:
        parent = assert_safe_output_dir(Path(parent), "--activation-dir")
    weights = _Weights(cfg.model_dir, model, prefix, device)
    with tempfile.TemporaryDirectory(dir=parent, prefix="utq-") as tmp, torch.no_grad(), weights.bind():
        path = Path(tmp) / "activations.bin"
        path.touch()
        tape = _Activations(path, cfg.activation_cap_gib)
        history = [[] for _ in order]
        stop = len(order) - 1 if lm_head_acc is not None else max(last[i] for i in selected)
        history[stop] = None
        for step, lid in enumerate(order[:stop + 1]):
            capture = lid in selected and last[lid] == step
            with weights.bind(lid), contextlib.ExitStack() as hooks:
                if capture:
                    if progress is not None:
                        progress.mark_layers([lid], "active")
                    handles, grams, counts, gu, dn, hits, linears = register_wave_hessian_hooks(
                        layers_mod=layers, layer_pfx=prefix, wave=[lid], gpus=cfg.gpus,
                        exclude_proj=cfg.exclude_proj, **hook_args,
                    )
                    for handle in handles:
                        hooks.callback(handle.remove)
                finish = step == len(order) - 1
                _run_step(model, layers, order, step, cal_docs, device, tape, history, capture, finish,
                          lm_head_acc, lm_head_mod)
                if step == 0 and stop:
                    tape.preflight(stop + 1, config)
                if capture:
                    hooks.close()
                    dense = finalize_dense_wave_hessians(grams, counts)
                    finalize_moe_wave_hessians(gu, dn, hits)
                    on_wave_captured([lid], dense, gu, dn, hits, linears)
                    del dense, gu, dn, hits, grams, counts, linears
