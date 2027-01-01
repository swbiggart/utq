# SPDX-License-Identifier: Apache-2.0
"""Qwen4 vLLM adapters for projections and embeddings outside get_quant_method."""
from __future__ import annotations

import functools
import inspect
import logging
import mmap
import os
import pathlib
import re
import shutil
import tempfile
from typing import Any

from .._core.env import env_str
from .._core.paths import assert_safe_output_dir
from .._ple_policy import linux_host_ram_gib, resolve_vllm_ple_mmap
from ..pack.constants import UTQ_PLE_FEATURES
from .aux_quant import ensure_aux_ops, is_hc_key, matches_int8, nf4_gather

_LOG = logging.getLogger(__name__)


def _linux_host_ram_gib() -> tuple[float | None, float | None]:
    """Read `(MemTotal, MemAvailable)` in GiB from `/proc/meminfo`, or `(None, None)` off-Linux."""
    return linux_host_ram_gib()


def ple_mmap_enabled(ple_dtype: str | None = None) -> bool:
    """Return True when quantized PLE should use disk-backed mmap instead of pinned host RAM."""
    tot_gib, avail_gib = _linux_host_ram_gib()
    enabled, reason = resolve_vllm_ple_mmap("auto", total_gib=tot_gib, avail_gib=avail_gib, ple_dtype=ple_dtype)
    if reason == "auto_low_total_ram" and tot_gib is not None:
        _LOG.info(
            "Low host RAM detected (%.1f GiB total); enabling disk-backed mmap quantized PLE "
            "(set UTQ_VLLM_PLE_MMAP=0 to force pinned RAM).",
            tot_gib,
        )
    elif reason == "auto_low_avail_ram" and avail_gib is not None:
        _LOG.info(
            "Low available host RAM detected (%.1f GiB free); enabling disk-backed mmap quantized PLE "
            "(set UTQ_VLLM_PLE_MMAP=0 to force pinned RAM).",
            avail_gib,
        )
    return enabled


def _reserve_file_space(fd: int, nbytes: int) -> None:
    """Reserve backing storage eagerly before mmap so low disk space fails with OSError, not SIGBUS."""
    fallocate = getattr(os, "posix_fallocate", None)
    if callable(fallocate):
        try:
            fallocate(fd, 0, nbytes)
            return
        except OSError as exc:
            if exc.errno not in (getattr(os, "EOPNOTSUPP", 95), getattr(os, "EINVAL", 22)):
                raise
    os.lseek(fd, 0, os.SEEK_SET)
    chunk = b"\x00" * min(nbytes, 4 * 1024 * 1024)
    rem = nbytes
    while rem > 0:
        piece = chunk if rem >= len(chunk) else b"\x00" * rem
        written = os.write(fd, piece)
        if written <= 0:
            raise OSError("Short write reserving mmap quantized PLE backing file")
        rem -= written


def _alloc_mmap_tensor(backing_dir: pathlib.Path, name: str, shape: tuple[int, int], dtype):
    """Allocate a disk-backed mmap tensor and unlink its path immediately so storage owns its lifetime."""
    import torch

    elem_size = int(torch.empty((), dtype=dtype).element_size())
    nbytes = max(1, int(shape[0]) * int(shape[1]) * elem_size)
    path = backing_dir / f"{name}.bin"
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        _reserve_file_space(fd, nbytes)
        mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_WRITE)
    except Exception:
        os.close(fd)
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    os.close(fd)
    # Unlink immediately on POSIX: kernel retains the anonymous inode until PyTorch drops the mmap buffer.
    os.unlink(path)
    tensor = torch.frombuffer(mm, dtype=dtype).view(shape)
    return tensor, mm


def _int8_rows(weight, scales, dtype):
    """Dequantize only the selected rows, with FP32 products and a single output cast."""
    grouped = weight.float().reshape(-1, scales.shape[-1], 64)
    return (grouped * scales.float().unsqueeze(-1)).reshape(weight.shape).to(dtype)


def _gather_ple(weight, scales, ids, dtype, start=0):
    import torch

    if weight.dtype != torch.int8:
        return nf4_gather(weight, scales, ids, dtype, start)
    if weight.device != ids.device or scales.device != ids.device:
        raise RuntimeError("INT8 PLE requires accelerator views of pinned tables or UTQ_VLLM_PLE_MMAP=1")
    local = ids.reshape(-1).to(torch.int64) - start
    rows, width = weight.shape
    if not rows:
        return weight.new_zeros((*ids.shape, width), dtype=dtype)
    # Fixed-size gathers and masking avoid host synchronization during CUDA Graph capture.
    index = local.clamp(0, rows - 1)
    selected = _int8_rows(weight.index_select(0, index), scales.index_select(0, index), dtype)
    invalid = (local < 0) | (local >= rows)
    return selected.masked_fill(invalid.unsqueeze(-1), 0).view(*ids.shape, width)


def _lookup_from_mmap(weight, scales, ids, output, start: int, rows: int) -> None:
    """Gather active quantized PLE rows from mmap backing on CPU and dequantize on CUDA (bit-exact vs UVA)."""
    import torch

    if output.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Disk-backed mmap quantized PLE (UTQ_VLLM_PLE_MMAP=1) cannot run inside CUDA Graph capture; "
            "pass --enforce-eager or set UTQ_VLLM_PLE_MMAP=0 if the host can pin the full table."
        )
    if rows == 0:
        output.zero_()
        return
    device = output.device
    ids_flat = ids.reshape(-1)
    ids_cpu = ids_flat.to("cpu", dtype=torch.int64, non_blocking=False)
    local = ids_cpu - int(start)
    valid = (local >= 0) & (local < int(rows))
    safe_idx = local.clamp(0, max(int(rows) - 1, 0))
    w_sub = weight.index_select(0, safe_idx).to(device=device, non_blocking=True)
    s_sub = scales.index_select(0, safe_idx).to(device=device, non_blocking=True)
    if weight.dtype == torch.int8:
        values = _int8_rows(w_sub, s_sub, output.dtype)
    else:
        values = nf4_gather(w_sub, s_sub, None, output.dtype)
    if not bool(valid.all().item()):
        mask = valid.to(device=device, non_blocking=True).unsqueeze(-1)
        values = values.masked_fill(~mask, 0)
    output.copy_(values.view_as(output))


def _make_ple_method(base, ple_embedding_dtype="nf4_gs64"):
    if ple_embedding_dtype not in UTQ_PLE_FEATURES:
        raise ValueError(f"Unsupported grouped PLE dtype {ple_embedding_dtype!r}")
    int8 = ple_embedding_dtype == "int8_gs64"
    divisor = 1 if int8 else 2

    class UTQPLEMethod(base):
        supports_pre_processed_weights = False
        requires_device_loading = False

        def create_weights(
            self, layer, input_size_per_partition, output_partition_sizes,
            input_size, output_size, params_dtype, **extra_weight_attrs,
        ):
            import torch
            from vllm.model_executor.parameter import ModelWeightParameter

            if not int8:
                ensure_aux_ops()
            width = input_size_per_partition
            if width < 64 or width % 64:
                raise ValueError("quantized PLE head width must be divisible by 64")
            use_mmap = ple_mmap_enabled(ple_embedding_dtype)
            self._mmap_mode = use_mmap
            backing_dir: pathlib.Path | None = None
            mmaps: list[Any] = []
            if use_mmap:
                base_tmp = env_str("UTQ_VLLM_PLE_MMAP_DIR") or None
                if base_tmp:
                    base_tmp = str(assert_safe_output_dir(pathlib.Path(base_tmp).expanduser(), "UTQ_VLLM_PLE_MMAP_DIR"))
                backing_dir = pathlib.Path(tempfile.mkdtemp(prefix="utq_ple_mmap_", dir=base_tmp))
            try:
                weight_dtype = torch.int8 if int8 else torch.uint8
                for name, factor, dtype in (("weight", divisor, weight_dtype), ("weight_scale", 64, torch.float16)):
                    rows_total = sum(output_partition_sizes)
                    cols = width // factor
                    if use_mmap:
                        assert backing_dir is not None
                        data, mm = _alloc_mmap_tensor(backing_dir, name, (rows_total, cols), dtype)
                        mmaps.append(mm)
                    else:
                        data = layer.allocate_embedding_weight(rows_total, cols, dtype)
                    param = ModelWeightParameter(
                        data=data, input_dim=1, output_dim=0, weight_loader=extra_weight_attrs["weight_loader"],
                    )
                    if hasattr(layer, "register_embedding_weight"):
                        layer.register_embedding_weight(name, param, data)
                    else:
                        layer.register_parameter(name, param)
            finally:
                if backing_dir is not None:
                    shutil.rmtree(backing_dir, ignore_errors=True)
            if use_mmap:
                self._mmap_handles = mmaps
                return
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
                    if int8:
                        raise RuntimeError(
                            "Pinned INT8 PLE requires vLLM get_accelerator_view_from_cpu_tensor; "
                            "pass UTQ_VLLM_PLE_MMAP=1 with --enforce-eager"
                        )
                    self._uva_weight = layer.weight
                    self._uva_scales = layer.weight_scale

        def lookup_dtype(self, layer):
            return layer.params_dtype

        def embedding(self, layer, input_):
            if getattr(self, "_mmap_mode", False):
                import torch

                out_shape = (*input_.shape, layer.weight.shape[-1] * divisor)
                out = torch.empty(out_shape, dtype=layer.params_dtype, device=input_.device)
                _lookup_from_mmap(layer.weight, layer.weight_scale, input_, out, 0, int(layer.weight.shape[0]))
                return out
            weight = getattr(self, "_uva_weight", layer.weight) if input_.is_cuda else layer.weight
            scales = getattr(self, "_uva_scales", layer.weight_scale) if input_.is_cuda else layer.weight_scale
            return _gather_ple(weight, scales, input_, layer.params_dtype)

        def lookup_from_pinned(self, layer, ids, output):
            start = layer.shard_indices.org_vocab_start_index
            rows = layer.shard_indices.org_vocab_end_index - start
            if getattr(self, "_mmap_mode", False):
                _lookup_from_mmap(layer.weight, layer.weight_scale, ids, output, int(start), int(rows))
                return
            scales = getattr(self, "_uva_scales", layer.weight_scale)
            uva_w = getattr(layer, "_uva_weight", None)
            if uva_w is None:
                uva_w = getattr(self, "_uva_weight", None)
            weight = uva_w if (scales.is_cuda and uva_w is not None) else layer.weight
            values = _gather_ple(weight[:rows], scales[:rows], ids, output.dtype, start)
            output.copy_(values.view_as(output))

        def dequantize(self, layer, embeddings, output_dtype):
            return embeddings.to(output_dtype)

        def process_weights_after_loading(self, layer):
            _validate_ple_coverage(layer)
            if getattr(self, "_mmap_mode", False):
                for mm in getattr(self, "_mmap_handles", ()):
                    mm.flush()
                    if hasattr(mm, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                        try:
                            mm.madvise(mmap.MADV_RANDOM)
                        except OSError:
                            pass
            super_fn = getattr(super(), "process_weights_after_loading", None)
            if callable(super_fn):
                super_fn(layer)

    UTQPLEMethod.__name__ = "UTQInt8PLEMethod" if int8 else "UTQNF4PLEMethod"
    UTQPLEMethod.__qualname__ = UTQPLEMethod.__name__
    return UTQPLEMethod


_PLE_KEY = re.compile(r"ngram_embedding\.(?:shard_(\d+)\.)?(weight|weight_scale)$")


def _validate_ple_coverage(embedding) -> None:
    """Fail closed after all checkpoint shards finish streaming if quantized PLE coverage is incomplete."""
    state = getattr(embedding, "_utq_ple_state", None)
    if not isinstance(state, dict):
        raise ValueError("Incomplete or mismatched quantized PLE shard coverage: no quantized PLE weights loaded")
    parts = int(state["parts"])
    seen_shards = state["seen_shards"]
    seen_full = state["seen_full"]
    expected_shards = set(range(parts))
    w_ok = seen_full["weight"] or (seen_shards["weight"] == expected_shards)
    s_ok = seen_full["weight_scale"] or (seen_shards["weight_scale"] == expected_shards)
    if not (w_ok and s_ok) or (seen_full["weight"] != seen_full["weight_scale"]):
        raise ValueError(
            f"Incomplete or mismatched quantized PLE shard coverage: "
            f"weight={('full' if seen_full['weight'] else sorted(seen_shards['weight']))}, "
            f"weight_scale={('full' if seen_full['weight_scale'] else sorted(seen_shards['weight_scale']))} "
            f"(expected parts={parts})"
        )


def _load_ple(module, weights, original):
    """Let vLLM own hash buffers and row placement across multi-shard AutoWeightsLoader calls."""
    embedding = module.ngram_embedding
    parts = int(module.split_ngram_parts)
    if parts <= 0:
        raise ValueError(f"Invalid quantized PLE split_ngram_parts={parts}: must be > 0")
    rows = int(embedding.org_vocab_size)
    step = (rows + parts - 1) // parts
    state = getattr(embedding, "_utq_ple_state", None)
    if state is None:
        state = {
            "parts": parts,
            "seen_shards": {"weight": set(), "weight_scale": set()},
            "seen_full": {"weight": False, "weight_scale": False},
        }
        embedding._utq_ple_state = state
    elif not isinstance(state, dict) or state.get("parts") != parts:
        raise ValueError(f"Immutable PLE split_ngram_parts mismatch: expected {state.get('parts')}, got {parts}")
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
                    raise ValueError(f"Duplicate or mixed quantized PLE layout for {name}")
                idx = None
                start, count = 0, rows
            else:
                idx = int(index)
                if idx < 0 or idx >= parts or seen_full[field] or seen_full[other_field] or idx in seen_shards[field]:
                    raise ValueError(f"Invalid, duplicate, or mixed quantized PLE shard {name} (parts={parts})")
                start = idx * step
                count = min(step, rows - start)
            param = getattr(embedding, field)
            if start >= rows or count <= 0 or tensor.dtype != param.dtype or tensor.shape != (count, param.shape[1]):
                raise ValueError(f"Invalid quantized PLE shard {name}: {tensor.dtype} {tuple(tensor.shape)}")
            param.weight_loader(param, tensor, checkpoint_start=start)
            if idx is None:
                seen_full[field] = True
            else:
                seen_shards[field].add(idx)
            loaded_fields.add(f"ngram_embedding.{field}")

    other = original(module, remaining())
    return loaded_fields | other


def _prepare_ple(config_cls, dtype="nf4_gs64"):
    try:
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpNGramEmbedding, Qwen4ExpPLEEmbeddingMethod
    except ImportError as exc:
        feature = UTQ_PLE_FEATURES[dtype]
        raise RuntimeError(f"Qwen4 {feature} requires a vLLM build with vllm.models.qwen4_exp support.") from exc

    factory = Qwen4ExpPLEEmbeddingMethod.from_quant_config
    if getattr(factory, "_utq_grouped_ple", False):
        return []
    methods = {dt: _make_ple_method(Qwen4ExpPLEEmbeddingMethod, dt) for dt in UTQ_PLE_FEATURES}
    original = Qwen4ExpNGramEmbedding.load_weights

    @functools.wraps(factory)
    def choose(quant_config, prefix, embedding_dtype=None):
        if isinstance(quant_config, config_cls) and quant_config.ple_embedding_dtype in methods:
            return methods[quant_config.ple_embedding_dtype]()
        return factory(quant_config, prefix, embedding_dtype)

    @functools.wraps(original)
    def load(module, weights):
        if isinstance(module.ngram_embedding.embedding_method, tuple(methods.values())):
            return _load_ple(module, weights, original)
        return original(module, weights)

    choose._utq_grouped_ple = True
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
    try:
        from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    except ImportError as exc:
        raise RuntimeError(
            "Qwen4 hyper_connection INT8 requires a vLLM build with vllm.models.qwen4_exp support."
        ) from exc

    import torch
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear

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
    if config.ple_embedding_dtype in UTQ_PLE_FEATURES:
        patches.extend(_prepare_ple(type(config), config.ple_embedding_dtype))
    if getattr(config, "use_int8_hc", False) and any(map(is_hc_key, config.int8_gs64_tensors)):
        patches.extend(_prepare_hc(type(config)))
    return patches
