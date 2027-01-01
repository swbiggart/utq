# SPDX-License-Identifier: Apache-2.0
"""Group-64 CUDA operations and streaming MTP checkpoint conversion."""
from __future__ import annotations

import ctypes
import functools
import threading

from .._core.cuda_ops import register_extra_torch_ops
from .._core.env import env_bool
from .._core.model_specs import is_mtp_key
from .._native import locate_vllm_aux_library
from ..pack.aux_quant import aux_scale_key_for_weight
from ..pack.constants import NF4_LUT_F32, UTQ_PLE_FEATURES
from .resolve import _canonical_weight_variants, _prefix_candidates

_LOCK = threading.Lock()
_OPS = None
# Includes the cost of unpacking the two HC matrices on the cuBLAS path.
_HC_DECODE_MAX = 32


@functools.lru_cache(None)
def _library(device):
    path = locate_vllm_aux_library(device_id=int(device))
    lib = ctypes.CDLL(str(path))
    ptr, i, long = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.utq_aux_linear.argtypes = [ptr] * 5 + [i] * 5
    lib.utq_aux_nf4.argtypes = [ptr] * 5 + [long, long, i, long, i]
    lib.utq_hc_down_silu_int8.argtypes = [ptr] * 6 + [i] * 5
    lib.utq_hc_up_gate_mix_int8.argtypes = [ptr] * 6 + [i] * 5
    return lib


def _validate(w, scales, dtype, packed):
    import torch

    width = 32 if packed else 64
    if (
        (w.ndim not in (2, 3) if packed else w.ndim != 2)
        or w.dtype != (torch.uint8 if packed else torch.int8)
        or scales.dtype != torch.float16
        or dtype not in (torch.float16, torch.bfloat16)
        or w.shape[-1] % width
        or not w.numel()
        or scales.shape != (*w.shape[:-1], w.shape[-1] // width)
        or w.device != scales.device
        or not w.is_contiguous()
        or not scales.is_contiguous()
    ):
        raise ValueError("Invalid group-64 weight, scale or activation dtype/layout")


def _int8_prefill(x, w, scales):
    """Dequantize once for cuBLAS. Keep FP16 GEMM in FP32 to avoid overflow when |127*s| > 65504."""
    import torch

    n, k = w.shape
    w_f32 = (w.view(n, k // 64, 64).float() * scales.float().unsqueeze(-1)).reshape(n, k)
    if x.dtype == torch.float16:
        return torch.nn.functional.linear(x.float(), w_f32).to(torch.float16)
    return torch.nn.functional.linear(x, w_f32.to(x.dtype))


def _linear(x, w, scales):
    import torch

    packed = w.dtype == torch.uint8
    _validate(w, scales, x.dtype, packed)
    n, k = w.shape[0], w.shape[-1] * (2 if packed else 1)
    if (w.ndim != 2 or not x.is_cuda or x.device != w.device or x.shape[-1] != k
            or w.data_ptr() % 2 or max(n, k) >= 2**31 - 3):
        raise ValueError("Expected aligned CUDA matrix and matching CUDA activations")
    x = x.contiguous()
    total_m = x.numel() // k
    if not packed and total_m > 32:
        return _int8_prefill(x, w, scales)
    y = x.new_empty((*x.shape[:-1], n))
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device).cuda_stream
        op = _library(x.device.index).utq_aux_linear
        for start in range(0, total_m, 65535 * 4):
            m = min(65535 * 4, total_m - start)
            rc = op(stream, x.data_ptr() + start * k * 2, w.data_ptr(), scales.data_ptr(),
                    y.data_ptr() + start * n * 2, m, n, k, x.dtype == torch.bfloat16, packed)
            if rc:
                raise RuntimeError(f"UTQ group-64 linear CUDA error {rc}")
    return y


def _nf4(w, scales, ids, dtype, first):
    import torch

    _validate(w, scales, dtype, True)
    device = w.device if ids is None else ids.device
    if device.type != "cuda" or not (
        device == w.device or (w.device.type == "cpu" and w.is_pinned() and scales.is_pinned())
    ):
        raise ValueError("NF4 requires resident CUDA weights or pinned CPU tables with CUDA IDs")
    if ids is not None:
        if ids.dtype not in (torch.int32, torch.int64) or w.ndim != 2:
            raise ValueError("Expected integer IDs and a 2D PLE table")
        ids = ids.long().contiguous()
    shape = w.shape[:-1] if ids is None else ids.shape
    groups = scales.shape[-1]
    rows = scales.numel() // groups
    if first < 0 or first + rows >= 2**63 or groups >= 2**31 or (ids is None and first):
        raise ValueError("Invalid NF4 row range")
    y = torch.empty((*shape, groups * 64), dtype=dtype, device=device)
    count = y.numel() // 64
    if count > 4 * (2**31 - 1):
        raise ValueError("NF4 launch exceeds grid capacity")
    with torch.cuda.device(device):
        rc = _library(device.index).utq_aux_nf4(
            torch.cuda.current_stream(device).cuda_stream, w.data_ptr(), scales.data_ptr(),
            None if ids is None else ids.data_ptr(), y.data_ptr(), first, rows, groups, count, dtype == torch.bfloat16,
        )
        if rc:
            raise RuntimeError(f"UTQ NF4 CUDA error {rc}")
    return y


def _hc_validate(x, w, scales, hc):
    _validate(w, scales, x.dtype, False)
    if (
        not x.is_cuda or x.device != w.device or x.ndim != 2 or x.shape[1] != w.shape[1]
        or not 1 <= hc < 2**31 or max(w.shape) >= 2**31 - 8
    ):
        raise ValueError("Expected group-64 HC weights and matching CUDA activations")


def _hc_down_meta(x, w, scales, rank, hc, combine):
    return x.new_empty((x.shape[0], rank)), x.new_empty((x.shape[0], hc)) if combine else None


def _hc_down(x, w, scales, rank, hc, combine):
    import torch

    _hc_validate(x, w, scales, hc)
    if rank < 1 or rank + (hc if combine else 0) > w.shape[0]:
        raise ValueError("HC down projection is missing active rows")
    m, k = x.shape
    # vLLM can drop Dynamo guards and reuse a single graph for prefill and
    # decode. Keep the token-dependent branch inside the opaque op when tracing.
    if m > _HC_DECODE_MAX:
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu

        y = _int8_prefill(x.contiguous(), w, scales)
        return hc_silu(y[:, :rank], hc), y[:, rank:rank + hc].contiguous() if combine else None
    x = x.contiguous()
    low, injection = _hc_down_meta(x, w, scales, rank, hc, combine)
    with torch.cuda.device(x.device):
        rc = _library(x.device.index).utq_hc_down_silu_int8(
            torch.cuda.current_stream(x.device).cuda_stream, x.data_ptr(), w.data_ptr(), scales.data_ptr(),
            low.data_ptr(), injection.data_ptr() if combine else None, m, k, rank, hc, x.dtype == torch.bfloat16,
        )
        if rc:
            raise RuntimeError(f"UTQ HC down CUDA error {rc}")
    return low, injection


def _hc_up_meta(low, x, w, scales, hc):
    return x.new_empty((x.shape[0], x.shape[1] // hc))


def _hc_up(low, x, w, scales, hc):
    import torch

    _hc_validate(low, w, scales, hc)
    m, rank = low.shape
    if x.shape != (m, w.shape[0]) or x.device != low.device or x.dtype != low.dtype or w.shape[0] % hc:
        raise ValueError("Expected matching HC streams and low-rank activations")
    if m > _HC_DECODE_MAX:
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix

        return hc_gate_mix(x, _int8_prefill(low.contiguous(), w, scales), hc)
    low, x = low.contiguous(), x.contiguous()
    out = _hc_up_meta(low, x, w, scales, hc)
    with torch.cuda.device(x.device):
        rc = _library(x.device.index).utq_hc_up_gate_mix_int8(
            torch.cuda.current_stream(x.device).cuda_stream, low.data_ptr(), x.data_ptr(), w.data_ptr(),
            scales.data_ptr(), out.data_ptr(), m, out.shape[1], rank, hc, x.dtype == torch.bfloat16,
        )
        if rc:
            raise RuntimeError(f"UTQ HC up CUDA error {rc}")
    return out


def ensure_aux_ops():
    """Keep native calls opaque to Dynamo and expose output shapes to FakeTensor."""
    global _OPS
    with _LOCK:
        if _OPS is not None:
            return
        from . import ensure_utq_custom_op

        ensure_utq_custom_op()
        from . import _UTQ_TORCH_LIB as ops

        def lin_meta(x, w, scales):
            return x.new_empty((*x.shape[:-1], w.shape[0]))

        def nf4_meta(w, scales, ids, dtype, first):
            shape = w.shape[:-1] if ids is None else ids.shape
            return (w if ids is None else ids).new_empty((*shape, w.shape[-1] * 2), dtype=dtype)

        _OPS = register_extra_torch_ops(
            ops,
            "utq",
            (
                ("aux_linear", "aux_linear(Tensor x, Tensor w, Tensor scales) -> Tensor", _linear, lin_meta),
                (
                    "hc_down_silu_int8",
                    "hc_down_silu_int8(Tensor x, Tensor w, Tensor scales, int rank, int hc, bool combine)"
                    " -> (Tensor, Tensor?)",
                    _hc_down,
                    _hc_down_meta,
                ),
                (
                    "hc_up_gate_mix_int8",
                    "hc_up_gate_mix_int8(Tensor low, Tensor x, Tensor w, Tensor scales, int hc) -> Tensor",
                    _hc_up,
                    _hc_up_meta,
                ),
                (
                    "aux_nf4",
                    "aux_nf4(Tensor w, Tensor scales, Tensor? ids, ScalarType dtype, int first) -> Tensor",
                    _nf4,
                    nf4_meta,
                ),
            ),
        )


def int8_linear(x, weight, scales):
    import torch

    if weight.dtype != torch.int8:
        raise ValueError("Expected int8_gs64 weights")
    if _OPS is None:
        ensure_aux_ops()
    return torch.ops.utq.aux_linear(x, weight, scales)


def nf4_gather(weight, scales, ids, dtype, first=0):
    import torch

    if _OPS is None:
        ensure_aux_ops()
    return torch.ops.utq.aux_nf4(weight, scales, ids, dtype, first)


def nf4_dequant(weight, scales, dtype):
    """Expand a linear or expert stack. CPU checkpoint loading bounds scratch by row chunks."""
    import torch

    if weight.is_cuda:
        return nf4_gather(weight, scales, None, dtype)
    _validate(weight, scales, dtype, True)
    lut = torch.tensor(NF4_LUT_F32, dtype=torch.float32, device="cpu")
    packed = weight.view(-1, 32)
    factors = scales.view(-1, 1)
    out = torch.empty((packed.size(0), 64), device="cpu", dtype=dtype)
    for start in range(0, packed.size(0), 65536):
        sl = slice(start, start + 65536)
        block = packed[sl]
        out[sl, ::2] = lut[(block & 15).long()] * factors[sl]
        out[sl, 1::2] = lut[(block >> 4).long()] * factors[sl]
    return out.view(*weight.shape[:-1], weight.shape[-1] * 2)


def nf4_linear(x, weight, scales, expert=None):
    """Select an optional expert by host index without materializing its dense matrix."""
    import torch

    if expert is not None:
        if (
            isinstance(expert, bool)
            or not isinstance(expert, int)
            or weight.ndim != 3
            or not 0 <= expert < weight.size(0)
        ):
            raise ValueError("Expected a valid expert index")
        _validate(weight, scales, x.dtype, True)
        weight, scales = weight[expert], scales[expert]
    if weight.dtype != torch.uint8:
        raise ValueError("Expected NF4 bytes")
    if _OPS is None:
        ensure_aux_ops()
    return torch.ops.utq.aux_linear(x, weight, scales)


def is_hc_key(key: str) -> bool:
    return "hyper_connection" in key


def int8_hc_enabled() -> bool:
    """Default True on CUDA: keep HC int8_gs64 packed and dispatch fused INT8 CUDA decode kernels (1-32 tokens)."""
    return env_bool("UTQ_VLLM_INT8_HC", default=True)


def int8_gdn_enabled() -> bool:
    """Default False on CUDA: promote non-HC int8_gs64 (e.g. GDN out_proj) for full C=4/C=8 speed."""
    return env_bool("UTQ_VLLM_INT8_GDN", default=False)


def int8_dequant(weight, scales, dtype):
    """Dequantize a group-64 signed INT8 matrix via FP32 into `dtype` (fail closed on non-finite overflow)."""
    import torch

    _validate(weight, scales, dtype, False)
    w_f32 = weight.view(*weight.shape[:-1], weight.shape[-1] // 64, 64).float() * scales.float().unsqueeze(-1)
    out = w_f32.reshape(weight.shape).to(dtype)
    if not torch.isfinite(out).all().item():
        raise ValueError(f"Non-finite value during int8_gs64 load-time promotion to {dtype}")
    return out


def _validate_fused_hc_pairs(int8_tensors: frozenset[str]) -> None:
    """Reject checkpoints declaring only one half of Qwen4's per-layer fused HC down+block_inject projection."""
    for key in int8_tensors:
        if key.endswith(".input_mix_weight_down.weight") and ".hyper_connection_mixer." not in key:
            sib = key[: -len("input_mix_weight_down.weight")] + "block_inject_weight.weight"
            if sib not in int8_tensors:
                raise ValueError(f"Partial int8_gs64 declaration on fused hyperconnection projection: {key!r}")
        elif key.endswith(".block_inject_weight.weight"):
            sib = key[: -len("block_inject_weight.weight")] + "input_mix_weight_down.weight"
            if sib not in int8_tensors:
                raise ValueError(f"Partial int8_gs64 declaration on fused hyperconnection projection: {key!r}")


def configure_aux(config, raw):
    quant = raw.get("quantization_config") or raw
    config.required_features = frozenset(quant.get("required_features") or ())
    config.int8_gs64_tensors = frozenset(quant.get("int8_gs64_tensors") or ())
    _validate_fused_hc_pairs(config.int8_gs64_tensors)
    config.nf4_mtp_gs64_tensors = frozenset(quant.get("nf4_mtp_gs64_tensors") or ())
    config.use_int8_hc = int8_hc_enabled()
    config.use_int8_gdn = int8_gdn_enabled()
    config.int8_promoted_tensors = frozenset(
        k
        for k in config.int8_gs64_tensors
        if (is_hc_key(k) and not config.use_int8_hc) or (not is_hc_key(k) and not config.use_int8_gdn)
    )
    config.int8_kept_tensors = config.int8_gs64_tensors - config.int8_promoted_tensors
    config.ple_embedding_dtype = quant.get("ple_embedding_dtype") or (raw.get("text_config") or {}).get(
        "ple_embedding_dtype"
    )
    for dtype, feature in UTQ_PLE_FEATURES.items():
        if feature in config.required_features:
            if config.ple_embedding_dtype and config.ple_embedding_dtype != dtype:
                raise ValueError(f"Conflicting PLE dtype {config.ple_embedding_dtype!r} and feature {feature}")
            config.ple_embedding_dtype = dtype


def matches_int8(config, prefix):
    if not config.int8_gs64_tensors or is_mtp_key(prefix):
        return False
    kept = getattr(config, "int8_kept_tensors", config.int8_gs64_tensors)
    for candidate in _prefix_candidates(prefix):
        if candidate.endswith(".input_mix_weight_down_block_inject"):
            root = candidate.rsplit(".", 1)[0]
            names = (f"{root}.input_mix_weight_down.weight", f"{root}.block_inject_weight.weight")
            hits = [n in config.int8_gs64_tensors for n in names]
            if all(hits):
                return all(n in kept for n in names)
            if any(hits):
                raise ValueError(
                    f"Partial int8_gs64 declaration on fused hyperconnection projection {prefix!r}: {names}"
                )
        elif f"{candidate}.weight" in kept:
            return True
    return False


def int8_weights(config, weights, *, require_complete=False, target_dtype=None):
    """Pair & promote load-time-dequantized int8_gs64 weights (e.g. HC when UTQ_VLLM_INT8_HC=0)."""
    import torch

    targets = getattr(config, "int8_promoted_tensors", frozenset())
    if not targets:
        yield from weights
        return
    out_dtype = target_dtype if target_dtype is not None else config._resolve_target_embed_dtype()
    state = config._state()
    companions = {aux_scale_key_for_weight(k): k for k in targets}
    pending = {}
    consumed: set[str] = set()
    for key, tensor in weights:
        if key not in targets and key not in companions:
            yield key, tensor
            continue
        if not require_complete and key in targets and tensor.dtype in (torch.float16, torch.bfloat16):
            yield key, tensor
            continue
        name = companions.get(key, key)
        if name in consumed or key in pending:
            raise ValueError(f"Duplicate promoted INT8 tensor {key!r}")
        scale = aux_scale_key_for_weight(name)
        pending[key] = tensor
        if name in pending and scale in pending:
            promoted = int8_dequant(pending.pop(name), pending.pop(scale), out_dtype)
            consumed.add(name)
            state.seen_passthrough_keys.update(_canonical_weight_variants(scale))
            yield name, promoted
    if pending:
        raise ValueError(f"Missing promoted INT8 companion for {next(iter(pending))}")
    if require_complete and consumed != set(targets):
        missing = sorted(set(targets) - consumed)
        raise ValueError(f"Missing declared promoted INT8 tensor(s) in checkpoint stream: {missing[:5]}")


def aux_weights(config, weights):
    """Apply idempotent streaming auxiliary weight promotions inside UTQConfig._make_weights_transform."""
    if getattr(config, "nf4_mtp_gs64_tensors", ()):
        weights = mtp_weights(config, weights)
    if getattr(config, "int8_promoted_tensors", ()):
        weights = int8_weights(config, weights)
    return weights


def mtp_weights(config, weights, *, skip=False, require_complete=False):
    """Pair raw checkpoint keys before vLLM remaps mtp.* into the draft's model.*."""
    import torch

    targets = config.nf4_mtp_gs64_tensors
    companions = {aux_scale_key_for_weight(k): k for k in targets}
    pending = {}
    consumed: set[str] = set()
    for key, tensor in weights:
        if skip and is_mtp_key(key):
            continue
        if key not in targets and key not in companions:
            yield key, tensor
            continue
        if not require_complete and key in targets and tensor.dtype in (torch.float16, torch.bfloat16):
            yield key, tensor
            continue
        name = companions.get(key, key)
        if name in consumed or key in pending:
            raise ValueError(f"Duplicate NF4 MTP tensor {key!r}")
        scale = aux_scale_key_for_weight(name)
        pending[key] = tensor
        if name in pending and scale in pending:
            consumed.add(name)
            yield name, nf4_dequant(pending.pop(name), pending.pop(scale), config._resolve_target_embed_dtype())
    if pending:
        raise ValueError(f"Missing NF4 MTP companion for {next(iter(pending))}")
    if require_complete and not skip and consumed != set(targets):
        missing = sorted(set(targets) - consumed)
        raise ValueError(f"Missing declared NF4 MTP tensor(s) in draft checkpoint stream: {missing[:5]}")
