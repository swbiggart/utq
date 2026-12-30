# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 Qwen4 prefill with shared physical address translation.

In an opt-in vLLM worker plugin, call `utq.vllm.register_plugin()` and then
`utq.vllm.qwen4_prefill.install()` before loading the model. This replaces the
process-local Qwen4 QSA function. Other requests use vLLM's implementation.
Requires the Qwen4 experimental NVIDIA ops API from vLLM 0.36.

Adapted from vLLM models/qwen4_exp/nvidia/ops/qsa.py and qsa_indexer.py. Preserve each
architecture's online softmax tile order and vLLM's original split merge.
"""

from functools import wraps
import inspect

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _map(
    ids,
    pages,
    req,
    pos,
    offsets,
    id_stride,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PITCH: tl.constexpr,
    STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    n = tl.maximum(tl.load(pos + row).to(tl.int32) + 1, 0)
    full = tl.minimum(n // 4, 512)
    request = tl.load(req + row)
    idx = tl.load(ids + row * id_stride + col, mask=col < full, other=-1)
    idx = tl.where((col == full) & (n % 4 > 0), n // 4, idx)
    p = idx // (PAGE_SIZE // 4)
    ok = (idx >= 0) & (p < WIDTH) & (request == 0)
    physical = tl.load(pages + p, mask=ok, other=-1)
    ok = ok & (physical >= 0) & (physical < BLOCKS)
    addr = physical * PITCH + (idx % (PAGE_SIZE // 4)) * 4
    tl.store(offsets + row * STRIDE + col, tl.where(ok, addr, -1), mask=col < STRIDE)


@triton.jit
def _attn(
    q,
    k,
    v,
    offsets,
    pos,
    partial,
    lse,
    out,
    scale,
    oscale,
    gate,
    rows,
    BLOCK: tl.constexpr,
    SPLITS: tl.constexpr,
    STRIDE: tl.constexpr,
    PDL: tl.constexpr,
    PACK: tl.constexpr,
):
    # Neighboring programs share the same selection and visit adjacent KV heads.
    row = tl.program_id(0) // (2 * SPLITS)
    kv = (tl.program_id(0) // SPLITS) % 2
    split = tl.program_id(0) % SPLITS
    if PDL:
        tl.extra.cuda.gdc_wait()
    heads = kv * 8 + tl.arange(0, 8)
    dims = tl.arange(0, 256)
    cols = tl.arange(0, BLOCK)
    off = (row * 16 + heads[:, None]) * 256 + dims[None, :]
    query = tl.load(q + off)
    n = tl.maximum(tl.load(pos + row).to(tl.int32) + 1, 0)
    valid_count = tl.minimum(n // 4, 512) * 4 + n % 4
    mx = tl.full((8,), -1.0e20, tl.float32)
    denom = tl.zeros((8,), tl.float32)
    acc = tl.zeros((8, 256), tl.float32)
    factor = scale * 1.4426950408889634
    for tile in range(split, tl.cdiv(valid_count, BLOCK), SPLITS):
        loc = tile * BLOCK + cols
        if PACK:
            group = tile * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
            first = tl.load(offsets + row * STRIDE + group)
            start = tl.reshape(tl.broadcast_to(first[:, None], (BLOCK // 4, 4)), (BLOCK,))
        else:
            start = tl.load(offsets + row * STRIDE + loc // 4)
        valid = (loc < valid_count) & (start >= 0)
        base = (start + (cols % 4)).to(tl.int64) * 1024 + kv * 512
        keys = tl.load(k + base[None, :] + dims[:, None], mask=valid[None, :], other=0.0)
        values = tl.load(v + base[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        scores = tl.dot(query, keys) * factor
        scores = tl.where(valid[None, :], scores, -1.0e20)
        new_mx = tl.maximum(mx, tl.max(scores, axis=1))
        alpha = tl.math.exp2(mx - new_mx)
        probs = tl.where(valid[None, :], tl.math.exp2(scores - new_mx[:, None]), 0.0)
        acc = tl.dot(probs.to(values.dtype), values, acc=acc * alpha[:, None])
        denom = denom * alpha + tl.sum(probs, axis=1)
        mx = new_mx
    output = tl.where((denom > 0)[:, None], acc * (oscale / tl.maximum(denom, 1.0e-20))[:, None], 0.0)
    if SPLITS == 1:
        rounded = output.to(tl.bfloat16)
        g = tl.load(gate + off).to(tl.float32)
        tl.store(out + off, rounded.to(tl.float32) * tl.sigmoid(g))
    else:
        logp = tl.where(denom > 0, mx + tl.math.log2(tl.maximum(denom, 1.0e-20)), -float("inf"))
        dst = (split * rows + row).to(tl.int64)
        tl.store(partial + (dst * 16 + heads[:, None]) * 256 + dims[None, :], output)
        tl.store(lse + dst * 16 + heads, logp)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _forward(q, k, v, ids, pages, req, out, positions, output_gate, config):
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    rows = q.shape[0]
    b, w, _, s = config
    pack = s == 2
    # Last tile can start at token 2048. Allocate 16 group IDs including the open group.
    stride = 528
    addr = torch.empty((rows, stride), device=q.device, dtype=torch.int32)
    _map[(rows,)](
        ids,
        pages,
        req,
        positions,
        addr,
        ids.stride(0),
        k.shape[1],
        pages.shape[1],
        k.shape[0],
        k.stride(0) // 1024,
        stride,
        num_warps=4,
    )
    p = log_norm = out
    if s > 1:
        p = torch.empty((s, *q.shape), dtype=torch.float32, device=q.device)
        log_norm = torch.empty((s, rows, 16), dtype=torch.float32, device=q.device)
    pdl = s > 1 and qsa.current_platform.is_arch_support_pdl()
    _attn[(rows * 2 * s,)](
        q,
        k,
        v,
        addr,
        positions,
        p,
        log_norm,
        out,
        0.0625,
        1.0,
        output_gate,
        rows,
        b,
        s,
        stride,
        pdl,
        pack,
        num_warps=w,
        num_stages=3 if pack else 2,
        launch_pdl=pdl,
    )
    if s > 1:
        qsa._qsa_merge_splitk_kernel[(rows, 16)](
            p,
            log_norm,
            out,
            output_gate,
            4096,
            256,
            4096,
            256,
            rows,
            HEAD_DIM=256,
            NUM_QUERY_HEADS=16,
            NUM_SPLITS=s,
            BLOCK_SPLITS=triton.next_power_of_2(s),
            num_warps=2,
            num_stages=1,
            launch_pdl=pdl,
        )
    return out


def _eligible(q, k, v, ids, pages, req, prefill, out, gate, pos, ratio, counts):
    if not prefill or ratio != 4 or counts is not None or out is None or pos is None or gate is None:
        return False
    return (
        q.is_cuda
        and q.shape == out.shape == (8192, 16, 256)
        and q.dtype == k.dtype == v.dtype == out.dtype == gate.dtype == torch.bfloat16
        and gate.numel() == q.numel()
        and all(t.device == q.device for t in (k, v, ids, pages, req, pos, out, gate))
        and all(t.is_contiguous() for t in (q, ids, pages, req, pos, out, gate))
        and k.shape == v.shape
        and k.shape[1:] == (1088, 2, 256)
        and k.stride() == v.stride()
        and k.stride()[1:] == (1024, 512, 1)
        and k.stride(0) % 1024 == 0
        and k.stride(0) >= 1088 * 1024
        and 0 < k.shape[0] * (k.stride(0) // 1024) < 2**31
        and ids.shape == (8192, 512)
        and pages.ndim == 2
        and pages.shape[0] == 1
        and 0 < pages.shape[1] < 2**31 // 1088
        and req.shape == pos.shape == (8192,)
        and pos.dtype == torch.int64
        and ids.dtype == pages.dtype == req.dtype == torch.int32
    )


def _check_hooks(qsa):
    """Validate the worker API before replacing its attention entry point."""
    try:
        original = qsa.qsa_sparse_paged_attention
        signature = inspect.signature(original)
        params = signature.parameters
        positional = ("q", "k_cache", "v_cache", "indices", "block_table", "token_to_req", "use_prefill_config")
        options = {"out", "output_gate", "positions", "compress_ratio", "valid_counts"}
        scales = {"k_scale", "v_scale"}
        if (tuple(params)[:len(positional)] != positional
                or params.keys() - set(positional) not in (options, options | scales)
                or any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params.values())):
            raise TypeError(f"unexpected qsa_sparse_paged_attention signature {signature}")
        signature.bind(*([None] * 7), out=None, output_gate=None, positions=None, compress_ratio=4, valid_counts=None)
        inspect.signature(qsa._select_config).bind(8192, 2, True, 2051, False)
        inspect.signature(qsa.current_platform.is_arch_support_pdl).bind()
        merge = qsa._qsa_merge_splitk_kernel
        if not callable(getattr(type(merge), "__getitem__", None)):
            raise TypeError("_qsa_merge_splitk_kernel does not support grid launch")
        inspect.signature(merge.fn).bind(
            *([None] * 9), HEAD_DIM=256, NUM_QUERY_HEADS=16, NUM_SPLITS=2, BLOCK_SPLITS=2
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Unsupported vLLM Qwen4 QSA hooks or signature: {exc}") from exc
    return original, signature


def install(compare=None):
    """Opt in on each vLLM worker before model execution. Return False if already installed.

    Only applies to full 8192-token, single-request Qwen4 BF16 prefill chunks.
    Pass a callback taking (reference, candidate) for untimed verification.
    """
    try:
        from vllm.models.qwen4_exp.nvidia.ops import qsa
    except ImportError as exc:
        raise RuntimeError("Qwen4 prefill requires the vLLM Qwen4 NVIDIA QSA hooks") from exc

    if getattr(getattr(qsa, "qsa_sparse_paged_attention", None), "_utq_prefill", False) is True:
        return False
    original, signature = _check_hooks(qsa)

    @wraps(original)
    def attention(*args, **kwargs):
        # Preserve the original calling convention, including keyword-only or absent scales.
        if "k_scale" not in signature.parameters:
            for name in ("k_scale", "v_scale"):
                if kwargs.get(name) is None:
                    kwargs.pop(name, None)
        # Keep signature binding out of the common positional decode path.
        if len(args) >= 7 and args[6] is False:
            return original(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        call = bound.arguments
        if call.get("k_scale") is not None or call.get("v_scale") is not None:
            return original(*args, **kwargs)
        q, k, v = call["q"], call["k_cache"], call["v_cache"]
        ids, pages, req = call["indices"], call["block_table"], call["token_to_req"]
        out, gate, pos = call["out"], call["output_gate"], call["positions"]
        if not _eligible(q, k, v, ids, pages, req, call["use_prefill_config"], out, gate, pos,
                         call["compress_ratio"], call["valid_counts"]):
            return original(*args, **kwargs)
        cfg = qsa._select_config(8192, 2, True, 2051, False)
        arch = torch.cuda.get_device_capability(q.device)
        if (arch, cfg) not in (((12, 0), (64, 2, 33, 2)), ((12, 1), (32, 1, 65, 1))):
            return original(*args, **kwargs)
        if compare is not None:
            reference = original(*args, **kwargs).clone()
        result = _forward(q, k, v, ids, pages, req, out, pos, gate, cfg)
        if compare is not None:
            compare(reference, result)
        return result

    attention._utq_prefill = True
    qsa.qsa_sparse_paged_attention = attention
    return True
