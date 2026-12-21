# SPDX-License-Identifier: Apache-2.0
"""Optional deterministic Qwen4 sparse attention for one pinned vLLM build."""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import logging
import threading
from importlib.metadata import version
from pathlib import Path
from types import CodeType
from typing import Any

from .._core.env import env_bool

_VERSION = "0.35.0rc1.dev1031+g5443de9e9"
_INDEXER = "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"
_DIGEST = "797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6"
_FLAG = "UTQ_VLLM_DETERMINISTIC_BATCH"
_LOG = logging.getLogger(__name__)
_LOCK = threading.Lock()
_installed = None


def checked_module(name: str, digest: str, *symbols: str) -> Any:
    """Check both the on-disk pin and live functions before replacing a private API."""
    module = importlib.import_module(name)
    path = Path(module.__file__)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"{name} SHA-256 mismatch")
    if symbols:
        root = compile(data, str(path), "exec", dont_inherit=True)
        for symbol in symbols:
            obj, code = module, root
            for part in symbol.split("."):
                obj = getattr(obj, part)
                (code,) = (c for c in code.co_consts if isinstance(c, CodeType) and c.co_name == part)
            if obj.__globals__ is not vars(module) or obj.__code__ != code:
                raise RuntimeError(f"{name}.{symbol} has already been modified")
    return module


def load_selector():
    path = Path(__file__).resolve().parents[1] / "_libs" / "libutq_selector2.so"
    op = ctypes.CDLL(str(path)).utq_qsa_select512
    op.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    op.restype = ctypes.c_int
    return op


def launch(op, x, visible, out):
    import torch

    if not (
        x.is_cuda
        and x.device == visible.device == out.device
        and x.dtype == torch.float32
        and visible.dtype == out.dtype == torch.int32
        and x.ndim == 2
        and out.shape == (x.size(0), 512)
        and x.stride(1) == out.stride(1) == 1
        and visible.is_contiguous()
        and visible.numel() == x.size(0)
        and 0 < x.size(0) < 2**31
        and 512 <= x.size(1) <= 4608
        and x.size(1) <= x.stride(0) < 2**31
        and 512 <= out.stride(0) < 2**31
    ):
        raise ValueError("unsupported selector2 layout")
    with torch.cuda.device(x.device):
        status = op(
            torch.cuda.current_stream(x.device).cuda_stream,
            x.data_ptr(),
            visible.data_ptr(),
            out.data_ptr(),
            x.size(0),
            x.stride(0),
            x.size(1),
            out.stride(0),
        )
    if status:
        raise RuntimeError(f"selector2 CUDA launch failed ({status})")


def full_sort(logits, visible_blocks, block_indices):
    import torch

    visible = visible_blocks.reshape(-1, 1)
    cols = torch.arange(logits.size(1), device=logits.device)[None, :]
    scores = logits.masked_fill(cols >= visible, -torch.inf)
    ids = scores.argsort(dim=1, descending=True, stable=True)[:, :512].to(torch.int32)
    block_indices.copy_(ids.masked_fill_(cols[:, :512] >= visible, -1))


def _selector(original, op, fixed):
    def select(
        logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, topk_backend, prefill
    ):
        def stock():
            return original(
                logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, topk_backend, prefill
            )

        if (token_topk, compress_ratio) != (2048, 4) or block_indices.shape != (logits.size(0), 512):
            if fixed:
                raise ValueError("deterministic batch requires the Qwen4 512-block layout")
            return stock()
        if logits.size(1) <= 512:
            return stock()
        if logits.size(1) > 4608:
            if fixed:
                raise ValueError("deterministic batch supports at most 4608 compressed blocks")
            try:
                if not (
                    logits.ndim == 2
                    and visible_blocks.ndim == 1
                    and visible_blocks.numel() == logits.size(0)
                    and block_indices.shape == (logits.size(0), 512)
                    and logits.device == visible_blocks.device == block_indices.device
                ):
                    raise ValueError("unsupported selector2 fallback layout")
                return full_sort(logits, visible_blocks, block_indices)
            except ValueError:
                if not select.warned:
                    _LOG.warning("Unsupported selector2 >4608 layout, using stock vLLM QSA")
                    select.warned = True
                return stock()
        try:
            launch(op, logits, visible_blocks, block_indices)
        except ValueError:
            if fixed:
                raise
            if not select.warned:
                _LOG.warning("Unsupported selector2 layout, using stock vLLM QSA")
                select.warned = True
            return stock()
        select.launches += 1

    select.launches = 0
    select.warned = False
    return select


def configure(architectures, *, expected=None):
    """Called on checkpoint resolution and again on worker deserialization, never at plugin discovery."""
    global _installed
    fixed = env_bool(_FLAG, strict=True)
    if expected is not None and fixed != expected:
        raise ValueError(f"{_FLAG} differs between the engine and worker")
    if "Qwen4MoeForConditionalGeneration" not in (architectures or ()):
        if fixed:
            raise ValueError(f"{_FLAG} requires Qwen4MoeForConditionalGeneration")
        return False

    with _LOCK:
        if _installed is not None:
            module, select, mode = _installed
            if fixed != mode or module._topk is not select:
                raise RuntimeError("UTQ replay mode or QSA hook changed in process. Restart the engine.")
            return mode
        try:
            found = version("vllm")
            if found != _VERSION:
                raise RuntimeError(f"expected vLLM {_VERSION}, found {found}")
            indexer = checked_module(_INDEXER, _DIGEST, "_topk")
            select = _selector(indexer._topk, load_selector(), fixed)
            if fixed:
                from .fixed_batch import install

                install()
        except Exception as exc:
            if fixed:
                raise RuntimeError(f"{_FLAG} requires the pinned selector2 and scheduler ({exc})") from exc
            _LOG.warning("UTQ selector2 unavailable (%s), retaining stock vLLM QSA", exc)
            return False

        indexer._topk = select
        _installed = indexer, select, fixed
        _LOG.info("UTQ selector2 enabled for Qwen4, fixed-width batch=%s", fixed)
        return fixed
