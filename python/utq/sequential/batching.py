# SPDX-License-Identifier: Apache-2.0
"""Safe micro-batch collation and execution helpers for `utq.sequential` dual-stream passes."""
from __future__ import annotations

from typing import Any, Sequence

from utq.calibrate.stream import _TensorRef, _rehydrate_arg
from .hooks import _StageCaptureDone


def _stream_hidden(doc: Any, stream: str) -> Any:
    return doc.clean_hidden_cpu if stream == "clean" else doc.quant_hidden_cpu


def _validate_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, bool) or int(batch_size) < 1:
        raise ValueError(f"forward_batch_size must be an integer >= 1, got {batch_size!r}")
    return int(batch_size)


def _tensor_batch_mode(t_a: Any, t_b: Any) -> str | None:
    """Return `'cat0'` for dim=0 batchable tensors, `'const'` for identical constants, else `None`."""
    import torch

    if not (torch.is_tensor(t_a) and torch.is_tensor(t_b)):
        return None
    if t_a.dtype != t_b.dtype or tuple(t_a.shape) != tuple(t_b.shape):
        return None
    if t_a.ndim >= 1 and int(t_a.shape[0]) == 1:
        return "cat0"
    if torch.equal(t_a, t_b):
        return "const"
    return None


def _args_batchable(a: Any, b: Any, pool_a: dict[int, Any], pool_b: dict[int, Any]) -> bool:
    if isinstance(a, _TensorRef) and isinstance(b, _TensorRef):
        if a.tid not in pool_a or b.tid not in pool_b:
            return False
        return _tensor_batch_mode(pool_a[a.tid], pool_b[b.tid]) is not None
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_args_batchable(x, y, pool_a, pool_b) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(
            _args_batchable(a[k], b[k], pool_a, pool_b) for k in a
        )
    if a is None or isinstance(a, (bool, int, float, str)):
        return a == b
    return False


def _can_batch_pair(doc_a: Any, doc_b: Any, lid: int, stream: str) -> bool:
    import torch

    if lid not in doc_a.layer_calls or lid not in doc_b.layer_calls:
        return False
    h_a = _stream_hidden(doc_a, stream)
    h_b = _stream_hidden(doc_b, stream)
    if not (torch.is_tensor(h_a) and torch.is_tensor(h_b)):
        return False
    if h_a.dtype != h_b.dtype or h_a.ndim < 2 or int(h_a.shape[0]) != 1:
        return False
    if tuple(h_a.shape) != tuple(h_b.shape):
        return False

    call_a = doc_a.layer_calls[lid]
    call_b = doc_b.layer_calls[lid]
    if bool(call_a.is_kwarg) != bool(call_b.is_kwarg):
        return False
    if len(call_a.args) != len(call_b.args):
        return False
    if set(call_a.kwargs.keys()) != set(call_b.kwargs.keys()):
        return False
    if not _args_batchable(call_a.args, call_b.args, doc_a.tensor_pool, doc_b.tensor_pool):
        return False
    return _args_batchable(call_a.kwargs, call_b.kwargs, doc_a.tensor_pool, doc_b.tensor_pool)


def plan_stream_batches(
    docs: Sequence[Any],
    lid: int,
    *,
    stream: str,
    batch_size: int = 1,
) -> list[list[int]]:
    """Group compatible docs into order-preserving buckets up to `batch_size` (fail-safe to 1)."""
    bs = _validate_batch_size(batch_size)
    n_docs = len(docs)
    if bs <= 1 or n_docs <= 1:
        return [[i] for i in range(n_docs)]

    batches: list[list[int]] = []
    for j in range(n_docs):
        placed = False
        for grp in batches:
            if len(grp) < bs and _can_batch_pair(docs[grp[0]], docs[j], lid, stream):
                grp.append(j)
                placed = True
                break
        if not placed:
            batches.append([j])
    return batches


def _collate_arg(
    objs: Sequence[Any],
    pools: Sequence[dict[int, Any]],
    device: Any,
    dev_cache: dict[tuple[tuple[int, ...], int], Any],
) -> Any:
    import torch

    first = objs[0]
    if isinstance(first, _TensorRef):
        key = (tuple(o.tid for o in objs), id(pools[0]))
        if key not in dev_cache:
            ts = [pool[o.tid] for o, pool in zip(objs, pools)]
            t0 = ts[0]
            if t0.ndim >= 1 and int(t0.shape[0]) == 1:
                dev_cache[key] = torch.cat(ts, dim=0).to(device)
            else:
                dev_cache[key] = t0.to(device)
        return dev_cache[key]
    if isinstance(first, tuple):
        return tuple(_collate_arg([o[idx] for o in objs], pools, device, dev_cache) for idx in range(len(first)))
    if isinstance(first, list):
        return [_collate_arg([o[idx] for o in objs], pools, device, dev_cache) for idx in range(len(first))]
    if isinstance(first, dict):
        return {k: _collate_arg([o[k] for o in objs], pools, device, dev_cache) for k in first}
    return first


def _store_doc_output(
    doc: Any,
    doc_idx: int,
    lid: int,
    h_next_cpu: Any,
    *,
    stream: str,
    inplace_advance: bool,
    release_layer_call: bool,
    outputs: list[Any],
) -> None:
    if inplace_advance:
        if stream == "clean":
            doc.clean_hidden_cpu = h_next_cpu
        else:
            doc.quant_hidden_cpu = h_next_cpu
        if release_layer_call:
            doc.layer_calls.pop(lid, None)
    else:
        outputs[doc_idx] = h_next_cpu


def forward_one_stream_pass(
    layer_mod: Any,
    lid: int,
    docs: Sequence[Any],
    *,
    stream: str,
    device: Any,
    inplace_advance: bool = False,
    release_layer_call: bool = False,
    batch_size: int = 1,
) -> list[Any]:
    """Execute one `'clean'` or `'quant'` stream pass with optional safe dim=0 micro-batching."""
    import torch

    bs = _validate_batch_size(batch_size)
    for doc in docs:
        if lid not in doc.layer_calls:
            raise RuntimeError(f"DualStreamRunner missing retained layer_calls for layer {lid}")

    tgt_dev = torch.device(device)
    outputs: list[Any] = [] if inplace_advance else [None] * len(docs)
    batches = plan_stream_batches(docs, lid, stream=stream, batch_size=bs)

    with torch.no_grad():
        for grp in batches:
            if len(grp) == 1:
                doc_idx = grp[0]
                doc = docs[doc_idx]
                call = doc.layer_calls[lid]
                dev_cache: dict[int, Any] = {}
                h_src = _stream_hidden(doc, stream)
                h = h_src.detach().clone() if h_src.device == tgt_dev else h_src.detach().to(tgt_dev)
                re_args = _rehydrate_arg(call.args, doc.tensor_pool, tgt_dev, dev_cache)
                re_kwargs = _rehydrate_arg(call.kwargs, doc.tensor_pool, tgt_dev, dev_cache)
                try:
                    out = layer_mod(hidden_states=h, **re_kwargs) if call.is_kwarg else layer_mod(h, *re_args, **re_kwargs)
                except _StageCaptureDone:
                    if inplace_advance:
                        raise RuntimeError(f"Early-stop capture triggered during inplace_advance on layer {lid}")
                    dev_cache.clear()
                    del h, h_src
                    continue
                h_next_cpu = (out[0] if isinstance(out, tuple) else out).detach().cpu()
                _store_doc_output(
                    doc,
                    doc_idx,
                    lid,
                    h_next_cpu,
                    stream=stream,
                    inplace_advance=inplace_advance,
                    release_layer_call=release_layer_call,
                    outputs=outputs,
                )
                dev_cache.clear()
                del h, h_next_cpu, out, h_src
                continue

            grp_docs = [docs[i] for i in grp]
            grp_calls = [d.layer_calls[lid] for d in grp_docs]
            grp_pools = [d.tensor_pool for d in grp_docs]
            h_list = [_stream_hidden(d, stream).detach() for d in grp_docs]
            h_batch = torch.cat(h_list, dim=0).to(tgt_dev)
            col_cache: dict[tuple[tuple[int, ...], int], Any] = {}
            re_args = _collate_arg([c.args for c in grp_calls], grp_pools, tgt_dev, col_cache)
            re_kwargs = _collate_arg([c.kwargs for c in grp_calls], grp_pools, tgt_dev, col_cache)
            try:
                out = (
                    layer_mod(hidden_states=h_batch, **re_kwargs)
                    if grp_calls[0].is_kwarg
                    else layer_mod(h_batch, *re_args, **re_kwargs)
                )
            except _StageCaptureDone:
                if inplace_advance:
                    raise RuntimeError(f"Early-stop capture triggered during inplace_advance on layer {lid}")
                col_cache.clear()
                del h_list, h_batch
                continue
            out_t = out[0] if isinstance(out, tuple) else out
            if not torch.is_tensor(out_t) or out_t.ndim < 1 or int(out_t.shape[0]) != len(grp_docs):
                got_sh = tuple(out_t.shape) if torch.is_tensor(out_t) else type(out_t).__name__
                raise RuntimeError(
                    f"Batched layer {lid} forward returned unexpected shape {got_sh} for batch_size={len(grp_docs)}"
                )
            out_cpu = out_t.detach().cpu()
            for bi, (doc_idx, doc) in enumerate(zip(grp, grp_docs)):
                h_next_cpu = out_cpu[bi : bi + 1].contiguous().clone()
                _store_doc_output(
                    doc,
                    doc_idx,
                    lid,
                    h_next_cpu,
                    stream=stream,
                    inplace_advance=inplace_advance,
                    release_layer_call=release_layer_call,
                    outputs=outputs,
                )
            col_cache.clear()
            del h_list, h_batch, out, out_t, out_cpu
    return outputs


__all__ = [
    "forward_one_stream_pass",
    "plan_stream_batches",
]
