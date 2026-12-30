# SPDX-License-Identifier: Apache-2.0
"""Stage-2 teacher top-K logit caching, frozen-layer offload, and compressed UTQ linear binding."""
from __future__ import annotations

import gc
import inspect
import json
import pathlib
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from .._core.paths import read_safetensors_header
from ..calibrate.discovery import _find_decoder_layers
from ..calibrate.stream import (
    _CapturedDocState, _CapturedLayerCall, _CatchStop, _ReturnStyleMismatch,
    _extract_cpu_only_suffixes, _freeze_arg, _infer_layer_returns_tuple,
    _is_tensor_like, _make_layer_catcher, _maybe_empty_cuda_cache,
    _move_module_respecting_cpu_only, _move_optional_module,
    _path_matches_suffix, _rehydrate_arg, _subtree_has_cpu_only,
)
from ._stage2_kl_loss import (
    CachedTopKLogits,
    NonFiniteTrainingError,
    _extract_batch_size,
    _layer_major_verify_budget_bytes,
    _try_collate_chunk,
    _verify_and_replay_layer_major,
    _verify_aux_invariance,
    compute_cached_topk_kl_loss,
    compute_exact_kl_loss,
    extract_logits,
    forward_model_logits,
    is_layer_major_architecture_supported,
)
from .compressed_ops import DequantFn, UTQCompressedLinear, is_compressed_linear


def move_non_layer_modules(
    model: Any, layers_mod: Any, target: Any, cpu_only_suffixes: tuple[str, ...]
) -> list[tuple[Any, Any]]:
    import torch

    layer_mod_ids = {id(layers_mod)} | {id(sub) for layer in layers_mod for sub in layer.modules()}
    moved_prev: list[tuple[Any, Any]] = []
    seen_ids: set[int] = set()
    with torch.no_grad():
        for rel_m, submod in model.named_modules():
            if id(submod) in layer_mod_ids:
                continue
            if rel_m and cpu_only_suffixes and _path_matches_suffix(rel_m, cpu_only_suffixes):
                continue
            for store in (submod._parameters, submod._buffers):
                for name, t in store.items():
                    if t is None or id(t) in seen_ids or t.device.type == "meta":
                        continue
                    full_n = f"{rel_m}.{name}" if rel_m else name
                    if cpu_only_suffixes and _path_matches_suffix(full_n, cpu_only_suffixes):
                        continue
                    seen_ids.add(id(t))
                    if t.device != target:
                        moved_prev.append((t, t.device))
                        t.data = t.data.to(device=target)
    return moved_prev


def _collect_shared_param_ids(model: Any, layers_mod: Any) -> set[int]:
    param_counts: dict[int, int] = {}
    layer_mod_ids = {id(layers_mod)} | {id(sub) for lm in layers_mod for sub in lm.modules()}
    for lm in layers_mod:
        for p in {id(p): p for p in lm.parameters() if p is not None}.values():
            param_counts[id(p)] = param_counts.get(id(p), 0) + 1
    shared_pids = {pid for pid, cnt in param_counts.items() if cnt >= 2}
    for sub in model.modules():
        if id(sub) not in layer_mod_ids:
            shared_pids.update(id(p) for p in sub._parameters.values() if p is not None)
    return shared_pids


def _lazy_loader_accepts_device(lazy_loader: Any) -> bool:
    mat_fn = getattr(lazy_loader, "materialize_layer", None)
    if not callable(mat_fn):
        return False
    try:
        params = inspect.signature(mat_fn).parameters
    except (TypeError, ValueError):
        return False
    return "device" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _materialize_lazy_layer(
    lazy_loader: Any | None, lid: int, lmod: Any, full_pfx: str, dev: Any, cpu_only_suffixes: tuple[str, ...]
) -> None:
    needs_mat = lazy_loader is not None and (
        any(p.device.type == "meta" for p in lmod.parameters())
        or any(b.device.type == "meta" for b in lmod.buffers())
    )
    if needs_mat and dev.type != "cpu" and _lazy_loader_accepts_device(lazy_loader) and not _subtree_has_cpu_only(lmod, full_pfx, cpu_only_suffixes):
        lazy_loader.materialize_layer(lid, lmod, device=dev)
        return
    if needs_mat:
        lazy_loader.materialize_layer(lid, lmod)
    if dev.type != "cpu":
        _move_module_respecting_cpu_only(lmod, dev, cpu_only_suffixes, prefix=full_pfx)


def _evict_lazy_layer(
    lazy_loader: Any | None, lid: int, lmod: Any, full_pfx: str, dev: Any,
    cpu_only_suffixes: tuple[str, ...], shared_pids: set[int],
) -> None:
    if lazy_loader is not None:
        ev_fn = getattr(lazy_loader, "evict_layer", None)
        if callable(ev_fn):
            ev_fn(lid, lmod)
        elif callable(getattr(lazy_loader, "materialize_layer", None)):
            import torch
            import torch.nn as nn

            with torch.no_grad():
                for rel_m, submod in lmod.named_modules():
                    mf = f"{full_pfx}.{rel_m}" if rel_m else full_pfx
                    if cpu_only_suffixes and _path_matches_suffix(mf, cpu_only_suffixes):
                        continue
                    for pn, p in list(submod._parameters.items()):
                        if p is None or p.device.type == "meta" or id(p) in shared_pids or (cpu_only_suffixes and _path_matches_suffix(f"{mf}.{pn}", cpu_only_suffixes)):
                            continue
                        submod._parameters[pn] = nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False)
    elif dev.type != "cpu":
        _move_optional_module(lmod, "cpu")
    if dev.type != "cpu":
        _maybe_empty_cuda_cache(dev)


class _LayerMajorCaptureFallback(RuntimeError):
    """Sentinel raised only when layer-major forward capture cannot trace a model."""


_SAFE_LAYER_TENSOR_KWARGS: frozenset[str] = frozenset({
    "attention_mask", "position_ids", "position_embeddings", "cache_position", "past_key_value",
    "past_key_values", "padding_mask", "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "alibi",
    "ple_input_ids", "conv_mask",
})


def _safe_tensor_version(t: Any) -> int | None:
    try:
        return None if (v := getattr(t, "_version", None)) is None else int(v)
    except RuntimeError:
        return None


def _contains_tensor_like(obj: Any) -> bool:
    return (
        _is_tensor_like(obj)
        or (isinstance(obj, (tuple, list)) and any(_contains_tensor_like(x) for x in obj))
        or (isinstance(obj, dict) and any(_contains_tensor_like(v) for v in obj.values()))
    )


def _run_layer_major_topk_cache(
    teacher_model: Any, layers_mod: Any, chunks: Sequence[tuple[Any, list[int]]], *,
    layer_pfx: str, dev: Any, lazy_loader: Any | None, cpu_only_suffixes: tuple[str, ...],
    shared_pids: set[int], append_logits: Callable[[Any, Sequence[int]], None],
) -> None:
    import torch

    n_layers = len(layers_mod)
    orig_layers = [layers_mod[lid] for lid in range(n_layers)]
    state: dict[str, Any] = {
        "returns_tuple": _infer_layer_returns_tuple(orig_layers[0]), "h0": None, "pool": {}, "keepalive": [],
        "calls": {}, "next_lid": 0, "prev_out": None, "prev_ver": None, "prev_snap": None,
    }

    def _make_cap_cb(lid: int) -> Callable[..., Any]:
        def _on_call(*args: Any, **kwargs: Any) -> Any:
            if args:
                h_in, is_kwarg, extra_args, extra_kwargs = args[0], False, args[1:], dict(kwargs)
            elif "hidden_states" in kwargs:
                h_in, is_kwarg, extra_args = kwargs["hidden_states"], True, ()
                extra_kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
            else:
                raise _LayerMajorCaptureFallback(f"Layer {layer_pfx}.{lid} missing hidden_states")
            if lid > 0 and isinstance(h_in, tuple):
                raise _ReturnStyleMismatch(want_tuple=False)
            if lid > 0 and _is_tensor_like(h_in) and state["h0"] is not None and len(h_in.shape) == len(state["h0"].shape) - 1:
                raise _ReturnStyleMismatch(want_tuple=True)
            if not _is_tensor_like(h_in):
                raise _LayerMajorCaptureFallback(f"Layer {layer_pfx}.{lid} expected tensor hidden_states, got {type(h_in).__name__}")
            if lid != state["next_lid"]:
                raise _LayerMajorCaptureFallback(f"Non-sequential layer call order at {layer_pfx}.{lid} (expected {state['next_lid']})")
            if lid > 0:
                p_out, p_ver, p_snap = state["prev_out"], state["prev_ver"], state["prev_snap"]
                cur_ver = _safe_tensor_version(h_in)
                if (
                    h_in is not p_out
                    or (p_ver is not None and cur_ver != p_ver)
                    or not torch.is_tensor(h_in)
                    or p_snap is None
                    or h_in.shape != p_snap.shape
                    or not bool(torch.equal(h_in.detach(), p_snap))
                ):
                    raise _LayerMajorCaptureFallback(f"Interlayer hidden-state transformation detected before {layer_pfx}.{lid}")
            if _contains_tensor_like(extra_args) or any(
                k not in _SAFE_LAYER_TENSOR_KWARGS and _contains_tensor_like(v) for k, v in extra_kwargs.items()
            ):
                raise _LayerMajorCaptureFallback(f"Unsupported auxiliary tensor arguments at {layer_pfx}.{lid}")
            if lid == 0:
                state["h0"] = h_in.detach().cpu()
            pool, ka = state["pool"], state["keepalive"]
            state["calls"][lid] = _CapturedLayerCall(is_kwarg=is_kwarg, args=_freeze_arg(extra_args, pool, ka), kwargs=_freeze_arg(extra_kwargs, pool, ka))
            if lid >= n_layers - 1:
                raise _CatchStop()
            state["prev_out"] = h_in
            state["prev_ver"] = _safe_tensor_version(h_in)
            state["prev_snap"] = h_in.detach().clone() if torch.is_tensor(h_in) else None
            state["next_lid"] = lid + 1
            return (h_in,) if state["returns_tuple"] else h_in
        return _on_call

    captured: list[_CapturedDocState] = []
    try:
        for lid in range(n_layers):
            layers_mod[lid] = _make_layer_catcher(orig_layers[lid], _make_cap_cb(lid))
        for mb, _b_sizes in chunks:
            for attempt in range(2):
                state.update(h0=None, pool={}, keepalive=[], calls={}, next_lid=0, prev_out=None, prev_ver=None, prev_snap=None)
                try:
                    forward_model_logits(teacher_model, mb, dev)
                except _CatchStop:
                    break
                except _ReturnStyleMismatch as mis:
                    if attempt == 0:
                        state["returns_tuple"] = mis.want_tuple
                        continue
                    raise _LayerMajorCaptureFallback(f"Incompatible decoder layer return style on {layer_pfx}") from mis
                break
            if state["h0"] is None or len(state["calls"]) != n_layers:
                raise _LayerMajorCaptureFallback(f"Layer-major capture did not visit all {n_layers} layers of {layer_pfx}")
            cap = _CapturedDocState(state["h0"], state["pool"], dict(state["calls"]))
            captured.append(cap)
            state["keepalive"] = []
        if n_layers > 1 and any(c.tensor_pool for c in captured):
            _verify_aux_invariance(
                teacher_model, layers_mod, orig_layers, chunks, captured,
                bool(state["returns_tuple"]), dev, layer_pfx, _LayerMajorCaptureFallback,
            )
    finally:
        for lid in range(n_layers):
            layers_mod[lid] = orig_layers[lid]

    ret_tuple = bool(state["returns_tuple"])
    last_ret_tuple = ret_tuple
    wave_budget = _layer_major_verify_budget_bytes()
    n_inter = max(1, n_layers - 1)
    waves: list[list[tuple[Any, _CapturedDocState]]] = []
    cur_wave: list[tuple[Any, _CapturedDocState]] = []
    cur_hb = 0
    for item in zip(chunks, captured):
        _, cap = item
        hb = int(cap.hidden_states_cpu.nbytes) if torch.is_tensor(cap.hidden_states_cpu) else 0
        if hb * n_inter > wave_budget:
            raise _LayerMajorCaptureFallback("Single-chunk intermediate verification exceeds memory budget")
        if cur_wave and (cur_hb + hb) * n_inter > wave_budget:
            waves.append(cur_wave)
            cur_wave, cur_hb = [], 0
        cur_wave.append(item)
        cur_hb += hb
    if cur_wave:
        waves.append(cur_wave)
    t_lm = time.time()
    for wi, wave in enumerate(waves):
        w_chunks = [ch for ch, _ in wave]
        w_caps = [cp for _, cp in wave]
        real_outs: list[list[Any]] = [[] for _ in w_caps]
        for lid in range(n_layers):
            lmod, full_pfx = layers_mod[lid], f"{layer_pfx}.{lid}"
            _materialize_lazy_layer(lazy_loader, lid, lmod, full_pfx, dev, cpu_only_suffixes)
            try:
                for ci, cap in enumerate(w_caps):
                    dev_cache: dict[int, Any] = {}
                    h = cap.hidden_states_cpu.to(dev)
                    call = cap.layer_calls[lid]
                    re_args = _rehydrate_arg(call.args, cap.tensor_pool, dev, dev_cache)
                    re_kwargs = _rehydrate_arg(call.kwargs, cap.tensor_pool, dev, dev_cache)
                    out = lmod(hidden_states=h, **re_kwargs) if call.is_kwarg else lmod(h, *re_args, **re_kwargs)
                    if lid == n_layers - 1:
                        last_ret_tuple = isinstance(out, tuple)
                    h_cpu = (out[0] if isinstance(out, tuple) else out).detach().cpu()
                    cap.hidden_states_cpu = h_cpu
                    if lid < n_layers - 1:
                        real_outs[ci].append(h_cpu)
                    dev_cache.clear()
                    del h, out
            finally:
                _evict_lazy_layer(lazy_loader, lid, lmod, full_pfx, dev, cpu_only_suffixes, shared_pids)
            if dev.type != "cpu" and (lid == 0 or (lid + 1) % 8 == 0 or lid == n_layers - 1):
                tag = f"wave {wi + 1}/{len(waves)} " if len(waves) > 1 else ""
                print(
                    f"[pv-tcache] {tag}layer {lid + 1}/{n_layers} ({len(w_chunks)} chunks) "
                    f"elapsed={time.time() - t_lm:.1f}s",
                    file=sys.stderr, flush=True,
                )
        _verify_and_replay_layer_major(
            teacher_model, layers_mod, orig_layers, w_chunks, w_caps, real_outs,
            ret_tuple=ret_tuple, last_ret_tuple=last_ret_tuple, dev=dev, layer_pfx=layer_pfx,
            append_logits=append_logits, fallback_exc=_LayerMajorCaptureFallback,
        )
    captured.clear()


def cache_teacher_topk_logits(
    teacher_model: Any,
    batches: Sequence[Any],
    *,
    top_k: int = 64,
    device: str = "cpu",
    lazy_loader: Any | None = None,
    micro_batch_size: int = 1,
) -> list[CachedTopKLogits]:
    """Pre-compute compact CPU `CachedTopKLogits`, layer-major when lazy or GPU-streamed."""
    import torch

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
    if isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, int) or micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be an integer >= 1, got {micro_batch_size!r}")
    if not batches:
        return []

    dev = torch.device(device)
    was_training = bool(getattr(teacher_model, "training", False))
    teacher_model.eval()
    cpu_only_suffixes = _extract_cpu_only_suffixes(teacher_model)
    try:
        layer_pfx, layers_mod = _find_decoder_layers(teacher_model)
    except (ValueError, AttributeError, RuntimeError):
        layer_pfx, layers_mod = None, None

    moved_non_layer: list[tuple[Any, Any]] = []
    originals: list[tuple[Any, Any]] = []
    cached: list[CachedTopKLogits] = []

    def _append_logits(logits: Any, b_sizes: Sequence[int]) -> None:
        lf32 = logits.detach().float()
        if lf32.ndim != 3:
            raise ValueError(f"Expected 3D teacher logits [B, T, V], got shape {tuple(lf32.shape)}")
        if not bool(torch.isfinite(lf32).all().item()):
            raise NonFiniteTrainingError("Teacher logits contain NaN or Inf during top-K caching.")
        vocab, eff_k = int(lf32.shape[-1]), min(int(top_k), int(lf32.shape[-1]))
        tv, ti = torch.topk(lf32, k=eff_k, dim=-1)
        tv16, ti32 = tv.to(device="cpu", dtype=torch.float16).contiguous(), ti.to(device="cpu", dtype=torch.int32).contiguous()
        off = 0
        for bsz in b_sizes:
            cached.append(CachedTopKLogits(tv16[off : off + bsz].contiguous(), ti32[off : off + bsz].contiguous(), vocab, eff_k))
            off += bsz

    chunks: list[tuple[Any, list[int]]] = []
    for idx in range(0, len(batches), int(micro_batch_size)):
        part = batches[idx : idx + int(micro_batch_size)]
        col = _try_collate_chunk(part)
        if col is not None:
            chunks.append(col)
        else:
            for item in part:
                chunks.append((item, [_extract_batch_size(item)]))

    try:
        if layers_mod is not None and layer_pfx is not None and len(layers_mod) > 0:
            shared_pids = _collect_shared_param_ids(teacher_model, layers_mod)
            if dev.type != "cpu":
                moved_non_layer = move_non_layer_modules(teacher_model, layers_mod, dev, cpu_only_suffixes)
            if (lazy_loader is not None or dev.type != "cpu") and is_layer_major_architecture_supported(teacher_model):
                try:
                    with torch.no_grad():
                        _run_layer_major_topk_cache(
                            teacher_model, layers_mod, chunks, layer_pfx=layer_pfx, dev=dev,
                            lazy_loader=lazy_loader, cpu_only_suffixes=cpu_only_suffixes,
                            shared_pids=shared_pids, append_logits=_append_logits,
                        )
                    return cached
                except _LayerMajorCaptureFallback as exc:
                    print(f"[pv-tcache] layer-major fallback: {exc}", file=sys.stderr, flush=True)
                    cached.clear()
            elif lazy_loader is not None or dev.type != "cpu":
                print("[pv-tcache] skipping layer-major cache for unverified model_type", file=sys.stderr, flush=True)

            for lid, lmod in enumerate(layers_mod):
                orig_fwd = lmod.forward
                originals.append((lmod, orig_fwd))
                full_pfx = f"{layer_pfx}.{lid}"

                def _make_fwd(_lid: int = lid, _lmod: Any = lmod, _of: Any = orig_fwd, _fp: str = full_pfx) -> Callable[..., Any]:
                    def _wrapped(*args: Any, **kwargs: Any) -> Any:
                        _materialize_lazy_layer(lazy_loader, _lid, _lmod, _fp, dev, cpu_only_suffixes)
                        try:
                            return _of(*args, **kwargs)
                        finally:
                            _evict_lazy_layer(lazy_loader, _lid, _lmod, _fp, dev, cpu_only_suffixes, shared_pids)

                    return _wrapped

                lmod.forward = _make_fwd()
        elif dev.type != "cpu":
            _move_module_respecting_cpu_only(teacher_model, dev, cpu_only_suffixes)

        with torch.no_grad():
            for mb, b_sizes in chunks:
                _append_logits(forward_model_logits(teacher_model, mb, dev), b_sizes)
    finally:
        for lmod, orig_fwd in originals:
            lmod.forward = orig_fwd
        if moved_non_layer:
            with torch.no_grad():
                for tensor_obj, prev_dev in moved_non_layer:
                    tensor_obj.data = tensor_obj.data.to(device=prev_dev)
        if was_training:
            teacher_model.train()
        gc.collect()
        _maybe_empty_cuda_cache(dev)
    return cached


def _materialize_frozen_param_on_device(cpu_param: Any, device: Any) -> Any:
    import torch.nn as nn

    return nn.Parameter(cpu_param.detach().to(device=device), requires_grad=False)


def _materialize_frozen_buffer_on_device(cpu_buf: Any, device: Any) -> Any:
    return cpu_buf.detach().to(device=device)


@contextmanager
def stage2_layer_runtime(
    layers_mod: Any, *, layer_pfx: str, trainable_ids: set[int], non_layer_buf_ids: set[int],
    cpu_only_suffixes: tuple[str, ...], device: Any, use_grad_checkpointing: bool, offload_frozen_layers: bool,
) -> Iterator[None]:
    """Manage per-layer gradient checkpointing and race-free frozen-parameter CPU offload."""
    if not use_grad_checkpointing and not offload_frozen_layers:
        yield
        return

    import torch
    from torch.utils.checkpoint import checkpoint

    param_slots: list[list[tuple[Any, str, Any]]] = []
    buf_slots: list[list[tuple[Any, str, Any]]] = []
    if offload_frozen_layers:
        for lid, layer in enumerate(layers_mod):
            ps, bs = [], []
            for rel_m, submod in layer.named_modules():
                if is_compressed_linear(submod):
                    continue
                mf = f"{layer_pfx}.{lid}.{rel_m}" if rel_m else f"{layer_pfx}.{lid}"
                if cpu_only_suffixes and _path_matches_suffix(mf, cpu_only_suffixes):
                    continue
                for pn, p in list(submod._parameters.items()):
                    if p is None or id(p) in trainable_ids or p.requires_grad:
                        continue
                    if cpu_only_suffixes and _path_matches_suffix(f"{mf}.{pn}", cpu_only_suffixes):
                        continue
                    if p.device.type != "cpu":
                        with torch.no_grad():
                            p.data = p.data.to("cpu")
                    ps.append((submod, pn, p))
                for bn, b in list(submod._buffers.items()):
                    if b is None or id(b) in non_layer_buf_ids:
                        continue
                    if cpu_only_suffixes and _path_matches_suffix(f"{mf}.{bn}", cpu_only_suffixes):
                        continue
                    if b.device.type != "cpu":
                        with torch.no_grad():
                            b.data = b.data.to("cpu")
                    bs.append((submod, bn, b))
            param_slots.append(ps)
            buf_slots.append(bs)

    def _load(lid: int) -> None:
        pc: dict[int, Any] = {}
        for submod, pn, cp in param_slots[lid]:
            dp = pc.get(id(cp))
            if dp is None:
                dp = _materialize_frozen_param_on_device(cp, device)
                pc[id(cp)] = dp
            submod._parameters[pn] = dp
        bc: dict[int, Any] = {}
        for submod, bn, cb in buf_slots[lid]:
            db = bc.get(id(cb))
            if db is None:
                db = _materialize_frozen_buffer_on_device(cb, device)
                bc[id(cb)] = db
            submod._buffers[bn] = db

    def _offload(lid: int) -> None:
        for submod, pn, cp in param_slots[lid]:
            submod._parameters[pn] = cp
        for submod, bn, cb in buf_slots[lid]:
            submod._buffers[bn] = cb

    originals: list[tuple[Any, Any]] = []
    try:
        for lid, layer in enumerate(layers_mod):
            orig_fwd = layer.forward
            originals.append((layer, orig_fwd))

            def _make_wrapped(_lid: int = lid, _of: Any = orig_fwd) -> Callable[..., Any]:
                def _body(*a: Any, **kw: Any) -> Any:
                    import torch.nn.utils.parametrize as P

                    if offload_frozen_layers:
                        _load(_lid)
                    try:
                        with P.cached():
                            return _of(*a, **kw)
                    finally:
                        if offload_frozen_layers:
                            _offload(_lid)

                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    if not use_grad_checkpointing or not torch.is_grad_enabled():
                        return _body(*args, **kwargs)
                    return checkpoint(_body, *args, use_reentrant=False, **kwargs)

                return _wrapped

            layer.forward = _make_wrapped()
        yield
    finally:
        for layer, orig_fwd in originals:
            layer.forward = orig_fwd
        if offload_frozen_layers:
            for lid in range(len(param_slots)):
                _offload(lid)
        _maybe_empty_cuda_cache(device)


def bind_compressed_dense_linears(
    student_model: Any, ckpt_dir: pathlib.Path, *, device: Any, max_layers: int | None = None,
    dequant_fn: DequantFn | None = None, compute_dtype: Any = None,
) -> dict[str, Any]:
    """Bind dense `.trellis` projections from `ckpt_dir` into `UTQCompressedLinear` modules (no `setattr`)."""
    from safetensors import safe_open

    layer_pfx, layers_mod = _find_decoder_layers(student_model)
    n_use = len(layers_mod) if max_layers is None else min(len(layers_mod), int(max_layers))
    bound: dict[str, Any] = {}
    for lid in range(n_use):
        sp = ckpt_dir / f"model-utq-L{lid:03d}.safetensors"
        if not sp.is_file():
            continue
        hdr, _, _ = read_safetensors_header(sp)
        meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
        cb_map = json.loads(meta.get("codebook_map_json", "{}"))
        su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
        orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
        def_cb = int(meta["codebook_id"]) if "codebook_id" in meta else 0
        marker, lmod = f".layers.{lid}.", layers_mod[lid]
        with safe_open(str(sp), framework="pt", device="cpu") as fh:
            keys = set(fh.keys())
            for k in sorted(keys):
                if not k.endswith(".trellis") or marker not in (pfx := k.removesuffix(".trellis")):
                    continue
                rel = pfx.split(marker, 1)[1]
                parts, parent, ok = rel.split("."), lmod, True
                for pt in parts[:-1]:
                    if pt not in parent._modules:
                        ok = False
                        break
                    parent = parent._modules[pt]
                if not ok or parts[-1] not in parent._modules:
                    continue
                child = parent._modules[parts[-1]]
                su_k = f"{pfx}.signs" if f"{pfx}.signs" in keys else str(su_aliases.get(pfx, ""))
                if not hasattr(child, "weight") or getattr(child.weight, "ndim", 0) != 2 or su_k not in keys:
                    continue
                osh = orig_shapes.get(pfx)
                orig_2d = (int(osh[0]), int(osh[1])) if osh else (int(child.weight.shape[0]), int(child.weight.shape[1]))
                mod = UTQCompressedLinear(
                    fh.get_tensor(f"{pfx}.trellis"), fh.get_tensor(f"{pfx}.scales"), fh.get_tensor(su_k),
                    int(cb_map.get(pfx, def_cb)), orig_2d, bias=getattr(child, "bias", None),
                    dequant_fn=dequant_fn, compute_dtype=compute_dtype, device=device,
                )
                parent._modules[parts[-1]] = mod
                bound[f"{layer_pfx}.{lid}.{rel}"] = mod.log_scale_mult
    return bound


__all__ = [
    "CachedTopKLogits", "NonFiniteTrainingError", "_materialize_frozen_buffer_on_device",
    "_materialize_frozen_param_on_device", "bind_compressed_dense_linears", "cache_teacher_topk_logits",
    "compute_cached_topk_kl_loss", "compute_exact_kl_loss", "extract_logits",
    "forward_model_logits", "move_non_layer_modules", "stage2_layer_runtime",
]
