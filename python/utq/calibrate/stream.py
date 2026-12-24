# SPDX-License-Identifier: Apache-2.0
"""CPU-offloaded layer-by-layer streaming calibration (`--stream-layers`) via real-backbone Catcher."""
from __future__ import annotations

import gc
import inspect
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

from .discovery import _MoeLayerSpec
from .hessians import LmHeadHessianAccumulator
from .hooks import (
    _resolve_model_input_device,
    finalize_dense_wave_hessians,
    finalize_moe_wave_hessians,
    register_wave_hessian_hooks,
)

_NORM_NAMES: tuple[str, ...] = ("norm", "final_layernorm", "ln_f", "norm_f", "hyper_connection_mixer")


def _extract_cpu_only_suffixes(model: Any) -> tuple[str, ...]:
    """Return dotted module suffixes that must remain CPU-resident (e.g. Qwen4 PLE N-gram tables)."""
    raw = getattr(model, "_no_placement_params", None) or ()
    suffixes: list[str] = []
    for item in raw:
        s = str(item).strip()
        if not s:
            continue
        for leaf in (".weight", ".bias"):
            if s.endswith(leaf):
                s = s[: -len(leaf)]
                break
        if s and s not in suffixes:
            suffixes.append(s)
    return tuple(suffixes)


def _path_matches_suffix(path: str, suffixes: tuple[str, ...]) -> bool:
    return any(path == suf or path.endswith(f".{suf}") for suf in suffixes)


def _subtree_has_cpu_only(mod: Any, prefix: str, suffixes: tuple[str, ...]) -> bool:
    if not suffixes or not callable(getattr(mod, "named_modules", None)):
        return False
    for rel, _sub in mod.named_modules():
        full = f"{prefix}.{rel}" if (prefix and rel) else (rel or prefix)
        if full and _path_matches_suffix(full, suffixes):
            return True
    return False


def _move_module_respecting_cpu_only(mod: Any, target: Any, cpu_only_suffixes: tuple[str, ...], prefix: str = "") -> None:
    """Move `mod` to `target` while keeping any `_no_placement_params` submodule pinned on CPU."""
    if not cpu_only_suffixes or str(target) == "cpu" or not _subtree_has_cpu_only(mod, prefix, cpu_only_suffixes):
        _move_optional_module(mod, target)
        return
    for name, p in mod.named_parameters(recurse=False):
        full = f"{prefix}.{name}" if prefix else name
        if not _path_matches_suffix(full, cpu_only_suffixes):
            p.data = p.data.to(target)
    for name, buf in mod.named_buffers(recurse=False):
        full = f"{prefix}.{name}" if prefix else name
        if buf is not None and not _path_matches_suffix(full, cpu_only_suffixes):
            buf.data = buf.data.to(target)
    for cname, child in mod.named_children():
        cpath = f"{prefix}.{cname}" if prefix else cname
        if _path_matches_suffix(cpath, cpu_only_suffixes):
            continue
        _move_module_respecting_cpu_only(child, target, cpu_only_suffixes, prefix=cpath)


class _CatchStop(Exception):
    """Internal control-flow sentinel raised right after capturing the final needed layer's inputs."""


class _ReturnStyleMismatch(Exception):
    """Internal sentinel raised when an unannotated layer expects the opposite tuple/tensor return style."""

    def __init__(self, want_tuple: bool) -> None:
        super().__init__("decoder layer return style mismatch")
        self.want_tuple = want_tuple


@dataclass(frozen=True)
class _TensorRef:
    """Lightweight handle into a per-document deduplicated CPU tensor pool."""

    tid: int


@dataclass(frozen=True)
class _CapturedLayerCall:
    """Captured non-hidden-state positional and keyword arguments for one decoder layer."""

    is_kwarg: bool
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


@dataclass
class _CapturedDocState:
    """Per-document initial hidden state, deduplicated CPU tensor pool, and per-layer call specs."""

    hidden_states_cpu: Any
    tensor_pool: dict[int, Any]
    layer_calls: dict[int, _CapturedLayerCall]


def _is_tensor_like(obj: Any) -> bool:
    return hasattr(obj, "detach") and hasattr(obj, "shape") and hasattr(obj, "to")


def _freeze_arg(obj: Any, pool: dict[int, Any], keepalive: list[Any]) -> Any:
    if _is_tensor_like(obj):
        tid = id(obj)
        if tid not in pool:
            # Pin original tensor for the duration of this doc's forward pass so CPython
            # cannot free a per-layer temporary and reuse its id() on a later layer.
            keepalive.append(obj)
            pool[tid] = obj.detach().cpu()
        return _TensorRef(tid)
    if isinstance(obj, tuple):
        return tuple(_freeze_arg(v, pool, keepalive) for v in obj)
    if isinstance(obj, list):
        return [_freeze_arg(v, pool, keepalive) for v in obj]
    if isinstance(obj, dict):
        return {k: _freeze_arg(v, pool, keepalive) for k, v in obj.items()}
    return obj


def _rehydrate_arg(obj: Any, pool: dict[int, Any], device: Any, dev_cache: dict[int, Any]) -> Any:
    if isinstance(obj, _TensorRef):
        if obj.tid not in dev_cache:
            dev_cache[obj.tid] = pool[obj.tid].to(device)
        return dev_cache[obj.tid]
    if isinstance(obj, tuple):
        return tuple(_rehydrate_arg(v, pool, device, dev_cache) for v in obj)
    if isinstance(obj, list):
        return [_rehydrate_arg(v, pool, device, dev_cache) for v in obj]
    if isinstance(obj, dict):
        return {k: _rehydrate_arg(v, pool, device, dev_cache) for k, v in obj.items()}
    return obj


def _resolve_backbone_for_prefix(model: Any, layer_pfx: str) -> Any:
    if layer_pfx == "layers":
        return model
    parent_chain = layer_pfx.rsplit(".", 1)[0]
    cur = model
    for part in parent_chain.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            raise RuntimeError(f"--stream-layers: could not resolve backbone container for prefix {layer_pfx!r}")
    return cur


def _find_final_norm(model: Any, layer_pfx: str, *, required: bool) -> Any | None:
    backbone = _resolve_backbone_for_prefix(model, layer_pfx)
    for name in _NORM_NAMES:
        cand = getattr(backbone, name, None)
        if cand is not None:
            return cand
    if required:
        raise RuntimeError(
            f"--stream-layers: could not locate final normalization module on backbone ({layer_pfx}) "
            "needed for exact hessian_lm_head.pt capture; omit --stream-layers or use --gpus."
        )
    return None


def _infer_layer_returns_tuple(layer: Any) -> bool:
    fwd = getattr(layer, "forward", None)
    if not callable(fwd):
        return True
    try:
        ret = inspect.signature(fwd).return_annotation
    except (TypeError, ValueError):
        return True
    if ret is inspect.Parameter.empty:
        return True
    ret_s = str(ret).lower()
    if "tuple" in ret_s:
        return True
    if "tensor" in ret_s:
        return False
    return True


def _make_layer_catcher(orig_layer: Any, callback: Callable[..., Any]) -> Any:
    import torch

    nn_mod = getattr(torch, "nn", None)
    base_cls = getattr(nn_mod, "Module", None) if nn_mod is not None else None
    if isinstance(base_cls, type):

        class _TorchLayerCatcher(base_cls):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self._orig_layer_ref = (orig_layer,)
                self._callback = callback

            def __getattr__(self, name: str) -> Any:
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return getattr(object.__getattribute__(self, "_orig_layer_ref")[0], name)

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                return self._callback(*args, **kwargs)

        return _TorchLayerCatcher()

    class _PlainLayerCatcher:
        def __init__(self) -> None:
            self._orig_layer_ref = (orig_layer,)
            self._callback = callback

        def __getattr__(self, name: str) -> Any:
            return getattr(object.__getattribute__(self, "_orig_layer_ref")[0], name)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._callback(*args, **kwargs)

    return _PlainLayerCatcher()


def _capture_backbone_inputs(
    *,
    model: Any,
    layers_mod: Any,
    layer_pfx: str,
    max_stream_lid: int,
    cal_docs: list[Any],
) -> list[_CapturedDocState]:
    """Run the real model backbone with lightweight Catcher layers to record exact per-layer inputs."""
    import torch

    orig_layers = [layers_mod[lid] for lid in range(max_stream_lid + 1)]
    returns_tuple = _infer_layer_returns_tuple(orig_layers[0])
    input_device = _resolve_model_input_device(model, torch.device("cpu"))

    state: dict[str, Any] = {
        "returns_tuple": returns_tuple,
        "h0": None,
        "pool": {},
        "keepalive": [],
        "calls": {},
    }

    def _make_cb(lid: int) -> Callable[..., Any]:
        def _on_call(*args: Any, **kwargs: Any) -> Any:
            if len(args) >= 1:
                h_in, is_kwarg = args[0], False
                extra_args, extra_kwargs = args[1:], dict(kwargs)
            elif "hidden_states" in kwargs:
                h_in, is_kwarg = kwargs["hidden_states"], True
                extra_args = ()
                extra_kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
            else:
                raise RuntimeError(
                    f"--stream-layers: decoder layer {layer_pfx}.{lid} did not receive hidden_states; "
                    "omit --stream-layers or use --gpus for this architecture."
                )

            if lid > 0:
                if isinstance(h_in, tuple):
                    raise _ReturnStyleMismatch(want_tuple=False)
                h0_ref = state["h0"]
                if _is_tensor_like(h_in) and h0_ref is not None and len(h_in.shape) == len(h0_ref.shape) - 1:
                    raise _ReturnStyleMismatch(want_tuple=True)

            if not _is_tensor_like(h_in):
                raise RuntimeError(
                    f"--stream-layers: decoder layer {layer_pfx}.{lid} expected tensor hidden_states, "
                    f"got {type(h_in).__name__}; omit --stream-layers or use --gpus for this architecture."
                )

            if lid == 0:
                state["h0"] = h_in.detach().cpu()

            pool = state["pool"]
            keepalive = state["keepalive"]
            state["calls"][lid] = _CapturedLayerCall(
                is_kwarg=is_kwarg,
                args=_freeze_arg(extra_args, pool, keepalive),
                kwargs=_freeze_arg(extra_kwargs, pool, keepalive),
            )
            if lid >= max_stream_lid:
                raise _CatchStop()
            return (h_in,) if state["returns_tuple"] else h_in

        return _on_call

    captured_docs: list[_CapturedDocState] = []
    try:
        for lid in range(max_stream_lid + 1):
            layers_mod[lid] = _make_layer_catcher(orig_layers[lid], _make_cb(lid))

        with torch.no_grad():
            for doc in cal_docs:
                for attempt in range(2):
                    state["h0"] = None
                    state["pool"] = {}
                    state["keepalive"] = []
                    state["calls"] = {}
                    try:
                        _ = model(input_ids=doc.to(input_device), use_cache=False)
                    except _CatchStop:
                        break
                    except _ReturnStyleMismatch as mis:
                        if attempt == 0:
                            state["returns_tuple"] = mis.want_tuple
                            continue
                        raise RuntimeError(
                            f"--stream-layers: incompatible decoder layer return convention on {layer_pfx}; "
                            "omit --stream-layers or use --gpus for this architecture."
                        ) from mis
                    break

                if state["h0"] is None:
                    raise RuntimeError(
                        f"--stream-layers: model forward never reached {layer_pfx}.0 with a tensor hidden_states; "
                        "omit --stream-layers or use --gpus for this architecture."
                    )
                missing = [lid for lid in range(max_stream_lid + 1) if lid not in state["calls"]]
                if missing:
                    raise RuntimeError(
                        f"--stream-layers: model forward skipped decoder layer(s) {missing[:8]} during capture; "
                        "omit --stream-layers or use --gpus for this architecture."
                    )
                captured_docs.append(
                    _CapturedDocState(
                        hidden_states_cpu=state["h0"],
                        tensor_pool=state["pool"],
                        layer_calls=state["calls"],
                    )
                )
                state["keepalive"] = []
    finally:
        state["keepalive"] = []
        for lid, orig in enumerate(orig_layers):
            layers_mod[lid] = orig

    return captured_docs


def _maybe_empty_cuda_cache(device: Any) -> None:
    import torch

    dev_type = getattr(device, "type", "")
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev_type == "mps":
        mps_mod = getattr(torch, "mps", None)
        empty_fn = getattr(mps_mod, "empty_cache", None)
        if callable(empty_fn):
            empty_fn()


def _move_optional_module(mod: Any | None, target: Any) -> None:
    if mod is not None and callable(getattr(mod, "to", None)):
        mod.to(target)


def stream_calibrate_layers(
    *,
    model: Any,
    layers_mod: Any,
    layer_pfx: str,
    capture_layer_ids: list[int],
    layers_per_wave: int,
    use_moe_on_layer: dict[int, bool],
    moe_specs: dict[int, _MoeLayerSpec],
    moe_act_mode: int,
    moe_swiglu_limit: float,
    moe_linear_beta: float,
    cal_docs: list[Any],
    device: Any,
    lm_head_acc: LmHeadHessianAccumulator | None,
    lm_head_mod: Any | None = None,
    use_dense_on_layer: dict[int, bool] | None = None,
    exclude_proj: tuple[str, ...] = (),
    on_wave_captured: Callable[
        [
            list[int],
            dict[tuple[int, str], Any],
            dict[int, Any],
            dict[int, Any],
            dict[int, Any],
            dict[int, list[tuple[str, str, str, Any]]],
        ],
        None,
    ],
    progress: Any | None = None,
) -> None:
    """Capture exact backbone inputs via Catcher, stream decoder waves on GPU, and evict after each wave."""
    import torch

    n_total = len(layers_mod)
    capture_set = set(capture_layer_ids)
    if not capture_set and lm_head_acc is None:
        return
    max_stream_lid = (n_total - 1) if lm_head_acc is not None else max(capture_set)
    final_norm = _find_final_norm(model, layer_pfx, required=(lm_head_acc is not None))
    cpu_only_suffixes = _extract_cpu_only_suffixes(model)

    captured_docs = _capture_backbone_inputs(
        model=model,
        layers_mod=layers_mod,
        layer_pfx=layer_pfx,
        max_stream_lid=max_stream_lid,
        cal_docs=cal_docs,
    )

    try:
        all_stream_lids = list(range(max_stream_lid + 1))
        for w0 in range(0, len(all_stream_lids), layers_per_wave):
            wave_all = all_stream_lids[w0 : w0 + layers_per_wave]
            wave_capture = [lid for lid in wave_all if lid in capture_set]
            if progress is not None and wave_capture:
                progress.mark_layers(wave_capture, "active")
            t_w = time.time()
            hooks: list[Any] = []
            try:
                for lid in wave_all:
                    _move_module_respecting_cpu_only(layers_mod[lid], device, cpu_only_suffixes)
                if wave_capture:
                    hooks, H_gpu, H_cnt, moe_H_gu, moe_H_dn, moe_hits, wave_linears = register_wave_hessian_hooks(
                        layers_mod=layers_mod,
                        layer_pfx=layer_pfx,
                        wave=wave_capture,
                        use_moe_on_layer=use_moe_on_layer,
                        moe_specs=moe_specs,
                        moe_act_mode=moe_act_mode,
                        moe_swiglu_limit=moe_swiglu_limit,
                        moe_linear_beta=moe_linear_beta,
                        use_dense_on_layer=use_dense_on_layer,
                        exclude_proj=exclude_proj,
                    )
                else:
                    H_gpu, H_cnt, moe_H_gu, moe_H_dn, moe_hits, wave_linears = {}, {}, {}, {}, {}, {}

                with torch.no_grad():
                    for doc_cap in captured_docs:
                        dev_cache: dict[int, Any] = {}
                        h = doc_cap.hidden_states_cpu.to(device)
                        for lid in wave_all:
                            call = doc_cap.layer_calls.pop(lid)
                            re_args = _rehydrate_arg(call.args, doc_cap.tensor_pool, device, dev_cache)
                            re_kwargs = _rehydrate_arg(call.kwargs, doc_cap.tensor_pool, device, dev_cache)
                            if call.is_kwarg:
                                out = layers_mod[lid](hidden_states=h, **re_kwargs)
                            else:
                                out = layers_mod[lid](h, *re_args, **re_kwargs)
                            h = out[0] if isinstance(out, tuple) else out
                        doc_cap.hidden_states_cpu = h.detach().cpu()
                        dev_cache.clear()
                        del h
            finally:
                for hk in hooks:
                    hk.remove()
                for lid in wave_all:
                    _move_optional_module(layers_mod[lid], "cpu")
                _maybe_empty_cuda_cache(device)

            if wave_capture:
                H_cpu = finalize_dense_wave_hessians(H_gpu, H_cnt)
                finalize_moe_wave_hessians(moe_H_gu, moe_H_dn, moe_hits)
                _maybe_empty_cuda_cache(device)
                dt_w = time.time() - t_w
                wave_msg = (
                    f"utq: stream wave {wave_capture}: captured {len(H_cpu)} dense + "
                    f"{len(moe_H_gu)} MoE FP64 Hessians in {dt_w:.1f}s (layers evicted to CPU)"
                )
                if progress is not None:
                    if getattr(progress, "live", False):
                        stg_k = "capture" if "capture" in getattr(progress, "_stages", {}) else "calibrate"
                        progress.update_stage(stg_k, detail=f"stream {wave_capture[0]}..{wave_capture[-1]} ({dt_w:.1f}s)")
                    else:
                        progress.log(wave_msg)
                else:
                    print(wave_msg, file=sys.stderr, flush=True)
                on_wave_captured(wave_capture, H_cpu, moe_H_gu, moe_H_dn, moe_hits, wave_linears)
                H_cpu.clear()
                moe_H_gu.clear()
                moe_H_dn.clear()
                moe_hits.clear()
            gc.collect()
            _maybe_empty_cuda_cache(device)

        if lm_head_acc is not None:
            want_fisher = bool(getattr(lm_head_acc, "capture_fisher", False)) and lm_head_mod is not None
            _move_optional_module(final_norm, device)
            if want_fisher:
                _move_optional_module(lm_head_mod, device)
            try:
                with torch.no_grad():
                    for doc_cap in captured_docs:
                        h_dev = doc_cap.hidden_states_cpu.to(device)
                        h_norm = final_norm(h_dev) if final_norm is not None else h_dev
                        lm_head_acc.update(h_norm)
                        if want_fisher and lm_head_mod is not None:
                            h_2d = h_norm.reshape(-1, int(h_norm.shape[-1]))
                            for i0 in range(0, int(h_2d.shape[0]), 256):
                                lg_blk = lm_head_mod(h_2d[i0 : i0 + 256])
                                lm_head_acc.update_logits(lg_blk, chunk_tokens=256)
                                del lg_blk
                        del h_dev, h_norm
            finally:
                if want_fisher:
                    _move_optional_module(lm_head_mod, "cpu")
                _move_optional_module(final_norm, "cpu")
                _maybe_empty_cuda_cache(device)
    finally:
        captured_docs.clear()
        gc.collect()
        _maybe_empty_cuda_cache(device)


__all__ = [
    "stream_calibrate_layers",
]
