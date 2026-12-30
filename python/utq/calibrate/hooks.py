# SPDX-License-Identifier: Apache-2.0
"""Forward-hook wave FP32->FP64 Hessian capture for dense, routed MoE, and untied `lm_head` modules."""
from __future__ import annotations

import sys
import time
from typing import Any, Callable

from .._core.env import env_int
from .discovery import (
    _MoeLayerSpec,
    is_looped,
    _apply_moe_activation_torch,
    _iter_layer_linear_groups,
    _iter_layer_non_moe_linear_groups,
)
from .hessians import LmHeadHessianAccumulator


_MOE_RUNTIME_RESERVE_MIB = 6 * 1024


def _resolve_model_input_device(model: Any, fallback_device: Any) -> Any:
    """Return the device holding input embeddings (supports multi-GPU `device_map='auto'`)."""
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
            w = getattr(emb, "weight", None)
            dev = getattr(w, "device", None)
            if dev is not None and getattr(dev, "type", "") != "meta":
                return dev
        except Exception:
            pass
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        try:
            p0 = next(iter(params_fn()))
            dev = getattr(p0, "device", None)
            if dev is not None and getattr(dev, "type", "") != "meta":
                return dev
        except StopIteration:
            pass
    return fallback_device


def _select_moe_accum_device(
    layer_mod: Any,
    mspec: _MoeLayerSpec,
    free_vram_by_dev: dict[int, int],
    *,
    gpus: list[int] | None = None,
    reserve_bytes: int = _MOE_RUNTIME_RESERVE_MIB << 20,
) -> Any:
    """Keep FP64 MoE Hessian accumulators on CUDA when VRAM headroom allows; otherwise fall back to CPU."""
    import torch

    dev: Any = torch.device("cpu")
    params_fn = getattr(layer_mod, "parameters", None)
    if callable(params_fn):
        try:
            dev = next(iter(params_fn())).device
        except StopIteration:
            dev = torch.device("cpu")
    if getattr(dev, "type", "") != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    gid = int(dev.index if dev.index is not None else torch.cuda.current_device())
    need_b = (
        int(mspec.num_experts)
        * (int(mspec.hidden_dim) * int(mspec.hidden_dim) + int(mspec.intermediate_dim) * int(mspec.intermediate_dim))
        * 8
        + int(mspec.num_experts) * 8
    )
    candidates = list(gpus) if gpus else [gid]
    if gid in candidates:
        candidates.remove(gid)
        candidates.insert(0, gid)
    for candidate in candidates:
        if candidate not in free_vram_by_dev:
            # The ledger is shared across this wave. Never spend the runtime reserve.
            torch.cuda.empty_cache()
            free_vram_by_dev[candidate] = int(torch.cuda.mem_get_info(candidate)[0])
        if free_vram_by_dev[candidate] >= need_b + reserve_bytes:
            free_vram_by_dev[candidate] -= need_b
            return torch.device("cuda", candidate)
    return torch.device("cpu")


def _accumulate_gram(target: Any, activations: Any) -> None:
    """Form borrowed Grams on the owning device. Keep the original CPU fallback arithmetic."""
    import torch

    if target.device.type == "cuda" and activations.device != target.device:
        activations = activations.to(device=target.device)
    x = activations.float()
    gram = torch.matmul(x.T, x)
    target.add_(gram.to(device=target.device).to(dtype=torch.float64))


def finalize_moe_wave_hessians(
    moe_H_gu: dict[int, Any],
    moe_H_dn: dict[int, Any],
    moe_hits: dict[int, Any],
) -> None:
    """Stage any GPU-resident MoE FP64 Hessian accumulators to CPU once at wave end."""
    for lid in list(moe_H_gu.keys()):
        if getattr(moe_H_gu[lid].device, "type", "cpu") != "cpu":
            moe_H_gu[lid] = moe_H_gu[lid].cpu()
    for lid in list(moe_H_dn.keys()):
        if getattr(moe_H_dn[lid].device, "type", "cpu") != "cpu":
            moe_H_dn[lid] = moe_H_dn[lid].cpu()
    for lid in list(moe_hits.keys()):
        if moe_hits[lid].sum().item() <= 0:
            raise ValueError(f"Layer {lid}: no routed expert hooks fired during calibration")
        if getattr(moe_hits[lid].device, "type", "cpu") != "cpu":
            moe_hits[lid] = moe_hits[lid].cpu()


def register_wave_hessian_hooks(
    *,
    layers_mod: Any,
    layer_pfx: str,
    wave: list[int],
    use_moe_on_layer: dict[int, bool],
    moe_specs: dict[int, _MoeLayerSpec],
    moe_act_mode: int,
    moe_swiglu_limit: float,
    moe_linear_beta: float,
    use_dense_on_layer: dict[int, bool] | None = None,
    exclude_proj: tuple[str, ...] = (),
    lm_head_mod: Any | None = None,
    lm_head_acc: LmHeadHessianAccumulator | None = None,
    capture_hybrid_dense: bool = False,
    gpus: list[int] | None = None,
    moe_flush_docs: int = 1,
    moe_flush_max_bytes: int = 0,
    moe_flush_callbacks: list[Callable[[], None]] | None = None,
) -> tuple[
    list[Any],
    dict[tuple[int, str], Any],
    dict[tuple[int, str], int],
    dict[int, Any],
    dict[int, Any],
    dict[int, Any],
    dict[int, list[tuple[str, str, str, Any]]],
]:
    """Attach FP32->FP64 Gram forward hooks to every layer in `wave` (and optional `lm_head`)."""
    import torch

    H_gpu: dict[tuple[int, str], Any] = {}
    from .coverage import CaptureCounts
    H_cnt = CaptureCounts()
    moe_H_gu: dict[int, Any] = {}
    moe_H_dn: dict[int, Any] = {}
    moe_hits: dict[int, Any] = {}
    hooks: list[Any] = []

    def make_hook(li: int, hkey: str):
        def _hook(_mod: Any, inp: Any, _out: Any) -> None:
            x = inp[0].detach().reshape(-1, int(inp[0].shape[-1]))
            if int(x.shape[0]) == 0:
                return
            xf = x.float()
            gram = torch.matmul(xf.T, xf)
            is_mps = getattr(getattr(gram, "device", None), "type", "") == "mps"
            gram_f64 = gram.to(device="cpu").to(dtype=torch.float64) if is_mps else gram.to(torch.float64)
            key = (li, hkey)
            if key not in H_gpu:
                H_gpu[key] = gram_f64
                H_cnt[key] = int(x.shape[0])
            else:
                H_gpu[key].add_(gram_f64)
                H_cnt[key] += int(x.shape[0])

        return _hook

    def make_moe_expert_hook(li: int, e_idx: int, is_down: bool):
        def _hook(_mod: Any, inp: Any, _out: Any) -> None:
            x = inp[0].detach().reshape(-1, int(inp[0].shape[-1]))
            if int(x.shape[0]) == 0:
                return
            target_buf = moe_H_dn[li] if is_down else moe_H_gu[li]
            _accumulate_gram(target_buf[e_idx], x)
            if not is_down:
                moe_hits[li][e_idx] += float(x.shape[0])

        return _hook

    def make_moe_stacked_hook(li: int, spec: _MoeLayerSpec):
        buf: list[tuple[Any, Any, tuple[int | None, int | None]]] = []
        buffered_bytes = 0

        def versions(x_in: Any, top_idx: Any) -> tuple[int | None, int | None]:
            return getattr(x_in, "_version", None), getattr(top_idx, "_version", None)

        def accumulate(x_cat: Any, top_idx: Any) -> None:
            flat_e = top_idx.reshape(-1).to(dtype=torch.int64)
            valid = (flat_e >= 0) & (flat_e < spec.num_experts)
            e_clamped = torch.where(valid, flat_e, torch.full_like(flat_e, spec.num_experts))
            order = torch.argsort(e_clamped, stable=True)
            tok_sorted = order // int(top_idx.shape[-1])
            counts_src = e_clamped.cpu() if getattr(e_clamped.device, "type", "") == "mps" else e_clamped
            counts = torch.bincount(counts_src, minlength=spec.num_experts + 1)[: spec.num_experts].cpu().tolist()
            if not any(counts):
                return

            gu_obj = getattr(spec.experts_mod, "gate_up_proj")
            gu_w = getattr(gu_obj, "weight", gu_obj).detach()
            off = 0
            for e_i, cnt in enumerate(counts):
                if cnt <= 0:
                    continue
                idx_e = tok_sorted[off : off + cnt]
                x_e = x_cat.index_select(0, idx_e).float()
                off += cnt
                _accumulate_gram(moe_H_gu[li][e_i], x_e)
                moe_hits[li][e_i] += float(cnt)
                gu_e = gu_w[e_i].to(device=x_e.device, dtype=torch.float32)
                gu_out = torch.matmul(x_e, gu_e.T)
                g_e = gu_out[:, : spec.intermediate_dim]
                u_e = gu_out[:, spec.intermediate_dim :]
                act_e = _apply_moe_activation_torch(g_e, u_e, moe_act_mode, moe_swiglu_limit, moe_linear_beta)
                _accumulate_gram(moe_H_dn[li][e_i], act_e)

        def flush() -> None:
            nonlocal buffered_bytes
            if not buf:
                return
            try:
                for x_in, top_idx, saved in buf:
                    if versions(x_in, top_idx) != saved:
                        raise RuntimeError(
                            f"Stacked MoE hook on {spec.experts_pfx!r} detected in-place input mutation before flush; "
                            "set UTQ_MOE_HESSIAN_FLUSH_DOCS=1"
                        )
                if len(buf) == 1:
                    accumulate(*buf[0][:2])
                else:
                    xs, indices, _ = zip(*buf)
                    accumulate(torch.cat(xs, dim=0), torch.cat(indices, dim=0))
            finally:
                buf.clear()
                buffered_bytes = 0

        if moe_flush_callbacks is not None:
            moe_flush_callbacks.append(flush)

        def _hook(_mod: Any, inp: Any, kwargs: Any = None, _out: Any = None) -> None:
            nonlocal buffered_bytes
            kw = kwargs if isinstance(kwargs, dict) else {}
            x_raw = inp[0] if len(inp) >= 1 else kw.get("hidden_states")
            top_raw = (
                inp[1]
                if len(inp) >= 2
                else (
                    kw.get("top_k_index")
                    if kw.get("top_k_index") is not None
                    else (
                        kw.get("selected_experts")
                        if kw.get("selected_experts") is not None
                        else kw.get("topk_ids")
                    )
                )
            )
            if x_raw is None or top_raw is None:
                raise RuntimeError(
                    f"Stacked MoE hook on {spec.experts_pfx!r} did not receive required "
                    "(hidden_states, top_k_index) arguments; cannot silently skip Hessian capture"
                )
            if top_raw.is_floating_point() or top_raw.dtype == torch.bool:
                raise ValueError(
                    f"Stacked MoE hook on {spec.experts_pfx!r} expected integer routing indices, "
                    f"got dtype={top_raw.dtype} (check expert module forward argument order)"
                )
            x_in = x_raw.detach().reshape(-1, spec.hidden_dim)
            top_idx = top_raw.detach().reshape(-1, int(top_raw.shape[-1]))
            if int(x_in.shape[0]) != int(top_idx.shape[0]):
                raise ValueError(
                    f"Stacked MoE hook on {spec.experts_pfx!r} token/routing row mismatch: "
                    f"hidden_states has {int(x_in.shape[0])} rows vs top_k_index {int(top_idx.shape[0])} rows"
                )
            if int(x_in.shape[0]) == 0:
                return
            if moe_flush_docs <= 1:
                accumulate(x_in, top_idx)
                return
            # Inference tensors do not track in-place changes.
            if torch.is_inference(x_in) or torch.is_inference(top_idx):
                flush()
                accumulate(x_in, top_idx)
                return
            buf.append((x_in, top_idx, versions(x_in, top_idx)))
            buffered_bytes += x_in.numel() * x_in.element_size() + top_idx.numel() * top_idx.element_size()
            if len(buf) >= moe_flush_docs or (moe_flush_max_bytes > 0 and buffered_bytes >= moe_flush_max_bytes):
                flush()

        return _hook

    wave_linears: dict[int, list[tuple[str, str, str, Any]]] = {}
    free_vram_by_dev: dict[int, int] = {}
    for lid in wave:
        want_moe = bool(use_moe_on_layer[lid])
        want_dense = bool(use_dense_on_layer[lid]) if use_dense_on_layer is not None else (not want_moe)
        if want_moe:
            mspec = moe_specs[lid]
            acc_dev = _select_moe_accum_device(layers_mod[lid], mspec, free_vram_by_dev, gpus=gpus)
            moe_H_gu[lid] = torch.zeros(
                (mspec.num_experts, mspec.hidden_dim, mspec.hidden_dim), dtype=torch.float64, device=acc_dev
            )
            moe_H_dn[lid] = torch.zeros(
                (mspec.num_experts, mspec.intermediate_dim, mspec.intermediate_dim), dtype=torch.float64, device=acc_dev
            )
            moe_hits[lid] = torch.zeros((mspec.num_experts,), dtype=torch.float64, device="cpu")
            if mspec.layout == "stacked":
                stk_hook = make_moe_stacked_hook(lid, mspec)
                try:
                    hooks.append(mspec.experts_mod.register_forward_hook(stk_hook, with_kwargs=True))
                except TypeError:
                    hooks.append(
                        mspec.experts_mod.register_forward_hook(lambda m, i, o, _fn=stk_hook: _fn(m, i, None, o))
                    )
            else:
                g_name, _, d_name = mspec.proj_names
                for e_i in range(mspec.num_experts):
                    emod = mspec.experts_mod[e_i]
                    # At least one routed expert must execute each member of the shared group.
                    for name in mspec.proj_names:
                        hooks.append(H_cnt.observe(f"{mspec.experts_pfx}.{name}", getattr(emod, name)))
                    hooks.append(getattr(emod, g_name).register_forward_hook(make_moe_expert_hook(lid, e_i, False)))
                    hooks.append(getattr(emod, d_name).register_forward_hook(make_moe_expert_hook(lid, e_i, True)))
        if want_dense:
            l_specs = _iter_layer_linear_groups(
                layers_mod[lid], f"{layer_pfx}.{lid}",
                allow_moe=lid in moe_specs, allow_empty=want_moe, exclude_proj=exclude_proj,
            )
            if not l_specs and not want_moe:
                raise ValueError(f"Layer {lid} ({layer_pfx}.{lid}) yielded zero calibratable linear groups.")
            if l_specs:
                wave_linears[lid] = l_specs
                seen_hk: set[str] = set()
                for _pfx, hkey, _sug, mod in l_specs:
                    if hkey not in seen_hk:
                        seen_hk.add(hkey)
                        hooks.append(mod.register_forward_hook(make_hook(lid, hkey)))
        elif want_moe and capture_hybrid_dense:
            l_specs = _iter_layer_non_moe_linear_groups(
                layers_mod[lid], f"{layer_pfx}.{lid}", allow_moe_layer=True
            )
            wave_linears[lid] = l_specs
            seen_hk_h: set[str] = set()
            for _pfx, hkey, _sug, mod in l_specs:
                if hkey not in seen_hk_h:
                    seen_hk_h.add(hkey)
                    hooks.append(mod.register_forward_hook(make_hook(lid, hkey)))

    if moe_flush_docs > 1 and moe_flush_max_bytes > 0 and free_vram_by_dev:
        # Freeze the limit after reserving all FP64 accumulators. Leave space for concatenation and expert scratch.
        spare = min(free_vram_by_dev.values()) - (_MOE_RUNTIME_RESERVE_MIB << 20)
        moe_flush_max_bytes = min(moe_flush_max_bytes, max(1, spare // (4 * len(moe_H_gu))))

    for groups in wave_linears.values():
        for name, _, _, mod in groups:
            hooks.append(H_cnt.observe(name, mod))

    if lm_head_mod is not None and lm_head_acc is not None:
        def _lm_hook(_mod: Any, inp: Any, out: Any) -> None:
            lm_head_acc.update(inp[0], logits=out)

        hooks.append(lm_head_mod.register_forward_hook(_lm_hook))

    return hooks, H_gpu, H_cnt, moe_H_gu, moe_H_dn, moe_hits, wave_linears


def finalize_dense_wave_hessians(
    H_gpu: dict[tuple[int, str], Any],
    H_cnt: dict[tuple[int, str], int],
) -> dict[tuple[int, str], Any]:
    """Normalize accumulated dense FP64 Gram matrices by token count and stage to CPU."""
    from .coverage import CaptureCounts
    if isinstance(H_cnt, CaptureCounts):
        H_cnt.check()
    H_cpu: dict[tuple[int, str], Any] = {}
    for k in list(H_gpu.keys()):
        cnt = int(H_cnt.pop(k))
        if cnt <= 0:
            raise RuntimeError(
                f"Calibration hook for layer/group {k} recorded 0 tokens; refusing to stamp used_hessian=true."
            )
        H_cpu[k] = (H_gpu.pop(k) / float(cnt)).cpu()
    return H_cpu


class _WaveComplete(Exception):
    """Internal control flow after the final requested decoder hook."""


def _stop_forward(*_args: Any) -> None:
    raise _WaveComplete


def capture_wave_hessians(
    *,
    model: Any,
    layers_mod: Any,
    layer_pfx: str,
    wave: list[int],
    use_moe_on_layer: dict[int, bool],
    moe_specs: dict[int, _MoeLayerSpec],
    moe_act_mode: int,
    moe_swiglu_limit: float,
    moe_linear_beta: float,
    cal_docs: list[Any],
    stage_moe_to_cpu: bool = True,
    early_stop_after_layer: int | None = None,
    device: Any,
    use_dense_on_layer: dict[int, bool] | None = None,
    exclude_proj: tuple[str, ...] = (),
    lm_head_mod: Any | None = None,
    lm_head_acc: LmHeadHessianAccumulator | None = None,
    capture_hybrid_dense: bool = False,
    gpus: list[int] | None = None,
    progress: Any | None = None,
) -> tuple[
    dict[tuple[int, str], Any],
    dict[int, Any],
    dict[int, Any],
    dict[int, Any],
    dict[int, list[tuple[str, str, str, Any]]],
]:
    """Register hooks on `wave` (and optional `lm_head`), run calibration docs, and stage FP64 Hessians to CPU."""
    import torch

    if early_stop_after_layer is not None:
        if not wave or early_stop_after_layer < max(wave) or lm_head_acc is not None:
            raise ValueError("Early stop would skip requested calibration hooks")
    t_w = time.time()
    if progress is not None and wave:
        progress.mark_layers(wave, "active")
    flush_callbacks: list[Callable[[], None]] = []
    flush_docs, flush_bytes = 1, 0
    n_moe = sum(bool(use_moe_on_layer[lid]) for lid in wave)
    if n_moe and len(cal_docs) > 1 and not is_looped(getattr(model, "config", None)):
        budget = (env_int("UTQ_MOE_HESSIAN_FLUSH_MIB", 512, min_value=0) or 0) << 20
        docs = env_int("UTQ_MOE_HESSIAN_FLUSH_DOCS", 32, min_value=1) or 1
        if budget and docs > 1:
            if getattr(device, "type", "") == "mps" and hasattr(torch.mps, "recommended_max_memory"):
                spare = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
                budget = min(budget, max(0, spare // 4))
            flush_bytes = budget // n_moe
            if flush_bytes:
                flush_docs = docs
    hooks, H_gpu, H_cnt, moe_H_gu, moe_H_dn, moe_hits, wave_linears = register_wave_hessian_hooks(
        layers_mod=layers_mod,
        layer_pfx=layer_pfx,
        wave=wave,
        use_moe_on_layer=use_moe_on_layer,
        moe_specs=moe_specs,
        moe_act_mode=moe_act_mode,
        moe_swiglu_limit=moe_swiglu_limit,
        moe_linear_beta=moe_linear_beta,
        use_dense_on_layer=use_dense_on_layer,
        exclude_proj=exclude_proj,
        lm_head_mod=lm_head_mod,
        lm_head_acc=lm_head_acc,
        capture_hybrid_dense=capture_hybrid_dense, gpus=gpus,
        moe_flush_docs=flush_docs,
        moe_flush_max_bytes=flush_bytes,
        moe_flush_callbacks=flush_callbacks,
    )
    try:
        input_device = _resolve_model_input_device(model, device)
        if early_stop_after_layer is not None and hasattr(layers_mod[early_stop_after_layer], "register_forward_hook"):
            hooks.append(layers_mod[early_stop_after_layer].register_forward_hook(_stop_forward))
        with torch.no_grad():
            for doc in cal_docs:
                try:
                    model(input_ids=doc.to(input_device), use_cache=False)
                except _WaveComplete:
                    pass
            for flush in flush_callbacks:
                flush()
    finally:
        for hk in hooks:
            hk.remove()

    dt_cal = time.time() - t_w
    vram_msg = ""
    dev_type = getattr(device, "type", "")
    if dev_type == "cuda" and torch.cuda.is_available():
        vram_msg = f" (VRAM={torch.cuda.memory_allocated(device)/1024**3:.1f} GiB)"
    elif dev_type == "mps":
        cur_mem = getattr(getattr(torch, "mps", None), "current_allocated_memory", None)
        if callable(cur_mem):
            vram_msg = f" (MPS={cur_mem()/1024**3:.1f} GiB)"
    lm_msg = " + lm_head" if (lm_head_mod is not None and lm_head_acc is not None) else ""
    wave_msg = (
        f"utq: wave {wave}: captured {len(H_gpu)} dense + {len(moe_H_gu)} MoE{lm_msg} "
        f"FP64 Hessians in {dt_cal:.1f}s{vram_msg} -> staging to CPU"
    )
    if progress is not None:
        if getattr(progress, "live", False):
            stg_k = "capture" if "capture" in getattr(progress, "_stages", {}) else "calibrate"
            progress.update_stage(stg_k, detail=f"wave {wave[0]}..{wave[-1]} ({dt_cal:.1f}s)")
        else:
            progress.log(wave_msg)
    else:
        print(wave_msg, file=sys.stderr, flush=True)
    H_cpu = finalize_dense_wave_hessians(H_gpu, H_cnt)
    if stage_moe_to_cpu:
        finalize_moe_wave_hessians(moe_H_gu, moe_H_dn, moe_hits)
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev_type == "mps":
        empty_fn = getattr(getattr(torch, "mps", None), "empty_cache", None)
        if callable(empty_fn):
            empty_fn()
    return H_cpu, moe_H_gu, moe_H_dn, moe_hits, wave_linears
