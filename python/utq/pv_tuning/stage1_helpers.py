# SPDX-License-Identifier: Apache-2.0
"""Stage-1 projection discovery, layer forward/micro-batching helpers, and student stream propagation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._row_scale import _attach_row_scale_parametrization, wrap_linear_output_row_scale
from ._seq_compat import discover_sequential_layer_targets
from .compressed_ops import is_compressed_linear


@dataclass
class TrackedProjection:
    """Internal handle binding an output-scaled or parametrized quantized weight for PV tuning."""

    target_name: str
    full_prefix: str
    module: Any
    attr: str
    pmod: Any
    role: str
    expert_idx: int | None = None
    num_experts: int = 0
    inter_dim: int = 0
    is_shared_expert: bool = False


def extract_hidden_tensor(out: Any) -> Any:
    import torch

    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]):
        return out[0]
    raise TypeError(f"Unsupported decoder layer output type: {type(out).__name__}")


def find_layer_router(layer_mod: Any) -> tuple[str, Any] | None:
    for parent_attr in ("mlp", "ffn", "block_sparse_moe"):
        parent = getattr(layer_mod, parent_attr, None)
        for r_attr in (("gate", "router") if parent is not None else ()):
            rmod = getattr(parent, r_attr, None)
            if rmod is not None and callable(getattr(rmod, "register_forward_hook", None)):
                return f"{parent_attr}.{r_attr}", rmod
    return None


def extract_router_logits(out: Any) -> Any | None:
    import torch

    if torch.is_tensor(out) and out.is_floating_point() and out.ndim >= 2:
        return out
    if isinstance(out, (tuple, list)) and out:
        first = out[0]
        if torch.is_tensor(first) and first.is_floating_point() and first.ndim >= 2:
            return first
    return None


def discover_norm_and_router_params(
    layer_mod: Any, *, optimize_norms: bool, optimize_router: bool
) -> dict[str, Any]:
    """Return `{rel_param_name: nn.Parameter}` for RMSNorm/norm weights and MoE router weights."""
    out: dict[str, Any] = {}
    router_info = find_layer_router(layer_mod)
    router_pfx = f"{router_info[0]}." if router_info is not None else None
    for pname, param in layer_mod.named_parameters():
        if ".parametrizations." in pname or pname.endswith((".scale_mult", ".log_scale_mult")):
            continue
        low = pname.lower()
        is_norm = ("norm" in low) and (param.ndim == 1)
        is_router = (
            (router_pfx is not None and pname.startswith(router_pfx))
            or ".shared_expert_gate." in f".{low}"
        )
        if optimize_norms and is_norm:
            out[pname] = param
        elif optimize_router and is_router:
            out[pname] = param
    return out


def call_layer_with_doc(
    layer_mod: Any,
    hidden_cpu: Any,
    *,
    layer_call: Any | None,
    tensor_pool: Mapping[int, Any] | None,
    device: Any,
) -> Any:
    """Execute `layer_mod` on one hidden-state tensor with optional captured HF call args/kwargs."""
    import torch
    import torch.nn.utils.parametrize as P

    h = hidden_cpu.to(device=device)
    if layer_call is None:
        with P.cached():
            return layer_mod(h)

    from ..calibrate.stream import _rehydrate_arg

    dev_cache: dict[int, Any] = {}
    pool = dict(tensor_pool or {})
    re_args = _rehydrate_arg(layer_call.args, pool, device, dev_cache)
    re_kwargs = dict(_rehydrate_arg(layer_call.kwargs, pool, device, dev_cache))
    for k_clean, val in (("use_cache", False), ("past_key_value", None), ("past_key_values", None)):
        if k_clean in re_kwargs:
            re_kwargs[k_clean] = val
    with P.cached():
        out = (
            layer_mod(hidden_states=h, **re_kwargs)
            if getattr(layer_call, "is_kwarg", False)
            else layer_mod(h, *re_args, **re_kwargs)
        )
    if not torch.is_tensor(extract_hidden_tensor(out)):
        raise TypeError("Decoder layer returned non-tensor hidden states")
    return out


def _tensor_sig(t: Any, h_b: int) -> tuple[Any, ...] | None:
    if t is None or getattr(t, "ndim", 0) < 2:
        return None
    tb = int(t.shape[0])
    if tb == h_b:
        return ("tb", str(t.dtype), tuple(int(d) for d in t.shape[1:]))
    return ("t1", str(t.dtype), tuple(int(d) for d in t.shape)) if tb == 1 else None


def _call_batch_signature(doc: Any, layer_idx: int, *, hidden_attr: str = "quant_hidden_cpu") -> tuple[Any, ...]:
    """Return a hashable structural signature describing whether `doc`'s layer call can be batched."""
    from ..calibrate.stream import _TensorRef

    lc = doc.layer_calls.get(layer_idx)
    if lc is None or (not getattr(lc, "args", ()) and not getattr(lc, "kwargs", {})):
        return ("plain",)
    if getattr(lc, "args", ()):
        return ("unbatchable", id(doc))
    h_b, pool = int(getattr(doc, hidden_attr).shape[0]), doc.tensor_pool or {}
    parts: list[Any] = [bool(getattr(lc, "is_kwarg", False))]
    for k, v in sorted(lc.kwargs.items()):
        if k in ("use_cache", "past_key_value", "past_key_values") or (k == "cache" and v is None):
            parts.append((k, "norm"))
        elif k == "cache":
            return ("unbatchable", id(doc))
        elif isinstance(v, _TensorRef) and (ts := _tensor_sig(pool.get(v.tid), h_b)) is not None:
            parts.append((k, ts))
        elif isinstance(v, tuple) and v and all(isinstance(x, _TensorRef) for x in v):
            tsigs = tuple(_tensor_sig(pool.get(x.tid), h_b) for x in v)
            if any(s is None for s in tsigs):
                return ("unbatchable", id(doc))
            parts.append((k, "tup", tsigs))
        elif v is None or isinstance(v, (bool, int, float, str)):
            parts.append((k, "s", type(v).__name__, v))
        else:
            return ("unbatchable", id(doc))
    return ("kw", tuple(parts))


def _can_collate_calls(docs: Sequence[Any], idxs: Sequence[int], layer_idx: int, *, hidden_attr: str = "quant_hidden_cpu") -> bool:
    sig0 = _call_batch_signature(docs[idxs[0]], layer_idx, hidden_attr=hidden_attr)
    return sig0[0] != "unbatchable" and all(_call_batch_signature(docs[i], layer_idx, hidden_attr=hidden_attr) == sig0 for i in idxs[1:])


def _collate_tensor_refs(tensors: Sequence[Any], b_sizes: Sequence[int], *, prefer_shared: bool, device: Any) -> Any | None:
    import torch

    t0 = tensors[0]
    if any(t.dtype != t0.dtype or tuple(t.shape[1:]) != tuple(t0.shape[1:]) for t in tensors[1:]):
        return None
    all_one_eq = all(int(t.shape[0]) == 1 for t in tensors) and all(torch.equal(t, t0) for t in tensors[1:])
    if prefer_shared and all_one_eq:
        return t0.to(device=device)
    if all(int(t.shape[0]) == b for t, b in zip(tensors, b_sizes)):
        return torch.cat(list(tensors), dim=0).to(device=device)
    return t0.to(device=device) if all_one_eq else None


def collate_layer_call(
    docs: Sequence[Any], idxs: Sequence[int], layer_idx: int, device: Any, *, hidden_attr: str = "quant_hidden_cpu"
) -> tuple[bool, dict[str, Any]] | None:
    """Collate compatible captured layer-call kwargs across `idxs`, or return `None` to fall back."""
    from ..calibrate.stream import _TensorRef

    if not _can_collate_calls(docs, idxs, layer_idx, hidden_attr=hidden_attr):
        return None
    lcs = [docs[i].layer_calls.get(layer_idx) for i in idxs]
    if all(lc is None or (not getattr(lc, "args", ()) and not getattr(lc, "kwargs", {})) for lc in lcs):
        return False, {}
    b_sizes = [int(getattr(docs[i], hidden_attr).shape[0]) for i in idxs]
    out_kw: dict[str, Any] = {}
    for k in sorted(lcs[0].kwargs.keys()):
        rvs = [lc.kwargs[k] for lc in lcs]
        if k == "use_cache":
            out_kw[k] = False
        elif k in ("past_key_value", "past_key_values", "cache"):
            out_kw[k] = None
        elif isinstance(rvs[0], _TensorRef):
            col = _collate_tensor_refs([docs[i].tensor_pool[rv.tid] for i, rv in zip(idxs, rvs)], b_sizes, prefer_shared=False, device=device)
            if col is None:
                return None
            out_kw[k] = col
        elif isinstance(rvs[0], tuple):
            elems = [
                _collate_tensor_refs([docs[i].tensor_pool[rv[p].tid] for i, rv in zip(idxs, rvs)], b_sizes, prefer_shared=True, device=device)
                for p in range(len(rvs[0]))
            ]
            if any(e is None for e in elems):
                return None
            out_kw[k] = tuple(elems)
        elif any(rv != rvs[0] for rv in rvs[1:]):
            return None
        else:
            out_kw[k] = rvs[0]
    return bool(getattr(lcs[0], "is_kwarg", False)), out_kw


def can_micro_batch_docs(
    docs: Sequence[Any], idxs: Sequence[int], layer_idx: int, *, hidden_attr: str = "quant_hidden_cpu"
) -> bool:
    """Return True if all docs in `idxs` have identical trailing shape and collatable layer kwargs."""
    if len(idxs) <= 1 or (ref_h := getattr(docs[idxs[0]], hidden_attr)).ndim < 2:
        return False
    if any(tuple(getattr(docs[i], hidden_attr).shape[1:]) != tuple(ref_h.shape[1:]) for i in idxs[1:]):
        return False
    return _can_collate_calls(docs, idxs, layer_idx, hidden_attr=hidden_attr)


def group_batchable_chunks(
    docs: Sequence[Any], indices: Sequence[int], layer_idx: int, mb_size: int, *, hidden_attr: str = "quant_hidden_cpu"
) -> list[list[int]]:
    """Bucket `indices` by trailing shape and layer-call signature, preserving first-seen bucket order."""
    step, buckets = max(1, int(mb_size)), {}
    for i in indices:
        h = getattr(docs[i], hidden_attr)
        key = (tuple(int(d) for d in h.shape[1:]), _call_batch_signature(docs[i], layer_idx, hidden_attr=hidden_attr))
        buckets.setdefault(key, []).append(i)
    return [grp[pos : pos + step] for grp in buckets.values() for pos in range(0, len(grp), step)]


def compute_routing_kl(student_logits: Any, teacher_logits: Any) -> Any:
    import torch.nn.functional as F

    s_2d = student_logits.float().reshape(-1, student_logits.shape[-1])
    t_2d = teacher_logits.float().reshape(-1, teacher_logits.shape[-1])
    if s_2d.shape != t_2d.shape:
        raise ValueError(f"Router logits shape mismatch: student={tuple(s_2d.shape)} vs teacher={tuple(t_2d.shape)}")
    return F.kl_div(F.log_softmax(s_2d, dim=-1), F.log_softmax(t_2d, dim=-1), reduction="batchmean", log_target=True)


def prefix_in_allowed(prefix: str, allowed_prefixes: set[str]) -> bool:
    if prefix in allowed_prefixes:
        return True
    if prefix.startswith("model.language_model."):
        return ("model." + prefix[len("model.language_model.") :]) in allowed_prefixes
    if prefix.startswith("model."):
        return ("model.language_model." + prefix[len("model.") :]) in allowed_prefixes
    return False


def discover_stage1_projections(
    layer_mod: Any,
    layer_pfx: str,
    device: Any,
    *,
    allowed_prefixes: set[str] | None = None,
) -> tuple[Any, list[TrackedProjection]]:
    """Attach output-side `RowScaledLinear` to 2D linears and row-scale parametrization to 3D MoE params."""
    targets = discover_sequential_layer_targets(layer_mod, layer_pfx, sign_seed_mode="preserve")
    tracked: list[TrackedProjection] = []
    seen_rel: set[str] = set()

    for lt in (
        *targets.attn_in_linears,
        *targets.attn_out_linears,
        *targets.mlp_in_linears,
        *targets.mlp_out_linears,
    ):
        if allowed_prefixes is not None and not prefix_in_allowed(lt.full_prefix, allowed_prefixes):
            continue
        if lt.rel_name in seen_rel or is_compressed_linear(lt.module):
            continue
        seen_rel.add(lt.rel_name)
        wrapped = wrap_linear_output_row_scale(layer_mod, lt.rel_name, device=device, use_log_scale=False)
        is_shared = "shared_expert" in lt.rel_name
        tracked.append(
            TrackedProjection(
                lt.rel_name, lt.full_prefix, wrapped, "weight", wrapped,
                "shared_expert" if is_shared else "dense", is_shared_expert=is_shared,
            )
        )

    mspec = targets.moe_spec
    if mspec is not None:
        rel_exp_base = mspec.experts_pfx[len(layer_pfx) + 1 :]
        if mspec.layout == "stacked":
            gu_ok = allowed_prefixes is None or (
                prefix_in_allowed(f"{mspec.experts_pfx}.{mspec.proj_names[0]}", allowed_prefixes)
                or prefix_in_allowed(f"{mspec.experts_pfx}.{mspec.proj_names[1]}", allowed_prefixes)
            )
            dn_ok = allowed_prefixes is None or prefix_in_allowed(
                f"{mspec.experts_pfx}.{mspec.proj_names[2]}", allowed_prefixes
            )
            if gu_ok:
                gu_pmod = _attach_row_scale_parametrization(mspec.experts_mod, "gate_up_proj", device=device)
                tracked.append(
                    TrackedProjection(
                        f"{rel_exp_base}.gate_up_proj", f"{mspec.experts_pfx}.gate_up_proj",
                        mspec.experts_mod, "gate_up_proj", gu_pmod, "moe_stacked_gu",
                        num_experts=mspec.num_experts, inter_dim=mspec.intermediate_dim,
                    )
                )
            if dn_ok:
                dn_pmod = _attach_row_scale_parametrization(mspec.experts_mod, "down_proj", device=device)
                tracked.append(
                    TrackedProjection(
                        f"{rel_exp_base}.down_proj", f"{mspec.experts_pfx}.down_proj",
                        mspec.experts_mod, "down_proj", dn_pmod, "moe_stacked_down",
                        num_experts=mspec.num_experts, inter_dim=mspec.intermediate_dim,
                    )
                )
        else:
            for e_idx in range(mspec.num_experts):
                for p_i, pname in enumerate(mspec.proj_names):
                    full_ep = f"{mspec.experts_pfx}.{e_idx}.{pname}"
                    if allowed_prefixes is not None and not prefix_in_allowed(full_ep, allowed_prefixes):
                        continue
                    rel_e = f"{rel_exp_base}.{e_idx}.{pname}"
                    wrapped_e = wrap_linear_output_row_scale(layer_mod, rel_e, device=device, use_log_scale=False)
                    tracked.append(
                        TrackedProjection(
                            rel_e, full_ep, wrapped_e, "weight", wrapped_e,
                            ("moe_gate", "moe_up", "moe_down")[p_i],
                            expert_idx=e_idx, num_experts=mspec.num_experts, inter_dim=mspec.intermediate_dim,
                        )
                    )
    return targets, tracked


def apply_stage1_updates_to_weight_map(
    init_w: Mapping[str, Any], lres: Any, full_pfx: str
) -> dict[str, Any]:
    """Propagate accepted discrete payloads, then scale multipliers and aux updates for stream advance."""
    import torch

    sw_updated = dict(init_w)
    cloned_3d: set[str] = set()
    for disp_k, disp_res in lres.discrete_payloads.items():
        w_q = getattr(disp_res, "w_quant", None)
        if w_q is None:
            continue
        if disp_k.endswith("]") and "[" in disp_k:
            sub_pfx, idx_s = disp_k[:-1].rsplit("[", 1)
            try:
                e_idx = int(idx_s)
            except ValueError:
                continue
            for ck in (sub_pfx, sub_pfx[len(full_pfx) + 1 :] if sub_pfx.startswith(full_pfx + ".") else sub_pfx):
                if ck in sw_updated:
                    w_arr = sw_updated[ck]
                    if ck not in cloned_3d:
                        w_arr = w_arr.clone()
                        sw_updated[ck] = w_arr
                        cloned_3d.add(ck)
                    w_arr[e_idx] = w_q.to(device=w_arr.device, dtype=w_arr.dtype)
                    break
        else:
            for ck in (disp_k, disp_k[len(full_pfx) + 1 :] if disp_k.startswith(full_pfx + ".") else disp_k):
                if ck in sw_updated:
                    w0 = sw_updated[ck]
                    sw_updated[ck] = w_q.to(device=w0.device, dtype=w0.dtype)
                    break
    for pfx_k, sc_m in lres.scale_multipliers.items():
        for ck in (pfx_k, pfx_k[len(full_pfx) + 1 :] if pfx_k.startswith(full_pfx + ".") else pfx_k):
            if ck in sw_updated:
                w0 = sw_updated[ck]
                sw_updated[ck] = (w0.float() * sc_m.to(device=w0.device, dtype=torch.float32).unsqueeze(-1)).to(dtype=w0.dtype)
                break
    for aux_k, aux_t in lres.aux_param_updates.items():
        sw_updated[aux_k] = aux_t
    return sw_updated


def lookup_proj_meta(proj_meta: Mapping[str, Mapping[str, Any]], prefix: str) -> Mapping[str, Any]:
    if prefix in proj_meta:
        return proj_meta[prefix]
    if prefix.startswith("model.language_model."):
        alt = "model." + prefix[len("model.language_model.") :]
        if alt in proj_meta:
            return proj_meta[alt]
    elif prefix.startswith("model."):
        alt = "model.language_model." + prefix[len("model.") :]
        if alt in proj_meta:
            return proj_meta[alt]
    return {}


def split_train_val_indices(n_docs: int, val_fraction: float) -> tuple[list[int], list[int]]:
    if n_docs < 2:
        raise ValueError(f"Stage-1 block PV requires at least 2 calibration docs, got {n_docs}")
    n_val = max(1, min(n_docs - 1, int(round(n_docs * val_fraction))))
    return list(range(0, n_docs - n_val)), list(range(n_docs - n_val, n_docs))


def chunk_indices(indices: Sequence[int], mb_size: int) -> list[list[int]]:
    step = max(1, int(mb_size))
    return [list(indices[i : i + step]) for i in range(0, len(indices), step)]


def _split_router_batch(rl: Any, b_sizes: Sequence[int], tok_sizes: Sequence[int]) -> list[Any] | None:
    if rl is None:
        return None
    if int(rl.shape[0]) == sum(b_sizes):
        sizes = b_sizes
    elif rl.ndim == 2 and int(rl.shape[0]) == sum(tok_sizes):
        sizes = tok_sizes
    else:
        return None
    out, off = [], 0
    for s in sizes:
        out.append(rl[off : off + s].contiguous())
        off += s
    return out


def _run_collated_layer(layer_mod: Any, h_cat: Any, is_kw: bool, kw: dict[str, Any], device: Any) -> Any:
    import torch.nn.utils.parametrize as P

    h = h_cat.to(device=device)
    with P.cached():
        return layer_mod(hidden_states=h, **kw) if is_kw else layer_mod(h, **kw)


def capture_teacher_targets(
    t_layer: Any, docs: Sequence[Any], layer_idx: int, dev: Any, *, batch_size: int = 1
) -> tuple[list[Any], list[Any | None]]:
    import torch

    t_ri, cap_r = find_layer_router(t_layer), []
    t_out: list[Any] = [None] * len(docs)
    t_rl: list[Any | None] = [None] * len(docs)
    hook = t_ri[1].register_forward_hook(lambda _m, _i, o: cap_r.append(rl.detach().float().cpu()) if (rl := extract_router_logits(o)) is not None else None) if t_ri else None

    def _one(idx: int) -> None:
        cap_r.clear()
        d = docs[idx]
        y = extract_hidden_tensor(call_layer_with_doc(t_layer, d.clean_hidden_cpu, layer_call=d.layer_calls.get(layer_idx), tensor_pool=d.tensor_pool, device=dev)).detach().cpu()
        if not bool(torch.isfinite(y).all().item()):
            raise ValueError(f"Non-finite teacher output on layer {layer_idx}")
        t_out[idx], t_rl[idx] = y, (cap_r[-1] if cap_r else None)

    try:
        with torch.no_grad():
            chunks = group_batchable_chunks(docs, list(range(len(docs))), layer_idx, batch_size, hidden_attr="clean_hidden_cpu") if int(batch_size) > 1 else [[i] for i in range(len(docs))]
            for ch in chunks:
                col = collate_layer_call(docs, ch, layer_idx, dev, hidden_attr="clean_hidden_cpu") if len(ch) > 1 else None
                if col is None:
                    for i in ch:
                        _one(i)
                    continue
                cap_r.clear()
                b_sz = [int(docs[i].clean_hidden_cpu.shape[0]) for i in ch]
                t_sz = [int(docs[i].clean_hidden_cpu.shape[0]) * int(docs[i].clean_hidden_cpu.shape[1]) for i in ch]
                y_c = extract_hidden_tensor(_run_collated_layer(t_layer, torch.cat([docs[i].clean_hidden_cpu for i in ch], dim=0), col[0], col[1], dev)).detach().cpu()
                if not bool(torch.isfinite(y_c).all().item()):
                    raise ValueError(f"Non-finite teacher output on layer {layer_idx}")
                rl_p = _split_router_batch(cap_r[-1], b_sz, t_sz) if cap_r else None
                if cap_r and rl_p is None:
                    for i in ch:
                        _one(i)
                    continue
                off = 0
                for p, (i, b) in enumerate(zip(ch, b_sz)):
                    t_out[i], t_rl[i] = y_c[off : off + b].contiguous(), (rl_p[p] if rl_p is not None else None)
                    off += b
    finally:
        if hook is not None:
            hook.remove()
    return t_out, t_rl


def _set_doc_hidden(doc: Any, attr: str, val: Any) -> None:
    if attr == "clean_hidden_cpu":
        doc.clean_hidden_cpu = val
    elif attr == "quant_hidden_cpu":
        doc.quant_hidden_cpu = val
    else:
        raise ValueError(f"Unsupported stream attribute: {attr!r}")


def advance_layer_stream(
    layer_mod: Any, docs: Sequence[Any], layer_idx: int, dev: Any, *, attr: str, batch_size: int = 1, pop_call: bool = False
) -> None:
    """Propagate `docs` hidden states through `layer_mod` (batched when kwargs are compatible)."""
    import torch

    with torch.no_grad():
        chunks = group_batchable_chunks(docs, list(range(len(docs))), layer_idx, batch_size, hidden_attr=attr) if int(batch_size) > 1 else [[i] for i in range(len(docs))]
        for ch in chunks:
            col = collate_layer_call(docs, ch, layer_idx, dev, hidden_attr=attr) if len(ch) > 1 else None
            if col is None:
                for i in ch:
                    d = docs[i]
                    _set_doc_hidden(d, attr, extract_hidden_tensor(call_layer_with_doc(layer_mod, getattr(d, attr), layer_call=d.layer_calls.get(layer_idx), tensor_pool=d.tensor_pool, device=dev)).detach().cpu())
                    if pop_call:
                        d.layer_calls.pop(layer_idx, None)
                continue
            b_sz = [int(getattr(docs[i], attr).shape[0]) for i in ch]
            y_c = extract_hidden_tensor(_run_collated_layer(layer_mod, torch.cat([getattr(docs[i], attr) for i in ch], dim=0), col[0], col[1], dev)).detach().cpu()
            off = 0
            for i, b in zip(ch, b_sz):
                _set_doc_hidden(docs[i], attr, y_c[off : off + b].contiguous())
                if pop_call:
                    docs[i].layer_calls.pop(layer_idx, None)
                off += b


def eval_layer_subset(
    *, layer_mod: Any, layer_idx: int, docs: Sequence[Any], indices: Sequence[int],
    teacher_outputs_cpu: Sequence[Any], teacher_router_logits_cpu: Sequence[Any | None],
    s_router_info: tuple[str, Any] | None, routing_kl_weight: float, device: Any,
    with_grad: bool = False, prepared_chunk: Any | None = None,
) -> tuple[Any, float]:
    """Evaluate layer MSE + optional routing KL over `indices` (GPU-cached/micro-batched when compatible)."""
    import torch
    import torch.nn.functional as F

    s_router_buf: list[Any] = []
    s_hook = (
        s_router_info[1].register_forward_hook(
            lambda _m, _i, o: s_router_buf.append(rl) if (rl := extract_router_logits(o)) is not None else None
        ) if s_router_info is not None else None
    )
    try:
        with (torch.enable_grad() if with_grad else torch.no_grad()):
            if prepared_chunk is not None:
                s_router_buf.clear()
                y_s = extract_hidden_tensor(_run_collated_layer(layer_mod, prepared_chunk.h_dev, prepared_chunk.is_kw, prepared_chunk.kw_dev, device)).float()
                loss_t, rkl_val = F.mse_loss(y_s, prepared_chunk.y_t_dev.float()), 0.0
                if s_router_buf and prepared_chunk.t_rl_dev is not None:
                    if routing_kl_weight > 0.0:
                        rkl_t = compute_routing_kl(s_router_buf[-1], prepared_chunk.t_rl_dev)
                        loss_t, rkl_val = loss_t + float(routing_kl_weight) * rkl_t, float(rkl_t.detach().item())
                    else:
                        with torch.no_grad():
                            rkl_val = float(compute_routing_kl(s_router_buf[-1], prepared_chunk.t_rl_dev).item())
                return loss_t, rkl_val
            col = collate_layer_call(docs, indices, layer_idx, device) if can_micro_batch_docs(docs, indices, layer_idx) else None
            if col is not None:
                s_router_buf.clear()
                h_cat = torch.cat([docs[i].quant_hidden_cpu for i in indices], dim=0)
                y_t_cat = torch.cat([teacher_outputs_cpu[i] for i in indices], dim=0).to(device=device, dtype=torch.float32)
                y_s = extract_hidden_tensor(_run_collated_layer(layer_mod, h_cat, col[0], col[1], device)).float()
                loss_t, rkl_val = F.mse_loss(y_s, y_t_cat), 0.0
                t_rls = [teacher_router_logits_cpu[i] for i in indices]
                if s_router_buf and all(r is not None for r in t_rls):
                    t_rl_cat = torch.cat(t_rls, dim=0).to(device=device)
                    if routing_kl_weight > 0.0:
                        rkl_t = compute_routing_kl(s_router_buf[-1], t_rl_cat)
                        loss_t = loss_t + float(routing_kl_weight) * rkl_t
                        rkl_val = float(rkl_t.detach().item())
                    else:
                        with torch.no_grad():
                            rkl_val = float(compute_routing_kl(s_router_buf[-1], t_rl_cat).item())
                return loss_t, rkl_val

            total_loss: Any = None
            rkl_sum, rkl_cnt = 0.0, 0
            for idx in indices:
                s_router_buf.clear()
                doc = docs[idx]
                out = call_layer_with_doc(layer_mod, doc.quant_hidden_cpu, layer_call=doc.layer_calls.get(layer_idx), tensor_pool=doc.tensor_pool, device=device)
                loss_i = F.mse_loss(extract_hidden_tensor(out).float(), teacher_outputs_cpu[idx].to(device=device, dtype=torch.float32))
                t_rl = teacher_router_logits_cpu[idx]
                if t_rl is not None and s_router_buf:
                    if routing_kl_weight > 0.0:
                        rkl_t = compute_routing_kl(s_router_buf[-1], t_rl.to(device=device))
                        loss_i = loss_i + float(routing_kl_weight) * rkl_t
                        rkl_sum += float(rkl_t.detach().item())
                    else:
                        with torch.no_grad():
                            rkl_sum += float(compute_routing_kl(s_router_buf[-1], t_rl.to(device=device)).item())
                    rkl_cnt += 1
                total_loss = loss_i if total_loss is None else (total_loss + loss_i)
            return total_loss / float(len(indices)), (rkl_sum / float(rkl_cnt)) if rkl_cnt > 0 else 0.0
    finally:
        if s_hook is not None:
            s_hook.remove()


__all__ = [
    "TrackedProjection", "advance_layer_stream", "apply_stage1_updates_to_weight_map",
    "call_layer_with_doc", "can_micro_batch_docs", "capture_teacher_targets", "chunk_indices",
    "collate_layer_call", "compute_routing_kl", "discover_norm_and_router_params",
    "discover_stage1_projections", "eval_layer_subset", "extract_hidden_tensor",
    "extract_router_logits", "find_layer_router", "group_batchable_chunks",
    "lookup_proj_meta", "prefix_in_allowed", "split_train_val_indices",
]
