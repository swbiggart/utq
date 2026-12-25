# SPDX-License-Identifier: Apache-2.0
"""Ordered intra-layer target discovery, detached input capture hooks, and strict MoE router capture."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from utq.calibrate.discovery import (
    _MoeLayerSpec,
    _discover_layer_moe_spec,
    _iter_layer_linear_groups,
    is_protected_hybrid_module,
)
from .accumulators import (
    DenseDualGramAccumulator,
    MoeDualGramAccumulator,
    compute_routing_diagnostics,
    select_dual_moe_accum_device,
)
from .config import resolve_sign_group_tag
from .gram_free import (
    accumulate_gram_free_linear_scales,
    accumulate_gram_free_moe_scales,
    accumulate_gram_free_post_act_up_scales,
    compute_weight_row_norm2,
    group_student_moe_tokens,
)

_EXCLUDED_TRELLIS_REL: frozenset[str] = frozenset({"linear_attn.out_proj"})
_ATTN_OUT_HKEYS: frozenset[str] = frozenset({"self_attn.o_proj", "self_attn.q_b_proj", "self_attn.kv_b_proj"})
_MLP_OUT_HKEYS: frozenset[str] = frozenset({
    "mlp.down",
    "mlp.shared_expert.down",
    "mlp.shared_experts.down",
    "ffn.shared_expert.down",
    "ffn.shared_experts.down",
})
_MLP_IN_HKEYS: frozenset[str] = frozenset({
    "mlp.gate_up",
    "mlp.shared_expert.gate_up",
    "mlp.shared_experts.gate_up",
    "ffn.shared_expert.gate_up",
    "ffn.shared_experts.gate_up",
})


@dataclass(frozen=True)
class SequentialLinearTarget:
    """One linear projection target discovered for sequential QEP / scale-refit."""

    full_prefix: str
    rel_name: str
    hessian_key: str
    sign_group: str
    stage: int  # 0 = upstream (attn_in/mlp_in), 1 = downstream (attn_out/mlp_out)
    module: Any
    subblock: str = "attn_in"  # attn_in | attn_out | mlp_in | mlp_out


@dataclass(frozen=True)
class LayerSequentialTargets:
    """Ordered intra-layer targets with `linear_attn.out_proj` and HC aux projections excluded."""

    attn_in_linears: tuple[SequentialLinearTarget, ...]
    attn_out_linears: tuple[SequentialLinearTarget, ...]
    mlp_in_linears: tuple[SequentialLinearTarget, ...]
    mlp_out_linears: tuple[SequentialLinearTarget, ...]
    moe_spec: _MoeLayerSpec | None

    @property
    def stage0_linears(self) -> tuple[SequentialLinearTarget, ...]:
        return (*self.attn_in_linears, *self.mlp_in_linears)

    @property
    def stage1_linears(self) -> tuple[SequentialLinearTarget, ...]:
        return (*self.attn_out_linears, *self.mlp_out_linears)


@dataclass(frozen=True)
class CapturedMoeDoc:
    """Per-doc pre-expert hidden states and router assignments captured from one MoE layer pass."""

    hidden_2d: Any
    top_k_idx: Any
    top_k_weights: Any | None = None


def is_excluded_trellis_projection(rel_name: str) -> bool:
    """Return True if a layer-relative projection must be excluded from trellis quantization."""
    norm = str(rel_name).strip()
    return norm in _EXCLUDED_TRELLIS_REL or norm.endswith(".linear_attn.out_proj") or is_protected_hybrid_module(norm)


def _classify_subblock(hkey: str, rel: str) -> tuple[str, int]:
    if hkey in _ATTN_OUT_HKEYS:
        return "attn_out", 1
    if hkey in _MLP_OUT_HKEYS:
        return "mlp_out", 1
    if hkey in _MLP_IN_HKEYS or rel.startswith(("mlp.", "ffn.")):
        return "mlp_in", 0
    return "attn_in", 0


def discover_sequential_layer_targets(
    layer_mod: Any,
    layer_pfx: str,
    *,
    sign_seed_mode: str = "pipeline",
    exclude_proj: tuple[str, ...] = (),
) -> LayerSequentialTargets:
    """Discover ordered intra-layer dense/hybrid subblocks and optional MoE spec for one decoder layer."""
    mspec = _discover_layer_moe_spec(layer_mod, layer_pfx)
    raw_excl = tuple(dict.fromkeys((*exclude_proj, "linear_attn.out_proj")))
    raw_linears = _iter_layer_linear_groups(
        layer_mod, layer_pfx, allow_moe=(mspec is not None), allow_empty=(mspec is not None), exclude_proj=raw_excl
    )
    pfx_dot = f"{layer_pfx}."
    buckets: dict[str, list[SequentialLinearTarget]] = {
        "attn_in": [],
        "attn_out": [],
        "mlp_in": [],
        "mlp_out": [],
    }
    for full_pfx, hkey, _orig_su, mod in raw_linears:
        rel = full_pfx[len(pfx_dot) :] if full_pfx.startswith(pfx_dot) else full_pfx
        if is_excluded_trellis_projection(rel):
            continue
        subblock, stage = _classify_subblock(hkey, rel)
        sg = resolve_sign_group_tag(rel, sign_seed_mode=sign_seed_mode)
        buckets[subblock].append(SequentialLinearTarget(full_pfx, rel, hkey, sg, stage, mod, subblock=subblock))
    return LayerSequentialTargets(
        attn_in_linears=tuple(buckets["attn_in"]),
        attn_out_linears=tuple(buckets["attn_out"]),
        mlp_in_linears=tuple(buckets["mlp_in"]),
        mlp_out_linears=tuple(buckets["mlp_out"]),
        moe_spec=mspec,
    )


class _StageCaptureDone(Exception):
    """Internal control-flow sentinel raised once all stage capture hooks fired for the current batch."""


def _maybe_stop_after_capture(
    key: str,
    expected_keys: frozenset[str] | None,
    seen_in_batch: set[str] | None,
) -> None:
    if expected_keys is None or seen_in_batch is None or key not in expected_keys:
        return
    if key in seen_in_batch:
        seen_in_batch.clear()
    seen_in_batch.add(key)
    if len(seen_in_batch) >= len(expected_keys):
        seen_in_batch.clear()
        raise _StageCaptureDone()


def _attach_linear_capture_hooks(
    targets: Sequence[SequentialLinearTarget],
    captured: dict[str, list[Any]],
    hooks: list[Any],
    *,
    expected_keys: frozenset[str] | None = None,
    seen_in_batch: set[str] | None = None,
) -> None:
    import torch

    seen_hkeys: set[str] = set()
    for tgt in targets:
        if tgt.hessian_key in seen_hkeys:
            continue
        seen_hkeys.add(tgt.hessian_key)
        captured[tgt.hessian_key] = []

        def _capture_inp(hk: str, inp: Any) -> None:
            with torch.no_grad():
                captured[hk].append(inp[0].detach().to(device="cpu"))
            _maybe_stop_after_capture(hk, expected_keys, seen_in_batch)

        if callable(getattr(tgt.module, "register_forward_pre_hook", None)):
            def _make_pre_cb(hk: str) -> Callable[..., None]:
                def _pre_cb(_m: Any, inp: Any) -> None:
                    _capture_inp(hk, inp)

                return _pre_cb

            hooks.append(tgt.module.register_forward_pre_hook(_make_pre_cb(tgt.hessian_key)))
        else:
            def _make_cb(hk: str) -> Callable[..., None]:
                def _cb(_m: Any, inp: Any, _o: Any) -> None:
                    _capture_inp(hk, inp)

                return _cb

            hooks.append(tgt.module.register_forward_hook(_make_cb(tgt.hessian_key)))


def capture_stage_linear_inputs(
    targets: Sequence[SequentialLinearTarget],
    run_forward: Callable[[], None],
    *,
    early_stop: bool = False,
) -> dict[str, list[Any]]:
    """Capture per-call detached input tensors on CPU for each unique `hessian_key` in `targets`."""
    import torch

    captured: dict[str, list[Any]] = {}
    hooks: list[Any] = []
    uniq_keys = frozenset(t.hessian_key for t in targets)
    expected_keys = uniq_keys if (early_stop and uniq_keys) else None
    seen_in_batch: set[str] | None = set() if expected_keys is not None else None
    _attach_linear_capture_hooks(
        targets, captured, hooks, expected_keys=expected_keys, seen_in_batch=seen_in_batch
    )
    try:
        with torch.no_grad():
            run_forward()
    finally:
        if seen_in_batch is not None:
            seen_in_batch.clear()
        for h in hooks:
            h.remove()
    return captured


def _first_not_none(mapping: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        val = mapping.get(k)
        if val is not None:
            return val
    return None


def _is_int_index_tensor(t: Any) -> bool:
    import torch

    return torch.is_tensor(t) and (not t.is_floating_point()) and (not t.is_complex()) and t.dtype != torch.bool


def _validate_routed_indices(
    idx_t: Any,
    wt_t: Any | None,
    *,
    num_experts: int,
    top_k: int | None,
) -> tuple[Any, Any | None]:
    """Validate routed expert indices (rank, slot count, `[0, num_experts)`) and optional float weights."""
    import torch

    if not _is_int_index_tensor(idx_t) or idx_t.ndim < 2:
        raise ValueError(
            f"Router indices must be integer tensor with ndim>=2, got ({idx_t.dtype}, {tuple(idx_t.shape)})"
        )
    k_got = int(idx_t.shape[-1])
    if k_got <= 0 or k_got > num_experts:
        raise ValueError(f"Router returned invalid slot count k={k_got} for num_experts={num_experts}")
    if top_k is not None and k_got != int(top_k):
        raise ValueError(f"Router returned {k_got} slots, expected top_k={int(top_k)}")
    if idx_t.numel() > 0:
        i64 = idx_t.to(dtype=torch.int64)
        if int(i64.min().item()) < 0 or int(i64.max().item()) >= num_experts:
            raise ValueError(f"Router produced out-of-range expert index outside [0, {num_experts})")
    if wt_t is not None:
        if wt_t.shape != idx_t.shape or not wt_t.is_floating_point():
            raise ValueError(
                f"Router weights must match index shape {tuple(idx_t.shape)} as floating-point, "
                f"got ({wt_t.dtype}, {tuple(wt_t.shape)})"
            )
        if wt_t.numel() > 0 and not bool(torch.isfinite(wt_t).all().item()):
            raise ValueError("Router weights contain non-finite values")
    return idx_t, wt_t


def _parse_router_output(out: Any, *, num_experts: int, top_k: int | None) -> tuple[Any, Any]:
    """Validate ModuleList router outputs by dtype & shape, returning `(top_k_idx, top_k_weights)`."""
    import torch

    if isinstance(out, (tuple, list)):
        if len(out) not in (2, 3) or not all(torch.is_tensor(el) for el in out):
            raise ValueError(f"Unsupported router tuple output (expected 2 or 3 tensors, got len={len(out)})")
        if len(out) == 2:
            a0, a1 = out[0].detach(), out[1].detach()
            if a0.shape != a1.shape or a0.ndim < 2:
                raise ValueError(f"Router 2-tuple shape mismatch: {tuple(a0.shape)} vs {tuple(a1.shape)}")
            if a0.is_floating_point() and _is_int_index_tensor(a1):
                idx_t, wt_t = _validate_routed_indices(a1, a0, num_experts=num_experts, top_k=top_k)
                return idx_t, wt_t
            if _is_int_index_tensor(a0) and a1.is_floating_point():
                idx_t, wt_t = _validate_routed_indices(a0, a1, num_experts=num_experts, top_k=top_k)
                return idx_t, wt_t
            raise ValueError(
                f"Router 2-tuple must pair float weights and int indices, got ({a0.dtype}, {a1.dtype})"
            )

        logits, a1, a2 = out[0].detach(), out[1].detach(), out[2].detach()
        if not logits.is_floating_point() or logits.ndim < 2 or int(logits.shape[-1]) != num_experts:
            raise ValueError(
                f"Router 3-tuple first element must be float logits [..., {num_experts}], "
                f"got ({logits.dtype}, {tuple(logits.shape)})"
            )
        if a1.shape != a2.shape or a1.shape[:-1] != logits.shape[:-1]:
            raise ValueError(
                f"Router 3-tuple shape mismatch: logits={tuple(logits.shape)}, "
                f"a1={tuple(a1.shape)}, a2={tuple(a2.shape)}"
            )
        if a1.is_floating_point() and _is_int_index_tensor(a2):
            idx_t, wt_t = _validate_routed_indices(a2, a1, num_experts=num_experts, top_k=top_k)
            return idx_t, wt_t
        if _is_int_index_tensor(a1) and a2.is_floating_point():
            idx_t, wt_t = _validate_routed_indices(a1, a2, num_experts=num_experts, top_k=top_k)
            return idx_t, wt_t
        raise ValueError(
            f"Router 3-tuple trailing elements must pair float weights and int indices, got ({a1.dtype}, {a2.dtype})"
        )

    if torch.is_tensor(out):
        logits = out.detach()
        if not logits.is_floating_point() or logits.ndim < 2 or int(logits.shape[-1]) != num_experts:
            raise ValueError(
                f"Raw router tensor must be float logits [..., {num_experts}], "
                f"got ({logits.dtype}, {tuple(logits.shape)})"
            )
        if top_k is None or isinstance(top_k, bool) or int(top_k) <= 0 or int(top_k) > num_experts:
            raise ValueError(
                f"Raw router logits require explicit valid top_k in 1..{num_experts} "
                f"(got top_k={top_k!r}); refusing silent fallback"
            )
        probs = torch.softmax(logits.float(), dim=-1)
        wt_t, idx_t = torch.topk(probs, k=int(top_k), dim=-1)
        idx_v, wt_v = _validate_routed_indices(idx_t, wt_t, num_experts=num_experts, top_k=int(top_k))
        return idx_v, wt_v

    raise ValueError(f"Unsupported router output type {type(out).__name__}")


def _resolve_explicit_top_k(mspec: _MoeLayerSpec, router: Any, top_k: int | None) -> int | None:
    if top_k is not None:
        return int(top_k)
    for owner in (mspec.parent_mod, router):
        for attr in ("top_k", "num_experts_per_tok"):
            val = getattr(owner, attr, None)
            if val is not None and not isinstance(val, bool):
                return int(val)
    return None


def _attach_moe_capture_hook(
    mspec: _MoeLayerSpec,
    docs: list[CapturedMoeDoc],
    hooks: list[Any],
    *,
    top_k: int | None = None,
    expected_keys: frozenset[str] | None = None,
    seen_in_batch: set[str] | None = None,
) -> None:
    import torch

    if mspec.layout == "stacked":
        resolved_k = _resolve_explicit_top_k(mspec, mspec.experts_mod, top_k)

        def _stacked_cb(_mod: Any, inp: Any, kwargs: Any = None, _out: Any = None) -> None:
            with torch.no_grad():
                kw = kwargs if isinstance(kwargs, dict) else {}
                x_raw = inp[0] if len(inp) >= 1 else kw.get("hidden_states")
                idx_raw = inp[1] if len(inp) >= 2 else _first_not_none(kw, "top_k_index", "selected_experts")
                wt_raw = inp[2] if len(inp) >= 3 else _first_not_none(kw, "top_k_weights", "routing_weights")
                if x_raw is None or idx_raw is None:
                    raise RuntimeError(f"Stacked MoE hook on {mspec.experts_pfx!r} missing hidden_states/top_k_index")
                idx_d, wt_d = _validate_routed_indices(
                    idx_raw.detach(),
                    wt_raw.detach() if wt_raw is not None else None,
                    num_experts=mspec.num_experts,
                    top_k=resolved_k,
                )
                w_cpu = wt_d.reshape(-1, int(idx_d.shape[-1])).cpu() if wt_d is not None else None
                docs.append(
                    CapturedMoeDoc(
                        hidden_2d=x_raw.detach().reshape(-1, mspec.hidden_dim).cpu(),
                        top_k_idx=idx_d.reshape(-1, int(idx_d.shape[-1])).cpu(),
                        top_k_weights=w_cpu,
                    )
                )
            _maybe_stop_after_capture("__moe__", expected_keys, seen_in_batch)

        if callable(getattr(mspec.experts_mod, "register_forward_pre_hook", None)):
            def _stacked_pre_cb(_mod: Any, inp: Any, kwargs: Any = None) -> None:
                _stacked_cb(_mod, inp, kwargs, None)

            try:
                hooks.append(mspec.experts_mod.register_forward_pre_hook(_stacked_pre_cb, with_kwargs=True))
            except TypeError:
                hooks.append(
                    mspec.experts_mod.register_forward_pre_hook(lambda m, i, _fn=_stacked_pre_cb: _fn(m, i, None))
                )
        else:
            try:
                hooks.append(mspec.experts_mod.register_forward_hook(_stacked_cb, with_kwargs=True))
            except TypeError:
                hooks.append(
                    mspec.experts_mod.register_forward_hook(lambda m, i, o, _fn=_stacked_cb: _fn(m, i, None, o))
                )
    else:
        router = getattr(mspec.parent_mod, "gate", None)
        if router is None:
            router = getattr(mspec.parent_mod, "router", None)
        if router is None:
            raise RuntimeError(f"ModuleList MoE parent {mspec.experts_pfx!r} has neither .gate nor .router")
        resolved_k = _resolve_explicit_top_k(mspec, router, top_k)

        def _router_cb(_mod: Any, inp: Any, out: Any) -> None:
            with torch.no_grad():
                x_2d = inp[0].detach().reshape(-1, mspec.hidden_dim).cpu()
                idx_t, wt_t = _parse_router_output(out, num_experts=mspec.num_experts, top_k=resolved_k)
                docs.append(
                    CapturedMoeDoc(
                        hidden_2d=x_2d,
                        top_k_idx=idx_t.detach().reshape(-1, int(idx_t.shape[-1])).cpu(),
                        top_k_weights=wt_t.detach().reshape(-1, int(wt_t.shape[-1])).cpu(),
                    )
                )
            _maybe_stop_after_capture("__moe__", expected_keys, seen_in_batch)

        hooks.append(router.register_forward_hook(_router_cb))


def capture_moe_routing_pass(
    mspec: _MoeLayerSpec,
    run_forward: Callable[[], None],
    *,
    top_k: int | None = None,
    early_stop: bool = False,
) -> list[CapturedMoeDoc]:
    """Capture per-doc `(hidden_2d, top_k_idx, top_k_weights)` from a stacked or router-backed MoE block."""
    import torch

    docs: list[CapturedMoeDoc] = []
    hooks: list[Any] = []
    expected_keys = frozenset({"__moe__"}) if early_stop else None
    seen_in_batch: set[str] | None = set() if expected_keys is not None else None
    _attach_moe_capture_hook(
        mspec, docs, hooks, top_k=top_k, expected_keys=expected_keys, seen_in_batch=seen_in_batch
    )
    try:
        with torch.no_grad():
            run_forward()
    finally:
        if seen_in_batch is not None:
            seen_in_batch.clear()
        for h in hooks:
            h.remove()
    return docs


def capture_linear_and_moe_pass(
    targets: Sequence[SequentialLinearTarget],
    mspec: _MoeLayerSpec | None,
    run_forward: Callable[[], None],
    *,
    top_k: int | None = None,
    early_stop: bool = False,
) -> tuple[dict[str, list[Any]], list[CapturedMoeDoc]]:
    """Capture detached linear inputs and optional MoE routing state in a single forward pass."""
    import torch

    captured: dict[str, list[Any]] = {}
    docs: list[CapturedMoeDoc] = []
    hooks: list[Any] = []
    keys_list = [t.hessian_key for t in targets]
    if mspec is not None:
        keys_list.append("__moe__")
    uniq_keys = frozenset(keys_list)
    expected_keys = uniq_keys if (early_stop and uniq_keys) else None
    seen_in_batch: set[str] | None = set() if expected_keys is not None else None
    if targets:
        _attach_linear_capture_hooks(
            targets, captured, hooks, expected_keys=expected_keys, seen_in_batch=seen_in_batch
        )
    if mspec is not None:
        _attach_moe_capture_hook(
            mspec, docs, hooks, top_k=top_k, expected_keys=expected_keys, seen_in_batch=seen_in_batch
        )
    try:
        with torch.no_grad():
            run_forward()
    finally:
        if seen_in_batch is not None:
            seen_in_batch.clear()
        for h in hooks:
            h.remove()
    return captured, docs


__all__ = [
    "CapturedMoeDoc",
    "DenseDualGramAccumulator",
    "LayerSequentialTargets",
    "MoeDualGramAccumulator",
    "SequentialLinearTarget",
    "accumulate_gram_free_linear_scales",
    "accumulate_gram_free_moe_scales",
    "accumulate_gram_free_post_act_up_scales",
    "capture_linear_and_moe_pass",
    "capture_moe_routing_pass",
    "capture_stage_linear_inputs",
    "compute_routing_diagnostics",
    "compute_weight_row_norm2",
    "discover_sequential_layer_targets",
    "group_student_moe_tokens",
    "is_excluded_trellis_projection",
    "select_dual_moe_accum_device",
]
