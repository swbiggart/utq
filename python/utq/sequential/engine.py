# SPDX-License-Identifier: Apache-2.0
"""QEP weight encoding and transactional exact-shape in-place weight swaps (`utq.sequential`)."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping

from utq.encode import math_ops
from .config import QepHyperparams
from .progress import deterministic_execution
from .qep_math import (
    apply_scale_beta_to_result,
    compute_cross_gram_scale_beta,
    compute_post_act_up_beta,
    compute_qep_target,
)
from .shard_io import (
    DecodedHealShard,
    decode_shard_weights_for_heal,
    resolve_preserved_su_f32,
    write_healed_shard_atomic,
)


def _resolve_shared_h(W_ref: Any, H_tilde: Any | None, shared_H: bool | None, *, legacy_parity: bool) -> bool:
    if H_tilde is None:
        if not legacy_parity:
            raise ValueError("encode_weight_qep requires H_tilde when legacy_parity=False")
        return True if shared_H is None else bool(shared_H)
    if H_tilde.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D H_tilde, got shape {tuple(H_tilde.shape)}")
    if W_ref.ndim == 2 and H_tilde.ndim == 3:
        raise ValueError(f"Cannot pair 2D dense W_ref {tuple(W_ref.shape)} with 3D H_tilde {tuple(H_tilde.shape)}")
    inferred = H_tilde.ndim == 2
    if shared_H is not None and bool(shared_H) != inferred:
        raise ValueError(
            f"Contradictory shared_H={shared_H} for H_tilde.ndim={H_tilde.ndim} (shape={tuple(H_tilde.shape)})"
        )
    return inferred


def encode_weight_qep(
    enc: Any,
    W_ref: Any,
    H_tilde: Any | None,
    C: Any | None,
    su_f32: Any,
    rate_x2: int,
    *,
    hyperparams: QepHyperparams | None = None,
    cb_id: int | None = None,
    cb_scale: float | None = None,
    damp: float = 1e-3,
    block_ldl: int = 8,
    shared_H: bool | None = None,
    chunk_experts: int = 32,
    warm_steps: int = 64,
    hits: Any | None = None,
    is_gdn: bool = False,
    role: str | None = None,
    H_qep: Any | None = None,
    legacy_parity: bool = False,
    return_wq: bool = True,
    row_chunk: int | None = None,
    row_swt: Any | None = None,
    post_act_clean: Any | None = None,
    post_act_quant: Any | None = None,
    moe_act_mode: int = 0,
    deterministic: bool = False,
    seed: int = 0x55545131,
) -> tuple[math_ops.QuantizedTensorResult, dict[str, float]]:
    """Encode a dense or MoE weight with sequential QEP + external cross-Gram or post-activation scale refit."""
    import torch

    with deterministic_execution(deterministic, seed=seed), torch.no_grad():
        w_in = W_ref.detach()
        h_in = H_tilde.detach() if H_tilde is not None else None
        c_in = C.detach() if C is not None else None
        su_in = su_f32.detach()
        eff_shared_h = _resolve_shared_h(w_in, h_in, shared_H, legacy_parity=legacy_parity)

        hp = hyperparams if hyperparams is not None else QepHyperparams()
        if hp.post_act_up_refit and legacy_parity:
            raise ValueError("legacy_parity=True cannot be combined with post_act_up_refit=True")
        if hp.post_act_up_refit and (post_act_clean is None or post_act_quant is None):
            raise ValueError(
                "encode_weight_qep with hyperparams.post_act_up_refit=True requires "
                "post_act_clean and post_act_quant activation tensors"
            )
        if hp.post_act_up_refit and hp.scale_refit_mode != "cross_gram":
            raise ValueError(
                f"encode_weight_qep cannot combine post_act_up_refit=True with scale_refit_mode={hp.scale_refit_mode!r}"
            )

        if legacy_parity:
            qres = math_ops.quantize_weight_utq(
                enc=enc,
                W=w_in,
                H=h_in,
                su_f32=su_in,
                rate_x2=rate_x2,
                cb_id=cb_id,
                cb_scale=cb_scale,
                damp=damp,
                block_ldl=block_ldl,
                shared_H=eff_shared_h,
                chunk_experts=chunk_experts,
                warm_steps=warm_steps,
                return_wq=return_wq,
                row_chunk=row_chunk,
                row_swt=row_swt,
                scale_refit=True,
            )
            return qres, {
                "qep_step_rel_norm": 0.0,
                "qep_step_rel_max": 0.0,
                "c_over_h_norm": 0.0,
                "scale_beta_clip_rate": 0.0,
                "scale_beta_reject_rate": 0.0,
                "scale_beta_min": 1.0,
                "scale_beta_max": 1.0,
            }

        assert h_in is not None
        alpha = hp.effective_alpha(is_gdn=is_gdn, role=role)
        c_eff = c_in if c_in is not None else torch.zeros_like(h_in)
        h_qep_eff = H_qep.detach() if H_qep is not None else h_in
        enc_dev = getattr(enc, "torch_device", None)
        if enc_dev is not None and getattr(torch.device(enc_dev), "type", "") == "cuda":
            qep_solve_dev: Any | None = torch.device(enc_dev)
        elif getattr(h_in.device, "type", "") == "cuda":
            qep_solve_dev = h_in.device
        elif getattr(su_in.device, "type", "") == "cuda":
            qep_solve_dev = su_in.device
        else:
            qep_solve_dev = None

        w_target, step_rel, c_over_h, dstats = compute_qep_target(
            w_in,
            h_qep_eff,
            c_eff,
            alpha=alpha,
            lambda_rel=hp.lambda_rel,
            hits=hits,
            n0=hp.n0,
            chunk_experts=chunk_experts,
            return_damping_stats=True,
            solve_device=qep_solve_dev,
            max_step_rel=hp.max_step_rel,
            scale_n0_with_k=True,
        )
        step_rel_max = float(dstats.get("qep_step_rel_max", step_rel))
        if (not hp.post_act_up_refit) and hp.scale_refit_mode == "target_h":
            qres = math_ops.quantize_weight_utq(
                enc=enc,
                W=w_target,
                H=h_in,
                su_f32=su_in,
                rate_x2=rate_x2,
                cb_id=cb_id,
                cb_scale=cb_scale,
                damp=damp,
                block_ldl=block_ldl,
                shared_H=eff_shared_h,
                chunk_experts=chunk_experts,
                warm_steps=warm_steps,
                return_wq=return_wq,
                row_chunk=row_chunk,
                row_swt=row_swt,
                scale_refit=True,
            )
            return qres, {
                "qep_step_rel_norm": step_rel,
                "qep_step_rel_max": step_rel_max,
                "c_over_h_norm": c_over_h,
                "scale_beta_clip_rate": 0.0,
                "scale_beta_reject_rate": 0.0,
                "scale_beta_min": 1.0,
                "scale_beta_max": 1.0,
            }

        qres = math_ops.quantize_weight_utq(
            enc=enc,
            W=w_target,
            H=h_in,
            su_f32=su_in,
            rate_x2=rate_x2,
            cb_id=cb_id,
            cb_scale=cb_scale,
            damp=damp,
            block_ldl=block_ldl,
            shared_H=eff_shared_h,
            chunk_experts=chunk_experts,
            warm_steps=warm_steps,
            return_wq=True,
            row_chunk=row_chunk,
            row_swt=row_swt,
            scale_refit=False,
        )
        if qres.Wq_orig is None:
            raise RuntimeError("quantize_weight_utq(return_wq=True) returned Wq_orig=None")

        if hp.post_act_up_refit:
            reject_rate = 0.0
            beta, clip_rate, b_min, b_max = compute_post_act_up_beta(
                post_act_clean,
                post_act_quant,
                moe_act_mode=moe_act_mode,
                hits=hits,
                scale_shrink_n0=hp.scale_shrink_n0,
                clip_min=hp.scale_clip_min,
                clip_max=hp.scale_clip_max,
            )
        elif hp.scale_refit_mode == "ref_h":
            beta, clip_rate, b_min, b_max, reject_rate = compute_cross_gram_scale_beta(
                w_in,
                qres.Wq_orig,
                h_in,
                None,
                hits=hits,
                scale_shrink_n0=hp.scale_shrink_n0,
                clip_min=hp.scale_clip_min,
                clip_max=hp.scale_clip_max,
                chunk_experts=chunk_experts,
                solve_device=qep_solve_dev,
                max_mse_ratio=1.5,
                return_reject_rate=True,
            )
        else:
            beta, clip_rate, b_min, b_max, reject_rate = compute_cross_gram_scale_beta(
                w_in,
                qres.Wq_orig,
                h_in,
                c_eff,
                hits=hits,
                scale_shrink_n0=hp.scale_shrink_n0,
                clip_min=hp.scale_clip_min,
                clip_max=hp.scale_clip_max,
                chunk_experts=chunk_experts,
                solve_device=qep_solve_dev,
                max_mse_ratio=1.5,
                return_reject_rate=True,
            )
        apply_scale_beta_to_result(qres, beta)
        if not return_wq:
            qres.Wq_orig = None

        return qres, {
            "qep_step_rel_norm": step_rel,
            "qep_step_rel_max": step_rel_max,
            "c_over_h_norm": c_over_h,
            "scale_beta_clip_rate": clip_rate,
            "scale_beta_reject_rate": reject_rate,
            "scale_beta_min": b_min,
            "scale_beta_max": b_max,
        }


def normalize_weight_key(raw_key: str, layer_pfx: str = "") -> str:
    """Strip an optional `layer_pfx.` prefix from a layer-local weight key."""
    key_s = str(raw_key)
    if layer_pfx and key_s.startswith(f"{layer_pfx}."):
        return key_s[len(layer_pfx) + 1 :]
    return key_s


def _tensor_storage_span(t: Any) -> tuple[Any, int, int, int] | None:
    """Return `(device, base_id, byte_lo, byte_hi)` covering a tensor view's addressed bytes.

    On MPS, `untyped_storage().data_ptr()` returns an opaque `id<MTLBuffer>` handle rather than a
    linear address, so compare offsets relative to `base_id = ptr` instead of absolute addresses.
    """
    if int(t.numel()) == 0:
        return None
    stor = t.untyped_storage()
    ptr = int(stor.data_ptr())
    if ptr == 0:
        return None
    esz = int(t.element_size())
    off = int(t.storage_offset())
    min_el = off + sum((int(sz) - 1) * int(st) for sz, st in zip(t.shape, t.stride()) if int(st) < 0)
    max_el = off + sum((int(sz) - 1) * int(st) for sz, st in zip(t.shape, t.stride()) if int(st) > 0)
    if getattr(t.device, "type", "") == "mps":
        return (t.device, ptr, min_el * esz, (max_el + 1) * esz)
    return (t.device, 0, ptr + min_el * esz, ptr + (max_el + 1) * esz)


def _plan_weight_copy_ops(
    layer_mod: Any,
    weight_map: Mapping[str, Any],
    *,
    layer_pfx: str = "",
) -> list[tuple[str, Any, slice | None, Any]]:
    """Pre-validate ALL keys, exact shapes, expert counts, and storage overlaps before any mutation."""
    import torch

    param_map: dict[str, Any] = dict(layer_mod.named_parameters())
    ops: list[tuple[str, Any, slice | None, Any]] = []
    claimed: dict[str, set[str]] = {}

    def _claim(pname: str, region: str, raw_key: str) -> None:
        regions = claimed.setdefault(pname, set())
        if region in regions or "full" in regions or (region == "full" and regions):
            raise ValueError(f"Duplicate or overlapping weight swap target {pname!r} ({region}) for key {raw_key!r}")
        regions.add(region)

    def _require_exact_tensor(val: Any, exp_shape: tuple[int, ...], label: str) -> Any:
        if not torch.is_tensor(val):
            raise TypeError(f"Weight swap value for {label!r} must be a Tensor, got {type(val).__name__}")
        t = val.detach()
        got_shape = tuple(int(d) for d in t.shape)
        if got_shape != exp_shape:
            raise ValueError(f"Weight swap shape mismatch for {label!r}: got {got_shape}, expected exact {exp_shape}")
        return t

    for raw_key, new_val in weight_map.items():
        key_s = str(raw_key)
        rel = normalize_weight_key(key_s, layer_pfx)
        if rel in param_map:
            p = param_map[rel]
            _claim(rel, "full", key_s)
            t = _require_exact_tensor(new_val, tuple(int(d) for d in p.shape), key_s)
            ops.append((rel, p, None, t))
            continue
        if f"{rel}.weight" in param_map:
            pname = f"{rel}.weight"
            p = param_map[pname]
            _claim(pname, "full", key_s)
            t = _require_exact_tensor(new_val, tuple(int(d) for d in p.shape), key_s)
            ops.append((pname, p, None, t))
            continue

        if "." in rel:
            parent, leaf = rel.rsplit(".", 1)
            if leaf in ("gate_proj", "up_proj", "w1", "w3"):
                gu_c = f"{parent}.gate_up_proj"
                gu_pn = gu_c if gu_c in param_map else (f"{gu_c}.weight" if f"{gu_c}.weight" in param_map else None)
                if gu_pn is not None:
                    p = param_map[gu_pn]
                    if p.ndim != 3 or (int(p.shape[1]) % 2) != 0:
                        raise ValueError(f"Stacked target {gu_pn!r} must be 3D with even dim1, got {tuple(p.shape)}")
                    inter = int(p.shape[1]) // 2
                    is_gate = leaf in ("gate_proj", "w1")
                    region = "gate" if is_gate else "up"
                    sl = slice(0, inter) if is_gate else slice(inter, 2 * inter)
                    _claim(gu_pn, region, key_s)
                    exp_sh = (int(p.shape[0]), inter, int(p.shape[2]))
                    t = _require_exact_tensor(new_val, exp_sh, key_s)
                    ops.append((gu_pn, p, sl, t))
                    continue

            if leaf in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
                p0 = f"{parent}.0.{leaf}.weight"
                if p0 in param_map:
                    if not torch.is_tensor(new_val) or new_val.ndim != 3:
                        raise ValueError(
                            f"ModuleList expert target {key_s!r} requires a 3D Tensor, got {type(new_val).__name__}"
                        )
                    t_all = new_val.detach()
                    actual_experts: list[int] = []
                    pfx_m = f"{parent}."
                    suf_m = f".{leaf}.weight"
                    for pn in param_map:
                        if pn.startswith(pfx_m) and pn.endswith(suf_m):
                            mid = pn[len(pfx_m) : -len(suf_m)]
                            if mid.isdigit():
                                actual_experts.append(int(mid))
                    actual_experts.sort()
                    exp_count = len(actual_experts)
                    if actual_experts != list(range(exp_count)) or int(t_all.shape[0]) != exp_count:
                        raise ValueError(
                            f"ModuleList expert count mismatch for {key_s!r}: "
                            f"tensor E={int(t_all.shape[0])}, module E={exp_count}"
                        )
                    for e_i in range(exp_count):
                        ep = f"{parent}.{e_i}.{leaf}.weight"
                        p = param_map[ep]
                        _claim(ep, "full", key_s)
                        t_e = _require_exact_tensor(t_all[e_i], tuple(int(d) for d in p.shape), f"{key_s}[{e_i}]")
                        ops.append((ep, p, None, t_e))
                    continue

        raise KeyError(f"Cannot resolve layer weight target {raw_key!r} (rel={rel!r}) on {type(layer_mod).__name__}")

    spans: list[tuple[str, Any, tuple[Any, int, int, int] | None]] = [
        (pname, p, _tensor_storage_span(p if sl is None else p[:, sl, :])) for pname, p, sl, _src in ops
    ]
    for i in range(len(spans)):
        pname_a, p_a, sp_a = spans[i]
        if sp_a is None:
            continue
        dev_a, base_a, lo_a, hi_a = sp_a
        for j in range(i + 1, len(spans)):
            pname_b, p_b, sp_b = spans[j]
            if p_a is p_b or sp_b is None:
                continue
            dev_b, base_b, lo_b, hi_b = sp_b
            if dev_a == dev_b and base_a == base_b and lo_a < hi_b and lo_b < hi_a:
                raise ValueError(
                    f"Overlapping parameter storage detected between {pname_a!r} and {pname_b!r}"
                )
    return ops


def swap_layer_weights_inplace(
    layer_mod: Any,
    weight_map: Mapping[str, Any],
    *,
    layer_pfx: str = "",
) -> dict[str, Any]:
    """Transactionally swap weights strictly via exact-shape `param.data.copy_()` (zero `setattr`)."""
    import torch

    if not weight_map:
        return {}
    ops = _plan_weight_copy_ops(layer_mod, weight_map, layer_pfx=layer_pfx)
    snapshots: dict[str, Any] = {}
    with torch.no_grad():
        for pname, p, _sl, _src_t in ops:
            if pname not in snapshots:
                snapshots[pname] = p.detach().clone()
        try:
            for _pname, p, sl, src_t in ops:
                cast_t = src_t.to(device=p.device, dtype=p.dtype)
                if sl is None:
                    p.data.copy_(cast_t)
                else:
                    p.data[:, sl, :].copy_(cast_t)
        except Exception:
            restore_layer_weights_inplace(layer_mod, snapshots)
            raise
    return snapshots


def restore_layer_weights_inplace(layer_mod: Any, snapshots: Mapping[str, Any]) -> None:
    """Restore clean snapshots strictly via exact-shape `param.data.copy_()` (zero `setattr`)."""
    import torch

    if not snapshots:
        return
    param_map: dict[str, Any] = dict(layer_mod.named_parameters())
    with torch.no_grad():
        for pname, snap in snapshots.items():
            if pname not in param_map:
                raise KeyError(f"Snapshot parameter {pname!r} missing on {type(layer_mod).__name__}")
            p = param_map[pname]
            s_t = snap.detach()
            if tuple(int(d) for d in s_t.shape) != tuple(int(d) for d in p.shape):
                raise ValueError(f"Snapshot shape mismatch for {pname!r}: {tuple(s_t.shape)} != {tuple(p.shape)}")
            p.data.copy_(s_t.to(device=p.device, dtype=p.dtype))


@contextmanager
def transactional_weight_swap(
    layer_mod: Any,
    weight_map: Mapping[str, Any],
    *,
    layer_pfx: str = "",
) -> Iterator[dict[str, Any]]:
    """Context manager installing `weight_map` transactionally and guaranteeing exact rollback on exit."""
    snaps = swap_layer_weights_inplace(layer_mod, weight_map, layer_pfx=layer_pfx)
    try:
        yield snaps
    finally:
        restore_layer_weights_inplace(layer_mod, snaps)


__all__ = [
    "DecodedHealShard",
    "decode_shard_weights_for_heal",
    "encode_weight_qep",
    "normalize_weight_key",
    "resolve_preserved_su_f32",
    "restore_layer_weights_inplace",
    "swap_layer_weights_inplace",
    "transactional_weight_swap",
    "write_healed_shard_atomic",
]
