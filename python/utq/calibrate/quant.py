# SPDX-License-Identifier: Apache-2.0
"""Per-layer dense & MoE inline quantization and shard emission for `utq.calibrate`."""
from __future__ import annotations

import pathlib
import sys
import time
from typing import Any, Callable

from ..encode import math_ops
from .._core.shard import (
    LayerShardAccumulator,
    ShardProvenance,
    derive_layer_su_seed,
    save_to_pool,
)
from ..allocate import shard_pool_key
from ..encode.math_ops import (
    PrecomputedRotation,
    compute_heff_shrinkage,
    compute_ldlq_factor_fp64,
    make_rademacher_su,
    pad_up,
    rotate_hessian_su_h128,
)
from ..pack._inline_hstats import record_calibrated_stats
from ..pack import (
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    inspect_utq_safetensors,
    valid_bpw_codebook,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from .data import CalibrationConfig
from .discovery import _MoeLayerSpec, _extract_moe_proj_weight_f32
from .hessians import save_dense_layer_hessian, save_moe_layer_hessian, validate_moe_layer_hessians


def _quantize_dense_precomputed(
    enc: Any,
    W: Any,
    su_dev: Any,
    H128: Any,
    H_rot: Any,
    d_L: Any,
    rate_x2: int,
    cb_id: int,
    warm_steps: int,
    row_swt: Any | None = None,
) -> Any:
    """Fast path reusing precomputed `(su_dev, H_rot, d_L)` in VRAM across multiple bpw targets."""
    kwargs: dict[str, Any] = {}
    if row_swt is not None:
        kwargs["row_swt"] = row_swt
    return math_ops.quantize_weight_utq(
        enc=enc,
        W=W,
        H=None,
        su_f32=su_dev,
        rate_x2=rate_x2,
        cb_id=cb_id,
        shared_H=True,
        chunk_experts=1,
        warm_steps=warm_steps,
        return_wq=False,
        precomputed=PrecomputedRotation(H128=H128, H_rot=H_rot, d_L=d_L),
        **kwargs,
    )


def _resolve_proj_rate_cb(
    *,
    lid: int,
    pfx: str,
    rspec: str,
    rx2: int,
    cid: int,
    cb_id_override: int | None,
    proj_overrides: dict[tuple[int, str], tuple[int, int]],
    strict_proj: bool,
    exp_pr: dict[str, int] | None,
    exp_pc: dict[str, int] | None = None,
) -> tuple[int, int]:
    if (lid, pfx) in proj_overrides:
        p_rx2, p_cid_plan = proj_overrides[(lid, pfx)]
        p_cid = p_cid_plan if cb_id_override is None else int(cb_id_override)
    elif exp_pr is not None and pfx in exp_pr:
        p_rx2 = int(exp_pr[pfx])
        p_cid = (
            int(cb_id_override)
            if cb_id_override is not None
            else (int(exp_pc[pfx]) if exp_pc and pfx in exp_pc else cid)
        )
    elif strict_proj or exp_pr is not None:
        raise KeyError(f"Per-projection plan {rspec!r} missing target {pfx!r} on L{lid}")
    else:
        p_rx2, p_cid = rx2, cid
    if not valid_bpw_codebook(p_rx2, p_cid):
        raise ValueError(f"{pfx}: invalid (rate_x2={p_rx2}, cb_id={p_cid})")
    return p_rx2, p_cid


def _emit_calibrated_layer_shard(
    *,
    shard_path: pathlib.Path,
    lid: int,
    rspec: str,
    prov: ShardProvenance,
    acc: LayerShardAccumulator,
    hessian_mode: str,
    shard_pool_dir: pathlib.Path | None,
    t_l: float,
    block_ldl: int,
    log_tag: str,
    progress: Any | None = None,
    measurements: dict | None = None,
) -> dict[str, Any]:
    if prov.expected_proj_rates is not None:
        unseen = sorted(set(prov.expected_proj_rates.keys()) - acc.seen_prefixes)
        if unseen:
            raise KeyError(f"Plan {rspec!r} referenced unknown target(s) on L{lid}: {unseen}")

    meta = prov.build_metadata(
        layer_idx=lid,
        format_version=UTQ_FORMAT_VERSION,
        mul_const=UTQ_MUL_CONST,
        bit_order=UTQ_BIT_ORDER,
        hessian_mode=hessian_mode,
        cb_map=acc.cb_map,
        rate_map_proj=acc.rate_map_proj,
        target_stats=acc.target_stats,
        orig_shapes=acc.orig_shapes,
        su_aliases=acc.su_aliases,
    )
    ds = write_aligned_safetensors_streaming(shard_path, acc.write_specs, metadata=meta)
    verify_utq_safetensors(shard_path, strict_utq=True)

    pool_path = digest = None
    if shard_pool_dir is not None:
        pool_path = prov.pool_shard_path(shard_pool_dir, lid, pool_key_fn=shard_pool_key)
        digest = save_to_pool(shard_path, pool_path, inspect_fn=inspect_utq_safetensors)
    if measurements:
        record_calibrated_stats(shard_path, prov.model_dir_name, acc.target_stats, measurements,
                                pool_path=pool_path, digest=digest)

    dt_l = time.time() - t_l
    fb_pct, mean_snr, mean_herr = acc.summary_metrics()
    r_vals = sorted(set(acc.rate_map_proj.values())) if acc.rate_map_proj else [prov.expected_rx2]
    c_vals = sorted(set(acc.cb_map.values())) if acc.cb_map else [prov.expected_cid]
    r_str = (
        f"{0.5 * r_vals[0]:.1f}b"
        if len(r_vals) == 1
        else f"{0.5 * r_vals[0]:.1f}..{0.5 * r_vals[-1]:.1f}b"
    )
    c_str = str(c_vals[0]) if len(c_vals) == 1 else "/".join(str(c) for c in c_vals)
    plain_line = (
        f"utq: L{lid:03d}{log_tag} r={r_str} cb={c_str} "
        f"bLDL={block_ldl} | SNR={mean_snr:.2f} dB H_err={mean_herr:.4f}% "
        f"fb={fb_pct:.2f}% | {dt_l:.1f}s -> {shard_path.name}"
    )
    if progress is not None:
        progress.layer_done(
            lid,
            elapsed_s=dt_l,
            snr_db=mean_snr,
            h_err_pct=mean_herr,
            fb_pct=fb_pct,
            detail=f"{r_str} cb={c_str}",
            plain_line=plain_line,
        )
    else:
        print(plain_line, file=sys.stderr, flush=True)
    return {
        "shard": shard_path.name,
        "data_start": ds,
        "bpw_x2": prov.expected_rx2,
        "codebook_id": prov.expected_cid,
        "tb_fallback_pct": round(fb_pct, 4),
        "elapsed_s": round(dt_l, 2),
        "targets": acc.target_stats,
    }


def _available_ram_bytes(proc=pathlib.Path("/proc"), cgroup=pathlib.Path("/sys/fs/cgroup")) -> int:
    """Bound MemAvailable by this process's cgroup v2 limits. Unknown capacity disables caching."""
    try:
        info = (proc / "meminfo").read_text().splitlines()
        available = next(int(row.split()[1]) * 1024 for row in info if row.startswith("MemAvailable:"))
        if not cgroup.is_dir():
            return available
        group = cgroup
        membership = proc / "self/cgroup"
        if membership.is_file():
            for row in membership.read_text().splitlines():
                if row.startswith("0::/"):
                    relative = pathlib.Path(row[4:].lstrip("/"))
                    if ".." not in relative.parts and (cgroup / relative).is_dir():
                        group = cgroup / relative
                    break
        while True:
            limit = group / "memory.max"
            if limit.is_file() and (maximum := limit.read_text().strip()) != "max":
                used = int((group / "memory.current").read_text())
                stats = (group / "memory.stat").read_text().splitlines()
                cache = next((int(row.split()[1]) for row in stats if row.startswith("file ")), 0)
                available = min(available, int(maximum) - used + min(cache, used))
            if group == cgroup:
                return max(0, available)
            group = group.parent
    except (OSError, ValueError, IndexError, StopIteration):
        return 0


def _can_cache_rotation(spec, width, padded):
    # Aligned rotations reuse the FP64 input. Padded rotations require a second full stack.
    extra = spec.num_experts * padded**2 * (4 if width == padded else 12)
    # Peak extraction holds a stacked gate/up pair and its contiguous FP32 slice.
    extract = 3 * 4 * spec.num_experts * spec.hidden_dim * spec.intermediate_dim
    return _available_ram_bytes() >= extra + extract + (32 << 30)


def _moe_groups(cfg, lid, mspec, h_gu_raw, h_dn_raw, hits, device):
    """Own the two captured stacks until all tiers of this physical layer are written."""
    import torch

    def group(raw, width, suffix):
        name = f"L{lid}_{suffix}"
        signs = make_rademacher_su(pad_up(width, 128), derive_layer_su_seed(cfg.seed, lid, name), device=device)
        # Wave accumulators have no remaining raw consumers after validation and optional persistence.
        owned = h_gu_raw.untyped_storage().data_ptr() != h_dn_raw.untyped_storage().data_ptr()
        eff = compute_heff_shrinkage(raw, hits, shrink_alpha=cfg.shrink_alpha,
                                     inplace=owned and raw.is_contiguous())
        if len(cfg.out_dirs) == 1 or not _can_cache_rotation(mspec, width, signs.numel()):
            return name, signs, eff, None
        # Cache only on CPU. Recycle the private effective Hessian for aligned widths.
        h128 = math_ops.make_hadamard_128(device, dtype=torch.float32)
        shape = (mspec.num_experts, signs.numel(), signs.numel())
        rot = eff if width == signs.numel() else torch.empty(shape, dtype=torch.float64)
        lower = torch.empty(shape, dtype=torch.float32)
        for start in range(0, mspec.num_experts, cfg.chunk_experts):
            sl = slice(start, start + cfg.chunk_experts)
            h, ldl = math_ops.expert_factors(eff[sl], signs, h128, cfg.damp, cfg.block_ldl)
            rot[sl].copy_(h)
            lower[sl].copy_(ldl)
            del h, ldl
        return name, signs, None, PrecomputedRotation(h128, rot, lower)

    gu = group(h_gu_raw, mspec.hidden_dim, "gu")
    dn = group(h_dn_raw, mspec.intermediate_dim, "dn")
    return gu, gu, dn


def _encode_experts(cfg, enc, mspec, groups, lid, rspec, prov, overrides, strict, acc, hits):
    measurements = {}
    for idx, (sug, signs, eff, cache) in enumerate(groups):
        prefix = f"{mspec.experts_pfx}.{mspec.proj_names[idx]}"
        bpw_x2, cb = _resolve_proj_rate_cb(
            lid=lid, pfx=prefix, rspec=rspec, rx2=prov.expected_rx2, cid=prov.expected_cid,
            cb_id_override=cfg.cb_id, proj_overrides=overrides, strict_proj=strict,
            exp_pr=prov.expected_proj_rates, exp_pc=prov.expected_proj_cbs,
        )
        result = math_ops.quantize_weight_utq(
            enc=enc, W=_extract_moe_proj_weight_f32(mspec, idx), H=eff, su_f32=signs,
            rate_x2=bpw_x2, cb_id=cb, damp=cfg.damp, block_ldl=cfg.block_ldl, shared_H=False,
            chunk_experts=cfg.chunk_experts, warm_steps=cfg.warm_steps, return_wq=False, precomputed=cache,
        )
        acc.add_target(prefix, result, rate_x2=bpw_x2, cb_id=cb, su_group=sug, used_hessian=True,
                       hessian_mode=prov.hessian_mode, tensor_spec_cls=TensorWriteSpec)
        if getattr(result, "expert_h_err", None) is not None:
            measurements[prefix] = (result, hits)
    return measurements


def quantize_moe_wave_layer(
    *,
    cfg: CalibrationConfig,
    enc: Any,
    lid: int,
    mspec: _MoeLayerSpec,
    h_gu_raw: Any,
    h_dn_raw: Any,
    hits_l: Any,
    device: Any,
    plan_objs: dict[str, dict[str, Any] | None],
    proj_ov_maps: dict[str, dict[tuple[int, str], tuple[int, int]]],
    make_prov: Callable[[str, int, str], ShardProvenance],
    layer_results: dict[str, dict[int, dict[str, Any]]],
    progress: Any | None = None,
) -> None:
    """Validate captured MoE Hessians, optionally persist them, and emit all target bpw shards."""
    import torch

    if cfg.save_hessians_dir is not None:
        save_moe_layer_hessian(cfg.save_hessians_dir, lid, mspec.experts_pfx, h_gu_raw, h_dn_raw, hits_l)
    else:
        validate_moe_layer_hessians(lid, mspec.experts_pfx, h_gu_raw, h_dn_raw, hits_l)

    groups = _moe_groups(cfg, lid, mspec, h_gu_raw, h_dn_raw, hits_l, device)
    del h_gu_raw, h_dn_raw

    for rspec, odir in cfg.out_dirs.items():
        t_l = time.time()
        prov = make_prov(rspec, lid, "moe_wave")
        strict_proj = plan_objs[rspec] is not None and plan_objs[rspec].get("granularity") == "projection"
        shard_path = odir / f"model-utq-L{lid:03d}.safetensors"

        acc = LayerShardAccumulator()
        measurements = _encode_experts(
            cfg, enc, mspec, groups, lid, rspec, prov, proj_ov_maps[rspec], strict_proj, acc, hits_l,
        )
        layer_results[rspec][lid] = _emit_calibrated_layer_shard(
            shard_path=shard_path, lid=lid, rspec=rspec, prov=prov, acc=acc,
            hessian_mode="moe_wave", shard_pool_dir=cfg.shard_pool_dir, t_l=t_l,
            block_ldl=cfg.block_ldl, log_tag=f" [MoE E={mspec.num_experts}]",
            progress=progress, measurements=measurements,
        )

    del groups
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _prepare_antithetic_dense_mlp(
    l_specs: list[tuple[str, str, str, Any]],
    H_down_cpu: Any | None,
    layer_mod: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Any | None]:
    """Compute exact bias-free antithetic MLP channel permutation + unit-space `row_swt` if applicable."""
    import torch

    from ..encode.weighting import apply_antithetic_mlp_permutation, compute_unit_row_swt

    by_leaf: dict[str, tuple[str, Any]] = {}
    for pfx, _hkey, _sug, mod in l_specs:
        if pfx.endswith(".mlp.gate_proj"):
            by_leaf["gate"] = (pfx, mod)
        elif pfx.endswith(".mlp.up_proj"):
            by_leaf["up"] = (pfx, mod)
        elif pfx.endswith(".mlp.down_proj"):
            by_leaf["down"] = (pfx, mod)
    if len(by_leaf) != 3:
        return {}, {}, None
    g_pfx, g_mod = by_leaf["gate"]
    u_pfx, u_mod = by_leaf["up"]
    d_pfx, d_mod = by_leaf["down"]
    mlp_root = g_pfx.rsplit(".", 1)[0] + "."
    if not (u_pfx.startswith(mlp_root) and d_pfx.startswith(mlp_root)):
        return {}, {}, None
    if any(p.startswith(mlp_root) and p not in {g_pfx, u_pfx, d_pfx} for p, _h, _s, _m in l_specs):
        return {}, {}, None
    if getattr(g_mod, "bias", None) is not None or getattr(u_mod, "bias", None) is not None:
        return {}, {}, None
    mlp_mod = getattr(layer_mod, "mlp", None) if layer_mod is not None else None
    if mlp_mod is None:
        return {}, {}, None
    allowed_mlp = {"gate_proj.weight", "up_proj.weight", "down_proj.weight", "down_proj.bias"}
    for getter in ("named_parameters", "named_buffers"):
        fn = getattr(mlp_mod, getter, None)
        if not callable(fn):
            return {}, {}, None
        if any(nm not in allowed_mlp for nm, _t in fn()):
            return {}, {}, None
    w_g = g_mod.weight.detach().to(device="cpu", dtype=torch.float32)
    w_u = u_mod.weight.detach().to(device="cpu", dtype=torch.float32)
    w_d = d_mod.weight.detach().to(device="cpu", dtype=torch.float32)
    if w_g.ndim != 2 or w_u.ndim != 2 or w_d.ndim != 2:
        return {}, {}, None
    inter = int(w_g.shape[0])
    if int(w_u.shape[0]) != inter or int(w_d.shape[1]) != inter:
        return {}, {}, None
    if H_down_cpu is not None and (
        not isinstance(H_down_cpu, torch.Tensor)
        or H_down_cpu.ndim != 2
        or tuple(int(x) for x in H_down_cpu.shape) != (inter, inter)
    ):
        return {}, {}, None
    h_dn = H_down_cpu.to(device="cpu").to(dtype=torch.float64) if H_down_cpu is not None else None
    w_gp, w_up, w_dp, h_dnp, imp_p, _perm = apply_antithetic_mlp_permutation(w_g, w_u, w_d, h_dn)
    pad_n = pad_up(inter, 32)
    rms_g = torch.sqrt((w_gp * w_gp).mean(dim=-1))
    rms_u = torch.sqrt((w_up * w_up).mean(dim=-1))
    swt_g = compute_unit_row_swt(imp_p, rms_g, pad_rows=pad_n)
    swt_u = compute_unit_row_swt(imp_p, rms_u, pad_rows=pad_n)
    return {g_pfx: w_gp, u_pfx: w_up, d_pfx: w_dp}, {g_pfx: swt_g, u_pfx: swt_u}, h_dnp


def _precompute_dense_group_cache(
    *,
    cfg: CalibrationConfig,
    lid: int,
    l_specs: list[tuple[str, str, str, Any]],
    H_cpu: dict[tuple[int, str], Any],
    H128: Any,
    device: Any,
    ov_h_down: Any | None = None,
) -> tuple[dict[str, tuple[Any, Any, Any]], dict[str, Any]]:
    """Precompute dense `(su_dev, H_rot_cpu, L_ldlq)` once per `hkey` group across all target bpw settings."""
    import torch

    grp_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    save_h_dict: dict[str, torch.Tensor] = {}
    for _pfx, hkey, sug, mod in l_specs:
        if hkey in grp_cache:
            continue
        if (lid, hkey) not in H_cpu:
            raise RuntimeError(
                f"Dense layer {lid} linear group {hkey!r} recorded 0 calibration tokens; "
                "refusing to fall back to identity Hessian while stamping used_hessian=true."
            )
        H_raw_cpu = H_cpu.pop((lid, hkey))
        if cfg.save_hessians_dir is not None:
            save_h_dict[hkey] = H_raw_cpu
        H_src = ov_h_down if (hkey == "mlp.down" and ov_h_down is not None) else H_raw_cpu
        H_raw = H_src.to(device=device, dtype=torch.float64)
        del H_raw_cpu
        orig_K = int(mod.weight.shape[-1])
        pad_K = pad_up(orig_K, 128)
        if pad_K != orig_K:
            dmean = float(H_raw.diagonal().mean().clamp_min(1e-12).item())
            H_pad = torch.eye(pad_K, dtype=torch.float64, device=device) * dmean
            H_pad[:orig_K, :orig_K] = H_raw
            del H_raw
            H_raw = H_pad
        su_dev = make_rademacher_su(pad_K, derive_layer_su_seed(cfg.seed, lid, f"L{lid}_{sug}"), device=device)
        H_rot = rotate_hessian_su_h128(H_raw, su_dev, H128)
        del H_raw
        if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        L_ldlq = compute_ldlq_factor_fp64(H_rot, damp=cfg.damp, block_size=cfg.block_ldl)
        grp_cache[hkey] = (su_dev, H_rot.cpu(), L_ldlq)
        del H_rot
        if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return grp_cache, save_h_dict


def quantize_dense_wave_layer(
    *,
    cfg: CalibrationConfig,
    enc: Any,
    lid: int,
    l_specs: list[tuple[str, str, str, Any]],
    H_cpu: dict[tuple[int, str], Any],
    H128: Any,
    device: Any,
    plan_objs: dict[str, dict[str, Any] | None],
    proj_ov_maps: dict[str, dict[tuple[int, str], tuple[int, int]]],
    make_prov: Callable[[str, int, str], ShardProvenance],
    layer_results: dict[str, dict[int, dict[str, Any]]],
    layer_mod: Any | None = None,
    progress: Any | None = None,
) -> None:
    """Precompute dense `(su_dev, H_rot, L_ldlq)` once per group and emit all target bpw shards."""
    import torch

    ov_weights: dict[str, Any] = {}
    ov_swt: dict[str, Any] = {}
    ov_h_down: Any | None = None
    if cfg.antithetic_mlp:
        ov_weights, ov_swt, ov_h_down = _prepare_antithetic_dense_mlp(
            l_specs, H_cpu.get((lid, "mlp.down")), layer_mod=layer_mod
        )
    dense_hmode = "dense_wave+antithetic_b128" if cfg.antithetic_mlp else "dense_wave"

    grp_cache, save_h_dict = _precompute_dense_group_cache(
        cfg=cfg, lid=lid, l_specs=l_specs, H_cpu=H_cpu, H128=H128, device=device, ov_h_down=ov_h_down
    )

    if cfg.save_hessians_dir is not None and save_h_dict:
        save_dense_layer_hessian(cfg.save_hessians_dir, lid, save_h_dict)
        del save_h_dict

    for rspec, odir in cfg.out_dirs.items():
        t_l = time.time()
        prov = make_prov(rspec, lid, dense_hmode)
        strict_proj = plan_objs[rspec] is not None and plan_objs[rspec].get("granularity") == "projection"
        shard_path = odir / f"model-utq-L{lid:03d}.safetensors"

        acc = LayerShardAccumulator()
        for pfx, hkey, sug, mod in l_specs:
            p_rx2, p_cid = _resolve_proj_rate_cb(
                lid=lid, pfx=pfx, rspec=rspec, rx2=prov.expected_rx2, cid=prov.expected_cid,
                cb_id_override=cfg.cb_id, proj_overrides=proj_ov_maps[rspec],
                strict_proj=strict_proj, exp_pr=prov.expected_proj_rates, exp_pc=prov.expected_proj_cbs,
            )
            su_dev, H_rot, L_ldlq = grp_cache[hkey]
            W_f32 = (
                ov_weights[pfx].to(device=device, dtype=torch.float32)
                if pfx in ov_weights
                else mod.weight.detach().to(device=device, dtype=torch.float32)
            )
            qres = _quantize_dense_precomputed(
                enc=enc, W=W_f32, su_dev=su_dev, H128=H128, H_rot=H_rot, d_L=L_ldlq,
                rate_x2=p_rx2, cb_id=p_cid, warm_steps=cfg.warm_steps,
                row_swt=ov_swt.get(pfx),
            )
            del W_f32
            acc.add_target(
                pfx, qres, rate_x2=p_rx2, cb_id=p_cid, su_group=sug,
                used_hessian=True, hessian_mode=dense_hmode, tensor_spec_cls=TensorWriteSpec,
            )

        layer_results[rspec][lid] = _emit_calibrated_layer_shard(
            shard_path=shard_path, lid=lid, rspec=rspec, prov=prov, acc=acc,
            hessian_mode=dense_hmode, shard_pool_dir=cfg.shard_pool_dir, t_l=t_l,
            block_ldl=cfg.block_ldl, log_tag=" [antithetic]" if ov_weights else "",
            progress=progress,
        )

    ov_weights.clear()
    ov_swt.clear()
    grp_cache.clear()
    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
