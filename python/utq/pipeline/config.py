# SPDX-License-Identifier: Apache-2.0
"""Configuration, backend selection, Hessian loading, and provenance wrappers for `utq.pipeline`."""
from __future__ import annotations

import pathlib
import platform
import sys
from dataclasses import dataclass
from typing import Any

from .._core.cuda_binders import require_cuda_compute_capability
from .._core.discovery import discover_layer_targets
from .._core.env import parse_quantize_device_spec
from .._core.shard import (
    ShardProvenance,
    hessian_source_fingerprint,
    parse_bpw_map,
    save_to_pool,
    verify_pool_shard_integrity,
)
from ..allocate import bpw_to_bpw_x2, extract_plan_assignments, load_utq_plan
from ..encode.math_ops import compute_heff_shrinkage
from ..encode.metal import is_apple_silicon_macos as _default_is_apple_silicon
from ..pack import (
    default_codebook_for_bpw_x2,
    inspect_utq_safetensors,
    valid_bpw_codebook,
    verify_utq_safetensors,
)


VALID_QUANTIZE_MODES: frozenset[str] = frozenset({"standard", "sequential"})


def resolve_quantize_mode(mode: str | None, preset: str | None = "balanced") -> str:
    """Resolve effective quantization mode (`--mode` overrides; `None` always defaults to `'standard'`)."""
    if mode is not None:
        cleaned = str(mode).strip().lower()
        if cleaned not in VALID_QUANTIZE_MODES:
            raise ValueError(
                f"Unsupported mode={mode!r} (expected one of {sorted(VALID_QUANTIZE_MODES)})"
            )
        return cleaned
    _ = preset
    return "standard"


@dataclass
class QuantizeConfig:
    model_dir: pathlib.Path
    out_dir: pathlib.Path
    bpw_spec: str = "2.5"
    codebook_id: int | None = None
    plan_path: pathlib.Path | None = None
    shard_pool_dir: pathlib.Path | None = None
    adapter: str = "auto"
    scope: str = "auto"
    gpus: list[int] | None = None
    layers: list[int] | None = None
    hessian_dir: pathlib.Path | None = None
    damp: float = 1e-3
    shrink_alpha: float = 50.0
    block_ldl: int = 8
    chunk_experts: int = 32
    warm_steps: int = 128
    seed: int = 0x55545131
    resume: bool = True
    allow_no_hessian: bool = False
    require_license: bool = True
    finalize: bool = True
    embed_rate: str | None = None
    lm_head_rate: str | None = None
    lm_head_hessian: pathlib.Path | None = None
    lm_head_fisher: pathlib.Path | None = None
    no_lm_head_fisher: bool = False
    antithetic_mlp: bool = False
    device: str | None = None
    dense_rate: str | float | None = None
    dense_hessian_dir: pathlib.Path | None = None
    exclude_proj: tuple[str, ...] = ()
    encoder: str = "builtin"
    encoder_opts: tuple[tuple[str, str], ...] = ()
    no_tui: bool = False
    progress_jsonl: pathlib.Path | None = None
    mode: str = "standard"
    deterministic: bool = False

    def __post_init__(self) -> None:
        if self.mode is None:
            self.mode = "standard"
        if self.mode not in VALID_QUANTIZE_MODES:
            raise ValueError(
                f"Unsupported QuantizeConfig.mode={self.mode!r} "
                f"(expected one of {sorted(VALID_QUANTIZE_MODES)})"
            )
        if not isinstance(self.deterministic, bool):
            raise ValueError(f"QuantizeConfig.deterministic must be a bool, got {self.deterministic!r}")


def _verify_pool_shard_integrity(pool_shard: pathlib.Path) -> bool:
    return verify_pool_shard_integrity(pool_shard, inspect_fn=inspect_utq_safetensors)


def _save_to_pool(shard_path: pathlib.Path, pool_shard: pathlib.Path) -> None:
    save_to_pool(shard_path, pool_shard, inspect_fn=inspect_utq_safetensors)


def _shard_matches_expected(
    shard_path: pathlib.Path,
    *,
    expected_rx2: int,
    expected_cid: int,
    expected_proj_rates: dict[str, int] | None,
    expected_proj_cbs: dict[str, int] | None,
    block_ldl: int,
    used_hessian: bool,
    hessian_fingerprint: str,
    seed: int,
    damp: float,
    warm_steps: int,
    model_dir_name: str,
    model_fingerprint: str,
    scope: str,
    adapter: str,
    encoder_tag: str,
    shrink_alpha: float | None = None,
    cal_docs: int | None = None,
    cal_len: int | None = None,
    cal_file_sha256: str | None = None,
    cal_shuffle_seed: int | None = None,
    weight_content_fp: str | None = None,
) -> bool:
    """Strict provenance check for safe `--resume` and `--shard-pool` reuse."""
    prov = ShardProvenance(
        expected_rx2=expected_rx2,
        expected_cid=expected_cid,
        expected_proj_rates=expected_proj_rates,
        expected_proj_cbs=expected_proj_cbs,
        block_ldl=block_ldl,
        used_hessian=used_hessian,
        hessian_fingerprint=hessian_fingerprint,
        seed=seed,
        damp=damp,
        warm_steps=warm_steps,
        model_dir_name=model_dir_name,
        model_fingerprint=model_fingerprint,
        scope=scope,
        adapter=adapter,
        encoder_tag=encoder_tag,
        shrink_alpha=shrink_alpha,
        cal_docs=cal_docs,
        cal_len=cal_len,
        cal_file_sha256=cal_file_sha256,
        cal_shuffle_seed=cal_shuffle_seed,
        weight_content_fp=weight_content_fp,
    )
    return prov.matches_shard(shard_path, verify_fn=verify_utq_safetensors)


def _is_apple_silicon() -> bool:
    pkg = sys.modules.get("utq.pipeline")
    fn = (
        getattr(pkg, "is_apple_silicon_macos", _default_is_apple_silicon)
        if pkg is not None
        else _default_is_apple_silicon
    )
    return bool(fn())


def _resolve_quantize_backend(
    device: str | None,
    gpus: list[int] | None,
    torch_mod: Any,
) -> tuple[str, list[int]]:
    """Resolve `(backend, gpu_ids)` where `backend` is `'cuda'` or `'metal'`."""
    kind, explicit_idx = parse_quantize_device_spec(device, gpus, flag="--device")

    if kind == "metal":
        if not _is_apple_silicon():
            raise RuntimeError(f"--device {device!r} requires Apple Silicon macOS 15+ (darwin/arm64)")
        return "metal", [0]
    if kind == "cuda":
        if explicit_idx is not None:
            return "cuda", [explicit_idx]
        eff_gpus = gpus if gpus else list(range(max(1, int(torch_mod.cuda.device_count()))))
        return "cuda", eff_gpus
    if gpus:
        return "cuda", gpus
    if torch_mod.cuda.is_available():
        return "cuda", list(range(max(1, int(torch_mod.cuda.device_count()))))
    if _is_apple_silicon():
        return "metal", [0]
    raise RuntimeError(
        "No supported GPU backend available for `--device auto`: CUDA is unavailable and this host is not "
        f"Apple Silicon macOS 15+ ({sys.platform}/{platform.machine()}). "
        "Run on an NVIDIA CUDA GPU (sm_80+, Linux/WSL2) or Apple Silicon macOS 15+."
    )


def _validate_cuda_gpu_set(gpus: list[int], torch_mod: Any) -> None:
    """Validate selected CUDA GPUs are >= sm_80 and homogeneous before building a single-SM encoder."""
    if not gpus:
        return
    caps: dict[int, tuple[int, int]] = {}
    for gid in gpus:
        cap = require_cuda_compute_capability(torch_mod, int(gid), context="utq quantize")
        if cap is not None:
            caps[int(gid)] = cap
    if len(set(caps.values())) > 1:
        summary = ", ".join(f"cuda:{gid}=sm_{maj}{mn}" for gid, (maj, mn) in caps.items())
        raise RuntimeError(
            f"Heterogeneous CUDA GPUs selected ({summary}); `utq quantize` builds a single-SM encoder "
            "binary per run. Pass `--gpus` with matching SM architectures or run one GPU per process."
        )


def _load_layer_hessians(
    hessian_dir: pathlib.Path | None,
    layer_idx: int,
    shrink_alpha: float,
    num_experts_hint: int | None = None,
    dense_hessian_dir: pathlib.Path | None = None,
    *, shapes_only: bool = False,
) -> dict[str, Any]:
    """Load per-layer Hessians from `.pt` dicts OR binary `L{li:02d}_{gu,dn}_f64.bin` + `hits_u64.bin` caches."""
    if hessian_dir is None and dense_hessian_dir is None:
        return {}
    import torch

    def _load_pt_dict(hdir: pathlib.Path) -> dict[str, Any] | None:
        for cand in (
            hdir / f"layer_{layer_idx:03d}.pt",
            hdir / f"layer_{layer_idx:02d}.pt",
            hdir / f"layer_{layer_idx}.pt",
            hdir / f"L{layer_idx:03d}_hessians.pt",
            hdir / f"L{layer_idx:02d}_hessians.pt",
            hdir / f"L{layer_idx}_hessians.pt",
        ):
            if cand.is_file():
                obj = torch.load(cand, map_location="meta" if shapes_only else "cpu", weights_only=True)
                if isinstance(obj, dict):
                    hits = obj.get("hits")
                    loaded: dict[str, Any] = {}
                    owners = [v.untyped_storage().data_ptr() for v in obj.values()
                              if isinstance(v, torch.Tensor) and not shapes_only]
                    for k, v in obj.items():
                        if k == "hits" and shapes_only:
                            continue
                        if isinstance(v, torch.Tensor) and v.ndim == 3 and hits is not None and not shapes_only:
                            unique = owners.count(v.untyped_storage().data_ptr()) == 1 and v.is_contiguous()
                            loaded[k] = compute_heff_shrinkage(v, hits, shrink_alpha=shrink_alpha, inplace=unique)
                        else:
                            loaded[k] = v
                    return loaded
        return None

    out: dict[str, Any] = {}
    if hessian_dir is not None:
        pt_out = _load_pt_dict(hessian_dir)
        if pt_out is not None:
            out.update(pt_out)
        else:
            hits_p = hessian_dir / f"L{layer_idx:02d}_hits_u64.bin"
            gu_p = hessian_dir / f"L{layer_idx:02d}_gu_f64.bin"
            dn_p = hessian_dir / f"L{layer_idx:02d}_dn_f64.bin"
            if hits_p.is_file() and (gu_p.is_file() or dn_p.is_file()):
                import numpy as np

                hits_np = np.fromfile(hits_p, dtype=np.uint64)
                E = int(hits_np.shape[0])
                if not E or hits_p.stat().st_size != E * 8:
                    raise ValueError(f"Invalid expert hit counts in {hits_p}")
                if num_experts_hint is not None and E != num_experts_hint:
                    raise ValueError(f"Hessian hits E={E} != model E={num_experts_hint} for L{layer_idx}")
                hits_t = torch.from_numpy(hits_np.astype(np.float64))
                if not shapes_only:
                    out["hits"] = hits_t
                for hkey, bp in (("gate_up", gu_p), ("down", dn_p)):
                    if bp.is_file():
                        size = bp.stat().st_size
                        K = int(round((size // (8 * E)) ** 0.5))
                        if E * K * K * 8 != size:
                            raise ValueError(f"Unexpected binary Hessian size {size} in {bp} for E={E}")
                        if shapes_only:
                            out[hkey] = torch.empty(E, K, K, device="meta")
                            continue
                        raw = np.fromfile(bp, dtype=np.float64)
                        h_raw = torch.from_numpy(raw.reshape(E, K, K))
                        out[hkey] = compute_heff_shrinkage(h_raw, hits_t, shrink_alpha=shrink_alpha, inplace=True)
                        del h_raw, raw

    if dense_hessian_dir is not None:
        d_out = _load_pt_dict(dense_hessian_dir)
        if d_out is not None:
            for k, v in d_out.items():
                out.setdefault(k, v)
    return out


def _resolve_dense_rate_cb(cfg: QuantizeConfig, plan_obj: dict[str, Any] | None) -> tuple[int | None, int | None]:
    """Validate optional `--dense-bpw` and resolve `(rate_x2, cb_id)`."""
    if cfg.dense_rate is None:
        return None, None
    if plan_obj is not None:
        raise ValueError("--dense-bpw cannot be combined with --plan")
    d_rx2 = bpw_to_bpw_x2(cfg.dense_rate)
    d_cid = int(cfg.codebook_id) if cfg.codebook_id is not None else default_codebook_for_bpw_x2(d_rx2)
    if not valid_bpw_codebook(d_rx2, d_cid):
        raise ValueError(f"--dense-bpw {0.5 * d_rx2:.1f} bpw incompatible with codebook_id={d_cid}")
    return d_rx2, d_cid


def _build_pipeline_layer_proj_maps(
    *,
    lid: int,
    effective_scope: str,
    adapter: Any,
    layer_rx2: int,
    layer_cid: int,
    dense_rx2: int | None,
    dense_cid: int | None,
    proj_overrides: dict[tuple[int, str], tuple[int, int]],
    cb_id: int | None,
    shapes: dict | None = None,
) -> tuple[dict[str, int] | None, dict[str, int] | None]:
    """Build exact per-projection `(rate_map, cb_map)` for planned or hybrid layers."""
    from .._core.target_coverage import apply_projection_overrides

    pr, pc = {}, {}
    if getattr(adapter, "name", "") == "nemochonk":
        for prefix, shape in adapter.target_shapes(lid).items():
            if shapes is not None:
                shapes[prefix] = shape
            use_pin = len(shape) == 2 and dense_rx2 is not None and dense_cid is not None
            pr[prefix], pc[prefix] = (dense_rx2, dense_cid) if use_pin else (layer_rx2, layer_cid)
        return apply_projection_overrides(lid, pr, pc, proj_overrides, cb_id)
    lp, keys, idx = getattr(adapter, "layer_prefix", None), getattr(adapter, "_keys", None), getattr(adapter, "index", None)
    tmeta = getattr(idx, "tensor_meta", None)
    if not (isinstance(lp, str) and isinstance(keys, set) and callable(tmeta)):
        return None, None
    for dt in discover_layer_targets(
        lid,
        lp,
        keys,
        tmeta,
        scope=effective_scope,
        config=getattr(adapter, "config", None) or None,
        exclude_proj=getattr(adapter, "exclude_proj", None),
    ):
        if shapes is not None:
            shapes[dt.prefix] = (dt.E, dt.N, dt.K) if dt.kind == "moe" else (dt.N, dt.K)
        if dt.kind == "dense" and dense_rx2 is not None and dense_cid is not None:
            pr[dt.prefix], pc[dt.prefix] = int(dense_rx2), int(dense_cid)
        else:
            pr[dt.prefix], pc[dt.prefix] = int(layer_rx2), int(layer_cid)
    return apply_projection_overrides(lid, pr, pc, proj_overrides, cb_id)


def _combine_layer_hessian_fp(
    cfg: QuantizeConfig, lid: int, hash_cache: dict[tuple[str, int, int], str]
) -> tuple[str, bool]:
    """Compute combined layer Hessian fingerprint across `--hessian-dir` and optional `--dense-hessian-dir`."""
    raw = hessian_source_fingerprint(cfg.hessian_dir, lid, cfg.shrink_alpha, hash_cache=hash_cache)
    if cfg.hessian_dir is not None and not cfg.allow_no_hessian and raw == "missing":
        raise FileNotFoundError(
            f"Missing required Hessian file for layer {lid} in {cfg.hessian_dir}; "
            "refusing silent fallback to RTN (pass --allow-rtn-fallback to allow RTN ablation)."
        )
    used_h = bool(cfg.hessian_dir is not None and raw != "missing")
    if cfg.dense_hessian_dir is not None:
        dh = hessian_source_fingerprint(cfg.dense_hessian_dir, lid, cfg.shrink_alpha, hash_cache=hash_cache)
        if not cfg.allow_no_hessian and dh == "missing":
            raise FileNotFoundError(f"Missing required dense Hessian file for layer {lid} in {cfg.dense_hessian_dir}")
        raw = f"{raw}|dense:{dh}"
        used_h = used_h or (dh != "missing")
    return raw, used_h


def _apply_antithetic_dense_targets(
    targets: list[Any],
    h_dict: dict[str, Any],
    index_keys: set[str] | None,
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Apply fail-closed bias-free antithetic MLP permutation + unit-space `row_swt` to a dense layer."""
    import torch

    from ..adapters.base import QuantTarget
    from ..encode.math_ops import pad_up
    from ..encode.weighting import apply_antithetic_mlp_permutation, compute_unit_row_swt

    if index_keys is None:
        return targets, {}, h_dict

    slots: dict[str, int] = {}
    for idx, tgt in enumerate(targets):
        if not isinstance(tgt.weight, torch.Tensor) or tgt.weight.ndim != 2:
            return targets, {}, h_dict
        if tgt.prefix.endswith(".mlp.gate_proj"):
            slots["gate"] = idx
        elif tgt.prefix.endswith(".mlp.up_proj"):
            slots["up"] = idx
        elif tgt.prefix.endswith(".mlp.down_proj"):
            slots["down"] = idx
    if len(slots) != 3:
        return targets, {}, h_dict

    tg, tu, td = targets[slots["gate"]], targets[slots["up"]], targets[slots["down"]]
    mlp_root = tg.prefix.rsplit(".", 1)[0] + "."
    if not (tu.prefix.startswith(mlp_root) and td.prefix.startswith(mlp_root)):
        return targets, {}, h_dict
    allowed_keys = {
        f"{tg.prefix}.weight",
        f"{tu.prefix}.weight",
        f"{td.prefix}.weight",
        f"{td.prefix}.bias",
    }
    for k in index_keys:
        if k.startswith(mlp_root) and k not in allowed_keys:
            return targets, {}, h_dict

    inter = int(tg.weight.shape[0])
    if int(tu.weight.shape[0]) != inter or int(td.weight.shape[1]) != inter:
        return targets, {}, h_dict

    h_dn = h_dict.get(td.hessian_key)
    if h_dn is not None and (
        not isinstance(h_dn, torch.Tensor)
        or h_dn.ndim != 2
        or tuple(int(x) for x in h_dn.shape) != (inter, inter)
    ):
        return targets, {}, h_dict
    h_dn_2d = h_dn
    w_gp, w_up, w_dp, h_dnp, imp_p, _ = apply_antithetic_mlp_permutation(tg.weight, tu.weight, td.weight, h_dn_2d)

    pad_n = pad_up(inter, 32)
    row_swt_map = {
        tg.prefix: compute_unit_row_swt(imp_p, torch.sqrt((w_gp.float() ** 2).mean(dim=-1)), pad_rows=pad_n),
        tu.prefix: compute_unit_row_swt(imp_p, torch.sqrt((w_up.float() ** 2).mean(dim=-1)), pad_rows=pad_n),
    }
    new_targets = list(targets)
    for role, w_p in (("gate", w_gp), ("up", w_up), ("down", w_dp)):
        orig_t = targets[slots[role]]
        new_targets[slots[role]] = QuantTarget(
            prefix=orig_t.prefix,
            weight=w_p,
            hessian_key=orig_t.hessian_key,
            shared_hessian=orig_t.shared_hessian,
            sign_group=orig_t.sign_group,
            rate_x2=orig_t.rate_x2,
            cb_id=orig_t.cb_id,
        )
    new_h = dict(h_dict)
    if h_dnp is not None:
        new_h[td.hessian_key] = h_dnp
    return new_targets, row_swt_map, new_h


def _prepare_plan_and_scope(
    cfg: QuantizeConfig, *, pv: bool = False,
) -> tuple[dict[str, Any] | None, str, list[int] | None]:
    plan_obj: dict[str, Any] | None = None
    effective_scope = cfg.scope
    if cfg.plan_path is not None:
        plan_obj = load_utq_plan(cfg.plan_path)
        plan_mname = str(plan_obj.get("model_dir_name") or "")
        if plan_mname and plan_mname != cfg.model_dir.name:
            raise ValueError(
                f"Plan {cfg.plan_path} was generated for model {plan_mname!r}, "
                f"refusing to apply to {cfg.model_dir.name!r}"
            )
        plan_scope = str(plan_obj.get("scope") or "")
        if plan_scope:
            if cfg.scope == "auto":
                effective_scope = plan_scope
            elif cfg.scope != plan_scope:
                raise ValueError(
                    f"Plan {cfg.plan_path} was generated for scope={plan_scope!r}, "
                    f"conflicting with --scope {cfg.scope!r}"
                )
    from ..adapters import is_nemochonk_model_dir
    from .._core.target_coverage import has_source, selected_targets

    nemo = cfg.adapter == "nemochonk" or (cfg.adapter == "auto" and is_nemochonk_model_dir(cfg.model_dir))
    selected = None
    if nemo:
        from ..adapters import NemoChonkAdapter
        selected = NemoChonkAdapter(cfg.model_dir, effective_scope, cfg.exclude_proj).validate_coverage(cfg.layers)
        if not selected:
            raise ValueError(f"No quantizable NemoChonk projections for scope={effective_scope!r}")
    elif has_source(cfg.model_dir) or plan_obj is not None:
        from ..allocate.discovery import validate_plan_targets
        rows = selected_targets(cfg.model_dir, effective_scope, cfg.layers, cfg.exclude_proj,
                                mode=cfg.mode, antithetic_mlp=cfg.antithetic_mlp, pv=pv)
        validate_plan_targets(plan_obj, rows, codebook=cfg.codebook_id,
                              subset=cfg.layers is not None and not cfg.finalize)
        if not pv:
            validate_captures(cfg, rows)
        selected = list(rows)
    return plan_obj, effective_scope, selected


def _resolve_plan_rates(
    cfg: QuantizeConfig,
    plan_obj: dict[str, Any] | None,
    layer_ids: list[int],
) -> tuple[list[int], dict[int, int], dict[int, int], dict[tuple[int, str], tuple[int, int]], str]:
    if plan_obj is None:
        return layer_ids, parse_bpw_map(cfg.bpw_spec, layer_ids), {}, {}, cfg.bpw_spec

    rate_map, plan_cb_map, proj_overrides = extract_plan_assignments(plan_obj)
    if cfg.layers is None:
        layer_ids = sorted(rate_map.keys())
    elif cfg.finalize and set(layer_ids) != set(rate_map.keys()):
        raise ValueError(
            f"Plan {cfg.plan_path} covers {len(rate_map)} layers, conflicting with --layers subset "
            f"({len(layer_ids)} layers) when finalizing; pass --no-finalize for multi-process sharding"
        )
    missing_l = [lid for lid in layer_ids if lid not in rate_map]
    if missing_l:
        raise ValueError(f"Plan {cfg.plan_path} missing requested layers: {missing_l[:10]}")
    if cfg.codebook_id is not None:
        if any(int(plan_cb_map[lid]) != int(cfg.codebook_id) for lid in layer_ids if lid in plan_cb_map):
            raise ValueError(
                f"--codebook-id {cfg.codebook_id} conflicts with codebook assignments in plan {cfg.plan_path}"
            )
        layer_set = set(layer_ids)
        if any(int(ocid) != int(cfg.codebook_id) for (ol, _), (_, ocid) in proj_overrides.items() if ol in layer_set):
            raise ValueError(
                f"--codebook-id {cfg.codebook_id} conflicts with per-projection codebook assignments in plan {cfg.plan_path}"
            )
    return layer_ids, rate_map, plan_cb_map, proj_overrides, str(plan_obj.get("rate_spec", "plan"))


def validate_captures(cfg, targets):
    """Validate every required group before a cache lookup or any encoder work."""
    if cfg.hessian_dir is None and cfg.dense_hessian_dir is None:
        return
    for lid, rows in targets.items():
        groups = _load_layer_hessians(cfg.hessian_dir, lid, cfg.shrink_alpha,
                                      dense_hessian_dir=cfg.dense_hessian_dir, shapes_only=True)
        if not groups and not cfg.allow_no_hessian:
            raise FileNotFoundError(f"Missing required Hessian file for layer {lid}. Recapture calibration.")
        for t in rows:
            gram = groups.get(t.hessian_key)
            if gram is None and cfg.allow_no_hessian:
                continue
            valid = [(t.K, t.K)]
            if t.kind == "moe":
                valid.append((t.E, t.K, t.K))
            if tuple(getattr(gram, "shape", ())) not in valid:
                raise ValueError(f"Missing or invalid Hessian {t.hessian_key} for {t.prefix}. Recapture calibration.")
        del groups
