# SPDX-License-Identifier: Apache-2.0
"""Complete and overlay `utq.v1` checkpoint loader for Apple Silicon MLX / `mlx-lm`.

Integrates with Apple `mlx-lm` (MIT License) model loading, sanitization, and
tokenizer pipelines while delegating overlay verification and containment to
`utq._core.overlay` (`POLICY_MLX`, keyword-only `allow_unverified_base` guard).
"""
from __future__ import annotations

import gc
import json
import pathlib
from typing import Any

from .._core.model_specs import config_has_ple_layers
from .._core.overlay import POLICY_MLX, OverlayBase, open_overlay_base
from .._core.paths import read_safetensors_header, require_safe_rel_path
from ..pack import verify_utq_dir
from ._loader_helpers import (
    _bind_tied_lm_head,
    _load_model_skeleton,
    _load_sanitized_passthrough,
    _load_tokenizer_or_processor,
    _validate_and_load_passthrough,
)
from ._state import _pkg
from .deepseek_v41 import (
    _get_utq_mlx_f32_head_cls,
    bind_ds41_grouped_woa,
    is_ds41_mtp_prefix,
    parse_woa_group_prefix,
)
from .embedding import _get_utq_mlx_embedding_cls
from .fused import bind_fused_part, fused_destination, validate_fusions
from .kernels import _configure_ultra_mlx_cmd_batch, _install_ultra_decode_stride, _install_ultra_qwen4_decode_stride
from .layout import _get_default_mlx_layout, transcode_to_lane_major
from .linear import _get_utq_mlx_linear_cls
from .mla_absorb import absorb_mla, mla_parent
from .module_paths import has_visual_modules, is_visual_prefix
from .moe import _get_utq_mlx_switch_glu_cls
from .per_expert import _bind_completed_moe_triplet, _bind_per_expert_moe_triplet
from .siblings import _wire_sibling_groups
from .skeleton import (
    _get_mlx_submodule,
    _group_moe_triplets,
    _infer_model_dtype,
    _resolve_mlx_moe_module_path,
    _resolve_mlx_module_path,
    _resolve_model_dir,
    _set_mlx_submodule,
)
from .vlm import (
    finalize_mlx_vlm_after_eval,
    load_mlx_vlm_skeleton,
    read_mlx_raw_config,
    should_use_mlx_vlm,
)


def load_mlx_model(
    repo_or_dir: str | pathlib.Path,
    *,
    base_dir: str | pathlib.Path | None = None,
    engram_dir: str | pathlib.Path | None = None,
    allow_unverified_base: bool = False,
    revision: str | None = None,
    tokenizer_config: dict[str, Any] | None = None,
    model_config: dict[str, Any] | None = None,
    dtype: Any = None,
    return_config: bool = False,
    trust_remote_code: bool = False,
    chunk_m: int = 64,
    materialize_embedding: bool = False,
    distributed_group: Any = None,
    backend: str = "auto",
) -> Any:
    """Load a `utq.v1` checkpoint (`complete` or `overlay`) into `mlx-lm` or `mlx-vlm`."""
    _configure_ultra_mlx_cmd_batch()
    pkg = _pkg()
    mx, nn = pkg._require_mlx()

    mdir = _resolve_model_dir(repo_or_dir, revision=revision)
    ver = verify_utq_dir(mdir, strict_utq=True, strict_align=False)
    pkg_mode = ver["packaging_mode"]
    utq_cfg = json.loads((mdir / "utq_config.json").read_text(encoding="utf-8"))
    idx_data = json.loads((mdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data.get("weight_map", {})
    tensors_cfg: dict[str, dict[str, Any]] = utq_cfg["tensors"]

    overlay: OverlayBase | None = None
    base_path: pathlib.Path | None = None
    if pkg_mode == "overlay":
        if base_dir is not None and not pathlib.Path(base_dir).expanduser().is_dir():
            raise ValueError(
                f"Overlay UTQ checkpoint {mdir} received base_dir={base_dir!r}, "
                "which does not exist or is not a directory."
            )
        overlay = open_overlay_base(
            mdir,
            utq_cfg,
            explicit_base_dir=base_dir,
            allow_unverified_base=allow_unverified_base,
            policy=POLICY_MLX,
        )
        base_path = overlay.base_dir
    elif pkg_mode != "complete":
        raise ValueError(
            f"{mdir} has unsupported packaging_mode={pkg_mode!r}; expected 'complete' or 'overlay'."
        )

    raw_cfg = read_mlx_raw_config(mdir, base_path, model_config)
    use_vlm = should_use_mlx_vlm(raw_cfg, backend=backend)
    vlm_model_class: Any = None
    vlm_model_config: Any = None
    ple_source_dir: pathlib.Path | None = None
    if use_vlm:
        model, vlm_model_class, vlm_model_config, config, ple_source_dir = load_mlx_vlm_skeleton(
            mdir, base_path, raw_cfg, trust_remote_code=trust_remote_code
        )
    else:
        model, config = _load_model_skeleton(
            mdir, base_path, model_config, trust_remote_code, config=raw_cfg
        )
    object.__setattr__(model, "_utq_mlx_backend", "mlx_vlm" if use_vlm else "mlx_lm")
    out_dtype = dtype if dtype is not None else _infer_model_dtype(config, mx)

    skel_has_visual = has_visual_modules(model)
    active_tensors = {k: v for k, v in tensors_cfg.items() if skel_has_visual or not is_visual_prefix(k)}
    # Fail closed early on malformed or incomplete MoE triplets before loading any shards
    moe_groups = _group_moe_triplets(active_tensors)
    moe_pfx_to_group: dict[str, tuple[str, str]] = {}
    for parent_pfx, roles in moe_groups.items():
        for role, pfx in roles.items():
            moe_pfx_to_group[pfx] = (parent_pfx, role)

    lm_obj = getattr(model, "language_model", None)
    is_ds41 = str(config.get("model_type") or "") in ("deepseek_v41", "deepseek_v4")
    ds41_n_layers = len(getattr(lm_obj, "layers", ())) or int(config.get("num_hidden_layers") or 40)
    has_mtp = hasattr(lm_obj, "mtp") if lm_obj is not None else False
    moe_parent_to_modpath: dict[str, str] = {}
    for parent_pfx in sorted(moe_groups):
        if is_ds41 and not has_mtp and is_ds41_mtp_prefix(parent_pfx, n_layers=ds41_n_layers):
            continue
        mod_path = _resolve_mlx_moe_module_path(model, parent_pfx)
        if mod_path is None:
            raise KeyError(
                f"UTQ MoE experts group {parent_pfx!r} does not match any SwitchGLU module in MLX "
                f"model skeleton ({config.get('model_type')})"
            )
        moe_parent_to_modpath[parent_pfx] = mod_path

    utq_owned_modpaths: set[str] = set()
    for mp in moe_parent_to_modpath.values():
        utq_owned_modpaths.update((mp, f"{mp}.gate_proj", f"{mp}.up_proj", f"{mp}.down_proj"))
    fused_paths: dict[str, str] = {}
    mla_paths: dict[str, str] = {}
    direct_paths: dict[str, str] = {}
    for pfx, tinfo in active_tensors.items():
        if str(tinfo.get("kind")) == "moe":
            continue
        if is_ds41 and not has_mtp and is_ds41_mtp_prefix(pfx, n_layers=ds41_n_layers):
            continue
        woa_g = parse_woa_group_prefix(pfx, n_layers=ds41_n_layers) if is_ds41 else None
        mp = _resolve_mlx_module_path(model, woa_g[0] if woa_g is not None else pfx)
        if mp is not None:
            if mp in utq_owned_modpaths and woa_g is None:
                raise ValueError(f"Multiple UTQ tensors target {mp!r} (including {pfx!r})")
            direct_paths[pfx] = mp
            utq_owned_modpaths.add(mp)
        elif tinfo["kind"] == "dense" and (dest := fused_destination(model, pfx)) is not None:
            fused_paths[pfx] = dest
        elif tinfo["kind"] == "dense" and (parent := mla_parent(model, pfx)) is not None:
            if any(parent + "." + key in utq_owned_modpaths for key in ("embed_q", "unembed_out")):
                raise ValueError(f"Conflicting UTQ tensors for {parent!r} latent attention")
            mla_paths[pfx] = parent
            utq_owned_modpaths.update((parent + ".embed_q", parent + ".unembed_out"))
        else:
            raise KeyError(f"UTQ tensor {pfx!r} not found in MLX model skeleton ({config.get('model_type')})")
    validate_fusions(fused_paths, utq_owned_modpaths)
    utq_owned_modpaths.update(fused_paths.values())

    # 1. Load & sanitize all non-UTQ / passthrough tensors (binding FP8 / NF4 PLE & Engram before mx.load/sanitize)
    model, sanitized_passthrough, aux_param_keys = _load_sanitized_passthrough(
        mx,
        model,
        mdir=mdir,
        utq_cfg=utq_cfg,
        weight_map=weight_map,
        tensors_cfg=tensors_cfg,
        moe_groups=moe_groups,
        utq_owned_modpaths=utq_owned_modpaths,
        overlay=overlay,
        base_path=base_path,
        config=config,
        raw_cfg=raw_cfg,
        use_vlm=use_vlm,
        skel_has_visual=skel_has_visual,
        vlm_model_class=vlm_model_class,
        vlm_model_config=vlm_model_config,
        out_dtype=out_dtype,
        is_ds41=is_ds41,
        engram_dir=engram_dir,
    )

    # 2. Group UTQ tensors by shard so each shard is opened once and freed promptly
    by_shard: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for pfx, tinfo in active_tensors.items():
        by_shard.setdefault(str(tinfo["shard"]), []).append((pfx, tinfo))

    utq_linear_cls = _get_utq_mlx_linear_cls()
    utq_embed_cls = _get_utq_mlx_embedding_cls()
    utq_switch_glu_cls = _get_utq_mlx_switch_glu_cls() if moe_groups else None
    loaded_param_keys: set[str] = set(aux_param_keys)
    tied_embed_state: dict[str, Any] | None = None
    pending_moe: dict[str, dict[str, dict[str, Any]]] = {}
    pending_fused: dict[str, dict[str, Any]] = {}
    pending_woa: dict[str, dict[int, Any]] = {}

    for shard_name, entries in by_shard.items():
        shard_path = require_safe_rel_path(mdir, shard_name, "utq shard")
        hdr, _, _ = read_safetensors_header(shard_path)
        meta = hdr.get("__metadata__", {}) or {}
        shard_su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
        shard_orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))

        shard_tensors = mx.load(str(shard_path))
        shared_su_cache: dict[str, Any] = {}
        shard_linears: list[tuple[str, Any]] = []

        for pfx, tinfo in entries:
            kind = str(tinfo["kind"])
            is_pe = bool(tinfo.get("per_expert")) or (f"{pfx}.trellis_flat" in shard_tensors)
            cid = -1 if is_pe else int(tinfo["codebook_id"])
            orig_sh = tinfo.get("orig_shape") or shard_orig_shapes.get(pfx)

            woa_g: tuple[str, int] | None = None
            if kind == "moe":
                parent_pfx, role = moe_pfx_to_group[pfx]
                if parent_pfx not in moe_parent_to_modpath:
                    continue
            else:
                if is_pe:
                    raise ValueError(f"{pfx}: per_expert_bpw is only supported for kind='moe'")
                if is_ds41 and not has_mtp and is_ds41_mtp_prefix(pfx, n_layers=ds41_n_layers):
                    continue
                woa_g = parse_woa_group_prefix(pfx, n_layers=ds41_n_layers) if (is_ds41 and kind == "dense") else None

            sr_key = f"{pfx}.scales"
            if sr_key not in shard_tensors:
                raise KeyError(f"{pfx}: missing .scales in {shard_name}")
            sr = shard_tensors.pop(sr_key)

            cfg_alias = tinfo.get("signs_alias")
            shard_alias = shard_su_aliases.get(pfx)
            if cfg_alias is not None and shard_alias is not None and cfg_alias != shard_alias:
                raise ValueError(
                    f"{pfx}: utq_config signs_alias={cfg_alias!r} disagrees with shard signs_alias_json={shard_alias!r}"
                )
            su_key = f"{pfx}.signs" if f"{pfx}.signs" in shard_tensors else (shard_alias or cfg_alias)
            if not su_key or su_key not in shard_tensors:
                raise KeyError(f"{pfx}: missing same-shard signs tensor {su_key!r} in {shard_name}")
            su = shared_su_cache.get(su_key)
            if su is None:
                su = shard_tensors[su_key]
                shared_su_cache[su_key] = su

            if kind == "moe":
                assert utq_switch_glu_cls is not None
                grp_state = pending_moe.setdefault(parent_pfx, {})
                if is_pe:
                    tf_key, er_key, ec_key = f"{pfx}.trellis_flat", f"{pfx}.expert_bpw_x2", f"{pfx}.expert_codebook_id"
                    if tf_key not in shard_tensors or er_key not in shard_tensors or ec_key not in shard_tensors:
                        raise KeyError(f"{pfx}: missing per-expert tensors in {shard_name}")
                    tf = shard_tensors.pop(tf_key)
                    er = shard_tensors.pop(er_key)
                    ec = shard_tensors.pop(ec_key)
                    mx.eval(tf, er, ec, sr, su)
                    grp_state[role] = {
                        "per_expert": True, "trellis_flat": tf, "expert_bpw_x2": er,
                        "expert_codebook_id": ec, "s_row": sr, "s_u": su, "orig_shape": orig_sh,
                    }
                    del tf
                else:
                    tw_key = f"{pfx}.trellis"
                    if tw_key not in shard_tensors:
                        raise KeyError(f"{pfx}: missing .trellis in {shard_name}")
                    tw = shard_tensors.pop(tw_key)
                    mx.eval(tw, sr, su)
                    grp_state[role] = {"trellis": tw, "s_row": sr, "s_u": su, "cb_id": cid, "orig_shape": orig_sh}
                    del tw
                if len(grp_state) == 3:
                    if any(st.get("per_expert") for st in grp_state.values()):
                        _bind_per_expert_moe_triplet(
                            mx, model, parent_pfx, moe_parent_to_modpath[parent_pfx],
                            grp_state, sanitized_passthrough, loaded_param_keys,
                        )
                    else:
                        if _get_default_mlx_layout() == "lane_major":
                            for st in grp_state.values():
                                st["trellis"] = transcode_to_lane_major(st["trellis"])
                        _bind_completed_moe_triplet(
                            mx, model, parent_pfx, moe_parent_to_modpath[parent_pfx],
                            grp_state, utq_switch_glu_cls, sanitized_passthrough, loaded_param_keys,
                        )
                    del pending_moe[parent_pfx]
                    grp_state.clear()
                    del grp_state
                continue

            tw_key = f"{pfx}.trellis"
            if tw_key not in shard_tensors:
                raise KeyError(f"{pfx}: missing .trellis in {shard_name}")
            tw = shard_tensors.pop(tw_key)

            if pfx in fused_paths:
                lin = utq_linear_cls(tw, sr, su, codebook_id=cid, orig_shape=orig_sh, chunk_m=chunk_m)
                bind_fused_part(
                    mx, model, fused_paths[pfx], pfx, lin, pending_fused, sanitized_passthrough, loaded_param_keys
                )
                del tw
                continue
            if pfx in mla_paths:
                weight = pkg.dequantize_utq_mlx(tw, sr, su, codebook_id=cid, orig_shape=orig_sh, out_dtype=out_dtype)
                absorb_mla(mx, model, mla_paths[pfx], weight, loaded_param_keys)
                del tw, weight
                continue
            mod_path = direct_paths[pfx]
            target_mod = _get_mlx_submodule(model, mod_path)
            if kind == "dense":
                if woa_g is not None:
                    lin = utq_linear_cls(tw, sr, su, codebook_id=cid, orig_shape=orig_sh, chunk_m=chunk_m)
                    del tw
                    pending_woa.setdefault(mod_path, {})[woa_g[1]] = lin
                    continue
                if not hasattr(target_mod, "weight"):
                    raise TypeError(f"Target module {mod_path!r} for UTQ dense tensor {pfx!r} has no .weight")
                exp_shape = tuple(int(d) for d in target_mod.weight.shape)
                bias_t = sanitized_passthrough.pop(f"{mod_path}.bias", None)
                lin = utq_linear_cls(tw, sr, su, codebook_id=cid, orig_shape=orig_sh, bias=bias_t, chunk_m=chunk_m)
                del tw
                got_shape = (lin.out_features, lin.in_features)
                if got_shape != exp_shape:
                    raise ValueError(f"UTQ linear {pfx!r} ({mod_path}) shape {got_shape} != model skeleton {exp_shape}")
                if type(target_mod).__name__ == "ParallelHead":
                    _set_mlx_submodule(model, mod_path, _get_utq_mlx_f32_head_cls()(lin))
                    loaded_param_keys.update(
                        (f"{mod_path}.proj.trellis", f"{mod_path}.proj.s_row", f"{mod_path}.proj.s_u")
                    )
                else:
                    _set_mlx_submodule(model, mod_path, lin)
                    shard_linears.append((mod_path, lin))
                    loaded_param_keys.update((f"{mod_path}.trellis", f"{mod_path}.s_row", f"{mod_path}.s_u"))
                mx.eval(lin.trellis, lin.s_row, lin.s_u)
                if bias_t is not None:
                    loaded_param_keys.add(f"{mod_path}.bias")
                    mx.eval(lin.bias)
            elif kind == "embedding":
                if not isinstance(target_mod, nn.Embedding):
                    raise TypeError(
                        f"Target module {mod_path!r} for UTQ embedding {pfx!r} is {type(target_mod).__name__}, "
                        "expected mlx.nn.Embedding"
                    )
                exp_shape = tuple(int(d) for d in target_mod.weight.shape)
                eff_mat_emb = bool(materialize_embedding) or config_has_ple_layers(raw_cfg)
                if eff_mat_emb:
                    emb_w = pkg.dequantize_utq_mlx(
                        tw, sr, su, codebook_id=cid, orig_shape=orig_sh, out_dtype=out_dtype
                    )
                    if tuple(int(d) for d in emb_w.shape) != exp_shape:
                        raise ValueError(f"UTQ embedding {pfx!r} ({mod_path}) shape {emb_w.shape} != {exp_shape}")
                    mx.eval(emb_w)
                    target_mod.weight = emb_w
                    loaded_param_keys.add(f"{mod_path}.weight")
                    mx.clear_cache()
                else:
                    emb = utq_embed_cls(
                        tw, sr, su, codebook_id=cid, orig_shape=orig_sh,
                        out_dtype=out_dtype, chunk_m=chunk_m, strict_bounds="prefill",
                    )
                    del tw
                    if (emb.num_embeddings, emb.dims) != exp_shape:
                        raise ValueError(f"UTQ embedding {pfx!r} ({mod_path}) shape != {exp_shape}")
                    _set_mlx_submodule(model, mod_path, emb)
                    loaded_param_keys.update((f"{mod_path}.trellis", f"{mod_path}.s_row", f"{mod_path}.s_u"))
                    mx.eval(emb.trellis, emb.s_row, emb.s_u)
                if tinfo.get("tied_weights") is True:
                    tied_embed_state = {
                        "trellis": tw if eff_mat_emb else emb.trellis,
                        "s_row": sr if eff_mat_emb else emb.s_row,
                        "s_u": su if eff_mat_emb else emb.s_u,
                        "cb_id": cid,
                        "orig_shape": orig_sh,
                    }
            else:
                raise NotImplementedError(f"UTQ tensor {pfx!r} has unsupported kind={kind!r} for MLX")

        _wire_sibling_groups(shard_linears, model=model)
        del shard_linears, shard_tensors, shared_su_cache
        # Flush transient pre-transcode shard buffers immediately so callers that
        # raise MLX's cache limit (e.g. oMLX) do not retain ~2x model weight RAM.
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        mx.clear_cache()

    if pending_fused:
        raise ValueError(f"Incomplete UTQ fused projection(s): {sorted(pending_fused)}")
    if pending_moe:
        raise ValueError(f"Incomplete UTQ MoE triplet(s) after loading shards: {sorted(pending_moe.keys())}")
    bind_ds41_grouped_woa(mx, model, pending_woa, loaded_param_keys)
    _bind_tied_lm_head(
        mx, nn, model, tied_embed_state, utq_linear_cls, sanitized_passthrough, loaded_param_keys, chunk_m=chunk_m
    )

    # 3. Strict completeness & shape validation for all remaining passthrough parameters
    _validate_and_load_passthrough(
        model, mdir, sanitized_passthrough, loaded_param_keys, skel_has_visual=skel_has_visual
    )
    sanitized_passthrough.clear()
    model.eval()
    if distributed_group is not None and int(distributed_group.size()) > 1:
        pkg.shard_utq_mlx_model(model, distributed_group)
    else:
        mx.eval(model.parameters())
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        mx.clear_cache()
        gc.collect()
    if use_vlm and ple_source_dir is not None:
        finalize_mlx_vlm_after_eval(model, ple_source_dir)
        if config.get("model_type") in ("qwen4_moe", "qwen4_exp"):
            _install_ultra_qwen4_decode_stride(mx, model=model)
            from .exact_verify import _preserve_qwen4_prefill

            _preserve_qwen4_prefill(model)

    if distributed_group is None and config.get("model_type") not in ("qwen4_moe", "qwen4_exp"):
        _install_ultra_decode_stride(mx, model)
        if not use_vlm:
            from .shared_expert import install_shared_experts

            install_shared_experts(model, utq_linear_cls, nn.Linear)

    tokenizer = _load_tokenizer_or_processor(
        model,
        mdir=mdir,
        base_path=base_path,
        config=config,
        use_vlm=use_vlm,
        tokenizer_config=tokenizer_config,
        trust_remote_code=trust_remote_code,
    )
    return (model, tokenizer, config) if return_config else (model, tokenizer)


def load_mlx_vlm_model(repo_or_dir: str | pathlib.Path, **kwargs: Any) -> Any:
    """Load a `utq.v1` VLM / offloaded-table checkpoint explicitly via `mlx-vlm`."""
    kwargs["backend"] = "mlx_vlm"
    return load_mlx_model(repo_or_dir, **kwargs)


load = load_mlx_model
