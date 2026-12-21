# SPDX-License-Identifier: Apache-2.0
"""Complete and overlay `utq.v1` checkpoint loader for Apple Silicon MLX / `mlx-lm`.

Integrates with Apple `mlx-lm` (MIT License) model loading, sanitization, and
tokenizer pipelines while delegating overlay verification and containment to
`utq._core.overlay` (`POLICY_MLX`, keyword-only `allow_unverified_base` guard).
"""
from __future__ import annotations

import gc
import importlib.util
import json
import pathlib
from typing import Any

from .._core.model_specs import is_mtp_key, is_visual_key
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR, POLICY_MLX, OverlayBase, open_overlay_base
from .._core.paths import read_safetensors_header, require_safe_rel_path
from ..pack import verify_utq_dir
from ._state import _pkg
from .embedding import _get_utq_mlx_embedding_cls
from .kernels import _configure_ultra_mlx_cmd_batch, _install_ultra_qwen4_decode_stride
from .layout import _get_default_mlx_layout, transcode_to_lane_major
from .linear import _get_utq_mlx_linear_cls
from .moe import _get_utq_mlx_switch_glu_cls
from .per_expert import _bind_completed_moe_triplet, _bind_per_expert_moe_triplet
from .aux_bind import bind_mlx_aux_passthrough
from .ple_fp8 import prepare_mlx_ple_offload
from .siblings import _wire_sibling_groups
from .skeleton import (
    _apply_mlx_base_quantization,
    _get_mlx_submodule,
    _group_moe_triplets,
    _infer_model_dtype,
    _is_sanitized_key_superseded,
    _load_overlay_base_tensors,
    _resolve_mlx_moe_module_path,
    _resolve_mlx_module_path,
    _resolve_model_dir,
    _set_mlx_submodule,
)
from .vlm import (
    finalize_mlx_vlm_after_eval,
    load_mlx_vlm_processor,
    load_mlx_vlm_skeleton,
    read_mlx_raw_config,
    sanitize_mlx_vlm_weights,
    should_use_mlx_vlm,
)

_OVERLAY_SUBDIRS = (OVERLAY_BUNDLED_SUBDIR,)


def _load_model_skeleton(
    mdir: pathlib.Path,
    base_path: pathlib.Path | None,
    model_config: dict[str, Any] | None,
    trust_remote_code: bool,
    *,
    config: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    from mlx_lm.utils import _get_classes

    cfg = dict(config) if config is not None else read_mlx_raw_config(mdir, base_path, model_config)
    if (model_file := cfg.get("model_file")) is not None:
        if not trust_remote_code:
            raise ValueError(
                f"The model at {mdir} requires executing custom module {model_file!r}; "
                "pass trust_remote_code=True to allow."
            )
        if base_path is not None and (base_path / str(model_file)).is_file():
            mf_path = require_safe_rel_path(
                base_path, str(model_file), "base model_file", allowed_snapshot_subdirs=_OVERLAY_SUBDIRS
            )
        else:
            mf_path = require_safe_rel_path(mdir, str(model_file), "utq model_file")
        spec = importlib.util.spec_from_file_location("custom_model", mf_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load custom model_file {mf_path}")
        arch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(arch)
        model_class, model_args_class = arch.Model, arch.ModelArgs
    else:
        model_class, model_args_class = _get_classes(cfg)

    model_args = model_args_class.from_dict(cfg)
    return model_class(model_args), cfg


def load_mlx_model(
    repo_or_dir: str | pathlib.Path,
    *,
    base_dir: str | pathlib.Path | None = None,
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
    from mlx.utils import tree_flatten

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

    # Fail closed early on malformed or incomplete MoE triplets before loading any shards
    moe_groups = _group_moe_triplets(tensors_cfg)
    moe_pfx_to_group: dict[str, tuple[str, str]] = {}
    for parent_pfx, roles in moe_groups.items():
        for role, pfx in roles.items():
            moe_pfx_to_group[pfx] = (parent_pfx, role)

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

    moe_parent_to_modpath: dict[str, str] = {}
    for parent_pfx in sorted(moe_groups):
        if is_visual_key(parent_pfx):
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
        utq_owned_modpaths.add(mp)
        utq_owned_modpaths.add(f"{mp}.gate_proj")
        utq_owned_modpaths.add(f"{mp}.up_proj")
        utq_owned_modpaths.add(f"{mp}.down_proj")
    for pfx, tinfo in tensors_cfg.items():
        if str(tinfo.get("kind")) == "moe" or is_visual_key(pfx):
            continue
        mp = _resolve_mlx_module_path(model, pfx)
        if mp is not None:
            utq_owned_modpaths.add(mp)

    # 1. Load & sanitize all non-UTQ / passthrough tensors (binding FP8 / NF4 PLE before mx.load/sanitize)
    passthrough_shards: list[str] = list(utq_cfg.get("passthrough_shards") or [])
    if not passthrough_shards and base_path is None:
        utq_shard_set = {str(t["shard"]) for t in tensors_cfg.values()}
        passthrough_shards = sorted({str(s) for s in weight_map.values() if str(s) not in utq_shard_set})

    pt_shard_paths = [require_safe_rel_path(mdir, ps, "utq passthrough shard") for ps in passthrough_shards]
    for ps_path in pt_shard_paths:
        if not ps_path.is_file():
            raise FileNotFoundError(f"Missing passthrough shard: {ps_path}")

    fp8_ple_skip_files: set[pathlib.Path] = set()
    fp8_ple_skip_keys: set[str] = set()
    utq_req_feats = set(utq_cfg.get("required_features") or ())
    has_aux_feats = bool(utq_req_feats & {"int8_gs64", "nf4_ple_gs64", "nf4_mtp_gs64"})
    if overlay is not None and has_aux_feats:
        raise ValueError("Auxiliary passthrough features (int8_gs64/nf4_ple_gs64/nf4_mtp_gs64) require packaging_mode='complete'")
    cand_ple_paths = (list(overlay.shards) if overlay is not None else []) + pt_shard_paths
    if cand_ple_paths:
        from ..pack.ple_fp8 import is_ple_ngram_tensor_key

        utq_shards_sz = sum(
            (mdir / str(sn)).stat().st_size for sn in {str(t["shard"]) for t in tensors_cfg.values()}
            if (mdir / str(sn)).is_file()
        )
        mtp_set = set(utq_cfg.get("nf4_mtp_gs64_tensors") or ())
        non_ple_pt_sz = 0
        mtp_expand_sz = 0
        for sp in pt_shard_paths:
            if not sp.is_file():
                continue
            hdr, _, _ = read_safetensors_header(sp)
            for k, tinfo in hdr.items():
                if k == "__metadata__" or not isinstance(tinfo, dict) or is_ple_ngram_tensor_key(k):
                    continue
                offs = tinfo.get("data_offsets") or [0, 0]
                span = max(0, int(offs[1]) - int(offs[0]))
                non_ple_pt_sz += span
                if k in mtp_set:
                    # Packed NF4 (0.5 B/elem) expands to 2 B/elem (BF16/F16) or 4 B/elem (F32)
                    mtp_expand_sz += span * (8 if out_dtype == mx.float32 else 4)
        rem_budget_bytes = utq_shards_sz + non_ple_pt_sz + mtp_expand_sz
        fp8_ple_skip_files, fp8_ple_skip_keys = prepare_mlx_ple_offload(
            model, cand_ple_paths, out_dtype=out_dtype,
            extra_required_bytes=rem_budget_bytes, allow_nf4=(overlay is None),
        )

    raw_passthrough: dict[str, Any] = {}
    if overlay is not None:
        raw_passthrough.update(
            _load_overlay_base_tensors(
                mx,
                overlay,
                set(tensors_cfg.keys()),
                set(moe_groups.keys()),
                utq_owned_modpaths,
                skip_files=fp8_ple_skip_files,
                skip_keys=fp8_ple_skip_keys,
            )
        )

    for ps_path in pt_shard_paths:
        if ps_path in fp8_ple_skip_files:
            continue
        loaded_pt = mx.load(str(ps_path))
        if fp8_ple_skip_keys:
            for k, v in loaded_pt.items():
                if k not in fp8_ple_skip_keys:
                    raw_passthrough[k] = v
        else:
            raw_passthrough.update(loaded_pt)

    # Additive `int8_gs64` linears bind directly; `nf4_mtp_gs64` dequantizes only for MTP-owning skeletons.
    aux_param_keys = bind_mlx_aux_passthrough(model, raw_passthrough, utq_cfg, out_dtype) if overlay is None else set()
    i8_dt, u8_dt = getattr(mx, "int8", None), getattr(mx, "uint8", None)
    for k, v in raw_passthrough.items():
        if i8_dt is not None and v.dtype == i8_dt:
            raise ValueError(f"Undeclared int8 passthrough tensor {k!r} not listed in int8_gs64_tensors")
        if u8_dt is not None and v.dtype == u8_dt and (".ple.ple_embedding.ngram_embedding." in k or k.startswith("mtp.")):
            raise ValueError(f"Undeclared uint8 auxiliary passthrough tensor {k!r}")
    if use_vlm:
        sanitized_passthrough = sanitize_mlx_vlm_weights(model, vlm_model_class, vlm_model_config, raw_passthrough)
    else:
        if (
            str(config.get("model_type") or "") == "qwen3_vl_moe"
            and any(mp == "lm_head" or mp.endswith(".lm_head") for mp in utq_owned_modpaths)
            and "lm_head.weight" not in raw_passthrough
        ):
            raw_passthrough["lm_head.weight"] = mx.zeros((1,), dtype=out_dtype)
        sanitized_passthrough = (
            dict(model.sanitize(raw_passthrough)) if hasattr(model, "sanitize") else dict(raw_passthrough)
        )
    raw_passthrough.clear()

    # Run superseded-key filtering defensively in BOTH complete and overlay modes
    sanitized_passthrough = {
        k: v for k, v in sanitized_passthrough.items() if not _is_sanitized_key_superseded(k, utq_owned_modpaths)
    }
    if base_path is not None:
        model, sanitized_passthrough = _apply_mlx_base_quantization(
            model, config, sanitized_passthrough, utq_owned_modpaths
        )

    # 2. Group UTQ tensors by shard so each shard is opened once and freed promptly
    by_shard: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for pfx, tinfo in tensors_cfg.items():
        by_shard.setdefault(str(tinfo["shard"]), []).append((pfx, tinfo))

    utq_linear_cls = _get_utq_mlx_linear_cls()
    utq_embed_cls = _get_utq_mlx_embedding_cls()
    utq_switch_glu_cls = _get_utq_mlx_switch_glu_cls() if moe_groups else None
    loaded_param_keys: set[str] = set(aux_param_keys)
    tied_embed_state: dict[str, Any] | None = None
    pending_moe: dict[str, dict[str, dict[str, Any]]] = {}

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

            if kind == "moe":
                parent_pfx, role = moe_pfx_to_group[pfx]
                if parent_pfx not in moe_parent_to_modpath:
                    continue
            else:
                if is_pe:
                    raise ValueError(f"{pfx}: per_expert_bpw is only supported for kind='moe'")
                mod_path = _resolve_mlx_module_path(model, pfx)
                if mod_path is None:
                    if is_visual_key(pfx):
                        continue
                    raise KeyError(f"UTQ tensor {pfx!r} not found in MLX model skeleton ({config.get('model_type')})")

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

            target_mod = _get_mlx_submodule(model, mod_path)
            if kind == "dense":
                if not hasattr(target_mod, "weight"):
                    raise TypeError(f"Target module {mod_path!r} for UTQ dense tensor {pfx!r} has no .weight")
                exp_shape = tuple(int(d) for d in target_mod.weight.shape)
                bias_t = sanitized_passthrough.pop(f"{mod_path}.bias", None)
                lin = utq_linear_cls(tw, sr, su, codebook_id=cid, orig_shape=orig_sh, bias=bias_t, chunk_m=chunk_m)
                del tw
                got_shape = (lin.out_features, lin.in_features)
                if got_shape != exp_shape:
                    raise ValueError(f"UTQ linear {pfx!r} ({mod_path}) shape {got_shape} != model skeleton {exp_shape}")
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
                if materialize_embedding:
                    emb_w = pkg.dequantize_utq_mlx(
                        tw, sr, su, codebook_id=cid, orig_shape=orig_sh, out_dtype=out_dtype
                    )
                    if tuple(int(d) for d in emb_w.shape) != exp_shape:
                        raise ValueError(
                            f"UTQ embedding {pfx!r} ({mod_path}) shape {tuple(emb_w.shape)} != model skeleton {exp_shape}"
                        )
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
                    got_shape = (emb.num_embeddings, emb.dims)
                    if got_shape != exp_shape:
                        raise ValueError(
                            f"UTQ embedding {pfx!r} ({mod_path}) shape {got_shape} != model skeleton {exp_shape}"
                        )
                    _set_mlx_submodule(model, mod_path, emb)
                    loaded_param_keys.update((f"{mod_path}.trellis", f"{mod_path}.s_row", f"{mod_path}.s_u"))
                    mx.eval(emb.trellis, emb.s_row, emb.s_u)
                if tinfo.get("tied_weights") is True:
                    tied_embed_state = {
                        "trellis": tw if materialize_embedding else emb.trellis,
                        "s_row": sr if materialize_embedding else emb.s_row,
                        "s_u": su if materialize_embedding else emb.s_u,
                        "cb_id": cid,
                        "orig_shape": orig_sh,
                    }
            else:
                raise NotImplementedError(
                    f"UTQ tensor {pfx!r} has kind={kind!r}; the MLX UTQ plugin supports 'dense', 'moe', and 'embedding'."
                )

        _wire_sibling_groups(shard_linears, model=model)
        del shard_linears, shard_tensors, shared_su_cache
        # Flush transient pre-transcode shard buffers immediately so callers that
        # raise MLX's cache limit (e.g. oMLX) do not retain ~2x model weight RAM.
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        mx.clear_cache()

    if pending_moe:
        raise ValueError(f"Incomplete UTQ MoE triplet(s) after loading shards: {sorted(pending_moe.keys())}")

    if tied_embed_state is not None:
        lm_head_path = _resolve_mlx_module_path(model, "lm_head")
        if (
            lm_head_path is not None
            and f"{lm_head_path}.trellis" not in loaded_param_keys
            and f"{lm_head_path}.weight" not in sanitized_passthrough
        ):
            lm_mod = _get_mlx_submodule(model, lm_head_path)
            if isinstance(lm_mod, nn.Linear):
                head_lin = utq_linear_cls(
                    tied_embed_state["trellis"],
                    tied_embed_state["s_row"],
                    tied_embed_state["s_u"],
                    codebook_id=tied_embed_state["cb_id"],
                    orig_shape=tied_embed_state["orig_shape"],
                    chunk_m=chunk_m,
                )
                if (head_lin.out_features, head_lin.in_features) != tuple(int(d) for d in lm_mod.weight.shape):
                    raise ValueError(
                        f"Tied lm_head shape {(head_lin.out_features, head_lin.in_features)} != "
                        f"model skeleton {tuple(int(d) for d in lm_mod.weight.shape)}"
                    )
                _set_mlx_submodule(model, lm_head_path, head_lin)
                loaded_param_keys.update((f"{lm_head_path}.trellis", f"{lm_head_path}.s_row", f"{lm_head_path}.s_u"))
                mx.eval(head_lin.trellis, head_lin.s_row, head_lin.s_u)

    # 3. Strict completeness & shape validation for all remaining passthrough parameters
    expected_params = {k: v for k, v in tree_flatten(model.parameters()) if k not in loaded_param_keys}
    skel_has_visual = any(is_visual_key(k) for k in expected_params)
    skel_has_mtp = any(is_mtp_key(k) for k in expected_params)
    if not skel_has_visual or not skel_has_mtp:
        sanitized_passthrough = {
            k: v
            for k, v in sanitized_passthrough.items()
            if (skel_has_visual or not is_visual_key(k)) and (skel_has_mtp or not is_mtp_key(k))
        }
    missing = sorted(set(expected_params) - set(sanitized_passthrough))
    if missing:
        raise ValueError(
            f"Incomplete UTQ MLX checkpoint {mdir}: {len(missing)} missing passthrough tensor(s), "
            f"first 5: {missing[:5]}"
        )
    unexpected = sorted(set(sanitized_passthrough) - set(expected_params))
    if unexpected:
        raise ValueError(
            f"Unexpected passthrough tensor(s) in {mdir}: {len(unexpected)} extra key(s), "
            f"first 5: {unexpected[:5]}"
        )
    for k, exp_arr in expected_params.items():
        got_arr = sanitized_passthrough[k]
        if tuple(int(d) for d in got_arr.shape) != tuple(int(d) for d in exp_arr.shape):
            raise ValueError(
                f"Passthrough tensor {k!r} shape mismatch: "
                f"checkpoint {tuple(int(d) for d in got_arr.shape)} != model {tuple(int(d) for d in exp_arr.shape)}"
            )

    model.load_weights(list(sanitized_passthrough.items()), strict=False)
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
        _install_ultra_qwen4_decode_stride(mx, model=model)
        from .exact_verify import _preserve_qwen4_prefill

        _preserve_qwen4_prefill(model)

    tok_dir = mdir
    if base_path is not None and not any(
        (mdir / fn).is_file() for fn in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
    ):
        tok_dir = base_path
    if use_vlm:
        tokenizer = load_mlx_vlm_processor(
            tok_dir, model, config, tokenizer_config=tokenizer_config, trust_remote_code=trust_remote_code
        )
    else:
        from mlx_lm.utils import load_tokenizer

        tok_cfg = dict(tokenizer_config or {})
        if trust_remote_code:
            tok_cfg.setdefault("trust_remote_code", True)
        tokenizer = load_tokenizer(
            tok_dir,
            tokenizer_config_extra=tok_cfg or None,
            eos_token_ids=config.get("eos_token_id", None),
        )

    if return_config:
        return model, tokenizer, config
    return model, tokenizer


def load_mlx_vlm_model(repo_or_dir: str | pathlib.Path, **kwargs: Any) -> Any:
    """Load a `utq.v1` VLM / offloaded-table checkpoint explicitly via `mlx-vlm`."""
    kwargs["backend"] = "mlx_vlm"
    return load_mlx_model(repo_or_dir, **kwargs)


load = load_mlx_model
