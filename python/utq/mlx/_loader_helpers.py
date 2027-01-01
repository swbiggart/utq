# SPDX-License-Identifier: Apache-2.0
"""Private skeleton, passthrough, validation, and tokenizer helpers for `utq.mlx.loader`."""
from __future__ import annotations

import importlib.util
import pathlib
from typing import Any

from .._core.model_specs import is_mtp_key
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR, OverlayBase
from .._core.paths import read_safetensors_header, require_safe_rel_path
from .aux_bind import bind_mlx_aux_passthrough
from .deepseek_v41 import load_safetensors_selected_mlx, patch_ds41_vlm_utq_modules, prepare_mlx_engram_offload
from .ds41_engram_resolve import attach_external_mlx_engram
from .mla_absorb import mla_parent, split_mla_kv_b
from .module_paths import has_visual_modules, is_visual_prefix
from .ple_fp8 import prepare_mlx_ple_offload
from .skeleton import (
    _apply_mlx_base_quantization,
    _get_mlx_submodule,
    _is_sanitized_key_superseded,
    _load_overlay_base_tensors,
    _resolve_mlx_module_path,
    _set_mlx_submodule,
)
from .vlm import load_mlx_vlm_processor, read_mlx_raw_config, sanitize_mlx_vlm_weights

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


def _load_sanitized_passthrough(
    mx: Any,
    model: Any,
    *,
    mdir: pathlib.Path,
    utq_cfg: dict[str, Any],
    weight_map: dict[str, str],
    tensors_cfg: dict[str, dict[str, Any]],
    moe_groups: dict[str, dict[str, str]],
    utq_owned_modpaths: set[str],
    overlay: OverlayBase | None,
    base_path: pathlib.Path | None,
    config: dict[str, Any],
    raw_cfg: dict[str, Any],
    use_vlm: bool,
    skel_has_visual: bool,
    vlm_model_class: Any,
    vlm_model_config: Any,
    out_dtype: Any,
    is_ds41: bool,
    engram_dir: str | pathlib.Path | None,
) -> tuple[Any, dict[str, Any], set[str]]:
    """Load, bind, sanitize, and filter non-UTQ passthrough weights (including PLE/Engram offload)."""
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
    has_aux_feats = bool(utq_req_feats & {"int8_gs64", "int8_ple_gs64", "nf4_ple_gs64", "nf4_mtp_gs64"})
    if {"int8_ple_gs64", "nf4_ple_gs64"} <= utq_req_feats:
        raise ValueError("Competing INT8 and NF4 PLE features")
    if overlay is not None and has_aux_feats:
        raise ValueError("Auxiliary passthrough features require packaging_mode='complete'")
    cand_ple_paths = (list(overlay.shards) if overlay is not None else []) + pt_shard_paths
    if cand_ple_paths:
        from ..pack.ple_fp8 import is_ple_ngram_tensor_key

        utq_shards_sz = sum(
            (mdir / str(sn)).stat().st_size
            for sn in {str(t["shard"]) for t in tensors_cfg.values()}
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
            model,
            cand_ple_paths,
            out_dtype=out_dtype,
            extra_required_bytes=rem_budget_bytes,
            allow_nf4="nf4_ple_gs64" in utq_req_feats,
            allow_int8="int8_ple_gs64" in utq_req_feats,
        )
        eng_skip_f, eng_skip_k = prepare_mlx_engram_offload(model, cand_ple_paths)
        fp8_ple_skip_files |= eng_skip_f
        fp8_ple_skip_keys |= eng_skip_k
    if is_ds41:
        attach_external_mlx_engram(model, mdir, utq_cfg, raw_cfg, cand_ple_paths, engram_dir=engram_dir)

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
        if fp8_ple_skip_keys:
            hdr_pt, _, _ = read_safetensors_header(ps_path)
            if any(k in fp8_ple_skip_keys for k in hdr_pt if k != "__metadata__"):
                raw_passthrough.update(load_safetensors_selected_mlx(mx, ps_path, exclude_keys=fp8_ple_skip_keys))
                continue
        raw_passthrough.update(mx.load(str(ps_path)))

    # Additive `int8_gs64` linears bind directly; `nf4_mtp_gs64` dequantizes only for MTP-owning skeletons.
    aux_param_keys = bind_mlx_aux_passthrough(model, raw_passthrough, utq_cfg, out_dtype) if overlay is None else set()
    # Drop visual passthrough tensors before native sanitize() on text-only skeletons.
    # Leave source key prefixes intact so VLM sanitizers run their own conversions.
    for key in list(raw_passthrough):
        if not skel_has_visual and is_visual_prefix(key):
            del raw_passthrough[key]
    i8_dt, u8_dt = getattr(mx, "int8", None), getattr(mx, "uint8", None)
    for k, v in raw_passthrough.items():
        stem = k.removesuffix(".weight").removesuffix(".scale")
        has_mxfp = is_ds41 and f"{stem}.weight" in raw_passthrough and f"{stem}.scale" in raw_passthrough
        if i8_dt is not None and v.dtype == i8_dt and not has_mxfp:
            raise ValueError(f"Undeclared int8 passthrough tensor {k!r} not listed in int8_gs64_tensors")
        if u8_dt is not None and v.dtype == u8_dt and not has_mxfp:
            if ".ple.ple_embedding.ngram_embedding." in k or k.startswith("mtp."):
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

    # Some sanitizers preserve the source wrapper or the attention gate spelling.
    for key in list(sanitized_passthrough):
        prefix, dot, suffix = key.rpartition(".")
        if not dot or _get_mlx_submodule(model, prefix) is not None:
            continue
        path = _resolve_mlx_module_path(model, prefix)
        if path is not None:
            dest = f"{path}.{suffix}"
            if dest in sanitized_passthrough:
                raise ValueError(f"Duplicate passthrough weights for {dest!r}")
            sanitized_passthrough[dest] = sanitized_passthrough.pop(key)

    # Absorb any unquantized kv_b_proj left after sanitize() (e.g. wrapper-aliased sources).
    for key in list(sanitized_passthrough):
        if not key.endswith(".kv_b_proj.weight"):
            continue
        prefix = key[: -len(".weight")]
        if f"{prefix}.scales" in sanitized_passthrough:
            continue
        parent = mla_parent(model, prefix)
        if parent is None:
            continue
        qk_key, wv_key = f"{parent}.embed_q.weight", f"{parent}.unembed_out.weight"
        if qk_key in sanitized_passthrough or wv_key in sanitized_passthrough:
            raise ValueError(f"Duplicate passthrough weights for {parent!r} MLA projections")
        wk, wv = split_mla_kv_b(mx, model, parent, sanitized_passthrough.pop(key))
        sanitized_passthrough[qk_key] = wk
        sanitized_passthrough[wv_key] = wv

    # Run superseded-key filtering defensively in BOTH complete and overlay modes
    sanitized_passthrough = {
        k: v for k, v in sanitized_passthrough.items() if not _is_sanitized_key_superseded(k, utq_owned_modpaths)
    }
    if base_path is not None:
        model, sanitized_passthrough = _apply_mlx_base_quantization(
            model, config, sanitized_passthrough, utq_owned_modpaths
        )
    return model, sanitized_passthrough, aux_param_keys


def _bind_tied_lm_head(
    mx: Any,
    nn: Any,
    model: Any,
    tied_embed_state: dict[str, Any] | None,
    utq_linear_cls: Any,
    sanitized_passthrough: dict[str, Any],
    loaded_param_keys: set[str],
    *,
    chunk_m: int,
) -> None:
    if tied_embed_state is None:
        return
    lm_head_path = _resolve_mlx_module_path(model, "lm_head")
    if (
        lm_head_path is None
        or f"{lm_head_path}.trellis" in loaded_param_keys
        or f"{lm_head_path}.weight" in sanitized_passthrough
    ):
        return
    lm_mod = _get_mlx_submodule(model, lm_head_path)
    if not isinstance(lm_mod, nn.Linear):
        return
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


def _validate_and_load_passthrough(
    model: Any,
    mdir: pathlib.Path,
    sanitized_passthrough: dict[str, Any],
    loaded_param_keys: set[str],
    *,
    skel_has_visual: bool | None = None,
) -> None:
    from mlx.utils import tree_flatten

    expected_params = {k: v for k, v in tree_flatten(model.parameters()) if k not in loaded_param_keys}
    if skel_has_visual is None:
        skel_has_visual = has_visual_modules(model)
    skel_has_mtp = any(is_mtp_key(k) for k in expected_params)
    if not skel_has_visual or not skel_has_mtp:
        sanitized_passthrough = {
            k: v
            for k, v in sanitized_passthrough.items()
            if (skel_has_visual or not is_visual_prefix(k)) and (skel_has_mtp or not is_mtp_key(k))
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


def _load_tokenizer_or_processor(
    model: Any,
    *,
    mdir: pathlib.Path,
    base_path: pathlib.Path | None,
    config: dict[str, Any],
    use_vlm: bool,
    tokenizer_config: dict[str, Any] | None,
    trust_remote_code: bool,
) -> Any:
    tok_dir = mdir
    if base_path is not None and not any(
        (mdir / fn).is_file() for fn in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
    ):
        tok_dir = base_path
    if use_vlm:
        patch_ds41_vlm_utq_modules(model, tok_dir=tok_dir)
        return load_mlx_vlm_processor(
            tok_dir, model, config, tokenizer_config=tokenizer_config, trust_remote_code=trust_remote_code
        )
    from mlx_lm.utils import load_tokenizer

    tok_cfg = dict(tokenizer_config or {})
    if trust_remote_code:
        tok_cfg.setdefault("trust_remote_code", True)
    return load_tokenizer(
        tok_dir, tokenizer_config_extra=tok_cfg or None, eos_token_ids=config.get("eos_token_id", None)
    )
