# SPDX-License-Identifier: Apache-2.0
"""Direct Hugging Face `transformers` loader (`utq.hf.load_utq_model` / `utq.hf.load`)."""
from __future__ import annotations

import contextlib
import json
import pathlib
import warnings
from typing import Any

from .._core.cuda_binders import swap_hf_moe_modules
from .._core.cuda_ops import UtqCudaRuntime
from .._core.env import env_bool
from .._core.model_specs import (
    config_has_ple_layers,
    detect_moe_activation,
    is_replaced_by_utq,
    is_visual_key,
)
from .._core.overlay import POLICY_HF, open_overlay_base, reject_untrusted_config_keys
from .._core.paths import assert_contained_file, require_safe_rel_path
from ..pack import (
    UTQ_FEATURE_INT8_GS64,
    UTQ_FEATURE_NF4_MTP_GS64,
    UTQ_FEATURE_NF4_PLE_GS64,
    aux_scale_key_for_weight,
    is_ple_ngram_tensor_key,
    verify_utq_dir,
)
from ._multi_gpu import Placement, bind_head, is_optional_mtp_key, open_runtime, select_devices
from .aux_quant import _dequantize_int8_gs64_tensor, _dequantize_nf4_gs64_tensor
from .conversions import CheckpointConversions
from .model_paths import _check_attention_projection, _has_visual_submodule, _mapped_name
from .skeleton import (
    _SHARDED_WEIGHT_RX,
    _build_empty_skeleton,
    _dequantize_fp8_passthrough_tensor,
    _get_submodule,
    _group_moe_triplets,
    _load_hf_config,
    _materialize_meta_buffers,
    _parse_unique_moe_layer_indices,
    _patch_modulelist_moe_parent,
    _resolve_skeleton_submodule,
    _resolve_utq_model_dir,
    _set_param_or_buffer,
    _set_submodule,
)


def _hf_config_has_ple_layers(hf_cfg: Any, cfg_dir: pathlib.Path | None) -> bool:
    """Return True when `config.json` or an HF `PretrainedConfig` declares PLE N-gram layers."""
    if cfg_dir is not None:
        cfg_p = cfg_dir / "config.json"
        if cfg_p.is_file():
            try:
                if config_has_ple_layers(json.loads(cfg_p.read_text(encoding="utf-8"))):
                    return True
            except Exception:
                pass
    if hf_cfg is not None:
        if hasattr(hf_cfg, "to_dict"):
            try:
                if config_has_ple_layers(hf_cfg.to_dict()):
                    return True
            except Exception:
                pass
        for sub in (hf_cfg, getattr(hf_cfg, "text_config", None)):
            if sub is None:
                continue
            ple_ids = getattr(sub, "ple_layer_ids", None)
            if isinstance(ple_ids, (list, tuple)) and len(ple_ids) > 0:
                return True
            if getattr(sub, "ple_storage", None):
                return True
    return False


def _load_passthrough_weights(
    model: Any,
    passthrough_key_to_shard: dict[str, pathlib.Path],
    sharded_weight_groups: dict[str, list[tuple[int, str, pathlib.Path]]],
    *,
    dev: Any,
    out_dtype: Any,
    map_name: Any,
    is_text_only_model: bool,
    has_overlay: bool,
    int8_gs64_keys: set[str] | frozenset[str] = frozenset(),
    nf4_mtp_gs64_keys: set[str] | frozenset[str] = frozenset(),
    has_nf4_ple: bool = False,
    placement: Placement | None = None,
    hf_cfg: Any = None,
) -> None:
    import torch
    from safetensors import safe_open

    if hf_cfg is None:
        hf_cfg = getattr(model, "config", None)
    no_placement_suffixes = tuple(getattr(model, "_no_placement_params", ()) or ())

    def _target_dev(mapped_name: str) -> Any:
        if placement is not None:
            return placement.device_for(mapped_name)
        if dev.type == "cuda" and any(mapped_name.endswith(suf) for suf in no_placement_suffixes):
            return torch.device("cpu")
        return dev

    fp8_dtypes = tuple(
        dt for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if dt is not None
    )
    consumed_scales: set[str] = set()
    by_pt_shard: dict[pathlib.Path, list[str]] = {}
    for k, ps_path in passthrough_key_to_shard.items():
        if is_optional_mtp_key(k, hf_cfg) and _get_submodule(model, map_name(k)) is None:
            continue
        by_pt_shard.setdefault(ps_path, []).append(k)

    def _load_scale(weight_key: str, cur_file: Any, cur_path: pathlib.Path, *, canonical_only: bool = False) -> Any | None:
        if canonical_only:
            sc_key = aux_scale_key_for_weight(weight_key)
            sc_path = passthrough_key_to_shard.get(sc_key)
            if sc_path is None:
                return None
            consumed_scales.add(sc_key)
            if sc_path == cur_path:
                return cur_file.get_tensor(sc_key)
            with safe_open(str(sc_path), framework="pt", device="cpu") as sf:
                return sf.get_tensor(sc_key)
        stem = weight_key[: -len(".weight")] if weight_key.endswith(".weight") else weight_key
        found: list[tuple[str, pathlib.Path]] = []
        for suf in (".weight_scale_inv", ".weight_scale", ".scale_inv", ".scale"):
            sc_key = stem + suf
            sc_path = passthrough_key_to_shard.get(sc_key)
            if sc_path is not None:
                found.append((sc_key, sc_path))
        if not found:
            return None
        if len(found) > 1:
            raise ValueError(
                f"Ambiguous quantized passthrough scale tensors for {weight_key!r}: {[k for k, _ in found]}"
            )
        sc_key, sc_path = found[0]
        consumed_scales.add(sc_key)
        if sc_path == cur_path:
            return cur_file.get_tensor(sc_key)
        with safe_open(str(sc_path), framework="pt", device="cpu") as sf:
            return sf.get_tensor(sc_key)

    conversions: CheckpointConversions | None = None

    def _assign(key: str, mapped: str, tensor: Any, dtype: Any) -> bool:
        nonlocal conversions
        if _set_param_or_buffer(model, mapped, tensor.to(device=_target_dev(mapped), dtype=dtype)):
            return True
        if is_text_only_model and is_visual_key(key):
            return True
        if conversions is None:
            conversions = CheckpointConversions(model)
        renamed, pattern = conversions.rename(mapped)
        if pattern is not None:
            conversions.collect(renamed, mapped, pattern, tensor.to(dtype=dtype))
            return True
        return renamed != mapped and _set_param_or_buffer(
            model, renamed, tensor.to(device=_target_dev(renamed), dtype=dtype)
        )

    scale_only_keys: list[tuple[str, pathlib.Path]] = []
    for ps_path, keys in by_pt_shard.items():
        with safe_open(str(ps_path), framework="pt", device="cpu") as f:
            for k in keys:
                if k.endswith((".weight_scale_inv", ".weight_scale", ".scale_inv", ".scale")):
                    scale_only_keys.append((k, ps_path))
                    continue
                mapped = map_name(k)
                tensor = f.get_tensor(k)
                if k in int8_gs64_keys:
                    if has_overlay:
                        raise ValueError(f"int8_gs64 passthrough tensor {k!r} is unsupported in overlay mode")
                    tensor = _dequantize_int8_gs64_tensor(
                        tensor, _load_scale(k, f, ps_path, canonical_only=True), out_dtype=out_dtype, weight_name=k
                    )
                    target_dt = out_dtype
                elif k in nf4_mtp_gs64_keys:
                    if has_overlay:
                        raise ValueError(f"nf4_mtp_gs64 passthrough tensor {k!r} is unsupported in overlay mode")
                    tensor = _dequantize_nf4_gs64_tensor(
                        tensor, _load_scale(k, f, ps_path, canonical_only=True), out_dtype=out_dtype, weight_name=k
                    )
                    target_dt = out_dtype
                elif has_nf4_ple and is_ple_ngram_tensor_key(k):
                    if has_overlay:
                        raise ValueError(f"nf4_ple_gs64 passthrough tensor {k!r} is unsupported in overlay mode")
                    tensor = _dequantize_nf4_gs64_tensor(
                        tensor, _load_scale(k, f, ps_path, canonical_only=True), out_dtype=out_dtype, weight_name=k
                    )
                    target_dt = out_dtype
                elif tensor.dtype == torch.int8:
                    raise ValueError(f"Undeclared int8 passthrough tensor {k!r} not listed in int8_gs64_tensors")
                elif tensor.dtype == torch.uint8 and is_ple_ngram_tensor_key(k):
                    raise ValueError(f"Undeclared U8 PLE tensor {k!r} without nf4_ple_gs64 in required_features")
                elif fp8_dtypes and tensor.dtype in fp8_dtypes:
                    tensor = _dequantize_fp8_passthrough_tensor(
                        tensor, _load_scale(k, f, ps_path), out_dtype=out_dtype, weight_name=k
                    )
                    target_dt = out_dtype
                else:
                    target_dt = out_dtype if tensor.is_floating_point() and tensor.dtype != torch.float32 else tensor.dtype
                if not _assign(k, mapped, tensor, target_dt):
                    raise KeyError(
                        f"Unresolved passthrough tensor {k!r} (mapped to {mapped!r}) not found in model skeleton"
                    )

    for stem, entries in sharded_weight_groups.items():
        entries.sort(key=lambda x: x[0])
        shard_ids = [idx for idx, _, _ in entries]
        if shard_ids != list(range(len(shard_ids))):
            raise ValueError(
                f"Sharded passthrough {stem!r} has non-contiguous or duplicate shard indices: "
                f"{shard_ids[:12]} (expected 0..{len(shard_ids) - 1})"
            )
        mapped_full = map_name(f"{stem}.weight")
        parts = mapped_full.split(".")
        parent = _get_submodule(model, ".".join(parts[:-1])) if len(parts) > 1 else model
        old_param = getattr(parent, "_parameters", {}).get(parts[-1]) if parent is not None else None
        if old_param is None:
            if (is_text_only_model and is_visual_key(stem)) or is_optional_mtp_key(stem, hf_cfg):
                continue
            raise KeyError(
                f"Unresolved sharded passthrough tensor {stem!r} (mapped to {mapped_full!r}) not found in model skeleton"
            )
        param_dev = _target_dev(mapped_full)
        is_ple_group = is_ple_ngram_tensor_key(entries[0][1])
        with safe_open(str(entries[0][2]), framework="pt", device="cpu") as f0:
            t0 = f0.get_tensor(entries[0][1])
            is_fp8_group = bool(fp8_dtypes and t0.dtype in fp8_dtypes)
            is_nf4_group = bool(is_ple_group and has_nf4_ple)
            if is_ple_group and t0.dtype == torch.uint8 and not has_nf4_ple:
                raise ValueError(f"Undeclared U8 PLE shard {entries[0][1]!r} without nf4_ple_gs64 feature")
            if is_nf4_group and has_overlay:
                raise ValueError(f"nf4_ple_gs64 sharded passthrough {stem!r} is unsupported in overlay mode")
            group_scale = _load_scale(f"{stem}.weight", f0, entries[0][2], canonical_only=is_ple_group) if is_fp8_group else None
            target_dt = (
                out_dtype
                if (is_fp8_group or is_nf4_group or (t0.is_floating_point() and t0.dtype != torch.float32))
                else t0.dtype
            )
            del t0
        full_t = torch.empty(tuple(old_param.shape), dtype=target_dt, device=param_dev)
        row_off = 0
        with contextlib.ExitStack() as stack:
            open_handles: dict[pathlib.Path, Any] = {}
            for _, skey, spath in entries:
                h = open_handles.get(spath)
                if h is None:
                    h = stack.enter_context(safe_open(str(spath), framework="pt", device="cpu"))
                    open_handles[spath] = h
                sub = h.get_tensor(skey)
                if fp8_dtypes and sub.dtype in fp8_dtypes:
                    if is_ple_group:
                        shard_scale = group_scale
                    else:
                        shard_scale = _load_scale(skey, h, spath)
                        if shard_scale is None:
                            shard_scale = group_scale
                    sub = _dequantize_fp8_passthrough_tensor(
                        sub, shard_scale, out_dtype=target_dt, weight_name=skey
                    )
                elif is_fp8_group:
                    raise ValueError(
                        f"Sharded passthrough {stem!r} mixes FP8 and non-FP8 shard {skey!r} ({sub.dtype})"
                    )
                elif is_nf4_group:
                    sub = _dequantize_nf4_gs64_tensor(
                        sub, _load_scale(skey, h, spath, canonical_only=True), out_dtype=target_dt, weight_name=skey
                    )
                else:
                    sub = sub.to(dtype=target_dt)
                n_rows = int(sub.shape[0])
                full_t[row_off : row_off + n_rows].copy_(sub)
                row_off += n_rows
                del sub
        if row_off != int(old_param.shape[0]):
            raise ValueError(
                f"Sharded passthrough {mapped_full!r} total rows {row_off} != expected {int(old_param.shape[0])}"
            )
        _set_param_or_buffer(model, mapped_full, full_t)

    for k, ps_path in scale_only_keys:
        if k in consumed_scales:
            continue
        mapped = map_name(k)
        with safe_open(str(ps_path), framework="pt", device="cpu") as f:
            tensor = f.get_tensor(k)
        target_dt = out_dtype if tensor.is_floating_point() and tensor.dtype != torch.float32 else tensor.dtype
        if not _assign(k, mapped, tensor, target_dt) and not has_overlay:
            raise KeyError(f"Unresolved passthrough tensor {k!r} (mapped to {mapped!r}) not found in model skeleton")

    if conversions is not None:
        for key, tensor in conversions.converted():
            dtype = out_dtype if tensor.is_floating_point() and tensor.dtype != torch.float32 else tensor.dtype
            if not _set_param_or_buffer(model, key, tensor.to(device=_target_dev(key), dtype=dtype)):
                raise KeyError(f"Converted passthrough tensor {key!r} not found in model skeleton")


def load(
    repo_or_dir: str | pathlib.Path,
    *,
    base_dir: str | pathlib.Path | None = None,
    allow_unverified_base: bool = False,
    revision: str | None = None,
    local_files_only: bool | None = None,
    cache_dir: str | pathlib.Path | None = None,
    token: str | bool | None = None,
    device: str | Any = "cuda",
    gpus: tuple[int, ...] | list[int] | None = None,
    dtype: Any = None,
    materialize: bool = False,
    materialize_embedding: bool = False,
    capture_safe_embeddings: bool = False,
    runtime_lib: str | pathlib.Path | None = None,
    auto_build_cuda: bool = True,
    text_only: bool | None = None,
    prefill_threshold: int | None = None,
    trust_remote_code: bool = False,
    return_tokenizer: bool = True,
) -> Any:
    """Load a `packaging_mode="complete"` or self-contained `packaging_mode="overlay"` `utq.v1` checkpoint."""
    try:
        import torch
        from safetensors import safe_open
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "PyTorch, safetensors, and transformers are required for `utq.hf.load()`. "
            'Install with: pip install "utq[hf]"'
        ) from exc

    dev, devices = select_devices(device, gpus, materialize)

    from .embedding import UTQEmbedding, attach_embedding_post_transform
    from .linear import UTQLinear
    from .moe import UTQMoE

    mdir = _resolve_utq_model_dir(
        repo_or_dir, revision=revision, local_files_only=local_files_only, cache_dir=cache_dir, token=token
    )
    ver = verify_utq_dir(mdir, strict_utq=True, strict_align=False)
    utq_cfg_p = assert_contained_file(mdir, "utq_config.json", "utq.hf.load")
    if utq_cfg_p is None:
        raise FileNotFoundError(f"Missing utq_config.json in {mdir}")
    utq_cfg = json.loads(utq_cfg_p.read_text(encoding="utf-8"))
    reject_untrusted_config_keys(utq_cfg, ctx=f"{mdir}/utq_config.json", forbidden=("base_model_dir", "base_dir"))
    pkg_mode = ver["packaging_mode"]
    overlay_base_dir: pathlib.Path | None = None
    overlay_base_shards: list[pathlib.Path] = []
    overlay_base_keys: set[str] = set()
    if pkg_mode == "overlay":
        ov = open_overlay_base(
            mdir, utq_cfg, explicit_base_dir=base_dir, allow_unverified_base=allow_unverified_base, policy=POLICY_HF
        )
        overlay_base_dir = ov.base_dir
        overlay_base_shards = list(ov.shards)
        overlay_base_keys = set(ov.tensor_keys)
    elif pkg_mode != "complete":
        raise ValueError(f"{mdir} has unsupported packaging_mode={pkg_mode!r}; expected 'complete' or 'overlay'.")

    tensors_cfg: dict[str, dict[str, Any]] = utq_cfg["tensors"]
    moe_groups, non_moe_entries = _group_moe_triplets(tensors_cfg)
    has_moe = bool(moe_groups)

    if dev.type == "cuda" and not torch.cuda.is_available():
        if has_moe:
            raise RuntimeError(
                f"{mdir} contains {len(moe_groups)} UTQ MoE layer(s), which require CUDA + "
                "`libutq_cuda_runtime.so` (materialized CPU/PyTorch MoE fallback is intentionally disabled)."
            )
        warnings.warn("CUDA requested but unavailable; falling back to CPU materialized UTQ loader.", stacklevel=2)
        dev = torch.device("cpu")
        materialize = True
    if has_moe and (materialize or dev.type != "cuda"):
        raise RuntimeError(
            f"{mdir} contains {len(moe_groups)} UTQ MoE layer(s); UTQMoE requires device='cuda' and "
            "materialize=False with native `libutq_cuda_runtime.so` (no materialized PyTorch MoE fallback)."
        )

    out_dtype = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)

    cfg_dir = mdir if (mdir / "config.json").is_file() or overlay_base_dir is None else overlay_base_dir
    tok_dir = (
        mdir
        if ((mdir / "tokenizer.json").is_file() or (mdir / "tokenizer_config.json").is_file() or overlay_base_dir is None)
        else overlay_base_dir
    )
    hf_cfg = _load_hf_config(cfg_dir, trust_remote_code=trust_remote_code)
    eff_mat_emb = bool(materialize_embedding) or _hf_config_has_ple_layers(hf_cfg, cfg_dir)
    idx_p = assert_contained_file(mdir, "model.safetensors.index.json", "utq.hf.load")
    if idx_p is None:
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {mdir}")
    idx_data = json.loads(idx_p.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data.get("weight_map", {})

    has_visual_weights = (
        any(is_visual_key(k) for k in weight_map)
        or any(is_visual_key(k) for k in tensors_cfg)
        or any(is_visual_key(k) for k in overlay_base_keys)
    )
    archs = list(getattr(hf_cfg, "architectures", []) or [])
    is_cond_gen = any("ConditionalGeneration" in a for a in archs)
    prefer_causal_lm = bool(text_only) if text_only is not None else (is_cond_gen and not has_visual_weights)

    env_offline = env_bool("HF_HUB_OFFLINE", default=False, strict=False)
    eff_local_only = env_offline if local_files_only is None else bool(local_files_only)
    model = _build_empty_skeleton(
        hf_cfg,
        prefer_causal_lm=prefer_causal_lm,
        trust_remote_code=trust_remote_code,
        local_files_only=eff_local_only,
        text_only=text_only,
    )
    is_text_only_model = not _has_visual_submodule(model) and (prefer_causal_lm or not has_visual_weights)
    strip_lm_prefix = (
        (
            any(k.startswith("model.language_model.") for k in tensors_cfg)
            or any(k.startswith("model.language_model.") for k in weight_map)
            or any(k.startswith("model.language_model.") for k in overlay_base_keys)
        )
        and _get_submodule(model, "model.language_model") is None
        and _get_submodule(model, "model") is not None
    )

    def _map_name(name: str) -> str:
        return _mapped_name(model, name, strip_lm_prefix)

    placement, cuda_rt, materialize = open_runtime(
        model, tensors_cfg, dev, devices, materialize=materialize, has_moe=has_moe,
        runtime_lib=runtime_lib, auto_build_cuda=auto_build_cuda, runtime_cls=UtqCudaRuntime,
    )

    passthrough_shard_paths: list[pathlib.Path] = []
    if overlay_base_dir is not None:
        passthrough_shard_paths.extend(overlay_base_shards)
    else:
        passthrough_shards: list[str] = list(utq_cfg.get("passthrough_shards") or [])
        if not passthrough_shards:
            utq_shard_set = {str(t["shard"]) for t in tensors_cfg.values()}
            passthrough_shards = sorted({str(s) for s in weight_map.values() if str(s) not in utq_shard_set})
        passthrough_shard_paths.extend(require_safe_rel_path(mdir, ps, "utq.hf.load passthrough shard") for ps in passthrough_shards)

    utq_prefixes = set(tensors_cfg.keys())
    dense_bias_keys = {f"{pfx}.bias" for pfx, tinfo in non_moe_entries if str(tinfo["kind"]) == "dense"}
    dense_biases: dict[str, Any] = {}
    passthrough_key_to_shard: dict[str, pathlib.Path] = {}
    sharded_weight_groups: dict[str, list[tuple[int, str, pathlib.Path]]] = {}

    for ps_path in passthrough_shard_paths:
        with safe_open(str(ps_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if overlay_base_dir is not None and is_replaced_by_utq(k, utq_prefixes):
                    continue
                if k in dense_bias_keys:
                    dense_biases[k] = f.get_tensor(k)
                    continue
                m_sh = _SHARDED_WEIGHT_RX.match(k)
                if m_sh is not None:
                    sharded_weight_groups.setdefault(m_sh.group(1), []).append((int(m_sh.group(2)), k, ps_path))
                else:
                    passthrough_key_to_shard[k] = ps_path

    tied_embed_entry: tuple[str, dict[str, Any]] | None = None
    for pfx, tinfo in non_moe_entries:
        resolved = _resolve_skeleton_submodule(model, pfx, strip_lm_prefix, is_moe=False)
        if resolved is None:
            if is_text_only_model and is_visual_key(pfx):
                continue
            raise KeyError(f"UTQ tensor {pfx!r} (mapped to {_map_name(pfx)!r}) not found in model skeleton")
        mod_path, target_mod = resolved
        _check_attention_projection(model, mod_path, target_mod)
        shard_p = require_safe_rel_path(mdir, str(tinfo["shard"]), "utq.hf.load shard")
        kind, cid, rx2 = str(tinfo["kind"]), int(tinfo["codebook_id"]), int(tinfo["bpw_x2"])
        orig_sh, su_alias = tinfo.get("orig_shape"), tinfo.get("signs_alias")

        target = placement.device_for(mod_path) if placement else dev
        runtime = placement.runtimes[target.index] if placement else cuda_rt
        if kind == "embedding":
            pad_idx = getattr(target_mod, "padding_idx", None)
            if runtime is not None and not (materialize or eff_mat_emb) and runtime.has_embed_lookup_api:
                emb_mod = UTQEmbedding.from_cuda_shard(
                    runtime, shard_p, pfx, rate_x2=rx2, cb_id=cid, orig_shape=orig_sh,
                    padding_idx=pad_idx, dtype=out_dtype, capture_safe=capture_safe_embeddings,
                )
            else:
                emb_mod = UTQEmbedding.from_shard(
                    shard_p, pfx, cb_id=cid, orig_shape=orig_sh, su_alias=su_alias, padding_idx=pad_idx,
                    device=target, dtype=out_dtype, materialize=materialize or eff_mat_emb,
                    capture_safe=capture_safe_embeddings,
                )
            if hasattr(target_mod, "num_embeddings") and hasattr(target_mod, "embedding_dim") and (
                int(target_mod.num_embeddings) != emb_mod.num_embeddings or int(target_mod.embedding_dim) != emb_mod.embedding_dim
            ):
                raise ValueError(
                    f"UTQ embedding {pfx!r} shape {(emb_mod.num_embeddings, emb_mod.embedding_dim)} != "
                    f"model {(int(target_mod.num_embeddings), int(target_mod.embedding_dim))}"
                )
            attach_embedding_post_transform(emb_mod, target_mod)
            _set_submodule(model, mod_path, emb_mod)
            if tinfo.get("tied_weights") is True or (placement and placement.tied and mod_path == placement.embed):
                tied_embed_entry = (pfx, tinfo)
        elif kind == "dense":
            if isinstance(target_mod, torch.nn.Embedding):
                raise ValueError(f"UTQ dense tensor {pfx!r} cannot replace an nn.Embedding module")
            bias_t = dense_biases.pop(f"{pfx}.bias", None)
            if bias_t is not None:
                bias_t = bias_t.to(device=target, dtype=out_dtype)
            if runtime is not None:
                lin_mod = UTQLinear.from_cuda_shard(
                    runtime, shard_p, pfx, rate_x2=rx2, cb_id=cid, orig_shape=orig_sh,
                    bias=bias_t, prefill_threshold=prefill_threshold,
                )
            else:
                lin_mod = UTQLinear.from_shard(
                    shard_p, pfx, cb_id=cid, orig_shape=orig_sh, su_alias=su_alias,
                    bias=bias_t, device=target, dtype=out_dtype,
                )
            if hasattr(target_mod, "in_features") and hasattr(target_mod, "out_features") and (
                int(target_mod.in_features) != lin_mod.in_features or int(target_mod.out_features) != lin_mod.out_features
            ):
                raise ValueError(
                    f"UTQ linear {pfx!r} shape {(lin_mod.out_features, lin_mod.in_features)} != "
                    f"model {(int(target_mod.out_features), int(target_mod.in_features))}"
                )
            _set_submodule(model, mod_path, lin_mod)
        else:
            raise ValueError(f"UTQ tensor {pfx!r} has unsupported kind={kind!r} (expected 'dense', 'moe', or 'embedding').")

    if moe_groups:
        assert cuda_rt is not None
        moe_layer_indices = _parse_unique_moe_layer_indices(moe_groups)
        moe_act = detect_moe_activation(hf_cfg, cfg_dir, utq_cfg)
        swap = placement.swap_moe if placement else swap_hf_moe_modules
        swap(
            model, mdir, cuda_rt, moe_groups, moe_layer_indices,
            map_name=_map_name, get_submodule=_get_submodule, set_submodule=_set_submodule,
            moe_cls=UTQMoE, resolve_activation_fn=lambda _p, _g: moe_act,
            resolve_target_fn=lambda m, pfx: _resolve_skeleton_submodule(m, pfx, strip_lm_prefix, is_moe=True),
            patch_modulelist_fn=_patch_modulelist_moe_parent, hf_cfg=hf_cfg, prefill_threshold=prefill_threshold,
        )

    bind_head(
        placement, model, mdir, tied_embed_entry, tensors_cfg, passthrough_key_to_shard,
        cuda_rt=cuda_rt, map_name=_map_name, get_submodule=_get_submodule, set_submodule=_set_submodule,
        linear_cls=UTQLinear, embed_cls=UTQEmbedding, prefill_threshold=prefill_threshold,
        device=dev, out_dtype=out_dtype,
    )

    req_feats = set(utq_cfg.get("required_features") or ())
    int8_keys = frozenset(str(k) for k in (utq_cfg.get("int8_gs64_tensors") or ())) if UTQ_FEATURE_INT8_GS64 in req_feats else frozenset()
    nf4_mtp_keys = frozenset(str(k) for k in (utq_cfg.get("nf4_mtp_gs64_tensors") or ())) if UTQ_FEATURE_NF4_MTP_GS64 in req_feats else frozenset()
    _load_passthrough_weights(
        model, passthrough_key_to_shard, sharded_weight_groups,
        dev=dev, out_dtype=out_dtype, map_name=_map_name,
        is_text_only_model=is_text_only_model, has_overlay=(overlay_base_dir is not None),
        int8_gs64_keys=int8_keys, nf4_mtp_gs64_keys=nf4_mtp_keys,
        has_nf4_ple=(UTQ_FEATURE_NF4_PLE_GS64 in req_feats), placement=placement, hf_cfg=hf_cfg,
    )

    _materialize_meta_buffers(model, dev)
    if placement:
        placement.finish(model)
    remaining_meta = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
        n for n, b in model.named_buffers() if b.device.type == "meta"
    ]
    if remaining_meta:
        raise RuntimeError(
            f"Incomplete UTQ checkpoint {mdir}: {len(remaining_meta)} uninitialized meta tensor(s), first 5: {remaining_meta[:5]}"
        )

    model._utq_cuda_runtime = cuda_rt
    model._utq_config = utq_cfg
    model.eval()
    if not return_tokenizer:
        return model
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, trust_remote_code=trust_remote_code)
    return model, tokenizer


load_utq_model = load
