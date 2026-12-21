# SPDX-License-Identifier: Apache-2.0
"""Hugging Face model skeleton, MoE patching, meta-buffer reconstruction, and FP8 passthrough helpers."""
from __future__ import annotations

import contextlib
import inspect
import json
import os
import pathlib
import re
import types
from typing import Any

from .._core.env import env_bool
from .._core.model_specs import patch_qwen4_moe_config_dict
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR
from .._core.paths import assert_contained_file


def _set_submodule(root: Any, dotted_path: str, new_module: Any) -> None:
    parts = dotted_path.split(".")
    parent = root
    for seg in parts[:-1]:
        parent = getattr(parent, seg)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root: Any, dotted_path: str) -> Any | None:
    cur = root
    for seg in dotted_path.split("."):
        if not hasattr(cur, seg):
            return None
        cur = getattr(cur, seg)
    return cur


_KNOWN_RECOMPUTABLE_META_BUFFERS: frozenset[str] = frozenset({
    "inv_freq",
    "original_inv_freq",
    "cos_cached",
    "sin_cached",
    "position_ids",
    "causal_mask",
    "layer_multipliers",
    "ngram_heads_vocab_sizes",
    "ngram_heads_offsets",
})

_LAYER_INDEX_RX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_SHARDED_WEIGHT_RX = re.compile(r"^(.+)\.shard_(\d+)\.weight$")


def _resolve_utq_model_dir(
    repo_or_dir: str | pathlib.Path,
    *,
    revision: str | None = None,
    local_files_only: bool | None = None,
    cache_dir: str | pathlib.Path | None = None,
    token: str | bool | None = None,
) -> pathlib.Path:
    """Resolve a local UTQ checkpoint directory or download a Hugging Face Hub repo ID."""
    cand = pathlib.Path(repo_or_dir).expanduser()
    if cand.is_dir():
        return cand

    raw = str(repo_or_dir).strip()
    looks_like_local = (
        isinstance(repo_or_dir, pathlib.Path)
        or not raw
        or raw.startswith(("/", "./", "../", "~"))
        or raw.endswith("/")
        or (os.sep != "/" and os.sep in raw)
        or raw.count("/") != 1
    )
    if looks_like_local:
        raise FileNotFoundError(f"UTQ model directory does not exist: {repo_or_dir}")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            f"Downloading Hugging Face Hub repo {raw!r} requires `huggingface_hub` "
            "(install via `pip install huggingface_hub` or pass a local directory)."
        ) from exc

    env_offline = env_bool("HF_HUB_OFFLINE", default=False, strict=False)
    eff_local_only = env_offline if local_files_only is None else bool(local_files_only)
    dl_kwargs: dict[str, Any] = {
        "repo_id": raw,
        "revision": revision,
        "local_files_only": eff_local_only,
    }
    if cache_dir is not None:
        dl_kwargs["cache_dir"] = str(cache_dir)
    if token is not None:
        dl_kwargs["token"] = token
    snap_dir = snapshot_download(**dl_kwargs)
    return pathlib.Path(snap_dir)


def _load_hf_config(mdir: pathlib.Path, *, trust_remote_code: bool = False) -> Any:
    import transformers
    from transformers import AutoConfig

    cfg_path = assert_contained_file(
        mdir, "config.json", "hf load config", allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,)
    )
    try:
        return AutoConfig.from_pretrained(str(mdir), local_files_only=True, trust_remote_code=trust_remote_code)
    except (KeyError, ValueError) as exc:
        if cfg_path is not None and cfg_path.is_file():
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("model_type") == "qwen4_moe":
                q4_cfg_cls = getattr(transformers, "Qwen4ExpConfig", None)
                if q4_cfg_cls is None:
                    try:
                        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

                        q4_cfg_cls = Qwen4ExpConfig
                    except ImportError:
                        q4_cfg_cls = None
                if q4_cfg_cls is not None:
                    patched = patch_qwen4_moe_config_dict(raw)
                    archs = patched.get("architectures")
                    if isinstance(archs, list):
                        patched["architectures"] = [
                            a.replace("Qwen4Moe", "Qwen4Exp") if isinstance(a, str) else a for a in archs
                        ]
                    return q4_cfg_cls(**patched)
        raise exc


def _set_param_or_buffer(root: Any, dotted_name: str, tensor: Any) -> bool:
    import torch.nn as nn

    parts = dotted_name.split(".")
    parent = _get_submodule(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    if parent is None:
        return False
    leaf = parts[-1]
    if leaf in getattr(parent, "_parameters", {}):
        old = parent._parameters[leaf]
        if old is not None and tuple(old.shape) != tuple(tensor.shape):
            raise ValueError(
                f"Passthrough parameter {dotted_name!r} shape mismatch: "
                f"checkpoint {tuple(tensor.shape)} != model {tuple(old.shape)}"
            )
        parent._parameters[leaf] = nn.Parameter(tensor.contiguous(), requires_grad=False)
        return True
    if leaf in getattr(parent, "_buffers", {}):
        old = parent._buffers[leaf]
        if old is not None and tuple(old.shape) != tuple(tensor.shape):
            raise ValueError(
                f"Passthrough buffer {dotted_name!r} shape mismatch: "
                f"checkpoint {tuple(tensor.shape)} != model {tuple(old.shape)}"
            )
        parent._buffers[leaf] = tensor.contiguous()
        return True
    return False


def _materialize_meta_buffers(model: Any, device: Any) -> None:
    """Re-initialize known non-persistent `meta` buffers (e.g., rotary `inv_freq`); fail closed on unknown buffers."""
    import torch

    unresolved: list[str] = []
    for mod_name, mod in list(model.named_modules()):
        meta_bufs = [bn for bn, b in mod._buffers.items() if b is not None and b.device.type == "meta"]
        if not meta_bufs:
            continue
        unknown = [bn for bn in meta_bufs if bn not in _KNOWN_RECOMPUTABLE_META_BUFFERS]
        if unknown:
            for bn in unknown:
                unresolved.append(f"{mod_name}.{bn}" if mod_name else bn)
            continue
        rebuilt = None
        if hasattr(mod, "config"):
            try:
                rebuilt = type(mod)(config=mod.config, device=device)
            except TypeError:
                try:
                    rebuilt = type(mod)(config=mod.config).to(device=device)
                except Exception:
                    rebuilt = None

        still_missing: list[str] = []
        for bn in meta_bufs:
            old_b = mod._buffers[bn]
            cand = rebuilt._buffers.get(bn) if rebuilt is not None else None
            if cand is not None and cand.device.type != "meta" and tuple(cand.shape) == tuple(old_b.shape):
                mod._buffers[bn] = cand.to(device=device)
            else:
                still_missing.append(bn)

        if still_missing and hasattr(model, "_init_weights") and not list(mod.named_parameters(recurse=False)):
            orig_meta = {bn: mod._buffers[bn] for bn in still_missing}
            sentinels_a: dict[str, Any] = {}
            for bn, old_b in orig_meta.items():
                buf_a = torch.zeros(old_b.shape, dtype=old_b.dtype, device=device)
                sentinels_a[bn] = buf_a
                mod._buffers[bn] = buf_a
            failed_bufs: set[str] = set()
            need_probe_b: list[str] = []
            try:
                model._init_weights(mod)
                for bn in still_missing:
                    old_b = orig_meta[bn]
                    cur = mod._buffers.get(bn)
                    if cur is None or cur.device.type == "meta" or tuple(cur.shape) != tuple(old_b.shape):
                        failed_bufs.add(bn)
                    elif cur is sentinels_a[bn]:
                        need_probe_b.append(bn)
                    else:
                        mod._buffers[bn] = cur.to(device=device)
                if need_probe_b:
                    snap_a = {bn: mod._buffers[bn].clone() for bn in need_probe_b}
                    for bn in need_probe_b:
                        old_b = orig_meta[bn]
                        mod._buffers[bn] = torch.ones(old_b.shape, dtype=old_b.dtype, device=device)
                    model._init_weights(mod)
                    for bn in need_probe_b:
                        old_b = orig_meta[bn]
                        cur_b = mod._buffers.get(bn)
                        if (
                            cur_b is None
                            or cur_b.device.type == "meta"
                            or tuple(cur_b.shape) != tuple(old_b.shape)
                            or not torch.equal(snap_a[bn], cur_b.to(device=snap_a[bn].device))
                        ):
                            failed_bufs.add(bn)
                        else:
                            mod._buffers[bn] = cur_b.to(device=device)
            except Exception:
                failed_bufs.update(still_missing)

            for bn in failed_bufs:
                mod._buffers[bn] = orig_meta[bn]
            still_missing = [bn for bn in still_missing if bn in failed_bufs]

        for bn in still_missing:
            unresolved.append(f"{mod_name}.{bn}" if mod_name else bn)
    if unresolved:
        raise RuntimeError(
            f"Refusing to zero-fill {len(unresolved)} unknown or unreconstructible meta buffer(s): {unresolved[:8]}"
        )


@contextlib.contextmanager
def _empty_weights_ctx():
    import torch

    try:
        from accelerate import init_empty_weights

        with init_empty_weights():
            yield
    except ImportError:
        with torch.device("meta"):
            yield


def _validate_offline_auto_map(cfg: Any, *, trust_remote_code: bool, local_files_only: bool) -> None:
    if not (trust_remote_code and local_files_only):
        return
    seen: set[int] = set()
    for obj in (cfg, cfg.get_text_config() if hasattr(cfg, "get_text_config") else None):
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        amap = getattr(obj, "auto_map", None)
        if not isinstance(amap, dict) or not amap:
            continue
        for raw in amap.values():
            entries = (raw,) if isinstance(raw, str) else (raw if isinstance(raw, (list, tuple)) else ())
            for val in entries:
                if isinstance(val, str) and "--" in val:
                    raise ValueError(f"Refusing cross-repository auto_map entry {val!r} when local_files_only=True")
        src = getattr(obj, "_name_or_path", None)
        if not isinstance(src, (str, os.PathLike)) or not str(src).strip() or not pathlib.Path(src).is_dir():
            raise ValueError(
                f"Refusing remote auto_map resolution from non-local _name_or_path={src!r} when local_files_only=True"
            )


def _build_empty_skeleton(
    cfg: Any,
    prefer_causal_lm: bool,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> Any:
    import transformers

    _validate_offline_auto_map(cfg, trust_remote_code=trust_remote_code, local_files_only=local_files_only)
    archs = list(getattr(cfg, "architectures", []) or [])
    amap = getattr(cfg, "auto_map", None)
    has_trusted_auto_map = bool(
        trust_remote_code
        and isinstance(amap, dict)
        and any(k in amap for k in ("AutoModelForImageTextToText", "AutoModelForCausalLM"))
    )
    if not prefer_causal_lm and not has_trusted_auto_map:
        for cls_name in archs:
            cls = getattr(transformers, cls_name, None)
            if cls is None and cls_name == "Qwen4MoeForConditionalGeneration":
                cls = getattr(transformers, "Qwen4ExpForConditionalGeneration", None)
            if cls is not None:
                cls_cfg = (
                    cfg.get_text_config()
                    if cls_name.endswith("ForCausalLM") and hasattr(cfg, "get_text_config")
                    else cfg
                )
                with _empty_weights_ctx():
                    return cls(cls_cfg)
        if any("ConditionalGeneration" in a for a in archs):
            auto_it = getattr(transformers, "AutoModelForImageTextToText", None)
            if auto_it is not None:
                with _empty_weights_ctx():
                    return auto_it.from_config(cfg, trust_remote_code=trust_remote_code)
    elif not prefer_causal_lm and isinstance(amap, dict) and "AutoModelForImageTextToText" in amap:
        auto_it = getattr(transformers, "AutoModelForImageTextToText", None)
        if auto_it is not None:
            with _empty_weights_ctx():
                return auto_it.from_config(cfg, trust_remote_code=trust_remote_code)
    with _empty_weights_ctx():
        try:
            return transformers.AutoModelForCausalLM.from_config(cfg, trust_remote_code=trust_remote_code)
        except (ValueError, KeyError):
            if hasattr(cfg, "get_text_config"):
                return transformers.AutoModelForCausalLM.from_config(
                    cfg.get_text_config(), trust_remote_code=trust_remote_code
                )
            raise


def _skeleton_path_candidates(raw_pfx: str, strip_lm_prefix: bool, *, is_moe: bool = False) -> list[str]:
    """Generate ordered model-skeleton submodule path candidates for a checkpoint prefix."""
    cands: list[str] = []

    def _add(p: str) -> None:
        if p and p not in cands:
            cands.append(p)

    if strip_lm_prefix and raw_pfx.startswith("model.language_model."):
        _add("model." + raw_pfx[len("model.language_model.") :])
    _add(raw_pfx)
    if raw_pfx.startswith("model.language_model."):
        rest = raw_pfx[len("model.language_model.") :]
        _add("model." + rest)
        _add(rest)
    elif raw_pfx.startswith("language_model.model."):
        rest = raw_pfx[len("language_model.model.") :]
        _add("model." + rest)
        _add(rest)
    elif raw_pfx.startswith("layers."):
        _add("model." + raw_pfx)
        _add("model.language_model." + raw_pfx)

    if is_moe:
        base_cands = list(cands)
        for c in base_cands:
            for src_s, dst_s in (
                (".ffn.experts", ".mlp.experts"),
                (".ffn.experts", ".block_sparse_moe.experts"),
                (".block_sparse_moe.experts", ".mlp.experts"),
                (".block_sparse_moe.experts", ".ffn.experts"),
                (".mlp.experts", ".block_sparse_moe.experts"),
                (".mlp.experts", ".ffn.experts"),
            ):
                if c.endswith(src_s):
                    _add(c[: -len(src_s)] + dst_s)
    return cands


def _resolve_skeleton_submodule(
    model: Any, raw_pfx: str, strip_lm_prefix: bool, *, is_moe: bool = False
) -> tuple[str, Any] | None:
    for cand in _skeleton_path_candidates(raw_pfx, strip_lm_prefix, is_moe=is_moe):
        mod = _get_submodule(model, cand)
        if mod is not None:
            return cand, mod
    return None


def _moe_block_returns_router_logits(parent_mod: Any) -> bool:
    cls_name = type(parent_mod).__name__
    try:
        src = inspect.getsource(type(parent_mod).forward)
        if re.search(r"return\s+[^#\n]+,\s*router_logits\b", src):
            return True
        if re.search(r"return\s+(?:final_)?hidden_states\s*(?:#.*)?$", src, re.MULTILINE):
            return False
    except (OSError, TypeError):
        pass
    return cls_name in ("Qwen3MoeSparseMoeBlock", "Qwen2MoeSparseMoeBlock", "MixtralSparseMoeBlock")


def _resolve_moe_norm_topk_prob(parent_mod: Any, tcfg: Any = None) -> bool:
    """Resolve top-k routing probability renormalization, defaulting True for Mixtral/PhiMoE/DBRX."""
    if hasattr(parent_mod, "norm_topk_prob"):
        val = getattr(parent_mod, "norm_topk_prob", None)
        if val is not None:
            return bool(val)
    if tcfg is not None and hasattr(tcfg, "norm_topk_prob"):
        val = getattr(tcfg, "norm_topk_prob", None)
        if val is not None:
            return bool(val)
    cls_low = type(parent_mod).__name__.lower()
    mt_low = str(getattr(tcfg, "model_type", "") or "").strip().lower() if tcfg is not None else ""
    return any(tok in cls_low for tok in ("mixtral", "phimoe", "dbrx")) or mt_low in ("mixtral", "phimoe", "dbrx")


def _patch_modulelist_moe_parent(parent_mod: Any, moe_mod: Any, hf_cfg: Any = None) -> None:
    """Bind fused `UTQMoE` forward onto a per-expert `ModuleList` MoE block (e.g. Qwen3Moe/Mixtral 4.x)."""
    import torch
    import torch.nn.functional as F

    if not hasattr(parent_mod, "gate"):
        raise RuntimeError(
            f"UTQMoE ModuleList parent {type(parent_mod).__name__!r} has no 'gate' router; cannot patch forward()"
        )

    returns_tuple = _moe_block_returns_router_logits(parent_mod)
    tcfg = hf_cfg.get_text_config() if (hf_cfg is not None and hasattr(hf_cfg, "get_text_config")) else hf_cfg
    default_top_k = int(
        getattr(parent_mod, "top_k", None)
        or getattr(parent_mod, "num_experts_per_tok", None)
        or (getattr(tcfg, "num_experts_per_tok", None) if tcfg is not None else None)
        or 2
    )
    default_norm_topk = _resolve_moe_norm_topk_prob(parent_mod, tcfg)
    default_scaling = float(
        getattr(parent_mod, "routed_scaling_factor", None)
        if hasattr(parent_mod, "routed_scaling_factor")
        else (getattr(tcfg, "routed_scaling_factor", 1.0) if tcfg is not None else 1.0)
    )

    def _utq_patched_moe_forward(self: Any, hidden_states: Any) -> Any:
        orig_shape = hidden_states.shape
        x2d = hidden_states.reshape(-1, int(orig_shape[-1]))
        gate_out = self.gate(x2d)
        router_logits = None
        if isinstance(gate_out, tuple):
            if len(gate_out) == 3:
                a, b, c = gate_out
                if hasattr(c, "dtype") and not c.is_floating_point():
                    router_logits, topk_weights, topk_idx = a, b, c
                elif hasattr(a, "dtype") and not a.is_floating_point():
                    topk_idx, topk_weights = a, b
                else:
                    router_logits, topk_idx, topk_weights = a, b, c
            elif len(gate_out) == 2:
                a, b = gate_out
                topk_idx, topk_weights = (a, b) if (hasattr(a, "dtype") and not a.is_floating_point()) else (b, a)
            else:
                raise RuntimeError(f"Unexpected MoE gate output tuple length {len(gate_out)}")
        else:
            router_logits = gate_out
            probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
            topk_weights, topk_idx = torch.topk(probs, default_top_k, dim=-1)
            if default_norm_topk:
                topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            if default_scaling != 1.0:
                topk_weights = topk_weights * default_scaling
            topk_weights = topk_weights.to(dtype=hidden_states.dtype)

        y = moe_mod(x2d, topk_idx, topk_weights).reshape(orig_shape)
        if getattr(self, "shared_experts", None) is not None:
            y = y + self.shared_experts(hidden_states)
        elif getattr(self, "shared_expert", None) is not None:
            se_out = self.shared_expert(hidden_states)
            if getattr(self, "shared_expert_gate", None) is not None:
                se_out = torch.sigmoid(self.shared_expert_gate(hidden_states)) * se_out
            y = y + se_out
        return (y, router_logits) if returns_tuple else y

    parent_mod.forward = types.MethodType(_utq_patched_moe_forward, parent_mod)
    parent_mod._utq_patched_moe_block = True


def _parse_unique_moe_layer_indices(
    moe_groups: dict[str, dict[str, tuple[str, dict[str, Any]]]],
) -> dict[str, int]:
    """Parse layer index for each MoE group and fail closed on missing or duplicate layer indices."""
    layer_by_pfx: dict[str, int] = {}
    seen_layers: dict[int, str] = {}
    for experts_pfx in sorted(moe_groups):
        m_lid = _LAYER_INDEX_RX.search(experts_pfx)
        if m_lid is None:
            raise ValueError(f"Unable to parse layer index from UTQ MoE prefix {experts_pfx!r}")
        layer_idx = int(m_lid.group(1))
        if layer_idx in seen_layers:
            raise ValueError(
                f"Duplicate UTQ MoE layer index {layer_idx}: both {seen_layers[layer_idx]!r} "
                f"and {experts_pfx!r} claim layer {layer_idx}"
            )
        seen_layers[layer_idx] = experts_pfx
        layer_by_pfx[experts_pfx] = layer_idx
    return layer_by_pfx


def _group_moe_triplets(
    tensors_cfg: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, tuple[str, dict[str, Any]]]], list[tuple[str, dict[str, Any]]]]:
    """Separate `kind='moe'` entries into per-experts-module triplets vs non-MoE entries."""
    moe_groups: dict[str, dict[str, tuple[str, dict[str, Any]]]] = {}
    non_moe: list[tuple[str, dict[str, Any]]] = []
    for pfx, tinfo in tensors_cfg.items():
        if str(tinfo["kind"]) == "moe":
            if "." not in pfx:
                raise ValueError(f"Malformed MoE tensor prefix (missing experts parent): {pfx!r}")
            parent_pfx, leaf = pfx.rsplit(".", 1)
            grp = moe_groups.setdefault(parent_pfx, {})
            if leaf in grp:
                raise ValueError(f"Duplicate MoE projection {leaf!r} under {parent_pfx!r}")
            grp[leaf] = (pfx, tinfo)
        else:
            non_moe.append((pfx, tinfo))

    for parent_pfx, grp in moe_groups.items():
        leaves = set(grp.keys())
        if leaves not in ({"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}):
            raise ValueError(
                f"Incomplete or unrecognized MoE projection triplet under {parent_pfx!r}: {sorted(leaves)}"
            )
        shards = {str(tinfo["shard"]) for _, tinfo in grp.values()}
        if len(shards) != 1:
            raise ValueError(
                f"MoE triplet under {parent_pfx!r} spans multiple shards {sorted(shards)}; "
                "utq_cuda_load_moe_shard requires gate/up/down in one shard"
            )
    if moe_groups:
        _parse_unique_moe_layer_indices(moe_groups)
    return moe_groups, non_moe


def _dequantize_fp8_passthrough_tensor(
    weight: Any, scale: Any | None, *, out_dtype: Any, weight_name: str = ""
) -> Any:
    """Dequantize an FP8 passthrough weight with required scalar, per-channel, or 2D block scale (F32/BF16/UE8M0)."""
    import torch

    if scale is None:
        raise ValueError(
            f"FP8 passthrough weight {weight_name or '<unnamed>'!r} (shape={tuple(weight.shape)}) is missing "
            "its companion scale tensor (expected .weight_scale_inv, .weight_scale, .scale_inv, or .scale); "
            "refusing to load raw unscaled FP8 codes."
        )
    wf = weight.to(dtype=torch.float32)
    sf = torch.pow(2.0, scale.to(dtype=torch.float32) - 127.0) if scale.dtype == torch.uint8 else scale.to(dtype=torch.float32)
    if sf.ndim == 0 or int(sf.numel()) == 1:
        return (wf * sf.reshape(1)).to(dtype=out_dtype)
    if wf.ndim == 2 and sf.ndim == 1:
        r_dim, c_dim, s_len = int(wf.shape[0]), int(wf.shape[1]), int(sf.shape[0])
        if s_len == r_dim:
            return (wf * sf[:, None]).to(dtype=out_dtype)
        if s_len == c_dim:
            return (wf * sf[None, :]).to(dtype=out_dtype)
        raise ValueError(
            f"Incompatible 1-D FP8 scale shape {tuple(sf.shape)} for 2-D weight {weight_name or '<unnamed>'!r} shape {tuple(wf.shape)}"
        )
    if wf.ndim == 2 and sf.ndim == 2:
        r_dim, c_dim = int(wf.shape[0]), int(wf.shape[1])
        sr_dim, sc_dim = int(sf.shape[0]), int(sf.shape[1])
        if sr_dim <= 0 or sc_dim <= 0 or sr_dim > r_dim or sc_dim > c_dim:
            raise ValueError(
                f"Incompatible 2-D FP8 block-scale shape {tuple(sf.shape)} for weight {weight_name or '<unnamed>'!r} shape {tuple(wf.shape)}"
            )
        if (sr_dim in (1, r_dim) and sc_dim == 1) or (sr_dim == 1 and sc_dim == c_dim):
            return (wf * sf).to(dtype=out_dtype)
        br, bc = (r_dim + sr_dim - 1) // sr_dim, (c_dim + sc_dim - 1) // sc_dim
        if (sr_dim - 1) * br >= r_dim or (sc_dim - 1) * bc >= c_dim:
            raise ValueError(
                f"Incompatible 2-D FP8 block-scale tiling {tuple(sf.shape)} for weight {weight_name or '<unnamed>'!r} shape {tuple(wf.shape)}"
            )
        sf_exp = sf.repeat_interleave(br, dim=0)[:r_dim, :].repeat_interleave(bc, dim=1)[:, :c_dim]
        return (wf * sf_exp).to(dtype=out_dtype)
    try:
        return (wf * sf).to(dtype=out_dtype)
    except RuntimeError as exc:
        raise ValueError(
            f"Incompatible FP8 scale shape {tuple(sf.shape)} for weight {weight_name or '<unnamed>'!r} shape {tuple(wf.shape)}: {exc}"
        ) from exc
