# SPDX-License-Identifier: Apache-2.0
"""Checkpoint/prefix resolution, MoE triplet validation, and chunked embedding materializer for `utq.vllm`."""
from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any

from .._core.cuda_ops import materialize_embedding_requested
from .._core.env import env_bool
from .._core.model_specs import (
    DEFAULT_FUSED_SUFFIX_MAP, EMBED_PREFIXES, LM_HEAD_PREFIXES,
    is_mtp_key, is_utq_packed_tensor, is_visual_key, merge_packed_modules_mapping,
    read_config_tie_word_embeddings, resolve_tied_word_embeddings,
)
from ..pack import verify_utq_safetensors

_UTQ_SKIP_SUFFIXES: tuple[str, ...] = (".trellis", ".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id")


def is_utq_packed_key(name: str, utq_prefixes: Any = None, tensors_meta: dict[str, Any] | None = None) -> bool:
    """Return True if `name` is a UTQ-owned packed tensor (preserving base-owned passthrough `.scales`)."""
    tmap = tensors_meta if isinstance(tensors_meta, dict) else ({str(p): {} for p in utq_prefixes} if utq_prefixes else None)
    return is_utq_packed_tensor(name, tmap, candidate_fn=_prefix_candidates)
_MOE_LAYER_INDEX_RX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_MOE_TRIPLET_SCHEMES: tuple[tuple[str, str, str], ...] = (
    ("gate_proj", "up_proj", "down_proj"),
    ("w1", "w3", "w2"),
)
_MOE_VALID_LEAVES: frozenset[str] = frozenset({"gate_proj", "up_proj", "down_proj", "w1", "w3", "w2"})
_MOE_BLOCK_SUFFIXES: tuple[str, ...] = (".mlp.experts", ".ffn.experts", ".block_sparse_moe.experts")


def resolve_checkpoint_dir(
    model_name: str | pathlib.Path,
    revision: str | None = None,
    *,
    local_files_only: bool | None = None,
) -> pathlib.Path:
    """Resolve a local checkpoint path or cached/remote Hugging Face Hub repo to a local directory."""
    cand = pathlib.Path(model_name).expanduser()
    if cand.is_dir():
        return cand
    raw = str(model_name).strip()
    if (
        isinstance(model_name, pathlib.Path)
        or not raw
        or raw.startswith(("/", "./", "../", "~"))
        or raw.endswith("/")
        or (os.sep != "/" and os.sep in raw)
        or raw.count("/") != 1
    ):
        raise FileNotFoundError(f"UTQ checkpoint directory does not exist: {model_name}")
    from huggingface_hub import snapshot_download

    env_offline = env_bool("HF_HUB_OFFLINE", default=False, strict=False)
    eff_local_only = env_offline if local_files_only is None else bool(local_files_only)
    return pathlib.Path(snapshot_download(repo_id=raw, revision=revision, local_files_only=eff_local_only))


def _prefix_candidates(vllm_prefix: str) -> list[str]:
    """Bidirectionally expand HF/vLLM VLM & text prefix variants (never matching `mtp.*` to backbone)."""
    out: list[str] = []

    def _add(p: str) -> None:
        if p and p not in out:
            out.append(p)

    _add(vllm_prefix)
    if is_mtp_key(vllm_prefix):
        return out
    if vllm_prefix.startswith("model.language_model.model."):
        rest = vllm_prefix[len("model.language_model.model.") :]
        _add("model.language_model." + rest)
        _add("language_model.model." + rest)
        _add("model." + rest)
        _add(rest)
    elif vllm_prefix.startswith("language_model.model."):
        rest = vllm_prefix[len("language_model.model.") :]
        _add("model.language_model." + rest)
        _add("model." + rest)
        _add(rest)
    elif vllm_prefix.startswith("model.language_model."):
        rest = vllm_prefix[len("model.language_model.") :]
        _add("language_model.model." + rest)
        _add("model." + rest)
        _add(rest)
    elif vllm_prefix.startswith("language_model."):
        rest = vllm_prefix[len("language_model.") :]
        _add("model.language_model." + rest)
        _add("model." + rest)
        _add(rest)
    elif vllm_prefix.startswith("model.visual."):
        rest = vllm_prefix[len("model.visual.") :]
        _add("visual." + rest)
    elif vllm_prefix.startswith("visual."):
        rest = vllm_prefix[len("visual.") :]
        _add("model.visual." + rest)
    elif vllm_prefix.startswith("model."):
        rest = vllm_prefix[len("model.") :]
        _add("model.language_model." + rest)
        _add("language_model.model." + rest)
        _add(rest)
    else:
        _add("model.language_model." + vllm_prefix)
        _add("language_model.model." + vllm_prefix)
        _add("model." + vllm_prefix)

    if vllm_prefix == "lm_head" or vllm_prefix.endswith(".lm_head"):
        _add("lm_head")
        _add("language_model.lm_head")
        _add("model.lm_head")
        _add("head")
    elif vllm_prefix == "head" or vllm_prefix.endswith(".head"):
        _add("head")
        _add("lm_head")
        _add("language_model.lm_head")
        _add("model.lm_head")
    if vllm_prefix == "embed" or vllm_prefix.endswith(".embed"):
        _add("embed")
        _add("embed_tokens")
        _add("model.embed_tokens")
        _add("language_model.model.embed_tokens")
    elif vllm_prefix == "embed_tokens" or vllm_prefix.endswith(".embed_tokens"):
        _add("embed")
        _add("model.embed")
        _add("language_model.model.embed")
    return out


def _canonical_weight_variants(weight_key: str) -> list[str]:
    """Return bidirectional HF/vLLM weight key variants (for post-`hf_to_vllm_mapper` matching)."""
    out: list[str] = []

    def _add(k: str) -> None:
        if k and k not in out:
            out.append(k)

    seeds = [weight_key]
    if weight_key.endswith(".ffn.gate.e_score_correction_bias"):
        seeds.append(weight_key[: -len("e_score_correction_bias")] + "bias")
    elif weight_key.endswith(".ffn.gate.bias"):
        seeds.append(weight_key[: -len("bias")] + "e_score_correction_bias")
    if ".shared_experts.down_proj" in weight_key:
        seeds.append(weight_key.replace(".shared_experts.down_proj", ".shared_experts.w2"))
    elif ".shared_experts.w2" in weight_key:
        seeds.append(weight_key.replace(".shared_experts.w2", ".shared_experts.down_proj"))

    for key in seeds:
        _add(key)
        matched_suf = False
        for suf in (
            ".weight",
            ".bias",
            ".e_score_correction_bias",
            ".scales",
            ".weight_scale",
            ".weight_scale_inv",
            ".gate_up_proj",
            ".down_proj",
        ):
            if key.endswith(suf):
                stem = key[: -len(suf)]
                for cand in _prefix_candidates(stem):
                    _add(cand + suf)
                matched_suf = True
                break
        if not matched_suf:
            for cand in _prefix_candidates(key):
                _add(cand)
    return out


def _is_lm_head_prefix(prefix: str) -> bool:
    return prefix in LM_HEAD_PREFIXES or prefix.endswith(".lm_head") or prefix.endswith(".head")


def _is_shared_vocab_prefix(prefix: str) -> bool:
    return (
        _is_lm_head_prefix(prefix)
        or prefix in EMBED_PREFIXES
        or prefix.endswith(".embed_tokens")
        or prefix.endswith(".embed")
    )


def _claim_utq_prefixes(
    state: Any, vllm_prefix: str, ckpt_prefixes: list[str], *, allow_shared: bool = False
) -> bool:
    """Record claimed checkpoint UTQ prefixes; fail closed on non-shared duplicates. Returns True if newly claimed."""
    owners: dict[str, str] = getattr(state, "claimed_utq_owners", None)
    if owners is None:
        owners = {}
        state.claimed_utq_owners = owners
    newly_claimed = False
    for ckpt_pfx in ckpt_prefixes:
        prev = owners.get(ckpt_pfx)
        if prev is None:
            owners[ckpt_pfx] = vllm_prefix
            state.claimed_utq_prefixes.add(ckpt_pfx)
            newly_claimed = True
        elif prev != vllm_prefix and not (allow_shared and _is_shared_vocab_prefix(ckpt_pfx)):
            raise ValueError(
                f"UTQ duplicate module claim: checkpoint tensor {ckpt_pfx!r} was already claimed by "
                f"vLLM module {prev!r} and cannot also be bound to {vllm_prefix!r} "
                "(draft/MTP heads must not alias backbone UTQ weights)"
            )
    return newly_claimed


def _verify_passthrough_completeness_impl(quant_config: Any, state: Any) -> None:
    """Verify all expected passthrough tensors, UTQ embeddings, and unquantized linears were loaded."""
    has_visual_modules = any(is_visual_key(p) for p in state.unquantized_linear_prefixes)
    expected_pt = {
        k
        for k in quant_config.passthrough_tensors
        if not is_mtp_key(k) and (has_visual_modules or not is_visual_key(k))
    }
    missing_pt = sorted(
        k for k in expected_pt if not any(v in state.seen_passthrough_keys for v in _canonical_weight_variants(k))
    )
    if missing_pt:
        raise ValueError(
            f"UTQ passthrough completeness check failed: {len(missing_pt)} expected passthrough "
            f"tensor(s) were not loaded from checkpoint (first 8: {missing_pt[:8]})"
        )
    expected_embs = {
        pfx
        for pfx, info in quant_config.tensors.items()
        if str(info.get("kind")) == "embedding" and not is_visual_key(pfx)
    }
    missing_embs = sorted(expected_embs - (state.materialized_embeddings | state.native_embeddings))
    if missing_embs:
        raise ValueError(
            f"UTQ embedding completeness check failed: {len(missing_embs)} UTQ embedding tensor(s) "
            f"were neither materialized nor bound to UTQEmbeddingMethod (first 5: {missing_embs[:5]})"
        )
    uninit_linears: list[str] = []
    packed_map = getattr(quant_config, "packed_modules_mapping", None)
    has_visual_pt = any(is_visual_key(k) for k in quant_config.passthrough_tensors)
    for vllm_pfx in sorted(state.unquantized_linear_prefixes):
        if is_mtp_key(vllm_pfx):
            continue
        if is_visual_key(vllm_pfx) and quant_config.packaging_mode == "overlay" and not has_visual_pt:
            continue
        if (vllm_pfx == "lm_head" or vllm_pfx.endswith(".lm_head")) and (
            getattr(quant_config, "tie_word_embeddings", False)
            or any(info.get("tied_weights") is True for info in quant_config.tensors.values())
        ):
            continue
        for cand_names in _passthrough_weight_candidates(vllm_pfx, packed_modules_mapping=packed_map):
            if not any(c in state.seen_passthrough_keys for c in cand_names):
                uninit_linears.append(f"{vllm_pfx} (expected one of {cand_names[:3]})")
                break
    if uninit_linears:
        raise ValueError(
            f"UTQ completeness check failed: {len(uninit_linears)} unquantized linear module(s) "
            f"stayed uninitialized (first 5: {uninit_linears[:5]})"
        )


def _find_in_tensors(vllm_prefix: str, tensors: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    for cand in _prefix_candidates(vllm_prefix):
        if cand in tensors:
            return cand, tensors[cand]
    return None


def _resolve_utq_embed_entry(
    quant_config: Any, prefix: str, org_vocab_size: int | None, embedding_dim: int | None
) -> tuple[str, dict[str, Any]] | None:
    tensors = getattr(quant_config, "tensors", None) or {}
    if prefix:
        hit = _find_in_tensors(prefix, tensors)
        return hit if (hit is not None and str(hit[1].get("kind")) == "embedding") else None
    if org_vocab_size is None or embedding_dim is None:
        return None
    cands: list[tuple[str, dict[str, Any]]] = []
    for pfx, tinfo in tensors.items():
        if not isinstance(tinfo, dict) or str(tinfo.get("kind")) != "embedding" or is_visual_key(pfx):
            continue
        osh = tinfo.get("orig_shape") or tinfo.get("shape")
        if isinstance(osh, list) and len(osh) == 2:
            if int(osh[0]) == int(org_vocab_size) and int(osh[1]) == int(embedding_dim):
                cands.append((pfx, tinfo))
    return cands[0] if len(cands) == 1 else None


def _extract_tie_word_embeddings(hf_config: Any = None, model_dir: pathlib.Path | None = None) -> bool:
    tie, _ = read_config_tie_word_embeddings((hf_config, model_dir))
    return bool(tie) if tie is not None else False


def _should_use_native_utq_embedding(quant_config: Any, tinfo: dict[str, Any]) -> bool:
    if materialize_embedding_requested() or bool(getattr(quant_config, "_has_ple_layers", False)):
        return False
    tensors = getattr(quant_config, "tensors", None) or {}
    has_separate_lm_head = _find_in_tensors("lm_head", tensors) is not None
    explicit_tied = tinfo.get("tied_weights")
    cfg_tie = getattr(quant_config, "_cfg_tie_word_embeddings", None)
    has_cfg = bool(getattr(quant_config, "_has_hf_config", False))
    if cfg_tie is None and bool(getattr(quant_config, "tie_word_embeddings", False)):
        cfg_tie = True
    if cfg_tie is None:
        try:
            import vllm.config as _vllm_config

            vcfg = _vllm_config.get_current_vllm_config_or_none()
            mcfg = getattr(vcfg, "model_config", None) if vcfg is not None else None
            hf_cfg = getattr(mcfg, "hf_text_config", None) or getattr(mcfg, "hf_config", None)
            if hf_cfg is not None:
                v_tie, v_has = read_config_tie_word_embeddings(hf_cfg)
                if v_tie is not None:
                    cfg_tie = v_tie
                has_cfg = has_cfg or v_has
        except Exception:
            pass
    is_tied = resolve_tied_word_embeddings(
        explicit_override=True if bool(explicit_tied) else None,
        config_tie=cfg_tie,
        has_config=has_cfg,
        has_separate_lm_head=has_separate_lm_head,
    )
    return not bool(is_tied)


def resolve_utq_linear_specs(
    vllm_prefix: str,
    tensors: dict[str, dict[str, Any]],
    packed_modules_mapping: dict[str, list[str]] | None = None,
) -> list[tuple[str, dict[str, Any]]] | None:
    """Resolve a vLLM linear/LM-head prefix to ordered `[(ckpt_prefix, tinfo), ...]` or `None`."""
    direct = _find_in_tensors(vllm_prefix, tensors)
    if direct is not None:
        ckpt_pfx, tinfo = direct
        if str(tinfo.get("kind")) != "dense":
            raise NotImplementedError(
                f"UTQ linear prefix {vllm_prefix!r} resolved to kind={tinfo.get('kind')!r}; expected 'dense'."
            )
        return [(ckpt_pfx, tinfo)]

    parent, sep, leaf = vllm_prefix.rpartition(".")
    fused_map = merge_packed_modules_mapping(
        packed_modules_mapping, default_map=DEFAULT_FUSED_SUFFIX_MAP, override_defaults=True
    )
    sub_leaves = fused_map.get(leaf)
    if not sub_leaves:
        return None

    found: list[tuple[str, dict[str, Any]]] = []
    missing_leaves: list[str] = []
    for sub in sub_leaves:
        if sub.startswith("_"):
            continue
        sub_vllm = f"{parent}{sep}{sub}" if sep else sub
        hit = _find_in_tensors(sub_vllm, tensors)
        if hit is None:
            missing_leaves.append(sub)
        else:
            ckpt_pfx, tinfo = hit
            if str(tinfo.get("kind")) != "dense":
                raise NotImplementedError(
                    f"UTQ fused sub-projection {sub_vllm!r} has kind={tinfo.get('kind')!r}; expected 'dense'."
                )
            found.append((ckpt_pfx, tinfo))

    if not found:
        return None
    if missing_leaves:
        raise NotImplementedError(
            f"Fused projection {vllm_prefix!r} is partially quantized in utq_config.json "
            f"(quantized={[p for p, _ in found]}, missing={missing_leaves}); "
            "all sub-projections of a fused linear must be either UTQ-quantized or passthrough."
        )
    return found


def _extract_moe_layer_idx(prefix: str) -> int | None:
    m = _MOE_LAYER_INDEX_RX.search(prefix)
    return int(m.group(1)) if m is not None else None


def _moe_base_candidates(vllm_prefix: str) -> list[str]:
    out: list[str] = []

    def _add(p: str) -> None:
        if p and p not in out:
            out.append(p)

    seeds: list[str] = []
    for cand in _prefix_candidates(vllm_prefix):
        seeds.append(cand)
        if not cand.endswith(".experts"):
            seeds.append(f"{cand}.experts")
    for cand in seeds:
        _add(cand)
        for suf in _MOE_BLOCK_SUFFIXES:
            if cand.endswith(suf):
                stem = cand[: -len(suf)]
                for alt in _MOE_BLOCK_SUFFIXES:
                    if alt != suf:
                        _add(stem + alt)
    return out


def resolve_utq_moe_triplet(
    vllm_prefix: str, tensors: dict[str, dict[str, Any]]
) -> tuple[tuple[str, dict[str, Any]], tuple[str, dict[str, Any]], tuple[str, dict[str, Any]]] | None:
    """Resolve a vLLM `FusedMoE` prefix to `((gate_pfx, info), (up_pfx, info), (down_pfx, info))` or `None`."""
    for base in _moe_base_candidates(vllm_prefix):
        for g_leaf, u_leaf, d_leaf in _MOE_TRIPLET_SCHEMES:
            gk, uk, dk = f"{base}.{g_leaf}", f"{base}.{u_leaf}", f"{base}.{d_leaf}"
            present = [k for k in (gk, uk, dk) if k in tensors]
            if not present:
                continue
            if len(present) != 3:
                missing = [k for k in (gk, uk, dk) if k not in tensors]
                raise ValueError(
                    f"UTQ MoE prefix {vllm_prefix!r} matched an incomplete triplet under {base!r}: "
                    f"present={present}, missing={missing}"
                )
            g_info, u_info, d_info = tensors[gk], tensors[uk], tensors[dk]
            for key, info in ((gk, g_info), (uk, u_info), (dk, d_info)):
                if not isinstance(info, dict) or str(info.get("kind")) != "moe":
                    raise ValueError(
                        f"UTQ MoE triplet entry {key!r} has kind={info.get('kind') if isinstance(info, dict) else None!r}; expected 'moe'."
                    )
            shards = {str(g_info.get("shard") or ""), str(u_info.get("shard") or ""), str(d_info.get("shard") or "")}
            if len(shards) != 1 or "" in shards:
                raise ValueError(f"UTQ MoE triplet under {base!r} must reside in a single shard, got {sorted(shards)}")
            if _extract_moe_layer_idx(base) is None:
                raise ValueError(f"UTQ MoE triplet base {base!r} does not contain a '.layers.<idx>.' index")
            return (gk, g_info), (uk, u_info), (dk, d_info)
    return None


def _validate_moe_triplets(
    tensors: dict[str, dict[str, Any]],
) -> dict[int, tuple[tuple[str, dict[str, Any]], tuple[str, dict[str, Any]], tuple[str, dict[str, Any]]]]:
    grouped: dict[str, dict[str, tuple[str, dict[str, Any]]]] = {}
    for pfx, info in tensors.items():
        if not isinstance(info, dict) or str(info.get("kind")) != "moe" or is_visual_key(pfx):
            continue
        base, sep, leaf = pfx.rpartition(".")
        if not sep or leaf not in _MOE_VALID_LEAVES:
            raise ValueError(
                f"UTQ MoE tensor {pfx!r} has unrecognized leaf {leaf!r} (expected one of {sorted(_MOE_VALID_LEAVES)})"
            )
        grouped.setdefault(base, {})[leaf] = (pfx, info)

    by_layer: dict[int, tuple[tuple[str, dict[str, Any]], tuple[str, dict[str, Any]], tuple[str, dict[str, Any]]]] = {}
    for base, leaves in sorted(grouped.items()):
        layer_idx = _extract_moe_layer_idx(base)
        if layer_idx is None:
            raise ValueError(f"UTQ MoE triplet base {base!r} does not contain a '.layers.<idx>.' index")
        if layer_idx in by_layer:
            raise ValueError(f"Duplicate UTQ MoE layer_idx={layer_idx} found at {base!r}")
        matched = None
        for g_leaf, u_leaf, d_leaf in _MOE_TRIPLET_SCHEMES:
            if set(leaves.keys()) == {g_leaf, u_leaf, d_leaf}:
                matched = (leaves[g_leaf], leaves[u_leaf], leaves[d_leaf])
                break
        if matched is None:
            raise ValueError(f"UTQ MoE triplet at {base!r} is incomplete or mixed: got leaves {sorted(leaves.keys())}")
        shards = {str(item[1].get("shard") or "") for item in matched}
        if len(shards) != 1 or "" in shards:
            raise ValueError(f"UTQ MoE triplet at {base!r} spans multiple or missing shards: {sorted(shards)}")
        by_layer[layer_idx] = matched
    return by_layer


def _validate_moe_tp_alignment(tensors: dict[str, dict[str, Any]], tp_world: int) -> None:
    world = int(tp_world)
    if world <= 1:
        return
    triplets = _validate_moe_triplets(tensors)
    align = 128 * world
    for layer_idx, ((g_pfx, g_info), (u_pfx, u_info), (d_pfx, d_info)) in sorted(triplets.items()):
        for label, pfx, info, i_axis in (("gate", g_pfx, g_info, 1), ("up", u_pfx, u_info, 1), ("down", d_pfx, d_info, 2)):
            sh = info.get("shape")
            if isinstance(sh, list) and len(sh) == 3:
                pad_i = int(sh[i_axis])
                if pad_i % align != 0:
                    raise ValueError(
                        f"UTQ MoE layer {layer_idx} ({label}={pfx!r}) intermediate_size={pad_i} is not "
                        f"divisible by 128 * tp_world ({align}) required for zero-requantization TP={world} slicing."
                    )
                osh = info.get("orig_shape")
                if isinstance(osh, list) and len(osh) == 3 and int(osh[i_axis]) != pad_i:
                    raise ValueError(
                        f"UTQ MoE layer {layer_idx} ({label}={pfx!r}) has padded intermediate_size "
                        f"(orig={int(osh[i_axis])} != padded={pad_i}); zero-requantization TP={world} "
                        f"requires unpadded intermediate_size % {align} == 0."
                    )


def _passthrough_weight_candidates(
    vllm_prefix: str, packed_modules_mapping: dict[str, list[str]] | None = None
) -> list[list[str]]:
    parent, sep, leaf = vllm_prefix.rpartition(".")
    fused_map = merge_packed_modules_mapping(
        packed_modules_mapping, default_map=DEFAULT_FUSED_SUFFIX_MAP, override_defaults=True
    )
    sub_leaves = fused_map.get(leaf)
    if sub_leaves:
        direct_cands = [f"{c}.weight" for c in _prefix_candidates(vllm_prefix)]
        groups: list[list[str]] = []
        for sub in sub_leaves:
            if sub.startswith("_"):
                continue
            sub_vllm = f"{parent}{sep}{sub}" if sep else sub
            groups.append(direct_cands + [f"{c}.weight" for c in _prefix_candidates(sub_vllm)])
        return groups
    return [[f"{c}.weight" for c in _prefix_candidates(vllm_prefix)]]


def _normalize_vllm_activation(activation: Any, configured_act_mode: int) -> int:
    if activation is None:
        return int(configured_act_mode)
    raw = getattr(activation, "value", activation)
    norm = raw.strip().lower() if isinstance(raw, str) else str(getattr(activation, "name", raw)).strip().lower()
    if "." in norm:
        norm = norm.rsplit(".", 1)[-1]
    if norm in ("", "silu", "swiglu"):
        return int(configured_act_mode)
    if norm in ("swigluoai", "swiglu_oai", "gpt_oss", "swiglu_gptoss"):
        return 2 if int(configured_act_mode) == 0 else int(configured_act_mode)
    if norm in ("situ", "situ_glu", "situglu"):
        return 3 if int(configured_act_mode) == 0 else int(configured_act_mode)
    raise NotImplementedError(
        f"UTQMoEMethod does not support activation={activation!r} (supported: silu/swiglu, swigluoai, situ)."
    )


_normalize_vllm_moe_activation = _normalize_vllm_activation


def _materialize_embedding_chunked(
    shard_path: pathlib.Path, prefix: str, tinfo: dict[str, Any], *, out_dtype: Any, chunk_tiles: int = 128
) -> Any:
    """Materialize a `utq.v1` `kind='embedding'` tensor into `[V, D]` on CPU using bounded tile scratch."""
    import torch
    from safetensors import safe_open

    from ..decode import dequantize_utq_tensor

    info = verify_utq_safetensors(shard_path, strict_utq=True, strict_align=False)
    meta = info["metadata"]
    cb_map = json.loads(meta.get("codebook_map_json", "{}"))
    su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
    orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
    eff_cb = int(tinfo["codebook_id"]) if "codebook_id" in tinfo else int(cb_map.get(prefix, meta["codebook_id"]))
    eff_orig = tinfo.get("orig_shape") or orig_shapes.get(prefix)
    cfg_alias = tinfo.get("signs_alias")

    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        tw = f.get_tensor(f"{prefix}.trellis")
        sr = f.get_tensor(f"{prefix}.scales")
        shard_alias = su_aliases.get(prefix)
        if cfg_alias is not None and shard_alias is not None and cfg_alias != shard_alias:
            raise ValueError(
                f"{prefix}: signs_alias={cfg_alias!r} disagrees with shard signs_alias_json={shard_alias!r}"
            )
        su_key = f"{prefix}.signs" if f"{prefix}.signs" in keys else (shard_alias or cfg_alias)
        if not su_key or su_key not in keys:
            raise KeyError(f"{prefix}: missing same-shard signs tensor {su_key!r} in {shard_path}")
        su = f.get_tensor(su_key)

    n_rt, n_cb = int(tw.shape[0]), int(tw.shape[1])
    orig_v = int(eff_orig[0]) if (isinstance(eff_orig, list) and len(eff_orig) == 2) else n_rt * 32
    orig_d = int(eff_orig[1]) if (isinstance(eff_orig, list) and len(eff_orig) == 2) else n_cb * 8
    work_dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    out_cpu = torch.empty((orig_v, orig_d), dtype=out_dtype, device="cpu")
    with torch.no_grad():
        for rt0 in range(0, n_rt, chunk_tiles):
            rt1 = min(rt0 + chunk_tiles, n_rt)
            row_start = rt0 * 32
            row_end = min(rt1 * 32, orig_v)
            if row_end <= row_start:
                continue
            rows = dequantize_utq_tensor(
                tw[rt0:rt1],
                sr[row_start : rt1 * 32],
                su,
                cb_id=eff_cb,
                orig_shape=[row_end - row_start, orig_d],
                device=work_dev,
                out_dtype=out_dtype,
            )
            out_cpu[row_start:row_end].copy_(rows.cpu())
            del rows
    if work_dev.type == "cuda":
        torch.cuda.empty_cache()
    return out_cpu
