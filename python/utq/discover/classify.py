# SPDX-License-Identifier: Apache-2.0
"""Classify physical checkpoint headers without importing model definitions."""
from __future__ import annotations

import re
from collections import defaultdict

from .._core.discovery import config_num_hidden_layers, logical_nk, scale_companions, validate_stacked_moe_geometry
from .._core.paths import parse_strict_int


class DiscoveryReportError(ValueError):
    """The checkpoint or its approval cannot be verified."""


_ID = r"(?:0|[1-9][0-9]*)"
_LAYER = re.compile(rf"^(.+?)\.({_ID})\.(.+)\Z", re.ASCII)
_EXPERT = re.compile(
    r"(?:(?:mlp|ffn|moe|block_sparse_moe|feed_forward)\.)?experts\."
    rf"(?:({_ID})\.)?(gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3|fc1|fc2)(?:\.weight(?:_packed)?)?\Z", re.ASCII,
)
_ATTENTION = {
    "q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "qkv_proj", "c_attn", "c_proj", "query_key_value",
    "q", "k", "v", "o", "w_pack", "q_b_proj", "kv_b_proj", "dense", "wq", "wk", "wv", "wo", "query", "key", "value",
}
_MLP = {
    "gate_proj", "up_proj", "down_proj", "gate_up_proj", "w1", "w2", "w3", "fc1", "fc2", "c_fc", "c_proj",
    "dense_h_to_4h", "dense_4h_to_h",
}
_ROUTERS = {
    "gate", "router", "gate_router", "shared_expert_gate", "shared_experts_gate", "experts_gate",
    "e_score_correction_bias",
}
_LOW_RANK = ("lora_", "ia3_", "adapter", "bottleneck_u", "bottleneck_v", "low_rank")
_FLOAT = {"BF16", "F16", "F32", "F8_E4M3", "F8_E4M3FN", "F8_E5M2"}
_EMBED = {"embed_tokens", "wte", "tok_embeddings", "embed_in", "word_embeddings"}
_HEAD = {"lm_head", "embed_out", "output"}


def _auxiliary(parts):
    for p in parts:
        if p.startswith(("vision", "visual", "image_tower")) or p in {"vit", "aligner", "image_encoder"}:
            return "vision"
        if p.startswith(("audio", "speech")):
            return "audio"
        if p.startswith(("mtp", "nextn_predict")):
            return "mtp"
        if p.startswith(("ple_", "per_layer_")) or p == "ple":
            return "ple"
        if p.startswith(("engram", "ngram_")):
            return "engram"
    return None


def _position(name):
    # An invalid layer component must not let a later expert ID become the layer number.
    if any(part.isdecimal() and not re.fullmatch(_ID, part, re.ASCII) for part in name.split(".")):
        return None
    match = _LAYER.match(name)
    if not match:
        return None
    parts = match[1].lower().split(".")
    if _auxiliary(parts) or any(p.startswith(_LOW_RANK) for p in parts):
        return None
    return match[1], int(match[2]), match[3].lower()


def _backbone(headers):
    roots = defaultdict(set)
    candidates = set()
    for name in headers:
        pos = _position(name)
        if pos:
            prefix, layer, suffix = pos
            roots[prefix].add(layer)
            if prefix.split(".")[-1] in {"layers", "blocks", "h"} or _linear_role(suffix):
                candidates.add(prefix)
    # A single numbered auxiliary parameter is not evidence of a second decoder.
    roots = {k: ids for k, ids in roots.items() if k in candidates or len(ids) > 1}
    if len(roots) > 1:
        raise DiscoveryReportError(f"Ambiguous text backbones: {sorted(roots)}")
    prefix = next(iter(roots), None)
    return prefix, sorted(roots.get(prefix, ()))


def _matrix(name, headers):
    dtype, shape, _ = headers[name]
    if len(shape) < 2:
        return None
    return logical_nk(dtype, shape, bool(scale_companions(name, headers)))


def _per_expert(layer, group, cfg):
    ids = sorted(group)
    if ids != list(range(len(ids))):
        raise DiscoveryReportError(f"Layer {layer}: non-contiguous expert IDs {ids}")
    for field in ("num_experts", "num_local_experts", "n_routed_experts"):
        if field in cfg and cfg[field] is not None and parse_strict_int(cfg[field]) != len(ids):
            raise DiscoveryReportError(f"Layer {layer}: expert count disagrees with {field}")
    first = group[0]
    if any(matrices != first for matrices in group.values()):
        raise DiscoveryReportError(f"Layer {layer}: expert shapes or projections disagree")
    for up, down, gate in (("w1", "w2", "w3"), ("up_proj", "down_proj", "gate_proj"), ("fc1", "fc2", None)):
        if first.keys() not in ({up, down}, {up, down, gate}):
            continue
        if first[up] != tuple(reversed(first[down])) or (gate in first and first[gate] != first[up]):
            raise DiscoveryReportError(f"Layer {layer}: mismatched expert shapes")
        return f"{len(first)}matrix_per_expert"
    raise DiscoveryReportError(f"Layer {layer}: incomplete or inconsistent expert projections")


def _expert_layouts(headers, cfg):
    groups = defaultdict(lambda: defaultdict(dict))
    stacked = defaultdict(dict)
    parents = {}
    for name, (dtype, shape, _) in headers.items():
        pos = _position(name)
        if not pos or not (match := _EXPERT.fullmatch(pos[2])):
            continue
        _, layer, subpath = pos
        expert, projection = match.groups()
        parent = subpath.partition("experts.")[0]
        if parents.setdefault(layer, parent) != parent:
            raise DiscoveryReportError(f"Layer {layer}: conflicting expert banks")
        if expert is None:
            group = stacked[layer]
            if len(shape) != 3:
                raise DiscoveryReportError(f"Expected 3D stacked MoE tensor: {name}")
            value = (shape, dtype, bool(scale_companions(name, headers)))
        else:
            group = groups[layer][int(expert)]
            if len(shape) != 2 or min(shape) <= 0:
                raise DiscoveryReportError(f"Expected 2D per-expert matrix: {name}")
            value = _matrix(name, headers)
        if projection in group:
            raise DiscoveryReportError(f"Duplicate expert projection: {subpath}")
        group[projection] = value

    layouts = {layer: _per_expert(layer, group, cfg) for layer, group in groups.items()}
    for layer, projections in stacked.items():
        if layer in groups:
            raise DiscoveryReportError(f"Layer {layer}: conflicting stacked and individual experts")
        if projections.keys() == {"gate_up_proj", "down_proj"}:
            gu, gu_type, gu_scaled = projections["gate_up_proj"]
            down, dn_type, dn_scaled = projections["down_proj"]
        elif projections.keys() in ({"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}):
            gate, up, out = ("w1", "w3", "w2") if "w1" in projections else ("gate_proj", "up_proj", "down_proj")
            if projections[gate] != projections[up]:
                raise DiscoveryReportError(f"Layer {layer}: stacked gate and up shapes or formats disagree")
            (count, width, hidden), gu_type, gu_scaled = projections[gate]
            gu = [count, 2 * width, hidden]
            down, dn_type, dn_scaled = projections[out]
        else:
            raise DiscoveryReportError(f"Layer {layer}: incomplete stacked MoE")
        validate_stacked_moe_geometry(
            gu, down, gu_dtype=gu_type, dn_dtype=dn_type, gu_has_scale=gu_scaled, dn_has_scale=dn_scaled,
            config=cfg, layer_idx=layer,
        )
        layouts[layer] = "3matrix_stacked"
    return layouts


def _linear_role(subpath):
    if _EXPERT.fullmatch(subpath):
        return "moe_experts"
    if not subpath.endswith((".weight", ".weight_packed")):
        return None
    module, _, leaf = subpath.rsplit(".", 1)[0].rpartition(".")
    if module in {"self_attn", "self_attention", "attn", "attention"} and leaf in _ATTENTION:
        return "attention"
    if module == "linear_attn" and leaf in {"in_proj_qkv", "in_proj_z", "out_proj"}:
        return "attention"
    if module in {"mamba", "mixer", "ssm"} and leaf in {"in_proj", "out_proj"}:
        return "attention"
    if module in {"mlp", "ffn", "feed_forward", "mlp.shared_expert", "mlp.shared_experts"} and leaf in _MLP:
        return "mlp_dense"
    if not module and leaf in {"fc1", "fc2"}:
        return "mlp_dense"
    return None


def _embed_kind(parts):
    if len(parts) < 2 or parts[-1] not in {"weight", "weight_packed"}:
        return None
    if parts[-2] in _EMBED:
        return "embed"
    if parts[-2] in _HEAD:
        return "lm_head"
    return None


def _is_tied(headers, config, text):
    flags = [src.get("tie_word_embeddings") for src in (config, text)]
    if any(flag is not None and type(flag) is not bool for flag in flags):
        raise DiscoveryReportError("tie_word_embeddings must be boolean")
    if True in flags or False in flags:
        return True in flags
    kinds = {_embed_kind(parts) for name in headers if not _auxiliary(parts := name.lower().split("."))}
    return "embed" in kinds


def _gqa(parts, n, cfg):
    if len(parts) < 2 or parts[-2] not in {"k_proj", "v_proj"}:
        return False
    heads, dim = cfg.get("num_key_value_heads"), cfg.get("head_dim")
    if dim is None and cfg.get("num_attention_heads") and cfg.get("hidden_size"):
        dim = parse_strict_int(cfg["hidden_size"]) // parse_strict_int(cfg["num_attention_heads"])
    return bool(heads and dim and parse_strict_int(heads) * parse_strict_int(dim) == n)


def _decision(name, headers, nk, role, tied, in_scope, cfg):
    parts = name.lower().split(".")
    dtype, shape, _ = headers[name]
    if parts[-1].startswith("weight_scale") or parts[-1].endswith(("_scale_inv", "_scale", "_scales")) or (
        parts[-1] in {"scale", "scales", "input_scale"}
    ):
        return "passthrough", "scale_companion"
    if _ROUTERS.intersection(parts):
        return "deny", "router_or_gate"
    for parent, leaf in zip(parts, parts[1:]):
        if parent in {"linear_attn", "mamba", "mixer", "ssm"} and leaf.startswith(
            ("in_proj_a", "in_proj_b", "a_log", "dt_bias", "conv1d", "dt_proj", "x_proj")
        ):
            return "deny", "control_gate_or_ssm"
    if any(p.startswith(_LOW_RANK) or p in {"q_a_proj", "kv_a_proj_with_mqa", "kv_a_proj"} for p in parts):
        return "deny", "low_rank_factor"
    if nk is None or any(p.endswith("norm") for p in parts):
        return "passthrough", "non_matrix_or_norm"
    if aux := _auxiliary(parts):
        return "deny", f"auxiliary_{aux}"
    if _embed_kind(parts):
        return "deny", "tied_embedding" if tied else "auxiliary_embedding_or_head"
    if len(shape) not in (2, 3) or min(shape) <= 0 or (
        dtype not in _FLOAT and not (dtype in {"I8", "U8"} and scale_companions(name, headers))
    ):
        return "deny", "unsupported_rank_or_dtype"
    if min(nk) <= 128 and max(nk) >= 4 * min(nk) and not (role == "attention" and _gqa(parts, nk[0], cfg)):
        return "deny", "low_rank_factor"
    if not role or (len(shape) == 3 and "experts" not in parts):
        return "deny", "unrecognized_module"
    if any(dim % 16 for dim in nk):
        return "deny", "unaligned_dimensions"
    if not in_scope:
        return "deny", "out_of_scope"
    return "quantize", "verified_projection"


def discover_tensors(headers, config=None, *, scope="auto", params=None):
    """Return sorted physical tensor decisions and their common backbone geometry."""
    if scope not in ("auto", "experts", "dense", "all"):
        raise DiscoveryReportError(f"Unknown discovery scope: {scope}")
    config = {} if config is None else config
    params = {} if params is None else params
    try:
        text = config.get("text_config") or {}
        cfg = {**params, **(params.get("moe") or {}), **config, **text}
        tied = _is_tied(headers, config, text)
        prefix, ids = _backbone(headers)
        layouts = _expert_layouts(headers, cfg)
        tensors = []
        for name in sorted(headers):
            dtype, shape, nbytes = headers[name]
            if not isinstance(dtype, str) or any(type(d) is not int or d < 0 for d in shape):
                raise DiscoveryReportError(f"Invalid tensor metadata: {name}")
            if type(nbytes) is not int or nbytes < 0:
                raise DiscoveryReportError(f"Invalid byte count: {name}")
            pos = _position(name)
            if pos and pos[0] != prefix:
                pos = None
            layer = pos[1] if pos else None
            role = _linear_role(pos[2]) if pos else None
            experts = role == "moe_experts"
            layer_scope = ("experts" if layer in layouts else "dense") if scope == "auto" else scope
            selected = layer_scope == "all" or layer_scope == ("experts" if experts else "dense")
            nk = _matrix(name, headers)
            decision, reason = _decision(name, headers, nk, role, tied, selected, cfg)
            parts = name.lower().split(".")
            tensors.append({
                "name": name, "dtype": dtype, "shape": list(shape), "nbytes": nbytes,
                "logical_nk": list(nk) if nk else None, "layer": layer, "role": role or "auxiliary",
                "auxiliary": _auxiliary(parts) or _embed_kind(parts),
                "moe_layout": layouts.get(layer) if experts else None,
                "decision": decision, "reason": reason,
            })
        kinds = sorted(set(layouts.values()))
        backbone = {
            "layer_prefix": prefix, "num_layers": len(ids), "layer_ids": ids,
            "config_num_hidden_layers": config_num_hidden_layers(cfg) or cfg.get("n_layers"),
            "family": cfg.get("model_type") or ("moe" if layouts else "dense"),
            "moe_layout": kinds[0] if len(kinds) == 1 else ("mixed" if kinds else None),
            "tied_embeddings": tied,
        }
        return {"scope": scope, "backbone": backbone, "tied_embeddings": tied, "tensors": tensors}
    except (TypeError, ValueError, AttributeError, IndexError, ZeroDivisionError) as exc:
        raise DiscoveryReportError(str(exc)) from exc
