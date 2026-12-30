# SPDX-License-Identifier: Apache-2.0
"""Single-owner declarative model-family specs, naming, MoE triplets, activation & tied-embedding rules."""
from __future__ import annotations

import json
import math
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Collection, Iterable, Mapping

from .paths import assert_contained_file, parse_strict_int

# Backbone layer prefix patterns (anchored — never aliases `mtp.layers.*` or `vision_model.*`)
LAYER_PREFIX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("model.language_model.layers", re.compile(r"^model\.language_model\.layers\.(\d+)\.")),
    ("language_model.model.layers", re.compile(r"^language_model\.model\.layers\.(\d+)\.")),
    ("model.layers", re.compile(r"^model\.layers\.(\d+)\.")),
    ("layers", re.compile(r"^layers\.(\d+)\.")),
)

# Canonical 9-pattern visual key prefixes/substrings and compact 7-pattern subset
VISUAL_START_PATTERNS_9: tuple[str, ...] = (
    "visual.", "model.visual.", "vision.", "aligner.", "vision_tower.", "vision_model.",
)
VISUAL_SUBSTR_PATTERNS_9: tuple[str, ...] = (".visual.", ".vision_tower.", ".vision_model.")
VISUAL_START_PATTERNS_7: tuple[str, ...] = ("visual.", "model.visual.", "vision_tower.", "vision_model.")

REPLACED_WEIGHT_SUFFIXES: tuple[str, ...] = (
    ".weight_scale_inv",
    ".weight_scale_2",
    ".weight_scale",
    ".weight_packed",
    ".input_scale",
    ".weight",
    ".scale",
    "_scale_inv",
    "_scale",
)

PER_EXPERT_BASE_RX = re.compile(
    r"^(.+\.experts)\.\d+\.([^.]+?)"
    r"(?:(?:\.(?:weight|weight_packed|weight_scale|weight_scale_2|weight_scale_inv|input_scale|scale))"
    r"|(?:_scale_inv|_scale))?$"
)

# Canonical vLLM fused projection defaults
DEFAULT_FUSED_SUFFIX_MAP: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "kv_proj": ("key_proj", "value_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
}

MOE_LEAF_TO_ROLE: dict[str, str] = {
    "gate_proj": "gate",
    "up_proj": "up",
    "down_proj": "down",
    "w1": "gate",
    "w3": "up",
    "w2": "down",
}

MOE_ACT_MODE_MAP: dict[str, int] = {
    "silu": 0,
    "swiglu": 0,
    "swiglu_bf16": 1,
    "swiglu_clamped": 1,
    "clamped_swiglu": 1,
    "swiglu_oai": 2,
    "swigluoai": 2,
    "gpt_oss": 2,
    "gpt_oss_swiglu": 2,
    "situ": 3,
    "situ_glu": 3,
    "situglu": 3,
}

LM_HEAD_PREFIXES: tuple[str, ...] = (
    "lm_head",
    "language_model.lm_head",
    "model.lm_head",
    "output",
    "embed_out",
    "head",
)
EMBED_PREFIXES: tuple[str, ...] = (
    "model.embed_tokens",
    "model.language_model.embed_tokens",
    "language_model.model.embed_tokens",
    "transformer.wte",
    "tok_embeddings",
    "embed_tokens",
    "embed",
)


@dataclass(frozen=True)
class ExpertLayout:
    """Declarative per-expert checkpoint layout specification."""

    parent: str
    leaves: tuple[str, str, str]          # (gate, up, down)
    su_suffixes: tuple[str, str, str]     # ("gu", "gu", "dn")
    hessian_keys: tuple[str, str, str]    # ("gate_up", "gate_up", "down")
    weight_suffixes: tuple[str, ...]      # allowed tensor suffix(es)


EXPERT_LAYOUTS: tuple[ExpertLayout, ...] = (
    ExpertLayout(
        parent="mlp.experts",
        leaves=("gate_proj", "up_proj", "down_proj"),
        su_suffixes=("gu", "gu", "dn"),
        hessian_keys=("gate_up", "gate_up", "down"),
        weight_suffixes=("weight",),
    ),
    ExpertLayout(
        parent="ffn.experts",
        leaves=("w1", "w3", "w2"),
        su_suffixes=("gu", "gu", "dn"),
        hessian_keys=("gate_up", "gate_up", "down"),
        weight_suffixes=("weight",),
    ),
    ExpertLayout(
        parent="block_sparse_moe.experts",
        leaves=("w1", "w3", "w2"),
        su_suffixes=("gu", "gu", "dn"),
        hessian_keys=("gate_up", "gate_up", "down"),
        weight_suffixes=("weight_packed", "weight"),
    ),
)

# Canonical s_u group suffixes (`qkv`, `o`, `lin_in`, `lin_out`, `gu`, `dn`, `sh_gu`, `sh_dn`) for deterministic seeds.
DENSE_TARGET_SPECS: tuple[tuple[str, str, str], ...] = (
    ("self_attn.q_proj", "self_attn.qkv", "qkv"),
    ("self_attn.k_proj", "self_attn.qkv", "qkv"),
    ("self_attn.v_proj", "self_attn.qkv", "qkv"),
    ("self_attn.qkv_proj", "self_attn.qkv", "qkv"),
    ("self_attn.gate_proj", "self_attn.qkv", "qkv"),
    ("self_attn.q_a_proj", "self_attn.qkv", "qkv"),
    ("self_attn.kv_a_proj_with_mqa", "self_attn.qkv", "qkv"),
    ("self_attn.q_b_proj", "self_attn.q_b_proj", "qb"),
    ("self_attn.kv_b_proj", "self_attn.kv_b_proj", "kvb"),
    ("self_attn.o_proj", "self_attn.o_proj", "o"),
    ("linear_attn.in_proj_qkv", "linear_attn.in_proj", "lin_in"),
    ("linear_attn.in_proj_z", "linear_attn.in_proj", "lin_in"),
    ("linear_attn.out_proj", "linear_attn.out_proj", "lin_out"),
    ("mlp.gate_proj", "mlp.gate_up", "gu"),
    ("mlp.up_proj", "mlp.gate_up", "gu"),
    ("mlp.gate_up_proj", "mlp.gate_up", "gu"),
    ("mlp.down_proj", "mlp.down", "dn"),
    ("mlp.shared_expert.gate_proj", "mlp.shared_expert.gate_up", "sh_gu"),
    ("mlp.shared_expert.up_proj", "mlp.shared_expert.gate_up", "sh_gu"),
    ("mlp.shared_expert.down_proj", "mlp.shared_expert.down", "sh_dn"),
    ("mlp.shared_experts.gate_proj", "mlp.shared_experts.gate_up", "sh_gu"),
    ("mlp.shared_experts.up_proj", "mlp.shared_experts.gate_up", "sh_gu"),
    ("mlp.shared_experts.down_proj", "mlp.shared_experts.down", "sh_dn"),
)


@dataclass(frozen=True)
class ActivationSpec:
    """Resolved MoE activation `(mode, limit, linear_beta)` matching `utq_v1.h` `ActMode`."""

    mode: int
    limit: float
    linear_beta: float


@dataclass(frozen=True)
class MoeTriplet:
    """Grouped MoE `(gate, up, down)` tensor prefixes under one `parent` experts block."""

    parent: str
    layer: int | None
    gate: str
    up: str
    down: str


@dataclass(frozen=True)
class DiscoveredTarget:
    """Logical quantizable projection discovered from checkpoint safetensors headers."""

    layer_idx: int
    prefix: str
    short_name: str
    kind: str  # "moe" or "dense"
    E: int
    N: int
    K: int
    su_group: str
    hessian_key: str
    shared_hessian: bool
    consumed_keys: tuple[str, ...] = ()
    source_keys: tuple[str, ...] = ()
    is_stacked: bool = False
    dim1_slice: tuple[int, int] | None = None


def is_visual_key(name: str, *, include_vision_aligner: bool = True) -> bool:
    """Return True if tensor/module name belongs to a vision encoder or multimodal aligner (9-pattern default)."""
    starts = VISUAL_START_PATTERNS_9 if include_vision_aligner else VISUAL_START_PATTERNS_7
    return any(name.startswith(p) for p in starts) or any(sub in name for sub in VISUAL_SUBSTR_PATTERNS_9)


def is_replaced_by_utq(tname: str, quantized_prefixes: set[str]) -> bool:
    """Return True if base checkpoint tensor `tname` is superseded by a quantized `utq.v1` tensor."""
    if tname in quantized_prefixes:
        return True
    base = tname
    for suf in REPLACED_WEIGHT_SUFFIXES:
        if tname.endswith(suf):
            cand = tname[: -len(suf)]
            if cand in quantized_prefixes:
                return True
            base = cand
            break
    if base.endswith(".gate_up_proj"):
        parent = base[: -len(".gate_up_proj")]
        if (f"{parent}.gate_proj" in quantized_prefixes and f"{parent}.up_proj" in quantized_prefixes) or (
            f"{parent}.w1" in quantized_prefixes and f"{parent}.w3" in quantized_prefixes
        ):
            return True
    m = PER_EXPERT_BASE_RX.match(tname)
    if m and f"{m.group(1)}.{m.group(2)}" in quantized_prefixes:
        return True
    return False


def merge_packed_modules_mapping(
    packed_modules_mapping: Mapping[str, Collection[str]] | None = None,
    *,
    default_map: Mapping[str, tuple[str, ...]] = DEFAULT_FUSED_SUFFIX_MAP,
    override_defaults: bool = True,
) -> dict[str, tuple[str, ...]]:
    """Build fused-module suffix map with explicit precedence (caller mapping overrides default)."""
    fused: dict[str, tuple[str, ...]] = dict(default_map)
    if packed_modules_mapping:
        for fk, comps in packed_modules_mapping.items():
            if not comps:
                continue
            if override_defaults or fk not in fused:
                fused[str(fk)] = tuple(str(c) for c in comps)
    return fused


def prefix_candidates(module_prefix: str, *, include_head_alias: bool = True) -> list[str]:
    """Generate ordered checkpoint prefix candidates for a framework module prefix."""
    out: list[str] = []

    def _add(p: str) -> None:
        if p and p not in out:
            out.append(p)

    _add(module_prefix)
    for root in ("language_model.model.", "model.language_model.", "language_model.", "model."):
        if module_prefix.startswith(root):
            stripped = module_prefix[len(root) :]
            _add(stripped)
            _add(f"model.{stripped}")
            _add(f"model.language_model.{stripped}")
            _add(f"language_model.model.{stripped}")
            _add(f"language_model.{stripped}")
    if not module_prefix.startswith(("model.", "language_model.")):
        _add(f"model.{module_prefix}")
        _add(f"model.language_model.{module_prefix}")
        _add(f"language_model.model.{module_prefix}")
        _add(f"language_model.{module_prefix}")
    if include_head_alias and module_prefix in ("lm_head", "head"):
        for hp in LM_HEAD_PREFIXES:
            _add(hp)
    return out


def resolve_linear_specs(
    module_prefix: str,
    tensors_cfg: Mapping[str, dict[str, Any]],
    *,
    packed_modules_mapping: Mapping[str, Collection[str]] | None = None,
    default_fused_map: Mapping[str, tuple[str, ...]] = DEFAULT_FUSED_SUFFIX_MAP,
    override_defaults: bool = True,
    skip_underscore_leaves: bool = True,
    include_head_alias: bool = True,
) -> list[tuple[str, dict[str, Any]]] | None:
    """Resolve a module prefix to 1 (single) or N (fused) UTQ tensor specs."""
    for cand in prefix_candidates(module_prefix, include_head_alias=include_head_alias):
        if cand in tensors_cfg:
            return [(cand, tensors_cfg[cand])]
    if "." not in module_prefix:
        return None
    parent, leaf = module_prefix.rsplit(".", 1)
    fused_map = merge_packed_modules_mapping(
        packed_modules_mapping, default_map=default_fused_map, override_defaults=override_defaults
    )
    sub_leaves = fused_map.get(leaf)
    if not sub_leaves:
        return None
    found: list[tuple[str, dict[str, Any]]] = []
    missing: list[str] = []
    for sub in sub_leaves:
        if skip_underscore_leaves and sub.startswith("_"):
            continue
        hit: tuple[str, dict[str, Any]] | None = None
        for pcand in prefix_candidates(parent, include_head_alias=False):
            full = f"{pcand}.{sub}"
            if full in tensors_cfg:
                hit = (full, tensors_cfg[full])
                break
        if hit is not None:
            found.append(hit)
        else:
            missing.append(sub)
    if found and missing:
        raise ValueError(
            f"Partially quantized fused projection {module_prefix!r}: found {[p for p, _ in found]} "
            f"but missing {missing}"
        )
    return found or None


def group_moe_triplets(tensors_cfg: Mapping[str, Mapping[str, Any]]) -> list[MoeTriplet]:
    """Group `kind == 'moe'` UTQ tensors by expert parent block into validated `(gate, up, down)` triplets."""
    by_parent: dict[str, dict[str, str]] = {}
    for pfx, tinfo in sorted(tensors_cfg.items()):
        if tinfo.get("kind") != "moe":
            continue
        if "." not in pfx:
            raise ValueError(f"MoE tensor prefix {pfx!r} missing parent block")
        parent, leaf = pfx.rsplit(".", 1)
        role = MOE_LEAF_TO_ROLE.get(leaf)
        if role is None:
            raise ValueError(f"Unsupported MoE leaf projection {leaf!r} in {pfx!r}")
        slot = by_parent.setdefault(parent, {})
        if role in slot:
            raise ValueError(f"Duplicate MoE {role!r} projection under {parent!r}: {slot[role]!r} and {pfx!r}")
        slot[role] = pfx
    triplets: list[MoeTriplet] = []
    layer_rx = re.compile(r"\.layers\.(\d+)\.")
    for parent, roles in sorted(by_parent.items()):
        missing = [r for r in ("gate", "up", "down") if r not in roles]
        if missing:
            raise ValueError(f"Incomplete MoE triplet under {parent!r}: missing {missing}")
        m = layer_rx.search(f".{parent}.")
        lid = int(m.group(1)) if m else None
        triplets.append(MoeTriplet(parent=parent, layer=lid, gate=roles["gate"], up=roles["up"], down=roles["down"]))
    return triplets


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _parse_act_mode_value(raw: Any, key_name: str) -> int:
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in MOE_ACT_MODE_MAP:
            return MOE_ACT_MODE_MAP[low]
    am = parse_strict_int(raw)
    if am not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported utq_config {key_name}={am} (expected 0..3)")
    return am


def resolve_moe_activation(
    hf_config: Any = None,
    model_dir: str | pathlib.Path | None = None,
    utq_cfg: dict[str, Any] | None = None,
    *,
    accept_legacy_moe_act_mode: bool = True,
) -> ActivationSpec:
    """Resolve canonical UTQ MoE `ActivationSpec(mode, limit, linear_beta)` matching `utq_v1.h`."""
    if isinstance(utq_cfg, dict):
        raw_act = utq_cfg.get("act_mode")
        raw_legacy = utq_cfg.get("moe_act_mode") if accept_legacy_moe_act_mode else None
        if raw_act is not None or raw_legacy is not None:
            am_primary = _parse_act_mode_value(raw_act, "act_mode") if raw_act is not None else None
            am_legacy = _parse_act_mode_value(raw_legacy, "moe_act_mode") if raw_legacy is not None else None
            if am_primary is not None and am_legacy is not None and am_primary != am_legacy:
                raise ValueError(
                    f"Conflicting utq_config activation modes: act_mode={am_primary} vs moe_act_mode={am_legacy}"
                )
            am = am_primary if am_primary is not None else int(am_legacy)  # type: ignore[arg-type]
            lim_p = _opt_finite_float(utq_cfg.get("swiglu_limit"))
            lim_l = _opt_finite_float(utq_cfg.get("moe_swiglu_limit")) if accept_legacy_moe_act_mode else None
            if lim_p is not None and lim_l is not None and abs(lim_p - lim_l) > 1e-6:
                raise ValueError(f"Conflicting utq_config swiglu_limit={lim_p} vs moe_swiglu_limit={lim_l}")
            lim = lim_p if lim_p is not None else (lim_l if lim_l is not None else 0.0)
            if am == 2 and lim <= 0.0:
                lim = 7.0
            lb_p = _opt_finite_float(utq_cfg.get("linear_beta"))
            lb_l = _opt_finite_float(utq_cfg.get("moe_linear_beta")) if accept_legacy_moe_act_mode else None
            if lb_p is not None and lb_l is not None and abs(lb_p - lb_l) > 1e-6:
                raise ValueError(f"Conflicting utq_config linear_beta={lb_p} vs moe_linear_beta={lb_l}")
            lbeta = lb_p if lb_p is not None else (lb_l if lb_l is not None else 0.0)
            return ActivationSpec(mode=am, limit=lim, linear_beta=lbeta)

    sources: list[Any] = []
    if hf_config is not None:
        sources.append(hf_config)
        tcfg = (
            hf_config.get("text_config")
            if isinstance(hf_config, dict)
            else getattr(hf_config, "text_config", None)
        )
        if tcfg is not None:
            sources.append(tcfg)

    if model_dir is not None:
        cfg_p = assert_contained_file(pathlib.Path(model_dir), "config.json", "resolve_moe_activation")
        if cfg_p is not None:
            try:
                raw = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    sources.append(raw)
                    tc = raw.get("text_config")
                    if isinstance(tc, dict):
                        sources.append(tc)
            except Exception:
                pass

    def _lookup(key: str) -> Any:
        for src in sources:
            val = src.get(key) if isinstance(src, dict) else getattr(src, key, None)
            if val is not None:
                return val
        return None

    model_type = str(_lookup("model_type") or "").strip().lower()
    hidden_act = str(_lookup("hidden_act") or _lookup("hidden_activation") or "").strip().lower()
    swiglu_limit = _opt_finite_float(_lookup("swiglu_limit")) or 0.0
    swiglu_alpha = _opt_finite_float(_lookup("swiglu_alpha")) or 0.0
    situ_beta = _opt_finite_float(_lookup("situ_beta")) or 0.0
    situ_linear_beta = _opt_finite_float(_lookup("situ_linear_beta")) or 0.0

    if situ_beta > 0.0 or hidden_act in ("situ", "situ_glu", "situglu"):
        beta = situ_beta if situ_beta > 0.0 else (swiglu_limit if swiglu_limit > 0.0 else 1.0)
        return ActivationSpec(mode=3, limit=beta, linear_beta=max(0.0, situ_linear_beta))

    if (
        model_type in ("gpt_oss", "gptoss")
        or hidden_act in ("swiglu_oai", "swigluoai", "gpt_oss_swiglu")
        or (swiglu_alpha > 0.0 and abs(swiglu_alpha - 1.702) < 0.05)
    ):
        lim = swiglu_limit if swiglu_limit > 0.0 else 7.0
        return ActivationSpec(mode=2, limit=lim, linear_beta=0.0)

    if swiglu_limit > 0.0:
        return ActivationSpec(mode=1, limit=swiglu_limit, linear_beta=0.0)

    return ActivationSpec(mode=0, limit=0.0, linear_beta=0.0)


def detect_moe_activation(
    hf_config: Any = None,
    model_dir: str | pathlib.Path | None = None,
    utq_cfg: dict[str, Any] | None = None,
    *,
    accept_legacy_moe_act_mode: bool = True,
) -> tuple[int, float, float]:
    """Tuple wrapper returning `(act_mode, swiglu_limit, linear_beta)`."""
    spec = resolve_moe_activation(
        hf_config=hf_config,
        model_dir=model_dir,
        utq_cfg=utq_cfg,
        accept_legacy_moe_act_mode=accept_legacy_moe_act_mode,
    )
    return spec.mode, spec.limit, spec.linear_beta


def read_config_tie_word_embeddings(cfg_or_dirs: Any) -> tuple[bool | None, bool]:
    """Read `(explicit_tie_word_embeddings_or_None, has_config)` from config object/dict or dir(s)."""
    items: tuple[Any, ...] = (
        tuple(cfg_or_dirs) if isinstance(cfg_or_dirs, (list, tuple)) else (cfg_or_dirs,)
    )
    seen_config = False
    for item in items:
        if item is None:
            continue
        obj: Any = item
        if isinstance(item, (str, pathlib.Path)):
            p = pathlib.Path(item)
            cfg_p = p if p.is_file() else assert_contained_file(p, "config.json", "tie_word_embeddings")
            if cfg_p is None:
                continue
            seen_config = True
            try:
                obj = json.loads(cfg_p.read_text(encoding="utf-8"))
            except Exception:
                continue
        if isinstance(obj, Mapping):
            if "tie_word_embeddings" in obj and obj["tie_word_embeddings"] is not None:
                return bool(obj["tie_word_embeddings"]), True
            tc = obj.get("text_config")
            if isinstance(tc, Mapping) and "tie_word_embeddings" in tc and tc["tie_word_embeddings"] is not None:
                return bool(tc["tie_word_embeddings"]), True
            return None, True
        val = getattr(obj, "tie_word_embeddings", None)
        if val is not None:
            return bool(val), True
        tc_obj = getattr(obj, "text_config", None)
        if tc_obj is not None:
            val_tc = (
                tc_obj.get("tie_word_embeddings")
                if isinstance(tc_obj, Mapping)
                else getattr(tc_obj, "tie_word_embeddings", None)
            )
            if val_tc is not None:
                return bool(val_tc), True
        return None, True
    return None, seen_config


def resolve_tied_word_embeddings(
    *,
    explicit_override: bool | None = None,
    config_tie: bool | None = None,
    has_config: bool = False,
    has_separate_lm_head: bool = False,
) -> bool | None:
    """Unified tied-embedding rule: explicit False -> False; True/omitted -> not has_separate_lm_head."""
    if explicit_override is not None:
        return bool(explicit_override)
    if config_tie is not None:
        return bool(config_tie and not has_separate_lm_head)
    if has_config:
        return not has_separate_lm_head
    return None


def is_utq_packed_tensor(
    name: str,
    utq_tensors: Mapping[str, Any] | None,
    *,
    candidate_fn: Callable[[str], Iterable[str]] | None = None,
) -> bool:
    """Return True iff `name` is a UTQ packed tensor owned by `utq_tensors`."""
    if name.endswith((".trellis", ".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id")):
        return True
    for suf in (".scales", ".signs"):
        if not name.endswith(suf):
            continue
        if not utq_tensors:
            return suf == ".signs"
        stem = name[: -len(suf)]
        cands = candidate_fn(stem) if candidate_fn is not None else (stem,)
        if any(c in utq_tensors for c in cands):
            return True
        if suf == ".signs" and any(
            isinstance(v, Mapping) and v.get("signs_alias") == name for v in utq_tensors.values()
        ):
            return True
        return False
    return False


def is_mtp_key(name: str) -> bool:
    """Return True if a checkpoint weight key or module prefix belongs to an MTP draft head."""
    return name == "mtp" or name.startswith("mtp.") or ".mtp." in name or name.endswith(".mtp")


def config_has_ple_layers(cfg: Mapping[str, Any] | None) -> bool:
    """Return True when a model config (or nested `text_config`) declares PLE N-gram layers."""
    if not isinstance(cfg, Mapping):
        return False
    for sub in (cfg, cfg.get("text_config")):
        if not isinstance(sub, Mapping):
            continue
        ple_ids = sub.get("ple_layer_ids")
        if isinstance(ple_ids, (list, tuple)) and len(ple_ids) > 0:
            return True
        if sub.get("ple_storage"):
            return True
    return False


def patch_qwen4_moe_config_dict(raw_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow-patched copy mapping `qwen4_moe*` model_types to `qwen4_exp*` for HF fallback."""
    patched = dict(raw_cfg)
    if patched.get("model_type") == "qwen4_moe":
        patched["model_type"] = "qwen4_exp"
    for sub_k, old_t, new_t in (
        ("text_config", "qwen4_moe_text", "qwen4_exp_text"),
        ("vision_config", "qwen4_moe_vision", "qwen4_exp_vision"),
    ):
        sub = patched.get(sub_k)
        if isinstance(sub, Mapping) and sub.get("model_type") == old_t:
            sub_copy = dict(sub)
            sub_copy["model_type"] = new_t
            patched[sub_k] = sub_copy
    return patched
