# SPDX-License-Identifier: Apache-2.0
"""Header-only recognition and projection coverage for consolidated NemoChonk checkpoints."""
from __future__ import annotations

import json
import pathlib
import re

from .paths import assert_contained_file
from .target_coverage import preserved

# Canonical dense projection specs: (short_name, hessian_key, sign_group_suffix)
_NEMOCHONK_DENSE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("attention.wq", "attention.in", "attn_in"),
    ("attention.wk", "attention.in", "attn_in"),
    ("attention.wv", "attention.in", "attn_in"),
    ("attention.wo_gate", "attention.in", "attn_in"),
    ("attention.wo", "attention.wo", "attn_out"),
    ("ffn.ffn.w1", "ffn.w1", "ffn_w1"),
    ("ffn.ffn.w2", "ffn.w2", "ffn_w2"),
    ("shared_experts.w1", "shared_experts.w1", "sh_w1"),
    ("shared_experts.w2", "shared_experts.w2", "sh_w2"),
)
_KNOWN_NEMOCHONK_DENSE_NAMES: frozenset[str] = frozenset(s[0] for s in _NEMOCHONK_DENSE_SPECS)


def is_nemochonk_model_dir(model_dir: str | pathlib.Path) -> bool:
    """Return True iff `model_dir` is a Mistral 5 / NemoChonk checkpoint with MXFP4 w1/w2 experts."""
    mdir = pathlib.Path(model_dir)
    if not mdir.is_dir():
        return False
    p = assert_contained_file(mdir, "params.json", "NemoChonkAdapter")
    if p is None:
        return False
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not (
        isinstance(raw, dict)
        and isinstance(raw.get("hybrid_layer_pattern"), str)
        and isinstance(raw.get("gdp"), dict)
        and isinstance(raw.get("moe"), dict)
    ):
        return False
    has_idx = (
        assert_contained_file(mdir, "consolidated.safetensors.index.json", "NemoChonkAdapter") is not None
        or assert_contained_file(mdir, "model.safetensors.index.json", "NemoChonkAdapter") is not None
        or any(mdir.glob("*.safetensors"))
    )
    if not has_idx:
        return False
    moe_cfg = raw["moe"]
    conv_cfg = raw.get("converted") if isinstance(raw.get("converted"), dict) else {}
    if str(moe_cfg.get("experts_fake_quant", "")).lower() == "mxfp4" or bool(conv_cfg.get("PackMxfp4RoutedExperts")):
        return True
    idx_p = assert_contained_file(mdir, "consolidated.safetensors.index.json", "NemoChonkAdapter")
    if idx_p is not None:
        try:
            wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
            return any(k.endswith(".w1.weight_scale") and ".experts." in k for k in wm)
        except Exception:
            return False
    return True


def nemochonk_prefixes(keys, meta, scope, excluded, layers=None):
    """Map physical backbone matrices to dense projections and two-matrix expert banks."""
    dense, experts = {}, {}
    for key in keys:
        match = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
        if not match:
            continue
        lid, rel = int(match[1]), match[2]
        if layers is not None and lid not in layers:
            continue
        routed = rel.startswith("experts.")
        if (scope == "experts" and not routed) or (scope == "dense" and routed):
            continue
        if preserved(rel) or rel.endswith((".bias", ".qscale_weight", ".weight_scale", ".weight_scale_inv", ".scale")):
            continue
        name = rel.rsplit(".", 1)[0] if rel.endswith((".weight", ".weight_packed")) else rel
        if name in ("attention.w_beta", "attention.w_decay"):
            continue
        if name == rel and len(meta(key)[1]) < 2:
            continue
        if routed and (expert := re.fullmatch(r"experts\.\d+\.(w[12])", name)) and name != rel:
            experts.setdefault(lid, set()).add(f"layers.{lid}.experts.{expert[1]}")
        elif name in _KNOWN_NEMOCHONK_DENSE_NAMES and name != rel:
            if name not in excluded:
                dense.setdefault(lid, set()).add(f"layers.{lid}.{name}")
        else:
            raise ValueError(f"Unaccounted NemoChonk projection {key}. Check the source layout and scope.")
    result = {}
    for lid in sorted(experts.keys() | dense.keys()):
        names = experts.get(lid, set())
        if scope != "auto" or not names:
            names = names.union(dense.get(lid, ()))
        result[lid] = sorted(names)
    return result
