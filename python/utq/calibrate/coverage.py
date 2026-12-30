# SPDX-License-Identifier: Apache-2.0
"""Check physical live bindings and forward execution before publishing a wave."""
from __future__ import annotations

from typing import Any

from .._core.model_specs import LAYER_PREFIX_PATTERNS, MOE_LEAF_TO_ROLE
from .._core.target_coverage import check_layout, has_source, preserved, require_exact, routed, selected_targets


def validate_linears(layer, prefix, groups, excluded=()):
    if not callable(getattr(layer, "named_modules", None)):
        return
    import torch

    if not isinstance(layer, getattr(getattr(torch, "nn", None), "Module", ())):
        return
    names = {n for n, mod in layer.named_modules(remove_duplicate=False)
             if isinstance(mod, torch.nn.Linear) and not routed(n) and not preserved(n)}
    # Live subblocks can expose only part of a group. Check siblings on the source checkpoint.
    check_layout(names, excluded, prefix, complete=False)
    actual = [name for name, _, _, _ in groups]
    expected = {f"{prefix}.{n}" for n in names.difference(excluded)}
    # Some supported modules wrap a weight instead of subclassing nn.Linear.
    expected.update(name for name, _, _, mod in groups if not isinstance(mod, torch.nn.Linear))
    require_exact(expected, actual, prefix)
    if len({id(mod) for _, _, _, mod in groups}) != len(groups):
        raise ValueError(f"{prefix}: ambiguous shared linear module binding")


def calibration_targets(cfg, *, mode="standard", pv=False, in_memory=False):
    from .hybrid import preload_target_plans

    plans, scope, _ = preload_target_plans(cfg, cfg.model_dir.name, True)
    if not has_source(cfg.model_dir) and not any(plans.values()):
        return None  # In-memory models have no checkpoint headers.
    from ..allocate.discovery import validate_plan_targets
    from .._core.discovery import discover_layer_prefix
    from .._core.target_coverage import source_headers

    headers = source_headers(cfg.model_dir)
    if in_memory and not any(plans.values()) and not discover_layer_prefix(headers)[1]:
        return None  # Only auxiliary weights are file-backed.
    rows = selected_targets(cfg.model_dir, scope, cfg.layers, cfg.exclude_proj, mode=mode,
                            antithetic_mlp=cfg.antithetic_mlp, pv=pv, headers=headers)
    for plan in plans.values():
        validate_plan_targets(plan, rows, codebook=cfg.cb_id, subset=cfg.layers is not None and not cfg.finalize)
    return rows


def _capture_role(name, lid):
    for _, pattern in LAYER_PREFIX_PATTERNS:
        match = pattern.match(name)
        if match and int(match[1]) == lid:
            rel = name[match.end():]
            if routed(rel):
                role = MOE_LEAF_TO_ROLE.get(rel.rsplit(".", 1)[1])
                if role is None:
                    raise ValueError(f"Unknown expert binding for layer {lid}: {name}")
                return "experts." + role
            return rel
    raise ValueError(f"Invalid decoder binding for layer {lid}: {name}")


def validate_bindings(targets, layers, layer_ids, prefix, specs, dense, *, capture_only=False):
    if targets is None:
        return
    require_exact(list(targets), layer_ids, "live layers")
    for lid, rows in targets.items():
        actual = {p: (1, *mod.weight.shape) for p, _, _, mod in dense.get(lid, [])}
        if spec := specs.get(lid):
            e, n, k = spec.num_experts, spec.intermediate_dim, spec.hidden_dim
            for i, name in enumerate(spec.proj_names):
                key = f"{spec.experts_pfx}.{name}"
                actual[key] = (e, n, k) if i < 2 else (e, k, n)
                if spec.layout == "modulelist":
                    for expert in spec.experts_mod:
                        if tuple(getattr(expert, name).weight.shape) != actual[key][1:]:
                            raise ValueError(f"Live expert shape mismatch for {key}")
            root = spec.experts_pfx.removeprefix(f"{prefix}.{lid}.")
            if spec.layout == "modulelist":
                allowed = {f"{root}.{idx}.{name}.weight" for idx in range(e) for name in spec.proj_names}
            else:
                allowed = {f"{root}.{name}{suffix}" for name in ("gate_up_proj", "down_proj")
                           for suffix in ("", ".weight")}
            others = [n for n, param in layers[lid].named_parameters(remove_duplicate=False)
                      if routed(n) and param.ndim >= 2 and n not in allowed and not n.endswith(".bias")]
            if others:
                raise ValueError(f"Ambiguous live experts in layer {lid}: {others}")
        # Capture writes layer-local Hessians. Inline encoding writes the exact live prefixes.
        expected = [t.prefix for t in rows]
        live = list(actual)
        if capture_only:
            expected = [_capture_role(p, lid) for p in expected]
            live = [_capture_role(p, lid) for p in live]
        require_exact(expected, live, f"{prefix}.{lid} live bindings")
        bindings = dict(zip(live, actual))
        for role, t in zip(expected, rows):
            name = bindings[role]
            if actual[name] != (t.E, t.N, t.K):
                raise ValueError(f"Live weight shape mismatch for {name}: {actual[name]} vs "
                                 f"checkpoint {t.prefix} {(t.E, t.N, t.K)}")


class CaptureCounts(dict):
    """Track every projection, including members sharing a single Gram accumulator."""

    def __init__(self):
        super().__init__()
        self.pending: set[str] = set()

    def observe(self, name: str, mod: Any):
        self.pending.add(name)

        def fired(_module, inputs, output):
            if inputs and inputs[0].numel():
                self.pending.discard(name)

        return mod.register_forward_hook(fired)

    def check(self):
        if self.pending:
            raise ValueError(f"Calibration forward missed {sorted(self.pending)}. Check the model layout and corpus.")
