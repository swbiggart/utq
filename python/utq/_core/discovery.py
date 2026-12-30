# SPDX-License-Identifier: Apache-2.0
"""Unified O(header) checkpoint backbone and projection target discovery (stdlib-only)."""
from __future__ import annotations

import re
from typing import Any, Callable, Collection, Mapping

from .model_specs import (
    DENSE_TARGET_SPECS,
    EXPERT_LAYOUTS,
    LAYER_PREFIX_PATTERNS,
    DiscoveredTarget,
)


def scale_companions(key: str, all_keys: Collection[str]) -> list[str]:
    """Return existing packed/FP8 scale companion tensor names for base weight key `key`."""
    cands = (
        f"{key}.scale",
        f"{key}_scale_inv",
        f"{key}_scale",
        key.replace(".weight_packed", ".weight_scale"),
        key.replace(".weight", ".scale"),
        key.replace(".weight", ".weight_scale"),
        key.replace(".weight", ".weight_scale_inv"),
    )
    out: list[str] = []
    for c in cands:
        if c != key and c in all_keys and c not in out:
            out.append(c)
    return out


def logical_nk(dtype: str, shape: list[int], has_scale: bool) -> tuple[int, int]:
    """Return logical `(N, K)` dimensions accounting for 4-bit packed `I8`/`U8` weights."""
    n, k = int(shape[-2]), int(shape[-1])
    if dtype in ("I8", "U8") and has_scale:
        k *= 2
    return n, k


def config_num_hidden_layers(config: Mapping[str, Any] | None) -> int | None:
    """Extract positive `num_hidden_layers` from top-level or nested `text_config`."""
    if not isinstance(config, Mapping):
        return None
    n = config.get("num_hidden_layers")
    if n is None and isinstance(config.get("text_config"), Mapping):
        n = config["text_config"].get("num_hidden_layers")
    if isinstance(n, int) and not isinstance(n, bool) and n > 0:
        return n
    return None


def _config_text_int(config: Mapping[str, Any] | None, *keys: str) -> int | None:
    """Read the first positive integer matching `keys` from top-level or nested `text_config`."""
    if not isinstance(config, Mapping):
        return None
    tcfg = config.get("text_config")
    sources = (config, tcfg) if isinstance(tcfg, Mapping) else (config,)
    for src in sources:
        for key in keys:
            val = src.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    return None


def validate_stacked_moe_geometry(
    gate_up_shape: list[int] | tuple[int, ...],
    down_shape: list[int] | tuple[int, ...],
    *,
    gu_dtype: str = "BF16",
    dn_dtype: str = "BF16",
    gu_has_scale: bool = False,
    dn_has_scale: bool = False,
    config: Mapping[str, Any] | None = None,
    layer_idx: int | None = None,
    parent_prefix: str = "",
) -> tuple[int, int, int]:
    """Validate stacked 3D MoE tensors (`[E, 2I, H]` + `[E, H, I]`) and return `(E, I, H)`."""
    ctx = f"Layer {layer_idx}" if layer_idx is not None else (parent_prefix or "stacked MoE")
    if len(gate_up_shape) != 3 or len(down_shape) != 3:
        raise ValueError(
            f"{ctx}: expected 3D stacked MoE tensors, got gate_up={list(gate_up_shape)}, down={list(down_shape)}"
        )
    if any(int(d) <= 0 for d in gate_up_shape) or any(int(d) <= 0 for d in down_shape):
        raise ValueError(
            f"{ctx}: stacked MoE tensor dimensions must be positive, got gate_up={list(gate_up_shape)}, down={list(down_shape)}"
        )
    e_gu, e_dn = int(gate_up_shape[0]), int(down_shape[0])
    if e_gu != e_dn:
        raise ValueError(
            f"{ctx}: stacked MoE expert count mismatch gate_up={list(gate_up_shape)} vs down={list(down_shape)}"
        )
    n2, k_gu = logical_nk(gu_dtype, [int(d) for d in gate_up_shape], gu_has_scale)
    n_dn, k_dn = logical_nk(dn_dtype, [int(d) for d in down_shape], dn_has_scale)
    if n2 <= 0 or (n2 % 2) != 0:
        raise ValueError(
            f"{ctx}: stacked gate_up_proj has odd or non-positive dim N2={n2} (shape={list(gate_up_shape)})"
        )
    half_i = n2 // 2
    if n_dn != k_gu or k_dn != half_i:
        raise ValueError(
            f"{ctx}: stacked MoE geometry mismatch — expected gate_up=[E={e_gu}, 2I={2 * half_i}, H={k_gu}] "
            f"and down=[E={e_gu}, H={k_gu}, I={half_i}], got down=[{e_dn}, {n_dn}, {k_dn}]"
        )
    exp_e = _config_text_int(config, "num_experts", "n_routed_experts", "num_local_experts")
    if exp_e is not None and e_gu != exp_e:
        raise ValueError(f"{ctx}: stacked MoE E={e_gu} disagrees with config num_experts={exp_e}")
    exp_h = _config_text_int(config, "hidden_size")
    if exp_h is not None and k_gu != exp_h:
        raise ValueError(f"{ctx}: stacked MoE hidden_size H={k_gu} disagrees with config hidden_size={exp_h}")
    exp_i = _config_text_int(config, "moe_intermediate_size")
    if exp_i is not None and half_i != exp_i:
        raise ValueError(
            f"{ctx}: stacked MoE intermediate I={half_i} disagrees with config moe_intermediate_size={exp_i}"
        )
    return e_gu, half_i, k_gu


def discover_layer_prefix(
    all_keys: Collection[str],
    *,
    max_layers: int | None = None,
) -> tuple[str, list[int]]:
    """Discover anchored backbone layer prefix and sorted layer indices."""
    roots = []
    for pfx, pat in LAYER_PREFIX_PATTERNS:
        found: set[int] = set()
        for k in all_keys:
            m = pat.match(k)
            if m:
                lid = int(m.group(1))
                if max_layers is None or lid < max_layers:
                    found.add(lid)
        if found:
            roots.append((pfx, sorted(found)))
    if len(roots) > 1:
        raise ValueError(f"Ambiguous text backbones: {[r[0] for r in roots]}")
    return roots[0] if roots else ("model.layers", [])


def has_moe_layer(layer_prefix: str, layer_idx: int, all_keys: Collection[str]) -> bool:
    """Return True if layer `layer_idx` has routed MoE expert tensors."""
    prefixes = tuple(f"{layer_prefix}.{layer_idx}.{lay.parent}." for lay in EXPERT_LAYOUTS)
    return any(k.startswith(prefixes) for k in all_keys)


_KNOWN_DENSE_SHORT_NAMES: frozenset[str] = frozenset(sname for sname, _, _ in DENSE_TARGET_SPECS)


def normalize_exclude_proj(raw: str | Collection[str] | None) -> tuple[str, ...]:
    """Validate and normalize comma-separated or iterable dense projection short names to exclude."""
    if not raw:
        return ()
    parts = [p.strip() for p in raw.split(",")] if isinstance(raw, str) else [str(p).strip() for p in raw]
    cleaned = sorted({p for p in parts if p})
    unknown = [p for p in cleaned if p not in _KNOWN_DENSE_SHORT_NAMES]
    if unknown:
        valid = ", ".join(sorted(_KNOWN_DENSE_SHORT_NAMES))
        raise ValueError(f"Unknown --exclude-proj target(s) {unknown}; expected subset of: {valid}")
    return tuple(cleaned)


def _mlp_input_flags(layer_prefix: str, lids: Collection[int], all_keys: set[str]) -> tuple[bool, bool]:
    has_up = any(
        f"{layer_prefix}.{i}.mlp.up_proj{s}" in all_keys
        for i in lids for s in (".weight", ".weight_packed")
    )
    has_gate = any(
        f"{layer_prefix}.{i}.mlp.{n}{s}" in all_keys
        for i in lids for n in ("gate_proj", "gate_up_proj") for s in (".weight", ".weight_packed")
    )
    return has_up and not has_gate, has_up or has_gate


def discover_layer_targets(
    layer_idx: int,
    layer_prefix: str,
    all_keys: set[str],
    get_dtype_shape: Callable[[str], tuple[str, list[int]]],
    *,
    scope: str = "auto",
    strict_moe: bool = True,
    config: Mapping[str, Any] | None = None,
    exclude_proj: Collection[str] | None = None,
    ungated_mlp: bool | None = None,
    require_mlp_input: bool | None = None,
) -> list[DiscoveredTarget]:
    """Discover logical quantizable targets for a single transformer layer."""
    is_moe = has_moe_layer(layer_prefix, layer_idx, all_keys)
    if scope not in ("auto", "experts", "dense", "all"):
        raise ValueError(f"Unsupported scope: {scope!r} (expected one of 'auto', 'experts', 'dense', 'all')")

    if scope == "experts" and not is_moe:
        return []

    use_moe = (scope == "experts") or (scope in ("auto", "all") and is_moe)
    use_dense = (scope == "all") or (not use_moe)
    projs: list[DiscoveredTarget] = []

    if use_moe:
        moe_matched = False
        base_q = f"{layer_prefix}.{layer_idx}.mlp.experts"
        gu_key = (
            f"{base_q}.gate_up_proj"
            if f"{base_q}.gate_up_proj" in all_keys
            else (f"{base_q}.gate_up_proj.weight" if f"{base_q}.gate_up_proj.weight" in all_keys else None)
        )
        dn_key = (
            f"{base_q}.down_proj"
            if f"{base_q}.down_proj" in all_keys
            else (f"{base_q}.down_proj.weight" if f"{base_q}.down_proj.weight" in all_keys else None)
        )
        if gu_key or (strict_moe and dn_key):
            if not (gu_key and dn_key):
                raise ValueError(
                    f"Layer {layer_idx} has incomplete stacked MoE tensors under {base_q!r} "
                    f"(gate_up_proj={gu_key!r}, down_proj={dn_key!r})"
                )
            gu_dt, gu_sh = get_dtype_shape(gu_key)
            gu_sc = scale_companions(gu_key, all_keys)
            dn_dt, dn_sh = get_dtype_shape(dn_key)
            dn_sc = scale_companions(dn_key, all_keys)
            if strict_moe:
                e_dim, half_i, k_gu = validate_stacked_moe_geometry(
                    gu_sh,
                    dn_sh,
                    gu_dtype=gu_dt,
                    dn_dtype=dn_dt,
                    gu_has_scale=bool(gu_sc),
                    dn_has_scale=bool(dn_sc),
                    config=config,
                    layer_idx=layer_idx,
                    parent_prefix=base_q,
                )
                n_dn, k_dn = k_gu, half_i
            else:
                e_dim = int(gu_sh[0])
                n2, k_gu = logical_nk(gu_dt, gu_sh, bool(gu_sc))
                n_dn, k_dn = logical_nk(dn_dt, dn_sh, bool(dn_sc))
                half_i = n2 // 2
            gu_cons = tuple([gu_key] + gu_sc)
            dn_cons = tuple([dn_key] + dn_sc)
            projs.append(
                DiscoveredTarget(
                    layer_idx=layer_idx,
                    prefix=f"{base_q}.gate_proj",
                    short_name="gate_proj",
                    kind="moe",
                    E=e_dim,
                    N=half_i,
                    K=k_gu,
                    su_group=f"L{layer_idx}_gu",
                    hessian_key="gate_up",
                    shared_hessian=False,
                    consumed_keys=gu_cons,
                    source_keys=(gu_key,),
                    is_stacked=True,
                    dim1_slice=(0, half_i),
                )
            )
            projs.append(
                DiscoveredTarget(
                    layer_idx=layer_idx,
                    prefix=f"{base_q}.up_proj",
                    short_name="up_proj",
                    kind="moe",
                    E=e_dim,
                    N=half_i,
                    K=k_gu,
                    su_group=f"L{layer_idx}_gu",
                    hessian_key="gate_up",
                    shared_hessian=False,
                    consumed_keys=(),
                    source_keys=(gu_key,),
                    is_stacked=True,
                    dim1_slice=(half_i, 2 * half_i),
                )
            )
            projs.append(
                DiscoveredTarget(
                    layer_idx=layer_idx,
                    prefix=f"{base_q}.down_proj",
                    short_name="down_proj",
                    kind="moe",
                    E=e_dim,
                    N=n_dn,
                    K=k_dn,
                    su_group=f"L{layer_idx}_dn",
                    hessian_key="down",
                    shared_hessian=False,
                    consumed_keys=dn_cons,
                    source_keys=(dn_key,),
                    is_stacked=True,
                    dim1_slice=None,
                )
            )
            moe_matched = True

        if not moe_matched:
            for lay in EXPERT_LAYOUTS:
                base_e = f"{layer_prefix}.{layer_idx}.{lay.parent}"
                p0_name = lay.leaves[0]
                pat = re.compile(
                    rf"^{re.escape(base_e)}\.(\d+)\.{re.escape(p0_name)}\.({'|'.join(lay.weight_suffixes)})$"
                )
                hits = sorted(
                    ((int(m.group(1)), m.group(2)) for k in all_keys if (m := pat.match(k))),
                    key=lambda x: x[0],
                )
                if not hits:
                    continue
                wsuf = hits[0][1]
                eids = [e for e, _ in hits]
                if strict_moe:
                    if any(s != wsuf for _, s in hits):
                        raise ValueError(f"Layer {layer_idx}: mixed weight suffixes under {base_e!r}")
                    expected_eids = list(range(len(eids)))
                    if eids != expected_eids:
                        raise ValueError(
                            f"Layer {layer_idx}: non-contiguous or gapped expert IDs under {base_e!r}: "
                            f"found {eids[:12]} (expected 0..{len(eids) - 1})"
                        )
                    any_exp_pat = re.compile(
                        rf"^{re.escape(base_e)}\.(\d+)\.({'|'.join(lay.leaves)})\.({'|'.join(lay.weight_suffixes)})$"
                    )
                    all_seen_eids = sorted({int(m.group(1)) for k in all_keys if (m := any_exp_pat.match(k))})
                    if all_seen_eids != expected_eids:
                        raise ValueError(
                            f"Layer {layer_idx}: incomplete expert triplet IDs under {base_e!r}: "
                            f"{p0_name} has {eids[:12]} vs union {all_seen_eids[:12]}"
                        )
                e_dim = len(eids)
                for pname, su_suf, hkey in zip(lay.leaves, lay.su_suffixes, lay.hessian_keys):
                    k0 = f"{base_e}.{eids[0]}.{pname}.{wsuf}"
                    if strict_moe and k0 not in all_keys:
                        raise ValueError(f"Layer {layer_idx}: missing expert projection tensor {k0!r}")
                    dt, sh = get_dtype_shape(k0)
                    if len(sh) != 2:
                        raise ValueError(f"Expected a 2D expert matrix for {k0}, got {sh}")
                    p_cons: list[str] = []
                    src_keys: list[str] = []
                    has_sc = False
                    for e in eids:
                        ke = f"{base_e}.{e}.{pname}.{wsuf}"
                        if ke not in all_keys:
                            if strict_moe:
                                raise ValueError(
                                    f"Layer {layer_idx}: incomplete MoE expert triplet — missing {ke!r}"
                                )
                            continue
                        src_keys.append(ke)
                        p_cons.append(ke)
                        scs = scale_companions(ke, all_keys)
                        if scs:
                            has_sc = True
                        p_cons.extend(scs)
                        if strict_moe and e != eids[0]:
                            dt_e, sh_e = get_dtype_shape(ke)
                            if len(sh_e) != 2 or dt_e != dt or logical_nk(dt_e, sh_e, bool(scs)) != logical_nk(
                                dt, sh, has_sc
                            ):
                                raise ValueError(
                                    f"Layer {layer_idx}: expert {e} shape mismatch for {ke!r}: {sh_e} vs {sh}"
                                )
                    n_dim, k_dim = logical_nk(dt, sh, has_sc)
                    projs.append(
                        DiscoveredTarget(
                            layer_idx=layer_idx,
                            prefix=f"{base_e}.{pname}",
                            short_name=pname,
                            kind="moe",
                            E=e_dim,
                            N=n_dim,
                            K=k_dim,
                            su_group=f"L{layer_idx}_{su_suf}",
                            hessian_key=hkey,
                            shared_hessian=False,
                            consumed_keys=tuple(p_cons),
                            source_keys=tuple(src_keys),
                            is_stacked=False,
                            dim1_slice=None,
                        )
                    )
                moe_matched = True
                break

        if not moe_matched:
            raise RuntimeError(f"Layer {layer_idx} matched MoE prefix but had unrecognized expert tensor layout")

    if use_dense:
        excl = set(normalize_exclude_proj(exclude_proj))
        base = f"{layer_prefix}.{layer_idx}"
        for sname, hkey, su_suf in DENSE_TARGET_SPECS:
            if sname in excl:
                continue
            pfx = f"{base}.{sname}"
            wkey = f"{pfx}.weight"
            if wkey not in all_keys:
                continue
            dt, sh = get_dtype_shape(wkey)
            if len(sh) != 2:
                continue
            scs = scale_companions(wkey, all_keys)
            n_dim, k_dim = logical_nk(dt, sh, bool(scs))
            cons = tuple([wkey] + scs)
            projs.append(
                DiscoveredTarget(
                    layer_idx=layer_idx,
                    prefix=pfx,
                    short_name=sname,
                    kind="dense",
                    E=1,
                    N=n_dim,
                    K=k_dim,
                    su_group=f"L{layer_idx}_{su_suf}",
                    hessian_key=hkey,
                    shared_hessian=True,
                    consumed_keys=cons,
                    source_keys=(wkey,),
                    is_stacked=False,
                    dim1_slice=None,
                )
            )
    from .target_coverage import reconcile_layer
    if use_dense and (ungated_mlp is None or require_mlp_input is None):
        _, all_lids = discover_layer_prefix(all_keys, max_layers=config_num_hidden_layers(config))
        derived_ungated, derived_req = _mlp_input_flags(layer_prefix, all_lids, all_keys)
        if ungated_mlp is None:
            ungated_mlp = derived_ungated
        if require_mlp_input is None:
            require_mlp_input = derived_req
    reconcile_layer(
        f"{layer_prefix}.{layer_idx}", all_keys, get_dtype_shape, projs,
        dense=use_dense, moe=use_moe, excluded=excl if use_dense else (),
        ungated_mlp=bool(ungated_mlp), require_mlp_input=bool(require_mlp_input),
    )
    return projs


def discover_targets(
    headers: Mapping[str, tuple[Any, ...]],
    *,
    layers: Collection[int] | None = None,
    scope: str = "auto",
    config: Mapping[str, Any] | None = None,
    strict_moe: bool = True,
    exclude_proj: Collection[str] | None = None,
) -> tuple[str, dict[int, list[DiscoveredTarget]], set[str]]:
    """Discover `(layer_prefix, layer_targets, consumed_keys)` from safetensors header metadata."""
    excl = normalize_exclude_proj(exclude_proj)
    all_keys = set(headers.keys())
    max_layers = config_num_hidden_layers(config)
    layer_prefix, discovered_layers = discover_layer_prefix(all_keys, max_layers=max_layers)
    if not discovered_layers:
        raise RuntimeError("No transformer layers discovered in checkpoint headers")
    ungated_mlp, require_mlp_input = _mlp_input_flags(layer_prefix, discovered_layers, all_keys)

    def _get_dt_sh(key: str) -> tuple[str, list[int]]:
        val = headers[key]
        return str(val[0]), [int(d) for d in val[1]]

    layer_targets: dict[int, list[DiscoveredTarget]] = {}
    consumed: set[str] = set()
    if layers is not None:
        if not layers or len(set(layers)) != len(layers) or set(layers) - set(discovered_layers):
            raise ValueError(f"Invalid or missing selected layers {layers}, available {discovered_layers}")
        discovered_layers = sorted(layers)
    elif max_layers is not None and scope != "experts" and len(discovered_layers) != max_layers:
        raise ValueError(f"Missing decoder layers: expected {max_layers}, found {discovered_layers}")
    for lid in discovered_layers:
        tgts = discover_layer_targets(
            lid, layer_prefix, all_keys, _get_dt_sh,
            scope=scope, strict_moe=strict_moe, config=config, exclude_proj=excl,
            ungated_mlp=ungated_mlp, require_mlp_input=require_mlp_input,
        )
        if not tgts and (layers is not None or scope != "experts"):
            # Reconciliation has already rejected any unaccounted in-scope matrices.
            if scope != "experts" and any(f"{layer_prefix}.{lid}.{name}.weight" in all_keys for name in excl):
                continue
            raise RuntimeError(f"No selected projections in {layer_prefix}.{lid} for scope={scope!r}")
        if tgts:
            layer_targets[lid] = tgts
            for t in tgts:
                consumed.update(t.consumed_keys)
    return layer_prefix, layer_targets, consumed


__all__ = [
    "config_num_hidden_layers",
    "discover_layer_prefix",
    "discover_layer_targets",
    "discover_targets",
    "has_moe_layer",
    "logical_nk",
    "normalize_exclude_proj",
    "scale_companions",
    "validate_stacked_moe_geometry",
]
