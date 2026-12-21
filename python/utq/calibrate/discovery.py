# SPDX-License-Identifier: Apache-2.0
"""Live-module decoder layer, dense linear group, and routed MoE discovery for `utq.calibrate`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .._core.discovery import validate_stacked_moe_geometry


def _find_decoder_layers(model: Any) -> tuple[str, Any]:
    """Locate `(layer_prefix, nn.ModuleList)` for standard HF causal & multimodal VLM backbones."""
    candidates = [
        ("model.language_model.layers", lambda m: m.model.language_model.layers),
        ("language_model.model.layers", lambda m: m.language_model.model.layers),
        ("model.layers", lambda m: m.model.layers),
        ("layers", lambda m: m.layers),
    ]
    for pfx, getter in candidates:
        try:
            layers = getter(model)
            if layers is not None and len(layers) > 0:
                return pfx, layers
        except AttributeError:
            continue
    raise RuntimeError("Could not locate decoder layers ModuleList on model")


_MOE_SUBMODULE_NAMES: frozenset[str] = frozenset({
    "experts",
    "routed_experts",
    "switch_mlp",
    "block_sparse_moe",
    "sparse_moe",
    "moe",
    "moe_experts",
})
_SKIP_WALK_ATTRS: frozenset[str] = frozenset({
    "config",
    "text_config",
    "vision_config",
})
_PROTECTED_HYBRID_LEAVES: frozenset[str] = frozenset({
    "in_proj_a",
    "in_proj_b",
    "conv1d",
    "a_log",
    "dt_bias",
    "shared_expert_gate",
    "router",
    "gate",
    "mhc",
    "hc_mixer",
    "hyper_conn",
    "hyper_connection_mixer",
})


def is_protected_hybrid_module(name: str) -> bool:
    """Return True if a dotted module path is a precision-critical hybrid control/norm path."""
    parts = [p.strip().lower() for p in str(name).split(".") if p.strip()]
    if not parts:
        return False
    for seg in parts:
        if seg in _PROTECTED_HYBRID_LEAVES:
            return True
        if "norm" in seg or "hyper_conn" in seg or seg.startswith("mhc") or seg.startswith("hc_"):
            return True
    return False


def _is_module_like_attr(val: Any) -> bool:
    """Return True for non-empty module/container objects, ignoring None, scalars, and empty containers."""
    if val is None or isinstance(val, (bool, int, float, complex, str, bytes, bytearray)):
        return False
    try:
        if len(val) == 0:
            return False
    except TypeError:
        pass
    return True


def _detect_moe_submodules(layer_mod: Any) -> list[str]:
    """Return sorted MoE submodule paths on a decoder layer (empty for dense layers)."""
    hits: set[str] = set()

    if callable(getattr(layer_mod, "named_modules", None)):
        for mpath, mod in layer_mod.named_modules():
            if mpath:
                leaf = mpath.rsplit(".", 1)[-1]
                if leaf in _MOE_SUBMODULE_NAMES and _is_module_like_attr(mod):
                    hits.add(mpath)
            for attr in _MOE_SUBMODULE_NAMES:
                val = getattr(mod, attr, None)
                if _is_module_like_attr(val):
                    hits.add(f"{mpath}.{attr}" if mpath else attr)
        return sorted(hits)

    visited: set[int] = set()

    def _walk(obj: Any, prefix: str, depth: int) -> None:
        if depth > 6 or obj is None or isinstance(obj, (bool, int, float, complex, str, bytes, bytearray)):
            return
        oid = id(obj)
        if oid in visited:
            return
        visited.add(oid)

        children: list[tuple[str, Any]] = []
        if callable(getattr(obj, "named_children", None)):
            children.extend((str(k), v) for k, v in obj.named_children())
        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, dict):
            seen_names = {k for k, _ in children}
            for k, v in obj_dict.items():
                if not isinstance(k, str) or k.startswith("_") or k in _SKIP_WALK_ATTRS or k in seen_names:
                    continue
                children.append((k, v))

        for cname, cval in children:
            cpath = f"{prefix}.{cname}" if prefix else cname
            if cname in _MOE_SUBMODULE_NAMES and _is_module_like_attr(cval):
                hits.add(cpath)
            if _is_module_like_attr(cval):
                _walk(cval, cpath, depth + 1)

    _walk(layer_mod, "", 0)
    return sorted(hits)


def _assert_dense_decoder_layer(layer_mod: Any, layer_pfx: str) -> None:
    """Fail closed if the dense calibration path encounters MoE expert modules."""
    moe_hits = _detect_moe_submodules(layer_mod)
    if moe_hits:
        raise ValueError(
            f"{layer_pfx} contains MoE expert module(s) ({', '.join(moe_hits)}); "
            "the dense calibration path targets dense decoder layers only and does not silently skip MoE experts. "
            "Use MoE-aware `utq calibrate` (scope='auto' or 'experts') for supported stacked/ModuleList MoE "
            "layouts, or `utq quantize` with pre-captured Hessians (`--hessian-dir`)."
        )


def _iter_layer_linear_groups(
    layer_mod: Any,
    layer_pfx: str,
    *,
    allow_moe: bool = False,
    allow_empty: bool = False,
    exclude_proj: tuple[str, ...] | list[str] | None = None,
) -> list[tuple[str, str, str, Any]]:
    """Return `[(full_prefix, hessian_key, su_group, linear_module), ...]` for a dense/hybrid layer.

    Canonical `s_u` tags: `attn_in`, `attn_out`, `lin_in`, `lin_out`, `mlp_in`, `mlp_dn`, `sh_gu`, `sh_dn`.
    """
    from .._core.discovery import normalize_exclude_proj

    excl = set(normalize_exclude_proj(exclude_proj))
    if not allow_moe:
        _assert_dense_decoder_layer(layer_mod, layer_pfx)
    out: list[tuple[str, str, str, Any]] = []
    if hasattr(layer_mod, "self_attn"):
        sa = layer_mod.self_attn
        for pname in ("q_proj", "k_proj", "v_proj"):
            if hasattr(sa, pname):
                out.append((f"{layer_pfx}.self_attn.{pname}", "self_attn.qkv", "attn_in", getattr(sa, pname)))
        if hasattr(sa, "o_proj"):
            out.append((f"{layer_pfx}.self_attn.o_proj", "self_attn.o_proj", "attn_out", sa.o_proj))
    if hasattr(layer_mod, "linear_attn"):
        la = layer_mod.linear_attn
        for pname in ("in_proj_qkv", "in_proj_z"):
            if hasattr(la, pname):
                out.append((f"{layer_pfx}.linear_attn.{pname}", "linear_attn.in_proj", "lin_in", getattr(la, pname)))
        if hasattr(la, "out_proj"):
            out.append((f"{layer_pfx}.linear_attn.out_proj", "linear_attn.out_proj", "lin_out", la.out_proj))
    if hasattr(layer_mod, "mlp"):
        mlp = layer_mod.mlp
        for pname in ("gate_proj", "up_proj"):
            if hasattr(mlp, pname):
                out.append((f"{layer_pfx}.mlp.{pname}", "mlp.gate_up", "mlp_in", getattr(mlp, pname)))
        if hasattr(mlp, "down_proj"):
            out.append((f"{layer_pfx}.mlp.down_proj", "mlp.down", "mlp_dn", mlp.down_proj))
        shared_exp = getattr(mlp, "shared_expert", None)
        if shared_exp is not None:
            for pname in ("gate_proj", "up_proj"):
                if hasattr(shared_exp, pname):
                    out.append((
                        f"{layer_pfx}.mlp.shared_expert.{pname}",
                        "mlp.shared_expert.gate_up",
                        "sh_gu",
                        getattr(shared_exp, pname),
                    ))
            if hasattr(shared_exp, "down_proj"):
                out.append((
                    f"{layer_pfx}.mlp.shared_expert.down_proj",
                    "mlp.shared_expert.down",
                    "sh_dn",
                    shared_exp.down_proj,
                ))
    if excl:
        pfx_dot = f"{layer_pfx}."
        out = [
            item for item in out
            if (item[0][len(pfx_dot):] if item[0].startswith(pfx_dot) else item[0]) not in excl
        ]
    if not out and not allow_empty:
        raise ValueError(
            f"{layer_pfx} yielded 0 supported dense linear projections; "
            "the dense calibration path supports standard dense/hybrid decoder layers "
            "(self_attn/linear_attn + mlp.{gate_proj,up_proj,down_proj} / mlp.shared_expert.*) and does not silently "
            "skip unrecognized or unsupported MoE layer layouts."
        )
    return out


def _iter_layer_non_moe_linear_groups(
    layer_mod: Any,
    layer_pfx: str,
    *,
    allow_moe_layer: bool = False,
) -> list[tuple[str, str, str, Any]]:
    """Return `[(full_prefix, hessian_key, su_group, linear_module), ...]` for non-MoE projections.

    Supports standard GQA/MHA (`q_proj`, `k_proj`, `v_proj`, `o_proj`), DeepSeek MLA
    (`q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`), Qwen DeltaNet
    (`in_proj_qkv`, `in_proj_z`, `out_proj`), dense MLP, and MoE `shared_expert(s)` while strictly
    skipping every path matched by `is_protected_hybrid_module()`.
    """
    if not allow_moe_layer:
        _assert_dense_decoder_layer(layer_mod, layer_pfx)
    out: list[tuple[str, str, str, Any]] = []

    def _add(container: Any, rel_container: str, pname: str, hkey: str, sug: str) -> None:
        mod = getattr(container, pname, None)
        if mod is None or not _is_module_like_attr(mod):
            return
        full_pfx = f"{layer_pfx}.{rel_container}.{pname}"
        if is_protected_hybrid_module(full_pfx):
            return
        out.append((full_pfx, hkey, sug, mod))

    sa = getattr(layer_mod, "self_attn", None)
    if sa is not None:
        for pname in ("q_proj", "k_proj", "v_proj", "q_a_proj", "kv_a_proj_with_mqa"):
            _add(sa, "self_attn", pname, "self_attn.qkv", "attn_in")
        _add(sa, "self_attn", "q_b_proj", "self_attn.q_b_proj", "attn_qb")
        _add(sa, "self_attn", "kv_b_proj", "self_attn.kv_b_proj", "attn_kvb")
        _add(sa, "self_attn", "o_proj", "self_attn.o_proj", "attn_out")

    la = getattr(layer_mod, "linear_attn", None)
    if la is not None:
        for pname in ("in_proj_qkv", "in_proj_z"):
            _add(la, "linear_attn", pname, "linear_attn.in_proj", "lin_in")
        _add(la, "linear_attn", "out_proj", "linear_attn.out_proj", "lin_out")

    mlp = getattr(layer_mod, "mlp", None)
    if mlp is not None:
        for pname in ("gate_proj", "up_proj"):
            _add(mlp, "mlp", pname, "mlp.gate_up", "mlp_in")
        _add(mlp, "mlp", "down_proj", "mlp.down", "mlp_dn")

    if allow_moe_layer:
        for parent_attr in ("mlp", "ffn", "block_sparse_moe"):
            parent = getattr(layer_mod, parent_attr, None)
            if parent is None:
                continue
            for sh_attr in ("shared_expert", "shared_experts"):
                sh_mod = getattr(parent, sh_attr, None)
                if sh_mod is None or not _is_module_like_attr(sh_mod):
                    continue
                rel = f"{parent_attr}.{sh_attr}"
                for pname in ("gate_proj", "up_proj", "w1", "w3"):
                    _add(sh_mod, rel, pname, f"{rel}.gate_up", "shared_in")
                for pname in ("down_proj", "w2"):
                    _add(sh_mod, rel, pname, f"{rel}.down", "shared_dn")

    if not out:
        kind = "non-MoE" if allow_moe_layer else "dense"
        raise ValueError(
            f"{layer_pfx} yielded 0 supported {kind} linear projections; "
            "expected standard/MLA self_attn, DeltaNet linear_attn, dense mlp, or shared_expert(s)."
        )
    return out


@dataclass(frozen=True)
class _MoeLayerSpec:
    """Discovered routed-experts module geometry for one decoder layer."""

    experts_pfx: str
    parent_mod: Any
    experts_mod: Any
    layout: str  # "stacked" or "modulelist"
    proj_names: tuple[str, str, str]  # ("gate_proj","up_proj","down_proj") or ("w1","w3","w2")
    num_experts: int
    hidden_dim: int
    intermediate_dim: int


def _discover_layer_moe_spec(layer_mod: Any, layer_pfx: str) -> _MoeLayerSpec | None:
    """Discover a routed MoE experts module on `layer_mod` (stacked 3D or per-expert ModuleList)."""
    for attr in ("mlp", "ffn", "block_sparse_moe"):
        parent = getattr(layer_mod, attr, None)
        if parent is None:
            continue
        experts = getattr(parent, "experts", None)
        if experts is None:
            continue
        experts_pfx = f"{layer_pfx}.{attr}.experts"

        if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            gu_obj = getattr(experts, "gate_up_proj")
            dn_obj = getattr(experts, "down_proj")
            gu_t = getattr(gu_obj, "weight", gu_obj)
            dn_t = getattr(dn_obj, "weight", dn_obj)
            gu_sh = tuple(int(d) for d in getattr(gu_t, "shape", ()))
            dn_sh = tuple(int(d) for d in getattr(dn_t, "shape", ()))
            e_dim, i_dim, h_dim = validate_stacked_moe_geometry(
                gu_sh, dn_sh, parent_prefix=experts_pfx
            )
            pnames = (
                ("w1", "w3", "w2")
                if attr in ("ffn", "block_sparse_moe")
                else ("gate_proj", "up_proj", "down_proj")
            )
            return _MoeLayerSpec(
                experts_pfx=experts_pfx,
                parent_mod=parent,
                experts_mod=experts,
                layout="stacked",
                proj_names=pnames,
                num_experts=e_dim,
                hidden_dim=h_dim,
                intermediate_dim=i_dim,
            )

        if hasattr(experts, "__len__") and hasattr(experts, "__getitem__") and len(experts) > 0:
            e0 = experts[0]
            if hasattr(e0, "gate_proj") and hasattr(e0, "up_proj") and hasattr(e0, "down_proj"):
                pnames = ("gate_proj", "up_proj", "down_proj")
            elif hasattr(e0, "w1") and hasattr(e0, "w3") and hasattr(e0, "w2"):
                pnames = ("w1", "w3", "w2")
            else:
                continue
            g0_w = getattr(getattr(e0, pnames[0]), "weight", None)
            if g0_w is None or len(g0_w.shape) != 2:
                continue
            i_dim, h_dim = int(g0_w.shape[0]), int(g0_w.shape[1])
            return _MoeLayerSpec(
                experts_pfx=experts_pfx,
                parent_mod=parent,
                experts_mod=experts,
                layout="modulelist",
                proj_names=pnames,
                num_experts=len(experts),
                hidden_dim=h_dim,
                intermediate_dim=i_dim,
            )
    return None


def _find_unhandled_moe_submodules(layer_mod: Any, layer_pfx: str) -> list[str]:
    """Detect MoE-like submodules on a layer where `_discover_layer_moe_spec` returned `None`."""
    return [f"{layer_pfx}.{h}" for h in _detect_moe_submodules(layer_mod)]


def _config_declares_moe(hf_cfg: Any) -> bool:
    """Return True if a Hugging Face config (or its `text_config`) declares >1 routed experts."""
    if hf_cfg is None:
        return False
    sources = [hf_cfg]
    tcfg = hf_cfg.get("text_config") if isinstance(hf_cfg, dict) else getattr(hf_cfg, "text_config", None)
    if tcfg is not None:
        sources.append(tcfg)
    for src in sources:
        for key in ("num_local_experts", "n_routed_experts", "num_experts"):
            val = src.get(key) if isinstance(src, dict) else getattr(src, key, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
    return False


def _validate_calibrate_layer_specs(
    layers_mod: Any,
    layer_pfx: str,
    moe_specs: dict[int, _MoeLayerSpec],
    *,
    effective_scope: str,
    layer_ids: list[int],
    hf_cfg: Any = None,
    model_name: str = "",
) -> None:
    """Fail closed on unhandled MoE layouts, `scope='dense'` on MoE models, or empty layers."""
    has_any_moe = bool(moe_specs)
    for lid in layer_ids:
        if lid in moe_specs:
            continue
        unhandled = _find_unhandled_moe_submodules(layers_mod[lid], f"{layer_pfx}.{lid}")
        if unhandled:
            raise NotImplementedError(
                f"Layer {lid} ({layer_pfx}.{lid}) contains unhandled MoE submodule(s) {unhandled[:4]}; "
                "refusing to silently skip MoE experts during calibration."
            )
    if _config_declares_moe(hf_cfg) and not has_any_moe:
        raise NotImplementedError(
            f"Model {model_name or '<unknown>'!r} config declares routed MoE experts, but no supported "
            "MoE expert layout was discovered; refusing to calibrate without experts."
        )
    if effective_scope == "dense" and has_any_moe:
        raise ValueError(
            f"scope='dense' is not allowed on MoE model {model_name or '<unknown>'!r} "
            f"({len(moe_specs)} MoE layer(s) detected); use scope='auto', scope='experts', or scope='all'."
        )
    if effective_scope == "experts" and not has_any_moe:
        raise ValueError(
            f"scope='experts' requested on {model_name or '<unknown>'!r}, "
            "but no MoE expert layers were discovered"
        )
    for lid in layer_ids:
        if lid in moe_specs:
            continue
        l_specs = _iter_layer_linear_groups(layers_mod[lid], f"{layer_pfx}.{lid}")
        if not l_specs:
            raise ValueError(
                f"Layer {lid} ({layer_pfx}.{lid}) yielded zero calibratable linear groups; "
                "refusing to write an empty calibration shard."
            )
    if effective_scope == "all":
        for lid in layer_ids:
            if lid not in moe_specs:
                continue
            _iter_layer_linear_groups(layers_mod[lid], f"{layer_pfx}.{lid}", allow_moe=True, allow_empty=True)


def _apply_moe_activation_torch(
    g: Any,
    u: Any,
    act_mode: int,
    swiglu_limit: float,
    linear_beta: float,
) -> Any:
    """Reference PyTorch activation matching `include/utq_v1.h` (`act_mode` 0..3)."""
    import torch
    import torch.nn.functional as F

    if act_mode == 0:
        return F.silu(g) * u
    gf = g.to(torch.bfloat16).float()
    uf = u.to(torch.bfloat16).float()
    if act_mode == 3:
        beta = swiglu_limit if swiglu_limit > 0.0 else 1.0
        g_act = (beta * torch.tanh(gf / beta)) * torch.sigmoid(gf)
        u_act = (linear_beta * torch.tanh(uf / linear_beta)) if linear_beta > 0.0 else uf
        return (g_act * u_act).to(torch.bfloat16).float()
    if act_mode == 2:
        lim = swiglu_limit if swiglu_limit > 0.0 else 7.0
        gc = gf.clamp(max=lim)
        uc = uf.clamp(min=-lim, max=lim)
        s = torch.sigmoid((gc * 1.702).to(torch.bfloat16).float()).to(torch.bfloat16).float()
        glu = (gc * s).to(torch.bfloat16).float()
        return ((uc + 1.0).to(torch.bfloat16).float() * glu).to(torch.bfloat16).float()
    if act_mode == 1 and swiglu_limit > 0.0:
        gf = gf.clamp(max=swiglu_limit)
        uf = uf.clamp(min=-swiglu_limit, max=swiglu_limit)
    return (F.silu(gf) * uf).to(torch.bfloat16).float()


def _extract_moe_proj_weight_f32(spec: _MoeLayerSpec, proj_idx: int) -> Any:
    """Extract `[E, N, K]` FP32 weight tensor on CPU for gate (0), up (1), or down (2)."""
    import torch

    if spec.layout == "stacked":
        if proj_idx in (0, 1):
            gu_obj = getattr(spec.experts_mod, "gate_up_proj")
            gu_t = getattr(gu_obj, "weight", gu_obj).detach().float().cpu()
            i_dim = spec.intermediate_dim
            return gu_t[:, :i_dim, :].contiguous() if proj_idx == 0 else gu_t[:, i_dim:, :].contiguous()
        dn_obj = getattr(spec.experts_mod, "down_proj")
        return getattr(dn_obj, "weight", dn_obj).detach().float().cpu().contiguous()

    pname = spec.proj_names[proj_idx]
    return torch.stack(
        [getattr(spec.experts_mod[e], pname).weight.detach().float().cpu() for e in range(spec.num_experts)],
        dim=0,
    ).contiguous()
