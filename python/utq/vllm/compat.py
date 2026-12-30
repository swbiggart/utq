# SPDX-License-Identifier: Apache-2.0
"""vLLM version compatibility, TP/EP guards, routing fallback, and overlay base metadata helpers."""
from __future__ import annotations

import inspect
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

from .._core.model_specs import config_has_ple_layers, is_visual_key
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR
from .._core.paths import assert_contained_file


def is_vllm_visual(name: str) -> bool:
    """Include vLLM vision adapters and bare module roots in the core visual classification."""
    return is_visual_key(name + ".") or name.removeprefix("model.").partition(".")[0] in (
        "vision_encoder", "vision_adapter", "vision_projection", "perception_emb_norm",
    )


def _vllm_config_has_ple_layers(hf_config: Any, cfg_dir: pathlib.Path | None) -> bool:
    """Return True when `config.json` or a vLLM `hf_config` declares PLE N-gram layers."""
    if cfg_dir is not None:
        cfg_p = cfg_dir / "config.json"
        if cfg_p.is_file():
            try:
                if config_has_ple_layers(json.loads(cfg_p.read_text(encoding="utf-8"))):
                    return True
            except Exception:
                pass
    if hf_config is not None:
        if hasattr(hf_config, "to_dict"):
            try:
                if config_has_ple_layers(hf_config.to_dict()):
                    return True
            except Exception:
                pass
        for sub in (hf_config, getattr(hf_config, "text_config", None)):
            if sub is None:
                continue
            ple_ids = getattr(sub, "ple_layer_ids", None)
            if isinstance(ple_ids, (list, tuple)) and len(ple_ids) > 0:
                return True
            if getattr(sub, "ple_storage", None):
                return True
    return False


def _resolve_target_embed_dtype_impl() -> Any:
    """Return target vLLM model dtype for materialized embeddings (defaults to `torch.bfloat16`)."""
    import torch

    try:
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
        if vcfg is not None and getattr(vcfg.model_config, "dtype", None) is not None:
            return vcfg.model_config.dtype
    except Exception:
        pass
    return torch.bfloat16


def _record_utq_layer_loaded_impl(qcfg: Any, sub_specs: list[tuple[str, dict[str, Any]]]) -> None:
    """Record loaded UTQ layer specs and verify checkpoint completeness once all expected layers load."""
    state = qcfg._state()
    newly_loaded = False
    for ckpt_pfx, _ in sub_specs:
        if ckpt_pfx not in state.loaded_utq_prefixes:
            state.loaded_utq_prefixes.add(ckpt_pfx)
            newly_loaded = True
    if newly_loaded:
        state.loaded_utq_layers += 1
    if state.loaded_utq_layers >= state.expected_utq_layers and not state.completeness_verified:
        has_visual_modules = any(
            is_vllm_visual(p)
            for p in (state.unquantized_linear_prefixes | state.loaded_utq_prefixes | state.claimed_utq_prefixes)
        )
        expected_utq = {
            pfx
            for pfx, info in qcfg.tensors.items()
            if str(info.get("kind")) in ("dense", "moe") and (has_visual_modules or not is_vllm_visual(pfx))
        } | state.native_embeddings
        missing_utq = sorted(expected_utq - state.loaded_utq_prefixes)
        if missing_utq:
            raise ValueError(
                f"UTQ completeness check failed: {len(missing_utq)} UTQ tensor(s) in utq_config.json "
                f"were never loaded into vLLM (first 8: {missing_utq[:8]})"
            )
        is_dummy_load = False
        try:
            from vllm.config import get_current_vllm_config_or_none

            vcfg = get_current_vllm_config_or_none()
            is_dummy_load = vcfg is not None and getattr(vcfg.load_config, "load_format", None) == "dummy"
        except Exception:
            pass
        if not state.stream_completed and not is_dummy_load:
            raise ValueError(
                "UTQ completeness check failed: checkpoint weight stream did not run before "
                "process_weights_after_loading(); passthrough weights may be uninitialized."
            )
        state.completeness_verified = True


def _select_experts_compat(
    layer: Any,
    hidden_states: Any,
    router_logits: Any,
    *,
    top_k: int,
    renormalize: bool,
    use_grouped_topk: bool,
    topk_group: int | None,
    num_expert_group: int | None,
    custom_routing_function: Any,
    scoring_func: str,
    routed_scaling_factor: float,
    e_score_correction_bias: Any,
) -> tuple[Any, Any]:
    """Compute `(topk_weights, topk_ids)` from `router_logits` across vLLM 0.8-0.12+ (with PyTorch fallback)."""
    router = getattr(layer, "router", None)
    select_fn = getattr(router, "select_experts", None) if router is not None else None
    if select_fn is None:
        for mod_name in ("vllm.model_executor.layers.fused_moe.layer", "vllm.model_executor.layers.fused_moe"):
            try:
                mod = __import__(mod_name, fromlist=["FusedMoE"])
                fmoe_cls = getattr(mod, "FusedMoE", None)
                if fmoe_cls is not None and hasattr(fmoe_cls, "select_experts"):
                    select_fn = fmoe_cls.select_experts
                    break
            except Exception:
                continue

    if select_fn is not None:
        cand_kwargs: dict[str, Any] = {
            "hidden_states": hidden_states,
            "router_logits": router_logits,
            "top_k": int(top_k),
            "use_grouped_topk": bool(use_grouped_topk),
            "renormalize": bool(renormalize),
            "topk_group": topk_group,
            "num_expert_group": num_expert_group,
            "custom_routing_function": custom_routing_function,
            "scoring_func": scoring_func,
            "routed_scaling_factor": float(routed_scaling_factor),
            "e_score_correction_bias": e_score_correction_bias,
        }
        try:
            sig = inspect.signature(select_fn)
            accepted = {k: v for k, v in cand_kwargs.items() if k in sig.parameters}
            passed_scaling = "routed_scaling_factor" in accepted
        except (TypeError, ValueError):
            accepted = cand_kwargs
            passed_scaling = True
        res = select_fn(**accepted)
        topk_weights, topk_ids = res[0], res[1]
        if not passed_scaling and float(routed_scaling_factor) != 1.0:
            topk_weights = topk_weights * float(routed_scaling_factor)
        return topk_weights, topk_ids

    import torch

    if custom_routing_function is not None:
        return custom_routing_function(
            hidden_states=hidden_states, gating_output=router_logits, topk=int(top_k), renormalize=bool(renormalize)
        )
    if use_grouped_topk:
        raise NotImplementedError("grouped_topk routing requires vLLM FusedMoE.select_experts")

    logits_f32 = router_logits.to(dtype=torch.float32)
    scores = torch.sigmoid(logits_f32) if str(scoring_func).lower() == "sigmoid" else torch.softmax(logits_f32, dim=-1)
    if e_score_correction_bias is not None:
        bias = e_score_correction_bias.to(device=scores.device, dtype=torch.float32)
        _, topk_ids = torch.topk(scores + bias, k=int(top_k), dim=-1)
        topk_weights = scores.gather(-1, topk_ids)
    else:
        topk_weights, topk_ids = torch.topk(scores, k=int(top_k), dim=-1)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    if float(routed_scaling_factor) != 1.0:
        topk_weights = topk_weights * float(routed_scaling_factor)
    return topk_weights, topk_ids


def _get_tp_rank_and_size(layer: Any = None) -> tuple[int, int]:
    """Return `(tp_rank, tp_world)` from layer/moe_config/vllm.distributed/vllm_config (defaults to `(0, 1)`)."""
    rank: int | None = None
    world: int | None = None
    if layer is not None:
        moe_cfg = getattr(layer, "moe_config", None)
        if moe_cfg is not None:
            r_mc, w_mc = getattr(moe_cfg, "tp_rank", None), getattr(moe_cfg, "tp_size", None)
            if isinstance(w_mc, int) and w_mc >= 1:
                world = w_mc
            if isinstance(r_mc, int) and r_mc >= 0:
                rank = r_mc
        if world is None:
            w_l = getattr(layer, "tp_size", None)
            if isinstance(w_l, int) and w_l >= 1:
                world = w_l
        if rank is None:
            r_l = getattr(layer, "tp_rank", None)
            if isinstance(r_l, int) and r_l >= 0:
                rank = r_l
    if world == 1 and rank is None:
        # A layer with TP disabled can live on a nonzero global rank.
        rank = 0
    if world is None or rank is None:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

            if world is None:
                w_d = int(get_tensor_model_parallel_world_size())
                if w_d >= 1:
                    world = w_d
            if rank is None:
                r_d = int(get_tensor_model_parallel_rank())
                if r_d >= 0:
                    rank = r_d
        except Exception:
            pass
    if world is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vcfg = get_current_vllm_config_or_none()
            w_c = getattr(getattr(vcfg, "parallel_config", None), "tensor_parallel_size", None)
            if isinstance(w_c, int) and w_c >= 1:
                world = w_c
        except Exception:
            pass
    eff_world = int(world) if world is not None else 1
    eff_rank = int(rank) if rank is not None else 0
    if eff_world < 1 or eff_rank < 0 or eff_rank >= eff_world:
        raise ValueError(f"Invalid tensor-parallel rank/world: tp_rank={eff_rank}, tp_world={eff_world}")
    return eff_rank, eff_world


def _has_non_moe_utq_tensors(tensors: dict[str, dict[str, Any]]) -> bool:
    return any(
        isinstance(info, dict) and str(info.get("kind")) in ("dense", "embedding") and not is_vllm_visual(pfx)
        for pfx, info in tensors.items()
    )


def _load_overlay_base_config_meta(base_dir: pathlib.Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read upstream `(quantization_config, model_type)` from `<base_dir>/config.json` with containment."""
    cfg_p = assert_contained_file(
        base_dir, "config.json", "vllm overlay base config", allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,)
    )
    if cfg_p is None:
        return None, None
    try:
        raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed parsing overlay base config {cfg_p}: {exc}") from exc
    if not isinstance(raw, dict):
        return None, None
    raw_mt = raw.get("model_type")
    model_type = str(raw_mt).strip() if isinstance(raw_mt, str) and raw_mt.strip() else None
    qcfg = raw.get("quantization_config")
    if not isinstance(qcfg, dict):
        return None, model_type
    qmethod = str(qcfg.get("quant_method") or "").strip().lower()
    if not qmethod or qmethod == "utq":
        return None, model_type
    return dict(qcfg), model_type


def _resolve_vllm_base_quant_method(qdict: dict[str, Any], model_type: str | None = None) -> str:
    qmethod = str(qdict.get("quant_method") or "").strip().lower()
    if not qmethod or qmethod == "utq":
        return qmethod
    try:
        import types

        from vllm.model_executor.layers import quantization as me_quant
    except Exception:
        return qmethod

    hf_cfg_probe = None
    try:
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
        hf_cfg_probe = getattr(getattr(vcfg, "model_config", None), "hf_config", None)
    except Exception:
        pass
    if hf_cfg_probe is None and model_type:
        hf_cfg_probe = types.SimpleNamespace(model_type=model_type)

    supported = set(getattr(me_quant, "QUANTIZATION_METHODS", ()))
    candidates = (
        "deepseek_v4_fp8", "modelopt", "modelopt_fp4", "modelopt_mxfp8", "modelopt_int8",
        "mxfp8", "modelopt_mixed", "mxfp4", "gpt_oss_mxfp4",
    )
    for cand in candidates:
        if supported and cand not in supported:
            continue
        try:
            qcls = me_quant.get_quantization_config(cand)
            fn = getattr(qcls, "override_quantization_method", None)
            if not callable(fn):
                continue
            try:
                override = fn(qdict, None, hf_config=hf_cfg_probe)
            except TypeError:
                override = fn(qdict, None)
            if override and str(override).strip().lower() != "utq":
                return str(override).strip().lower()
        except Exception:
            continue
    return qmethod


def _enforce_tp1(layer: Any = None, *, context: str = "UTQ vLLM plugin") -> None:
    if layer is not None:
        layer_tp = getattr(layer, "tp_size", 1)
        if isinstance(layer_tp, int) and layer_tp > 1:
            raise NotImplementedError(
                f"{context} supports TP=1 only (layer {getattr(layer, 'prefix', '')!r} has tp_size={layer_tp})."
            )
        moe_cfg = getattr(layer, "moe_config", None)
        cfg_tp = getattr(moe_cfg, "tp_size", 1) if moe_cfg is not None else 1
        if isinstance(cfg_tp, int) and cfg_tp > 1:
            raise NotImplementedError(f"{context} supports TP=1 only (moe_config.tp_size={cfg_tp}).")
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp_size = int(get_tensor_model_parallel_world_size())
        if tp_size > 1:
            raise NotImplementedError(f"{context} supports TP=1 only (got tensor_parallel_size={tp_size}).")
    except NotImplementedError:
        raise
    except Exception:
        pass


def _enforce_ep1(layer: Any = None, *, context: str = "UTQMoEMethod") -> None:
    if layer is not None:
        layer_ep = getattr(layer, "ep_size", 1)
        if isinstance(layer_ep, int) and layer_ep > 1:
            raise NotImplementedError(
                f"{context} does not support expert parallelism (layer {getattr(layer, 'prefix', '')!r} has ep_size={layer_ep})."
            )
        moe_cfg = getattr(layer, "moe_config", None)
        cfg_ep = getattr(moe_cfg, "ep_size", 1) if moe_cfg is not None else 1
        if isinstance(cfg_ep, int) and cfg_ep > 1:
            raise NotImplementedError(f"{context} does not support expert parallelism (moe_config.ep_size={cfg_ep}).")
        if getattr(layer, "expert_map", None) is not None:
            raise NotImplementedError(f"{context} does not support expert parallelism (expert_map is set).")
    try:
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
        pcfg = getattr(vcfg, "parallel_config", None) if vcfg is not None else None
        if bool(getattr(pcfg, "enable_expert_parallel", False)):
            from vllm.distributed import get_ep_group

            ep_world = int(get_ep_group().world_size)
            if ep_world > 1:
                raise NotImplementedError(
                    f"{context} does not support expert parallelism (enable_expert_parallel=True, ep_world_size={ep_world})."
                )
    except NotImplementedError:
        raise
    except Exception:
        pass


def _import_vllm_fused_moe_types() -> tuple[tuple[type, ...], Any, Any]:
    layer_classes: list[type] = []
    fmoe_base: Any = None
    unquant: Any = None

    for mod_name, attr_name in (
        ("vllm.model_executor.layers.fused_moe.routed_experts", "RoutedExperts"),
        ("vllm.model_executor.layers.fused_moe.layer", "FusedMoE"),
        ("vllm.model_executor.layers.fused_moe", "FusedMoE"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr_name])
            cls = getattr(mod, attr_name, None)
            if isinstance(cls, type) and cls not in layer_classes:
                layer_classes.append(cls)
        except ImportError:
            continue

    for mod_name in (
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.layer",
    ):
        if fmoe_base is not None:
            break
        try:
            mod = __import__(mod_name, fromlist=["FusedMoEMethodBase"])
            fmoe_base = getattr(mod, "FusedMoEMethodBase", None)
        except ImportError:
            continue

    for mod_name in (
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.layer",
    ):
        if unquant is not None:
            break
        try:
            mod = __import__(mod_name, fromlist=["UnquantizedFusedMoEMethod"])
            unquant = getattr(mod, "UnquantizedFusedMoEMethod", None)
        except ImportError:
            continue

    return tuple(layer_classes), fmoe_base, unquant


def _make_unquantized_moe_method(unquant_cls: Any, layer: Any) -> Any:
    if unquant_cls is None:
        return None
    moe_cfg = getattr(layer, "moe_config", None)
    try:
        sig = inspect.signature(unquant_cls.__init__)
        params = [
            p for name, p in sig.parameters.items()
            if name != "self" and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if params:
            return unquant_cls(moe_cfg)
    except (TypeError, ValueError):
        pass
    return unquant_cls()


@dataclass
class _UTQLoadState:
    """Worker-local weight loading & completeness verification state (excluded from pickle)."""

    claimed_utq_prefixes: set[str] = field(default_factory=set)
    loaded_utq_prefixes: set[str] = field(default_factory=set)
    expected_utq_layers: int = 0
    loaded_utq_layers: int = 0
    unquantized_linear_prefixes: set[str] = field(default_factory=set)
    base_delegated_linear_prefixes: set[str] = field(default_factory=set)
    seen_passthrough_keys: set[str] = field(default_factory=set)
    materialized_embeddings: set[str] = field(default_factory=set)
    native_embeddings: set[str] = field(default_factory=set)
    loaded_handles_by_key: dict[
        tuple[int, str, str, int, int, int, int, int, int], tuple[int, int, int, int, int]
    ] = field(default_factory=dict)
    loaded_moe_layers_by_key: dict[tuple[int, str, int, int, int], tuple[int, int, int]] = field(default_factory=dict)
    base_streamed_in_loader: bool = False
    active_overlay_stream_depth: int = 0
    stream_completed: bool = False
    completeness_verified: bool = False


_BASE_QUANT_FORWARD_ATTRS: frozenset[str] = frozenset({
    "weight_block_size",
    "is_checkpoint_fp8_serialized",
    "activation_scheme",
    "scale_fmt",
    "ignored_layers",
    "ignored_layers_match_mode",
    "use_deep_gemm",
    "fmt",
})
