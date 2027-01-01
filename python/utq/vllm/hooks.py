# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin registration, class builder binding, and deferred VocabParallelEmbedding / overlay loader hooks."""
from __future__ import annotations

import functools
import importlib
import inspect
import logging
import os
import pathlib
import sys
import threading
from typing import Any

from .._core.cuda_ops import materialize_embedding_requested
from .._core.model_specs import is_mtp_key, is_replaced_by_utq, is_utq_packed_tensor
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR
from .._core.paths import require_safe_rel_path
from .aux_quant import int8_weights, is_hc_key, mtp_weights
from .compat import _import_vllm_fused_moe_types
from .config import _make_vllm_config_class
from .methods import _make_int8_method, _make_vllm_method_classes
from .moe_method import _make_vllm_moe_method_class
from .resolve import (
    _canonical_weight_variants,
    _is_lm_head_prefix,
    _prefix_candidates,
    _resolve_utq_embed_entry,
    _should_use_native_utq_embedding,
    resolve_utq_linear_specs,
)

_LOGGER = logging.getLogger(__name__)
_HOOK_LOCK = threading.Lock()
_PLUGIN_CLASS_NAMES: tuple[str, ...] = (
    "UTQLinearMethod", "UTQInt8LinearMethod", "UTQEmbeddingMethod", "UTQMoEMethod", "UTQConfig",
)


def _pkg() -> Any:
    return sys.modules["utq.vllm"]


def _prepare_utq_embedding_hook(utq_config_cls: type) -> tuple[type, Any, Any] | None:
    """Probe `VocabParallelEmbedding.__init__` and build wrapper without mutating global state."""
    try:
        import vllm.config as _vllm_config
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )
    except Exception:
        return None

    orig_init = getattr(VocabParallelEmbedding, "__init__", None)
    if not callable(orig_init):
        _LOGGER.warning("Skipping UTQ VocabParallelEmbedding hook: __init__ is missing or not callable")
        return None
    if getattr(orig_init, "_utq_embed_hooked", False):
        return None
    try:
        sig = inspect.signature(orig_init)
    except (TypeError, ValueError) as exc:
        _LOGGER.warning("Skipping UTQ VocabParallelEmbedding hook: unable to inspect __init__ (%s)", exc)
        return None

    @functools.wraps(orig_init)
    def _utq_vocab_embedding_init(self: Any, *args: Any, **kwargs: Any) -> None:
        override_call: tuple[tuple[Any, ...], dict[str, Any]] | None = None
        try:
            if not isinstance(self, ParallelLMHead) and not materialize_embedding_requested():
                bound = sig.bind_partial(self, *args, **kwargs)
                if bound.arguments.get("quant_config") is None and bound.arguments.get("quant_method") is None:
                    vcfg = _vllm_config.get_current_vllm_config_or_none()
                    qcfg = getattr(vcfg, "quant_config", None) if vcfg is not None else None
                    if isinstance(qcfg, utq_config_cls):
                        num_emb = bound.arguments.get("num_embeddings")
                        org_emb = bound.arguments.get("org_num_embeddings") or num_emb
                        emb_dim = bound.arguments.get("embedding_dim")
                        pfx = str(bound.arguments.get("prefix") or "")
                        if org_emb is not None and emb_dim is not None:
                            hit = _resolve_utq_embed_entry(qcfg, pfx, int(org_emb), int(emb_dim))
                            if hit is not None and _should_use_native_utq_embedding(qcfg, hit[1]):
                                bound.arguments["quant_config"] = qcfg
                                if not pfx:
                                    bound.arguments["prefix"] = hit[0]
                                override_call = (bound.args, bound.kwargs)
        except Exception:
            override_call = None
        if override_call is not None:
            return orig_init(*override_call[0], **override_call[1])
        return orig_init(self, *args, **kwargs)

    _utq_vocab_embedding_init._utq_embed_hooked = True  # type: ignore[attr-defined]
    return VocabParallelEmbedding, orig_init, _utq_vocab_embedding_init


def _install_utq_embedding_hook(utq_config_cls: type) -> None:
    """Thread active `UTQConfig` into `VocabParallelEmbedding` when models omit `quant_config`/`prefix`."""
    plan = _prepare_utq_embedding_hook(utq_config_cls)
    if plan is not None:
        emb_cls, _orig_init, wrapped_init = plan
        emb_cls.__init__ = wrapped_init  # type: ignore[method-assign]


def _lm_head_shape_matches(tinfo: dict[str, Any], org_emb: Any, emb_dim: Any, *, has_prefix: bool) -> bool:
    osh = tinfo.get("orig_shape") or tinfo.get("shape")
    if isinstance(osh, list) and len(osh) == 2:
        return org_emb is not None and emb_dim is not None and int(osh[0]) == int(org_emb) and int(osh[1]) == int(emb_dim)
    return has_prefix


def _prepare_utq_lm_head_hook(utq_config_cls: type) -> tuple[type, Any, Any] | None:
    """Probe `ParallelLMHead.__init__` and build wrapper without mutating global state."""
    try:
        import vllm.config as _vllm_config
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    except Exception:
        return None

    orig_init = getattr(ParallelLMHead, "__init__", None)
    if not callable(orig_init):
        _LOGGER.warning("Skipping UTQ ParallelLMHead hook: __init__ is missing or not callable")
        return None
    if getattr(orig_init, "_utq_lm_head_hooked", False):
        return None
    try:
        sig = inspect.signature(orig_init)
    except (TypeError, ValueError) as exc:
        _LOGGER.warning("Skipping UTQ ParallelLMHead hook: unable to inspect __init__ (%s)", exc)
        return None
    if "quant_config" not in sig.parameters:
        return None

    @functools.wraps(orig_init)
    def _utq_parallel_lm_head_init(self: Any, *args: Any, **kwargs: Any) -> None:
        override_call: tuple[tuple[Any, ...], dict[str, Any]] | None = None
        try:
            bound = sig.bind_partial(self, *args, **kwargs)
            if bound.arguments.get("quant_config") is None and bound.arguments.get("quant_method") is None:
                vcfg = _vllm_config.get_current_vllm_config_or_none()
                qcfg = getattr(vcfg, "quant_config", None) if vcfg is not None else None
                if isinstance(qcfg, utq_config_cls):
                    pfx = str(bound.arguments.get("prefix") or "")
                    tensors = getattr(qcfg, "tensors", None) or {}
                    has_tied_entry = any(isinstance(ti, dict) and ti.get("tied_weights") is True for ti in tensors.values())
                    if not is_mtp_key(pfx) and not bool(getattr(qcfg, "tie_word_embeddings", False)) and not has_tied_entry:
                        specs = resolve_utq_linear_specs(
                            pfx or "lm_head",
                            tensors,
                            packed_modules_mapping=getattr(qcfg, "packed_modules_mapping", None),
                        )
                        if specs is not None and len(specs) == 1:
                            ckpt_pfx, tinfo = specs[0]
                            num_emb = bound.arguments.get("num_embeddings")
                            org_emb = bound.arguments.get("org_num_embeddings") or num_emb
                            emb_dim = bound.arguments.get("embedding_dim")
                            if _is_lm_head_prefix(ckpt_pfx) and _lm_head_shape_matches(
                                tinfo, org_emb, emb_dim, has_prefix=bool(pfx)
                            ):
                                bound.arguments["quant_config"] = qcfg
                                if not pfx and "prefix" in sig.parameters:
                                    bound.arguments["prefix"] = ckpt_pfx
                                override_call = (bound.args, bound.kwargs)
        except Exception:
            override_call = None
        if override_call is not None:
            return orig_init(*override_call[0], **override_call[1])
        return orig_init(self, *args, **kwargs)

    _utq_parallel_lm_head_init._utq_lm_head_hooked = True  # type: ignore[attr-defined]
    return ParallelLMHead, orig_init, _utq_parallel_lm_head_init


def _install_utq_lm_head_hook(utq_config_cls: type) -> None:
    """Thread active `UTQConfig` into untied `ParallelLMHead` when models omit `quant_config`."""
    plan = _prepare_utq_lm_head_hook(utq_config_cls)
    if plan is not None:
        head_cls, _orig_init, wrapped_init = plan
        head_cls.__init__ = wrapped_init  # type: ignore[method-assign]


def _stream_overlay_weights(qcfg: Any, raw_iter: Any) -> Any:
    """Yield passthrough + overlay `base_weights/` shards for an active UTQ overlay `UTQConfig`."""
    from safetensors import safe_open

    state = qcfg._state()
    utq_prefixes = set(qcfg.tensors.keys())
    yielded_keys: set[str] = set()
    saw_utq_raw = False

    state.active_overlay_stream_depth += 1
    try:
        for name, tensor in raw_iter:
            if is_utq_packed_tensor(name, qcfg.tensors, candidate_fn=_prefix_candidates):
                saw_utq_raw = True
                continue
            if any(is_replaced_by_utq(v, utq_prefixes) for v in _canonical_weight_variants(name)):
                continue
            state.seen_passthrough_keys.update(_canonical_weight_variants(name))
            yielded_keys.add(name)
            yield name, tensor

        if not saw_utq_raw:
            return

        state.base_streamed_in_loader = True
        base_dir = pathlib.Path(qcfg.base_model_dir)
        for rel_shard in qcfg.base_safetensors_files:
            shard_p = require_safe_rel_path(
                base_dir,
                rel_shard,
                "vllm overlay base shard",
                allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,),
            )
            with safe_open(str(shard_p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k in yielded_keys or any(
                        is_replaced_by_utq(v, utq_prefixes) for v in _canonical_weight_variants(k)
                    ):
                        continue
                    state.seen_passthrough_keys.update(_canonical_weight_variants(k))
                    yielded_keys.add(k)
                    yield k, f.get_tensor(k)

        state.stream_completed = True
        qcfg._verify_passthrough_completeness()
    finally:
        state.active_overlay_stream_depth = max(0, state.active_overlay_stream_depth - 1)


def _is_ext_spec(m: Any) -> bool:
    return getattr(m, "speculator_config_class", None) is not None or getattr(m, "draft_model_config", None) is not None

def _is_mtp_draft_model(model: Any) -> bool:
    if model is None or _is_ext_spec(model):
        return False
    mname = type(model).__name__
    return bool(getattr(model, "is_draft_model", False)) or mname == "Qwen4ExpMTP" or mname.endswith("MTP")

def _is_external_draft_model(model: Any, model_config: Any, vcfg: Any) -> bool:
    if model is None or _is_mtp_draft_model(model):
        return False
    if _is_ext_spec(model):
        return True
    tcfg = getattr(vcfg, "model_config", None)
    lm, tm = getattr(model_config, "model", None), getattr(tcfg, "model", None)
    if model_config is tcfg or not (lm and tm):
        return False
    def _norm(r: Any) -> str:
        s = os.path.expanduser(str(r).rstrip("/"))
        p = pathlib.Path(s)
        return str(p.resolve()) if p.exists() else s
    return _norm(lm) != _norm(tm)


def _resolve_model_dtype(qcfg: Any, model: Any) -> Any:
    import torch

    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        try:
            for p in params_fn():
                if getattr(p, "dtype", None) in (torch.float16, torch.bfloat16):
                    return p.dtype
        except Exception:
            pass
    return qcfg._resolve_target_embed_dtype()


def _prepare_utq_overlay_loader_hook(utq_config_cls: type) -> tuple[type, Any, Any] | None:
    """Probe `DefaultModelLoader.get_all_weights` and build wrapper without mutating global state."""
    try:
        import vllm.config as _vllm_config
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    except Exception:
        return None

    orig_get_all_weights = getattr(DefaultModelLoader, "get_all_weights", None)
    if not callable(orig_get_all_weights):
        _LOGGER.warning("Skipping UTQ DefaultModelLoader hook: get_all_weights is missing or not callable")
        return None
    if getattr(orig_get_all_weights, "_utq_overlay_hooked", False):
        return None

    try:
        from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

        has_quant_mapper = callable(getattr(QuantizationConfig, "get_checkpoint_weight_mapper", None))
    except Exception:
        has_quant_mapper = False

    @functools.wraps(orig_get_all_weights)
    def _utq_get_all_weights(loader_self: Any, *args: Any, **kwargs: Any) -> Any:
        model_config = args[0] if args else kwargs.get("model_config")
        model = args[1] if len(args) > 1 else kwargs.get("model")
        qcfg = cand = None
        try:
            vcfg = _vllm_config.get_current_vllm_config_or_none()
        except Exception:
            vcfg = None
        try:
            local, t_qcfg = getattr(model, "quant_config", None), getattr(vcfg, "quant_config", None)
            if local is not None and local is not t_qcfg:
                cand = local
            elif not _is_external_draft_model(model, model_config, vcfg):
                cand = local if local is not None else t_qcfg
            if (isinstance(cand, utq_config_cls) and getattr(cand, "packaging_mode", None) == "overlay"
                    and getattr(cand, "base_model_dir", None) and getattr(cand, "base_safetensors_files", None)):
                qcfg = cand
        except Exception:
            qcfg = None

        weights = orig_get_all_weights(loader_self, *args, **kwargs)
        if qcfg is not None:
            weights = _stream_overlay_weights(qcfg, weights)
        if isinstance(cand, utq_config_cls):
            is_draft = _is_mtp_draft_model(model)
            if cand.int8_promoted_tensors and not is_draft:
                weights = int8_weights(
                    cand, weights, require_complete=True, target_dtype=_resolve_model_dtype(cand, model),
                )
            if cand.nf4_mtp_gs64_tensors:
                # Draft loaders rename mtp.* before applying the quantization mapper.
                weights = mtp_weights(cand, weights, skip=not is_draft, require_complete=is_draft)
            if not has_quant_mapper and qcfg is None and not is_draft:
                weights = cand._make_weights_transform()(weights)
        return weights

    _utq_get_all_weights._utq_overlay_hooked = True  # type: ignore[attr-defined]
    return DefaultModelLoader, orig_get_all_weights, _utq_get_all_weights


def _install_utq_overlay_loader_hook(utq_config_cls: type) -> None:
    """Inject overlay `base_weights/` shards at the top of `DefaultModelLoader.get_all_weights`."""
    plan = _prepare_utq_overlay_loader_hook(utq_config_cls)
    if plan is not None:
        loader_cls, _orig_get_all, wrapped_get_all = plan
        loader_cls.get_all_weights = wrapped_get_all  # type: ignore[method-assign]


def _restore_class_attr(cls: type, attr: str, orig: Any, in_dict: bool) -> None:
    """Restore `cls.<attr>` back to its pre-mutation binding (or remove shadowed attr)."""
    if getattr(cls, attr, None) is orig and (attr in cls.__dict__) == in_dict:
        return
    if in_dict:
        setattr(cls, attr, orig)
    elif attr in cls.__dict__:
        delattr(cls, attr)


def _ensure_utq_runtime_hooks(utq_config_cls: type, config: Any = None) -> None:
    """Idempotently and transactionally install deferred vLLM runtime hooks once `UTQConfig` is constructed."""
    with _HOOK_LOCK:
        qwen4_patches: list[tuple[type, str, Any, Any]] = []
        if config is not None and (
            (getattr(config, "use_int8_hc", False) and any(map(is_hc_key, config.int8_gs64_tensors)))
            or config.ple_embedding_dtype in ("nf4_gs64", "int8_gs64")
        ):
            from .qwen4_aux import prepare_qwen4_hooks

            qwen4_patches = prepare_qwen4_hooks(config)
        embed_plan = _prepare_utq_embedding_hook(utq_config_cls)
        lm_head_plan = _prepare_utq_lm_head_hook(utq_config_cls)
        overlay_plan = _prepare_utq_overlay_loader_hook(utq_config_cls)
        needs_raw_loader = bool(
            config is not None
            and (getattr(config, "nf4_mtp_gs64_tensors", ()) or getattr(config, "int8_promoted_tensors", ()))
        )
        if needs_raw_loader and overlay_plan is None:
            from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

            if not getattr(DefaultModelLoader.get_all_weights, "_utq_overlay_hooked", False):
                raise RuntimeError("Auxiliary weight promotion requires DefaultModelLoader.get_all_weights hook")
        all_patches: list[tuple[type, str, Any, bool, Any]] = [
            (cls, attr, orig, attr in cls.__dict__, repl) for cls, attr, orig, repl in qwen4_patches
        ]
        if embed_plan is not None:
            all_patches.append((embed_plan[0], "__init__", embed_plan[1], "__init__" in embed_plan[0].__dict__, embed_plan[2]))
        if lm_head_plan is not None:
            all_patches.append((lm_head_plan[0], "__init__", lm_head_plan[1], "__init__" in lm_head_plan[0].__dict__, lm_head_plan[2]))
        if overlay_plan is not None:
            all_patches.append((overlay_plan[0], "get_all_weights", overlay_plan[1], "get_all_weights" in overlay_plan[0].__dict__, overlay_plan[2]))
        try:
            for cls, attr, _orig, _in_dict, repl in all_patches:
                setattr(cls, attr, repl)
        except Exception:
            for cls, attr, orig, in_dict, _repl in reversed(all_patches):
                _restore_class_attr(cls, attr, orig, in_dict)
            raise


_install_all_hooks = _ensure_utq_runtime_hooks


def _probe_vllm_plugin_api() -> dict[str, Any]:
    """Probe all required vLLM plugin classes and registry APIs before mutating any global state."""
    try:
        me_quant = importlib.import_module("vllm.model_executor.layers.quantization")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "utq.vllm requires vLLM. Install with: pip install vllm utq",
            name=exc.name or "vllm",
        ) from exc

    reg_fn = getattr(me_quant, "register_quantization_config", None)
    if not callable(reg_fn):
        raise ImportError("vLLM missing required callable register_quantization_config")

    base_cfg_mod = importlib.import_module("vllm.model_executor.layers.quantization.base_config")
    vllm_quant_base = getattr(base_cfg_mod, "QuantizationConfig", None)
    vllm_quant_method_base = getattr(base_cfg_mod, "QuantizeMethodBase", None)
    if not isinstance(vllm_quant_base, type) or not isinstance(vllm_quant_method_base, type):
        raise ImportError("vLLM missing required QuantizationConfig / QuantizeMethodBase classes")

    linear_mod = importlib.import_module("vllm.model_executor.layers.linear")
    vllm_linear_base = getattr(linear_mod, "LinearMethodBase", None)
    if not isinstance(vllm_linear_base, type):
        raise ImportError("vLLM missing required LinearMethodBase class in vllm.model_executor.layers.linear")

    _, vllm_moe_base_cls, _ = _import_vllm_fused_moe_types()
    return {
        "register_quantization_config": reg_fn,
        "quant_methods": getattr(me_quant, "QUANTIZATION_METHODS", None),
        "custom_map": getattr(me_quant, "_CUSTOMIZED_METHOD_TO_QUANT_CONFIG", None),
        "get_quantization_config": getattr(me_quant, "get_quantization_config", None),
        "vllm_quant_base": vllm_quant_base,
        "vllm_quant_method_base": vllm_quant_method_base,
        "vllm_linear_base": vllm_linear_base,
        "vllm_moe_base_cls": vllm_moe_base_cls,
    }


def _build_classes_unlocked(
    pkg: Any,
    *,
    vllm_linear_base: type,
    vllm_quant_base: type,
    vllm_quant_method_base: type,
    vllm_moe_base_cls: Any,
    has_vllm_bases: bool,
) -> tuple[type, type, type, type]:
    has_vllm_moe_base = isinstance(vllm_moe_base_cls, type)
    vllm_moe_base = vllm_moe_base_cls if has_vllm_moe_base else object
    int8_cls = _make_int8_method(vllm_linear_base)
    linear_cls, emb_cls = _make_vllm_method_classes(vllm_linear_base, vllm_quant_method_base)
    moe_cls = _make_vllm_moe_method_class(vllm_moe_base, has_vllm_moe_base=has_vllm_moe_base)
    cfg_cls = _make_vllm_config_class(
        vllm_quant_base,
        has_vllm_bases=has_vllm_bases,
        linear_cls=linear_cls,
        embedding_cls=emb_cls,
        moe_cls=moe_cls,
        install_hooks=_ensure_utq_runtime_hooks,
    )
    for name, cls in (
        ("UTQLinearMethod", linear_cls),
        ("UTQInt8LinearMethod", int8_cls),
        ("UTQEmbeddingMethod", emb_cls),
        ("UTQMoEMethod", moe_cls),
        ("UTQConfig", cfg_cls),
    ):
        cls.__module__ = "utq.vllm"
        cls.__qualname__ = name
        pkg.__dict__[name] = cls
    pkg._CLASSES_BUILT = True
    return cfg_cls, linear_cls, emb_cls, moe_cls


def _build_plugin_classes() -> tuple[type, type, type, type]:
    """Lazily construct & bind picklable `UTQConfig`, `UTQLinearMethod`, `UTQEmbeddingMethod`, and `UTQMoEMethod`."""
    pkg = _pkg()
    with pkg._REGISTER_LOCK:
        if pkg._CLASSES_BUILT:
            return (
                pkg.__dict__["UTQConfig"],
                pkg.__dict__["UTQLinearMethod"],
                pkg.__dict__["UTQEmbeddingMethod"],
                pkg.__dict__["UTQMoEMethod"],
            )
        try:
            linear_mod = importlib.import_module("vllm.model_executor.layers.linear")
            base_cfg_mod = importlib.import_module("vllm.model_executor.layers.quantization.base_config")
            vllm_linear_base = getattr(linear_mod, "LinearMethodBase", None)
            vllm_quant_base = getattr(base_cfg_mod, "QuantizationConfig", None)
            vllm_quant_method_base = getattr(base_cfg_mod, "QuantizeMethodBase", None)
            has_vllm_bases = all(
                isinstance(c, type) for c in (vllm_linear_base, vllm_quant_base, vllm_quant_method_base)
            )
            if not has_vllm_bases:
                vllm_linear_base = object
                vllm_quant_base = object
                vllm_quant_method_base = object
        except ImportError:
            vllm_linear_base = object
            vllm_quant_base = object
            vllm_quant_method_base = object
            has_vllm_bases = False

        _, vllm_moe_base_cls, _ = _import_vllm_fused_moe_types()
        return _build_classes_unlocked(
            pkg,
            vllm_linear_base=vllm_linear_base,
            vllm_quant_base=vllm_quant_base,
            vllm_quant_method_base=vllm_quant_method_base,
            vllm_moe_base_cls=vllm_moe_base_cls,
            has_vllm_bases=has_vllm_bases,
        )


def _is_utq_registered(pkg: Any, utq_config_cls: type, custom_map: Any, get_qcfg: Any) -> bool:
    if isinstance(custom_map, dict):
        return custom_map.get("utq") is utq_config_cls
    if callable(get_qcfg):
        try:
            return get_qcfg("utq") is utq_config_cls
        except Exception:
            return False
    return bool(pkg._REGISTERED)


def register() -> type:
    """Strictly and transactionally register the `utq` quantization config with vLLM (defers global hooks)."""
    pkg = _pkg()
    api = _probe_vllm_plugin_api()
    reg_fn = api["register_quantization_config"]
    quant_methods = api["quant_methods"]
    custom_map = api["custom_map"]
    get_qcfg = api["get_quantization_config"]
    vllm_quant_base = api["vllm_quant_base"]
    vllm_linear_base = api["vllm_linear_base"]

    with pkg._REGISTER_LOCK:
        prev_classes_built = bool(pkg._CLASSES_BUILT)
        prev_registered = bool(pkg._REGISTERED)
        prev_pkg_attrs = {n: pkg.__dict__[n] for n in _PLUGIN_CLASS_NAMES if n in pkg.__dict__}
        prev_quant_methods_list = list(quant_methods) if isinstance(quant_methods, list) else None
        prev_quant_methods_set = set(quant_methods) if isinstance(quant_methods, set) else None
        prev_custom_map = dict(custom_map) if isinstance(custom_map, dict) else None

        try:
            can_reuse = (
                prev_classes_built
                and "UTQConfig" in pkg.__dict__
                and "UTQLinearMethod" in pkg.__dict__
                and issubclass(pkg.__dict__["UTQConfig"], vllm_quant_base)
                and issubclass(pkg.__dict__["UTQLinearMethod"], vllm_linear_base)
            )
            if can_reuse:
                utq_config_cls = pkg.__dict__["UTQConfig"]
            else:
                utq_config_cls, _, _, _ = _build_classes_unlocked(
                    pkg,
                    vllm_linear_base=vllm_linear_base,
                    vllm_quant_base=vllm_quant_base,
                    vllm_quant_method_base=api["vllm_quant_method_base"],
                    vllm_moe_base_cls=api["vllm_moe_base_cls"],
                    has_vllm_bases=True,
                )

            if not _is_utq_registered(pkg, utq_config_cls, custom_map, get_qcfg):
                reg_fn("utq")(utq_config_cls)
            if isinstance(quant_methods, list) and "utq" not in quant_methods:
                quant_methods.append("utq")
            elif isinstance(quant_methods, set) and "utq" not in quant_methods:
                quant_methods.add("utq")
            pkg._REGISTERED = True
            return utq_config_cls
        except Exception:
            if prev_quant_methods_list is not None and list(quant_methods) != prev_quant_methods_list:
                quant_methods[:] = prev_quant_methods_list
            if prev_quant_methods_set is not None and set(quant_methods) != prev_quant_methods_set:
                quant_methods.clear()
                quant_methods.update(prev_quant_methods_set)
            if prev_custom_map is not None and isinstance(custom_map, dict):
                for k in list(custom_map.keys()):
                    if k not in prev_custom_map:
                        custom_map.pop(k, None)
                for k, v in prev_custom_map.items():
                    if k not in custom_map or custom_map[k] is not v:
                        custom_map[k] = v
            pkg._REGISTERED = prev_registered
            pkg._CLASSES_BUILT = prev_classes_built
            for n in _PLUGIN_CLASS_NAMES:
                if n in prev_pkg_attrs:
                    pkg.__dict__[n] = prev_pkg_attrs[n]
                else:
                    pkg.__dict__.pop(n, None)
            raise


def register_plugin() -> type | None:
    """Fail-safe `vllm.general_plugins` entry point; never raises into non-UTQ vLLM startup."""
    try:
        return register()
    except Exception as exc:
        _LOGGER.warning("UTQ vLLM plugin auto-registration skipped (%s: %s)", type(exc).__name__, exc)
        return None
