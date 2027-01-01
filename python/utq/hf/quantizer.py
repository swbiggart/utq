# SPDX-License-Identifier: Apache-2.0
"""`UTQHfQuantizer` implementation and `transformers` auto-quantizer registration hooks."""
from __future__ import annotations

import pathlib
import threading
from typing import Any

from .._core.cuda_binders import bind_tied_lm_head, swap_hf_moe_modules
from .._core.model_specs import is_visual_key
from .._core.paths import require_safe_rel_path
from ..pack import UTQ_FEATURE_INT8_GS64, UTQ_FEATURE_INT8_PLE_GS64, UTQ_FEATURE_NF4_MTP_GS64, UTQ_FEATURE_NF4_PLE_GS64
from .config import _make_config_class, _resolve_transformers_bases
from .helpers import (
    _UTQ_PACKED_SUFFIXES,
    MIN_TRANSFORMERS_MAJOR,
    UTQ_QUANT_METHOD,
    _config_tie_word_embeddings,
    _derive_activation_spec,
    _ignore_loaded_utq_unexpected_keys,
    _prune_instance_tied_keys,
    _require_transformers_v5,
    _resolve_checkpoint_dir_for_model,
    _resolve_single_cuda_device_from_map,
    _should_skip_module,
    validate_utq_checkpoint_dir,
)
from .model_paths import (
    _check_attention_projection,
    _has_visual_submodule,
    _mapped_name,
    _passthrough_keys,
    _resolve_skeleton_submodule,
    _skeleton_path_candidates,
    _validate_aliased_passthrough,
)

_QUANTIZER_UNSUPPORTED_AUX_FEATURES: frozenset[str] = frozenset({
    UTQ_FEATURE_INT8_GS64,
    UTQ_FEATURE_INT8_PLE_GS64,
    UTQ_FEATURE_NF4_PLE_GS64,
    UTQ_FEATURE_NF4_MTP_GS64,
})

_BUILD_LOCK = threading.Lock()
_BUILT_BASES: tuple[type, type] | None = None
_BUILT_CLASSES: tuple[type, type] | None = None


def _make_quantizer_class(quant_base: type, has_transformers: bool) -> type:
    class UTQHfQuantizer(quant_base):  # type: ignore[misc,valid-type]
        """Hugging Face `HfQuantizer` (`transformers >= 5.0`) for native CUDA `utq.v1` checkpoints."""

        requires_calibration = True

        def __init__(self, quantization_config: Any, **kwargs: Any) -> None:
            super().__init__(quantization_config, **kwargs)
            self._model_dir: pathlib.Path | None = None
            self._utq_config: dict[str, Any] | None = None
            self._cuda_runtime: Any = None
            self._target_device: Any = None
            self._target_dtype: Any = None
            self._device_map: Any = None
            self._strip_lm_prefix: bool = False
            self._is_text_only_model: bool = False
            self._loaded_prefixes: set[str] = set()
            self._expected_prefixes: set[str] = set()
            self._replaced_modules: set[str] = set()

        def validate_environment(self, *args: Any, **kwargs: Any) -> None:
            del args
            try:
                import transformers as _tf
            except ImportError as exc:
                raise ImportError(
                    f"UTQ Hugging Face quantizer requires `transformers>={MIN_TRANSFORMERS_MAJOR}.0.0`; "
                    'install via `pip install "utq[hf]"`.'
                ) from exc
            _require_transformers_v5(_tf)
            try:
                import torch
            except ImportError as exc:
                raise ImportError(
                    'UTQ Hugging Face quantizer requires PyTorch with CUDA; install via `pip install "utq[hf]"`.'
                ) from exc
            self.quantization_config.validate_for_load()
            bad_feats = sorted(
                set(getattr(self.quantization_config, "required_features", ()) or ())
                & _QUANTIZER_UNSUPPORTED_AUX_FEATURES
            )
            if bad_feats:
                raise NotImplementedError(
                    f"UTQHfQuantizer (`utq.hf.register()`) does not decode auxiliary passthrough features "
                    f"{bad_feats}; load this checkpoint with `utq.hf.load(...)` instead."
                )
            _resolve_single_cuda_device_from_map(kwargs.get("device_map"), torch)

        def update_dtype(self, dtype: Any) -> Any:
            import torch

            if dtype is None:
                dtype = torch.bfloat16
            self._target_dtype = dtype
            return dtype

        def update_device_map(self, device_map: Any) -> Any:
            import torch

            dev = _resolve_single_cuda_device_from_map(device_map, torch)
            if device_map is None:
                device_map = {"": f"cuda:{int(dev.index if dev.index is not None else torch.cuda.current_device())}"}
            self._device_map = device_map
            self._target_device = dev
            return device_map

        def _is_utq_packed_param(self, param_name: str) -> bool:
            if not param_name.endswith(_UTQ_PACKED_SUFFIXES):
                return False
            if param_name.endswith(".scales"):
                utq_cfg = getattr(self, "_utq_config", None)
                if isinstance(utq_cfg, dict) and isinstance(utq_cfg.get("tensors"), dict):
                    tensors = utq_cfg["tensors"]
                    pfx = param_name[: -len(".scales")]
                    return pfx in self._loaded_prefixes or any(
                        candidate in tensors for candidate in _skeleton_path_candidates(pfx, self._strip_lm_prefix)
                    )
            return True

        def param_element_size(self, model: Any, param_name: str, param: Any) -> float:
            del model
            return 0.5 if self._is_utq_packed_param(param_name) else float(param.element_size())

        def param_needs_quantization(self, model: Any, param_name: str, **kwargs: Any) -> bool:
            del model, kwargs
            return self._is_utq_packed_param(param_name)

        def _process_model_before_weight_loading(self, model: Any, **kwargs: Any) -> Any:
            import importlib
            import torch
            import torch.nn as nn

            hf_mod = importlib.import_module("utq.hf")

            utq_emb_cls = hf_mod.UTQEmbedding
            utq_lin_cls = hf_mod.UTQLinear
            utq_moe_cls = hf_mod.UTQMoE
            cuda_rt_cls = hf_mod.UtqCudaRuntime
            get_sub = hf_mod._get_submodule
            set_sub = hf_mod._set_submodule
            group_moe = hf_mod._group_moe_triplets
            parse_moe_idx = hf_mod._parse_unique_moe_layer_indices
            patch_ml = getattr(hf_mod, "_patch_modulelist_moe_parent", None)

            qcfg = self.quantization_config
            qcfg.validate_for_load()
            dev = _resolve_single_cuda_device_from_map(kwargs.get("device_map", self._device_map), torch)
            dev_id = dev.index if dev.index is not None else int(torch.cuda.current_device())

            mdir = _resolve_checkpoint_dir_for_model(qcfg, model, checkpoint_files=kwargs.get("checkpoint_files"))
            ver, utq_cfg = validate_utq_checkpoint_dir(
                mdir, strict_align=qcfg.strict_align, verify_hashes=qcfg.verify_hashes
            )
            bad_feats = sorted(
                (set(utq_cfg.get("required_features") or ()) | set(getattr(qcfg, "required_features", ()) or ()))
                & _QUANTIZER_UNSUPPORTED_AUX_FEATURES
            )
            if bad_feats:
                raise NotImplementedError(
                    f"UTQHfQuantizer (`utq.hf.register()`) does not decode auxiliary passthrough features "
                    f"{bad_feats}; load {mdir} with `utq.hf.load(...)` instead."
                )
            self._model_dir, self._utq_config = mdir, utq_cfg
            self._loaded_prefixes, self._expected_prefixes, self._replaced_modules = set(), set(), set()

            tensors_cfg: dict[str, dict[str, Any]] = utq_cfg["tensors"]
            moe_groups, non_moe_entries = group_moe(tensors_cfg)

            req_dtype = kwargs.get("dtype", self._target_dtype)
            if req_dtype is None:
                req_dtype = getattr(getattr(model, "config", None), "dtype", None) or getattr(
                    getattr(model, "config", None), "torch_dtype", None
                )
            out_dtype = req_dtype if isinstance(req_dtype, torch.dtype) else torch.bfloat16
            self._target_device, self._target_dtype = dev, out_dtype

            is_text_only_model = not _has_visual_submodule(model)
            strip_lm_prefix = (
                any(k.startswith("model.language_model.") for k in tensors_cfg)
                and get_sub(model, "model.language_model") is None
                and get_sub(model, "model") is not None
            )
            self._strip_lm_prefix, self._is_text_only_model = strip_lm_prefix, is_text_only_model

            def _map_name(name: str) -> str:
                return _mapped_name(model, name, strip_lm_prefix)

            try:
                cuda_rt = cuda_rt_cls(
                    device_id=dev_id, so_path=qcfg.runtime_lib, auto_build=qcfg.auto_build_cuda
                )
            except Exception as exc:
                raise RuntimeError(
                    f"UTQHfQuantizer requires native CUDA runtime (`libutq_cuda_runtime.so`), "
                    f"which failed to initialize on cuda:{dev_id}: {exc}. "
                    "Use `utq.hf.load(..., materialize=True)` for non-CUDA / materialized loading."
                ) from exc
            self._cuda_runtime = cuda_rt

            skip_list = qcfg.modules_to_not_convert
            tied_embed_entry: tuple[str, dict[str, Any]] | None = None
            aliases: dict[str, str] = {}
            loaded_key_prefixes: set[str] = set()
            extra_utq_keys: set[str] = set()

            def _record_keys(raw_pfx: str, mapped_pfx: str, info: dict[str, Any]) -> None:
                loaded_key_prefixes.add(raw_pfx)
                if mapped_pfx:
                    loaded_key_prefixes.add(mapped_pfx)
                su_alias = info.get("signs_alias")
                if isinstance(su_alias, str) and su_alias.strip():
                    al = su_alias.strip()
                    extra_utq_keys.add(al)
                    mapped_al = _map_name(al)
                    if mapped_al:
                        extra_utq_keys.add(mapped_al)

            # 1. Replace quantized dense & embedding modules directly on CUDA
            for pfx, tinfo in non_moe_entries:
                resolved = _resolve_skeleton_submodule(model, pfx, strip_lm_prefix, is_moe=False)
                mod_path, target_mod = resolved if resolved is not None else (_map_name(pfx), None)
                if _should_skip_module(mod_path, pfx, skip_list):
                    continue
                if target_mod is None:
                    if is_text_only_model and is_visual_key(pfx):
                        continue
                    raise KeyError(f"UTQ tensor {pfx!r} (mapped to {mod_path!r}) not found in model skeleton")

                _check_attention_projection(model, mod_path, target_mod)
                if mod_path != pfx:
                    aliases[pfx] = mod_path
                self._expected_prefixes.add(pfx)
                shard_p = require_safe_rel_path(mdir, str(tinfo["shard"]), "hf quantizer shard")
                kind, cid, rx2 = str(tinfo["kind"]), int(tinfo["codebook_id"]), int(tinfo["bpw_x2"])
                orig_sh = tinfo.get("orig_shape")

                if kind == "embedding":
                    if not cuda_rt.has_embed_lookup_api:
                        raise RuntimeError(
                            f"UTQHfQuantizer requires `utq_cuda_embed_lookup_bf16` in `libutq_cuda_runtime.so` "
                            f"to load compressed embedding {pfx!r} without materialization; rebuild the CUDA "
                            "runtime or use `utq.hf.load(...)`."
                        )
                    emb_mod = utq_emb_cls.from_cuda_shard(
                        cuda_rt, shard_p, pfx, rate_x2=rx2, cb_id=cid, orig_shape=orig_sh,
                        padding_idx=getattr(target_mod, "padding_idx", None), dtype=out_dtype,
                        capture_safe=qcfg.capture_safe_embeddings,
                    )
                    if hasattr(target_mod, "num_embeddings") and hasattr(target_mod, "embedding_dim") and (
                        int(target_mod.num_embeddings) != emb_mod.num_embeddings
                        or int(target_mod.embedding_dim) != emb_mod.embedding_dim
                    ):
                        raise ValueError(
                            f"UTQ embedding {pfx!r} shape {(emb_mod.num_embeddings, emb_mod.embedding_dim)} != "
                            f"model {(int(target_mod.num_embeddings), int(target_mod.embedding_dim))}"
                        )
                    if type(target_mod) is not nn.Embedding:
                        from .embedding import attach_embedding_post_transform

                        attach_embedding_post_transform(emb_mod, target_mod)
                    set_sub(model, mod_path, emb_mod)
                    self._loaded_prefixes.add(pfx)
                    self._replaced_modules.add(mod_path)
                    _record_keys(pfx, mod_path, tinfo)
                    if tinfo.get("tied_weights") is True or _config_tie_word_embeddings(getattr(model, "config", None)):
                        tied_embed_entry = (pfx, tinfo)
                elif kind == "dense":
                    if isinstance(target_mod, nn.Embedding):
                        raise ValueError(f"UTQ dense tensor {pfx!r} cannot replace an nn.Embedding module")
                    has_bias = getattr(target_mod, "bias", None) is not None
                    lin_mod = utq_lin_cls.from_cuda_shard(
                        cuda_rt, shard_p, pfx, rate_x2=rx2, cb_id=cid, orig_shape=orig_sh,
                        bias=None, prefill_threshold=qcfg.prefill_threshold,
                    )
                    if hasattr(target_mod, "in_features") and hasattr(target_mod, "out_features") and (
                        int(target_mod.in_features) != lin_mod.in_features
                        or int(target_mod.out_features) != lin_mod.out_features
                    ):
                        raise ValueError(
                            f"UTQ linear {pfx!r} shape {(lin_mod.out_features, lin_mod.in_features)} != "
                            f"model {(int(target_mod.out_features), int(target_mod.in_features))}"
                        )
                    if has_bias:
                        lin_mod.bias = nn.Parameter(
                            torch.empty((lin_mod.out_features,), dtype=out_dtype, device="meta"),
                            requires_grad=False,
                        )
                    set_sub(model, mod_path, lin_mod)
                    self._loaded_prefixes.add(pfx)
                    self._replaced_modules.add(mod_path)
                    _record_keys(pfx, mod_path, tinfo)
                else:
                    raise ValueError(
                        f"UTQ tensor {pfx!r} has unsupported kind={kind!r} (expected 'dense', 'moe', or 'embedding')."
                    )

            # 2. Replace stacked AND ModuleList MoE experts modules via shared core
            if moe_groups:
                moe_layer_indices = parse_moe_idx(moe_groups)

                def _on_moe_replaced(epfx: str, mpath: str, grp: dict[str, tuple[str, dict[str, Any]]]) -> None:
                    if mpath != epfx:
                        aliases[epfx] = mpath
                    for sub_pfx, sub_info in grp.values():
                        self._expected_prefixes.add(sub_pfx)
                        self._loaded_prefixes.add(sub_pfx)
                        _record_keys(sub_pfx, _map_name(sub_pfx), sub_info)
                    self._replaced_modules.add(mpath)

                swap_hf_moe_modules(
                    model, mdir, cuda_rt, moe_groups, moe_layer_indices,
                    map_name=_map_name, get_submodule=get_sub, set_submodule=set_sub,
                    moe_cls=utq_moe_cls,
                    resolve_activation_fn=lambda _p, ginfo: _derive_activation_spec(qcfg, model, utq_cfg, ginfo),
                    resolve_target_fn=lambda m, p: _resolve_skeleton_submodule(m, p, strip_lm_prefix, is_moe=True),
                    patch_modulelist_fn=patch_ml,
                    hf_cfg=getattr(model, "config", None),
                    should_skip_fn=lambda mp, ep: _should_skip_module(mp, ep, skip_list),
                    prefill_threshold=qcfg.prefill_threshold,
                    on_replaced=_on_moe_replaced,
                )

            if aliases:
                passthrough_set = _passthrough_keys(mdir, utq_cfg)
                _validate_aliased_passthrough(model, aliases, passthrough_set, is_text_only_model=is_text_only_model)
            else:
                passthrough_set = set(utq_cfg.get("passthrough_tensors") or ())

            # 3. Tie `lm_head` directly to `embed_tokens`'s CUDA handle when word embeddings are tied
            if (
                tied_embed_entry is not None
                and "lm_head" not in tensors_cfg
                and "lm_head.weight" not in passthrough_set
                and "lm_head" not in self._replaced_modules
                and not _should_skip_module("lm_head", "lm_head", skip_list)
            ):
                if bind_tied_lm_head(
                    model, mdir, tied_embed_entry, cuda_rt=cuda_rt, map_name=_map_name,
                    get_submodule=get_sub, set_submodule=set_sub, linear_cls=utq_lin_cls,
                    embed_cls=utq_emb_cls, prefill_threshold=qcfg.prefill_threshold,
                ):
                    self._replaced_modules.add("lm_head")

            _prune_instance_tied_keys(model, self._replaced_modules)
            _ignore_loaded_utq_unexpected_keys(model, loaded_key_prefixes, extra_utq_keys)
            model._utq_cuda_runtime = cuda_rt
            model._utq_config = utq_cfg
            model._utq_model_dir = str(mdir)
            model._utq_packaging_mode = str(ver["packaging_mode"])
            return model

        def _process_model_after_weight_loading(self, model: Any, **kwargs: Any) -> Any:
            del kwargs
            import torch

            from .. import hf as hf_mod

            dev = self._target_device if self._target_device is not None else torch.device("cuda", int(torch.cuda.current_device()))
            if any(b.device.type == "meta" for _, b in model.named_buffers()):
                hf_mod._materialize_meta_buffers(model, dev)

            remaining_meta = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
                n for n, b in model.named_buffers() if b.device.type == "meta"
            ]
            if remaining_meta:
                raise RuntimeError(
                    f"Incomplete UTQ model load from {self._model_dir}: "
                    f"{len(remaining_meta)} uninitialized meta tensor(s), first 5: {remaining_meta[:5]}"
                )
            missing_utq = sorted(self._expected_prefixes - self._loaded_prefixes)
            if missing_utq:
                raise RuntimeError(
                    f"Incomplete UTQ model load from {self._model_dir}: "
                    f"{len(missing_utq)} expected UTQ tensor(s) were not loaded (first 5: {missing_utq[:5]})"
                )
            model._utq_cuda_runtime = self._cuda_runtime
            model._utq_config = self._utq_config
            if self._model_dir is not None:
                model._utq_model_dir = str(self._model_dir)
            return model

        def _dequantize(self, model: Any, dtype: Any = None) -> Any:
            del model, dtype
            raise NotImplementedError(
                "UTQHfQuantizer uses native CUDA zero-materialization loading; "
                "use `utq.hf.load(..., materialize=True)` to materialize dense weights."
            )

        @property
        def is_trainable(self) -> bool:
            return False

        @property
        def is_compileable(self) -> bool:
            return False

        def is_serializable(self) -> bool:
            return False

    UTQHfQuantizer.__module__ = "utq.hf"
    UTQHfQuantizer.__qualname__ = "UTQHfQuantizer"
    UTQHfQuantizer._utq_transformers_bound = has_transformers
    return UTQHfQuantizer


def _build_hf_classes() -> tuple[type, type]:
    global _BUILT_BASES, _BUILT_CLASSES
    cfg_base, quant_base, has_transformers = _resolve_transformers_bases()
    cur_bases = (cfg_base, quant_base)
    with _BUILD_LOCK:
        if _BUILT_CLASSES is not None and _BUILT_BASES == cur_bases:
            return _BUILT_CLASSES
        cfg_cls = _make_config_class(cfg_base, has_transformers)
        quant_cls = _make_quantizer_class(quant_base, has_transformers)
        _BUILT_BASES = cur_bases
        _BUILT_CLASSES = (cfg_cls, quant_cls)
        return _BUILT_CLASSES


def register_transformers_quantizer() -> tuple[type, type]:
    """Idempotently register `"utq"` into Hugging Face `transformers >= 5.0` `AutoHfQuantizer` mappings."""
    try:
        import transformers as _tf
        from transformers.quantizers import auto as auto_mod
        from transformers.quantizers.auto import AUTO_QUANTIZATION_CONFIG_MAPPING, AUTO_QUANTIZER_MAPPING
    except ImportError as exc:
        raise ImportError(
            f"UTQ Hugging Face AutoHfQuantizer plugin requires `transformers>={MIN_TRANSFORMERS_MAJOR}.0.0` "
            '(install via `pip install "utq[hf]"`).'
        ) from exc

    _require_transformers_v5(_tf)
    cfg_cls, quant_cls = _build_hf_classes()
    with _BUILD_LOCK:
        if AUTO_QUANTIZATION_CONFIG_MAPPING.get(UTQ_QUANT_METHOD) is not cfg_cls:
            reg_cfg = getattr(auto_mod, "register_quantization_config", None)
            if callable(reg_cfg) and UTQ_QUANT_METHOD not in AUTO_QUANTIZATION_CONFIG_MAPPING:
                reg_cfg(UTQ_QUANT_METHOD)(cfg_cls)
            else:
                AUTO_QUANTIZATION_CONFIG_MAPPING[UTQ_QUANT_METHOD] = cfg_cls
        if AUTO_QUANTIZER_MAPPING.get(UTQ_QUANT_METHOD) is not quant_cls:
            reg_q = getattr(auto_mod, "register_quantizer", None)
            if callable(reg_q) and UTQ_QUANT_METHOD not in AUTO_QUANTIZER_MAPPING:
                reg_q(UTQ_QUANT_METHOD)(quant_cls)
            else:
                AUTO_QUANTIZER_MAPPING[UTQ_QUANT_METHOD] = quant_cls
        loading_types = getattr(auto_mod, "LOADING_ATTRIBUTES_CONFIG_TYPES", None)
        if isinstance(loading_types, tuple) and cfg_cls not in loading_types:
            auto_mod.LOADING_ATTRIBUTES_CONFIG_TYPES = loading_types + (cfg_cls,)
    return cfg_cls, quant_cls


def unregister_transformers_quantizer() -> bool:
    """Remove `"utq"` from Hugging Face `transformers` auto mappings (useful for test isolation)."""
    try:
        from transformers.quantizers import auto as auto_mod
        from transformers.quantizers.auto import AUTO_QUANTIZATION_CONFIG_MAPPING, AUTO_QUANTIZER_MAPPING
    except ImportError:
        return False

    removed = False
    with _BUILD_LOCK:
        if UTQ_QUANT_METHOD in AUTO_QUANTIZATION_CONFIG_MAPPING:
            AUTO_QUANTIZATION_CONFIG_MAPPING.pop(UTQ_QUANT_METHOD, None)
            removed = True
        if UTQ_QUANT_METHOD in AUTO_QUANTIZER_MAPPING:
            AUTO_QUANTIZER_MAPPING.pop(UTQ_QUANT_METHOD, None)
            removed = True
        loading_types = getattr(auto_mod, "LOADING_ATTRIBUTES_CONFIG_TYPES", None)
        if isinstance(loading_types, tuple) and _BUILT_CLASSES is not None:
            cfg_cls = _BUILT_CLASSES[0]
            if cfg_cls in loading_types:
                auto_mod.LOADING_ATTRIBUTES_CONFIG_TYPES = tuple(t for t in loading_types if t is not cfg_cls)
    return removed


register = register_transformers_quantizer
