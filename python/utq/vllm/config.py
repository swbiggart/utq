# SPDX-License-Identifier: Apache-2.0
"""Picklable vLLM `UTQConfig` class builder for `utq.v1` complete and overlay checkpoints."""
from __future__ import annotations

import json
import logging
import pathlib
import sys
from typing import Any, Callable, Iterable

from .._core.cuda_ops import (
    default_moe_prefill_mode,
    default_moe_prefill_threshold,
    default_prefill_threshold,
)
from .._core.env import env_base_model_dir
from .._core.model_specs import (
    detect_moe_activation,
    is_mtp_key,
    is_replaced_by_utq,
    is_utq_packed_tensor,
    is_visual_key,
    read_config_tie_word_embeddings,
)
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR, POLICY_VLLM, open_overlay_base, reject_untrusted_config_keys
from .._core.paths import require_safe_rel_path
from ..pack import UTQ_MAX_READER_VERSION, UTQ_MIN_READER_VERSION, verify_utq_dir
from .aux_quant import aux_weights, configure_aux, matches_int8
from .compat import (
    _BASE_QUANT_FORWARD_ATTRS,
    _UTQLoadState,
    _enforce_ep1,
    _enforce_tp1,
    _has_non_moe_utq_tensors,
    _import_vllm_fused_moe_types,
    _load_overlay_base_config_meta,
    _make_unquantized_moe_method,
    _resolve_vllm_base_quant_method,
)
from .replay import configure as configure_replay
from .resolve import (
    _UTQ_SKIP_SUFFIXES,
    _canonical_weight_variants,
    _claim_utq_prefixes,
    _find_in_tensors,
    _materialize_embedding_chunked,
    _prefix_candidates,
    _resolve_utq_embed_entry,
    _should_use_native_utq_embedding,
    _validate_moe_tp_alignment,
    _validate_moe_triplets,
    _verify_passthrough_completeness_impl,
    resolve_checkpoint_dir,
    resolve_utq_linear_specs,
    resolve_utq_moe_triplet,
)

_LOGGER = logging.getLogger("utq.vllm")


def _pkg() -> Any:
    return sys.modules["utq.vllm"]


def _make_vllm_config_class(
    vllm_quant_base: type,
    *,
    has_vllm_bases: bool,
    linear_cls: type,
    embedding_cls: type,
    moe_cls: type,
    install_hooks: Callable[..., None],
) -> type:
    """Construct the picklable `UTQConfig` subclass of vLLM's `QuantizationConfig`."""

    class UTQConfig(vllm_quant_base):  # type: ignore[misc,valid-type]
        """Picklable out-of-tree vLLM `QuantizationConfig` for `utq.v1` complete and overlay checkpoints."""

        def __init__(
            self,
            *,
            aux_config: dict[str, Any] | None = None,
            format_name: str = "utq.v1",
            min_reader_version: int = 1,
            packaging_mode: str = "complete",
            model_dir: str | None = None,
            base_model_dir: str | None = None,
            base_quant_config_dict: dict[str, Any] | None = None,
            base_model_type: str | None = None,
            base_safetensors_files: list[str] | None = None,
            tensors: dict[str, dict[str, Any]] | None = None,
            passthrough_tensors: list[str] | None = None,
            prefill_threshold: int | None = None,
            moe_act_mode: int = 0,
            moe_swiglu_limit: float = 0.0,
            moe_linear_beta: float = 0.0,
            moe_prefill_threshold: int | None = None,
            moe_prefill_mode: int | None = None,
        ) -> None:
            if has_vllm_bases:
                super().__init__()
            else:
                self.packed_modules_mapping = {}
            configure_aux(self, aux_config or {})
            self.format_name = str(format_name)
            self.min_reader_version = int(min_reader_version)
            self.packaging_mode = str(packaging_mode)
            self.model_dir = str(model_dir) if model_dir is not None else None
            self.base_model_dir = str(base_model_dir) if base_model_dir is not None else None
            self._explicit_base_model_dir: str | None = (
                str(base_model_dir).strip() if (base_model_dir is not None and str(base_model_dir).strip()) else None
            )
            self.base_quant_config_dict: dict[str, Any] | None = (
                dict(base_quant_config_dict) if isinstance(base_quant_config_dict, dict) else None
            )
            self.base_model_type: str | None = str(base_model_type) if base_model_type else None
            self.base_safetensors_files: list[str] = (
                [str(p) for p in base_safetensors_files] if base_safetensors_files else []
            )
            self.tensors: dict[str, dict[str, Any]] = dict(tensors) if tensors else {}
            self.passthrough_tensors: list[str] = list(passthrough_tensors) if passthrough_tensors else []
            eff_thr = default_prefill_threshold() if prefill_threshold is None else int(prefill_threshold)
            self.prefill_threshold = max(1, eff_thr)
            self.legacy_prefill_threshold = 4 if prefill_threshold is None else self.prefill_threshold
            self.moe_act_mode = int(moe_act_mode)
            self.moe_swiglu_limit = float(moe_swiglu_limit)
            self.moe_linear_beta = float(moe_linear_beta)
            eff_moe_thr = (
                default_moe_prefill_threshold() if moe_prefill_threshold is None else int(moe_prefill_threshold)
            )
            self.moe_prefill_threshold = max(1, eff_moe_thr)
            eff_moe_mode = default_moe_prefill_mode() if moe_prefill_mode is None else int(moe_prefill_mode)
            if eff_moe_mode not in (1, 2):
                raise ValueError(f"Unsupported moe_prefill_mode={eff_moe_mode} (expected 1 or 2)")
            self.moe_prefill_mode = eff_moe_mode
            self.tie_word_embeddings: bool = False
            self._cfg_tie_word_embeddings: bool | None = None
            self._has_hf_config: bool = False
            self._load_state: _UTQLoadState | None = None
            self._base_quant_config_cache: Any = None
            self._install_runtime_hooks()

        def _install_runtime_hooks(self) -> None:
            needs_aux = bool(getattr(self, "int8_gs64_tensors", ()) or getattr(self, "nf4_mtp_gs64_tensors", ()) or getattr(self, "ple_embedding_dtype", None) == "nf4_gs64")
            try:
                install_hooks(type(self), self)
            except Exception:
                if needs_aux and has_vllm_bases:
                    raise

        def __getstate__(self) -> dict[str, Any]:
            state = dict(self.__dict__)
            state["_load_state"] = None
            state["_base_quant_config_cache"] = None
            return state

        def __setstate__(self, state: dict[str, Any]) -> None:
            self.__dict__.update(state)
            if "_replay_architectures" in state:
                configure_replay(self._replay_architectures, expected=self._fixed_batch)
            self._load_state = None
            self._base_quant_config_cache = None
            self._install_runtime_hooks()

        def __getattr__(self, name: str) -> Any:
            if name in _BASE_QUANT_FORWARD_ATTRS and "base_quant_config_dict" in self.__dict__:
                base_qcfg = self._get_base_quant_config()
                if base_qcfg is not None and hasattr(base_qcfg, name):
                    return getattr(base_qcfg, name)
                qdict = self.__dict__.get("base_quant_config_dict")
                if isinstance(qdict, dict) and name in qdict:
                    return qdict[name]
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

        def _state(self) -> _UTQLoadState:
            if self._load_state is None:
                self._load_state = _UTQLoadState()
            return self._load_state

        def _get_base_quant_config(self, prefix: str = "") -> Any | None:
            qdict = getattr(self, "base_quant_config_dict", None)
            if not isinstance(qdict, dict) or not qdict:
                return None
            base_qcfg = getattr(self, "_base_quant_config_cache", None)
            if base_qcfg is None:
                qmethod = _resolve_vllm_base_quant_method(qdict, getattr(self, "base_model_type", None))
                if not qmethod or qmethod == "utq":
                    return None
                from vllm.model_executor.layers.quantization import get_quantization_config

                base_qcfg = get_quantization_config(qmethod).from_config(dict(qdict))
                self._base_quant_config_cache = base_qcfg
            pmap = getattr(self, "packed_modules_mapping", None)
            if pmap and hasattr(base_qcfg, "packed_modules_mapping"):
                base_qcfg.packed_modules_mapping = pmap
            if (
                prefix.startswith("language_model.")
                and hasattr(base_qcfg, "ignored_layers_match_mode")
                and getattr(base_qcfg, "ignored_layers", None)
            ):
                base_qcfg.ignored_layers_match_mode = "suffix"
            return base_qcfg

        def get_name(self) -> str:
            return "utq"

        @classmethod
        def override_quantization_method(cls, *args: Any, **kwargs: Any) -> str | None:
            user_quant = kwargs.get("user_quant")
            if user_quant is None and len(args) >= 2:
                user_quant = args[1]
            return "utq" if str(user_quant or "").strip().lower() == "utq" else None

        def get_supported_act_dtypes(self) -> list[Any]:
            import torch

            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        @staticmethod
        def get_config_filenames() -> list[str]:
            return ["utq_config.json"]

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> "UTQConfig":
            raw_qmethod = str(config.get("quant_method") or "").strip().lower()
            is_base_passthrough_cfg = (
                bool(raw_qmethod)
                and raw_qmethod != "utq"
                and "format" not in config
                and "schema_version" not in config
                and "tensors" not in config
            )
            if is_base_passthrough_cfg:
                return cls(base_quant_config_dict=dict(config))
            fmt = str(config.get("format") or config.get("schema_version") or "utq.v1")
            if fmt != "utq.v1":
                raise ValueError(f"Unsupported UTQ format={fmt!r} (expected 'utq.v1')")
            min_ver = int(config.get("min_reader_version", 1))
            if min_ver < UTQ_MIN_READER_VERSION or min_ver > UTQ_MAX_READER_VERSION:
                raise ValueError(
                    f"Unsupported UTQ min_reader_version={min_ver} "
                    f"(supported: {UTQ_MIN_READER_VERSION}..{UTQ_MAX_READER_VERSION})"
                )
            pkg_mode = str(config.get("packaging_mode", "complete"))
            if pkg_mode not in ("complete", "overlay"):
                raise ValueError(f"UTQ vLLM plugin supports packaging_mode='complete' or 'overlay', got {pkg_mode!r}.")
            reject_untrusted_config_keys(
                config, ctx="utq_config.json", forbidden=("base_model_dir", "base_dir")
            )
            tensors = config.get("tensors")
            passthrough = config.get("passthrough_tensors")
            raw_thr = config.get("prefill_threshold")
            raw_moe_thr = config.get("moe_prefill_threshold")
            raw_moe_mode = config.get("moe_prefill_mode")
            act_mode, swiglu_limit, linear_beta = detect_moe_activation(utq_cfg=config)
            return cls(
                aux_config=config,
                format_name=fmt,
                min_reader_version=min_ver,
                packaging_mode=pkg_mode,
                tensors=tensors if isinstance(tensors, dict) else None,
                passthrough_tensors=passthrough if isinstance(passthrough, list) else None,
                prefill_threshold=int(raw_thr) if raw_thr is not None else None,
                moe_act_mode=act_mode,
                moe_swiglu_limit=swiglu_limit,
                moe_linear_beta=linear_beta,
                moe_prefill_threshold=int(raw_moe_thr) if raw_moe_thr is not None else None,
                moe_prefill_mode=int(raw_moe_mode) if raw_moe_mode is not None else None,
            )

        def maybe_update_config(self, model_name: str, hf_config: Any = None, revision: str | None = None) -> None:
            mdir = resolve_checkpoint_dir(model_name, revision=revision)
            ver = verify_utq_dir(mdir, strict_utq=True, strict_align=False)
            pkg_mode = str(ver["packaging_mode"])
            if pkg_mode not in ("complete", "overlay"):
                raise ValueError(
                    f"UTQ checkpoint {mdir} has unsupported packaging_mode={pkg_mode!r}; expected 'complete' or 'overlay'."
                )
            utq_cfg_p = require_safe_rel_path(mdir, "utq_config.json", "vllm utq_config")
            utq_cfg = json.loads(utq_cfg_p.read_text(encoding="utf-8"))
            reject_untrusted_config_keys(
                utq_cfg, ctx=f"{mdir}/utq_config.json", forbidden=("base_model_dir", "base_dir")
            )
            tensors_cfg = utq_cfg.get("tensors") or {}
            _validate_moe_triplets(tensors_cfg)

            _, tp_world = _pkg()._get_tp_rank_and_size()
            if _has_non_moe_utq_tensors(tensors_cfg):
                if tp_world > 1:
                    raise NotImplementedError(
                        "UTQ dense/embedding layers support TP=1 only "
                        f"(got tensor_parallel_size={tp_world}); TP > 1 is supported for MoE-only UTQ checkpoints."
                    )
                _enforce_tp1(context="UTQConfig.maybe_update_config")
            elif tp_world > 1:
                _validate_moe_tp_alignment(tensors_cfg, tp_world)

            base_dir: pathlib.Path | None = None
            base_qcfg_dict: dict[str, Any] | None = None
            base_model_type: str | None = None
            base_shards_rel: list[str] = []
            passthrough_list: list[str] = list(utq_cfg.get("passthrough_tensors") or [])

            if pkg_mode == "overlay":
                explicit_base = env_base_model_dir() or getattr(self, "_explicit_base_model_dir", None)
                ov = open_overlay_base(mdir, utq_cfg, explicit_base_dir=explicit_base, policy=POLICY_VLLM)
                base_dir = ov.base_dir
                base_qcfg_dict, base_model_type = _load_overlay_base_config_meta(base_dir)
                base_dir_exp = base_dir.expanduser()
                base_shards_rel = [sp.relative_to(base_dir_exp).as_posix() for sp in ov.shards]
                utq_pfxs = set(tensors_cfg.keys())
                passthrough_list = sorted(
                    k
                    for k in ov.tensor_keys
                    if not any(is_replaced_by_utq(v, utq_pfxs) for v in _canonical_weight_variants(k))
                )
            if base_model_type is None and hf_config is not None:
                raw_mt = getattr(hf_config, "model_type", None)
                if isinstance(raw_mt, str) and raw_mt.strip():
                    base_model_type = raw_mt.strip()

            cfg_probe_dir = base_dir if (base_dir is not None and not (mdir / "config.json").is_file()) else mdir
            act_mode, swiglu_limit, linear_beta = detect_moe_activation(hf_config, cfg_probe_dir, utq_cfg)
            cfg_tie, has_cfg = read_config_tie_word_embeddings((hf_config, cfg_probe_dir))
            self.model_dir = str(mdir)
            self.base_model_dir = str(base_dir) if base_dir is not None else None
            self.base_quant_config_dict = base_qcfg_dict
            self.base_model_type = base_model_type
            self.base_safetensors_files = base_shards_rel
            self._base_quant_config_cache = None
            self.packaging_mode = str(utq_cfg["packaging_mode"])
            self.min_reader_version = int(utq_cfg["min_reader_version"])
            configure_aux(self, utq_cfg)
            self.tensors = dict(tensors_cfg)
            self.passthrough_tensors = passthrough_list
            self._cfg_tie_word_embeddings = cfg_tie
            self._has_hf_config = bool(has_cfg)
            self.tie_word_embeddings = bool(cfg_tie) if cfg_tie is not None else False
            self.moe_act_mode = int(act_mode)
            self.moe_swiglu_limit = float(swiglu_limit)
            self.moe_linear_beta = float(linear_beta)
            self._replay_architectures = tuple(getattr(hf_config, "architectures", None) or ())
            self._fixed_batch = configure_replay(self._replay_architectures)
            if has_vllm_bases:
                install_hooks(type(self), self)

        def get_quant_method(self, layer: Any, prefix: str) -> Any | None:
            from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                ParallelLMHead,
                UnquantizedEmbeddingMethod,
                VocabParallelEmbedding,
            )

            base_qcfg = self._get_base_quant_config(prefix=prefix)
            fmoe_classes, _, unquant_moe_cls = _import_vllm_fused_moe_types()
            if fmoe_classes and isinstance(layer, fmoe_classes):
                triplet = None if is_mtp_key(prefix) else resolve_utq_moe_triplet(prefix, self.tensors)
                if triplet is None:
                    if base_qcfg is not None:
                        return base_qcfg.get_quant_method(layer, prefix)
                    return _make_unquantized_moe_method(unquant_moe_cls, layer)
                _enforce_ep1(layer, context=f"UTQConfig.get_quant_method({prefix})")
                state = self._state()
                if _claim_utq_prefixes(state, prefix, [ckpt_pfx for ckpt_pfx, _ in triplet]):
                    state.expected_utq_layers += 1
                return moe_cls(self, prefix, triplet, moe_config=getattr(layer, "moe_config", None))

            if not isinstance(layer, (LinearBase, VocabParallelEmbedding)):
                return base_qcfg.get_quant_method(layer, prefix) if base_qcfg is not None else None

            state = self._state()
            is_lm_head = isinstance(layer, ParallelLMHead)
            if is_mtp_key(prefix):
                if base_qcfg is not None:
                    qm = base_qcfg.get_quant_method(layer, prefix)
                    if qm is not None:
                        return qm
                return UnquantizedEmbeddingMethod() if (isinstance(layer, VocabParallelEmbedding) or is_lm_head) else UnquantizedLinearMethod()

            if isinstance(layer, VocabParallelEmbedding) and not is_lm_head:
                hit = _resolve_utq_embed_entry(
                    self, prefix, getattr(layer, "org_vocab_size", None), getattr(layer, "embedding_dim", None)
                )
                if hit is not None and _should_use_native_utq_embedding(self, hit[1]):
                    _enforce_tp1(layer, context=f"UTQConfig.get_quant_method({prefix})")
                    ckpt_pfx, tinfo = hit
                    if _claim_utq_prefixes(state, prefix or ckpt_pfx, [ckpt_pfx], allow_shared=True):
                        state.expected_utq_layers += 1
                    state.native_embeddings.add(ckpt_pfx)
                    return embedding_cls(self, prefix or ckpt_pfx, ckpt_pfx, tinfo)
                return UnquantizedEmbeddingMethod()

            if isinstance(layer, LinearBase) and matches_int8(self, prefix):
                return _pkg().UTQInt8LinearMethod()

            specs = resolve_utq_linear_specs(
                prefix, self.tensors, packed_modules_mapping=getattr(self, "packed_modules_mapping", None)
            )
            if specs is None:
                if base_qcfg is not None:
                    qm = base_qcfg.get_quant_method(layer, prefix)
                    if qm is not None:
                        state.base_delegated_linear_prefixes.add(prefix)
                        return qm
                state.unquantized_linear_prefixes.add(prefix)
                return UnquantizedEmbeddingMethod() if is_lm_head else UnquantizedLinearMethod()

            _enforce_tp1(layer, context=f"UTQConfig.get_quant_method({prefix})")
            if _claim_utq_prefixes(
                state, prefix, [ckpt_pfx for ckpt_pfx, _ in specs], allow_shared=is_lm_head
            ):
                state.expected_utq_layers += 1
            return linear_cls(self, prefix, specs, is_lm_head=is_lm_head)

        def _resolve_target_embed_dtype(self) -> Any:
            import torch

            try:
                from vllm.config import get_current_vllm_config_or_none

                vcfg = get_current_vllm_config_or_none()
                if vcfg is not None and getattr(vcfg.model_config, "dtype", None) is not None:
                    return vcfg.model_config.dtype
            except Exception:
                pass
            return torch.bfloat16

        def _verify_passthrough_completeness(self) -> None:
            _verify_passthrough_completeness_impl(self, self._state())

        def _record_utq_layer_loaded(self, sub_specs: list[tuple[str, dict[str, Any]]]) -> None:
            state = self._state()
            newly_loaded = False
            for ckpt_pfx, _ in sub_specs:
                if ckpt_pfx not in state.loaded_utq_prefixes:
                    state.loaded_utq_prefixes.add(ckpt_pfx)
                    newly_loaded = True
            if newly_loaded:
                state.loaded_utq_layers += 1
            if state.loaded_utq_layers >= state.expected_utq_layers and not state.completeness_verified:
                expected_utq = {
                    pfx for pfx, info in self.tensors.items()
                    if str(info.get("kind")) in ("dense", "moe") and not is_visual_key(pfx)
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

        def _make_weights_transform(self) -> Callable[[Iterable[tuple[str, Any]]], Iterable[tuple[str, Any]]]:
            def _transform(weights: Iterable[tuple[str, Any]]) -> Iterable[tuple[str, Any]]:
                state = self._state()
                saw_utq_raw = False
                mdir = pathlib.Path(self.model_dir) if self.model_dir else None
                embed_dtype = None
                utq_prefixes = set(self.tensors.keys())
                yielded_keys: set[str] = set()
                def _same_overlay_ckpt(other: Any) -> bool:
                    if other is self:
                        return True
                    if getattr(other, "packaging_mode", None) != "overlay":
                        return False
                    if getattr(other, "model_dir", None) != self.model_dir:
                        return False
                    if getattr(other, "base_model_dir", None) != self.base_model_dir:
                        return False
                    other_tensors = getattr(other, "tensors", None)
                    return isinstance(other_tensors, dict) and set(other_tensors.keys()) == utq_prefixes

                def _is_active_overlay_stream() -> bool:
                    if state.active_overlay_stream_depth > 0:
                        return True
                    try:
                        from vllm.config import get_current_vllm_config_or_none

                        cur_vcfg = get_current_vllm_config_or_none()
                        cur_qcfg = getattr(cur_vcfg, "quant_config", None) if cur_vcfg is not None else None
                        if cur_qcfg is None or not _same_overlay_ckpt(cur_qcfg):
                            return False
                        cur_st = getattr(cur_qcfg, "_load_state", None)
                        return bool(cur_st is not None and cur_st.active_overlay_stream_depth > 0)
                    except Exception:
                        return False

                weights = aux_weights(self, weights)
                for name, tensor in weights:
                    if name.endswith(".trellis"):
                        saw_utq_raw = True
                        raw_pfx = name[: -len(".trellis")]
                        hit = _find_in_tensors(raw_pfx, self.tensors)
                        if hit is not None:
                            pfx, tinfo = hit
                            if (
                                str(tinfo.get("kind")) == "embedding"
                                and pfx not in state.native_embeddings
                                and pfx not in state.materialized_embeddings
                            ):
                                if mdir is None:
                                    raise RuntimeError(f"UTQConfig.model_dir not set when materializing embedding {pfx!r}")
                                if embed_dtype is None:
                                    embed_dtype = self._resolve_target_embed_dtype()
                                emb_shard = require_safe_rel_path(mdir, str(tinfo["shard"]), f"utq embedding {pfx!r}")
                                w_emb = _materialize_embedding_chunked(emb_shard, pfx, tinfo, out_dtype=embed_dtype)
                                state.materialized_embeddings.add(pfx)
                                emb_w_key = f"{raw_pfx}.weight"
                                state.seen_passthrough_keys.update(_canonical_weight_variants(emb_w_key))
                                yielded_keys.add(emb_w_key)
                                yield emb_w_key, w_emb
                        continue
                    if is_utq_packed_tensor(name, self.tensors, candidate_fn=_prefix_candidates):
                        saw_utq_raw = True
                        continue
                    if (
                        self.packaging_mode == "overlay"
                        and not _is_active_overlay_stream()
                        and any(is_replaced_by_utq(v, utq_prefixes) for v in _canonical_weight_variants(name))
                    ):
                        continue
                    state.seen_passthrough_keys.update(_canonical_weight_variants(name))
                    yielded_keys.add(name)
                    yield name, tensor

                if (
                    saw_utq_raw
                    and not state.base_streamed_in_loader
                    and self.packaging_mode == "overlay"
                    and self.base_model_dir
                    and self.base_safetensors_files
                ):
                    from safetensors import safe_open

                    base_dir = pathlib.Path(self.base_model_dir)
                    for rel_shard in self.base_safetensors_files:
                        shard_p = require_safe_rel_path(
                            base_dir, rel_shard, "vllm overlay base shard", allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,)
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

                if saw_utq_raw and not state.base_streamed_in_loader:
                    state.stream_completed = True
                    self._verify_passthrough_completeness()

            return _transform

        def get_checkpoint_weight_mapper(self) -> Any:  # type: ignore[override]
            from vllm.model_executor.models.utils import WeightsMapper

            base = super().get_checkpoint_weight_mapper() if has_vllm_bases else WeightsMapper()
            base_qcfg = self._get_base_quant_config()
            if base_qcfg is not None and hasattr(base_qcfg, "get_checkpoint_weight_mapper"):
                try:
                    base_qm = base_qcfg.get_checkpoint_weight_mapper()
                except (AttributeError, NotImplementedError):
                    base_qm = None
                except Exception:
                    _LOGGER.warning(
                        "UTQ overlay base quantization config %s.get_checkpoint_weight_mapper() failed",
                        type(base_qcfg).__name__,
                        exc_info=True,
                    )
                    raise
                if base_qm is not None:
                    base = base | base_qm
            return base | WeightsMapper(
                weights_transforms=[self._make_weights_transform()],
                orig_to_new_suffix={suf: None for suf in _UTQ_SKIP_SUFFIXES},
            )

    return UTQConfig
