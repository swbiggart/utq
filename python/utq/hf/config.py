# SPDX-License-Identifier: Apache-2.0
"""`UTQQuantizationConfig` and pure-stdlib fallback base mixins for `utq.hf`."""
from __future__ import annotations

import copy
import json
import os
import pathlib
from typing import Any

from ..pack import UTQ_MIN_READER_VERSION
from .helpers import (
    _FORBIDDEN_CONFIG_DICT_KEYS,
    _LOADING_ATTR_NAMES,
    UTQ_FORMAT_NAME,
    UTQ_QUANT_METHOD,
    _normalize_optional_path,
    _parse_act_mode,
    _strict_int,
    _validate_utq_config_fields,
)


class _FallbackQuantizationConfigMixin:
    """Minimal pure-stdlib stand-in for `QuantizationConfigMixin` when `transformers` is absent."""

    quant_method: str = UTQ_QUANT_METHOD

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], return_unused_kwargs: bool = False, **kwargs: Any) -> Any:
        cfg = cls(**config_dict)
        unused: dict[str, Any] = {}
        for k, v in kwargs.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                unused[k] = v
        return (cfg, unused) if return_unused_kwargs else cfg

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.__dict__)

    def to_diff_dict(self) -> dict[str, Any]:
        return self.to_dict()

    def to_json_string(self, use_diff: bool = True) -> str:
        return json.dumps(self.to_diff_dict() if use_diff else self.to_dict(), indent=2, sort_keys=True) + "\n"

    def to_json_file(self, json_file_path: str | os.PathLike[str]) -> None:
        pathlib.Path(json_file_path).write_text(self.to_json_string(use_diff=False), encoding="utf-8")

    def update(self, **kwargs: Any) -> dict[str, Any]:
        unused: dict[str, Any] = {}
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                unused[k] = v
        return unused

    def __iter__(self) -> Any:
        yield from self.to_dict().items()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__} {self.to_json_string(use_diff=False)}"


class _FallbackHfQuantizer:
    """Minimal pure-stdlib stand-in for `HfQuantizer` when `transformers` is absent."""

    requires_calibration: bool = False

    def __init__(self, quantization_config: Any, **kwargs: Any) -> None:
        self.quantization_config = quantization_config
        self.pre_quantized = kwargs.pop("pre_quantized", True)
        if not self.pre_quantized and self.requires_calibration:
            raise ValueError(
                f"The quantization method {quantization_config.quant_method} requires the model to be pre-quantized."
            )

    def preprocess_model(self, model: Any, dtype: Any = None, **kwargs: Any) -> Any:
        setattr(model, "is_quantized", True)
        setattr(model, "quantization_method", self.quantization_config.quant_method)
        if dtype is not None and "dtype" not in kwargs:
            kwargs["dtype"] = dtype
        return self._process_model_before_weight_loading(model, **kwargs)

    def postprocess_model(self, model: Any, **kwargs: Any) -> Any:
        if hasattr(model, "config"):
            model.config.quantization_config = self.quantization_config
        return self._process_model_after_weight_loading(model, **kwargs)

    def _process_model_before_weight_loading(self, model: Any, **kwargs: Any) -> Any:
        return model

    def _process_model_after_weight_loading(self, model: Any, **kwargs: Any) -> Any:
        return model


def _resolve_transformers_bases() -> tuple[type, type, bool]:
    try:
        from transformers.quantizers.base import HfQuantizer as hf_quantizer_base
        from transformers.utils.quantization_config import QuantizationConfigMixin as hf_config_mixin

        return hf_config_mixin, hf_quantizer_base, True
    except ImportError:
        return _FallbackQuantizationConfigMixin, _FallbackHfQuantizer, False


def _make_config_class(cfg_base: type, has_transformers: bool) -> type:
    class UTQQuantizationConfig(cfg_base):  # type: ignore[misc,valid-type]
        """Hugging Face `QuantizationConfigMixin` for self-contained `utq.v1` checkpoints (`transformers>=5.0`).

        Enforces `packaging_mode="complete"`, rejects loader-control keys (`model_dir`,
        `runtime_lib`, `base_dir`, `cache_dir`, `token`, `revision`, `local_files_only`) when
        deserialized from untrusted checkpoint JSON via `from_dict`, and supports single-GPU
        zero-materialization CUDA execution with optional MoE activation overrides.
        """

        quant_method: str = UTQ_QUANT_METHOD

        def __init__(
            self,
            *,
            format: str = UTQ_FORMAT_NAME,
            min_reader_version: int = UTQ_MIN_READER_VERSION,
            packaging_mode: str = "complete",
            model_dir: str | os.PathLike[str] | None = None,
            runtime_lib: str | os.PathLike[str] | None = None,
            auto_build_cuda: bool = True,
            revision: str | None = None,
            cache_dir: str | os.PathLike[str] | None = None,
            token: str | bool | None = None,
            local_files_only: bool | None = None,
            materialize: bool = False,
            materialize_embedding: bool = False,
            capture_safe_embeddings: bool = False,
            prefill_threshold: int | None = None,
            verify_hashes: bool = False,
            strict_align: bool = False,
            modules_to_not_convert: list[str] | None = None,
            dequantize: bool = False,
            moe_act_mode: int | str | None = None,
            moe_swiglu_limit: float | None = None,
            moe_linear_beta: float | None = None,
            required_features: list[str] | None = None,
            quant_method: str = UTQ_QUANT_METHOD,
            **kwargs: Any,
        ) -> None:
            eff_fmt = format
            if eff_fmt == UTQ_FORMAT_NAME and "schema_version" in kwargs and kwargs["schema_version"]:
                eff_fmt = str(kwargs.pop("schema_version"))
            else:
                kwargs.pop("schema_version", None)

            self.quant_method = str(getattr(quant_method, "value", quant_method))
            self.format = str(eff_fmt)
            self.min_reader_version = min_reader_version
            self.packaging_mode = str(packaging_mode)
            self.model_dir = _normalize_optional_path(model_dir)
            self.runtime_lib = _normalize_optional_path(runtime_lib)
            self.auto_build_cuda = bool(auto_build_cuda)
            self.revision = str(revision) if revision is not None else None
            self.cache_dir = _normalize_optional_path(cache_dir)
            self.token = token
            self.local_files_only = bool(local_files_only) if local_files_only is not None else None
            self.materialize = bool(materialize)
            self.materialize_embedding = bool(materialize_embedding)
            self.capture_safe_embeddings = bool(capture_safe_embeddings)
            self.prefill_threshold = (
                max(1, _strict_int(prefill_threshold, "prefill_threshold")) if prefill_threshold is not None else None
            )
            self.verify_hashes = bool(verify_hashes)
            self.strict_align = bool(strict_align)
            self.modules_to_not_convert = (
                [str(m) for m in modules_to_not_convert] if modules_to_not_convert is not None else None
            )
            self.dequantize = bool(dequantize)
            self.moe_act_mode = _parse_act_mode(moe_act_mode) if moe_act_mode is not None else None
            self.moe_swiglu_limit = float(moe_swiglu_limit) if moe_swiglu_limit is not None else None
            self.moe_linear_beta = float(moe_linear_beta) if moe_linear_beta is not None else None
            self.required_features = list(required_features) if required_features is not None else None
            self.post_init()

        def post_init(self) -> None:
            fmt_s, min_ver, pkg_s, norm_feats = _validate_utq_config_fields(
                quant_method=self.quant_method,
                fmt=self.format,
                min_reader_version=self.min_reader_version,
                packaging_mode=self.packaging_mode,
                required_features=self.required_features,
            )
            self.quant_method = UTQ_QUANT_METHOD
            self.format = fmt_s
            self.min_reader_version = min_ver
            self.packaging_mode = pkg_s
            self.required_features = norm_feats
            if self.prefill_threshold is not None:
                self.prefill_threshold = max(1, _strict_int(self.prefill_threshold, "prefill_threshold"))

            if self.materialize or self.materialize_embedding or self.dequantize:
                raise NotImplementedError(
                    "UTQHfQuantizer supports native CUDA zero-materialization loading only "
                    "(materialize=False, materialize_embedding=False, dequantize=False) to prevent "
                    "`transformers` 5.x buffer clobbering. Use `utq.hf.load(..., materialize=True)` "
                    "for CPU/MPS or materialized loading."
                )

        def validate_for_load(self) -> None:
            self.post_init()

        def get_loading_attributes(self) -> dict[str, Any]:
            defaults: dict[str, Any] = {
                "model_dir": None,
                "runtime_lib": None,
                "auto_build_cuda": True,
                "revision": None,
                "cache_dir": None,
                "token": None,
                "local_files_only": None,
                "capture_safe_embeddings": False,
                "prefill_threshold": None,
                "verify_hashes": False,
                "strict_align": False,
                "modules_to_not_convert": None,
                "moe_act_mode": None,
                "moe_swiglu_limit": None,
                "moe_linear_beta": None,
            }
            return {name: getattr(self, name) for name in _LOADING_ATTR_NAMES if getattr(self, name) != defaults[name]}

        def to_dict(self) -> dict[str, Any]:
            out: dict[str, Any] = {
                "quant_method": UTQ_QUANT_METHOD,
                "format": self.format,
                "min_reader_version": int(self.min_reader_version),
                "packaging_mode": self.packaging_mode,
            }
            if self.required_features is not None:
                out["required_features"] = list(self.required_features)
            for name in (
                "capture_safe_embeddings",
                "prefill_threshold",
                "verify_hashes",
                "strict_align",
                "modules_to_not_convert",
                "moe_act_mode",
                "moe_swiglu_limit",
                "moe_linear_beta",
            ):
                val = getattr(self, name)
                if val is not None and val is not False:
                    out[name] = copy.deepcopy(val)
            return out

        def to_diff_dict(self) -> dict[str, Any]:
            return self.to_dict()

        def __eq__(self, other: object) -> bool:
            if type(self) is not type(other):
                return NotImplemented
            return self.to_dict() == other.to_dict() and self.get_loading_attributes() == other.get_loading_attributes()

        @classmethod
        def from_dict(cls, config_dict: dict[str, Any], return_unused_kwargs: bool = False, **kwargs: Any) -> Any:
            if not isinstance(config_dict, dict):
                raise TypeError(f"UTQQuantizationConfig.from_dict expects dict, got {type(config_dict).__name__}")
            forbidden_in_dict = sorted(k for k in config_dict if k in _FORBIDDEN_CONFIG_DICT_KEYS)
            if forbidden_in_dict:
                raise ValueError(
                    f"Refusing untrusted UTQ quantization_config key(s) in config.json: {forbidden_in_dict}. "
                    "Host paths, shared-library overrides, and Hub credentials must never be deserialized "
                    "from checkpoint JSON; pass them explicitly to `UTQQuantizationConfig(...)` in Python."
                )
            forbidden_in_kw = sorted(k for k in kwargs if k in _FORBIDDEN_CONFIG_DICT_KEYS)
            if forbidden_in_kw:
                raise ValueError(
                    f"Refusing untrusted UTQ loading key(s) in from_dict kwargs: {forbidden_in_kw}; "
                    "pass them explicitly to `UTQQuantizationConfig(...)` in Python."
                )
            cfg = cls(**dict(config_dict))
            unused: dict[str, Any] = {}
            for k, v in kwargs.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
                else:
                    unused[k] = v
            cfg.post_init()
            return (cfg, unused) if return_unused_kwargs else cfg

    UTQQuantizationConfig.__module__ = "utq.hf"
    UTQQuantizationConfig.__qualname__ = "UTQQuantizationConfig"
    UTQQuantizationConfig._utq_transformers_bound = has_transformers
    return UTQQuantizationConfig
