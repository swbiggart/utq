# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib validators, checkpoint resolution, and device guards for `utq.hf`."""
from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any

from .._core.cuda_binders import require_cuda_compute_capability
from .._core.env import env_bool
from .._core.model_specs import MOE_ACT_MODE_MAP, detect_moe_activation, read_config_tie_word_embeddings
from .._core.paths import assert_contained_file, parse_strict_int
from ..pack import (
    UTQ_KNOWN_FEATURES,
    UTQ_MAX_READER_VERSION,
    UTQ_MIN_READER_VERSION,
    verify_utq_dir,
)

_HF_MAX_READER_VERSION = UTQ_MAX_READER_VERSION
_HF_KNOWN_FEATURES: frozenset[str] = UTQ_KNOWN_FEATURES

UTQ_QUANT_METHOD = "utq"
UTQ_FORMAT_NAME = "utq.v1"
MIN_TRANSFORMERS_MAJOR = 5
_UTQ_PACKED_SUFFIXES: tuple[str, ...] = (
    ".trellis",
    ".trellis_flat",
    ".expert_bpw_x2",
    ".expert_codebook_id",
    ".scales",
    ".signs",
)

_FORBIDDEN_CONFIG_DICT_KEYS: frozenset[str] = frozenset({
    "runtime_lib",
    "model_dir",
    "base_dir",
    "cache_dir",
    "token",
    "revision",
    "local_files_only",
})

_LOADING_ATTR_NAMES: tuple[str, ...] = (
    "model_dir",
    "runtime_lib",
    "auto_build_cuda",
    "revision",
    "cache_dir",
    "token",
    "local_files_only",
    "capture_safe_embeddings",
    "prefill_threshold",
    "verify_hashes",
    "strict_align",
    "modules_to_not_convert",
    "moe_act_mode",
    "moe_swiglu_limit",
    "moe_linear_beta",
)

_UNSUPPORTED_DEVICE_MAP_STRINGS: frozenset[str] = frozenset({
    "auto",
    "balanced",
    "balanced_low_0",
    "sequential",
})

_HFQ_ACT_MODE_ALIASES: dict[str, int] = {
    **MOE_ACT_MODE_MAP,
    "swiglu_bf16_clamp": 1,
    "bf16_clamp_swiglu": 1,
    "gptoss": 2,
    "swiglu_limit": 2,
}

_VERSION_MAJOR_RX = re.compile(r"^\s*(\d+)")


def _strict_int(raw: Any, label: str) -> int:
    try:
        return parse_strict_int(raw)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc


def _normalize_optional_path(val: str | os.PathLike[str] | None) -> str | None:
    if val is None:
        return None
    s = os.fspath(val).strip()
    return s if s else None


def _parse_transformers_major(version_str: str | None) -> int | None:
    if not isinstance(version_str, str):
        return None
    m = _VERSION_MAJOR_RX.match(version_str)
    return int(m.group(1)) if m is not None else None


def _require_transformers_v5(transformers_mod: Any) -> str:
    """Fail closed if installed `transformers` version is below `5.0.0`."""
    ver = getattr(transformers_mod, "__version__", None)
    major = _parse_transformers_major(ver)
    if major is None or major < MIN_TRANSFORMERS_MAJOR:
        raise ImportError(
            f"UTQ Hugging Face AutoHfQuantizer plugin requires `transformers>={MIN_TRANSFORMERS_MAJOR}.0.0` "
            f"(found {ver!r}); upgrade `transformers` or use `utq.hf.load(...)` directly."
        )
    return str(ver)


def _parse_act_mode(raw: int | str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"Unsupported UTQ MoE act_mode={raw!r} (expected int in 0..3 or activation name)")
    if isinstance(raw, int):
        if 0 <= raw <= 3:
            return raw
        raise ValueError(f"Unsupported UTQ MoE act_mode={raw} (expected 0..3)")
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in _HFQ_ACT_MODE_ALIASES:
            return _HFQ_ACT_MODE_ALIASES[key]
        try:
            iv = int(key, 10)
            if 0 <= iv <= 3:
                return iv
        except ValueError:
            pass
    raise ValueError(f"Unsupported UTQ MoE act_mode={raw!r} (expected 0..3 or {sorted(_HFQ_ACT_MODE_ALIASES)})")


def _derive_activation_spec(
    qcfg: Any, model: Any, utq_cfg: dict[str, Any], gate_info: dict[str, Any]
) -> tuple[int, float, float]:
    """Derive `(act_mode, swiglu_limit, linear_beta)` delegating model-config detection to `_core.model_specs`."""
    model_cfg = getattr(model, "config", None)
    det_mode, det_lim, det_beta = detect_moe_activation(hf_config=model_cfg, utq_cfg=utq_cfg)

    if getattr(qcfg, "moe_swiglu_limit", None) is not None:
        swiglu_limit = float(qcfg.moe_swiglu_limit)
    elif gate_info.get("swiglu_limit") is not None:
        swiglu_limit = float(gate_info["swiglu_limit"])
    elif utq_cfg.get("moe_swiglu_limit") is not None:
        swiglu_limit = float(utq_cfg["moe_swiglu_limit"])
    else:
        swiglu_limit = det_lim

    if getattr(qcfg, "moe_linear_beta", None) is not None:
        linear_beta = float(qcfg.moe_linear_beta)
    elif gate_info.get("linear_beta") is not None:
        linear_beta = float(gate_info["linear_beta"])
    elif utq_cfg.get("moe_linear_beta") is not None:
        linear_beta = float(utq_cfg["moe_linear_beta"])
    else:
        linear_beta = det_beta

    if getattr(qcfg, "moe_act_mode", None) is not None:
        return _parse_act_mode(qcfg.moe_act_mode), swiglu_limit, linear_beta
    if gate_info.get("act_mode") is not None:
        return _parse_act_mode(gate_info["act_mode"]), swiglu_limit, linear_beta
    if utq_cfg.get("moe_act_mode") is not None:
        return _parse_act_mode(utq_cfg["moe_act_mode"]), swiglu_limit, linear_beta
    if det_mode != 0:
        return det_mode, swiglu_limit, linear_beta
    if linear_beta != 0.0:
        return 3, swiglu_limit, linear_beta
    if swiglu_limit > 0.0:
        return 1, swiglu_limit, linear_beta
    return 0, swiglu_limit, linear_beta


_derive_moe_activation_params = _derive_activation_spec


def _validate_utq_config_fields(
    *,
    quant_method: Any,
    fmt: Any,
    min_reader_version: Any,
    packaging_mode: Any,
    required_features: Any = None,
) -> tuple[str, int, str, list[str] | None]:
    qm = str(getattr(quant_method, "value", quant_method))
    if qm != UTQ_QUANT_METHOD:
        raise ValueError(f"UTQQuantizationConfig requires quant_method={UTQ_QUANT_METHOD!r}, got {qm!r}")
    fmt_s = str(fmt)
    if fmt_s != UTQ_FORMAT_NAME:
        raise ValueError(f"Unsupported UTQ format={fmt_s!r} (expected {UTQ_FORMAT_NAME!r})")
    min_ver = _strict_int(min_reader_version, "min_reader_version")
    if min_ver < UTQ_MIN_READER_VERSION or min_ver > _HF_MAX_READER_VERSION:
        raise ValueError(
            f"Unsupported UTQ min_reader_version={min_ver} "
            f"(supported: {UTQ_MIN_READER_VERSION}..{_HF_MAX_READER_VERSION})"
        )
    pkg_s = str(packaging_mode)
    if pkg_s == "overlay":
        raise ValueError(
            "UTQHfQuantizer requires self-contained packaging_mode='complete' checkpoints "
            "(got packaging_mode='overlay'). Assemble a complete checkpoint via "
            "`utq finalize <dir> --base-dir <base_dir>` or load with `utq.hf.load(...)`."
        )
    if pkg_s != "complete":
        raise ValueError(
            f"Unsupported UTQ packaging_mode={pkg_s!r} (UTQHfQuantizer supports packaging_mode='complete' only)"
        )
    norm_feats: list[str] | None = None
    if required_features is not None:
        if not isinstance(required_features, (list, tuple)) or not all(isinstance(f, str) for f in required_features):
            raise ValueError(f"UTQ required_features must be a list of strings, got {required_features!r}")
        unknown = [f for f in required_features if f not in _HF_KNOWN_FEATURES]
        if unknown:
            raise ValueError(f"Unsupported UTQ required_features={unknown!r} (known: {sorted(_HF_KNOWN_FEATURES)})")
        norm_feats = list(required_features)
    return fmt_s, min_ver, pkg_s, norm_feats


def validate_utq_checkpoint_dir(
    model_dir: str | os.PathLike[str], *, strict_align: bool = False, verify_hashes: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate a local self-contained (`packaging_mode='complete'`) `utq.v1` checkpoint directory."""
    mdir = pathlib.Path(model_dir).expanduser()
    if not mdir.is_dir():
        raise FileNotFoundError(f"UTQ checkpoint directory does not exist: {mdir}")
    cfg_path = assert_contained_file(mdir, "utq_config.json", "validate_utq_checkpoint_dir")
    if cfg_path is None:
        raise FileNotFoundError(f"Missing utq_config.json in UTQ checkpoint directory: {mdir}")
    ver = verify_utq_dir(mdir, strict_utq=True, strict_align=strict_align, verify_hashes=verify_hashes)
    utq_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(utq_cfg, dict):
        raise ValueError(f"{cfg_path}: utq_config.json must be a JSON object")
    fmt = utq_cfg.get("format") or utq_cfg.get("schema_version")
    _validate_utq_config_fields(
        quant_method=UTQ_QUANT_METHOD,
        fmt=fmt,
        min_reader_version=utq_cfg.get("min_reader_version"),
        packaging_mode=ver["packaging_mode"],
        required_features=utq_cfg.get("required_features"),
    )
    return ver, utq_cfg


def _resolve_repo_or_dir(
    repo_or_dir: str | os.PathLike[str],
    *,
    revision: str | None = None,
    local_files_only: bool | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    token: str | bool | None = None,
) -> pathlib.Path:
    cand = pathlib.Path(repo_or_dir).expanduser()
    if cand.is_dir():
        return cand
    raw = str(repo_or_dir).strip()
    looks_like_local = (
        isinstance(repo_or_dir, pathlib.Path)
        or not raw
        or raw.startswith(("/", "./", "../", "~"))
        or raw.endswith("/")
        or (os.sep != "/" and os.sep in raw)
        or raw.count("/") != 1
    )
    if looks_like_local:
        raise FileNotFoundError(f"UTQ checkpoint directory does not exist: {repo_or_dir}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            f"Downloading Hugging Face Hub repo {raw!r} requires `huggingface_hub`; "
            'install via `pip install "utq[hf]"` or pass a local checkpoint directory.'
        ) from exc
    env_offline = env_bool("HF_HUB_OFFLINE", default=False, strict=False)
    eff_local_only = env_offline if local_files_only is None else bool(local_files_only)
    dl_kwargs: dict[str, Any] = {"repo_id": raw, "revision": revision, "local_files_only": eff_local_only}
    if cache_dir is not None:
        dl_kwargs["cache_dir"] = os.fspath(cache_dir)
    if token is not None:
        dl_kwargs["token"] = token
    return pathlib.Path(snapshot_download(**dl_kwargs))


def _resolve_checkpoint_dir_for_model(
    quant_config: Any, model: Any, checkpoint_files: list[str] | tuple[str, ...] | None = None
) -> pathlib.Path:
    hub_kwargs = {
        "revision": getattr(quant_config, "revision", None),
        "local_files_only": getattr(quant_config, "local_files_only", None),
        "cache_dir": getattr(quant_config, "cache_dir", None),
        "token": getattr(quant_config, "token", None),
    }
    explicit_dir = _normalize_optional_path(getattr(quant_config, "model_dir", None))
    if explicit_dir:
        return _resolve_repo_or_dir(explicit_dir, **hub_kwargs)
    if checkpoint_files:
        checked_parents: list[pathlib.Path] = []
        for cf in checkpoint_files:
            if not cf:
                continue
            parent = pathlib.Path(cf).expanduser().parent
            if parent not in checked_parents:
                checked_parents.append(parent)
            if (parent / "utq_config.json").is_file():
                return parent
        if checked_parents:
            raise FileNotFoundError(
                f"Missing `utq_config.json` in resolved checkpoint directory {checked_parents[0]} "
                "(refusing to fall back to `snapshot_download` on `main` to preserve pinned "
                "`revision` and `local_files_only`). Ensure `utq_config.json` is present in that "
                "snapshot directory or pass `UTQQuantizationConfig(model_dir=..., revision=...)`."
            )
    model_cfg = getattr(model, "config", None)
    for attr in ("_name_or_path", "name_or_path"):
        cand = getattr(model_cfg, attr, None) if model_cfg is not None else None
        if isinstance(cand, (str, os.PathLike)) and str(cand).strip():
            resolved = _resolve_repo_or_dir(cand, **hub_kwargs)
            if (resolved / "utq_config.json").is_file():
                return resolved
    direct_name = getattr(model, "name_or_path", None)
    if isinstance(direct_name, (str, os.PathLike)) and str(direct_name).strip():
        resolved = _resolve_repo_or_dir(direct_name, **hub_kwargs)
        if (resolved / "utq_config.json").is_file():
            return resolved
    raise FileNotFoundError(
        "Unable to resolve local UTQ checkpoint directory containing `utq_config.json`. "
        "Pass a valid UTQ checkpoint path/repo to `from_pretrained(...)` or set "
        "`UTQQuantizationConfig(model_dir=...)`."
    )


def _should_skip_module(mod_path: str, pfx: str, skip_list: list[str] | None) -> bool:
    if not skip_list:
        return False
    for skip in skip_list:
        if skip and (mod_path == skip or pfx == skip or mod_path.endswith(f".{skip}") or pfx.endswith(f".{skip}")):
            return True
    return False


def _config_tie_word_embeddings(hf_config: Any) -> bool:
    tie, _ = read_config_tie_word_embeddings(hf_config)
    return bool(tie) if tie is not None else False


def _parse_single_cuda_device(spec: Any, torch_mod: Any) -> Any:
    if isinstance(spec, bool):
        raise ValueError(f"UTQHfQuantizer invalid device spec: {spec!r}")
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"UTQHfQuantizer invalid CUDA device index: {spec}")
        return torch_mod.device("cuda", spec)
    if isinstance(spec, str):
        low = spec.strip().lower()
        if low in _UNSUPPORTED_DEVICE_MAP_STRINGS:
            raise NotImplementedError(
                f"UTQHfQuantizer supports single-GPU CUDA placement only (got device_map={spec!r}); "
                "pass `device_map={'': 'cuda:0'}` or `device_map='cuda:0'`."
            )
        if low == "cuda":
            return torch_mod.device("cuda", int(torch_mod.cuda.current_device()))
        if low.startswith("cuda:"):
            idx = _strict_int(low.split(":", 1)[1], "cuda device index")
            if idx < 0:
                raise ValueError(f"UTQHfQuantizer invalid CUDA device spec: {spec!r}")
            return torch_mod.device("cuda", idx)
        if low in ("cpu", "mps", "disk", "meta"):
            raise NotImplementedError(
                f"UTQHfQuantizer requires native CUDA zero-materialization execution (got target device {spec!r}); "
                "use `utq.hf.load(..., device='cpu', materialize=True)` for CPU/MPS or materialized loading."
            )
        raise NotImplementedError(f"UTQHfQuantizer supports single-GPU CUDA placement only (unsupported device_map={spec!r}).")
    if isinstance(spec, torch_mod.device):
        if spec.type != "cuda":
            raise NotImplementedError(
                f"UTQHfQuantizer requires native CUDA zero-materialization execution (got device {spec!r}); "
                "use `utq.hf.load(...)` for CPU/MPS or materialized loading."
            )
        idx = spec.index if spec.index is not None else int(torch_mod.cuda.current_device())
        return torch_mod.device("cuda", idx)
    raise NotImplementedError(f"UTQHfQuantizer supports single-GPU CUDA placement only (unsupported device_map entry {spec!r}).")


def _resolve_single_cuda_device_from_map(device_map: Any, torch_mod: Any) -> Any:
    if not torch_mod.cuda.is_available():
        raise NotImplementedError(
            "UTQHfQuantizer requires an NVIDIA CUDA GPU for native zero-materialization loading; "
            "CUDA is unavailable on this host. Use `utq.hf.load(..., device='cpu', materialize=True)` instead."
        )
    if device_map is None or (isinstance(device_map, dict) and not device_map):
        target_dev = torch_mod.device("cuda", int(torch_mod.cuda.current_device()))
    elif isinstance(device_map, dict):
        resolved_indices: set[int] = set()
        first_dev: Any = None
        for val in device_map.values():
            dev = _parse_single_cuda_device(val, torch_mod)
            idx = dev.index if dev.index is not None else int(torch_mod.cuda.current_device())
            resolved_indices.add(int(idx))
            if first_dev is None:
                first_dev = dev
        if len(resolved_indices) > 1:
            raise NotImplementedError(
                f"UTQHfQuantizer supports single-GPU CUDA placement only (device_map spans multiple CUDA devices: "
                f"{sorted(resolved_indices)}). Pass `device_map={{'': 'cuda:0'}}`."
            )
        target_dev = first_dev
    else:
        target_dev = _parse_single_cuda_device(device_map, torch_mod)
    dev_idx = target_dev.index if target_dev.index is not None else int(torch_mod.cuda.current_device())
    require_cuda_compute_capability(torch_mod, int(dev_idx), context="UTQHfQuantizer")
    return target_dev


def _prune_instance_tied_keys(model: Any, replaced_prefixes: set[str]) -> None:
    if not replaced_prefixes:
        return
    replaced_weights = {f"{p}.weight" for p in replaced_prefixes}
    all_tied = getattr(model, "all_tied_weights_keys", None)
    if isinstance(all_tied, dict):
        model.all_tied_weights_keys = {
            tk: sv for tk, sv in all_tied.items() if tk not in replaced_weights and sv not in replaced_weights
        }
    tied_keys = getattr(model, "_tied_weights_keys", None)
    if isinstance(tied_keys, dict):
        model._tied_weights_keys = {
            tk: sv for tk, sv in tied_keys.items() if tk not in replaced_weights and sv not in replaced_weights
        }
    elif isinstance(tied_keys, list):
        model._tied_weights_keys = [k for k in tied_keys if k not in replaced_weights]


def _ignore_loaded_utq_unexpected_keys(
    model: Any, loaded_prefixes: set[str], extra_keys: set[str] | None = None
) -> None:
    if not loaded_prefixes and not extra_keys:
        return
    parts: list[str] = []
    if loaded_prefixes:
        pfx_alt = "|".join(re.escape(p) for p in sorted(loaded_prefixes))
        parts.append(rf"^(?:{pfx_alt})\.(?:trellis|trellis_flat|expert_bpw_x2|expert_codebook_id|scales|signs)$")
    if extra_keys:
        ex_alt = "|".join(re.escape(k) for k in sorted(extra_keys))
        parts.append(rf"^(?:{ex_alt})$")
    pattern = "|".join(parts)
    existing = getattr(model, "_keys_to_ignore_on_load_unexpected", None)
    if existing is None:
        updated: set[str] = set()
    elif isinstance(existing, (set, list, tuple)):
        updated = set(existing)
    else:
        return
    updated.add(pattern)
    model._keys_to_ignore_on_load_unexpected = updated
