# SPDX-License-Identifier: Apache-2.0
"""MLX model skeleton resolution, MoE triplet grouping, superseded-key filtering & base quantization.

Integrates with Apple `mlx-lm` (MIT License) model skeletons and non-UTQ base
quantization configuration dispatch (`quantization` / `quantization_config`).
"""
from __future__ import annotations

import inspect
import json
import math
import pathlib
from typing import Any

from .._core.env import env_bool
from .._core.hub import resolve_repo_or_dir
from .._core.model_specs import (
    MOE_LEAF_TO_ROLE,
    group_moe_triplets,
    is_replaced_by_utq,
)
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR, OverlayBase
from .._core.paths import assert_contained_file, require_safe_rel_path
from ._state import _pkg
from .module_paths import module_candidates

_OVERLAY_SUBDIRS = (OVERLAY_BUNDLED_SUBDIR,)

_MOE_LEAF_TO_ROLE = MOE_LEAF_TO_ROLE

_SUPERSEDED_WEIGHT_SUFFIXES: tuple[str, ...] = (
    ".weight",
    ".scales",
    ".biases",
    ".global_scale",
    ".weight_scale_inv",
    ".weight_scale",
    ".weight_packed",
    ".scale",
    "_scale_inv",
    "_blocks",
    "_scales",
)


def _server_model_pin(model_ref: str, trust_remote_code: bool):
    """Capture the approved local directory before either server accepts requests."""
    approved = str(pathlib.Path(model_ref).expanduser().resolve(strict=True)) if trust_remote_code else None

    def select(requested, adapter=None, draft=None):
        if approved is None:
            return requested
        if adapter is not None or draft is not None:
            raise ValueError("Remote code approval does not cover request adapters or draft models")
        if requested is not None and str(requested) not in ("default_model", model_ref, approved):
            raise ValueError("Remote code approval only covers the startup model")
        return approved

    return select


def _resolve_model_dir(repo_or_dir: str | pathlib.Path, revision: str | None = None) -> pathlib.Path:
    p = pathlib.Path(repo_or_dir).expanduser()
    if p.is_dir():
        return p
    raw = str(repo_or_dir)
    if p.is_absolute() or raw.startswith(("./", "../", "~")) or raw.count("/") > 1:
        raise FileNotFoundError(f"Local UTQ model directory does not exist: {repo_or_dir}")
    offline = env_bool("HF_HUB_OFFLINE", default=False)
    return resolve_repo_or_dir(raw, revision=revision, local_files_only=offline)


def _get_mlx_submodule(root: Any, dotted_path: str) -> Any | None:
    if not dotted_path:
        return root
    cur = root
    for seg in dotted_path.split("."):
        if isinstance(cur, (list, tuple)):
            if not seg.isdigit():
                return None
            idx = int(seg)
            if idx < 0 or idx >= len(cur):
                return None
            cur = cur[idx]
        elif isinstance(cur, dict):
            if seg not in cur:
                return None
            cur = cur[seg]
        else:
            if not hasattr(cur, seg):
                return None
            cur = getattr(cur, seg)
    return cur


def _set_mlx_submodule(root: Any, dotted_path: str, new_module: Any) -> None:
    parts = dotted_path.split(".")
    parent = _get_mlx_submodule(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    if parent is None:
        raise KeyError(f"Parent module for {dotted_path!r} not found")
    last = parts[-1]
    if isinstance(parent, list):
        parent[int(last)] = new_module
    elif isinstance(parent, dict):
        parent[last] = new_module
    else:
        setattr(parent, last, new_module)


def _resolve_mlx_module_path(model: Any, hf_prefix: str) -> str | None:
    """Map an HF checkpoint prefix (e.g. `model.language_model.layers.0...` or `lm_head`) to MLX path."""
    candidates = module_candidates(hf_prefix)
    if getattr(model, "model_type", None) == "deepseek_v41" or hf_prefix.startswith(("L", "dspark.")):
        from .deepseek_v41 import translate_ds41_dense_prefix

        lm = getattr(model, "language_model", None)
        n_layers = len(getattr(lm, "layers", ())) or 40
        for vlm_style in (True, False):
            mapped = translate_ds41_dense_prefix(hf_prefix, n_layers=n_layers, vlm_style=vlm_style)
            if mapped and mapped not in candidates:
                candidates.append(mapped)

    for cand in candidates:
        if _get_mlx_submodule(model, cand) is not None:
            return cand
    return None


def _infer_model_dtype(config: dict[str, Any], mx: Any) -> Any:
    raw = (
        config.get("dtype")
        or config.get("torch_dtype")
        or (config.get("text_config") or {}).get("dtype")
        or (config.get("text_config") or {}).get("torch_dtype")
        or "bfloat16"
    )
    name = str(raw).strip().lower()
    if name in ("float16", "fp16", "half"):
        return mx.float16
    if name in ("float32", "fp32", "float"):
        return mx.float32
    return mx.bfloat16


def _group_moe_triplets(
    tensors_cfg: dict[str, dict[str, Any]],
) -> dict[str, dict[str, str]]:
    """Validate and group all `kind='moe'` prefixes into `{parent_pfx: {role: pfx}}` triplets."""
    leaves_by_parent: dict[str, set[str]] = {}
    for pfx, info in tensors_cfg.items():
        if info.get("kind") == "moe" and "." in pfx:
            parent, leaf = pfx.rsplit(".", 1)
            leaves_by_parent.setdefault(parent, set()).add(leaf)
    for parent, leaves in leaves_by_parent.items():
        if leaves in ({"w1", "w2"}, {"up_proj", "down_proj"}):
            raise NotImplementedError(
                f"Ungated 2-matrix MoE under {parent!r} ({sorted(leaves)}) is unsupported by the "
                "3-matrix MLX SwitchGLU loader. Use --scope dense to leave experts unquantized."
            )
    triplets = group_moe_triplets(tensors_cfg)
    moe_groups: dict[str, dict[str, str]] = {}
    for trip in triplets:
        leaves = {
            trip.gate.rsplit(".", 1)[1],
            trip.up.rsplit(".", 1)[1],
            trip.down.rsplit(".", 1)[1],
        }
        if leaves not in ({"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}):
            raise ValueError(
                f"Incomplete or mixed MoE projection triplet under {trip.parent!r}: {sorted(leaves)} "
                "(expected gate_proj/up_proj/down_proj or w1/w3/w2)"
            )
        moe_groups[trip.parent] = {"gate": trip.gate, "up": trip.up, "down": trip.down}
    return moe_groups


def _is_switch_glu_module(mod: Any) -> bool:
    if mod is None:
        return False
    for attr in ("gate_proj", "up_proj", "down_proj"):
        sub = getattr(mod, attr, None)
        w = getattr(sub, "weight", None)
        if w is None or getattr(w, "ndim", 0) != 3:
            return False
    return True


def _resolve_mlx_moe_module_path(model: Any, hf_parent_pfx: str) -> str | None:
    """Resolve an HF MoE parent prefix (e.g. `*.mlp.experts` or `*.switch_mlp`) to an MLX `SwitchGLU` path."""
    base_candidates = module_candidates(hf_parent_pfx)
    seen: set[str] = set()
    candidates: list[str] = []
    for base in base_candidates:
        alts = [base, f"{base}.switch_mlp"]
        if base.endswith(".experts"):
            stem = base[: -len(".experts")]
            alts.append(f"{stem}.switch_mlp")
            alts.append(f"{stem}.switch_glu")
            if stem.endswith(".ffn"):
                mlp_stem = f"{stem[: -len('.ffn')]}.mlp"
                alts.append(f"{mlp_stem}.experts.switch_mlp")
                alts.append(f"{mlp_stem}.switch_mlp")
        for cand in alts:
            if cand not in seen:
                seen.add(cand)
                candidates.append(cand)

    for cand in candidates:
        if _is_switch_glu_module(_get_mlx_submodule(model, cand)):
            return cand
    return None


def _probe_limited_swiglu(activation: Any) -> float | None:
    """Check the live (up, gate) callable against Metal mode 1 once at binding."""
    try:
        limit = float(activation.limit)
        if not math.isfinite(limit) or limit <= 0:
            return None
        mx, _ = _pkg()._require_mlx()
        # Vary each operand independently. In particular, a negative gate below
        # -L must retain its SiLU tail while an up value below -L must saturate.
        edges = [limit * t for t in (-1.25, -1, -0.875, 0.875, 1, 1.25)]
        anchor = min(limit / 2, 1.0)
        ups = edges + [-anchor] * len(edges) + [anchor, -anchor]
        # Keep negative SiLU values in the normal float32 range on Metal.
        gates = [anchor] * len(edges) + [max(g, -80.0) for g in edges] + [-anchor, 0.0]
        up = mx.array(ups, dtype=mx.float32)
        gate = mx.array(gates, dtype=mx.float32)
        result = activation(up, gate)
        if result.shape != up.shape or result.dtype != mx.float32:
            return None
        for u, g, value in zip(ups, gates, result.tolist()):
            g = min(g, limit)
            expected = max(-limit, min(u, limit)) * g / (1.0 + math.exp(-g))
            if not math.isclose(value, expected, rel_tol=2e-5):
                return None
        return limit
    except Exception:
        # Foreign modules can reject probe tensors or expose a different API.
        return None


def _infer_switch_glu_activation(target_mod: Any) -> tuple[int | None, float | None, float | None, Any | None]:
    """Infer `(act_mode, swiglu_limit, linear_beta, custom_activation)` from an `mlx-lm` `SwitchGLU` module."""
    act_obj = getattr(target_mod, "activation", None)
    if act_obj is None:
        return 0, 0.0, 0.0, None
    cls_name = type(act_obj).__name__
    if cls_name == "SwiGLU":
        return 0, 0.0, 0.0, None
    if cls_name == "LimitedSwiGLU":
        limit = _probe_limited_swiglu(act_obj)
        if limit is not None:
            return 1, limit, 0.0, None
    if cls_name == "DeepseekV41SwiGLU":
        return 1, float(getattr(act_obj, "limit", 0.0) or 0.0), 0.0, None
    if cls_name == "SwigluOAI":
        alpha = float(getattr(act_obj, "_alpha", 1.702))
        if abs(alpha - 1.702) < 1e-6:
            return 2, float(getattr(act_obj, "_limit", 7.0)), 0.0, None
    if cls_name == "SiTU":
        beta_raw = getattr(act_obj, "beta", 1.0)
        beta = 1.0 if beta_raw is None else float(beta_raw)
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"SiTU activation requires finite beta > 0, got {beta!r}")
        lbeta_raw = getattr(act_obj, "linear_beta", None)
        lbeta = 0.0 if lbeta_raw is None else float(lbeta_raw)
        if not math.isfinite(lbeta) or lbeta < 0.0:
            raise ValueError(f"SiTU activation requires finite linear_beta >= 0, got {lbeta!r}")
        return 3, beta, lbeta, None
    return None, None, None, act_obj


def _is_raw_base_key_superseded(
    key: str,
    quantized_prefixes: set[str],
    moe_parent_prefixes: set[str],
    utq_owned_modpaths: set[str],
) -> bool:
    """Return True if a raw base-checkpoint tensor is superseded by UTQ weights (never drops singular `.bias`)."""
    if key.endswith(".bias") or key.endswith("_bias"):
        return False
    if is_replaced_by_utq(key, quantized_prefixes):
        return True
    for suf in _SUPERSEDED_WEIGHT_SUFFIXES:
        if not key.endswith(suf):
            continue
        stem = key[: -len(suf)]
        if stem in quantized_prefixes or stem in utq_owned_modpaths or f"language_model.{stem}" in utq_owned_modpaths:
            return True
        if ".ffn.shared_experts." in stem:
            pre, _, leaf = stem.rpartition(".")
            alias = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}.get(leaf)
            if alias and (
                f"{pre}.{alias}" in utq_owned_modpaths or f"language_model.{pre}.{alias}" in utq_owned_modpaths
            ):
                return True
        if stem.endswith(".gate_up_proj"):
            parent = stem[: -len(".gate_up_proj")]
            if (
                (f"{parent}.gate_proj" in quantized_prefixes and f"{parent}.up_proj" in quantized_prefixes)
                or parent in moe_parent_prefixes
                or parent in utq_owned_modpaths
            ):
                return True
        parts = stem.split(".")
        if len(parts) >= 3 and parts[-2].isdigit() and parts[-1] in MOE_LEAF_TO_ROLE:
            parent_p = ".".join(parts[:-2])
            if parent_p in moe_parent_prefixes or f"{parent_p}.{parts[-1]}" in quantized_prefixes:
                return True
            if parent_p.endswith(".ffn.experts"):
                alt_mlp = parent_p[: -len(".ffn.experts")] + ".mlp.experts.switch_mlp"
                if alt_mlp in utq_owned_modpaths or f"model.{alt_mlp}" in utq_owned_modpaths:
                    return True
    return False


def _is_sanitized_key_superseded(key: str, utq_owned_modpaths: set[str]) -> bool:
    """Return True if a post-`sanitize()` key belongs to a UTQ-owned module (preserving singular `.bias`)."""
    if key.endswith(".bias"):
        return False
    for suf in _SUPERSEDED_WEIGHT_SUFFIXES:
        if key.endswith(suf) and key[: -len(suf)] in utq_owned_modpaths:
            return True
    return False


def _infer_base_layer_quant_params(
    path: str,
    mod: Any,
    weights: dict[str, Any],
    default_spec: dict[str, Any],
    infer_fn: Any,
) -> dict[str, Any]:
    """Infer per-module MLX quantization arguments for a non-UTQ base layer."""
    if infer_fn is not None:
        return dict(infer_fn(path, mod, weights))
    params: dict[str, Any] = {
        "group_size": int(default_spec["group_size"]),
        "bits": int(default_spec["bits"]),
        "mode": str(default_spec.get("mode", "affine")),
    }
    w = weights.get(f"{path}.weight")
    sc = weights.get(f"{path}.scales")
    ref_w = getattr(mod, "weight", None)
    if w is not None and sc is not None and ref_w is not None and int(sc.shape[-1]) > 0:
        in_dim = int(ref_w.shape[-1])
        if in_dim % int(sc.shape[-1]) == 0:
            params["group_size"] = in_dim // int(sc.shape[-1])
        if int(w.shape[-1]) > 0 and (int(w.shape[-1]) * 32) % in_dim == 0:
            bits_est = (int(w.shape[-1]) * 32) // in_dim
            if bits_est in (2, 3, 4, 6, 8):
                params["bits"] = bits_est
    return params


def _apply_mlx_base_quantization(
    model: Any,
    config: dict[str, Any],
    weights: dict[str, Any],
    utq_owned_modpaths: set[str],
) -> tuple[Any, dict[str, Any]]:
    """Quantize non-UTQ modules of an overlay model skeleton to match its base checkpoint format."""
    _, nn = _pkg()._require_mlx()
    from mlx.utils import tree_map

    try:
        from mlx_lm import utils as mlx_utils
    except ImportError:
        mlx_utils = None

    quant_spec: dict[str, Any] | None = None
    explicit_q = config.get("quantization")
    if isinstance(explicit_q, dict):
        quant_spec = dict(explicit_q)
    else:
        qcfg = config.get("quantization_config")
        if isinstance(qcfg, dict):
            method = qcfg.get("quant_method")
            if method in (None, "utq"):
                return model, weights
            if method == "bitnet":
                from mlx_lm.models.bitlinear_layers import bitnet_quantize

                return bitnet_quantize(model, qcfg), weights
            if method == "mxfp4":
                quant_spec = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            elif method == "mxfp8":
                quant_spec = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            elif (
                method == "fp8"
                and qcfg.get("scale_fmt") == "ue8m0"
                and list(qcfg.get("weight_block_size", ())) == [32, 32]
            ):
                quant_spec = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            elif method == "modelopt":
                settings = qcfg.get("quantization", qcfg)
                algo = settings.get("quant_algo")
                if algo != "NVFP4":
                    raise ValueError(f"Unsupported modelopt quant_algo={algo!r} in overlay base checkpoint")
                quant_spec = {"group_size": int(settings.get("group_size", 16)), "bits": 4, "mode": "nvfp4"}
            elif method == "compressed-tensors":
                ct_fn = getattr(mlx_utils, "_compressed_tensors_quantization", None)
                if ct_fn is None:
                    raise ValueError(
                        "Installed mlx-lm version does not support 'compressed-tensors' base checkpoints"
                    )
                quant_spec = dict(ct_fn(qcfg))
            elif method in ("awq", "gptq"):
                awq_fn = getattr(mlx_utils, "_transform_awq_weights", None)
                if awq_fn is None:
                    raise ValueError(f"Installed mlx-lm version does not support {method!r} base checkpoints")
                weights, qdict = awq_fn(weights, qcfg)
                quant_spec = dict(qdict)
            if quant_spec is not None:
                config["quantization"] = quant_spec
                config["quantization_config"] = quant_spec

    if quant_spec is not None:
        infer_fn = getattr(mlx_utils, "infer_quant_config", None)
        per_layer_overrides = (
            config["quantization"] if isinstance(config.get("quantization"), dict) else {}
        )

        quantized_any = False

        def _should_quantize_base_layer(path: str, mod: Any) -> Any:
            nonlocal quantized_any
            if path in utq_owned_modpaths:
                return False
            if path in per_layer_overrides and path not in ("group_size", "bits", "mode"):
                quantized_any = True
                return per_layer_overrides[path]
            to_q = getattr(mod, "to_quantized", None)
            if not callable(to_q) or f"{path}.scales" not in weights:
                return False
            params = _infer_base_layer_quant_params(path, mod, weights, quant_spec, infer_fn)
            if f"{path}.global_scale" in weights:
                try:
                    if "global_scale" in inspect.signature(to_q).parameters:
                        params["global_scale"] = True
                except (TypeError, ValueError):
                    pass
            quantized_any = True
            return params

        nn.quantize(
            model,
            group_size=int(quant_spec["group_size"]),
            bits=int(quant_spec["bits"]),
            mode=str(quant_spec.get("mode", "affine")),
            class_predicate=_should_quantize_base_layer,
        )
        if not quantized_any and explicit_q is None:
            config.pop("quantization", None)

    if config.get("quantize_activations", False):
        qq_cls = getattr(nn, "QQLinear", None)
        if qq_cls is None:
            raise ValueError("Base checkpoint requires quantize_activations=True, but mlx.nn.QQLinear is unavailable")

        def _wrap_qq_linear(mod: Any) -> Any:
            if not isinstance(mod, nn.QuantizedLinear):
                return mod
            if mod.mode not in ("nvfp4", "mxfp8"):
                raise ValueError(f"Activation quantization is unsupported for base mode={mod.mode!r}")
            if "bias" in mod:
                raise ValueError("Activation quantization is unsupported for biased base linear layers")
            out_dims, packed_in = (int(d) for d in mod.weight.shape)
            return qq_cls(packed_in * (32 // int(mod.bits)), out_dims, mod.group_size, mod.bits, mod.mode)

        model.update_modules(tree_map(_wrap_qq_linear, model.leaf_modules(), is_leaf=nn.Module.is_module))

    return model, weights


def _load_overlay_base_tensors(
    mx: Any,
    overlay: OverlayBase,
    quantized_prefixes: set[str],
    moe_parent_set: set[str],
    utq_owned_modpaths: set[str],
    *,
    skip_files: set[pathlib.Path] | None = None,
    skip_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Load non-superseded tensors from a verified overlay base directory."""
    raw: dict[str, Any] = {}
    base_path = overlay.base_dir
    sk_files = skip_files or set()
    sk_keys = skip_keys or set()
    base_wmap: dict[str, str] | None = None
    idx_p = assert_contained_file(
        base_path,
        "model.safetensors.index.json",
        "base model.safetensors.index.json",
        allowed_snapshot_subdirs=_OVERLAY_SUBDIRS,
    )
    if idx_p is not None:
        idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
        raw_wmap = idx_obj.get("weight_map")
        if isinstance(raw_wmap, dict) and raw_wmap:
            base_wmap = {str(k): str(v) for k, v in raw_wmap.items()}

    from .._core.paths import read_safetensors_header
    from .ds41_engram import load_safetensors_selected_mlx

    def _load_shard_filtered(sp: pathlib.Path) -> None:
        hdr, _, _ = read_safetensors_header(sp)
        shard_keys = [k for k in hdr if k != "__metadata__"]
        need = [
            k for k in shard_keys
            if k not in sk_keys
            and not _is_raw_base_key_superseded(k, quantized_prefixes, moe_parent_set, utq_owned_modpaths)
        ]
        if not need:
            return
        if len(need) < len(shard_keys) and any(k in sk_keys for k in shard_keys):
            keep_set = set(need)
            raw.update(load_safetensors_selected_mlx(mx, sp, exclude_keys=sk_keys, predicate=keep_set.__contains__))
            return
        for k, v in mx.load(str(sp)).items():
            if k not in sk_keys and not _is_raw_base_key_superseded(
                k, quantized_prefixes, moe_parent_set, utq_owned_modpaths
            ):
                raw[k] = v

    if base_wmap is not None:
        needed_shards = sorted(
            {
                sf
                for k, sf in base_wmap.items()
                if k not in sk_keys
                and not _is_raw_base_key_superseded(k, quantized_prefixes, moe_parent_set, utq_owned_modpaths)
            }
        )
        for sf in needed_shards:
            sp = require_safe_rel_path(
                base_path, sf, "base model.safetensors.index.json", allowed_snapshot_subdirs=_OVERLAY_SUBDIRS
            )
            if not sp.is_file():
                raise FileNotFoundError(f"Missing base non-expert shard: {sp}")
            if sp in sk_files:
                continue
            _load_shard_filtered(sp)
        return raw

    if not overlay.shards:
        raise FileNotFoundError(f"No .safetensors weight files found in base directory {base_path}")
    for sp in overlay.shards:
        if sp in sk_files:
            continue
        _load_shard_filtered(sp)
    return raw


def _resolve_vlm_model_class(
    vlm_utils: Any,
    cfg: dict[str, Any],
    ple_source_dir: pathlib.Path,
    trust_remote_code: bool,
) -> Any:
    """Resolve an `mlx-vlm` model class with a fail-closed fallback for legacy 0.8.1 resolvers."""
    resolve = vlm_utils.get_model_and_args
    params = inspect.signature(resolve).parameters
    if "trust_remote_code" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        model_class, _ = resolve(config=cfg, model_path=ple_source_dir, trust_remote_code=bool(trust_remote_code))
        return model_class
    # Legacy mlx-vlm resolvers (e.g. 0.8.1) can import model_file when supplied a model_path.
    # Only resolve built-in packages. Never pass a checkpoint path to this API.
    if cfg.get("model_file"):
        raise ValueError("Legacy mlx-vlm resolver requires a built-in model without model_file")
    normalize = getattr(vlm_utils, "get_model_type", None)
    raw_name = normalize(cfg) if callable(normalize) else cfg.get("model_type")
    if not isinstance(raw_name, str) or not raw_name.isidentifier():
        raise ValueError(f"Invalid built-in mlx-vlm model type {raw_name!r}")
    # oMLX wraps modern resolvers with the legacy signature. Both built-in names are valid.
    name = "qwen4_exp" if raw_name == "qwen4_moe" else raw_name
    model_class, _ = resolve(config=cfg, model_path=None)
    if getattr(model_class, "__name__", None) not in {f"mlx_vlm.models.{raw_name}", f"mlx_vlm.models.{name}"}:
        raise ValueError(f"Expected registered mlx_vlm.models.{name} model")
    return model_class
