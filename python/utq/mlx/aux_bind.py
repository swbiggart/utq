# SPDX-License-Identifier: Apache-2.0
"""Bind `int8_gs64` linears and `nf4_mtp_gs64` MTP tensors into an MLX skeleton before `sanitize()`.

- Every `utq_config.json["int8_gs64_tensors"]` weight replaces its `mlx.nn.Linear` with
  `UTQMLXInt8Linear` (`I8` weight + `F16` group-64 `weight_scale`, zero dequantized copies).
- Every `utq_config.json["nf4_mtp_gs64_tensors"]` 2D linear or 3D expert tensor is dequantized on
  Metal to the model dtype when the skeleton owns MTP parameters, and dropped cleanly otherwise
  (standalone `mlx-lm` / `mlx-vlm` skeletons without an MTP head).
"""
from __future__ import annotations

from typing import Any

from .._core.model_specs import is_mtp_key
from ..pack.aux_quant import aux_scale_key_for_weight
from ._state import _pkg
from .aux_quant import _get_utq_mlx_int8_linear_cls, dequantize_nf4_gs64_mlx
from .module_paths import has_visual_modules, is_visual_prefix
from .skeleton import _get_mlx_submodule, _resolve_mlx_module_path, _set_mlx_submodule


def _manifest_keys(utq_cfg: dict[str, Any], field: str) -> list[str]:
    raw = utq_cfg.get(field) or []
    if not isinstance(raw, list) or not all(isinstance(k, str) for k in raw):
        raise ValueError(f"utq_config.json {field!r} must be a list of tensor keys")
    return sorted(set(raw))


def _pop_pair(raw: dict[str, Any], key: str, feature: str) -> tuple[Any, Any]:
    sc_key = aux_scale_key_for_weight(key)
    if key not in raw or sc_key not in raw:
        missing = key if key not in raw else sc_key
        raise KeyError(f"{feature} tensor {missing!r} missing from passthrough shards")
    return raw.pop(key), raw.pop(sc_key)


def bind_int8_gs64_linears(model: Any, raw: dict[str, Any], utq_cfg: dict[str, Any]) -> set[str]:
    """Pop `int8_gs64` tensors from `raw` and bind `UTQMLXInt8Linear` modules; return bound param keys."""
    keys = _manifest_keys(utq_cfg, "int8_gs64_tensors")
    if not keys:
        return set()
    mx, nn = _pkg()._require_mlx()
    int8_cls = _get_utq_mlx_int8_linear_cls()
    bound: set[str] = set()
    for key in keys:
        if not key.endswith(".weight"):
            raise ValueError(f"int8_gs64 tensor key {key!r} must end with '.weight'")
        weight, scale = _pop_pair(raw, key, "int8_gs64")
        pfx = key[: -len(".weight")]
        mod_path = _resolve_mlx_module_path(model, pfx)
        if mod_path is None:
            if (is_visual_prefix(pfx) and not has_visual_modules(model)) or is_mtp_key(pfx):
                continue
            raise KeyError(f"int8_gs64 tensor {key!r} does not match any module in the MLX skeleton")
        target = _get_mlx_submodule(model, mod_path)
        if not isinstance(target, nn.Linear) or "weight" not in target:
            raise TypeError(f"int8_gs64 target {mod_path!r} is {type(target).__name__}, expected mlx.nn.Linear")
        if weight.dtype != mx.int8 or scale.dtype != mx.float16:
            raise ValueError(f"int8_gs64 tensor {key!r} must load as int8 + float16 scale, got {weight.dtype}")
        exp_shape = tuple(int(d) for d in target.weight.shape)
        if tuple(int(d) for d in weight.shape) != exp_shape:
            raise ValueError(f"int8_gs64 tensor {key!r} shape {tuple(weight.shape)} != model skeleton {exp_shape}")
        bias = raw.pop(f"{pfx}.bias", None) if "bias" in target else None
        if "bias" in target and bias is None:
            raise KeyError(f"int8_gs64 linear {mod_path!r} requires checkpoint bias {pfx + '.bias'!r}")
        lin = int8_cls(weight, scale, bias=bias)
        mx.eval(lin.parameters())
        _set_mlx_submodule(model, mod_path, lin)
        bound.update((f"{mod_path}.weight", f"{mod_path}.weight_scale"))
        if bias is not None:
            bound.add(f"{mod_path}.bias")
    return bound


def bind_nf4_mtp_tensors(model: Any, raw: dict[str, Any], utq_cfg: dict[str, Any], out_dtype: Any) -> int:
    """Validate and dequantize `nf4_mtp_gs64` tensors for MTP-owning skeletons, else drop them; return count."""
    keys = _manifest_keys(utq_cfg, "nf4_mtp_gs64_tensors")
    if not keys:
        return 0
    mx, _ = _pkg()._require_mlx()
    from mlx.utils import tree_flatten

    skel_has_mtp = any(is_mtp_key(k) for k, _ in tree_flatten(model.parameters()))
    restored = 0
    for key in keys:
        packed, scale = _pop_pair(raw, key, "nf4_mtp_gs64")
        if packed.dtype != mx.uint8 or scale.dtype != mx.float16:
            raise ValueError(
                f"nf4_mtp_gs64 tensor {key!r} must load as uint8 + float16 scale, got {packed.dtype}/{scale.dtype}"
            )
        p_sh = tuple(int(d) for d in packed.shape)
        if len(p_sh) not in (2, 3) or any(d <= 0 for d in p_sh) or p_sh[-1] < 32 or (p_sh[-1] % 32) != 0:
            raise ValueError(f"nf4_mtp_gs64 tensor {key!r} invalid shape {p_sh}")
        exp_sc = (*p_sh[:-1], p_sh[-1] // 32)
        if tuple(int(d) for d in scale.shape) != exp_sc:
            raise ValueError(f"nf4_mtp_gs64 scale for {key!r} shape {tuple(scale.shape)} != expected {exp_sc}")
        if skel_has_mtp:
            raw[key] = dequantize_nf4_gs64_mlx(packed, scale, out_dtype)
            restored += 1
    return restored


def bind_mlx_aux_passthrough(model: Any, raw: dict[str, Any], utq_cfg: dict[str, Any], out_dtype: Any) -> set[str]:
    """Bind all additive aux passthrough tensors present in `raw`; return loaded skeleton param keys."""
    bound = bind_int8_gs64_linears(model, raw, utq_cfg)
    bind_nf4_mtp_tensors(model, raw, utq_cfg, out_dtype)
    return bound


def is_int8_linear(p: Any, shape: Any = None) -> bool:
    """Return True if `p` is an unbiased `UTQMLXInt8Linear` matching optional `(out, in)` shape."""
    from . import aux_quant as _aux

    return type(p) is _aux._INT8_LINEAR_CLS and "bias" not in p and shape in (None, (p.out_features, p.in_features))


def is_dense_bf16_residual(mod: Any, nn: Any, mx: Any) -> bool:
    """Return True if a Qwen4 hyper-connection residual uses BF16 `nn.Linear` or `UTQMLXInt8Linear`."""
    if getattr(mod, "hc_count", None) != 4:
        return False
    projs = [getattr(mod, "input_mix_weight_down", None), getattr(mod, "input_mix_weight_up", None)]
    if "block_inject_weight" in mod:
        projs.append(getattr(mod, "block_inject_weight", None))
    return all(is_int8_linear(p) or (type(p) is nn.Linear and "bias" not in p and p.weight.dtype == mx.bfloat16)
               for p in projs)


def promote_omlx_int8_hc(lm_model: Any, mx: Any, nn: Any) -> list[tuple[Any, str, Any]]:
    """Promote `int8_gs64` hyper-connections to MLX affine 8-bit `QuantizedLinear` for oMLX `hc_fused`."""
    qlinear_cls = getattr(nn, "QuantizedLinear", None)
    if qlinear_cls is None:
        return []
    targets: list[Any] = []
    for layer in getattr(lm_model, "layers", ()):
        for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            mod = getattr(layer, attr, None)
            if mod is not None:
                targets.append(mod)
    mixer = getattr(lm_model, "hyper_connection_mixer", None)
    if mixer is not None:
        targets.append(mixer)
    staged: list[tuple[Any, str, Any, Any]] = []
    for mod in targets:
        norm = getattr(mod, "hc_norm", None)
        nw = getattr(norm, "weight", None)
        if nw is None or getattr(mod, "hc_count", None) != 4:
            continue
        hc_dtype = nw.dtype
        attrs = ["input_mix_weight_down", "input_mix_weight_up"]
        if "block_inject_weight" in mod:
            attrs.append("block_inject_weight")
        if not all(
            is_int8_linear(getattr(mod, a, None)) and int(getattr(mod, a)["weight"].shape[1]) % 64 == 0
            for a in attrs
        ):
            continue
        for attr in attrs:
            old = getattr(mod, attr)
            w_i8, s_f16 = old["weight"], old["weight_scale"]
            u32 = (w_i8.astype(mx.int16) + 128).astype(mx.uint8).view(mx.uint32)
            scales = s_f16.astype(hc_dtype)
            biases = (-128.0 * scales).astype(hc_dtype)
            ql = qlinear_cls(old.in_features, old.out_features, bias=False, group_size=64, bits=8, mode="affine")
            ql.weight, ql.scales, ql.biases = u32, scales, biases
            mx.eval(ql.weight, ql.scales, ql.biases)
            staged.append((mod, attr, old, ql))
    swaps: list[tuple[Any, str, Any]] = []
    for mod, attr, old, ql in staged:
        swaps.append((mod, attr, old))
        mod[attr] = ql
    return swaps


__all__ = [
    "bind_int8_gs64_linears",
    "bind_mlx_aux_passthrough",
    "bind_nf4_mtp_tensors",
    "is_dense_bf16_residual",
    "is_int8_linear",
    "promote_omlx_int8_hc",
]
