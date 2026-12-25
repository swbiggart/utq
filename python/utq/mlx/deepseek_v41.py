# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Apple Silicon MLX support: prefix mapping, grouped `wo_a`, FP32 head & VLM patches."""
from __future__ import annotations

import pathlib
import re
from typing import Any

from ._state import _pkg
from .ds41_engram import (
    _get_offloaded_utq_engram_cls,
    is_ds41_engram_key,
    load_safetensors_selected_mlx,
    prepare_mlx_engram_offload,
)
from .ds41_engram_resolve import expected_engram_layer_ids, resolve_ds41_engram_shards

_GROUPED_LINEAR_CLS: type | None = None
_F32_HEAD_CLS: type | None = None

# TensorFold compact dense names (`model-utq-dense.safetensors`):
#   L{i}.attn.{wq_a,wkv,wq_b,wo_b}
#   L{i}.attn.wo_a.{g}
#   L{i}.moe.shared.0.{w1,w2,w3}
#   L{i}.engram.wkv
#   dspark.main_proj / head
_TF_LAYER_RX = re.compile(r"^L(\d+)\.(.+)$")
_WOA_GROUP_RX = re.compile(r"^(?:(?:language_model\.)?(layers|mtp)\.(\d+)|L(\d+))\.attn\.wo_a\.(\d+)$")
_DS41_SHARED_MAP = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
_DS41_SHARED_REV = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
_HF_LAYER_RX = re.compile(r"^(?:language_model\.)?layers\.(\d+)\.(.+)$")


def _normalize_ds41_stage(prefix: str, n_layers: int) -> str:
    """Normalize `layers.{i}` (`i >= n_layers`) to `mtp.{i - n_layers}` consistently."""
    m = _HF_LAYER_RX.match(prefix)
    if m is not None and int(m.group(1)) >= n_layers:
        return f"mtp.{int(m.group(1)) - n_layers}.{m.group(2)}"
    return prefix[len("language_model.") :] if prefix.startswith("language_model.") else prefix


def parse_woa_group_prefix(prefix: str, n_layers: int = 40) -> tuple[str, int] | None:
    """If `prefix` is a grouped `wo_a.{g}` projection, return `(base_woa_path, group_idx)`."""
    m = _WOA_GROUP_RX.match(prefix)
    if m is None:
        return None
    g = int(m.group(4))
    if m.group(3) is not None:
        lid = int(m.group(3))
        stage = f"mtp.{lid - n_layers}" if lid >= n_layers else f"layers.{lid}"
        return (f"{stage}.attn.wo_a", g)
    kind, lid = m.group(1), int(m.group(2))
    stage = f"mtp.{lid - n_layers}" if (kind == "layers" and lid >= n_layers) else f"{kind}.{lid}"
    return (f"{stage}.attn.wo_a", g)


def translate_ds41_dense_prefix(prefix: str, *, n_layers: int = 40, vlm_style: bool = True) -> str | None:
    """Map a DS4.1 UTQ dense prefix (TensorFold `L{i}.*` or HF `layers.{i}.*`) to canonical model path."""
    if prefix in ("head", "lm_head", "language_model.head"):
        return "language_model.head"
    if prefix == "dspark.main_proj":
        return "language_model.mtp.0.main_proj"
    m = _TF_LAYER_RX.match(prefix)
    if m is not None:
        lid, tail = int(m.group(1)), m.group(2)
        base = f"language_model.mtp.{lid - n_layers}" if lid >= n_layers else f"language_model.layers.{lid}"
        if tail.startswith("moe.shared.0."):
            leaf = tail[len("moe.shared.0.") :]
            if vlm_style:
                leaf = _DS41_SHARED_MAP.get(leaf, leaf)
            return f"{base}.ffn.shared_experts.{leaf}"
        if tail.startswith("attn.") or tail.startswith("engram."):
            return f"{base}.{tail}"
        return None
    norm = _normalize_ds41_stage(prefix, n_layers)
    if ".ffn.shared_experts." in norm:
        stem, _, leaf = norm.rpartition(".")
        mapped = _DS41_SHARED_MAP.get(leaf, leaf) if vlm_style else _DS41_SHARED_REV.get(leaf, leaf)
        return f"language_model.{stem}.{mapped}"
    if norm.startswith("mtp.") and norm != (
        prefix[len("language_model.") :] if prefix.startswith("language_model.") else prefix
    ):
        return f"language_model.{norm}"
    return None


def is_ds41_mtp_prefix(prefix: str, *, n_layers: int = 40) -> bool:
    """Return True if `prefix` targets a DS4.1 DSpark MTP stage (`L40+`, `layers.40+`, `mtp.*`, `dspark.*`)."""
    if prefix.startswith(("mtp.", "language_model.mtp.", "dspark.")):
        return True
    m = _TF_LAYER_RX.match(prefix)
    if m is not None:
        return int(m.group(1)) >= n_layers
    return _normalize_ds41_stage(prefix, n_layers).startswith("mtp.")


def _get_utq_mlx_grouped_linear_cls() -> type:
    """Lazily construct and cache `UTQMLXGroupedLinear(mlx.nn.Module)` for DS4.1 `attn.wo_a` (`G=8`)."""
    global _GROUPED_LINEAR_CLS
    if _GROUPED_LINEAR_CLS is not None:
        return _GROUPED_LINEAR_CLS

    mx, nn = _pkg()._require_mlx()

    class UTQMLXGroupedLinear(nn.Module):
        """Grouped UTQ linear replacing DS4.1 `MultiLinear` / 8-group `wo_a` without BF16 materialization."""

        def __init__(self, groups: list[Any], *, groups_axis: int = 1) -> None:
            super().__init__()
            if not groups:
                raise ValueError("UTQMLXGroupedLinear requires at least one group projection")
            in_f = int(groups[0].in_features)
            out_r = int(groups[0].out_features)
            for idx, g in enumerate(groups):
                if int(g.in_features) != in_f or int(g.out_features) != out_r:
                    raise ValueError(f"Group {idx} shape ({g.out_features}, {g.in_features}) != ({out_r}, {in_f})")
            self.groups = list(groups)
            self.num_groups = len(groups)
            self.in_features = in_f
            self.group_out_features = out_r
            self.out_features = self.num_groups * out_r
            self._groups_axis = int(groups_axis)
            self._fused_pack: tuple[Any, ...] | None = None
            self._fused_checked: bool = False
            self._fused_cache: dict[tuple[int, int, bool], tuple[Any, Any, int]] = {}

        def set_exact_rows(self, exact_rows: Any) -> None:
            for g in self.groups:
                g._exact_rows = exact_rows

        def _get_fused_pack(self) -> tuple[Any, ...] | None:
            if self._fused_checked:
                return self._fused_pack
            self._fused_checked = True
            g0 = self.groups[0]
            if not (hasattr(g0, "trellis") and hasattr(g0, "s_row") and hasattr(g0, "s_u")):
                return None
            cid, rx2, lay = g0.codebook_id, g0.rate_x2, getattr(g0, "_layout", "row_major")
            pn, pk = int(g0.padded_out), int(g0.padded_in)
            if any(
                getattr(g, "codebook_id", None) != cid or getattr(g, "rate_x2", None) != rx2
                or getattr(g, "_layout", "row_major") != lay
                or int(getattr(g, "padded_out", 0)) != pn or int(getattr(g, "padded_in", 0)) != pk
                or ("bias" in g) or (getattr(g, "_all_reduce_group", None) is not None)
                for g in self.groups
            ):
                return None
            tw = mx.stack([g.trellis for g in self.groups], axis=0)
            sr = mx.stack([g.s_row for g in self.groups], axis=0)
            su = mx.stack([g.s_u for g in self.groups], axis=0)
            mx.eval(tw, sr, su)
            self._fused_pack = (tw, sr, su, cid, rx2, lay, pn, pk)
            return self._fused_pack

        def _fused_group_call(self, x_slots: Any, rows: int) -> Any | None:
            if not (1 <= rows <= 16) or x_slots.dtype not in (mx.bfloat16, mx.float16, mx.float32):
                return None
            pack = self._get_fused_pack()
            if pack is None:
                return None
            from .kernels import _choose_moe_dec_sk_tg, _get_dummy_f32, _get_kernels, _get_lut_f16
            from .layout import _get_lm_kernels
            from ._state import _exact_fp32_enabled

            tw, sr, su, cid, rx2, lay, pn, pk = pack
            g_cnt = self.num_groups
            slots = rows * g_cnt
            n_rt = pn // 32
            eff_exact = _exact_fp32_enabled(getattr(self.groups[0], "exact_fp32", None))
            acc_half = 0 if (eff_exact or x_slots.dtype == mx.float32) else 1
            is_exact = any(
                (er := getattr(g, "_exact_rows", False)) is True or (er and er.get())
                for g in self.groups
            )
            ckey = (rows, acc_half, is_exact)
            cached = self._fused_cache.get(ckey)
            if cached is None:
                # Keep SK identical to singleton rows=1 during exact-row MTP verification.
                sk_slots = g_cnt if is_exact else slots
                sk = _choose_moe_dec_sk_tg(
                    mx, n_rt, sk_slots, pk // 128, rx2, fused_gu=False, exact_fp32=(acc_half == 0)
                )
                eids = mx.tile(mx.arange(g_cnt, dtype=mx.uint32), (rows,))
                params = mx.array(
                    [n_rt, self.group_out_features, pn, pk, self.in_features, g_cnt, slots, 1, g_cnt],
                    dtype=mx.uint32,
                )
                mx.eval(eids, params)
                cached = (eids, params, sk)
                self._fused_cache[ckey] = cached
            eids, params, sk = cached
            ks = _get_lm_kernels() if lay == "lane_major" else _get_kernels()
            return ks["moe_dec_proj"](
                inputs=[x_slots, eids, su, tw, sr, _get_dummy_f32(), _get_lut_f16(cid), params],
                template=[
                    ("CB_ID", cid), ("RATE_X2", rx2), ("SK_TG", sk), ("ACC_HALF", acc_half),
                    ("X_PER_SLOT", 1), ("HAS_BIAS", 0), ("InT", x_slots.dtype), ("OutT", x_slots.dtype),
                ],
                grid=(n_rt * sk * 32, slots, 1), threadgroup=(sk * 32, 1, 1),
                output_shapes=[(slots, self.group_out_features)], output_dtypes=[x_slots.dtype],
            )[0]

        @property
        def weight(self) -> Any:
            pkg = _pkg()
            return mx.stack([
                pkg.dequantize_utq_mlx(
                    g.trellis, g.s_row, g.s_u, codebook_id=g.codebook_id,
                    orig_shape=(g.out_features, g.in_features), out_dtype=mx.bfloat16,
                ) for g in self.groups
            ], axis=0)

        def _extra_repr(self) -> str:
            return f"groups={self.num_groups}, in={self.in_features}, rank={self.group_out_features}"

        def __call__(self, x: Any) -> Any:
            g_cnt = self.num_groups
            if x.ndim == 2 and int(x.shape[-1]) == g_cnt * self.in_features:
                rows = int(x.shape[0])
                fused = self._fused_group_call(x.reshape(rows * g_cnt, self.in_features), rows)
                if fused is not None:
                    return fused.reshape(rows, self.out_features)
                x3 = x.reshape(rows, g_cnt, self.in_features)
                return mx.concatenate([self.groups[i](x3[:, i, :]) for i in range(g_cnt)], axis=-1)
            if x.ndim == 3 and int(x.shape[-1]) == g_cnt * self.in_features:
                b, s = int(x.shape[0]), int(x.shape[1])
                rows = b * s
                fused = self._fused_group_call(x.reshape(rows * g_cnt, self.in_features), rows)
                if fused is not None:
                    return fused.reshape(b, s, self.out_features)
                x4 = x.reshape(b, s, g_cnt, self.in_features)
                return mx.concatenate([self.groups[i](x4[:, :, i, :]) for i in range(g_cnt)], axis=-1)
            if x.ndim == 4:
                ax = self._groups_axis
                if ax == 1 and int(x.shape[1]) == g_cnt:
                    return mx.stack([self.groups[i](x[:, i, :, :]) for i in range(g_cnt)], axis=1)
                if int(x.shape[2]) == g_cnt:
                    return mx.stack([self.groups[i](x[:, :, i, :]) for i in range(g_cnt)], axis=2)
                if int(x.shape[1]) == g_cnt:
                    return mx.stack([self.groups[i](x[:, i, :, :]) for i in range(g_cnt)], axis=1)
            raise ValueError(
                f"UTQMLXGroupedLinear unexpected input shape {tuple(int(d) for d in x.shape)} "
                f"for groups={g_cnt}, in={self.in_features}"
            )

    UTQMLXGroupedLinear.__module__ = "utq.mlx"
    UTQMLXGroupedLinear.__qualname__ = "UTQMLXGroupedLinear"
    _GROUPED_LINEAR_CLS = UTQMLXGroupedLinear
    return UTQMLXGroupedLinear


def _get_utq_mlx_f32_head_cls() -> type:
    """Lazily construct and cache `UTQMLXFloat32Head(mlx.nn.Module)` matching `ParallelHead` FP32 logits."""
    global _F32_HEAD_CLS
    if _F32_HEAD_CLS is not None:
        return _F32_HEAD_CLS

    mx, nn = _pkg()._require_mlx()

    class UTQMLXFloat32Head(nn.Module):
        """Thin wrapper over `UTQMLXLinear` preserving DS4.1 FP32 vocabulary logits."""

        def __init__(self, proj: Any) -> None:
            super().__init__()
            self.proj = proj
            self.in_features = proj.in_features
            self.out_features = proj.out_features

        def __call__(self, x: Any) -> Any:
            x32 = x if x.dtype == mx.float32 else x.astype(mx.float32)
            return self.proj(x32)

    UTQMLXFloat32Head.__module__ = "utq.mlx"
    UTQMLXFloat32Head.__qualname__ = "UTQMLXFloat32Head"
    _F32_HEAD_CLS = UTQMLXFloat32Head
    return UTQMLXFloat32Head


def bind_ds41_grouped_woa(
    mx: Any,
    model: Any,
    pending_woa: dict[str, dict[int, Any]],
    loaded_param_keys: set[str],
) -> None:
    """Finalize all collected DS4.1 `wo_a.{0..G-1}` UTQ projections into `UTQMLXGroupedLinear` modules."""
    if not pending_woa:
        return
    from mlx.utils import tree_flatten

    from .skeleton import _get_mlx_submodule, _set_mlx_submodule

    grp_cls = _get_utq_mlx_grouped_linear_cls()
    for mod_path, by_idx in pending_woa.items():
        target = _get_mlx_submodule(model, mod_path)
        if target is None or not hasattr(target, "weight"):
            raise KeyError(f"Grouped wo_a target {mod_path!r} not found in model skeleton")
        w_shape = tuple(int(d) for d in target.weight.shape)
        if len(w_shape) == 3:
            exp_g, exp_r, exp_k = w_shape
            g_axis = 1
        elif len(w_shape) == 2:
            exp_g = len(by_idx)
            exp_r = w_shape[0] // max(exp_g, 1)
            exp_k = w_shape[1]
            g_axis = 2
        else:
            raise ValueError(f"Unexpected wo_a skeleton weight shape {w_shape} at {mod_path!r}")
        if set(by_idx.keys()) != set(range(exp_g)):
            raise ValueError(
                f"Incomplete grouped wo_a projections at {mod_path!r}: got {sorted(by_idx)}, expected 0..{exp_g - 1}"
            )
        groups = [by_idx[i] for i in range(exp_g)]
        for i, lin in enumerate(groups):
            if (lin.out_features, lin.in_features) != (exp_r, exp_k):
                raise ValueError(
                    f"wo_a group {i} at {mod_path!r} shape {(lin.out_features, lin.in_features)} != {(exp_r, exp_k)}"
                )
        wrapped = grp_cls(groups, groups_axis=g_axis)
        _set_mlx_submodule(model, mod_path, wrapped)
        for k, v in tree_flatten(wrapped.parameters()):
            loaded_param_keys.add(f"{mod_path}.{k}")
            mx.eval(v)


_PATCHED_MOE_BASES: dict[type, type] = {}
_PATCHED_MLP_BASES: dict[type, type] = {}


def patch_ds41_vlm_utq_modules(model: Any, *, tok_dir: pathlib.Path | None = None) -> None:
    """Avoid unnecessary FP8 input fake-quant on `mlx-vlm` DS4.1 modules backed by UTQ projections."""
    lm = getattr(model, "language_model", None)
    if lm is None or getattr(model, "model_type", None) != "deepseek_v41":
        return
    if tok_dir is not None and (tok_dir / "tokenizer.json").is_file():
        cur_src = getattr(lm, "_engram_source", None)
        if cur_src is None or not (pathlib.Path(cur_src) / "tokenizer.json").is_file():
            lm._engram_source = tok_dir
    layers = getattr(lm, "layers", None)
    if not isinstance(layers, list):
        return
    mx, _ = _pkg()._require_mlx()
    from .linear import _UTQ_MLX_LINEAR_CLS
    from .moe import _UTQ_MLX_SWITCH_GLU_CLS
    from .per_expert import _UTQ_MLX_PER_EXPERT_CLS

    utq_moe_types = tuple(t for t in (_UTQ_MLX_SWITCH_GLU_CLS, _UTQ_MLX_PER_EXPERT_CLS) if t is not None)
    utq_lin_cls = _UTQ_MLX_LINEAR_CLS

    for layer in layers:
        ffn = getattr(layer, "ffn", None)
        if ffn is None:
            continue
        sw = getattr(ffn, "switch_mlp", None)
        if utq_moe_types and isinstance(sw, utq_moe_types) and type(ffn).__name__ == "DeepseekV41MoE":
            base = type(ffn)
            if not getattr(base, "_utq_patched_moe", False):
                sub_cls = _PATCHED_MOE_BASES.get(base)
                if sub_cls is None:

                    class _UTQDeepseekV41MoE(base):
                        _utq_patched_moe = True

                        def __call__(self, x: Any, image_mask: Any = None) -> Any:
                            inds, scores = self.gate(x, image_mask)
                            routed = (
                                self.switch_mlp(x, inds).astype(mx.float32)
                                * scores.astype(mx.float32)[..., None]
                            ).sum(axis=-2)
                            return (routed + self.shared_experts(x).astype(mx.float32)).astype(x.dtype)

                    sub_cls = _UTQDeepseekV41MoE
                    _PATCHED_MOE_BASES[base] = sub_cls
                ffn.__class__ = sub_cls
        sh = getattr(ffn, "shared_experts", None)
        if (
            utq_lin_cls is not None
            and sh is not None
            and type(sh).__name__ == "DeepseekV41MLP"
            and all(isinstance(getattr(sh, p, None), utq_lin_cls) for p in ("gate_proj", "up_proj", "down_proj"))
        ):
            base_sh = type(sh)
            if not getattr(base_sh, "_utq_patched_mlp", False):
                sub_sh = _PATCHED_MLP_BASES.get(base_sh)
                if sub_sh is None:
                    from mlx_vlm.models.deepseek_v41.language import _swiglu

                    class _UTQDeepseekV41MLP(base_sh):
                        _utq_patched_mlp = True

                        def __call__(self, x: Any) -> Any:
                            act = _swiglu(self.gate_proj(x), self.up_proj(x), self.swiglu_limit)
                            return self.down_proj(act.astype(x.dtype))

                    sub_sh = _UTQDeepseekV41MLP
                    _PATCHED_MLP_BASES[base_sh] = sub_sh
                sh.__class__ = sub_sh


__all__ = [
    "_get_offloaded_utq_engram_cls",
    "_get_utq_mlx_f32_head_cls",
    "_get_utq_mlx_grouped_linear_cls",
    "bind_ds41_grouped_woa",
    "expected_engram_layer_ids",
    "is_ds41_engram_key",
    "is_ds41_mtp_prefix",
    "load_safetensors_selected_mlx",
    "parse_woa_group_prefix",
    "patch_ds41_vlm_utq_modules",
    "prepare_mlx_engram_offload",
    "resolve_ds41_engram_shards",
    "translate_ds41_dense_prefix",
]
