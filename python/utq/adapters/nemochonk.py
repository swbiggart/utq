# SPDX-License-Identifier: Apache-2.0
"""utq.adapters.nemochonk — Streaming UTQ Adapter for Mistral 5 / NemoChonk Checkpoints.

Supports Mistral consolidated safetensors checkpoints (`params.json` +
`consolidated.safetensors.index.json`) carrying OCP MXFP4 (`U8` E2M1 nibbles +
`U8` E8M0 block-32 scales) latent `w1`/`w2` routed experts alongside BF16/MXFP4
dense projections across arbitrary NemoChonk geometries (Nano-95B, Flash-422B).
Anchors strictly on backbone `layers.<L>.*` keys (never aliasing `mtp_layers.*`
or `vision_encoder.*`). Compatibility: two-matrix (`w1`/`w2`) NemoChonk
checkpoints currently target `nemochonk_stream_runner.py` / TensorFold, whereas
`utq.vllm` currently expects 3-matrix `gate`/`up`/`down` MoE triplets.
"""
from __future__ import annotations

import contextlib
import json
import math
import pathlib
import re
import threading
from dataclasses import dataclass
from typing import Any, Collection, Iterator, Mapping

from .._core.paths import assert_contained_file, read_safetensors_header, require_safe_rel_path
from .base import QuantTarget, SafetensorsIndex, StreamingExpertWeight, dequantize_mxfp4_e2m1_e8m0

_BACKBONE_LAYER_RX = re.compile(r"^layers\.(\d+)\.")
_EXPERT_W1_RX = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.w1\.(weight|weight_packed)$")

# Canonical dense projection specs: (short_name, hessian_key, sign_group_suffix)
_NEMOCHONK_DENSE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("attention.wq", "attention.in", "attn_in"),
    ("attention.wk", "attention.in", "attn_in"),
    ("attention.wv", "attention.in", "attn_in"),
    ("attention.wo_gate", "attention.in", "attn_in"),
    ("attention.wo", "attention.wo", "attn_out"),
    ("ffn.ffn.w1", "ffn.w1", "ffn_w1"),
    ("ffn.ffn.w2", "ffn.w2", "ffn_w2"),
    ("shared_experts.w1", "shared_experts.w1", "sh_w1"),
    ("shared_experts.w2", "shared_experts.w2", "sh_w2"),
)
_KNOWN_NEMOCHONK_DENSE_NAMES: frozenset[str] = frozenset(s[0] for s in _NEMOCHONK_DENSE_SPECS)


@dataclass(frozen=True)
class NemoChonkBlockSpec:
    """One hybrid decoder block parsed from `params.json` `hybrid_layer_pattern`."""

    block_idx: int
    mixer: str  # "gdp" or "dsa"
    mixer_sub: int
    ffn: str  # "none", "dense", or "moe"
    ffn_sub: int  # dense FFN: own sublayer idx; shortcut MoE: mixer_sub; none: -1
    has_indexer: bool = False
    use_sparse: bool = False
    gdp_idx: int = -1
    dsa_idx: int = -1
    moe_idx: int = -1


@dataclass(frozen=True)
class NemoChonkConfig:
    """Declarative NemoChonk architecture geometry parsed from `params.json`."""

    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    norm_eps: float
    vocab_size: int
    max_position_embeddings: int
    clamp_scale: float
    unemb_logits_in_fp32: bool
    hybrid_layer_pattern: str
    num_residuals: int
    max_forget: float
    gdp_heads: int
    gdp_qk_dim: int
    gdp_v_dim: int
    gdp_conv: int
    gdp_householder: int
    gdp_decay_lower_bound: float
    dsa_topk: int
    ix_heads: int
    ix_dim: int
    ix_norm_eps: float
    fp8_indexer: bool
    fp8_kv_cache: bool
    num_experts: int
    num_experts_per_tok: int
    routed_scale: float
    expert_hidden_dim: int
    expert_latent_dim: int
    num_shared_experts: int
    router_bias_on_logits: bool
    shortcut_moe: bool
    experts_fake_quant: str | None
    blocks: tuple[NemoChonkBlockSpec, ...]
    num_gdp: int
    num_dsa: int
    num_moe: int
    num_dense_ffn: int

    @property
    def gdp_q_dim(self) -> int:
        return self.gdp_heads * self.gdp_qk_dim

    @property
    def gdp_k_dim(self) -> int:
        return self.gdp_heads * self.gdp_householder * self.gdp_qk_dim

    @property
    def gdp_v_dim_total(self) -> int:
        return self.gdp_heads * self.gdp_householder * self.gdp_v_dim

    @property
    def gdp_out_dim(self) -> int:
        return self.gdp_heads * self.gdp_v_dim

    @property
    def dsa_q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def dsa_kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def ix_weight_scale(self) -> float:
        return 1.0 / math.sqrt(float(self.ix_dim * self.ix_heads))

    def moe_sublayers(self) -> list[int]:
        return [b.ffn_sub for b in self.blocks if b.ffn == "moe"]

    def dense_ffn_sublayers(self) -> list[int]:
        return [b.ffn_sub for b in self.blocks if b.ffn == "dense"]


def _req_pos_int(obj: Mapping[str, Any], key: str, default: int | None = None) -> int:
    val = obj.get(key, default)
    if val is None or isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"NemoChonk params.json field {key!r} must be a positive integer, got {val!r}")
    return int(val)


def _opt_float(obj: Mapping[str, Any], key: str, default: float) -> float:
    val = obj.get(key)
    if val is None:
        return float(default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"NemoChonk params.json field {key!r} must be numeric or null, got {val!r}")
    return float(val)


def _opt_bool(obj: Mapping[str, Any], key: str, default: bool) -> bool:
    val = obj.get(key)
    if val is None:
        return bool(default)
    if not isinstance(val, bool):
        raise ValueError(f"NemoChonk params.json field {key!r} must be boolean, got {val!r}")
    return val


def _parse_pattern_blocks(
    pattern: str, sharing_tokens: list[str] | None
) -> tuple[tuple[NemoChonkBlockSpec, ...], int, int, int, int]:
    blocks_mut: list[dict[str, Any]] = []
    n_gdp = n_dsa = n_moe = n_dense = 0
    for sub, ch in enumerate(pattern):
        if ch == "M":
            blocks_mut.append(
                {"block_idx": len(blocks_mut), "mixer": "gdp", "mixer_sub": sub, "ffn": "none", "ffn_sub": -1, "gdp_idx": n_gdp}
            )
            n_gdp += 1
        elif ch == "*":
            has_ix = use_sp = True
            if sharing_tokens is not None and sub < len(sharing_tokens):
                tok = sharing_tokens[sub].strip()
                use_sp = tok in ("full", "shared")
                has_ix = tok == "full"
            blocks_mut.append(
                {
                    "block_idx": len(blocks_mut), "mixer": "dsa", "mixer_sub": sub,
                    "ffn": "none", "ffn_sub": -1, "has_indexer": has_ix, "use_sparse": use_sp, "dsa_idx": n_dsa,
                }
            )
            n_dsa += 1
        elif ch == "-":
            if not blocks_mut or blocks_mut[-1]["ffn"] != "none":
                raise ValueError(f"Invalid dense FFN '-' at sublayer {sub} in hybrid_layer_pattern")
            blocks_mut[-1]["ffn"] = "dense"
            blocks_mut[-1]["ffn_sub"] = sub
            n_dense += 1
        elif ch == "E":
            if not blocks_mut or blocks_mut[-1]["ffn"] != "none":
                raise ValueError(f"Invalid MoE 'E' at sublayer {sub} in hybrid_layer_pattern")
            blocks_mut[-1]["ffn"] = "moe"
            # Shortcut MoE weights live under the preceding mixer's sublayer index.
            blocks_mut[-1]["ffn_sub"] = blocks_mut[-1]["mixer_sub"]
            blocks_mut[-1]["moe_idx"] = n_moe
            n_moe += 1
        else:
            raise ValueError(f"Unknown hybrid_layer_pattern symbol {ch!r} at sublayer {sub}")
    return tuple(NemoChonkBlockSpec(**b) for b in blocks_mut), n_gdp, n_dsa, n_moe, n_dense


def parse_nemochonk_params(raw: Mapping[str, Any]) -> NemoChonkConfig:
    """Parse and validate a Mistral 5 / NemoChonk `params.json` dictionary."""
    if not isinstance(raw, Mapping):
        raise ValueError("NemoChonk params.json root must be a JSON object")

    n_layers = _req_pos_int(raw, "n_layers")
    pattern = raw.get("hybrid_layer_pattern")
    if not isinstance(pattern, str) or len(pattern) != n_layers:
        raise ValueError(f"NemoChonk hybrid_layer_pattern must be a str of len n_layers={n_layers}")

    gdp = raw.get("gdp")
    if not isinstance(gdp, Mapping):
        raise ValueError("NemoChonk params.json missing required 'gdp' section")
    gdp_heads = _req_pos_int(gdp, "n_qk_heads")
    if _req_pos_int(gdp, "n_v_heads", gdp_heads) != gdp_heads:
        raise ValueError("NemoChonk gdp n_v_heads must equal n_qk_heads")
    decay_lb = -1e30
    if isinstance(gdp.get("decay"), Mapping) and gdp["decay"].get("lower_bound") is not None:
        decay_lb = _opt_float(gdp["decay"], "lower_bound", decay_lb)
    if gdp.get("decay_lower_bound") is not None:
        decay_lb = _opt_float(gdp, "decay_lower_bound", decay_lb)

    wr = raw["residual"].get("wide_residual") if isinstance(raw.get("residual"), Mapping) else None
    num_residuals = _req_pos_int(wr, "num_residuals", 3) if isinstance(wr, Mapping) else 3
    ret = wr.get("retention") if isinstance(wr, Mapping) else None
    max_forget = _opt_float(ret, "max_forget", 0.1) if isinstance(ret, Mapping) else 0.1

    dsa = raw.get("dsa") if isinstance(raw.get("dsa"), Mapping) else {}
    sharing_raw = dsa.get("sharing")
    sharing_tokens = sharing_raw.split(",") if isinstance(sharing_raw, str) else None

    moe = raw.get("moe")
    if not isinstance(moe, Mapping):
        raise ValueError("NemoChonk params.json missing required 'moe' section")
    rb_space = moe.get("router_bias_space")
    efq_raw = moe.get("experts_fake_quant")

    blocks, n_gdp, n_dsa, n_moe, n_dense = _parse_pattern_blocks(pattern, sharing_tokens)
    return NemoChonkConfig(
        dim=_req_pos_int(raw, "dim"),
        n_layers=n_layers,
        head_dim=_req_pos_int(raw, "head_dim"),
        hidden_dim=_req_pos_int(raw, "hidden_dim"),
        n_heads=_req_pos_int(raw, "n_heads"),
        n_kv_heads=_req_pos_int(raw, "n_kv_heads", 1),
        norm_eps=_opt_float(raw, "norm_eps", 1e-5),
        vocab_size=_req_pos_int(raw, "vocab_size"),
        max_position_embeddings=_req_pos_int(raw, "max_position_embeddings", 1048576),
        clamp_scale=_opt_float(raw, "squared_relu_tanh_clamp_scale", 16.0),
        unemb_logits_in_fp32=_opt_bool(raw, "unemb_logits_in_fp32", True),
        hybrid_layer_pattern=pattern,
        num_residuals=num_residuals,
        max_forget=max_forget,
        gdp_heads=gdp_heads,
        gdp_qk_dim=_req_pos_int(gdp, "qk_head_dim"),
        gdp_v_dim=_req_pos_int(gdp, "v_head_dim"),
        gdp_conv=_req_pos_int(gdp, "conv_kernel_size", 4),
        gdp_householder=_req_pos_int(gdp, "num_householder", 3),
        gdp_decay_lower_bound=decay_lb,
        dsa_topk=_req_pos_int(dsa, "topk", 2048),
        ix_heads=_req_pos_int(dsa, "n_heads", 4),
        ix_dim=_req_pos_int(dsa, "head_dim", 128),
        ix_norm_eps=_opt_float(dsa, "norm_eps", 1e-6),
        fp8_indexer=_opt_bool(dsa, "fp8_indexer", True),
        fp8_kv_cache=_opt_bool(dsa, "fp8_kv_cache", True),
        num_experts=_req_pos_int(moe, "num_experts"),
        num_experts_per_tok=_req_pos_int(moe, "num_experts_per_tok"),
        routed_scale=_opt_float(moe, "routed_scale", 1.0),
        expert_hidden_dim=_req_pos_int(moe, "expert_hidden_dim"),
        expert_latent_dim=_req_pos_int(moe, "expert_latent_dim"),
        num_shared_experts=int(moe.get("num_shared_experts", 1)),
        router_bias_on_logits=isinstance(rb_space, str) and rb_space == "logit",
        shortcut_moe=_opt_bool(moe, "shortcut_moe_pos1", True),
        experts_fake_quant=str(efq_raw) if efq_raw is not None else None,
        blocks=blocks,
        num_gdp=n_gdp,
        num_dsa=n_dsa,
        num_moe=n_moe,
        num_dense_ffn=n_dense,
    )


def load_nemochonk_params(model_dir: str | pathlib.Path) -> NemoChonkConfig:
    """Load and parse `params.json` from `model_dir` using contained path checks."""
    mdir = pathlib.Path(model_dir)
    p = assert_contained_file(mdir, "params.json", "NemoChonkAdapter")
    if p is None:
        raise FileNotFoundError(f"Missing params.json under {mdir}")
    return parse_nemochonk_params(json.loads(p.read_text(encoding="utf-8")))


def is_nemochonk_model_dir(model_dir: str | pathlib.Path) -> bool:
    """Return True iff `model_dir` is a Mistral 5 / NemoChonk checkpoint with MXFP4 w1/w2 experts."""
    mdir = pathlib.Path(model_dir)
    if not mdir.is_dir():
        return False
    p = assert_contained_file(mdir, "params.json", "NemoChonkAdapter")
    if p is None:
        return False
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not (
        isinstance(raw, dict)
        and isinstance(raw.get("hybrid_layer_pattern"), str)
        and isinstance(raw.get("gdp"), dict)
        and isinstance(raw.get("moe"), dict)
    ):
        return False
    has_idx = (
        assert_contained_file(mdir, "consolidated.safetensors.index.json", "NemoChonkAdapter") is not None
        or assert_contained_file(mdir, "model.safetensors.index.json", "NemoChonkAdapter") is not None
        or any(mdir.glob("*.safetensors"))
    )
    if not has_idx:
        return False
    moe_cfg = raw["moe"]
    conv_cfg = raw.get("converted") if isinstance(raw.get("converted"), dict) else {}
    if str(moe_cfg.get("experts_fake_quant", "")).lower() == "mxfp4" or bool(conv_cfg.get("PackMxfp4RoutedExperts")):
        return True
    idx_p = assert_contained_file(mdir, "consolidated.safetensors.index.json", "NemoChonkAdapter")
    if idx_p is not None:
        try:
            wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
            return any(k.endswith(".w1.weight_scale") and ".experts." in k for k in wm)
        except Exception:
            return False
    return True


class ConsolidatedSafetensorsIndex(SafetensorsIndex):
    """Streaming safetensors reader supporting `consolidated.safetensors.index.json` + MXFP4."""

    def __init__(self, model_dir: str | pathlib.Path):
        self.model_dir = pathlib.Path(model_dir)
        self.weight_block_size: tuple[int, int] | None = None
        self._hdr_lock = threading.Lock()
        self._shard_headers: dict[str, dict[str, Any]] = {}

        idx_path = assert_contained_file(
            self.model_dir, "consolidated.safetensors.index.json", "ConsolidatedSafetensorsIndex"
        ) or assert_contained_file(self.model_dir, "model.safetensors.index.json", "ConsolidatedSafetensorsIndex")
        if idx_path is not None:
            raw_map = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(raw_map, dict):
                raise ValueError(f"Invalid weight_map in {idx_path}")
            for shard_rel in sorted({str(v) for v in raw_map.values()}):
                require_safe_rel_path(self.model_dir, shard_rel, "ConsolidatedSafetensorsIndex")
            self.weight_map: dict[str, str] = {str(k): str(v) for k, v in raw_map.items()}
            return

        single = assert_contained_file(
            self.model_dir, "consolidated.safetensors", "ConsolidatedSafetensorsIndex"
        ) or assert_contained_file(self.model_dir, "model.safetensors", "ConsolidatedSafetensorsIndex")
        shards = (
            [single]
            if single is not None
            else [
                require_safe_rel_path(self.model_dir, sp.name, "ConsolidatedSafetensorsIndex")
                for sp in sorted(self.model_dir.glob("*.safetensors"))
            ]
        )
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found under {self.model_dir}")
        self.weight_map = {}
        for sh in shards:
            hdr, _, _ = read_safetensors_header(sh)
            self._shard_headers[sh.name] = hdr
            for k in hdr:
                if k != "__metadata__":
                    self.weight_map[k] = sh.name

    def _dequant_tensor_f32(
        self,
        name: str,
        t: Any,
        *,
        device: str = "cpu",
        expert_slice: tuple[int, int] | None = None,
        full_expert_dim: int | None = None,
        open_shards: dict[str, Any] | None = None,
        exit_stack: contextlib.ExitStack | None = None,
    ) -> Any:
        import torch

        if t.dtype in (torch.int8, torch.uint8):
            scale_cands = (
                name.replace(".weight_packed", ".weight_scale"),
                name.replace(".weight", ".weight_scale"),
                f"{name}.scale",
                name.replace(".weight", ".scale"),
                f"{name}_scale",
            )
            for cand in scale_cands:
                if cand != name and self.has(cand):
                    sc = self.load_tensor(cand, device=device, open_shards=open_shards, exit_stack=exit_stack)
                    return dequantize_mxfp4_e2m1_e8m0(t, sc)
            raise KeyError(f"Packed MXFP4 tensor {name!r} missing required scale companion ({scale_cands})")

        return super()._dequant_tensor_f32(
            name, t, device=device, expert_slice=expert_slice,
            full_expert_dim=full_expert_dim, open_shards=open_shards, exit_stack=exit_stack,
        )


def _normalize_nemochonk_exclude_proj(raw: str | Collection[str] | None) -> tuple[str, ...]:
    if not raw:
        return ()
    parts = [p.strip() for p in raw.split(",")] if isinstance(raw, str) else [str(p).strip() for p in raw]
    cleaned = sorted({p for p in parts if p})
    unknown = [p for p in cleaned if p not in _KNOWN_NEMOCHONK_DENSE_NAMES]
    if unknown:
        valid = ", ".join(sorted(_KNOWN_NEMOCHONK_DENSE_NAMES))
        raise ValueError(f"Unknown NemoChonk exclude_proj target(s) {unknown}; expected subset of: {valid}")
    return tuple(cleaned)


class NemoChonkAdapter:
    """Streaming adapter for two-matrix (`w1`/`w2`) NemoChonk checkpoints (targets `nemochonk_stream_runner.py` / TensorFold; `utq.vllm` expects 3-matrix `gate`/`up`/`down` MoE triplets)."""

    name = "nemochonk"

    def __init__(
        self,
        model_dir: str | pathlib.Path,
        scope: str = "auto",
        exclude_proj: tuple[str, ...] | list[str] | None = None,
    ):
        if scope not in ("auto", "experts", "dense", "all"):
            raise ValueError(f"Unsupported scope: {scope!r} (expected one of 'auto', 'experts', 'dense', 'all')")
        self.model_dir = pathlib.Path(model_dir)
        self.nc_config = load_nemochonk_params(self.model_dir)
        params_p = assert_contained_file(self.model_dir, "params.json", "NemoChonkAdapter")
        self.config: dict[str, Any] = json.loads(params_p.read_text(encoding="utf-8")) if params_p is not None else {}
        self.index = ConsolidatedSafetensorsIndex(self.model_dir)
        self.scope = scope
        self.exclude_proj = _normalize_nemochonk_exclude_proj(exclude_proj)
        self._keys = set(self.index.keys())
        self.layer_prefix = "layers"
        self._layer_ids = sorted(
            {
                int(m.group(1))
                for k in self._keys
                if (m := _BACKBONE_LAYER_RX.match(k)) and 0 <= int(m.group(1)) < self.nc_config.n_layers
            }
        )
        self._moe_layer_set = {lid for lid in self._layer_ids if self._has_moe_layer(lid)}

    def _has_moe_layer(self, layer_idx: int) -> bool:
        pfx = f"layers.{layer_idx}.experts."
        return any(k.startswith(pfx) and (k.endswith(".w1.weight") or k.endswith(".w1.weight_packed")) for k in self._keys)

    def _has_dense_targets(self, layer_idx: int) -> bool:
        base = f"layers.{layer_idx}"
        return any(
            short_name not in self.exclude_proj
            and (f"{base}.{short_name}.weight" in self._keys or f"{base}.{short_name}.weight_packed" in self._keys)
            for short_name, _, _ in _NEMOCHONK_DENSE_SPECS
        )

    def layer_indices(self) -> list[int]:
        if self.scope == "experts":
            return [lid for lid in self._layer_ids if lid in self._moe_layer_set]
        if self.scope == "dense":
            return [lid for lid in self._layer_ids if self._has_dense_targets(lid)]
        return list(self._layer_ids)

    def _collect_expert_keys(self, layer_idx: int) -> tuple[list[str], list[str]]:
        cfg = self.nc_config
        expected_e = cfg.num_experts
        w1_hits = {
            int(m.group(2)): k
            for k in self._keys
            if (m := _EXPERT_W1_RX.match(k)) and int(m.group(1)) == layer_idx
        }
        if not w1_hits:
            return [], []
        if len(w1_hits) != expected_e or sorted(w1_hits.keys()) != list(range(expected_e)):
            raise ValueError(
                f"Layer {layer_idx} routed experts mismatch: found {len(w1_hits)} (expected 0..{expected_e - 1})"
            )
        w1_keys: list[str] = []
        w2_keys: list[str] = []
        for e in range(expected_e):
            k1 = w1_hits[e]
            wsuf = "weight_packed" if k1.endswith(".weight_packed") else "weight"
            k2 = f"layers.{layer_idx}.experts.{e}.w2.{wsuf}"
            if k2 not in self._keys:
                raise KeyError(f"Layer {layer_idx} expert {e} missing companion weight {k2!r}")
            for proj, key in (("w1", k1), ("w2", k2)):
                dt, _ = self.index.tensor_meta(key)
                sc_key = f"layers.{layer_idx}.experts.{e}.{proj}.weight_scale"
                if dt in ("U8", "I8") and sc_key not in self._keys:
                    raise KeyError(f"Layer {layer_idx} expert {e} missing MXFP4 scale {sc_key!r}")
            w1_keys.append(k1)
            w2_keys.append(k2)

        sh1 = self.index.dequant_shape(w1_keys[0])
        sh2 = self.index.dequant_shape(w2_keys[0])
        if sh1 != (cfg.expert_hidden_dim, cfg.expert_latent_dim):
            raise ValueError(f"Layer {layer_idx} w1 shape {sh1} != params.json {(cfg.expert_hidden_dim, cfg.expert_latent_dim)}")
        if sh2 != (cfg.expert_latent_dim, cfg.expert_hidden_dim):
            raise ValueError(f"Layer {layer_idx} w2 shape {sh2} != params.json {(cfg.expert_latent_dim, cfg.expert_hidden_dim)}")
        return w1_keys, w2_keys

    def _iter_moe_targets(self, layer_idx: int) -> Iterator[QuantTarget]:
        w1_keys, w2_keys = self._collect_expert_keys(layer_idx)
        if not w1_keys:
            return
        yield QuantTarget(
            prefix=f"layers.{layer_idx}.experts.w1",
            weight=StreamingExpertWeight.from_expert_keys(self.index, w1_keys),
            hessian_key="w1",
            shared_hessian=False,
            sign_group=f"L{layer_idx}_w1",
        )
        yield QuantTarget(
            prefix=f"layers.{layer_idx}.experts.w2",
            weight=StreamingExpertWeight.from_expert_keys(self.index, w2_keys),
            hessian_key="w2",
            shared_hessian=False,
            sign_group=f"L{layer_idx}_w2",
        )

    def _iter_dense_targets(self, layer_idx: int, *, allow_empty: bool = False) -> Iterator[QuantTarget]:
        base = f"layers.{layer_idx}"
        is_gdp = f"{base}.attention.wo_gate.weight" in self._keys or f"{base}.attention.wo_gate.weight_packed" in self._keys
        found_any = False
        for short_name, hkey, sg_suf in _NEMOCHONK_DENSE_SPECS:
            if short_name in self.exclude_proj:
                continue
            src_key = (
                f"{base}.{short_name}.weight"
                if f"{base}.{short_name}.weight" in self._keys
                else (f"{base}.{short_name}.weight_packed" if f"{base}.{short_name}.weight_packed" in self._keys else None)
            )
            if src_key is None:
                continue
            w = self.index.load_dequant_f32(src_key)
            if w.ndim != 2:
                del w
                continue
            found_any = True
            if sg_suf == "attn_in":
                sg = f"L{layer_idx}_{'gdp' if is_gdp else 'dsa'}_in"
            elif sg_suf == "attn_out":
                sg = f"L{layer_idx}_{'gdp' if is_gdp else 'dsa'}_out"
            else:
                sg = f"L{layer_idx}_{sg_suf}"
            tgt = QuantTarget(prefix=f"{base}.{short_name}", weight=w, hessian_key=hkey, shared_hessian=True, sign_group=sg)
            del w
            yield tgt
            del tgt
        if not found_any and not allow_empty:
            raise RuntimeError(f"NemoChonkAdapter found 0 dense linear targets in layer {layer_idx}")

    def iter_quant_targets(self, layer_idx: int) -> Iterator[QuantTarget]:
        is_moe = layer_idx in self._moe_layer_set
        if self.scope == "all":
            found = False
            if is_moe:
                for tgt in self._iter_moe_targets(layer_idx):
                    found = True
                    yield tgt
            for tgt in self._iter_dense_targets(layer_idx, allow_empty=True):
                found = True
                yield tgt
            if not found:
                raise RuntimeError(f"NemoChonkAdapter found 0 quant targets in layer {layer_idx}")
            return
        if self.scope == "experts" or (self.scope == "auto" and is_moe):
            found = False
            for tgt in self._iter_moe_targets(layer_idx):
                found = True
                yield tgt
            if not found:
                raise RuntimeError(f"NemoChonkAdapter found 0 MoE targets in layer {layer_idx}")
            return
        yield from self._iter_dense_targets(layer_idx)


__all__ = [
    "ConsolidatedSafetensorsIndex",
    "NemoChonkAdapter",
    "NemoChonkBlockSpec",
    "NemoChonkConfig",
    "is_nemochonk_model_dir",
    "load_nemochonk_params",
    "parse_nemochonk_params",
]
