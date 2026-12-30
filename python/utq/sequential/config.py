# SPDX-License-Identifier: Apache-2.0
"""Configuration, diagnostics, sign-seed resolution, and trajectory provenance helpers for `utq.sequential`."""
from __future__ import annotations

import hashlib
import math
import pathlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from utq._core.compat import canonical_json_bytes
from utq._core.paths import write_json_atomic
from utq._core.shard import derive_layer_su_seed

HEAL_META_MODE = "utq_heal_mode"
HEAL_META_SIG = "utq_heal_sig"
HEAL_META_SOURCE_TAG = "utq_heal_source_encoder_tag"
HEAL_META_SOURCE_SHA256 = "utq_heal_source_shard_sha256"
HEAL_META_CAL_SIG = "utq_heal_cal_sig"

HEAL_META_ALLOWLIST: frozenset[str] = frozenset({
    HEAL_META_MODE,
    HEAL_META_SIG,
    HEAL_META_SOURCE_TAG,
    HEAL_META_SOURCE_SHA256,
    HEAL_META_CAL_SIG,
})

VALID_SEQUENTIAL_MODES: frozenset[str] = frozenset({
    "sequential",
    "heal",
    "heal_scales_only",
    "band_anchor",
    "legacy_parity",
})
VALID_SIGN_SEED_MODES: frozenset[str] = frozenset({"pipeline", "calibrate", "preserve"})
VALID_SCALE_REFIT_MODES: frozenset[str] = frozenset({"cross_gram", "target_h", "ref_h"})

_LAYER_PREFIX_STRIP_RX = re.compile(r"^(?:[A-Za-z0-9_.]+\.)?layers\.\d+\.")

_PIPELINE_SIGN_TAGS: dict[str, str] = {
    "self_attn.q_proj": "qkv",
    "self_attn.qkv_proj": "qkv",
    "self_attn.gate_proj": "qkv",
    "self_attn.k_proj": "qkv",
    "self_attn.v_proj": "qkv",
    "self_attn.q_a_proj": "qkv",
    "self_attn.kv_a_proj_with_mqa": "qkv",
    "self_attn.q_b_proj": "qb",
    "self_attn.kv_b_proj": "kvb",
    "self_attn.o_proj": "o",
    "linear_attn.in_proj_qkv": "lin_in",
    "linear_attn.in_proj_z": "lin_in",
    "linear_attn.out_proj": "lin_out",
    "mlp.gate_proj": "gu",
    "mlp.gate_up_proj": "gu",
    "mlp.up_proj": "gu",
    "mlp.down_proj": "dn",
    "mlp.shared_expert.gate_proj": "sh_gu",
    "mlp.shared_expert.up_proj": "sh_gu",
    "mlp.shared_expert.down_proj": "sh_dn",
    "mlp.shared_experts.gate_proj": "sh_gu",
    "mlp.shared_experts.up_proj": "sh_gu",
    "mlp.shared_experts.down_proj": "sh_dn",
    "ffn.shared_expert.gate_proj": "sh_gu",
    "ffn.shared_expert.up_proj": "sh_gu",
    "ffn.shared_expert.down_proj": "sh_dn",
    "ffn.shared_experts.gate_proj": "sh_gu",
    "ffn.shared_experts.up_proj": "sh_gu",
    "ffn.shared_experts.down_proj": "sh_dn",
}

_CALIBRATE_SIGN_TAGS: dict[str, str] = {
    "self_attn.q_proj": "attn_in",
    "self_attn.qkv_proj": "attn_in",
    "self_attn.gate_proj": "attn_in",
    "self_attn.k_proj": "attn_in",
    "self_attn.v_proj": "attn_in",
    "self_attn.q_a_proj": "attn_in",
    "self_attn.kv_a_proj_with_mqa": "attn_in",
    "self_attn.q_b_proj": "attn_qb",
    "self_attn.kv_b_proj": "attn_kvb",
    "self_attn.o_proj": "attn_out",
    "linear_attn.in_proj_qkv": "lin_in",
    "linear_attn.in_proj_z": "lin_in",
    "linear_attn.out_proj": "lin_out",
    "mlp.gate_proj": "mlp_in",
    "mlp.gate_up_proj": "mlp_in",
    "mlp.up_proj": "mlp_in",
    "mlp.down_proj": "mlp_dn",
    "mlp.shared_expert.gate_proj": "sh_gu",
    "mlp.shared_expert.up_proj": "sh_gu",
    "mlp.shared_expert.down_proj": "sh_dn",
    "mlp.shared_experts.gate_proj": "shared_in",
    "mlp.shared_experts.up_proj": "shared_in",
    "mlp.shared_experts.down_proj": "shared_dn",
    "ffn.shared_expert.gate_proj": "shared_in",
    "ffn.shared_expert.up_proj": "shared_in",
    "ffn.shared_expert.down_proj": "shared_dn",
    "ffn.shared_experts.gate_proj": "shared_in",
    "ffn.shared_experts.up_proj": "shared_in",
    "ffn.shared_experts.down_proj": "shared_dn",
}


def _check_finite_ge(name: str, val: float, lo: float) -> None:
    if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < lo:
        raise ValueError(f"{name} must be finite and >= {lo}, got {val!r}")


@dataclass(frozen=True)
class QepHyperparams:
    """Hyperparameters controlling sequential QEP updates and cross-Gram / Gram-free scale refit."""

    alpha: float = 0.25
    alpha_gdn: float | None = 0.15
    lambda_rel: float = 0.05
    n0: float = 200.0
    shrink_alpha: float = 200.0
    scale_shrink_n0: float = 50.0
    scale_clip_min: float = 0.5
    scale_clip_max: float = 2.0
    post_act_up_refit: bool = False
    sign_seed_mode: str = "pipeline"
    scale_refit_mode: str = "cross_gram"
    alpha_moe: float | None = None
    alpha_down: float | None = None
    pool_moe_c: bool = False
    weight_by_routing: bool = False
    max_step_rel: float | None = 0.15

    def __post_init__(self) -> None:
        _check_finite_ge("alpha", self.alpha, 0.0)
        if self.alpha_gdn is not None:
            _check_finite_ge("alpha_gdn", self.alpha_gdn, 0.0)
        if self.alpha_moe is not None:
            _check_finite_ge("alpha_moe", self.alpha_moe, 0.0)
        if self.alpha_down is not None:
            _check_finite_ge("alpha_down", self.alpha_down, 0.0)
        if not isinstance(self.pool_moe_c, bool):
            raise ValueError(f"pool_moe_c must be a bool, got {self.pool_moe_c!r}")
        if not isinstance(self.weight_by_routing, bool):
            raise ValueError(f"weight_by_routing must be a bool, got {self.weight_by_routing!r}")
        if self.max_step_rel is not None and (
            isinstance(self.max_step_rel, bool)
            or not math.isfinite(float(self.max_step_rel))
            or float(self.max_step_rel) <= 0.0
        ):
            raise ValueError(f"max_step_rel must be finite and > 0 (or None), got {self.max_step_rel!r}")
        if isinstance(self.lambda_rel, bool) or not math.isfinite(self.lambda_rel) or self.lambda_rel <= 0.0:
            raise ValueError(f"lambda_rel must be finite and > 0, got {self.lambda_rel!r}")
        _check_finite_ge("n0", self.n0, 0.0)
        _check_finite_ge("shrink_alpha", self.shrink_alpha, 0.0)
        _check_finite_ge("scale_shrink_n0", self.scale_shrink_n0, 0.0)
        if (
            not math.isfinite(self.scale_clip_min)
            or not math.isfinite(self.scale_clip_max)
            or self.scale_clip_min <= 0.0
            or self.scale_clip_min > 1.0
            or self.scale_clip_max < 1.0
        ):
            raise ValueError(
                f"Invalid scale clip bounds [{self.scale_clip_min}, {self.scale_clip_max}] "
                "(expected 0 < min <= 1.0 <= max)"
            )
        if self.sign_seed_mode not in VALID_SIGN_SEED_MODES:
            raise ValueError(
                f"Unsupported sign_seed_mode={self.sign_seed_mode!r} "
                f"(expected one of {sorted(VALID_SIGN_SEED_MODES)})"
            )
        if self.scale_refit_mode not in VALID_SCALE_REFIT_MODES:
            raise ValueError(
                f"Unsupported scale_refit_mode={self.scale_refit_mode!r} "
                f"(expected one of {sorted(VALID_SCALE_REFIT_MODES)})"
            )

    def effective_alpha(self, *, is_gdn: bool = False, role: str | None = None) -> float:
        """Return effective QEP step size (`alpha_down`/`alpha_moe` override experts; `alpha_gdn` for GDN)."""
        if role == "down" and self.alpha_down is not None:
            return float(self.alpha_down)
        if role in ("gate", "up", "down", "moe") and self.alpha_moe is not None:
            return float(self.alpha_moe)
        if is_gdn and self.alpha_gdn is not None:
            return float(self.alpha_gdn)
        return float(self.alpha)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SequentialConfig:
    """Top-level configuration for dual-stream sequential quantization and post-mix healing."""

    mode: str = "sequential"
    hyperparams: QepHyperparams = field(default_factory=QepHyperparams)
    apply_int8_aux_in_student: bool = True
    vram_reserve_bytes: int = 6 * (1024**3)
    anchor_id: str = ""
    disable_legacy_reuse: bool = True
    forward_batch_size: int = 1
    deterministic: bool = False
    seed: int = 0x55545131

    def __post_init__(self) -> None:
        if self.mode not in VALID_SEQUENTIAL_MODES:
            raise ValueError(f"Unsupported mode={self.mode!r} (expected one of {sorted(VALID_SEQUENTIAL_MODES)})")
        if isinstance(self.vram_reserve_bytes, bool) or int(self.vram_reserve_bytes) < 0:
            raise ValueError(f"vram_reserve_bytes must be >= 0, got {self.vram_reserve_bytes!r}")
        if isinstance(self.forward_batch_size, bool) or int(self.forward_batch_size) < 1:
            raise ValueError(f"forward_batch_size must be an integer >= 1, got {self.forward_batch_size!r}")
        if not isinstance(self.deterministic, bool):
            raise ValueError(f"deterministic must be a bool, got {self.deterministic!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")


def assert_legacy_reuse_disabled(
    cfg: SequentialConfig,
    *,
    legacy_pool_dir: Any = None,
    legacy_resume: bool = False,
) -> None:
    """Fail closed if a sequential run attempts to read from a legacy non-sequential shard pool."""
    if cfg.mode == "legacy_parity":
        return
    if not cfg.disable_legacy_reuse:
        raise ValueError(f"Sequential mode={cfg.mode!r} requires disable_legacy_reuse=True")
    if legacy_pool_dir is not None or legacy_resume:
        raise ValueError(
            f"Sequential mode={cfg.mode!r} forbids legacy non-sequential shard pool reuse "
            f"(legacy_pool_dir={legacy_pool_dir!r}, legacy_resume={legacy_resume!r})"
        )


@dataclass
class LayerDiagnostics:
    """Per-layer activation drift, routing divergence, QEP step, scale refit, and resource telemetry."""

    layer_idx: int
    layer_type: str = "unknown"
    routing_flip_rate: float = 0.0
    slot_disagreement_rate: float = 0.0
    token_route_change_rate: float = 0.0
    top8_overlap_mean: float = 1.0
    routing_weight_l1_drift: float = 0.0
    missing_teacher_mass: float = 0.0
    min_expert_hits: float = 0.0
    mean_expert_hits: float = 0.0
    zero_hit_experts: int = 0
    c_over_h_norm: float = 0.0
    qep_step_rel_norm: float = 0.0
    scale_beta_clip_rate: float = 0.0
    scale_beta_reject_rate: float = 0.0
    scale_beta_min: float = 1.0
    scale_beta_max: float = 1.0
    elapsed_s: float = 0.0
    stream_bytes_cpu: int = 0
    peak_rss_gib: float = 0.0
    accum_device: str = "cpu"
    qep_step_rel_max: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryManifest:
    """Serializable provenance manifest binding sequential trajectory, anchor shards, and diagnostics."""

    mode: str
    engine_source_hash: str
    base_cal_hfp: str
    hyperparams: dict[str, Any]
    anchor_id: str = ""
    anchor_upstream_shas: dict[str, str] = field(default_factory=dict)
    layer_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    deterministic: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": "utq.sequential.v1",
            "mode": self.mode,
            "engine_source_hash": self.engine_source_hash,
            "base_cal_hfp": self.base_cal_hfp,
            "hyperparams": dict(self.hyperparams),
            "anchor_id": self.anchor_id,
            "anchor_upstream_shas": dict(sorted(self.anchor_upstream_shas.items())),
            "layer_diagnostics": list(self.layer_diagnostics),
        }
        if self.deterministic:
            out["deterministic"] = True
        return out

    def write_atomic(self, path: str | pathlib.Path) -> pathlib.Path:
        out_p = pathlib.Path(path)
        write_json_atomic(out_p, self.to_dict())
        return out_p


def sequential_engine_source_hash() -> str:
    """Return deterministic SHA-256 over all sorted `.py` source files in `utq.sequential`."""
    pkg_dir = pathlib.Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(pkg_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\n")
    return h.hexdigest()


def format_seq_hessian_fingerprint(
    base_cal_hfp: str,
    *,
    hyperparams: QepHyperparams | Mapping[str, Any],
    mode: str = "sequential",
    apply_int8_aux_in_student: bool = True,
    sign_seed_mode: str | None = None,
    post_act_up_refit: bool | None = None,
    anchor_id: str = "",
    anchor_upstream_shas: Sequence[str] | Mapping[int | str, str] = (),
    engine_source_hash: str | None = None,
    deterministic: bool = False,
) -> str:
    """Format `<base_cal_hfp>:seq=<16-hex>` binding mode, aux policy, QEP hyperparams, anchor, and trajectory SHAs.

    For Band-Sequential runs, sibling tiers MUST pass the shared anchor trajectory's
    `anchor_upstream_shas` (not each sibling tier's own predecessor shards) so all sibling
    tiers share an identical trajectory fingerprint.
    """
    base = str(base_cal_hfp).strip()
    if not base:
        raise ValueError("base_cal_hfp must be non-empty")
    if mode not in VALID_SEQUENTIAL_MODES:
        raise ValueError(f"Unsupported mode={mode!r} (expected one of {sorted(VALID_SEQUENTIAL_MODES)})")
    hp_dict = hyperparams.to_dict() if isinstance(hyperparams, QepHyperparams) else dict(hyperparams)
    eff_sign_mode = str(hp_dict.get("sign_seed_mode", "pipeline")) if sign_seed_mode is None else str(sign_seed_mode)
    if eff_sign_mode not in VALID_SIGN_SEED_MODES:
        raise ValueError(f"Unsupported sign_seed_mode={eff_sign_mode!r}")
    eff_post_act = (
        bool(hp_dict.get("post_act_up_refit", False)) if post_act_up_refit is None else bool(post_act_up_refit)
    )
    if isinstance(anchor_upstream_shas, Mapping):
        norm_shas: Any = [[str(k), str(v)] for k, v in sorted(anchor_upstream_shas.items(), key=lambda kv: str(kv[0]))]
    else:
        norm_shas = [str(s) for s in anchor_upstream_shas]
    payload: dict[str, Any] = {
        "mode": mode,
        "apply_int8_aux_in_student": bool(apply_int8_aux_in_student),
        "sign_seed_mode": eff_sign_mode,
        "post_act_up_refit": eff_post_act,
        "engine_source_hash": engine_source_hash or sequential_engine_source_hash(),
        "hyperparams": hp_dict,
        "anchor_id": str(anchor_id).strip(),
        "anchor_upstream_shas": norm_shas,
    }
    if deterministic:
        payload["deterministic"] = True
    digest16 = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()[:16]
    return f"{base}:seq={digest16}"


def _normalize_rel_proj_name(proj_name: str) -> str:
    return _LAYER_PREFIX_STRIP_RX.sub("", str(proj_name).strip())


def resolve_sign_group_tag(rel_proj_name: str, sign_seed_mode: str = "pipeline") -> str:
    """Map a layer-relative (or full) projection path to its canonical sign-group suffix."""
    if sign_seed_mode not in VALID_SIGN_SEED_MODES:
        raise ValueError(f"Unsupported sign_seed_mode={sign_seed_mode!r}")
    if sign_seed_mode == "preserve":
        return ""
    rel = _normalize_rel_proj_name(rel_proj_name)
    table = _PIPELINE_SIGN_TAGS if sign_seed_mode == "pipeline" else _CALIBRATE_SIGN_TAGS
    if rel in table:
        return table[rel]
    if rel.endswith((".gate_proj", ".up_proj", ".w1", ".w3")):
        if ".experts." in rel:
            return "gu"
        return "gu" if sign_seed_mode == "pipeline" else "mlp_in"
    if rel.endswith((".down_proj", ".w2")):
        if ".experts." in rel:
            return "dn"
        return "dn" if sign_seed_mode == "pipeline" else "mlp_dn"
    return rel.replace(".", "_")


def resolve_layer_su_tag(layer_idx: int, proj_name: str, mode: str = "pipeline") -> str:
    """Return authoritative layer-scoped `s_u` tag (`L<lid>_<suffix>`) matching shipped UTQ conventions."""
    if mode not in VALID_SIGN_SEED_MODES:
        raise ValueError(f"Unsupported sign_seed_mode={mode!r}")
    if mode == "preserve":
        return ""
    if isinstance(layer_idx, bool) or int(layer_idx) < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    suffix = resolve_sign_group_tag(proj_name, sign_seed_mode=mode)
    return f"L{int(layer_idx)}_{suffix}"


def resolve_layer_su_seed(seed: int, layer_idx: int, proj_name: str, mode: str = "pipeline") -> int:
    """Return authoritative deterministic 32-bit Rademacher seed for `(seed, layer_idx, proj_name, mode)`."""
    if mode == "preserve":
        raise ValueError("mode='preserve' reuses existing shard .signs tensors rather than deriving a new seed")
    tag = resolve_layer_su_tag(layer_idx, proj_name, mode=mode)
    return derive_layer_su_seed(int(seed), int(layer_idx), tag)


def resolve_aux_sim_flag(aux_sim: str, passthrough_quant: str) -> bool:
    """Resolve `--aux-sim` (`auto`|`int8`|`none`) against `--passthrough-quant` into a boolean flag."""
    if not isinstance(aux_sim, str):
        raise ValueError(f"Unsupported aux_sim={aux_sim!r} (expected 'auto', 'int8', or 'none')")
    mode = aux_sim.strip().lower()
    if mode == "auto":
        return str(passthrough_quant).strip().lower() == "int8_gs64"
    if mode == "int8":
        return True
    if mode == "none":
        return False
    raise ValueError(f"Unsupported aux_sim={aux_sim!r} (expected 'auto', 'int8', or 'none')")


__all__ = [
    "HEAL_META_ALLOWLIST",
    "HEAL_META_CAL_SIG",
    "HEAL_META_MODE",
    "HEAL_META_SIG",
    "HEAL_META_SOURCE_SHA256",
    "HEAL_META_SOURCE_TAG",
    "LayerDiagnostics",
    "QepHyperparams",
    "SequentialConfig",
    "TrajectoryManifest",
    "VALID_SCALE_REFIT_MODES",
    "VALID_SEQUENTIAL_MODES",
    "VALID_SIGN_SEED_MODES",
    "assert_legacy_reuse_disabled",
    "format_seq_hessian_fingerprint",
    "resolve_aux_sim_flag",
    "resolve_layer_su_seed",
    "resolve_layer_su_tag",
    "resolve_sign_group_tag",
    "sequential_engine_source_hash",
]
