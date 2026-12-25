# SPDX-License-Identifier: Apache-2.0
"""Typed configuration dataclasses, determinism helper, and source provenance hash for `utq.pv_tuning`."""
from __future__ import annotations

import hashlib
import math
import pathlib
import random
from dataclasses import asdict, dataclass, field
from typing import Any

VALID_DISCRETE_SCOPES: frozenset[str] = frozenset({"dense_shared", "top_experts", "all"})
VALID_EXPERT_RANK_METRICS: frozenset[str] = frozenset({"grad_norm", "activation_energy"})
MAX_ADVISORY_VRAM_CEILING_GIB = 60.0
PV_MIX_DATASET_NAME = "pv-mix"
CANONICAL_DOMAINS: tuple[str, ...] = (
    "code",
    "math",
    "prose",
    "multilingual",
    "agentic_tools",
)
# Canonical PV-Tuning presets: preset -> (stage1_pv_cycles, stage2_steps)
PV_PRESET_DEFAULTS: dict[str, tuple[int, int]] = {
    "fast": (1, 8),
    "balanced": (2, 16),
    "thorough": (3, 32),
}


def resolve_pv_preset(
    preset: str | None,
    *,
    s1_pv_cycles: int | None = None,
    s2_steps: int | None = None,
) -> tuple[int, int]:
    """Resolve `(s1_pv_cycles, s2_steps)` from an optional PV preset plus explicit CLI overrides."""
    key = "balanced" if preset is None else str(preset).strip().lower()
    if key not in PV_PRESET_DEFAULTS:
        raise ValueError(f"Unsupported --pv-preset {preset!r}: expected one of {tuple(PV_PRESET_DEFAULTS)}")
    p_cycles, p_steps = PV_PRESET_DEFAULTS[key]
    return (
        p_cycles if s1_pv_cycles is None else int(s1_pv_cycles),
        p_steps if s2_steps is None else int(s2_steps),
    )


def _check_finite_gt(name: str, val: float, lo: float = 0.0) -> None:
    if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= lo:
        raise ValueError(f"{name} must be finite and > {lo}, got {val!r}")


def _check_finite_ge(name: str, val: float, lo: float = 0.0) -> None:
    if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < lo:
        raise ValueError(f"{name} must be finite and >= {lo}, got {val!r}")


def _check_int_ge(name: str, val: int, lo: int) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {val!r}")


def _check_bool(name: str, val: Any) -> None:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")


def _check_scale_clip_bounds(lo: float, hi: float) -> None:
    if (
        isinstance(lo, bool)
        or isinstance(hi, bool)
        or not math.isfinite(float(lo))
        or not math.isfinite(float(hi))
        or float(lo) <= 0.0
        or float(lo) > 1.0
        or float(hi) < 1.0
    ):
        raise ValueError(f"Invalid scale clip bounds [{lo}, {hi}] (expected 0 < min <= 1.0 <= max)")


def _check_vram_ceiling(val: float) -> None:
    _check_finite_gt("target_vram_ceiling_gib", val, 0.0)
    if float(val) > MAX_ADVISORY_VRAM_CEILING_GIB:
        raise ValueError(
            f"target_vram_ceiling_gib={val} exceeds advisory ceiling {MAX_ADVISORY_VRAM_CEILING_GIB} GiB"
        )


@dataclass(frozen=True)
class Stage1Config:
    """Configuration for Hybrid Stage-1 block-wise PV-Tuning (continuous AdamW + discrete PV)."""

    lr_continuous: float = 1e-4
    weight_decay: float = 0.0
    anchor_weight: float = 1e-4
    continuous_steps: int = 8
    pv_cycles: int = 2
    discrete_eta: float = 0.05
    precond_eps: float = 1e-6
    precond_beta2: float = 0.99
    routing_kl_weight: float = 0.1
    max_rkl_regression_ratio: float = 1.02
    val_fraction: float = 0.2
    discrete_scope: str = "dense_shared"
    top_k_experts: int = 16
    expert_rank_metric: str = "grad_norm"
    layer_error_weighted_experts: bool = True
    optimize_scales: bool = True
    optimize_norms: bool = True
    optimize_router: bool = False
    router_lr: float = 1e-6
    scale_clip_min: float = 0.5
    scale_clip_max: float = 2.0
    max_grad_norm: float = 1.0
    lazy_layers: bool = True
    micro_batch_size: int = 4
    forward_batch_size: int = 1
    compressed_resident: bool = True
    use_fast_gdn_kernels: bool = True
    deterministic: bool = False
    target_vram_ceiling_gib: float = MAX_ADVISORY_VRAM_CEILING_GIB
    seed: int = 42
    qep_hyperparams: Any | None = None

    def __post_init__(self) -> None:
        _check_finite_gt("lr_continuous", self.lr_continuous, 0.0)
        _check_finite_ge("weight_decay", self.weight_decay, 0.0)
        _check_finite_ge("anchor_weight", self.anchor_weight, 0.0)
        _check_finite_gt("router_lr", self.router_lr, 0.0)
        _check_finite_ge("max_rkl_regression_ratio", self.max_rkl_regression_ratio, 1.0)
        _check_int_ge("continuous_steps", self.continuous_steps, 1)
        _check_int_ge("pv_cycles", self.pv_cycles, 0)
        _check_finite_gt("discrete_eta", self.discrete_eta, 0.0)
        _check_finite_gt("precond_eps", self.precond_eps, 0.0)
        if (
            isinstance(self.precond_beta2, bool)
            or not math.isfinite(float(self.precond_beta2))
            or not (0.0 < float(self.precond_beta2) < 1.0)
        ):
            raise ValueError(f"precond_beta2 must be in (0, 1), got {self.precond_beta2!r}")
        _check_finite_ge("routing_kl_weight", self.routing_kl_weight, 0.0)
        if (
            isinstance(self.val_fraction, bool)
            or not math.isfinite(float(self.val_fraction))
            or not (0.0 < float(self.val_fraction) < 0.8)
        ):
            raise ValueError(f"val_fraction must be in (0, 0.8), got {self.val_fraction!r}")
        if self.discrete_scope not in VALID_DISCRETE_SCOPES:
            raise ValueError(
                f"Unsupported discrete_scope={self.discrete_scope!r} "
                f"(expected one of {sorted(VALID_DISCRETE_SCOPES)})"
            )
        _check_int_ge("top_k_experts", self.top_k_experts, 1)
        if self.expert_rank_metric not in VALID_EXPERT_RANK_METRICS:
            raise ValueError(
                f"Unsupported expert_rank_metric={self.expert_rank_metric!r} "
                f"(expected one of {sorted(VALID_EXPERT_RANK_METRICS)})"
            )
        for bname in (
            "layer_error_weighted_experts",
            "optimize_scales",
            "optimize_norms",
            "optimize_router",
            "lazy_layers",
            "compressed_resident",
            "use_fast_gdn_kernels",
            "deterministic",
        ):
            _check_bool(bname, getattr(self, bname))
        _check_scale_clip_bounds(self.scale_clip_min, self.scale_clip_max)
        _check_finite_gt("max_grad_norm", self.max_grad_norm, 0.0)
        _check_int_ge("micro_batch_size", self.micro_batch_size, 1)
        _check_int_ge("forward_batch_size", self.forward_batch_size, 1)
        _check_vram_ceiling(self.target_vram_ceiling_gib)
        _check_int_ge("seed", self.seed, 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Stage2Config:
    """Configuration for Hybrid Stage-2 end-to-end logit KL polish."""

    lr: float = 5e-5
    aux_lr: float = 1e-5
    router_lr: float = 1e-6
    warmup_fraction: float = 0.10
    min_lr_ratio: float = 0.10
    anchor_weight: float = 1e-4
    weight_decay: float = 0.0
    steps: int = 16
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    eval_every: int = 4
    top_k_logits: int | None = 64
    temperature: float = 1.0
    use_grad_checkpointing: bool = True
    offload_frozen_layers: bool = True
    compressed_resident: bool = True
    optimize_scales: bool = True
    optimize_norms: bool = True
    optimize_router: bool = False
    optimize_embed_head_scales: bool = False
    scale_clip_min: float = 0.5
    scale_clip_max: float = 2.0
    max_grad_norm: float = 1.0
    target_vram_ceiling_gib: float = MAX_ADVISORY_VRAM_CEILING_GIB
    deterministic: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        _check_finite_gt("lr", self.lr, 0.0)
        _check_finite_gt("aux_lr", self.aux_lr, 0.0)
        _check_finite_gt("router_lr", self.router_lr, 0.0)
        _check_finite_ge("warmup_fraction", self.warmup_fraction, 0.0)
        if float(self.warmup_fraction) >= 1.0:
            raise ValueError(f"warmup_fraction must be in [0, 1), got {self.warmup_fraction!r}")
        _check_finite_gt("min_lr_ratio", self.min_lr_ratio, 0.0)
        if float(self.min_lr_ratio) > 1.0:
            raise ValueError(f"min_lr_ratio must be in (0, 1], got {self.min_lr_ratio!r}")
        _check_finite_ge("anchor_weight", self.anchor_weight, 0.0)
        _check_finite_ge("weight_decay", self.weight_decay, 0.0)
        _check_int_ge("steps", self.steps, 1)
        _check_int_ge("micro_batch_size", self.micro_batch_size, 1)
        _check_int_ge("grad_accum_steps", self.grad_accum_steps, 1)
        _check_int_ge("eval_every", self.eval_every, 1)
        if self.top_k_logits is not None:
            _check_int_ge("top_k_logits", self.top_k_logits, 2)
        _check_finite_gt("temperature", self.temperature, 0.0)
        for bname in (
            "use_grad_checkpointing",
            "offload_frozen_layers",
            "compressed_resident",
            "optimize_scales",
            "optimize_norms",
            "optimize_router",
            "optimize_embed_head_scales",
            "deterministic",
        ):
            _check_bool(bname, getattr(self, bname))
        _check_scale_clip_bounds(self.scale_clip_min, self.scale_clip_max)
        _check_finite_gt("max_grad_norm", self.max_grad_norm, 0.0)
        _check_vram_ceiling(self.target_vram_ceiling_gib)
        _check_int_ge("seed", self.seed, 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorpusConfig:
    """Configuration for deterministic eval-disjoint multi-domain PV corpus assembly."""

    target_docs: int = 4000
    ngram_size: int = 12
    substring_chars: int = 64
    min_chars: int = 16
    seed: int = 42
    strict_balance: bool = False
    strip_tool_boilerplate: bool = True
    dataset: str | None = None

    def __post_init__(self) -> None:
        _check_int_ge("target_docs", self.target_docs, 1)
        _check_int_ge("ngram_size", self.ngram_size, 1)
        _check_int_ge("substring_chars", self.substring_chars, 1)
        _check_int_ge("min_chars", self.min_chars, 1)
        _check_int_ge("seed", self.seed, 0)
        _check_bool("strict_balance", self.strict_balance)
        _check_bool("strip_tool_boilerplate", self.strip_tool_boilerplate)
        if self.dataset is not None and str(self.dataset).strip() != PV_MIX_DATASET_NAME:
            raise ValueError(f"Unsupported built-in dataset={self.dataset!r} (expected {PV_MIX_DATASET_NAME!r})")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PVGateConfig:
    """Configuration for the 3-way anti-overfitting PV-Tuning promotion gate."""

    min_rel_improvement: float = 0.0
    required_eval_splits: tuple[str, ...] = ("xood", "fast_core", "wt2")
    require_zero_overlap: bool = True
    require_candidate_manifest: bool = True
    expected_corpus_sha256: str | None = None
    ple_mode: str | None = None

    def __post_init__(self) -> None:
        _check_finite_ge("min_rel_improvement", self.min_rel_improvement, 0.0)
        if float(self.min_rel_improvement) >= 1.0:
            raise ValueError(f"min_rel_improvement must be in [0.0, 1.0), got {self.min_rel_improvement!r}")
        _check_bool("require_zero_overlap", self.require_zero_overlap)
        _check_bool("require_candidate_manifest", self.require_candidate_manifest)
        if not self.required_eval_splits:
            raise ValueError("required_eval_splits must be non-empty")
        for s in self.required_eval_splits:
            if not isinstance(s, str) or not s.strip():
                raise ValueError(f"Invalid required_eval_splits entry: {s!r}")
        if "xood" not in self.required_eval_splits or "fast_core" not in self.required_eval_splits:
            raise ValueError(
                f"required_eval_splits must include both 'xood' and 'fast_core', got {self.required_eval_splits!r}"
            )
        if self.expected_corpus_sha256 is not None:
            sha = str(self.expected_corpus_sha256).strip().lower()
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError(f"expected_corpus_sha256 must be a 64-hex SHA-256, got {self.expected_corpus_sha256!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PVTuningConfig:
    """Top-level configuration uniting Stage-1 block PV, Stage-2 E2E KL, corpus, and gate."""

    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    gate: PVGateConfig = field(default_factory=PVGateConfig)
    device: str = "cpu"
    max_layers: int | None = None
    budget_seconds: float | None = None
    target_vram_ceiling_gib: float = MAX_ADVISORY_VRAM_CEILING_GIB
    deterministic: bool = False
    compressed_resident: bool = True
    skip_stage1: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.stage1, Stage1Config):
            raise TypeError(f"stage1 must be Stage1Config, got {type(self.stage1).__name__}")
        if not isinstance(self.stage2, Stage2Config):
            raise TypeError(f"stage2 must be Stage2Config, got {type(self.stage2).__name__}")
        if not isinstance(self.corpus, CorpusConfig):
            raise TypeError(f"corpus must be CorpusConfig, got {type(self.corpus).__name__}")
        if not isinstance(self.gate, PVGateConfig):
            raise TypeError(f"gate must be PVGateConfig, got {type(self.gate).__name__}")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError(f"device must be a non-empty string, got {self.device!r}")
        if self.max_layers is not None:
            _check_int_ge("max_layers", self.max_layers, 1)
        if self.budget_seconds is not None:
            _check_finite_gt("budget_seconds", self.budget_seconds, 0.0)
        _check_vram_ceiling(self.target_vram_ceiling_gib)
        _check_bool("deterministic", self.deterministic)
        _check_bool("compressed_resident", self.compressed_resident)
        _check_bool("skip_stage1", self.skip_stage1)
        _check_int_ge("seed", self.seed, 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Backward-compatible aliases for compatibility shims and prior callers.
PvGateConfig = PVGateConfig
PvTuneConfig = PVTuningConfig


def apply_deterministic_mode(seed: int, *, deterministic: bool = False) -> None:
    """Seed RNGs and optionally enable PyTorch deterministic algorithms (warn_only=True)."""
    random.seed(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def pv_engine_source_hash() -> str:
    """Return deterministic SHA-256 over all sorted `.py` source files in `utq.pv_tuning`."""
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


__all__ = [
    "CANONICAL_DOMAINS",
    "CorpusConfig",
    "MAX_ADVISORY_VRAM_CEILING_GIB",
    "PVGateConfig",
    "PVTuningConfig",
    "PV_MIX_DATASET_NAME",
    "PV_PRESET_DEFAULTS",
    "PvGateConfig",
    "PvTuneConfig",
    "Stage1Config",
    "Stage2Config",
    "VALID_DISCRETE_SCOPES",
    "VALID_EXPERT_RANK_METRICS",
    "apply_deterministic_mode",
    "pv_engine_source_hash",
    "resolve_pv_preset",
]
