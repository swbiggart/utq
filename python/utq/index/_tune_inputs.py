# SPDX-License-Identifier: Apache-2.0
"""Read-only input validation and whole-layer recipes for local tuning."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .._core.compat import is_moe_shard_header, shard_compat_fingerprint_from_header
from .._core.geometry import GIB, bpw_to_bpw_x2
from .._core.model_specs import LM_HEAD_PREFIXES
from .._core.overlay import base_manifest_sha256
from .._core.paths import assert_contained_file, read_safetensors_header, require_safe_rel_path, same_dir_path
from .._core.shard import _scan_checkpoint_shard_keys
from ..pack import validate_index_doc, validate_recipe_doc
from ..pack.index_schemas import check_source_stats_coverage
from ..pack.ple_fp8 import (
    _scan_dir_shard_keys, _validate_ple_group_headers, extract_ple_embedding_dtype_from_config, is_ple_ngram_tensor_key,
)
from ._helpers import _sha256_file


class TuneUsageError(ValueError):
    """Invalid CLI or configuration option supplied to tune_index."""


@dataclass(frozen=True)
class TuneConfig:
    base_dir: Path
    xval: Path
    target_gib: float
    hard_vram_cap_gib: float
    index: Path | None = None
    source: tuple[Path, ...] = ()
    dense_carrier: tuple[Path, ...] = ()
    include_bf16_dense: bool = False
    include_bf16_embed_lm_head: bool = False
    min_bpw: float | None = None
    ple_dir: Path | None = None
    passthrough_quant: str = "none"
    packaging_mode: str = "complete"
    output: Path | None = None
    report: Path | None = None
    template_dir: Path | None = None
    teacher_cache: Path | None = None
    gpus: tuple[int, ...] = (0,)
    workers: int | None = None
    per_worker_gib: float = 54.0
    tokens_per_doc: int = 2048
    se_mult: float = 1.0
    min_delta_nats: float = 1e-5
    verify_winner: bool = False
    dry_run: bool = False
    gpus_per_worker: int = 1
    ple_mode: str = "auto"
    include_decoupled_lm_head: bool = False
    allow_cross_hessian: bool = False

    @property
    def gpu_groups(self) -> tuple[tuple[int, ...], ...]:
        size = self.gpus_per_worker
        return tuple(self.gpus[i:i + size] for i in range(0, len(self.gpus), size))

    @property
    def budget(self) -> int:
        return self.planner_budget(0)

    def planner_budget(self, ple_bytes: int) -> int:
        return min(int(self.target_gib * GIB), int(self.hard_vram_cap_gib * GIB) + ple_bytes)


def require_bf16_head(source: Path) -> None:
    head_keys = {f"{prefix}.weight" for prefix in LM_HEAD_PREFIXES}
    for name, keys in _scan_checkpoint_shard_keys(source).items():
        if matches := head_keys.intersection(keys):
            header, _, _ = read_safetensors_header(require_safe_rel_path(source, name, "head shard"))
            if any(header.get(key, {}).get("dtype") == "BF16" for key in matches):
                return
    raise ValueError("--include-decoupled-lm-head requires a separate BF16 lm_head.weight in the base")


def _check_ple(cfg: TuneConfig) -> None:
    source = cfg.ple_dir or cfg.base_dir
    headers = {}
    for name, keys in _scan_dir_shard_keys(source, "tuning PLE").items():
        matches = [key for key in keys if is_ple_ngram_tensor_key(key)]
        if not matches:
            continue
        header, _, _ = read_safetensors_header(require_safe_rel_path(source, name, "tuning PLE"))
        for key in matches:
            if key not in header or key in headers:
                raise ValueError(f"Missing or duplicate PLE tensor {key} in {source}")
            headers[key] = header[key]
    weights = [info for key, info in headers.items() if key.endswith(".weight")]
    floating = {"BF16", "F16", "F32", "F8_E4M3"}
    allowed = {"bf16": {"BF16"}, "fp8": {"F8_E4M3"}, "nf4_gs64": floating, "int8_gs64": floating}
    types = {w["dtype"] for w in weights}
    if not types or not types <= allowed[cfg.ple_mode]:
        raise ValueError(f"--ple-mode {cfg.ple_mode} requires {sorted(allowed[cfg.ple_mode])} PLE weights, "
                         f"found {sorted(types)} in {source}")
    errors = []
    base = json.loads(require_safe_rel_path(cfg.base_dir, "config.json", "tuning base").read_text(encoding="utf-8"))
    text = base.get("text_config")
    parts = (text if isinstance(text, dict) else base).get("split_ngram_parts")
    config = base
    if cfg.ple_dir:
        path = assert_contained_file(source, "config.json", "tuning PLE")
        config = json.loads(path.read_text(encoding="utf-8")) if path else {}
    declared = extract_ple_embedding_dtype_from_config(config)
    if declared is None and "F8_E4M3" in types:
        declared = "float8_e4m3fn"
    _validate_ple_group_headers(
        headers, expected_split_parts=parts if type(parts) is int and parts > 0 else None,
        declared_ple_dtype=declared, errors=errors,
    )
    if errors:
        raise ValueError("Invalid PLE source: " + "; ".join(errors))
    if cfg.ple_mode in ("nf4_gs64", "int8_gs64") and any(w["shape"][1] % 64 for w in weights):
        raise ValueError(f"--ple-mode {cfg.ple_mode} requires PLE widths divisible by 64")


def _check_paths(cfg: TuneConfig, inputs: list[Path]) -> None:
    for path in (cfg.output, cfg.report, cfg.template_dir, cfg.teacher_cache):
        if path is None:
            continue
        resolved = path.resolve()
        for other in inputs:
            source = other.resolve()
            if same_dir_path(source, resolved) or source in resolved.parents or resolved in source.parents:
                raise ValueError(f"Overlapping input or destination paths: {other} and {path}")
        inputs.append(path)
    if cfg.output is not None and cfg.output.exists():
        raise TuneUsageError("--output must be a new directory")
    if cfg.report is not None and cfg.report.exists() and not cfg.report.is_file():
        raise TuneUsageError("--report must name a file")
    for path in (cfg.template_dir, cfg.teacher_cache):
        if path is not None and path.exists() and not path.is_dir():
            raise TuneUsageError(f"Cache path must name a directory: {path}")


def preflight(cfg: TuneConfig) -> tuple[dict, list[dict]]:
    if bool(cfg.index) == bool(cfg.source):
        raise TuneUsageError("Specify either --index or dense --source directories")
    if cfg.output is None and not cfg.dry_run:
        raise TuneUsageError("Specify --output for tuning")
    if not cfg.gpus or min(cfg.gpus) < 0 or len(set(cfg.gpus)) != len(cfg.gpus):
        raise TuneUsageError("--gpus requires distinct nonnegative device IDs")
    size = cfg.gpus_per_worker
    if type(size) is not int or not 1 <= size <= len(cfg.gpus) or len(cfg.gpus) % size:
        raise TuneUsageError("--gpus-per-worker must be a positive divisor of the number of devices in --gpus")
    if cfg.workers is not None and cfg.workers < 1:
        raise TuneUsageError("--workers must be positive")
    if cfg.tokens_per_doc < 2:
        raise TuneUsageError("--tokens-per-doc must be at least two")
    for key in ("target_gib", "hard_vram_cap_gib", "per_worker_gib", "se_mult", "min_delta_nats"):
        v = getattr(cfg, key)
        if not math.isfinite(v) or v < 0 or (key.endswith("_gib") and v == 0):
            raise TuneUsageError(f"Invalid --{key.replace('_', '-')}")
    if cfg.budget < 1:
        raise TuneUsageError("The byte budget must be positive")
    if cfg.packaging_mode not in ("complete", "overlay") or cfg.passthrough_quant not in ("none", "int8_gs64"):
        raise TuneUsageError("Invalid packaging or passthrough mode")
    if cfg.ple_mode not in ("auto", "fp8", "bf16", "nf4_gs64", "int8_gs64"):
        raise TuneUsageError("Invalid --ple-mode")
    if cfg.ple_mode == "bf16" and cfg.ple_dir:
        raise TuneUsageError("--ple-mode bf16 uses the base weights and cannot take --ple-dir")
    if cfg.packaging_mode == "overlay" and cfg.ple_mode != "auto":
        raise TuneUsageError("Explicit --ple-mode requires complete packaging")
    if cfg.packaging_mode == "overlay" and (cfg.ple_dir or cfg.passthrough_quant != "none"):
        raise TuneUsageError("--ple-dir and passthrough quantization require complete packaging")
    if not (cfg.base_dir / "config.json").is_file() or not cfg.xval.is_file():
        raise TuneUsageError("Expected --base-dir with config.json and an existing --xval file")
    dirs = [cfg.base_dir, *cfg.source, *cfg.dense_carrier]
    if cfg.ple_dir:
        dirs.append(cfg.ple_dir)
    inputs = [cfg.xval]
    index = {}
    if cfg.index:
        inputs.append(cfg.index)
        index = validate_index_doc(json.loads(cfg.index.read_text(encoding="utf-8")))
        floor = bpw_to_bpw_x2(cfg.min_bpw) if cfg.min_bpw is not None else 0
        eligible = [s for s in index["sources"] if s["bpw_x2"] >= floor]
        if not eligible:
            raise ValueError("No sources satisfy --min-bpw")
        for src in index["sources"]:
            if src["source_kind"] != "local":
                raise ValueError("Tuning requires an index of local source checkpoints")
            folder = Path(src["local_dir"]).expanduser()
            dirs.append(folder)
            for info in src["shards"].values():
                shard = require_safe_rel_path(folder, info["filename"], "tuning source")
                if not shard.is_file() or shard.stat().st_size != info["size_bytes"]:
                    raise ValueError(f"Missing or resized source shard: {shard}")
        keys = [s.get("key") or f"r{s['bpw_x2']}_cb{s['codebook_id']}" for s in eligible]
        layers = sorted(eligible[0]["shards"])
        if any(not k.isdigit() for k in layers) or any(sorted(s["shards"]) != layers for s in eligible):
            raise ValueError("Expected matching numeric layer sets across tuning sources")
        valid, gap = check_source_stats_coverage(index.get("source_stats"), keys, layers, sources=eligible)
        if not valid:
            raise ValueError(f"Tuning requires complete expert statistics: {gap}")
        if index.get("base_manifest_sha256") and index["base_manifest_sha256"] != base_manifest_sha256(cfg.base_dir):
            raise ValueError("Index base manifest does not match --base-dir")
        choices = list(cfg.dense_carrier)
        if cfg.include_bf16_dense or not choices:
            choices.append(None)
    else:
        if cfg.dense_carrier or cfg.include_bf16_dense or cfg.min_bpw is not None:
            raise TuneUsageError("Carrier selection and --min-bpw require --index")
        choices = list(cfg.source)
    _check_paths(cfg, [*inputs, *dirs])
    for directory in dirs:
        if not directory.is_dir():
            raise ValueError(f"Missing input directory: {directory}")
    if cfg.ple_mode != "auto":
        _check_ple(cfg)
    if cfg.include_decoupled_lm_head:
        require_bf16_head(cfg.base_dir)
    candidates = []
    for number, path in enumerate(choices):
        if cfg.source and not any(path.glob("model-utq-L*.safetensors")):
            raise ValueError(f"No dense layer shards in {path}")
        for bf16 in ([False, True] if cfg.include_bf16_embed_lm_head and path else [False]):
            candidates.append(dict(number=number, name=path.name if path else "base", bf16_embed_lm_head=bf16))
        if cfg.include_decoupled_lm_head and path and (path / "model-utq-embed.safetensors").is_file():
            candidates.append(dict(number=number, name=path.name, bf16_embed_lm_head=False, bf16_lm_head=True))
    if len(cfg.dense_carrier) > 1:
        joint = dict(number=len(choices), name="joint", joint=True, bf16_embed_lm_head=False)
        candidates.append(joint)
        if cfg.include_bf16_embed_lm_head:
            candidates.append(dict(joint, bf16_embed_lm_head=True))
        if any(c.get("bf16_lm_head") for c in candidates):
            candidates.append(dict(joint, bf16_lm_head=True))
    if cfg.include_decoupled_lm_head and not any(c.get("bf16_lm_head") for c in candidates):
        raise TuneUsageError("--include-decoupled-lm-head requires a quantized embedding donor")
    return index, candidates


def uniform_recipe(index: dict, src: dict, base_sha: str) -> dict:
    key = src.get("key") or f"r{src['bpw_x2']}_cb{src['codebook_id']}"
    return validate_recipe_doc(dict(
        schema_version="utq.recipe.v1", base_model=index["base_model"], base_manifest_sha256=base_sha,
        compat_fingerprint=index["compat_fingerprint"], sources={key: src},
        layers={k: dict(mode="whole_layer", source=key) for k in src["shards"]},
    ))


def dense_recipe(source: Path, base_sha: str) -> dict:
    """Represent a uniform dense checkpoint with the existing whole-layer mix contract."""
    shards = {}
    pairs = set()
    fingerprints = set()
    for file in sorted(source.glob("model-utq-L*.safetensors")):
        path = require_safe_rel_path(source, file.name, "dense source")
        hdr, _, size = read_safetensors_header(path)
        meta = hdr["__metadata__"]
        layer = str(meta["layer_idx"])
        if layer in shards or not layer.isdigit() or is_moe_shard_header(hdr):
            raise ValueError(f"Expected a unique dense layer shard: {path}")
        fingerprints.add(shard_compat_fingerprint_from_header(hdr, ctx=file.name))
        codes = json.loads(meta.get("codebook_map_json", "{}"))
        for name, entry in hdr.items():
            if name.endswith(".trellis"):
                code = codes.get(name.removesuffix(".trellis"), meta.get("codebook_id"))
                pairs.add((entry["shape"][-1] // 4, int(code)))
        shards[layer] = dict(filename=file.name, size_bytes=size, sha256=_sha256_file(path))
    if len(pairs) != 1 or len(fingerprints) != 1:
        raise ValueError("Dense sources require uniform layer precision and compatible geometry")
    bpw, code = pairs.pop()
    src = dict(source_kind="local", local_dir=str(source.resolve()), bpw_x2=bpw, codebook_id=code, shards=shards)
    return uniform_recipe(dict(compat_fingerprint=fingerprints.pop(), base_model="local"), src, base_sha)
