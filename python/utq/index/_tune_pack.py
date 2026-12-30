# SPDX-License-Identifier: Apache-2.0
"""Measure resident payloads and reuse finalized passthrough files across candidate mixes."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Callable

from .._core.model_specs import is_visual_key
from .._core.overlay import base_manifest_sha256
from .._core.paths import read_safetensors_header, require_safe_rel_path, write_json_atomic
from ..pack import canonical_json_sha256, finalize_utq_dir, validate_recipe_doc, verify_utq_dir
from ..pack.notices import _collect_passthrough_source_groups
from ..pack.ple_fp8 import is_ple_ngram_tensor_key
from ._carrier import _MIX_STATE_FILE
from ._local_finalize import link_or_copy_file_atomic
from ._sanitize import _sanitize_recipe_for_hf
from ._tune_inputs import TuneConfig, require_bf16_head
from .aux_repack import build_aux_passthrough_transformer, stage_nf4_ple_shards
from .mix import mix_from_recipe

INDEX = "model.safetensors.index.json"
CONFIG = "utq_config.json"
AUX = ("model-utq-embed.safetensors", "model-utq-lm_head.safetensors")


def read_json(root: Path, name: str) -> dict:
    return json.loads(require_safe_rel_path(root, name, "tuning metadata").read_text(encoding="utf-8"))


def measure_payload(
    root: Path, base: Path, *, tensor_bytes: dict[str, int] | None = None, manifest: dict | None = None,
    ple_mode: str = "auto",
) -> tuple[int, int]:
    """Measure fixed and total text bytes, optionally recording resident weights for placement."""
    fixed, total, _ = measure_payload_breakdown(
        root, base, tensor_bytes=tensor_bytes, manifest=manifest, ple_mode=ple_mode,
    )
    return fixed, total


def measure_payload_breakdown(
    root: Path, base: Path, *, tensor_bytes: dict[str, int] | None = None, manifest: dict | None = None,
    ple_mode: str = "auto",
) -> tuple[int, int, int]:
    """Return fixed, total and included offloaded PLE bytes, counting companion scales."""
    from ..hf._multi_gpu import is_optional_mtp_key

    if manifest is None:
        manifest = read_json(root, CONFIG)
    overlay = manifest["packaging_mode"] == "overlay"
    cfg_dir = base if overlay or not (root / "config.json").is_file() else root
    cfg_doc = read_json(cfg_dir, "config.json")

    ple_types = set()
    ple_bytes = 0

    def text_bytes(key: str, size: int) -> int:
        nonlocal ple_bytes
        if is_optional_mtp_key(key, cfg_doc):
            return 0
        ple = is_ple_ngram_tensor_key(key)
        if tensor_bytes is not None and (ple_mode == "auto" or not ple):
            tensor_bytes[key] = size
        if is_visual_key(key) or (ple_mode == "auto" and ple):
            return 0
        if ple:
            ple_bytes += size
        return size

    tensors = manifest["tensors"]
    routed = {key for key, entry in tensors.items() if entry["kind"] == "moe"}
    fixed = total = 0
    if overlay:
        groups = _collect_passthrough_source_groups(base, quantized_prefixes=set(tensors))
        fixed = total = sum(text_bytes(spec.name, spec.nbytes) for _, _, specs in groups for spec in specs)
    for name in manifest["shard_sha256"]:
        header, _, _ = read_safetensors_header(require_safe_rel_path(root, name, "tuning shard"))
        for key, info in header.items():
            if key == "__metadata__":
                continue
            start, end = info["data_offsets"]
            if is_ple_ngram_tensor_key(key) and key.endswith(".weight"):
                ple_types.add(info["dtype"])
            size = text_bytes(key, end - start)
            total += size
            if key.rsplit(".", 1)[0] not in routed:
                fixed += size
    expected = {"fp8": "F8_E4M3", "bf16": "BF16", "nf4_gs64": "U8"}
    if ple_mode != "auto" and ple_types != {expected[ple_mode]}:
        raise ValueError(f"--ple-mode {ple_mode} requires {expected[ple_mode]} PLE weights, found {sorted(ple_types)}")
    return fixed, total, ple_bytes


def _has_flat_expert_tensors(root: Path, manifest: dict) -> bool:
    passthrough = set(manifest.get("passthrough_shards") or ())
    for name in sorted(manifest["shard_sha256"]):
        if name in passthrough:
            continue
        header, _, _ = read_safetensors_header(require_safe_rel_path(root, name, "tuning shard"))
        if any(k.endswith(".trellis_flat") for k in header if k != "__metadata__"):
            return True
    return False


def sync_features(root: Path, manifest: dict) -> None:
    """Synchronize package features with the candidate, including any precision changes."""
    features = set(manifest["required_features"])
    if _has_flat_expert_tensors(root, manifest):
        features.add("per_expert_bpw")
    else:
        features.discard("per_expert_bpw")
    if manifest.get("int8_gs64_tensors"):
        features.add("int8_gs64")
    manifest["required_features"] = sorted(features)
    write_json_atomic(root / CONFIG, manifest)
    if manifest["packaging_mode"] == "complete":
        config = read_json(root, "config.json")
        quant = config["quantization_config"]
        quant_feats = set(quant.get("required_features", [])) | features
        for feature in ("per_expert_bpw", "rate_high", "rate_1p0"):
            if feature not in features:
                quant_feats.discard(feature)
        quant["required_features"] = sorted(quant_feats)
        write_json_atomic(root / "config.json", config)


def sanitize_mix_recipe(root: Path, *, src_model: Path | None = None) -> dict:
    """Keep the base pin separate from the complete package digest."""
    recipe = read_json(root, "utq_recipe.json")
    validate_recipe_doc(recipe, allow_redacted=True)
    manifest = read_json(root, CONFIG)
    overlay = manifest["packaging_mode"] == "overlay"
    pin = recipe.get("base_manifest_sha256")
    if src_model is not None:
        expected = base_manifest_sha256(src_model)
        if pin and pin != expected:
            raise ValueError("Recipe base manifest mismatch")
        pin = expected
    if not pin and overlay:
        pin = manifest.get("base_manifest_sha256")
    if not pin:
        raise ValueError("Missing base model manifest for recipe sanitization")
    clean = _sanitize_recipe_for_hf(recipe, base_manifest_sha=pin, include_overlay_warnings=overlay)
    if clean != recipe:
        write_json_atomic(root / "utq_recipe.json", clean)
    return clean


def verify_winner(root: Path, scan: Callable) -> None:
    verify_utq_dir(root, strict_utq=True, verify_hashes=True)
    for path in sorted(root.glob("*.json")):
        scan(read_json(root, path.name), path.name)
    for name in sorted(read_json(root, CONFIG)["shard_sha256"]):
        header, _, _ = read_safetensors_header(require_safe_rel_path(root, name, "winner shard"))
        scan(header.get("__metadata__", {}), name, header=header)


def _mix(root: Path, cfg: TuneConfig, recipe: dict, carrier: dict) -> None:
    idx = carrier["number"]
    dense_dir = cfg.dense_carrier[idx] if idx < len(cfg.dense_carrier) else None
    if carrier.get("joint") and "joint_plan" not in recipe:
        dense_dir = cfg.dense_carrier[0]
    mix_from_recipe(
        recipe, root, dense_carrier_dir=dense_dir, finalize=False, no_tui=True, quiet=True,
        allow_cross_hessian=cfg.allow_cross_hessian,
    )
    (root / _MIX_STATE_FILE).unlink(missing_ok=True)
    for name in AUX:
        if carrier["bf16_embed_lm_head"] or (name == AUX[1] and carrier.get("bf16_lm_head")):
            (root / name).unlink(missing_ok=True)
        elif carrier.get("joint") and "joint_plan" not in recipe and not (root / name).exists():
            for directory in cfg.dense_carrier:
                src = require_safe_rel_path(directory, name, "joint auxiliary shard")
                if src.is_file():
                    link_or_copy_file_atomic(src, root / name, out_root=root)
                    break
        elif cfg.source:
            src = require_safe_rel_path(cfg.source[idx], name, "dense auxiliary shard")
            if src.is_file():
                link_or_copy_file_atomic(src, root / name, out_root=root)


def _layers(recipe: dict) -> list[int]:
    return sorted(int(k) for k in recipe["layers"])


def canonical_mix(root: Path, cfg: TuneConfig, recipe: dict, carrier: dict) -> dict:
    """Validate against the actual base and regenerate all metadata and hashes."""
    _mix(root, cfg, recipe, carrier)
    complete = cfg.packaging_mode == "complete"
    transform, recorded = build_aux_passthrough_transformer(passthrough_quant=cfg.passthrough_quant)
    finalize_utq_dir(
        root, complete_from=cfg.base_dir if complete else None, model_dir=None if complete else cfg.base_dir,
        expected_layers=_layers(recipe), require_license=True, ple_dir=cfg.ple_dir,
        aux_ple_stage_fn=stage_nf4_ple_shards if cfg.ple_mode == "nf4_gs64" else None,
        aux_transform_fn=transform, aux_recorded_out=recorded,
    )
    manifest = read_json(root, CONFIG)
    if carrier.get("bf16_lm_head"):
        require_bf16_head(root if complete else cfg.base_dir)
    sync_features(root, manifest)
    return manifest


def _file_identity(root: Path | None) -> dict:
    if root is None:
        return {}
    identity = {}
    for path in sorted(root.iterdir()):
        if path.is_file():
            stat = path.stat()
            identity[path.name] = [stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino]
    return identity


def template(cache: Path, cfg: TuneConfig, recipe: dict, carrier: dict) -> Path:
    """Build once per input identity, independent of the requested tier and carrier order."""
    j = carrier["number"]
    dense = cfg.dense_carrier[j] if j < len(cfg.dense_carrier) else None
    key = canonical_json_sha256(dict(
        version=2, ple_mode=cfg.ple_mode, bf16_head=carrier.get("bf16_lm_head", False),
        joint=[_file_identity(d) for d in cfg.dense_carrier] if carrier.get("joint") else None,
        recipe=recipe, dense=_file_identity(dense), base=_file_identity(cfg.base_dir),
        ple=_file_identity(cfg.ple_dir), bf16=carrier["bf16_embed_lm_head"],
        mode=cfg.packaging_mode, passthrough=cfg.passthrough_quant,
        aux=_file_identity(cfg.source[j]) if cfg.source else {},
    ))
    folder = require_safe_rel_path(cache, key, "carrier template")
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            path = Path(tmp)
            canonical_mix(path, cfg, recipe, carrier)
            verify_utq_dir(path, strict_utq=True)
            try:
                path.rename(folder)
            except OSError:
                if not folder.exists():
                    raise
    else:
        verify_utq_dir(folder, strict_utq=True, verify_hashes=True)
    return folder


def stage_candidate(root: Path, cfg: TuneConfig, recipe: dict, carrier: dict, tpl: Path) -> None:
    """Finalize only changed UTQ shards. Reuse verified passthrough digests and immutable files."""
    _mix(root, cfg, recipe, carrier)
    original = read_json(tpl, CONFIG)
    finalize_utq_dir(root, expected_layers=_layers(recipe))
    mixed = read_json(root, CONFIG)
    if mixed["tensors"].keys() != original["tensors"].keys():
        raise ValueError("Candidate tensor coverage differs from carrier template")
    for key, entry in original["tensors"].items():
        if entry["kind"] == "embedding" and "tied_weights" in entry:
            mixed["tensors"][key]["tied_weights"] = entry["tied_weights"]
    passthrough = set(original.get("passthrough_shards", []))
    for name in sorted(passthrough.union(original.get("copied_metadata", []), original["copied_notices"])):
        src = require_safe_rel_path(tpl, name, "template file")
        dst = require_safe_rel_path(root, name, "candidate file")
        if dst.exists():
            raise ValueError(f"Unexpected template file collision: {name}")
        link_or_copy_file_atomic(src, dst, out_root=root)
    idx = read_json(root, INDEX)
    template_idx = read_json(tpl, INDEX)
    idx["weight_map"].update({k: v for k, v in template_idx["weight_map"].items() if v in passthrough})
    idx["metadata"] = template_idx["metadata"]
    idx["metadata"]["total_size"] = sum((root / s).stat().st_size for s in set(idx["weight_map"].values()))
    write_json_atomic(root / INDEX, idx)
    original.update(tensors=mixed["tensors"], layers=mixed["layers"], encoder_metadata=mixed.get("encoder_metadata", {}))
    original["shard_sha256"] = {**{s: original["shard_sha256"][s] for s in passthrough}, **mixed["shard_sha256"]}
    features = set(original["required_features"]) - {"rate_high", "rate_1p0"}
    original["required_features"] = sorted(features.union(mixed["required_features"]))
    sync_features(root, original)
