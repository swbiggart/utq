# SPDX-License-Identifier: Apache-2.0
"""Model one token of decoder weight traffic from headers and allocation geometry."""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from .._cli_util import CliUsageError, fmt_size
from .._core.discovery import _config_text_int
from .._core.geometry import GIB, pad_up, su_bytes
from .._core.model_specs import is_mtp_key
from .._core.paths import assert_contained_file, unique_object
from ..allocate import CheckpointGeometry, read_checkpoint_tensor_headers
from ..allocate.discovery import _scale_companions
from ..allocate.planner import _read_dir_config_json
from ..pack import UTQ_ALIGN, UTQ_EMBED_LEAF_NAMES
from ..pack.aux_quant import aux_scale_key_for_weight
from ..vision.detect import is_vision_tensor_key

Headers = dict[str, tuple[str, list[int], int]]
_EMBED = UTQ_EMBED_LEAF_NAMES | {"embed"}
_HEAD = {"lm_head", "output", "embed_out", "head"}
_PROMOTION_LISTS = ("int8_promoted_tensors", "bf16_promoted_tensors")


def routing_fraction(config: dict) -> Fraction | None:
    """Require both routing counts. Generation defaults do not describe MoE routing."""
    text = config.get("text_config")

    def count(*keys: str) -> int | None:
        return _config_text_int(text, *keys) or _config_text_int(config, *keys)

    k = count("num_experts_per_tok")
    n = count("num_experts", "n_routed_experts", "num_local_experts")
    if k and n and k <= n:
        return Fraction(k, n)
    return None


def read_manifest(root: Path, headers: Headers | None = None) -> dict | None:
    path = assert_contained_file(root, "utq_config.json", "active bytes")
    if path is None:
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(manifest, dict):
        raise ValueError("Expected an object in utq_config.json")
    for field in ("int8_gs64_tensors", *_PROMOTION_LISTS):
        names = manifest.get(field, [])
        if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
            raise ValueError(f"Expected a list of tensor names for {field} in utq_config.json")
    if headers is not None:
        for key in manifest.get("int8_gs64_tensors", ()):
            if key not in headers or headers[key][0] != "I8" or aux_scale_key_for_weight(key) not in headers:
                raise ValueError(f"Stale int8_gs64 entry for {key} in utq_config.json")
    return manifest


def _promotions(manifest: dict) -> set[str]:
    promoted = set(manifest.get("int8_promoted_tensors", ())) | set(manifest.get("bf16_promoted_tensors", ()))
    return promoted.intersection(manifest.get("int8_gs64_tensors", ()))


def runtime_headers(headers: Headers, manifest: dict, geom: CheckpointGeometry) -> Headers:
    """Charge promoted passthrough tensors at BF16 size for profile budget checks."""
    promoted = _promotions(manifest)
    if not promoted:
        return headers
    adjusted = headers.copy()
    skip = set(geom.offloaded_names)
    for rows in geom.layer_projections.values():
        for p in rows:
            skip.update(p.consumed_keys)
    for key in promoted - skip:
        scale = aux_scale_key_for_weight(key)
        if key not in headers or scale not in headers or scale in skip:
            raise ValueError(f"Missing resident int8_gs64 weight or scale for {key}")
        dtype, shape, size = headers[key]
        adjusted[key] = (dtype, shape, size * 2)
        adjusted[scale] = (*headers[scale][:2], 0)
    return adjusted


def _number(value: Fraction) -> int | float:
    return int(value) if value.denominator == 1 else float(value)


def active_bytes(
    headers: Headers, config: dict, manifest: dict | None = None, *,
    plan: dict | None = None, geometry: CheckpointGeometry | None = None,
) -> dict[str, Any]:
    """Exclude file padding, KV, runtime reserves and offloaded tensors from active reads."""
    manifest = manifest or {}
    route = routing_fraction(config)
    text = config["text_config"] if isinstance(config.get("text_config"), dict) else config
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", True))
    counts = dict.fromkeys((
        "dense_quant_bytes", "dense_bf16_bytes", "dense_other_bytes", "shared_expert_bytes",
        "embed_lookup_bytes", "lm_head_bytes", "aux_int8_bytes", "aux_int8_packed_bytes",
        "aux_int8_promoted_bf16_bytes", "routed_moe_bytes",
    ), 0)
    bf16 = routed_bf16 = 0
    tied_bytes = tied_bf16 = 0
    skip: set[str] = set()
    notes = []

    def add(key: str, size: int, dtype: str, *, lookup: int = 0, moe: bool = False) -> None:
        nonlocal bf16, routed_bf16, tied_bytes, tied_bf16
        if is_vision_tensor_key(key) or is_mtp_key(key):
            return
        parts = key.split(".")
        if "shared_expert" in parts or "shared_experts" in parts:
            category = "shared_expert_bytes"
        elif moe or "experts" in parts:
            counts["routed_moe_bytes"] += size
            if dtype == "BF16":
                routed_bf16 += size
            return
        elif lookup:
            tied_bytes += size
            if dtype == "BF16":
                tied_bf16 += size
            category, size = "embed_lookup_bytes", lookup
        elif parts[-1] in _HEAD:
            category = "lm_head_bytes"
        elif dtype == "BF16":
            category = "dense_bf16_bytes"
        elif dtype == "I8":
            category = "aux_int8_bytes"
        elif dtype == "UTQ" or dtype.startswith(("F8_", "U8", "I4")):
            category = "dense_quant_bytes"
        else:
            category = "dense_other_bytes"
        counts[category] += size
        if dtype == "BF16":
            bf16 += size

    if plan is not None:
        assert geometry is not None
        skip.update(geometry.offloaded_names)
        for lid, projections in geometry.layer_projections.items():
            layer = plan["layers"][str(lid)]
            signs = set()
            for p in projections:
                skip.update(p.consumed_keys)
                assignment = layer.get("projections", {}).get(p.prefix, layer)
                size = p.trellis_bytes(assignment["bpw_x2"]) + p.srow_bytes()
                if p.su_group not in signs:
                    size += p.su_bytes()
                    signs.add(p.su_group)
                add(p.prefix, size, "UTQ", moe=p.kind == "moe")
        for role in ("embed", "lm_head"):
            aux = plan.get("aux_quant_adjustments", {}).get(role)
            if not aux:
                continue
            key = aux["key"]
            skip.add(key)
            skip.update(_scale_companions(key, headers))
            size = aux["utq_bytes"] - UTQ_ALIGN
            rows, width = aux["shape"]
            signs_size = su_bytes(width)
            row = (size - signs_size) // pad_up(rows, 32) + signs_size
            add(key.removesuffix(".weight"), size, "UTQ", lookup=row if role == "embed" else 0)
        resident = plan["budget_breakdown_bytes"]["total_resident_bytes"]
    else:
        # Match the allocator's default offload pattern, including shards and scales.
        skip.update(key for key in headers if ".ple_embedding.ngram_embedding." in key)
        resident = sum(entry[2] for key, entry in headers.items() if key not in skip)
        if manifest.get("packaging_mode") == "overlay":
            notes.append("Overlay only. External base weights are excluded.")

    if manifest.get("int8_gs64_tensors") and not any(field in manifest for field in _PROMOTION_LISTS):
        notes.append(
            "Packed INT8 bytes are reported. The runtime decides whether to promote non-hyper-connection "
            "INT8 tensors to BF16 at load time."
        )
    promoted = _promotions(manifest)
    for key in manifest.get("int8_gs64_tensors", ()):
        if key in skip:
            continue
        scale = aux_scale_key_for_weight(key)
        if key not in headers or scale not in headers:
            raise ValueError(f"Missing int8_gs64 weight or scale for {key}")
        skip.update((key, scale))
        packed = headers[key][2] + headers[scale][2]
        counts["aux_int8_packed_bytes"] += packed
        if key in promoted:
            size = 2 * headers[key][2]
            counts["aux_int8_promoted_bf16_bytes"] += size
            if not (plan and plan.get("experimental_profile")):
                resident += size - packed
            add(key, size, "BF16")
        else:
            add(key, packed, "I8")

    if counts["aux_int8_promoted_bf16_bytes"]:
        notes.append(f"INT8 promoted to BF16: {fmt_size(counts['aux_int8_promoted_bf16_bytes'])}.")
    for key, (dtype, shape, size) in headers.items():
        if key in skip:
            continue
        prefix, _, suffix = key.rpartition(".")
        leaf = prefix.rsplit(".", 1)[-1]
        lookup = 0
        if leaf in _EMBED and shape and shape[0] > 0:
            # One logical row of trellis and scales, plus the entire input sign vector.
            rows = shape[0] * (32 if suffix == "trellis" else 1)
            lookup = size if suffix == "signs" else size // rows
        if suffix in {"trellis", "trellis_flat", "scales", "signs", "expert_bpw_x2", "expert_codebook_id"}:
            dtype = "UTQ"
        add(prefix, size, dtype, lookup=lookup, moe=suffix == "trellis" and len(shape) == 4)

    if not counts["lm_head_bytes"]:
        if not tied_bytes:
            notes.append("No lm_head or embedding table found. Output projection bytes are excluded.")
        elif tied:
            # The same resident table also serves as a full vocabulary projection.
            counts["lm_head_bytes"] = tied_bytes
            bf16 += tied_bf16

    routed = counts["routed_moe_bytes"]
    if route is None:
        if routed:
            notes.append("Missing or invalid num_experts_per_tok or expert count. All routed bytes are counted.")
        if plan and plan.get("experimental_profile") == "balanced":
            notes.append("Without a routing fraction, balanced matches quality.")
    fraction = route or Fraction(1)
    routed_active = routed * fraction
    embed_head = counts["embed_lookup_bytes"] + counts["lm_head_bytes"]
    active = (routed_active + embed_head + counts["shared_expert_bytes"] + counts["aux_int8_bytes"]
              + counts["dense_quant_bytes"] + counts["dense_bf16_bytes"] + counts["dense_other_bytes"])
    breakdown = {
        **counts, "embed_lm_head_bytes": embed_head, "routed_moe_active_bytes": _number(routed_active),
        "routed_active_estimated": bool(routed and route is not None), "total_resident_bytes": resident,
        "active_fraction_of_resident": float(active / resident) if resident else 0.0,
        "bf16_active_share": float((bf16 + routed_bf16 * fraction) / active) if active else 0.0,
        "notes": notes,
    }
    total = round(active)
    return {"active_bytes_per_token": total, "active_gib_per_token": total / GIB,
            "active_bytes_breakdown": breakdown}


def active_summary(info: dict) -> str:
    b = info["active_bytes_breakdown"]
    return " ".join([fmt_size(info["active_bytes_per_token"]), *b["notes"]])


def inspect_directory(root: Path, *, sha256: bool, as_json: bool) -> str:
    from ..vision.detect import detect_vision_quantization, tensor_count, vision_label

    manifest = read_manifest(root)
    if manifest is None:
        raise CliUsageError("Inspect a UTQ directory containing utq_config.json or a single .safetensors shard")
    if sha256:
        raise CliUsageError("--sha256 requires a single shard. Use utq verify DIR --check-sha256 for a directory.")
    headers = read_checkpoint_tensor_headers(root)
    info = active_bytes(headers, _read_dir_config_json(root) or {}, manifest)
    info["vision_quantization"] = detect_vision_quantization(manifest)
    info.update(model_dir_name=root.name, n_tensors=len(headers), format=manifest.get("format", "utq.v1"))
    if as_json:
        return json.dumps(info, indent=2)
    lines = [f"Model:                  {root.name} ({info['format']}, {tensor_count(len(headers))})"]
    if info["vision_quantization"]["vision_quantized"] or any(map(is_vision_tensor_key, headers)):
        lines.append(f"Vision:                 {vision_label(info['vision_quantization'])}")
    lines.append(f"Resident:               {fmt_size(info['active_bytes_breakdown']['total_resident_bytes'])}")
    lines.append(f"Active/token (modeled): {active_summary(info)}")
    return "\n".join(lines)
