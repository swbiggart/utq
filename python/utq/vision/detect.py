# SPDX-License-Identifier: Apache-2.0
"""Report vision quantization independently of the text evaluation."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .._core.model_specs import LAYER_PREFIX_PATTERNS, is_visual_key
from .._core.paths import assert_contained_file, read_safetensors_header, unique_object


def is_vision_tensor_key(key: str) -> bool:
    """A visual name inside a decoder layer still belongs to the text backbone."""
    return is_visual_key(key) and not any(pattern.match(key) for _, pattern in LAYER_PREFIX_PATTERNS)


def detect_vision_quantization(utq_cfg_or_dir) -> dict[str, Any]:
    cfg = {} if utq_cfg_or_dir is None else utq_cfg_or_dir
    if not isinstance(cfg, Mapping):
        path = assert_contained_file(Path(cfg), "utq_config.json", "detect_vision_quantization")
        cfg = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object) if path else {}
    params = count = weighted = 0
    rates, shards = set(), set()
    for prefix, info in (cfg.get("tensors") or {}).items():
        if not is_vision_tensor_key(prefix):
            continue
        count += 1
        shape = info.get("orig_shape") or info.get("shape")
        size = math.prod(shape) if shape else 0
        params += size
        if info.get("bpw_x2") is not None:
            rx2 = int(info["bpw_x2"])
            rates.add(rx2)
            weighted += size * rx2
        else:
            rates.update(map(int, info.get("bpw_x2_set", [])))
            weighted += size * 2 * float(info.get("avg_bpw", 0))
        if info.get("shard"):
            shards.add(info["shard"])
    return {
        "vision_quantized": bool(count), "vision_tensor_count": count, "vision_params": params,
        "vision_bpw_x2_set": sorted(rates), "vision_avg_bpw": weighted / (2 * params) if params and rates else None,
        "vision_shards": sorted(shards), "eval_scope": "text_only_vision_untested" if count else "text_only",
    }


def shard_vision(path: Path, meta: dict) -> tuple[dict, bool]:
    """Use physical dimensions when older shards omit the original shape map."""
    header = read_safetensors_header(path)[0]
    shapes = json.loads(meta.get("orig_shapes_json", "{}"))
    tensors = {}
    for key, info in header.items():
        if key.endswith(".trellis") and is_vision_tensor_key(key):
            prefix = key.removesuffix(".trellis")
            rows, cols, words = info["shape"][-3:]
            tensors[prefix] = {"orig_shape": shapes.get(prefix, [32 * rows, 8 * cols]),
                               "bpw_x2": words // 4, "shard": path.name}
    return detect_vision_quantization({"tensors": tensors}), any(map(is_vision_tensor_key, header))


def tensor_count(count: int, *, quantized=False) -> str:
    noun = "tensor" if count == 1 else "tensors"
    return f"{count} quantized {noun}" if quantized else f"{count} {noun}"


def vision_label(vision: dict | None) -> str:
    if not vision or not vision.get("vision_quantized"):
        return "No quantized vision tensors"
    avg = vision.get("vision_avg_bpw")
    precision = f", {avg:.2f} bpw average" if avg is not None else ""
    return f"Vision encoder quantized ({tensor_count(vision.get('vision_tensor_count', 0))}{precision})"


def vision_notice(vision: dict | None, *, markdown: bool = False) -> list[str]:
    if not vision or not vision.get("vision_quantized"):
        return []
    notice = "This text-only evaluation (KL/PPL) does not measure vision encoder fidelity."
    if markdown:
        return [f"> **{vision_label(vision)}.** {notice}", ""]
    return [f"{vision_label(vision)}. {notice}"]
