# SPDX-License-Identifier: Apache-2.0
"""Build resident-byte donor options once for the per-layer tuning search."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .._core.paths import read_safetensors_header, require_safe_rel_path
from ._helpers import _sha256_file
from ._joint_donors import DenseDonorSpec, _detect_3d_rate_cb, discover_aux_donors
from ._tune_pack import AUX, CONFIG, read_json


def _payload(path: Path, *, include_experts: bool = True) -> int:
    header, _, _ = read_safetensors_header(path)
    total = 0
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        if not include_experts and key.endswith(".trellis") and len(entry["shape"]) == 4:
            continue
        start, end = entry["data_offsets"]
        total += end - start
    return total


def donor_options(directories: tuple[Path, ...], templates: list[Path], layers: dict) -> dict:
    """Measure uniform templates after assembly, including routed scales and shared signs exactly once."""
    dense = []
    for i, (directory, template) in enumerate(zip(directories, templates)):
        sizes, hashes = {}, {}
        rates = {}
        precision = None
        for layer, info in layers.items():
            name = info["filename"]
            source = require_safe_rel_path(directory, name, "dense donor")
            pair = _detect_3d_rate_cb(source)
            if pair is None:
                raise ValueError(f"No dense projections in {source}")
            hashes[layer] = _sha256_file(source)
            sizes[layer] = _payload(template / name, include_experts=False)
            rates[layer] = pair[0]
            precision = precision or pair
        if precision is None:
            raise ValueError(f"No layers for dense donor {directory}")
        dense.append(DenseDonorSpec(
            key=f"dense_{i}", bpw_x2=precision[0], codebook_id=precision[1], layer_bytes=sizes,
            local_dir=str(directory.resolve()), layer_shas=hashes, layer_bpw_x2=rates,
        ))
    options = {"dense_donors": dense}
    for kind in ("embed", "lm_head"):
        donors = discover_aux_donors(directories, kind, skip_missing=True)
        options[kind + "_donors"] = [replace(d, resident_bytes=_payload(Path(d.path))) for d in donors]
    return options


def routed_overheads(template: Path, layers: dict) -> dict[str, int]:
    """Charge only the resident scales and signs once per layer, excluding safetensors padding."""
    tensors = read_json(template, CONFIG)["tensors"]
    routed = {key for key, entry in tensors.items() if entry["kind"] == "moe"}
    overheads = {}
    for layer, info in layers.items():
        header, _, _ = read_safetensors_header(template / info["filename"])
        overheads[layer] = sum(
            entry["data_offsets"][1] - entry["data_offsets"][0]
            for key, entry in header.items()
            if key.endswith((".scales", ".signs")) and key.rsplit(".", 1)[0] in routed
        )
    return overheads


def joint_inputs(template: Path, total: int, layers: dict, options: dict) -> tuple[int, dict]:
    """The solver prices the entire layer and each quantized auxiliary shard."""
    fixed = total - sum(_payload(template / info["filename"]) for info in layers.values())
    selected = dict(options)
    for kind, name in zip(("embed", "lm_head"), AUX):
        if (template / name).is_file():
            fixed -= _payload(template / name)
        else:
            selected[kind + "_donors"] = []
    return fixed, selected
