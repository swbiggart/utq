# SPDX-License-Identifier: Apache-2.0
"""Header-only checkpoint geometry discovery delegating to `utq._core.discovery`."""
from __future__ import annotations

import json
import pathlib
import re
from collections.abc import Collection
from typing import Any

from .._core.discovery import (
    discover_targets,
    logical_nk as _logical_nk,
    scale_companions as _scale_companions,
)
from .._core.paths import assert_contained_file, read_safetensors_header, require_safe_rel_path
from .types import CheckpointGeometry, ProjectionSpec, _tensor_nbytes


def _unpack_hdr_entry(val: tuple[Any, ...]) -> tuple[str, list[int], int | None]:
    if len(val) == 3:
        return str(val[0]), [int(d) for d in val[1]], int(val[2])
    return str(val[0]), [int(d) for d in val[1]], None


def read_checkpoint_tensor_headers(model_dir: str | pathlib.Path) -> dict[str, tuple[str, list[int], int]]:
    """Read `{tensor_name: (dtype, shape, exact_nbytes)}` across all shards in O(header)."""
    mdir = pathlib.Path(model_dir)
    idx_path = assert_contained_file(mdir, "model.safetensors.index.json", "read_checkpoint_tensor_headers")
    shard_files: list[pathlib.Path]
    if idx_path is not None:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map", {})
        unique_shards = sorted(set(str(v) for v in wmap.values()))
        shard_files = [require_safe_rel_path(mdir, s, "read_checkpoint_tensor_headers") for s in unique_shards]
    else:
        single = assert_contained_file(mdir, "model.safetensors", "read_checkpoint_tensor_headers")
        if single is not None:
            shard_files = [single]
        else:
            shard_files = [
                require_safe_rel_path(mdir, sp.name, "read_checkpoint_tensor_headers")
                for sp in sorted(mdir.glob("*.safetensors"))
            ]
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found under {mdir}")

    headers: dict[str, tuple[str, list[int], int]] = {}
    for sp in shard_files:
        hdr, _, _ = read_safetensors_header(sp)
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            offs = info.get("data_offsets", [0, 0])
            nb = int(offs[1]) - int(offs[0])
            headers[name] = (str(info["dtype"]), [int(d) for d in info["shape"]], nb)
    return headers


def analyze_checkpoint_geometry(
    headers: dict[str, tuple[Any, ...]],
    model_dir_name: str,
    scope: str = "auto",
    offload_patterns: list[str] | None = None,
    *,
    strict_moe: bool = True,
    config: dict[str, Any] | None = None,
    exclude_proj: Collection[str] | None = None,
) -> CheckpointGeometry:
    """Discover quantizable projections and exact fixed/offloaded byte totals from headers."""
    try:
        layer_prefix, discovered_by_layer, consumed = discover_targets(
            headers, scope=scope, config=config, strict_moe=strict_moe, exclude_proj=exclude_proj
        )
    except RuntimeError as exc:
        if "No transformer layers discovered" in str(exc):
            raise RuntimeError(f"No transformer layers discovered in checkpoint {model_dir_name!r}") from exc
        raise

    layer_projections: dict[int, list[ProjectionSpec]] = {}
    for lid, tgts in discovered_by_layer.items():
        layer_projections[lid] = [
            ProjectionSpec(
                layer_idx=t.layer_idx,
                prefix=t.prefix,
                short_name=t.short_name,
                kind=t.kind,
                E=t.E,
                N=t.N,
                K=t.K,
                su_group=t.su_group,
                consumed_keys=t.consumed_keys,
            )
            for t in tgts
        ]

    if not layer_projections:
        raise RuntimeError(
            f"No quantizable projections discovered in {model_dir_name!r} for scope={scope!r} "
            f"(layer_prefix={layer_prefix!r})"
        )

    eff_offload = list(offload_patterns) if offload_patterns is not None else []
    if offload_patterns is None and any(".ple_embedding.ngram_embedding." in k for k in headers):
        eff_offload.append(r"\.ple_embedding\.ngram_embedding\.")
    off_rxs = [re.compile(pat) for pat in eff_offload]
    fixed_resident_bytes = 0
    offloaded_bytes = 0
    quantized_source_bytes = 0
    fixed_cnt = 0
    off_cnt = 0
    off_names: list[str] = []

    for name, raw_entry in headers.items():
        dt, sh, explicit_nb = _unpack_hdr_entry(raw_entry)
        nb = _tensor_nbytes(dt, sh, explicit_nb)
        if name in consumed:
            if any(rx.search(name) for rx in off_rxs):
                raise ValueError(
                    f"--offload-pattern matched quantized tensor {name!r}; "
                    "offload patterns must target non-quantized resident tables only"
                )
            quantized_source_bytes += nb
            continue
        if any(rx.search(name) for rx in off_rxs):
            offloaded_bytes += nb
            off_cnt += 1
            off_names.append(name)
        else:
            fixed_resident_bytes += nb
            fixed_cnt += 1

    return CheckpointGeometry(
        model_dir_name=model_dir_name,
        layer_prefix=layer_prefix,
        layer_ids=sorted(layer_projections.keys()),
        layer_projections=layer_projections,
        fixed_resident_bytes=fixed_resident_bytes,
        offloaded_bytes=offloaded_bytes,
        fixed_tensor_count=fixed_cnt,
        offloaded_tensor_count=off_cnt,
        quantized_source_bytes=quantized_source_bytes,
        offloaded_names=sorted(off_names),
    )


__all__ = [
    "_logical_nk",
    "_scale_companions",
    "_unpack_hdr_entry",
    "analyze_checkpoint_geometry",
    "read_checkpoint_tensor_headers",
]
