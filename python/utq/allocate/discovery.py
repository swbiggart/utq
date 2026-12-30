# SPDX-License-Identifier: Apache-2.0
"""Header-only checkpoint geometry discovery delegating to `utq._core.discovery`."""
from __future__ import annotations

import pathlib
import re
from collections.abc import Collection
from typing import Any

from .._core.discovery import (
    discover_targets,
    logical_nk as _logical_nk,
    scale_companions as _scale_companions,
)
from .._core.target_coverage import source_headers
from .types import CheckpointGeometry, ProjectionSpec, _tensor_nbytes


def _unpack_hdr_entry(val: tuple[Any, ...]) -> tuple[str, list[int], int | None]:
    if len(val) == 3:
        return str(val[0]), [int(d) for d in val[1]], int(val[2])
    return str(val[0]), [int(d) for d in val[1]], None


def read_checkpoint_tensor_headers(model_dir: str | pathlib.Path) -> dict[str, tuple[str, list[int], int]]:
    """Read `{tensor_name: (dtype, shape, exact_nbytes)}` across all shards in O(header)."""
    return source_headers(pathlib.Path(model_dir))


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


def validate_plan_targets(plan, targets, *, dense_bpw=None, codebook=None, subset=False):
    """Recompute allocation geometry from selected sources, including uniform layer plans."""
    from .._core.geometry import bpw_to_bpw_x2, srow_bytes, su_bytes, trellis_bytes
    from .._core.target_coverage import require_exact
    from ..pack import UTQ_ALIGN, default_codebook_for_bpw_x2, valid_bpw_codebook

    if plan is None:
        return
    remedy = "Regenerate the plan from the source checkpoint with matching --scope, --mode, and --exclude-proj."
    layers = plan["layers"]
    wanted = {str(lid) for lid in targets}
    if not subset or not wanted.issubset(layers):
        require_exact(wanted, list(layers), "plan layers")
    pin = (plan.get("aux_quant_adjustments") or {}).get("dense") or {}
    saved = (plan.get("convert_params") or {}).get("dense_bpw")
    dense = dense_bpw if dense_bpw is not None else saved
    pinned = bpw_to_bpw_x2(dense) if dense is not None else pin.get("bpw_x2")
    budget = plan.get("budget_breakdown_bytes") or {}
    total = 0
    dense_count = dense_bytes = 0
    for lid, rows in targets.items():
        rec = layers[str(lid)]
        assignments = rec.get("projections")
        if "projections" in rec:
            if not isinstance(assignments, dict):
                raise ValueError(f"Invalid projection map for layer {lid}. {remedy}")
            require_exact([t.prefix for t in rows], list(assignments), f"plan layer {lid}")
        elif plan.get("granularity") == "projection" or rec.get("mixed_projections"):
            raise ValueError(f"Layer {lid} lacks projection assignments. {remedy}")
        size = UTQ_ALIGN
        signs = set()
        for t in rows:
            assignment = assignments[t.prefix] if assignments else rec
            rate = assignment["bpw_x2"]
            cid = assignment.get("codebook_id", default_codebook_for_bpw_x2(rate))
            if (type(rate) is not int or type(cid) is not int or not valid_bpw_codebook(rate, cid)
                    or (codebook is not None and cid != codebook)):
                raise ValueError(f"Invalid or conflicting precision/codebook for {t.prefix}. {remedy}")
            payload = trellis_bytes(t.E, t.N, t.K, rate) + srow_bytes(t.E, t.N)
            if t.kind == "dense":
                dense_count += 1
                dense_bytes += payload
                if pinned is not None and rate != pinned:
                    raise ValueError(f"Dense precision mismatch for {t.prefix}. {remedy}")
            size += payload
            if t.su_group not in signs:
                size += su_bytes(t.K)
                signs.add(t.su_group)
        # Synthesized per-projection plans may record physical file size, including header padding.
        if (assignments is None or budget) and rec.get("bytes") != size:
            raise ValueError(
                f"Layer {lid} allocation cannot be verified ({size} bytes expected, "
                f"plan has {rec.get('bytes')}; check --mode/--exclude-proj match). {remedy}"
            )
        total += size
    if not subset and (budget.get("quantized_bytes", total) != total
                       or pin.get("n_projections", dense_count) != dense_count
                       or pin.get("bpw_x2", pinned) != pinned
                       or pin.get("trellis_and_srow_bytes", dense_bytes) != dense_bytes
                       or (pinned is not None and not dense_count)):
        raise ValueError(f"Inconsistent plan allocation or dense precision pin. {remedy}")
