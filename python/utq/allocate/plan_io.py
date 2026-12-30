# SPDX-License-Identifier: Apache-2.0
"""Plan file loading, assignment extraction, and deterministic shard-pool key generation."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

from .._core.paths import unique_object
from ..pack import default_codebook_for_bpw_x2


def load_utq_plan(plan_path: str | pathlib.Path) -> dict[str, Any]:
    """Load and validate a `utq.plan.v1` JSON plan file."""
    p = pathlib.Path(plan_path)
    obj = json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if obj.get("schema_version") != "utq.plan.v1":
        raise ValueError(f"{p}: unsupported plan schema_version={obj.get('schema_version')!r}")
    if not isinstance(obj.get("layers"), dict) or not obj["layers"]:
        raise ValueError(f"{p}: plan contains no layers")
    return obj


def extract_plan_assignments(
    plan: dict[str, Any],
) -> tuple[dict[int, int], dict[int, int], dict[tuple[int, str], tuple[int, int]]]:
    """Return `(layer_bpw_x2, layer_codebook_id, proj_overrides[(lid, prefix)] -> (bpw_x2, codebook_id))`."""
    layer_rx2: dict[int, int] = {}
    layer_cb: dict[int, int] = {}
    proj_ov: dict[tuple[int, str], tuple[int, int]] = {}
    for lstr, linfo in plan["layers"].items():
        lid = int(lstr)
        rx2 = int(linfo["bpw_x2"])
        cid = int(linfo.get("codebook_id", default_codebook_for_bpw_x2(rx2)))
        layer_rx2[lid] = rx2
        layer_cb[lid] = cid
        if isinstance(linfo.get("projections"), dict):
            for pfx, pinfo in linfo["projections"].items():
                prx2 = int(pinfo["bpw_x2"])
                pcid = int(pinfo.get("codebook_id", default_codebook_for_bpw_x2(prx2)))
                proj_ov[(lid, str(pfx))] = (prx2, pcid)
    return layer_rx2, layer_cb, proj_ov


def extract_plan_aux_bpw(plan: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return planned `(embed_bpw, lm_head_bpw)` from `aux_quant_adjustments` (or `(None, None)`)."""
    aux = plan.get("aux_quant_adjustments")
    if not isinstance(aux, dict):
        return None, None
    out: list[float | None] = []
    for role in ("embed", "lm_head"):
        info = aux.get(role)
        if not isinstance(info, dict):
            out.append(None)
            continue
        if "bpw_x2" in info and info["bpw_x2"] is not None:
            out.append(round(0.5 * int(info["bpw_x2"]), 1))
        elif "bpw" in info and info["bpw"] is not None:
            out.append(round(float(info["bpw"]), 1))
        else:
            out.append(None)
    return out[0], out[1]


def shard_pool_key(
    *,
    model_dir_name: str,
    model_fingerprint: str = "",
    scope: str = "auto",
    adapter: str = "auto",
    layer_idx: int,
    proj_rates: dict[str, int] | None,
    proj_cbs: dict[str, int] | None,
    rate_x2: int,
    cb_id: int,
    block_ldl: int,
    damp: float,
    shrink_alpha: float | None,
    warm_steps: int,
    seed: int,
    used_hessian: bool,
    hessian_mode: str = "none",
    hessian_fingerprint: str = "",
    encoder_tag: str = "",
    cal_sig: str = "",
    weight_content_fp: str = "",
    exclude_proj: str = "",
    quant_mode: str = "",
) -> str:
    """Deterministic 16-hex content key for `--shard-pool` reuse across budget tiers."""
    payload = {
        "model": model_dir_name,
        "model_fp": model_fingerprint,
        "scope": scope,
        "adapter": adapter,
        "layer": int(layer_idx),
        "rate_x2": int(rate_x2),
        "cb_id": int(cb_id),
        "proj_rates": dict(sorted(proj_rates.items())) if proj_rates else None,
        "proj_cbs": dict(sorted(proj_cbs.items())) if proj_cbs else None,
        "block_ldl": int(block_ldl),
        "damp": f"{float(damp):.8g}",
        "shrink_alpha": f"{float(shrink_alpha):.8g}" if shrink_alpha is not None else None,
        "warm_steps": int(warm_steps),
        "seed": f"0x{int(seed) & 0xFFFFFFFF:08X}",
        "used_hessian": bool(used_hessian),
        "hessian_mode": hessian_mode,
        "hessian_fp": hessian_fingerprint,
        "encoder_tag": encoder_tag,
        "cal_sig": cal_sig,
        "weight_content_fp": weight_content_fp,
    }
    if quant_mode:
        payload.update(exclude_proj=exclude_proj, quant_mode=quant_mode)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


__all__ = [
    "extract_plan_assignments",
    "extract_plan_aux_bpw",
    "load_utq_plan",
    "shard_pool_key",
]
