# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib validation and executability checks for `utq.recipe.v1` `joint_plan` metadata."""
from __future__ import annotations

import pathlib
from typing import Any

_JP_ALLOWED_KEYS = frozenset({
    "dense_donors", "layer_dense_donor", "layer_dense_bytes", "has_explicit_dense",
    "embed", "lm_head", "max_rates", "active_expert_tiers",
    "dense_bytes_total", "embed_bytes", "lm_head_bytes", "moe_trellis_bytes",
    "ragged_overhead_bytes", "total_bytes", "target_bytes", "headroom_bytes", "candidates_evaluated",
})
_DONOR_ALLOWED_KEYS = frozenset({"bpw_x2", "codebook_id", "layer_shas", "layer_bpw_x2"})
_AUX_ALLOWED_KEYS = frozenset({"key", "bpw_x2", "codebook_id", "size_bytes", "loss", "sha256", "filename"})


def validate_joint_plan_entry(jp: Any, *, allow_local: bool) -> None:
    """Validate optional `joint_plan`, enforcing strict key allowlist and no local paths when `allow_local=False`."""
    if jp is None:
        return
    if not isinstance(jp, dict):
        raise ValueError("utq_recipe.joint_plan must be an object")
    if not allow_local:
        extra_jp = sorted(set(jp.keys()) - _JP_ALLOWED_KEYS)
        if extra_jp:
            raise ValueError(f"utq_recipe.joint_plan contains disallowed key(s) when allow_local=False: {extra_jp}")
    donors = jp.get("dense_donors")
    if donors is not None:
        if not isinstance(donors, dict):
            raise ValueError("utq_recipe.joint_plan.dense_donors must be an object")
        for dkey, dinfo in donors.items():
            if not isinstance(dinfo, dict):
                raise ValueError(f"utq_recipe.joint_plan.dense_donors[{dkey!r}] must be an object")
            if not allow_local:
                if dinfo.get("local_dir") is not None:
                    raise ValueError(
                        f"utq_recipe.joint_plan.dense_donors[{dkey!r}] must not carry local_dir when allow_local=False"
                    )
                extra_d = sorted(set(dinfo.keys()) - _DONOR_ALLOWED_KEYS)
                if extra_d:
                    raise ValueError(
                        f"utq_recipe.joint_plan.dense_donors[{dkey!r}] has disallowed key(s): {extra_d}"
                    )
    for field in ("embed", "lm_head"):
        ainfo = jp.get(field)
        if ainfo is None:
            continue
        if not isinstance(ainfo, dict):
            raise ValueError(f"utq_recipe.joint_plan.{field} must be an object")
        if not allow_local:
            if ainfo.get("path") is not None:
                raise ValueError(
                    f"utq_recipe.joint_plan.{field} must not carry path when allow_local=False"
                )
            extra_a = sorted(set(ainfo.keys()) - _AUX_ALLOWED_KEYS)
            if extra_a:
                raise ValueError(f"utq_recipe.joint_plan.{field} has disallowed key(s): {extra_a}")
        fname = ainfo.get("filename")
        if fname is not None:
            if (
                not isinstance(fname, str)
                or not fname
                or "/" in fname
                or "\\" in fname
                or ".." in pathlib.PurePosixPath(fname).parts
            ):
                raise ValueError(f"utq_recipe.joint_plan.{field}.filename={fname!r} must be a bare safe filename")


def assert_recipe_executable_for_mix(recipe: dict[str, Any]) -> None:
    """Reject provenance-only recipes or joint_plan donors missing executable locations."""
    if recipe.get("provenance_only") is True:
        raise ValueError("Refusing to mix a provenance_only recipe; re-plan from live sources/donors.")
    jp = recipe.get("joint_plan")
    if not isinstance(jp, dict):
        return
    if jp.get("has_explicit_dense"):
        donors = jp.get("dense_donors") or {}
        for lkey, dkey in (jp.get("layer_dense_donor") or {}).items():
            dinfo = donors.get(dkey)
            ldir = dinfo.get("local_dir") if isinstance(dinfo, dict) else None
            if not isinstance(ldir, str) or not ldir.strip():
                raise ValueError(
                    f"joint_plan layer {lkey!r} references dense donor {dkey!r} without a local_dir; "
                    "re-plan from live donor directories."
                )
    for field in ("embed", "lm_head"):
        ainfo = jp.get(field)
        if isinstance(ainfo, dict):
            apath = ainfo.get("path")
            if not isinstance(apath, str) or not apath.strip():
                raise ValueError(
                    f"joint_plan.{field} is missing an executable donor path; re-plan from live donor directories."
                )
