# SPDX-License-Identifier: Apache-2.0
"""Tune local UTQ mixes under a measured resident text-weight budget."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

from .._core.geometry import GIB, bpw_to_bpw_x2
from .._core.overlay import base_manifest_sha256
from .._core.paths import assert_safe_output_dir, assert_safe_output_file, write_json_atomic
from ..pack import canonical_json_sha256
from . import _tune_teacher as teacher
from ._joint_solver import plan_joint_mix
from ._tune_inputs import TuneConfig, TuneUsageError, dense_recipe, preflight, uniform_recipe
from ._tune_joint import donor_options, joint_inputs, routed_overheads
from ._tune_pack import (
    AUX, CONFIG, canonical_mix, measure_payload_breakdown, read_json, sanitize_mix_recipe, stage_candidate,
    template, verify_winner,
)
from ._tune_search import schedule, search
from .exact_planner import plan_exact_per_expert_mix


def _payload_report(cfg: TuneConfig, total: int, ple: int) -> tuple[dict, str | None]:
    gpu = total - ple
    sizes = dict(gpu_gib=gpu / GIB, vram_gib=gpu / GIB, total_gib=total / GIB, ple_gib=ple / GIB)
    target, cap = int(cfg.target_gib * GIB), int(cfg.hard_vram_cap_gib * GIB)
    if total > target:
        return sizes, f"Total payload {total} exceeds budget {target} (--target-gib)"
    if gpu > cap:
        return sizes, f"GPU payload {gpu} exceeds budget {cap} (--hard-vram-cap-gib)"
    return sizes, None


def _plan(cfg: TuneConfig, index: dict, fixed: int, ple: int, params: dict, joint: dict | None) -> dict:
    planner = plan_joint_mix if joint else plan_exact_per_expert_mix
    return planner(
        index, target_bytes=cfg.planner_budget(ple), fixed_non_routed_bytes=fixed,
        **(joint or {"moe_only_overhead": True}),
        min_rate_x2=bpw_to_bpw_x2(cfg.min_bpw) if cfg.min_bpw is not None else None, **params,
    )


def _slim(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in ("per_doc", "doc_domains", "recipe")}


def _run(cfg: TuneConfig, index: dict, carriers: list[dict], work: Path, scan: Callable | None) -> dict:
    groups = cfg.gpu_groups
    placements = {}
    if groups and cfg.gpus_per_worker > 1:
        from ..hf._multi_gpu import plan_placements

        placements = plan_placements(cfg.base_dir, groups)

    templates = assert_safe_output_dir(cfg.template_dir or work / "templates", "carrier templates")
    base_sha = base_manifest_sha256(cfg.base_dir)
    if index:
        # The template already includes every resident base component.
        index = {k: v for k, v in index.items() if k not in ("index_sha256", "base_components")}
        index["base_manifest_sha256"] = base_sha
        src = min(index["sources"], key=lambda s: (s["bpw_x2"], s["codebook_id"]))
        uniform = uniform_recipe(index, src, base_sha)

    def variant(carrier):
        return carrier["number"], carrier["bf16_embed_lm_head"], carrier.get("bf16_lm_head", False)

    prepared = {}
    uniform_templates = []
    options = None
    use_resident = len(cfg.dense_carrier) > 1 or cfg.ple_mode != "auto" or cfg.include_decoupled_lm_head
    for carrier in carriers:
        recipe = uniform if index else dense_recipe(cfg.source[carrier["number"]], base_sha)
        # Reuse the first uniform template when its passthrough coverage matches the joint donor pool.
        _, base_aux, base_head = variant(carrier)
        first = prepared.get((0, base_aux, base_head)) if carrier.get("joint") else None
        if first and all(
            (first[0] / name).is_file() or base_aux or (base_head and name == AUX[1])
            or not any((d / name).is_file() for d in cfg.dense_carrier)
            for name in AUX
        ):
            tpl = first[0]
        else:
            tpl = template(templates, cfg, recipe, carrier)
        fixed, total, ple = measure_payload_breakdown(tpl, cfg.base_dir, ple_mode=cfg.ple_mode)
        joint = None
        overheads = None
        if carrier.get("joint"):
            if options is None:
                options = donor_options(cfg.dense_carrier, uniform_templates, src["shards"])
            fixed, joint = joint_inputs(tpl, total, src["shards"], options)
        elif not carrier["bf16_embed_lm_head"] and not carrier.get("bf16_lm_head"):
            uniform_templates.append(tpl)
        if index and not joint and use_resident:
            overheads = routed_overheads(tpl, src["shards"])
        carrier["fixed_non_routed_bytes"] = fixed
        prepared[variant(carrier)] = (tpl, recipe, joint, overheads, ple)

    docs = teacher.documents(cfg.base_dir, cfg.xval, cfg.tokens_per_doc)
    paths, meta = teacher.prepare_teacher(cfg.base_dir, cfg.xval, cfg.teacher_cache or work / "teacher",
                                          docs, cfg.tokens_per_doc, cfg.gpus)
    count, preload = teacher.memory_plan(
        teacher.available_gib(), min(len(groups), cfg.workers or len(groups)),
        sum(p.stat().st_size for p in paths), cfg.per_worker_gib,
    )
    records = list(teacher.read_records(paths)) if preload else None

    def evaluate(carrier: dict, params: dict, gpu: int | tuple[int, ...]) -> dict:
        tpl, recipe, joint, overheads, ple = prepared[variant(carrier)]
        fixed = carrier["fixed_non_routed_bytes"]
        if index:
            try:
                allocation = dict(params, _resident_overheads=overheads) if overheads else params
                recipe = _plan(cfg, index, fixed, ple, allocation, joint)
            except ValueError as exc:
                if "infeasible" not in str(exc).lower() and "no feasible assignment" not in str(exc):
                    raise
                # No assignment exists, so only the template's PLE size is known.
                return dict(ok=False, reason=str(exc), gpu_gib=None, vram_gib=None, total_gib=None, ple_gib=ple / GIB)
        with tempfile.TemporaryDirectory(dir=work) as scratch:
            checkpoint = tpl
            if index:
                checkpoint = Path(scratch)
                stage_candidate(checkpoint, cfg, recipe, carrier, tpl)
            manifest = read_json(checkpoint, CONFIG)
            tensor_bytes = {} if placements else None
            actual_fixed, total, actual_ple = measure_payload_breakdown(
                checkpoint, cfg.base_dir, tensor_bytes=tensor_bytes, manifest=manifest, ple_mode=cfg.ple_mode,
            )
            sizes, reason = _payload_report(cfg, total, actual_ple)
            if reason:
                return dict(ok=False, reason=reason, **sizes)
            if joint and total != recipe["joint_plan"]["total_bytes"]:
                raise ValueError("Staged payload differs from joint allocation")
            if not joint and actual_fixed != fixed:
                raise ValueError("Staged non-routed payload differs from carrier template")
            if tensor_bytes is not None:
                reason = placements[gpu].infeasible_reason(tensor_bytes, manifest["tensors"])
                if reason:
                    return dict(ok=False, reason=reason, **sizes)
            scores = teacher.score_checkpoint(
                checkpoint, cfg.base_dir if cfg.packaging_mode == "overlay" else None,
                gpu, docs, records if records is not None else teacher.read_records(paths),
            )
            digest = canonical_json_sha256(manifest["shard_sha256"])
            if joint:
                plan = recipe["joint_plan"]
                scores["layer_dense_donor"] = plan["layer_dense_donor"]
                scores["layer_dense_bpw_x2"] = {
                    layer: plan["dense_donors"][key]["layer_bpw_x2"][layer]
                    for layer, key in plan["layer_dense_donor"].items()
                }
                for kind in ("embed", "lm_head"):
                    scores[kind + "_bpw_x2"] = (plan[kind] or {}).get("bpw_x2")
            return dict(ok=True, recipe=recipe, payload_sha256=digest, **sizes, **scores)

    n_layers = len(uniform["layers"]) if index else 0
    best, history = search(carriers, n_layers, evaluate, gpus=groups[:count],
                           min_delta_nats=cfg.min_delta_nats, se_mult=cfg.se_mult)
    records = None
    winner = work / "winner"
    manifest = canonical_mix(winner, cfg, best["recipe"], best["carrier"])
    _, total, ple = measure_payload_breakdown(winner, cfg.base_dir, manifest=manifest, ple_mode=cfg.ple_mode)
    sizes, reason = _payload_report(cfg, total, ple)
    if reason:
        raise ValueError(f"Winner: {reason}")
    if canonical_json_sha256(manifest["shard_sha256"]) != best["payload_sha256"]:
        raise ValueError("Finalized winner differs from scored checkpoint")
    clean = sanitize_mix_recipe(winner, src_model=cfg.base_dir)
    if cfg.verify_winner:
        assert scan is not None
        verify_winner(winner, scan)
    assert cfg.output is not None
    winner.rename(cfg.output)
    return dict(
        teacher=meta, workers=count, teacher_preloaded=preload, winner=_slim(best), history=[_slim(r) for r in history],
        canonical_winner=dict(**sizes, recipe_sha256=clean["recipe_sha256"],
                              winner_verified=cfg.verify_winner, hygiene_ok=cfg.verify_winner),
    )


def tune_index(cfg: TuneConfig, *, scan: Callable | None = None) -> dict:
    """Plan or score candidates. Supply the publication metadata scanner for verified exports."""
    index, carriers = preflight(cfg)
    result = dict(schema="utq.index_tune.v1", ok=True, dry_run=cfg.dry_run, target_gib=cfg.target_gib,
                  hard_vram_cap_gib=cfg.hard_vram_cap_gib, packaging_mode=cfg.packaging_mode, ple_mode=cfg.ple_mode,
                  se_mult=cfg.se_mult, min_delta_nats=cfg.min_delta_nats)
    if cfg.dry_run:
        initial, steps = schedule(len(index["sources"][0]["shards"]) if index else 0)
        # A dry run validates headers without building or measuring candidate packages.
        for carrier in carriers:
            carrier.update(gpu_gib=None, vram_gib=None, total_gib=None, ple_gib=0.0 if cfg.ple_mode == "auto" else None)
        return dict(result, candidates=carriers, initial=initial, coordinates=steps)
    if cfg.verify_winner and scan is None:
        raise ValueError("Verified exports require a metadata scanner")
    assert cfg.output is not None
    assert_safe_output_dir(cfg.output.parent, "winner parent")
    if cfg.report:
        assert_safe_output_file(cfg.report, "tuning report")
    with tempfile.TemporaryDirectory(dir=cfg.output.parent, prefix=".utq-tune-") as tmp:
        result.update(_run(cfg, index, carriers, Path(tmp), scan))
    if cfg.report:
        write_json_atomic(cfg.report, result)
    return result


__all__ = ["TuneConfig", "TuneUsageError", "tune_index"]
