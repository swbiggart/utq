# SPDX-License-Identifier: Apache-2.0
"""Tune local UTQ mixes under a measured resident text-weight budget."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

from .._core.geometry import bpw_to_bpw_x2
from .._core.overlay import base_manifest_sha256
from .._core.paths import assert_safe_output_dir, assert_safe_output_file, write_json_atomic
from ..pack import canonical_json_sha256
from . import _tune_teacher as teacher
from ._tune_inputs import TuneConfig, TuneUsageError, dense_recipe, preflight, uniform_recipe
from ._tune_pack import (
    CONFIG, canonical_mix, measure_payload, read_json, sanitize_mix_recipe, stage_candidate, template, verify_winner,
)
from ._tune_search import schedule, search
from .exact_planner import plan_exact_per_expert_mix


def _plan(cfg: TuneConfig, index: dict, fixed: int, params: dict) -> dict:
    return plan_exact_per_expert_mix(
        index, target_bytes=cfg.budget, fixed_non_routed_bytes=fixed, moe_only_overhead=True,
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
    prepared = {}
    for carrier in carriers:
        recipe = uniform if index else dense_recipe(cfg.source[carrier["number"]], base_sha)
        tpl = template(templates, cfg, recipe, carrier)
        fixed, _ = measure_payload(tpl, cfg.base_dir)
        carrier["fixed_non_routed_bytes"] = fixed
        prepared[carrier["number"], carrier["bf16_embed_lm_head"]] = (tpl, recipe)

    docs = teacher.documents(cfg.base_dir, cfg.xval, cfg.tokens_per_doc)
    paths, meta = teacher.prepare_teacher(cfg.base_dir, cfg.xval, cfg.teacher_cache or work / "teacher",
                                          docs, cfg.tokens_per_doc, cfg.gpus)
    count, preload = teacher.memory_plan(
        teacher.available_gib(), min(len(groups), cfg.workers or len(groups)),
        sum(p.stat().st_size for p in paths), cfg.per_worker_gib,
    )
    records = list(teacher.read_records(paths)) if preload else None

    def evaluate(carrier: dict, params: dict, gpu: int | tuple[int, ...]) -> dict:
        tpl, recipe = prepared[carrier["number"], carrier["bf16_embed_lm_head"]]
        fixed = carrier["fixed_non_routed_bytes"]
        if index:
            try:
                recipe = _plan(cfg, index, fixed, params)
            except ValueError as exc:
                if "infeasible" not in str(exc).lower():
                    raise
                return dict(ok=False, reason=str(exc))
        with tempfile.TemporaryDirectory(dir=work) as scratch:
            checkpoint = tpl
            if index:
                checkpoint = Path(scratch)
                stage_candidate(checkpoint, cfg, recipe, carrier, tpl)
            manifest = read_json(checkpoint, CONFIG)
            tensor_bytes = {} if placements else None
            actual_fixed, total = measure_payload(
                checkpoint, cfg.base_dir, tensor_bytes=tensor_bytes, manifest=manifest,
            )
            vram = total / teacher.GIB
            if total > cfg.budget:
                return dict(ok=False, reason=f"Payload {total} exceeds budget {cfg.budget}", vram_gib=vram)
            if actual_fixed != fixed:
                raise ValueError("Staged non-routed payload differs from carrier template")
            if tensor_bytes is not None:
                reason = placements[gpu].infeasible_reason(tensor_bytes, manifest["tensors"])
                if reason:
                    return dict(ok=False, reason=reason, vram_gib=vram)
            scores = teacher.score_checkpoint(
                checkpoint, cfg.base_dir if cfg.packaging_mode == "overlay" else None,
                gpu, docs, records if records is not None else teacher.read_records(paths),
            )
            digest = canonical_json_sha256(manifest["shard_sha256"])
            return dict(ok=True, recipe=recipe, vram_gib=vram, payload_sha256=digest, **scores)

    n_layers = len(uniform["layers"]) if index else 0
    best, history = search(carriers, n_layers, evaluate, gpus=groups[:count],
                           min_delta_nats=cfg.min_delta_nats, se_mult=cfg.se_mult)
    records = None
    winner = work / "winner"
    manifest = canonical_mix(winner, cfg, best["recipe"], best["carrier"])
    _, total = measure_payload(winner, cfg.base_dir)
    if total > cfg.budget:
        raise ValueError(f"Winner exceeds hard byte budget: {total} > {cfg.budget}")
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
        canonical_winner=dict(vram_gib=total / teacher.GIB, recipe_sha256=clean["recipe_sha256"],
                              winner_verified=cfg.verify_winner, hygiene_ok=cfg.verify_winner),
    )


def tune_index(cfg: TuneConfig, *, scan: Callable | None = None) -> dict:
    """Plan or score candidates. Supply the publication metadata scanner for verified exports."""
    index, carriers = preflight(cfg)
    result = dict(schema="utq.index_tune.v1", ok=True, dry_run=cfg.dry_run, target_gib=cfg.target_gib,
                  hard_vram_cap_gib=cfg.hard_vram_cap_gib, packaging_mode=cfg.packaging_mode,
                  se_mult=cfg.se_mult, min_delta_nats=cfg.min_delta_nats)
    if cfg.dry_run:
        initial, steps = schedule(len(index["sources"][0]["shards"]) if index else 0)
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
