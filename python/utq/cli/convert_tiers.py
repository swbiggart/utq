# SPDX-License-Identifier: Apache-2.0
"""Plan all conversion budgets before starting the shared calibration pass."""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

from .._cli_util import CliUsageError
from .._core.geometry import GIB
from . import convert_preflight as preflight
from ._convert_helpers import (
    _collect_convert_gdn_warnings, _deepest_existing_ancestor, _extract_plan_summary, _render_dry_run_text,
)
from .cmd_publish import check_recipe_destination
from .eta_live import format_eta_human
from .plan_render import render_plan


def tier_arguments(args: argparse.Namespace) -> list[argparse.Namespace]:
    if args.tiers is None:
        return [args]
    if not args.output or Path(args.output).name in ("", ".."):
        raise CliUsageError("--tiers requires an output directory")
    try:
        budgets = [float(s) for s in args.tiers.split(",")]
    except ValueError as exc:
        raise CliUsageError("--tiers requires comma-separated GiB budgets") from exc
    if len(set(budgets)) != len(budgets) or any(not math.isfinite(x) or x <= 0 for x in budgets):
        raise CliUsageError("--tiers requires distinct positive finite GiB budgets")
    if args.mode == "sequential" or args.allow_rtn_fallback:
        raise CliUsageError("--tiers requires standard mode with calibration or --hessian-dir")
    if args.eval_output_json:
        raise CliUsageError("Omit --eval-output-json with --tiers. Use --json to collect all summaries.")
    root = Path(args.output).expanduser()
    jobs = []
    for budget in budgets:
        job = copy.copy(args)
        job.tiers, job.target_gib = None, budget
        label = str(int(budget)) if budget.is_integer() else str(budget)
        job.output = str(root / f"{label}G")
        job.shard_pool = args.shard_pool or str(root / "shard-pool")
        if not args.hessian_dir:
            job.save_hessians_dir = args.save_hessians_dir or str(root / "hessians")
        jobs.append(job)
    return jobs


def _estimate(args, ctx, info):
    """Illustrative throughput assumptions, exposed alongside every estimate."""
    count = len(ctx["gpus"] or [0])
    source = info["source_gib"]
    weights = ctx.get("target_weights") or source * GIB / 2
    tokens = ctx["max_docs"] * args.tokens_per_doc if ctx["route"] != "pre_captured" else 0
    hours = (weights / (args.encode_mweights_s * 1e6) + tokens / 1000) / 3600
    disk = info["remaining_output_gib"] + info["temp_hessian_gib"]
    if ctx["pv_corpus"]:
        disk += info["est_output_gib"]
    info.update(
        gpu_hours=hours, eta_seconds=hours * 3600 / count, peak_disk_gib=max(disk, info["capture_peak_gib"]),
        peak_ram_gib=source * 1.1 + ctx.get("wave_gib", 0),
        encode_mweights_s=args.encode_mweights_s, calibration_tokens_s=1000,
    )


def _preview(args, ctx, resources):
    out_dir, model_dir, plan_obj = ctx["out_dir"], ctx["model_dir"], ctx["plan_obj"]
    dry_payload: dict[str, Any] = {
        **(ctx.get("vision") or {}),
        "preflight": resources, "eval": ctx["eval_options"] is not None,
        "ok": True, "dry_run": True, "model_dir": str(model_dir), "out_dir": str(out_dir),
        "route": ctx["route"], "mode": ctx["mode"], "deterministic": ctx["deterministic"],
        "bpw_spec": ctx["bpw_spec"], "packaging_mode": ctx["pkg_mode"],
        "ple_quant": ctx["ple_quant"], "passthrough_quant": ctx["pt_quant"], "mtp_quant": ctx["mtp_quant"],
        "dataset": ctx["dataset_eff"], "check_sha256": bool(args.check_sha256),
        "pv_tune": bool(ctx["pv_corpus"]), "pv_out_dir": str(out_dir),
        "max_docs": ctx["max_docs"], "aux_sim": ctx["aux_sim"],
        "replayed_from_plan": ctx["replayed_attrs"],
        "memory_budget": plan_obj.get("memory_budget") if isinstance(plan_obj, dict) else None,
        "plan_summary": _extract_plan_summary(plan_obj),
    }
    ctx["gdn_warnings"] = _collect_convert_gdn_warnings(ctx, dry_payload)
    dry_payload.update(source_format=ctx["source_format"], target_gib=args.target_gib,
                       shard_pool=str(ctx["shard_pool"]) if ctx["shard_pool"] else None)
    return dry_payload


def _check_shared_space(jobs):
    """All tiers share the capture. Check each against free space while reserving the pack once."""
    _, first, initial, _ = jobs[0]
    peak = initial["capture_peak_gib"]
    if not peak:
        return
    scratch = _deepest_existing_ancestor(first["save_h_dir"].resolve())[0]
    available = shutil.disk_usage(scratch).free / GIB
    for _, ctx, info, _ in jobs:
        volume = _deepest_existing_ancestor(ctx["out_dir"].resolve())[0]
        need = peak
        if volume.stat().st_dev == scratch.stat().st_dev and info["hard_check_reliable"]:
            need = max(peak, initial["temp_hessian_gib"] + info["remaining_output_gib"])
        error = preflight.output_space_error(need, available)
        if error and not info["disk_error"]:
            info["disk_error"] = f"{ctx['out_dir'].name} with shared Hessians: {error}"
            info["warnings"].append(info["disk_error"])


def run_conversions(args, validate, execute) -> int:
    if not math.isfinite(args.encode_mweights_s) or args.encode_mweights_s <= 0:
        raise CliUsageError("--encode-mweights-s must be positive and finite")
    jobs = []
    for job in tier_arguments(args):
        if jobs:
            # Resolve the Hub revision once. All budgets use the very same snapshot.
            job._source_identity = jobs[0][1]["source_identity"]
            job.model_pos, job.model_dir = str(jobs[0][1]["model_dir"]), None
        ctx = validate(job)
        check_recipe_destination(ctx["out_dir"])
        if jobs and ctx["save_h_dir"]:
            first = jobs[0][1]
            if (ctx["scope"], ctx["expected_prefixes"]) != (first["scope"], first["expected_prefixes"]):
                raise CliUsageError("Tier plans must share one calibration scope")
            first["auto_fisher"] |= ctx["auto_fisher"]
            ctx.update(route="pre_captured", hessian_dir=ctx["save_h_dir"], save_h_dir=None, cal_dev="none")
        info = preflight.compute_convert_preflight(ctx, ctx["out_dir"], args=job)
        _estimate(job, ctx, info)
        jobs.append((job, ctx, info, _preview(job, ctx, info)))

    results = []
    totals = {k: sum(info[k] for _, _, info, _ in jobs) for k in ("gpu_hours", "eta_seconds", "peak_disk_gib")}
    totals["peak_ram_gib"] = max(info["peak_ram_gib"] for _, _, info, _ in jobs)
    if args.tiers is not None:
        _check_shared_space(jobs)
    if len(jobs) > 1 and totals["peak_disk_gib"] > jobs[0][2]["free_disk_gib"]:
        jobs[0][2]["warnings"].append(
            "Combined tier and Hessian estimates exceed free space on the output volume. "
            "Check scratch volumes and shard reuse before encoding."
        )
    if not args.dry_run:
        for _, _, info, _ in jobs:
            if info["disk_error"]:
                raise CliUsageError(info["disk_error"])
    for job, ctx, info, payload in jobs:
        if args.dry_run:
            results.append(payload)
            if not args.json:
                print(_render_dry_run_text(payload) + "\n" + preflight.render_preflight(info))
                if payload["eval"]:
                    print("  Evaluation: enabled after verification")
                if ctx["plan_obj"] is not None:
                    print(render_plan(ctx["plan_obj"], stream=sys.stdout))
        else:
            try:
                if results:
                    # Earlier tiers consume disk and may populate the shared pool.
                    info = preflight.compute_convert_preflight(ctx, ctx["out_dir"], args=job)
                results.append(execute(job, ctx, info))
            except Exception as exc:
                if not results:
                    raise
                failed = ctx["out_dir"].name
                error = f"{type(exc).__name__}: {exc}"
                if args.json:
                    print(json.dumps({"ok": False, "dry_run": False, "tiers": results, "estimate": totals,
                                      "failed_tier": failed, "error": error}, indent=2))
                else:
                    print(f"{failed} failed after {len(results)} completed tiers. {error}", file=sys.stderr)
                return 1
    ok = all(r["ok"] for r in results)
    if args.json:
        response = {"ok": ok, "dry_run": args.dry_run, "tiers": results, "estimate": totals}
        print(json.dumps(response if args.tiers is not None else results[0], indent=2))
    elif args.dry_run:
        print(f"Estimate: {totals['gpu_hours']:.3f} GPU-hours, ETA {format_eta_human(totals['eta_seconds'])}, "
              f"peak RAM {totals['peak_ram_gib']:.2f} GiB, additional peak disk {totals['peak_disk_gib']:.2f} GiB "
              f"at {args.encode_mweights_s:g} M weights/s and 1,000 calibration tokens/s per GPU.")
    return 0 if ok else 1
