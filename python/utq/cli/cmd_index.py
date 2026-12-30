# SPDX-License-Identifier: Apache-2.0
"""CLI handlers for `mix`, `index plan`, and UTQ Index `plan` (plus re-exports from `cmd_index_ops`)."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tempfile
from typing import Any

from .._cli_util import CliUsageError, resolve_progress_jsonl
from .._core.geometry import GIB
from .._core.paths import write_json_atomic
from ..allocate import finalize_memory_budget, plan_source_mix, resolve_vram_budget_from_args
from ..index import (
    MixHorizonTUI,
    build_utq_index,
    format_rate_histogram,
    mix_from_recipe,
    parse_mix_bpw_x2,
    plan_exact_per_expert_mix,
    plan_joint_mix,
    publish_recipe_to_hf,
)
from ..pack import canonical_json_sha256
from ..pack.index_schemas import budget_component_warnings
from .cmd_index_ops import (
    _cmd_index_build,
    _cmd_index_stats,
    _cmd_index_tune,
    _cmd_index_verify,
    _cmd_search,
    _cmd_trace_router,
    _discover_index_model_config,
    _resolve_hf_token,
)


def _has_joint_flags(args: argparse.Namespace) -> bool:
    return bool(
        getattr(args, "joint_dense", False)
        or getattr(args, "dense_donor", None)
        or getattr(args, "embed_donor", None)
        or getattr(args, "lm_head_donor", None)
        or getattr(args, "max_rates", None) is not None
    )


def _parse_component_overrides(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise CliUsageError(f"invalid --budget-component {item!r}: expected NAME=VARIANT (e.g. dense=bf16)")
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise CliUsageError(f"invalid --budget-component {item!r}: NAME and VARIANT must be non-empty")
        out[k] = v
    return out


def _load_index_source(
    index_spec: str | None,
    source_specs: list[str] | None,
    *,
    allow_cross_author: bool = False,
    hf_token: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Return `(index_doc, is_remote)` pinning HF index revisions before download."""
    if index_spec:
        ip = pathlib.Path(index_spec).expanduser()
        if ip.is_file():
            return json.loads(ip.read_text(encoding="utf-8")), False
        if ip.is_dir() and (ip / "utq_index.json").is_file():
            return json.loads((ip / "utq_index.json").read_text(encoding="utf-8")), False
        if "/" in index_spec:
            from huggingface_hub import HfApi, hf_hub_download

            repo_id, raw_rev = index_spec.split("@", 1) if "@" in index_spec else (index_spec, None)
            repo_id = repo_id.strip()
            api = HfApi(token=hf_token)
            info = api.repo_info(repo_id=repo_id, revision=raw_rev, repo_type="model")
            pinned = str(getattr(info, "sha", "") or raw_rev or "")
            local = pathlib.Path(
                hf_hub_download(repo_id=repo_id, filename="utq_index.json", revision=pinned or None, token=hf_token)
            )
            return json.loads(local.read_text(encoding="utf-8")), True
        raise CliUsageError(f"--index path or repo not found: {index_spec!r}")
    if source_specs:
        with tempfile.TemporaryDirectory(prefix="utq_ephemeral_index_") as td:
            return (
                build_utq_index(
                    list(source_specs),
                    out_path=pathlib.Path(td) / "utq_index.json",
                    allow_cross_author=allow_cross_author,
                    hf_token=hf_token,
                ),
                False,
            )
    raise CliUsageError("specify either --index <path|owner/repo> or one or more --source <path|owner/repo>")


def _validate_source_plan_args(
    args: argparse.Namespace,
    *,
    force_exact: bool = False,
) -> tuple[Any, Any, int | None, float | None, float, float, bool, bool]:
    idx_arg = getattr(args, "index", None)
    src_arg = getattr(args, "source", None)
    if idx_arg and src_arg:
        raise CliUsageError("cannot combine --index and --source; pass either --index or repeatable --source")
    target_bytes = getattr(args, "target_bytes", None)
    target_gib_raw = getattr(args, "target_gib", None)
    dev_mem_gib = getattr(args, "device_memory_gib", None)
    local_ckpt = getattr(args, "local_checkpoint", None)
    min_diff = bool(getattr(args, "minimize_diff", False))
    exp_hashes_arg = getattr(args, "expert_hashes", None)
    use_joint = _has_joint_flags(args)
    if min_diff and not local_ckpt:
        raise CliUsageError("--minimize-diff requires --local-checkpoint DIR")
    if exp_hashes_arg and not local_ckpt:
        raise CliUsageError("--expert-hashes requires --local-checkpoint DIR")
    if local_ckpt and getattr(args, "dense_carrier", None):
        raise CliUsageError("cannot combine --local-checkpoint and --dense-carrier")
    if use_joint and local_ckpt:
        raise CliUsageError("cannot combine joint donor flags with --local-checkpoint")
    if use_joint and getattr(args, "dense_carrier", None):
        raise CliUsageError("cannot combine joint donor flags with --dense-carrier")
    raw_gran = getattr(args, "granularity", None)
    use_exact = (
        force_exact
        or use_joint
        or min_diff
        or (bool(local_ckpt) and raw_gran in (None, "expert"))
        or any(
            getattr(args, a, None) is not None
            for a in ("target_bytes", "fixed_non_routed_bytes", "tie_mode", "max_k", "rare_prior",
                      "role_weights", "protect_early_layers", "traffic_power", "sensitivity_file", "sensitivity_blend")
        )
    )
    n_budgets = sum(x is not None for x in (target_bytes, target_gib_raw, dev_mem_gib))
    if n_budgets > 1:
        raise CliUsageError(
            "cannot combine --target-bytes, --target-gib, and --device-memory-gib; specify exactly one budget"
        )
    if n_budgets == 0:
        raise CliUsageError(
            "--target-gib, --target-bytes, or --device-memory-gib is required when planning with --index or --source"
        )
    from ..allocate.vram_budget import validate_vram_budget_cli_flags

    try:
        validate_vram_budget_cli_flags(args)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    if target_gib_raw is not None:
        target_gib: float | None = float(target_gib_raw)
        if not math.isfinite(target_gib) or target_gib <= 0.0:
            raise CliUsageError(f"--target-gib must be a positive finite number, got {target_gib_raw}")
    elif target_bytes is not None:
        target_gib = None
        if int(target_bytes) <= 0:
            raise CliUsageError(f"--target-bytes must be a positive integer, got {target_bytes}")
    else:
        target_gib = None
        dev_f = float(dev_mem_gib)
        if not math.isfinite(dev_f) or dev_f <= 0.0:
            raise CliUsageError(f"--device-memory-gib must be a positive finite number, got {dev_mem_gib!r}")
    kv_raw = getattr(args, "kv_gib", None)
    kv_gib = 0.0 if kv_raw is None else float(kv_raw)
    if not math.isfinite(kv_gib) or kv_gib < 0.0:
        raise CliUsageError(f"--kv-gib must be a finite number >= 0, got {kv_raw}")
    fixed_raw = getattr(args, "fixed_overhead_gib", None)
    fixed_ov_gib = 0.0 if fixed_raw is None else float(fixed_raw)
    if not math.isfinite(fixed_ov_gib) or fixed_ov_gib < 0.0:
        raise CliUsageError(f"--fixed-overhead-gib must be a finite number >= 0, got {fixed_raw}")
    if dev_mem_gib is not None and (kv_gib > 0.0 or fixed_ov_gib > 0.0):
        raise CliUsageError(
            "cannot combine --device-memory-gib with non-zero --kv-gib or --fixed-overhead-gib; "
            "use --max-model-len, --kv-cache-dtype, and --reserve-gib instead"
        )
    return idx_arg, src_arg, int(target_bytes) if target_bytes is not None else None, target_gib, kv_gib, fixed_ov_gib, use_joint, use_exact


def _attach_recipe_memory_budget(recipe: dict[str, Any], mem_budget: dict[str, Any]) -> dict[str, Any]:
    """Attach finalized `memory_budget` to a mix recipe and fail closed if weights exceed safe cap."""
    used_b = recipe.get("estimated_total_bytes")
    if isinstance(used_b, int) and used_b > 0:
        alloc_b = int(used_b)
    else:
        alloc_b = int(round(float(recipe.get("weights_gib", 0.0)) * GIB))
    mb = finalize_memory_budget(mem_budget, alloc_b)
    recipe["memory_budget"] = mb
    kv_ov_gib = (int(mb["kv_cache_bytes"]) + int(mb["runtime_overhead_bytes"])) / float(GIB)
    if "estimated_resident_gib" in recipe:
        recipe["estimated_resident_gib"] = round(alloc_b / float(GIB) + kv_ov_gib, 4)
    if "recipe_sha256" in recipe:
        recipe["recipe_sha256"] = canonical_json_sha256({k: v for k, v in recipe.items() if k != "recipe_sha256"})
    return recipe


def _run_source_plan(
    args: argparse.Namespace,
    *,
    force_exact: bool = False,
    on_progress: Any | None = None,
    preloaded_index: tuple[dict[str, Any], bool] | None = None,
) -> tuple[dict[str, Any], bool]:
    idx_arg, src_arg, target_bytes, target_gib, kv_gib, fixed_ov_gib, use_joint, use_exact = _validate_source_plan_args(
        args, force_exact=force_exact
    )
    local_ckpt = getattr(args, "local_checkpoint", None)
    min_diff = bool(getattr(args, "minimize_diff", False))
    exp_hashes_arg = getattr(args, "expert_hashes", None)
    raw_gran = getattr(args, "granularity", None)

    allow_cross = bool(getattr(args, "allow_cross_author", False))
    tok = _resolve_hf_token()
    if preloaded_index is not None:
        index_doc, is_remote = preloaded_index
    else:
        index_doc, is_remote = _load_index_source(
            idx_arg, src_arg, allow_cross_author=allow_cross, hf_token=tok
        )
    mem_budget: dict[str, Any] | None = None
    if getattr(args, "device_memory_gib", None) is not None:
        cfg_dict = _discover_index_model_config(args, index_doc, allow_local=not is_remote)
        try:
            mem_budget = resolve_vram_budget_from_args(args, config=cfg_dict)
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        assert mem_budget is not None
        safe_b = int(mem_budget["safe_weight_budget_bytes"])
        if use_joint or use_exact:
            target_bytes = safe_b
            target_gib = None
        else:
            target_gib = safe_b / float(GIB)
        kv_gib = 0.0
        fixed_ov_gib = 0.0

    rprof: dict[str, Any] | None = None
    rp_path = getattr(args, "router_profile", None)
    from ..index._defaults import planner_options

    if rp_path:
        rprof = json.loads(pathlib.Path(rp_path).expanduser().read_text(encoding="utf-8"))

    comp_ov = _parse_component_overrides(getattr(args, "budget_component", None))
    min_rx2 = parse_mix_bpw_x2(args.min_bpw) if getattr(args, "min_bpw", None) is not None else None
    max_rx2 = parse_mix_bpw_x2(args.max_bpw) if getattr(args, "max_bpw", None) is not None else None
    granularity = str(raw_gran or ("expert" if use_exact else "layer"))
    domain = str(getattr(args, "domain", None) or "general")
    if use_joint:
        if granularity != "expert":
            raise CliUsageError("joint allocation requires --granularity expert (or default)")
        recipe = plan_joint_mix(
            index_doc,
            target_bytes=int(target_bytes) if target_bytes is not None else None,
            target_gib=target_gib,
            dense_donors=getattr(args, "dense_donor", None),
            embed_donors=getattr(args, "embed_donor", None),
            lm_head_donors=getattr(args, "lm_head_donor", None),
            auto_discover_donors=bool(getattr(args, "joint_dense", False)),
            fixed_non_routed_bytes=int(getattr(args, "fixed_non_routed_bytes", 0) or 0),
            tie_mode=str(getattr(args, "tie_mode", None) or "gu"),
            **planner_options(args),
            max_rates=getattr(args, "max_rates", None),
            domain=domain,
            router_profile=rprof,
            components=comp_ov or None,
            min_rate_x2=min_rx2,
            max_rate_x2=max_rx2,
            kv_gib=kv_gib,
            fixed_overhead_gib=fixed_ov_gib,
            allow_cross_author=allow_cross,
            allow_local=not is_remote,
            on_progress=on_progress,
        )
        if mem_budget is not None:
            if recipe.get("budget_scope") == "routed_shards_only":
                raise CliUsageError(
                    "Plan omits non-routed base weights; refusing --device-memory-gib without complete accounting."
                )
            _attach_recipe_memory_budget(recipe, mem_budget)
        return recipe, is_remote
    if use_exact:
        if granularity != "expert":
            raise CliUsageError(
                "--tie-mode/--max-k/--rare-prior/--target-bytes/--minimize-diff require "
                "--granularity expert (or 'utq index plan')"
            )
        recipe = plan_exact_per_expert_mix(
            index_doc,
            target_bytes=int(target_bytes) if target_bytes is not None else None,
            target_gib=target_gib,
            fixed_non_routed_bytes=int(getattr(args, "fixed_non_routed_bytes", 0) or 0),
            tie_mode=str(getattr(args, "tie_mode", None) or "gu"),
            **planner_options(args),
            domain=domain,
            router_profile=rprof,
            components=comp_ov or None,
            min_rate_x2=min_rx2,
            max_rate_x2=max_rx2,
            kv_gib=kv_gib,
            fixed_overhead_gib=fixed_ov_gib,
            allow_cross_author=allow_cross,
            allow_local=not is_remote,
            dense_carrier_dir=getattr(args, "dense_carrier", None),
            require_complete_budget=(mem_budget is not None),
            local_checkpoint_dir=local_ckpt,
            minimize_diff=min_diff,
            expert_hashes_path=exp_hashes_arg,
        )
        if mem_budget is not None:
            if recipe.get("budget_scope") == "routed_shards_only":
                raise CliUsageError(
                    "Plan omits non-routed base weights; refusing --device-memory-gib without complete accounting."
                )
            _attach_recipe_memory_budget(recipe, mem_budget)
        return recipe, is_remote
    assert target_gib is not None
    recipe = plan_source_mix(
        index_doc,
        target_gib=target_gib,
        granularity=granularity,
        domain=domain,
        router_profile=rprof,
        components=comp_ov or None,
        min_rate_x2=min_rx2,
        max_rate_x2=max_rx2,
        kv_gib=kv_gib,
        fixed_overhead_gib=fixed_ov_gib,
        allow_cross_author=allow_cross,
        allow_local=not is_remote,
    )
    if mem_budget is not None and not recipe.get("selected_components"):
        raise CliUsageError(
            "Index declares no base_components; refusing --device-memory-gib without complete non-routed accounting."
        )
    if index_doc.get("expert_hashes_sha256"):
        recipe["expert_hashes_sha256"] = str(index_doc["expert_hashes_sha256"])
        recipe["recipe_sha256"] = canonical_json_sha256({k: v for k, v in recipe.items() if k != "recipe_sha256"})
    if mem_budget is not None:
        _attach_recipe_memory_budget(recipe, mem_budget)
    return recipe, is_remote


def _cmd_index_plan(args: argparse.Namespace) -> int:
    recipe, _ = _run_source_plan(args, force_exact=True)
    if "warnings" in recipe:
        warnings = recipe["warnings"]
    elif getattr(args, "local_checkpoint", None):
        warnings = []
    else:
        warnings = budget_component_warnings(recipe)
    out_path = getattr(args, "output", None)
    if out_path:
        write_json_atomic(pathlib.Path(out_path), recipe)
    if getattr(args, "json", False):
        print(json.dumps(recipe, indent=2))
        for w in warnings:
            print(f"utq index plan: warning: {w}", file=sys.stderr)
        return 0
    print(
        f"Planned exact {recipe['base_model']} (tie={recipe['tie_mode']}, K<={recipe['max_k']}, "
        f"scope={recipe.get('budget_scope', 'total_resident')}, max_buckets={recipe['max_layer_buckets']}, "
        f"can_fuse_gu={recipe['can_fuse_gu']}): "
        f"{recipe['estimated_total_bytes']:,} / {recipe['target_bytes']:,} B "
        f"(avg {recipe['avg_quant_bpw']:.2f} bpw)"
    )
    if out_path:
        print(f"Saved recipe -> {out_path}")
    for w in warnings:
        print(f"utq index plan: warning: {w}", file=sys.stderr)
    return 0


def _cmd_plan_source(args: argparse.Namespace) -> int:
    recipe, _ = _run_source_plan(args)
    if "warnings" in recipe:
        warnings = recipe["warnings"]
    elif getattr(args, "local_checkpoint", None):
        warnings = []
    else:
        warnings = budget_component_warnings(recipe)
    out_path = getattr(args, "output", None)
    if out_path:
        write_json_atomic(pathlib.Path(out_path), recipe)
    if getattr(args, "json", False):
        print(json.dumps(recipe, indent=2))
        for w in warnings:
            print(f"utq plan: warning: {w}", file=sys.stderr)
        return 0
    print(
        f"Planned {recipe['base_model']} ({recipe['granularity']}, {recipe['metric_source']}): "
        f"{recipe['weights_gib']:.2f} GiB weights / {recipe['estimated_resident_gib']:.2f} GiB resident "
        f"(MoE {recipe['estimated_moe_gib']:.2f} GiB + base {recipe['estimated_components_gib']:.2f} GiB, "
        f"avg {recipe['avg_quant_bpw']:.2f} bpw)"
    )
    if out_path:
        print(f"Saved recipe -> {out_path}")
    for w in warnings:
        print(f"utq plan: warning: {w}", file=sys.stderr)
    return 0


def _cmd_mix(args: argparse.Namespace) -> int:
    recipe_arg = getattr(args, "recipe", None)
    has_index = bool(getattr(args, "index", None))
    has_source = bool(getattr(args, "source", None))
    has_direct = has_index or has_source

    if has_index and has_source:
        raise CliUsageError("cannot combine --index and --source; pass either --index or repeatable --source")
    if recipe_arg and has_direct:
        raise CliUsageError(
            "cannot combine --recipe with --index or --source; "
            "pass either --recipe FILE or --index/--source with --target-gib or --device-memory-gib"
        )
    if not recipe_arg and not has_direct:
        raise CliUsageError(
            "specify either --recipe FILE (2-step mode) or --index/--source with "
            "--target-gib/--device-memory-gib (1-shot mode)"
        )

    if recipe_arg:
        bad_plan_flags = [
            f for f, a in (
                ("--target-gib", "target_gib"), ("--target-bytes", "target_bytes"),
                ("--device-memory-gib", "device_memory_gib"), ("--max-model-len", "max_model_len"),
                ("--tensor-parallel-size", "tensor_parallel_size"), ("--kv-cache-dtype", "kv_cache_dtype"),
                ("--gpu-memory-utilization", "gpu_memory_utilization"), ("--reserve-gib", "reserve_gib"),
                ("--fixed-non-routed-bytes", "fixed_non_routed_bytes"), ("--tie-mode", "tie_mode"),
                ("--role-weights", "role_weights"), ("--protect-early-layers", "protect_early_layers"),
                ("--traffic-power", "traffic_power"), ("--max-k", "max_k"), ("--rare-prior", "rare_prior"), ("--kv-gib", "kv_gib"),
                ("--fixed-overhead-gib", "fixed_overhead_gib"), ("--granularity", "granularity"),
                ("--sensitivity-file", "sensitivity_file"), ("--sensitivity-blend", "sensitivity_blend"),
                ("--domain", "domain"), ("--router-profile", "router_profile"),
                ("--min-bpw", "min_bpw"), ("--max-bpw", "max_bpw"), ("--max-rates", "max_rates"),
            ) if getattr(args, a, None) is not None
        ] + [
            f for f, a in (
                ("--budget-component", "budget_component"), ("--dense-donor", "dense_donor"),
                ("--embed-donor", "embed_donor"), ("--lm-head-donor", "lm_head_donor"),
                ("--allow-cross-author", "allow_cross_author"), ("--minimize-diff", "minimize_diff"),
                ("--joint-dense", "joint_dense"),
            ) if getattr(args, a, None)
        ]
        if bad_plan_flags:
            raise CliUsageError(
                f"planning option(s) {', '.join(bad_plan_flags)} cannot be combined with --recipe; "
                "re-run 'utq plan' or use 1-shot 'utq mix --index ... --target-gib ...'"
            )

    to_hf = getattr(args, "to_hf", None)
    out_dir = getattr(args, "output", None)
    local_ckpt = getattr(args, "local_checkpoint", None)
    min_diff = bool(getattr(args, "minimize_diff", False))
    exp_hashes_arg = getattr(args, "expert_hashes", None)
    if to_hf and out_dir:
        raise CliUsageError("cannot combine -o/--output and --to-hf; specify exactly one destination")
    if not to_hf and not out_dir:
        raise CliUsageError("utq mix requires -o/--output <dir> or --to-hf <owner/repo>")
    if getattr(args, "public", False) and not to_hf:
        raise CliUsageError("--public requires --to-hf <owner/repo>")
    if to_hf and (getattr(args, "no_resume", False) or getattr(args, "no_finalize", False)):
        raise CliUsageError("--no-resume and --no-finalize apply only to local -o/--output mixing, not --to-hf")
    if to_hf and getattr(args, "dense_carrier", None):
        raise CliUsageError("--dense-carrier is only supported for local -o/--output mixing, not --to-hf")
    if to_hf and _has_joint_flags(args):
        raise CliUsageError("joint donor flags are only supported for local -o/--output mixing, not --to-hf")
    if min_diff and not local_ckpt:
        raise CliUsageError("--minimize-diff requires --local-checkpoint DIR")
    if exp_hashes_arg and not local_ckpt:
        raise CliUsageError("--expert-hashes requires --local-checkpoint DIR")
    if local_ckpt:
        if to_hf:
            raise CliUsageError("--local-checkpoint is only supported for local -o/--output mixing, not --to-hf")
        if getattr(args, "dense_carrier", None):
            raise CliUsageError("cannot combine --local-checkpoint and --dense-carrier")
        if _has_joint_flags(args):
            raise CliUsageError("cannot combine joint donor flags with --local-checkpoint")
        if getattr(args, "base_dir", None):
            raise CliUsageError("cannot combine --local-checkpoint and --base-dir (complete local checkpoint supplies all non-routed weights)")
        if getattr(args, "no_finalize", False):
            raise CliUsageError("cannot combine --local-checkpoint and --no-finalize")

    progress_jsonl = resolve_progress_jsonl(args, "utq mix(--progress-jsonl)")
    tok = _resolve_hf_token()
    is_json = bool(getattr(args, "json", False))
    is_dry = bool(getattr(args, "dry_run", False))
    no_tui = bool(getattr(args, "no_tui", False)) or is_json

    allow_cross_h = bool(getattr(args, "allow_cross_hessian", False))

    def _run_local_mix(rec_or_path: Any, *, allow_local: bool = True, tui: MixHorizonTUI | None = None) -> dict[str, Any]:
        assert out_dir is not None
        return mix_from_recipe(
            rec_or_path, out_dir, hf_token=tok, force=bool(getattr(args, "no_resume", False)),
            dry_run=is_dry, finalize=not bool(getattr(args, "no_finalize", False)), allow_local=allow_local,
            base_dir=getattr(args, "base_dir", None), dense_carrier_dir=getattr(args, "dense_carrier", None),
            local_checkpoint_dir=local_ckpt, expert_hashes_path=exp_hashes_arg, no_tui=no_tui, quiet=is_json, tui=tui,
            progress_jsonl=progress_jsonl, allow_cross_hessian=allow_cross_h,
        )

    def _run_hf_pub(rec_or_path: Any, *, allow_local: bool = True) -> dict[str, Any]:
        assert to_hf is not None
        kw = dict(private=not bool(getattr(args, "public", False)), hf_token=tok, dry_run=is_dry,
                  allow_local=allow_local, base_dir=getattr(args, "base_dir", None), allow_cross_hessian=allow_cross_h)
        if progress_jsonl is None:
            return publish_recipe_to_hf(rec_or_path, to_hf, **kw)
        from .._core.encode_tui import EncodeProgressTUI, StageSpec

        with EncodeProgressTUI(
            title=str(to_hf), subtitle="hf-publish", backend="hub",
            stages=[StageSpec("publish", "Publish HF", total=1, unit="repo")],
            no_tui=True, quiet=True, progress_jsonl=progress_jsonl,
        ) as pub_tui:
            pub_tui.start_stage("publish", total=1, detail="dry-run" if is_dry else "uploading")
            res = publish_recipe_to_hf(rec_or_path, to_hf, **kw)
            pub_tui.finish_stage("publish", ok=True, done=1, detail=str(res.get("repo_id") or to_hf))
            return res

    if recipe_arg:
        res = _run_hf_pub(recipe_arg) if to_hf else _run_local_mix(recipe_arg)
        # Preserve shipped 0.1.x stdout JSON contract unchanged!
        print(json.dumps(res, indent=2))
        for w in res.get("warnings") or []:
            print(f"utq mix: warning: {w}", file=sys.stderr)
        return 0

    if to_hf or is_dry:
        recipe, is_remote = _run_source_plan(args)
        res_mix = _run_hf_pub(recipe, allow_local=not is_remote) if to_hf else _run_local_mix(recipe, allow_local=not is_remote)
    else:
        _validate_source_plan_args(args)
        pre_idx = _load_index_source(
            getattr(args, "index", None), getattr(args, "source", None),
            allow_cross_author=bool(getattr(args, "allow_cross_author", False)), hf_token=tok,
        )
        idx_doc, is_remote = pre_idx
        first_shards = (idx_doc.get("sources") or [{}])[0].get("shards") or {}
        lkeys = sorted(first_shards.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)
        with MixHorizonTUI(
            title=str(idx_doc.get("base_model") or "utq"), layer_keys=lkeys, include_solve=True,
            include_aux=bool(getattr(args, "dense_carrier", None) or _has_joint_flags(args)),
            include_finalize=not bool(getattr(args, "no_finalize", False)), no_tui=no_tui, quiet=is_json,
            progress_jsonl=progress_jsonl,
        ) as mix_tui:
            mix_tui.start_solve()
            recipe, is_remote = _run_source_plan(args, on_progress=mix_tui.update_solve, preloaded_index=pre_idx)
            mix_tui.finish_solve(recipe)
            res_mix = _run_local_mix(recipe, allow_local=not is_remote, tui=mix_tui)
    combined: dict[str, Any] = {"plan": recipe, "mix": res_mix}
    if isinstance(recipe.get("memory_budget"), dict):
        combined["memory_budget"] = recipe["memory_budget"]
    if is_json:
        print(json.dumps(combined, indent=2))
    else:
        verb = "Dry run" if is_dry else "Mixed"
        delta_note = ""
        if local_ckpt and "remote_delta_bytes" in res_mix:
            reused_gib = float(res_mix.get("local_reused_bytes", 0)) / float(1 << 30)
            delta_gib = float(res_mix.get("remote_delta_bytes", 0)) / float(1 << 30)
            delta_note = f" [local reused {reused_gib:.2f} GiB, remote delta {delta_gib:.2f} GiB]"
        scope_lbl = "routed" if recipe.get("budget_scope") == "routed_shards_only" else "resident"
        print(
            f"{verb} {recipe['base_model']} ({recipe['avg_quant_bpw']:.2f} bpw, "
            f"{recipe['weights_gib']:.2f} GiB weights / {recipe['estimated_resident_gib']:.2f} GiB {scope_lbl})"
            f"{delta_note} -> {to_hf or out_dir}"
        )
        print(format_rate_histogram(recipe))
    for w in res_mix.get("warnings") or []:
        print(f"utq mix: warning: {w}", file=sys.stderr)
    return 0


__all__ = [
    "_cmd_index_build",
    "_cmd_index_plan",
    "_cmd_index_stats",
    "_cmd_index_verify",
    "_cmd_index_tune",
    "_cmd_mix",
    "_cmd_plan_source",
    "_cmd_search",
    "_cmd_trace_router",
    "_resolve_hf_token",
]
